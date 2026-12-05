// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX

/// Fused Q4 / Q8 Split-KV Flash-Decoding attention for affine-quantized KV caches.
///
/// ## Why This Exists
///
/// Stock `quantizedScaledDotProductAttention` executes two `quantizedMM` calls and
/// materializes the full `[B, H_q, L, N]` attention score matrix in HBM. At long
/// contexts (128K–1M tokens), that intermediate score tensor reaches gigabytes per
/// layer and triggers OOM / severe HBM bandwidth collapse, negating the memory benefit
/// of `QuantizedKVCache`.
///
/// ## Kernel Design (Pure Metal 3 — M1 through M5+ Universal)
///
/// Two-pass Split-KV online FlashDecoding with zero threadgroup barriers in the K/V
/// inner loop and zero NAX-only instructions:
/// - Each simdgroup (32 lanes) owns one `(b, h_q, l)` query vector (`E = D / 32`
///   contiguous elements per lane, all falling inside a single quantization group
///   `g = (lane * E) / G` for `D ∈ {64, 128, 256}` and `G ∈ {32, 64}`).
/// - Up to 8 simdgroups (256 threads) sharing the same `(b, h_kv)` KV head run in
///   lockstep inside one threadgroup so K/V rows hit L1 data cache across up to 8 GQA
///   heads/rows (all 6 GQA heads of Qwen3.8-27B fit in a single TG → 1× HBM read!).
/// - **4-key unrolled pipelining (`BK = 4`)**: loads 4 packed K rows + scales/biases
///   up front for 4× memory-level parallelism, computes 4 dot products and 4 pipelined
///   `simd_sum` reductions, performs ONE uniform `tile_max > m` online-softmax rescale
///   per 4 keys, then issues all 4 packed V loads back-to-back to saturate HBM bandwidth.
/// - Affine bias folding: `q_sum = Σ_j q_reg[j]` collapses K-bias dequantization to
///   one scalar multiply per key row, and a single per-lane `vb_acc` scalar folds V-bias
///   out of all `E` output accumulators (`O += vb_acc` once after the tile loop).
/// - `ensureRowContiguous: false` reads `QuantizedKVCache`'s sliced `[B, H_kv, ..<offset, *]`
///   storage directly in place with zero copy overhead.
///
/// Controlled by `VMLX_QKV_FLASH_DECODE` (default ON; set `VMLX_QKV_FLASH_DECODE=0` to
/// fall back to the reference two-`quantizedMM` path).
public enum QuantizedFlashDecodeAttention {
    /// Default ON; set `VMLX_QKV_FLASH_DECODE=0` to disable for A/B testing.
    public nonisolated(unsafe) static var enabled: Bool = {
        ProcessInfo.processInfo.environment["VMLX_QKV_FLASH_DECODE"] != "0"
    }()

    /// Default ON; set `VMLX_QKV_FLASH_PREFILL=0` to disable the O(1)-RAM blocked online-softmax
    /// quantized prefill path (`L > 16`, `N > blockCols`) for A/B testing.
    public nonisolated(unsafe) static var prefillEnabled: Bool = {
        ProcessInfo.processInfo.environment["VMLX_QKV_FLASH_PREFILL"] != "0"
    }()

    /// Counter of calls routed through the fused decode kernel (useful for tests & telemetry).
    public nonisolated(unsafe) static var servedCalls: Int = 0

    /// Counter of `L > 16` long-context prefill calls routed through the O(1)-RAM blocked
    /// online-softmax quantized prefill path.
    public nonisolated(unsafe) static var servedPrefillCalls: Int = 0

    /// Target score-tile elements per K/V block in Tier-B extreme-context blocked prefill
    /// (`~32 MiB` BF16 / `~64 MiB` FP32). Guarantees O(1) peak transient HBM even at 1M+ context.
    private static let prefillTargetScoreElements = 16 * 1024 * 1024

    /// Maximum dequantized K+V transient byte budget (`512 MiB`) for Tier-A FlashAttention-2
    /// prefill (`dequantized(K/V) + MLXFast.scaledDotProductAttention`, which covers up to
    /// 128K–256K context with zero `[B, H_q, L, N]` score tensor). Contexts whose dequantized
    /// K+V exceed this budget automatically step down to Tier-B blocked online-softmax `quantizedMM`.
    public nonisolated(unsafe) static var prefillMaxDequantBytes: Int = {
        if let raw = ProcessInfo.processInfo.environment["VMLX_QKV_PREFILL_MAX_DEQUANT_MB"],
            let mb = Int(raw), mb >= 0
        {
            return mb * 1024 * 1024
        }
        return 512 * 1024 * 1024
    }()

    /// Choose the K/V block width `CK` (multiple of 512 in `[512, 4096]`) for Tier-B blocked prefill.
    public static func prefillBlockSize(batch: Int, nQHeads: Int, queryLength: Int) -> Int {
        let rows = max(1, batch * nQHeads * queryLength)
        let raw = prefillTargetScoreElements / rows
        let aligned = (raw / 512) * 512
        return min(4096, max(512, aligned))
    }

    /// Whether a `quantizedScaledDotProductAttention` invocation should run on the fast O(1)-score
    /// prefill path (`L > 16`):
    /// - **Tier A** (`2 * B * H_kv * N * D * sizeof(T) <= prefillMaxDequantBytes`, default 512 MiB):
    ///   Dequantizes only the compact `[B, H_kv, N, D]` K/V tensors (GQA-smaller than `[B, H_q, L, N]`)
    ///   and runs MLX's fused FlashAttention-2 kernel (NAX on M5+, Steel on M1–M4) with ZERO
    ///   `[B, H_q, L, N]` score matrix in HBM.
    /// - **Tier B** (extreme 256K–1M contexts exceeding `prefillMaxDequantBytes`, `.none`/`.causal`
    ///   masks with `N > blockCols`): Blocked online-softmax `quantizedMM` capping score slabs at O(1).
    public static func isPrefillEligible(
        queries: MLXArray,
        quantizedKeys: (MLXArray, MLXArray, MLXArray?),
        quantizedValues: (MLXArray, MLXArray, MLXArray?),
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> Bool {
        guard prefillEnabled else { return false }
        guard queries.ndim == 4, quantizedKeys.0.ndim == 4, quantizedValues.0.ndim == 4 else {
            return false
        }
        let B = queries.dim(0)
        let nQHeads = queries.dim(1)
        let L = queries.dim(2)
        let D = queries.dim(3)
        let nKVHeads = quantizedKeys.0.dim(1)
        let N = quantizedKeys.0.dim(2)
        guard B >= 1, L > 16, N >= L, D > 0, nKVHeads > 0,
            nQHeads >= nKVHeads, nQHeads % nKVHeads == 0,
            quantizedValues.0.dim(2) == N
        else { return false }

        let gqa = nQHeads / nKVHeads
        let dequantBytes = 2 * B * nKVHeads * N * D * queries.dtype.size
        if dequantBytes <= prefillMaxDequantBytes,
            N >= 2048 || (N >= 1024 && gqa * L >= 2 * D)
        {
            return true
        }
        switch mask {
        case .none, .causal:
            let blockCols = prefillBlockSize(batch: B, nQHeads: nQHeads, queryLength: L)
            return N > blockCols
        default:
            return false
        }
    }

    /// Execute two-tier fast quantized prefill attention (`L > 16`).
    public static func attendPrefill(
        queries: MLXArray,
        quantizedKeys: (MLXArray, MLXArray, MLXArray?),
        quantizedValues: (MLXArray, MLXArray, MLXArray?),
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) -> MLXArray {
        servedPrefillCalls += 1
        let B = queries.dim(0)
        let nQHeads = queries.dim(1)
        let L = queries.dim(2)
        let D = queries.dim(3)
        let nKVHeads = quantizedKeys.0.dim(1)
        let N = quantizedKeys.0.dim(2)
        let qDType = queries.dtype

        // Tier A: Dequantize compact GQA K/V and run MLX's fused NAX/Steel FlashAttention-2
        // (zero [B, H_q, L, N] score tensor; 3-5x faster and 6-24x lower RAM than quantizedMM).
        let dequantBytes = 2 * B * nKVHeads * N * D * qDType.size
        if dequantBytes <= prefillMaxDequantBytes {
            let dk = dequantized(
                quantizedKeys.0, scales: quantizedKeys.1, biases: quantizedKeys.2,
                groupSize: groupSize, bits: bits, mode: mode, dtype: qDType)
            let dv = dequantized(
                quantizedValues.0, scales: quantizedValues.1, biases: quantizedValues.2,
                groupSize: groupSize, bits: bits, mode: mode, dtype: qDType)
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: dk, values: dv, scale: scale, mask: mask)
        }

        // Tier B: Extreme-context (256K-1M+) blocked online-softmax `quantizedMM` capping peak
        // score-slab residency at O(1).
        let nRepeats = nQHeads / nKVHeads
        let isCausal: Bool = {
            if case .causal = mask { return true }
            return false
        }()

        var scaledQueries = queries * scale
        var qK = quantizedKeys
        var qV = quantizedValues
        if nRepeats > 1 {
            scaledQueries = scaledQueries.reshaped([B, nKVHeads, nRepeats, L, D])
            qK = (
                expandedDimensions(qK.0, axis: -3),
                expandedDimensions(qK.1, axis: -3),
                qK.2.map { expandedDimensions($0, axis: -3) }
            )
            qV = (
                expandedDimensions(qV.0, axis: -3),
                expandedDimensions(qV.1, axis: -3),
                qV.2.map { expandedDimensions($0, axis: -3) }
            )
        }

        let blockCols = prefillBlockSize(batch: B, nQHeads: nQHeads, queryLength: L)
        let causalStart = N - L
        let qIndices =
            isCausal
            ? expandedDimensions(MLXArray(0 ..< L) + MLXArray(causalStart), axis: -1) : nil
        let negInf = MLXArray(-Float.infinity, dtype: .float32)
        let zeroF32 = MLXArray(Float(0.0), dtype: .float32)

        var mAcc: MLXArray?
        var lAcc: MLXArray?
        var oAcc: MLXArray?

        var start = 0
        var blockIdx = 0
        while start < N {
            let end = min(N, start + blockCols)
            let kWBlk = qK.0[.ellipsis, start ..< end, 0...]
            let kSBlk = qK.1[.ellipsis, start ..< end, 0...]
            let kBBlk = qK.2.map { $0[.ellipsis, start ..< end, 0...] }

            var scores = quantizedMM(
                scaledQueries, kWBlk, scales: kSBlk, biases: kBBlk,
                transpose: true, groupSize: groupSize, bits: bits, mode: mode
            )

            // Only slabs overlapping the causal diagonal [N - L, N) require masking.
            if isCausal && end > causalStart {
                let kIndices = expandedDimensions(MLXArray(start ..< end), axis: -2)
                let causalMask = greaterEqual(qIndices!, kIndices)
                scores = MLX.where(causalMask, scores.asType(.float32), negInf)
            }

            let scoresF32 = scores.dtype == .float32 ? scores : scores.asType(.float32)
            let blockMax = max(scoresF32, axis: -1, keepDims: true)
            // Guard fully-masked causal rows where blockMax == -inf so (-inf) - (-inf) never yields NaN.
            let safeBlockMax = MLX.where(blockMax .== negInf, zeroF32, blockMax)
            let probsF32 = exp(scoresF32 - safeBlockMax)
            let blockL = sum(probsF32, axis: -1, keepDims: true)

            let vWBlk = qV.0[.ellipsis, start ..< end, 0...]
            let vSBlk = qV.1[.ellipsis, start ..< end, 0...]
            let vBBlk = qV.2.map { $0[.ellipsis, start ..< end, 0...] }
            let blockO = quantizedMM(
                probsF32.asType(qDType), vWBlk, scales: vSBlk, biases: vBBlk,
                transpose: false, groupSize: groupSize, bits: bits, mode: mode
            ).asType(.float32)

            if let prevM = mAcc, let prevL = lAcc, let prevO = oAcc {
                let mNew = maximum(prevM, blockMax)
                let safeMNew = MLX.where(mNew .== negInf, zeroF32, mNew)
                let alpha = exp(prevM - safeMNew)
                let beta = exp(blockMax - safeMNew)
                oAcc = prevO * alpha + blockO * beta
                lAcc = prevL * alpha + blockL * beta
                mAcc = mNew
            } else {
                mAcc = blockMax
                lAcc = blockL
                oAcc = blockO
            }

            blockIdx += 1
            // Bound lazy graph & physical slab residency on ultra-long contexts (256K..1M).
            if end < N && blockIdx % 2 == 0 {
                eval(mAcc!, lAcc!, oAcc!)
            }
            start = end
        }

        var output = (oAcc! / lAcc!).asType(qDType)
        if nRepeats > 1 {
            output = output.reshaped([B, nQHeads, L, D])
        }
        return output
    }

    /// Whether a `quantizedScaledDotProductAttention` invocation can run on the fused kernel.
    public static func isEligible(
        queries: MLXArray,
        quantizedKeys: (MLXArray, MLXArray, MLXArray?),
        quantizedValues: (MLXArray, MLXArray, MLXArray?),
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        groupSize: Int,
        bits: Int,
        mode: QuantizationMode
    ) -> Bool {
        #if canImport(Metal)
            guard enabled, Device.defaultDevice().deviceType == .gpu else { return false }
            guard mode == .affine, bits == 4 || bits == 8, groupSize == 32 || groupSize == 64 else {
                return false
            }
            switch mask {
            case .none, .causal:
                break
            default:
                return false
            }
            guard queries.ndim == 4, quantizedKeys.0.ndim == 4, quantizedValues.0.ndim == 4,
                let kb = quantizedKeys.2, let vb = quantizedValues.2
            else { return false }
            let B = queries.dim(0)
            let nQHeads = queries.dim(1)
            let L = queries.dim(2)
            let D = queries.dim(3)
            let nKVHeads = quantizedKeys.0.dim(1)
            let N = quantizedKeys.0.dim(2)
            guard B >= 1, L >= 1, L <= 16, N >= L, N > 0,
                D == 64 || D == 128 || D == 256,
                nKVHeads > 0, nQHeads >= nKVHeads, nQHeads % nKVHeads == 0,
                quantizedKeys.0.dim(0) == B,
                quantizedValues.0.dim(0) == B,
                quantizedValues.0.dim(1) == nKVHeads,
                quantizedValues.0.dim(2) == N
            else { return false }

            let expectedPacked = (D * bits) / 32
            let expectedGroups = D / groupSize
            guard quantizedKeys.0.dim(3) == expectedPacked,
                quantizedValues.0.dim(3) == expectedPacked,
                quantizedKeys.1.dim(3) == expectedGroups,
                quantizedValues.1.dim(3) == expectedGroups,
                kb.dim(3) == expectedGroups,
                vb.dim(3) == expectedGroups,
                quantizedKeys.0.dtype == .uint32,
                quantizedValues.0.dtype == .uint32
            else { return false }

            let qDType = queries.dtype
            guard qDType == .float16 || qDType == .bfloat16 || qDType == .float32 else {
                return false
            }
            guard quantizedKeys.1.dtype == qDType, kb.dtype == qDType,
                quantizedValues.1.dtype == qDType, vb.dtype == qDType
            else { return false }

            return true
        #else
            return false
        #endif
    }

    #if canImport(Metal)
        private static let pass1Header = """
            template <int D, int BITS>
            METAL_FUNC float qkv_dot_row(
                const device uint* row,
                int lane,
                thread const float* q_reg
            ) {
                constexpr int E = D / 32;
                float raw_dot = 0.0f;
                if (BITS == 4) {
                    uint packed;
                    if (D == 64) {
                        packed = uint(((const device uchar*)row)[lane]);
                    } else if (D == 128) {
                        packed = uint(((const device ushort*)row)[lane]);
                    } else {
                        packed = row[lane];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        raw_dot = fma(q_reg[j], float((packed >> (4 * j)) & 0xFu), raw_dot);
                    }
                } else {
                    uint w0;
                    uint w1 = 0u;
                    if (D == 64) {
                        w0 = uint(((const device ushort*)row)[lane]);
                    } else if (D == 128) {
                        w0 = row[lane];
                    } else {
                        w0 = row[2 * lane];
                        w1 = row[2 * lane + 1];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        uint word = (j < 4) ? w0 : w1;
                        raw_dot = fma(q_reg[j], float((word >> (8 * (j & 3))) & 0xFFu), raw_dot);
                    }
                }
                return raw_dot;
            }

            template <int D, int BITS>
            METAL_FUNC void qkv_accum_v_row(
                const device uint* row,
                int lane,
                float p_vs,
                thread float* o_reg
            ) {
                constexpr int E = D / 32;
                if (BITS == 4) {
                    uint packed;
                    if (D == 64) {
                        packed = uint(((const device uchar*)row)[lane]);
                    } else if (D == 128) {
                        packed = uint(((const device ushort*)row)[lane]);
                    } else {
                        packed = row[lane];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        o_reg[j] = fma(p_vs, float((packed >> (4 * j)) & 0xFu), o_reg[j]);
                    }
                } else {
                    uint w0;
                    uint w1 = 0u;
                    if (D == 64) {
                        w0 = uint(((const device ushort*)row)[lane]);
                    } else if (D == 128) {
                        w0 = row[lane];
                    } else {
                        w0 = row[2 * lane];
                        w1 = row[2 * lane + 1];
                    }
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        uint word = (j < 4) ? w0 : w1;
                        o_reg[j] = fma(p_vs, float((word >> (8 * (j & 3))) & 0xFFu), o_reg[j]);
                    }
                }
            }
        """

        private static let pass1Source = """
            constexpr int E = D / 32;
            const int bhkv = int(threadgroup_position_in_grid.x);
            const int blk = int(threadgroup_position_in_grid.y);
            const int nblk = int(threadgroups_per_grid.y);
            const int pg = int(threadgroup_position_in_grid.z);
            const uint tid = thread_position_in_threadgroup.x;
            const int sg = int(tid >> 5);
            const int lane = int(tid & 31u);
            const int sg_per_tg = int(threads_per_threadgroup.x >> 5);

            const int H_q = meta[1];
            const int H_kv = meta[2];
            const int L = meta[3];
            const int N = meta[4];
            const int is_causal = meta[5];
            const int gqa = H_q / H_kv;
            const int P = gqa * L;

            const int pair = pg * sg_per_tg + sg;
            if (pair >= P) return;

            const int b = bhkv / H_kv;
            const int hkv = bhkv - b * H_kv;
            const int hq_local = pair / L;
            const int l_idx = pair - hq_local * L;
            const int hq = hkv * gqa + hq_local;

            const float scale = sc[0];

            // Pre-scale query elements in registers and fold q_sum for 1-multiply K-bias.
            const size_t q_base = (size_t)b * q_strides[0]
                + (size_t)hq * q_strides[1]
                + (size_t)l_idx * q_strides[2]
                + (size_t)(lane * E) * q_strides[3];
            const size_t q_dstride = q_strides[3];
            float q_reg[E];
            float q_sum = 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < E; j++) {
                float qv = float(q[q_base + (size_t)j * q_dstride]) * scale;
                q_reg[j] = qv;
                q_sum += qv;
            }

            // Split-KV block bounds (aligned to multiples of 4 when possible).
            int per = (N + nblk - 1) / nblk;
            per = ((per + 3) / 4) * 4;
            const int t0 = blk * per;
            const int t1 = min(N, t0 + per);
            const int causal_limit = is_causal != 0 ? (N - L + l_idx + 1) : N;
            const int row_limit = min(t1, causal_limit);

            const int g = (lane * E) / G;
            const size_t kw_base = (size_t)b * kw_strides[0] + (size_t)hkv * kw_strides[1];
            const size_t kw_rstride = kw_strides[2];
            const size_t ks_base = (size_t)b * ks_strides[0] + (size_t)hkv * ks_strides[1]
                + (size_t)g * ks_strides[3];
            const size_t ks_rstride = ks_strides[2];
            const size_t kb_base = (size_t)b * kb_strides[0] + (size_t)hkv * kb_strides[1]
                + (size_t)g * kb_strides[3];
            const size_t kb_rstride = kb_strides[2];

            const size_t vw_base = (size_t)b * vw_strides[0] + (size_t)hkv * vw_strides[1];
            const size_t vw_rstride = vw_strides[2];
            const size_t vs_base = (size_t)b * vs_strides[0] + (size_t)hkv * vs_strides[1]
                + (size_t)g * vs_strides[3];
            const size_t vs_rstride = vs_strides[2];
            const size_t vb_base = (size_t)b * vb_strides[0] + (size_t)hkv * vb_strides[1]
                + (size_t)g * vb_strides[3];
            const size_t vb_rstride = vb_strides[2];

            float o_reg[E];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < E; j++) {
                o_reg[j] = 0.0f;
            }
            float m = -INFINITY;
            float l_sum = 0.0f;
            float vb_acc = 0.0f;

            // Main 4-key unrolled loop: 4x memory-level parallelism + 1 rescale check per 4 keys.
            int t = t0;
            const int t_vec_end = row_limit - 3;
            for (; t < t_vec_end; t += 4) {
                const size_t k0 = kw_base + (size_t)t * kw_rstride;
                const size_t k1 = k0 + kw_rstride;
                const size_t k2 = k1 + kw_rstride;
                const size_t k3 = k2 + kw_rstride;

                const size_t ks0 = ks_base + (size_t)t * ks_rstride;
                const size_t kb0 = kb_base + (size_t)t * kb_rstride;

                const float d0 = fma(
                    qkv_dot_row<D, BITS>(kw + k0, lane, q_reg),
                    float(ks[ks0]),
                    q_sum * float(kb[kb0]));
                const float d1 = fma(
                    qkv_dot_row<D, BITS>(kw + k1, lane, q_reg),
                    float(ks[ks0 + ks_rstride]),
                    q_sum * float(kb[kb0 + kb_rstride]));
                const float d2 = fma(
                    qkv_dot_row<D, BITS>(kw + k2, lane, q_reg),
                    float(ks[ks0 + 2 * ks_rstride]),
                    q_sum * float(kb[kb0 + 2 * kb_rstride]));
                const float d3 = fma(
                    qkv_dot_row<D, BITS>(kw + k3, lane, q_reg),
                    float(ks[ks0 + 3 * ks_rstride]),
                    q_sum * float(kb[kb0 + 3 * kb_rstride]));

                const float s0 = simd_sum(d0);
                const float s1 = simd_sum(d1);
                const float s2 = simd_sum(d2);
                const float s3 = simd_sum(d3);

                const float tile_max = max(max(s0, s1), max(s2, s3));
                if (tile_max > m) {
                    const float corr = (m == -INFINITY) ? 0.0f : fast::exp(m - tile_max);
                    m = tile_max;
                    l_sum *= corr;
                    vb_acc *= corr;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        o_reg[j] *= corr;
                    }
                }

                const float p0 = fast::exp(s0 - m);
                const float p1 = fast::exp(s1 - m);
                const float p2 = fast::exp(s2 - m);
                const float p3 = fast::exp(s3 - m);
                l_sum += (p0 + p1) + (p2 + p3);

                const size_t vs0 = vs_base + (size_t)t * vs_rstride;
                const size_t vb0 = vb_base + (size_t)t * vb_rstride;
                vb_acc = fma(p0, float(vb[vb0]), vb_acc);
                vb_acc = fma(p1, float(vb[vb0 + vb_rstride]), vb_acc);
                vb_acc = fma(p2, float(vb[vb0 + 2 * vb_rstride]), vb_acc);
                vb_acc = fma(p3, float(vb[vb0 + 3 * vb_rstride]), vb_acc);

                const size_t v0 = vw_base + (size_t)t * vw_rstride;
                qkv_accum_v_row<D, BITS>(vw + v0, lane, p0 * float(vs[vs0]), o_reg);
                qkv_accum_v_row<D, BITS>(vw + v0 + vw_rstride, lane, p1 * float(vs[vs0 + vs_rstride]), o_reg);
                qkv_accum_v_row<D, BITS>(vw + v0 + 2 * vw_rstride, lane, p2 * float(vs[vs0 + 2 * vs_rstride]), o_reg);
                qkv_accum_v_row<D, BITS>(vw + v0 + 3 * vw_rstride, lane, p3 * float(vs[vs0 + 3 * vs_rstride]), o_reg);
            }

            // Scalar tail for remaining 0..3 keys.
            for (; t < row_limit; t++) {
                const size_t k_off = kw_base + (size_t)t * kw_rstride;
                const float ks_val = float(ks[ks_base + (size_t)t * ks_rstride]);
                const float kb_val = float(kb[kb_base + (size_t)t * kb_rstride]);
                const float lane_dot = fma(
                    qkv_dot_row<D, BITS>(kw + k_off, lane, q_reg), ks_val, q_sum * kb_val);
                const float score = simd_sum(lane_dot);

                if (score > m) {
                    const float corr = (m == -INFINITY) ? 0.0f : fast::exp(m - score);
                    m = score;
                    l_sum *= corr;
                    vb_acc *= corr;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        o_reg[j] *= corr;
                    }
                }
                const float p = fast::exp(score - m);
                l_sum += p;
                const float vs_val = float(vs[vs_base + (size_t)t * vs_rstride]);
                const float vb_val = float(vb[vb_base + (size_t)t * vb_rstride]);
                vb_acc = fma(p, vb_val, vb_acc);
                qkv_accum_v_row<D, BITS>(vw + vw_base + (size_t)t * vw_rstride, lane, p * vs_val, o_reg);
            }

            const size_t q_row = ((size_t)b * H_q + hq) * L + l_idx;
            const size_t out_idx = q_row * (size_t)nblk + (size_t)blk;
            if (lane == 0) {
                pm[out_idx] = m;
                pl[out_idx] = l_sum;
            }
            const size_t acc_base = out_idx * (size_t)D + (size_t)(lane * E);
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < E; j++) {
                pacc[acc_base + j] = o_reg[j] + vb_acc;
            }
        """

        private static let pass2Source = """
            constexpr int E = D / 32;
            const int q_row = int(threadgroup_position_in_grid.x);
            const int lane = int(thread_position_in_threadgroup.x);
            const int total_q = meta[0];
            const int nblk = meta[1];
            if (q_row >= total_q) return;

            const size_t row_off = (size_t)q_row * (size_t)nblk;
            float m_max = -INFINITY;
            for (int blk = 0; blk < nblk; blk++) {
                m_max = max(m_max, pm[row_off + (size_t)blk]);
            }

            const size_t out_base = (size_t)q_row * (size_t)D + (size_t)(lane * E);
            if (m_max == -INFINITY) {
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < E; j++) {
                    out[out_base + j] = T(0.0f);
                }
                return;
            }

            float acc[E];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < E; j++) {
                acc[j] = 0.0f;
            }
            float denom = 0.0f;
            for (int blk = 0; blk < nblk; blk++) {
                const float mb = pm[row_off + (size_t)blk];
                if (mb == -INFINITY) continue;
                const float w = fast::exp(mb - m_max);
                denom = fma(pl[row_off + (size_t)blk], w, denom);
                const size_t pacc_base = (row_off + (size_t)blk) * (size_t)D + (size_t)(lane * E);
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < E; j++) {
                    acc[j] = fma(pacc[pacc_base + j], w, acc[j]);
                }
            }

            const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < E; j++) {
                out[out_base + j] = T(acc[j] * inv_denom);
            }
        """

        private static let pass1Kernel = MLXFast.metalKernel(
            name: "vmlx_qkv_flash_decode_pass1_v2",
            inputNames: ["q", "kw", "ks", "kb", "vw", "vs", "vb", "meta", "sc"],
            outputNames: ["pm", "pl", "pacc"],
            source: pass1Source,
            header: pass1Header,
            ensureRowContiguous: false)

        private static let pass2Kernel = MLXFast.metalKernel(
            name: "vmlx_qkv_flash_decode_pass2_v2",
            inputNames: ["pm", "pl", "pacc", "meta"],
            outputNames: ["out"],
            source: pass2Source,
            ensureRowContiguous: false)
    #endif

    /// Execute fused Split-KV quantized FlashDecoding attention.
    ///
    /// Caller must verify ``isEligible(queries:quantizedKeys:quantizedValues:mask:groupSize:bits:mode:)``
    /// before invoking.
    public static func attend(
        queries: MLXArray,
        quantizedKeys: (MLXArray, MLXArray, MLXArray?),
        quantizedValues: (MLXArray, MLXArray, MLXArray?),
        scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        groupSize: Int,
        bits: Int
    ) -> MLXArray {
        #if canImport(Metal)
            servedCalls += 1
            let B = queries.dim(0)
            let nQHeads = queries.dim(1)
            let L = queries.dim(2)
            let D = queries.dim(3)
            let nKVHeads = quantizedKeys.0.dim(1)
            let N = quantizedKeys.0.dim(2)
            let gqa = nQHeads / nKVHeads
            let P = gqa * L
            let isCausal: Int32 = {
                if case .causal = mask { return 1 }
                return 0
            }()

            let meta = MLXArray([
                Int32(B), Int32(nQHeads), Int32(nKVHeads),
                Int32(L), Int32(N), isCausal,
            ])
            let scaleArr = MLXArray([scale])

            // Up to 8 simdgroups (256 threads) share one (b, h_kv) head in L1 cache.
            let sgPerTG = min(8, P)
            let tgThreads = sgPerTG * 32
            let pairGroups = (P + sgPerTG - 1) / sgPerTG
            let totalHeadSlots = B * nKVHeads * pairGroups
            let maxBlocksByN = max(1, (N + 63) / 64)
            let desiredBlocks = max(1, (320 + totalHeadSlots - 1) / max(1, totalHeadSlots))
            let nblk = min(128, min(maxBlocksByN, max(desiredBlocks, N >= 32_768 ? 64 : 1)))

            let totalQ = B * nQHeads * L

            let p1 = pass1Kernel(
                [
                    queries,
                    quantizedKeys.0, quantizedKeys.1, quantizedKeys.2!,
                    quantizedValues.0, quantizedValues.1, quantizedValues.2!,
                    meta, scaleArr,
                ],
                template: [("D", D), ("BITS", bits), ("G", groupSize)],
                grid: (B * nKVHeads * tgThreads, nblk, pairGroups),
                threadGroup: (tgThreads, 1, 1),
                outputShapes: [[totalQ, nblk], [totalQ, nblk], [totalQ, nblk, D]],
                outputDTypes: [.float32, .float32, .float32]
            )

            let pass2Meta = MLXArray([Int32(totalQ), Int32(nblk)])
            let p2 = pass2Kernel(
                [p1[0], p1[1], p1[2], pass2Meta],
                template: [("T", queries.dtype), ("D", D)],
                grid: (totalQ * 32, 1, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [[B, nQHeads, L, D]],
                outputDTypes: [queries.dtype]
            )
            return p2[0]
        #else
            fatalError("QuantizedFlashDecodeAttention.attend requires Metal")
        #endif
    }
}
