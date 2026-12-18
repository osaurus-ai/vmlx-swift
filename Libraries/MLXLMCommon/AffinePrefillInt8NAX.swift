// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Full-K-amortized INT8 x INT8 -> INT32 M5+ Metal 4 NAX prefill kernels for:
//   - Bonsai 2-bit Hadamard (`uint8 x uint2b`, `bits = 2, groupSize = 128`, 4-entry LUT decoder)
//   - MLX / JANG Affine 2/3/4/6/8-bit (`groupSize in {32, 64, 128}`, `f16`/`bf16` activations & scales)
//   - Diffusion / Image / Video DiT quantized linears (`MFluxLinear`, `ZImageLinear`, `WanNativeWeights`)
//
// Architecture (matches M5 Max NAX peak INT8 TOPS):
//   - Before the K-loop, 2 threads per weight row scan the compact `(scales, biases)` (`KG = 40..160`
//     elements) to compute `row_max[col] = max_g max(|b|, |b + max_q * s|)` and `inv_row_max = 127 / row_max`.
//   - Inside the `BK = 64` K-loop, every weight group is decoded directly into row-normalized `int8_t`
//     (`Wsh[64 * 80]`, 5 KB TG SRAM). For 2-bit Bonsai, a 4-entry register LUT eliminates all per-weight
//     float math.
//   - ONE single `int32_t` cooperative accumulator `accG` accumulates across the ENTIRE K dimension
//     (`ZERO` inner-loop `accF`, `ZERO` `xsum`, `ZERO` inner-loop `get_multidimensional_index`),
//     folding `float(accG[i]) * (xscale[row] * w_row_scale[col])` ONCE at the end of all K MACs!
//   - Zero-host-sync per-row 2-outlier KL-gate extracts massive outlier channels (`max1 > 10 * mean_abs`)
//     and applies their exact weight dot-product ONCE in the final epilogue (0 inner-loop cost).

import Foundation
import MLX
import MLXFast
import MLXNN

public enum AffinePrefillInt8NAX {
    /// Master toggle (`VMLX_AFFINE_PREFILL_INT8=0` disables and keeps BF16 `qmm_t_nax`).
    public static var enabled: Bool {
        #if canImport(Metal)
        guard JANGTPrefillKernel.usesNAX else { return false }
        guard let raw = RuntimeEnvironment.value("VMLX_AFFINE_PREFILL_INT8") else { return true }
        return !["0", "false", "off", "no"].contains(raw.lowercased())
        #else
        return false
        #endif
    }

    public static var minRows: Int {
        RuntimeEnvironment.value("VMLX_AFFINE_PREFILL_INT8_MIN_ROWS").flatMap(Int.init) ?? 128
    }

    public static var bonsaiMinRows: Int {
        RuntimeEnvironment.value("VMLX_BONSAI_PREFILL_INT8_MIN_ROWS").flatMap(Int.init) ?? 64
    }

    /// Opt-in (`VMLX_AFFINE_MOE_PREFILL_INT8=1`). Clock-matched M5 Max A/B confirmed Cmlx's
    /// sorted `gather_qmm_rhs_nax` with BF16-cast scales beats per-row quantized `routedMatmul`
    /// across `4b g64` (`0.99 ms` vs `1.23 ms`), `4b g32` Gemma 4 (`2.49 ms` vs `2.77 ms`), and
    /// `2b g64` (`1.81 ms` vs `2.30 ms`), so keep default OFF unless explicitly enabled.
    public static var routedEnabled: Bool {
        #if canImport(Metal)
        guard enabled else { return false }
        guard let raw = RuntimeEnvironment.value("VMLX_AFFINE_MOE_PREFILL_INT8") else { return false }
        return ["1", "true", "on", "yes"].contains(raw.lowercased())
        #else
        return false
        #endif
    }

    #if canImport(Metal)
    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static let mppHeader = """
        #include <metal_stdlib>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        """

    private static func metalType(_ dtype: DType) -> String {
        switch dtype {
        case .bfloat16: return "bfloat"
        case .float16: return "half"
        default: return "float"
        }
    }

    // MARK: - 1. Fused Bonsai FWHT + Per-Row INT8 Quantization (1 Launch, 0 BF16 Intermediate)

    /// Single-launch `signs * x -> normalized FWHT(512|1024) -> per-row symmetric INT8`.
    /// - For `width <= 8192`, caches rotated values in `half rot_tg[width]` (<= 16 KB TG SRAM).
    /// - For `8192 < width <= 32768` (e.g. Bonsai-2.5-27B `down_proj` K=17408), runs a 2-pass
    ///   in-SRAM (`sh[BLOCK]` = 4 KB) zero-DRAM-intermediate kernel: pass 1 finds `row_max`,
    ///   pass 2 recomputes FWHT from L1/L2-hot `x` and streams `char4` directly to `xq`.
    private static func bonsaiFusedFWHTRowQuantKernel(
        inDType: DType, blockSize: Int, width: Int
    ) -> MLXFast.MLXFastKernel {
        let inT = metalType(inDType)
        let twoPass = width > 8192
        let name = "vmlx_aff_i8_bonsai_rowfwht_\(twoPass ? "2p_" : "")b\(blockSize)_k\(width)_\(inT)"
        lock.lock()
        if let cached = kernels[name] { lock.unlock(); return cached }
        lock.unlock()
        let scaleLiteral = blockSize == 1024 ? "0.03125f" : "0.04419417382415922f"
        let blocksPerRow = width / blockSize
        let tg = blockSize / 8
        let sgs = tg / 32
        let fwhtLoadAndButterfly = """
              const uint blk_base = b * BLOCK;
              const size_t x_base = row_off + blk_base + tid * 8u;
              const uint s_base = blk_base + tid * 8u;
              float v[8];
              #pragma clang loop unroll(full)
              for (uint k = 0u; k < 8u; ++k) v[k] = float(x[x_base + k]) * signs[s_base + k];
              {
                float a0 = v[0] + v[1], a1 = v[0] - v[1];
                float a2 = v[2] + v[3], a3 = v[2] - v[3];
                float a4 = v[4] + v[5], a5 = v[4] - v[5];
                float a6 = v[6] + v[7], a7 = v[6] - v[7];
                float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
                float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
                v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
                v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
              }
              #pragma clang loop unroll(full)
              for (ushort mask = 1u; mask <= 16u; mask <<= 1u) {
                const bool upper = (lane & mask) != 0u;
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 8u; ++k) {
                  const float peer = simd_shuffle_xor(v[k], mask);
                  v[k] = upper ? (peer - v[k]) : (v[k] + peer);
                }
              }
              #pragma clang loop unroll(full)
              for (uint k = 0u; k < 8u; ++k) sh[sg * 256u + off + k] = v[k];
              threadgroup_barrier(mem_flags::mem_threadgroup);
            """
        let combineExpr: String = blockSize == 1024
            ? """
                  const float a0 = sh[off + k];
                  const float a1 = sh[256u + off + k];
                  const float a2 = sh[512u + off + k];
                  const float a3 = sh[768u + off + k];
                  const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
                  float res = (sg == 0u) ? (b0 + b2) : (sg == 1u) ? (b1 + b3) : (sg == 2u) ? (b0 - b2) : (b1 - b3);
                  res = clamp(res * \(scaleLiteral), -65504.0f, 65504.0f);
              """
            : """
                  const float a0 = sh[off + k];
                  const float a1 = sh[256u + off + k];
                  float res = ((sg == 0u) ? (a0 + a1) : (a0 - a1)) * \(scaleLiteral);
                  res = clamp(res, -65504.0f, 65504.0f);
              """
        let source: String
        if !twoPass {
            source = """
                constexpr uint K = \(width)u;
                constexpr uint BLOCK = \(blockSize)u;
                constexpr uint BPR = \(blocksPerRow)u;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint r = threadgroup_position_in_grid.y;
                if (r >= uint(ROWS)) return;

                alignas(16) threadgroup half rot_tg[K];
                threadgroup float sh[BLOCK];
                threadgroup float sg_max[\(sgs)];
                const size_t row_off = (size_t)r * K;
                const uint off = lane * 8u;
                float row_max = 0.0f;

                for (uint b = 0u; b < BPR; ++b) {
                \(fwhtLoadAndButterfly)
                  #pragma clang loop unroll(full)
                  for (uint k = 0u; k < 8u; ++k) {
                \(combineExpr)
                    rot_tg[blk_base + tid * 8u + k] = half(res);
                    row_max = max(row_max, abs(res));
                  }
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const float sm = simd_max(row_max);
                if (lane == 0u) sg_max[sg] = sm;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float rmax = sg_max[0];
                #pragma clang loop unroll(full)
                for (uint s = 1u; s < \(sgs)u; ++s) rmax = max(rmax, sg_max[s]);
                const float safe_max = max(rmax, 1e-8f);
                const float inv_sc = 127.0f / safe_max;
                if (tid == 0u) xscale[r] = safe_max * (1.0f / 127.0f);

                const threadgroup half4* rh4 = reinterpret_cast<const threadgroup half4*>(rot_tg);
                device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
                constexpr uint K4 = K / 4u;
                for (uint c4 = tid; c4 < K4; c4 += \(tg)u) {
                  dst4[c4] = char4(clamp(rint(float4(rh4[c4]) * inv_sc), -127.0f, 127.0f));
                }
                """
        } else {
            source = """
                constexpr uint K = \(width)u;
                constexpr uint BLOCK = \(blockSize)u;
                constexpr uint BPR = \(blocksPerRow)u;
                const uint tid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint r = threadgroup_position_in_grid.y;
                if (r >= uint(ROWS)) return;

                threadgroup float sh[BLOCK];
                threadgroup float sg_max[\(sgs)];
                const size_t row_off = (size_t)r * K;
                const uint off = lane * 8u;
                float row_max = 0.0f;

                for (uint b = 0u; b < BPR; ++b) {
                \(fwhtLoadAndButterfly)
                  #pragma clang loop unroll(full)
                  for (uint k = 0u; k < 8u; ++k) {
                \(combineExpr)
                    row_max = max(row_max, abs(res));
                  }
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const float sm = simd_max(row_max);
                if (lane == 0u) sg_max[sg] = sm;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float rmax = sg_max[0];
                #pragma clang loop unroll(full)
                for (uint s = 1u; s < \(sgs)u; ++s) rmax = max(rmax, sg_max[s]);
                const float safe_max = max(rmax, 1e-8f);
                const float inv_sc = 127.0f / safe_max;
                if (tid == 0u) xscale[r] = safe_max * (1.0f / 127.0f);

                device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
                for (uint b = 0u; b < BPR; ++b) {
                \(fwhtLoadAndButterfly)
                  float rvals[8];
                  #pragma clang loop unroll(full)
                  for (uint k = 0u; k < 8u; ++k) {
                \(combineExpr)
                    rvals[k] = res;
                  }
                  const uint out4 = (blk_base + tid * 8u) >> 2u;
                  dst4[out4] = char4(clamp(rint(float4(rvals[0], rvals[1], rvals[2], rvals[3]) * inv_sc), -127.0f, 127.0f));
                  dst4[out4 + 1u] = char4(clamp(rint(float4(rvals[4], rvals[5], rvals[6], rvals[7]) * inv_sc), -127.0f, 127.0f));
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                """
        }
        // METAL-ONLY: case 2. Guarded by usesNAX + GPU device at call site.
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: ["x", "signs"],
            outputNames: ["xq", "xscale"],
            source: source,
            ensureRowContiguous: true)
        lock.lock()
        kernels[name] = built
        lock.unlock()
        return built
    }

    static func fusedBonsaiFWHTQuantizeRowInt8(
        _ x2: MLXArray, signs: MLXArray, blockSize: Int
    ) -> (xq: MLXArray, xscale: MLXArray)? {
        guard x2.ndim == 2, (blockSize == 512 || blockSize == 1024),
            signs.dtype == .float32,
            [.bfloat16, .float16, .float32].contains(x2.dtype)
        else { return nil }
        let rows = x2.dim(0), width = x2.dim(1)
        guard rows > 0, width > 0, width <= 32768, width % blockSize == 0, signs.size == width else {
            return nil
        }
        let tg = blockSize / 8
        let k = bonsaiFusedFWHTRowQuantKernel(inDType: x2.dtype, blockSize: blockSize, width: width)
        let outs = k(
            [contiguous(x2), contiguous(signs)],
            template: [("ROWS", rows)],
            grid: (tg, rows, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[rows, width], [rows]],
            outputDTypes: [.int8, .float32])
        return (outs[0], outs[1])
    }

    // MARK: - 2. Per-Row Symmetric INT8 Quantizer with Zero-Host-Sync 4-Outlier KL-Gate

    private static func quantRowsKLGatedKernel(inDType: DType, outlierGuard: Bool) -> MLXFast.MLXFastKernel {
        let inT = metalType(inDType)
        let name = "vmlx_aff_i8_qrow_v2_og\(outlierGuard ? 1 : 0)_\(inT)"
        lock.lock()
        if let cached = kernels[name] { lock.unlock(); return cached }
        lock.unlock()

        let source: String
        if outlierGuard {
            source = """
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint tid = sg * 32u + lane;
                const uint r = threadgroup_position_in_grid.y;
                if (r >= uint(ROWS)) return;

                const uint K = uint(WIDTH);
                const size_t row_off = (size_t)r * K;
                threadgroup float sg_max[4];
                threadgroup uint sg_idx[4];
                threadgroup float sg_sum[4];

                // Pass 1: find max1, idx1, and sum_abs across row.
                float lmax1 = 0.0f;
                uint lidx1 = 0xFFFFu;
                float lsum = 0.0f;
                for (uint c = tid; c < K; c += 128u) {
                  const float af = abs(float(x[row_off + c]));
                  lsum += af;
                  if (af > lmax1) { lmax1 = af; lidx1 = c; }
                }
                const float sm1 = simd_max(lmax1);
                const uint si1 = simd_min((lmax1 == sm1) ? lidx1 : 0xFFFFu);
                const float ss1 = simd_sum(lsum);
                if (lane == 0u) { sg_max[sg] = sm1; sg_idx[sg] = si1; sg_sum[sg] = ss1; }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float sum_abs = sg_sum[0] + sg_sum[1] + sg_sum[2] + sg_sum[3];
                uint o_col[4] = { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu };
                float o_val[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float rem_sum = sum_abs;
                float qmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));

                for (int slot = 0; slot < 4; ++slot) {
                  if (qmax <= 0.0f || K <= uint(slot + 2)) break;
                  const float mean_rest = max(rem_sum - qmax, 0.0f) / float(K - uint(slot + 1));
                  if (qmax <= 10.0f * mean_rest) break;
                  uint best = 0xFFFFu;
                  for (uint s = 0u; s < 4u; ++s) {
                    if (sg_max[s] == qmax) best = min(best, sg_idx[s]);
                  }
                  o_col[slot] = best;
                  o_val[slot] = float(x[row_off + best]);
                  rem_sum = max(rem_sum - qmax, 0.0f);

                  float lmax_next = 0.0f;
                  uint lidx_next = 0xFFFFu;
                  for (uint c = tid; c < K; c += 128u) {
                    if (c == o_col[0] || c == o_col[1] || c == o_col[2] || c == o_col[3]) continue;
                    const float af = abs(float(x[row_off + c]));
                    if (af > lmax_next) { lmax_next = af; lidx_next = c; }
                  }
                  const float sm_n = simd_max(lmax_next);
                  const uint si_n = simd_min((lmax_next == sm_n) ? lidx_next : 0xFFFFu);
                  if (lane == 0u) { sg_max[sg] = sm_n; sg_idx[sg] = si_n; }
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                  qmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
                }

                const float safe_max = max(qmax, 1e-8f);
                const float inv_sc = 127.0f / safe_max;
                if (tid == 0u) {
                  xscale[r] = safe_max * (1.0f / 127.0f);
                  for (uint j = 0u; j < 4u; ++j) {
                    out_col[(size_t)r * 4u + j] = ushort(o_col[j]);
                    out_val[(size_t)r * 4u + j] = o_val[j];
                  }
                }
                const uint K4 = K >> 2u;
                device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
                const bool has_out = (o_col[0] != 0xFFFFu);
                for (uint c4 = tid; c4 < K4; c4 += 128u) {
                  const uint base = c4 << 2u;
                  float4 fv = float4(
                      float(x[row_off + base + 0u]), float(x[row_off + base + 1u]),
                      float(x[row_off + base + 2u]), float(x[row_off + base + 3u]));
                  if (has_out) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                      const uint oc = o_col[j];
                      if (oc == base + 0u) fv.x = 0.0f;
                      if (oc == base + 1u) fv.y = 0.0f;
                      if (oc == base + 2u) fv.z = 0.0f;
                      if (oc == base + 3u) fv.w = 0.0f;
                    }
                  }
                  dst4[c4] = char4(clamp(rint(fv * inv_sc), -127.0f, 127.0f));
                }
                """
        } else {
            source = """
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint tid = sg * 32u + lane;
                const uint r = threadgroup_position_in_grid.y;
                if (r >= uint(ROWS)) return;

                const uint K = uint(WIDTH);
                const uint K4 = K >> 2u;
                const size_t row_off = (size_t)r * K;
                threadgroup float sg_max[4];

                float lmax = 0.0f;
                for (uint c4 = tid; c4 < K4; c4 += 128u) {
                  const uint base = c4 << 2u;
                  const float v0 = abs(float(x[row_off + base + 0u]));
                  const float v1 = abs(float(x[row_off + base + 1u]));
                  const float v2 = abs(float(x[row_off + base + 2u]));
                  const float v3 = abs(float(x[row_off + base + 3u]));
                  lmax = max(lmax, max(max(v0, v1), max(v2, v3)));
                }
                const float sm = simd_max(lmax);
                if (lane == 0u) sg_max[sg] = sm;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
                const float safe_max = max(rmax, 1e-8f);
                const float inv_sc = 127.0f / safe_max;
                if (tid == 0u) xscale[r] = safe_max * (1.0f / 127.0f);

                device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
                for (uint c4 = tid; c4 < K4; c4 += 128u) {
                  const uint base = c4 << 2u;
                  float4 fv = float4(
                      float(x[row_off + base + 0u]), float(x[row_off + base + 1u]),
                      float(x[row_off + base + 2u]), float(x[row_off + base + 3u]));
                  dst4[c4] = char4(clamp(rint(fv * inv_sc), -127.0f, 127.0f));
                }
                """
        }

        let outputs = outlierGuard ? ["xq", "xscale", "out_col", "out_val"] : ["xq", "xscale"]
        // METAL-ONLY: case 2. Guarded by usesNAX + GPU device at call site.
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: ["x"],
            outputNames: outputs,
            source: source,
            ensureRowContiguous: true)
        lock.lock()
        kernels[name] = built
        lock.unlock()
        return built
    }

    static func quantizeRowsInt8KLGated(
        _ x2: MLXArray, outlierGuard: Bool
    ) -> (xq: MLXArray, xscale: MLXArray, outCol: MLXArray?, outVal: MLXArray?)? {
        guard x2.ndim == 2, [.bfloat16, .float16, .float32].contains(x2.dtype) else { return nil }
        let rows = x2.dim(0), width = x2.dim(1)
        guard rows > 0, width > 0, width % 64 == 0, width <= 65535 else { return nil }
        let k = quantRowsKLGatedKernel(inDType: x2.dtype, outlierGuard: outlierGuard)
        if outlierGuard {
            let outs = k(
                [contiguous(x2)],
                template: [("ROWS", rows), ("WIDTH", width)],
                grid: (128, rows, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[rows, width], [rows], [rows, 4], [rows, 4]],
                outputDTypes: [.int8, .float32, .uint16, .float32])
            return (outs[0], outs[1], outs[2], outs[3])
        } else {
            let outs = k(
                [contiguous(x2)],
                template: [("ROWS", rows), ("WIDTH", width)],
                grid: (128, rows, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[rows, width], [rows]],
                outputDTypes: [.int8, .float32])
            return (outs[0], outs[1], nil, nil)
        }
    }

    // MARK: - 2. Row-Normalized Int8 Weight Decoders (`bits = 2, 3, 4, 6, 8`, 32 weights/thread)

    /// Decodes 32 packed affine weights at `k_off` in row `wrow` into row-normalized `int8_t`
    /// (`round((q * sc + bi) * inv_row_max)`).
    /// - `bits == 2` (Bonsai!): computes a 4-entry `int8_t lut[4]` ONCE per 32 weights (0 floats/weight!).
    /// - `bits == 3, 4, 6, 8`: computes `gs_sc = sc * inv_row_max`, `gs_bi = bi * inv_row_max` ONCE.
    private static func decodeWeightsHelper(bits: Int) -> String {
        switch bits {
        case 2:
            return """
                static inline void aff_dec32_norm_i8(
                    const device uint32_t* wrow, uint k_off, float sc, float bi, float inv_rmax,
                    threadgroup int8_t* dst
                ) {
                  const float gs = sc * inv_rmax;
                  const float gb = bi * inv_rmax;
                  const int8_t l0 = int8_t(clamp(rint(gb), -127.0f, 127.0f));
                  const int8_t l1 = int8_t(clamp(rint(gb + gs), -127.0f, 127.0f));
                  const int8_t l2 = int8_t(clamp(rint(fma(2.0f, gs, gb)), -127.0f, 127.0f));
                  const int8_t l3 = int8_t(clamp(rint(fma(3.0f, gs, gb)), -127.0f, 127.0f));
                  const int8_t lut[4] = { l0, l1, l2, l3 };
                  const device uint2* w2 = reinterpret_cast<const device uint2*>(wrow + (k_off >> 4u));
                  const uint2 ww = w2[0];
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst);
                  const uint a = ww.x;
                  d4[0] = char4(lut[(a >> 0u) & 3u], lut[(a >> 2u) & 3u], lut[(a >> 4u) & 3u], lut[(a >> 6u) & 3u]);
                  d4[1] = char4(lut[(a >> 8u) & 3u], lut[(a >> 10u) & 3u], lut[(a >> 12u) & 3u], lut[(a >> 14u) & 3u]);
                  d4[2] = char4(lut[(a >> 16u) & 3u], lut[(a >> 18u) & 3u], lut[(a >> 20u) & 3u], lut[(a >> 22u) & 3u]);
                  d4[3] = char4(lut[(a >> 24u) & 3u], lut[(a >> 26u) & 3u], lut[(a >> 28u) & 3u], lut[(a >> 30u) & 3u]);
                  const uint b = ww.y;
                  d4[4] = char4(lut[(b >> 0u) & 3u], lut[(b >> 2u) & 3u], lut[(b >> 4u) & 3u], lut[(b >> 6u) & 3u]);
                  d4[5] = char4(lut[(b >> 8u) & 3u], lut[(b >> 10u) & 3u], lut[(b >> 12u) & 3u], lut[(b >> 14u) & 3u]);
                  d4[6] = char4(lut[(b >> 16u) & 3u], lut[(b >> 18u) & 3u], lut[(b >> 20u) & 3u], lut[(b >> 22u) & 3u]);
                  d4[7] = char4(lut[(b >> 24u) & 3u], lut[(b >> 26u) & 3u], lut[(b >> 28u) & 3u], lut[(b >> 30u) & 3u]);
                }

                static inline float aff_exact_w(const device uint32_t* wrow, float sc, float bi, uint col_k) {
                  const uint q = (wrow[col_k >> 4u] >> ((col_k & 15u) * 2u)) & 3u;
                  return fma(float(q), sc, bi);
                }
                """
        case 3:
            return """
                static inline void aff_dec32_norm_i8(
                    const device uint32_t* wrow, uint k_off, float sc, float bi, float inv_rmax,
                    threadgroup int8_t* dst
                ) {
                  const float gs = sc * inv_rmax;
                  const float gb = bi * inv_rmax;
                  int8_t lut[8];
                  #pragma clang loop unroll(full)
                  for (int q = 0; q < 8; ++q) lut[q] = int8_t(clamp(rint(fma(float(q), gs, gb)), -127.0f, 127.0f));
                  const device uint32_t* p = wrow + ((k_off >> 5u) * 3u);
                  const uint w0 = p[0], w1 = p[1], w2 = p[2];
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst);
                  d4[0] = char4(lut[(w0 >> 0u) & 7u], lut[(w0 >> 3u) & 7u], lut[(w0 >> 6u) & 7u], lut[(w0 >> 9u) & 7u]);
                  d4[1] = char4(lut[(w0 >> 12u) & 7u], lut[(w0 >> 15u) & 7u], lut[(w0 >> 18u) & 7u], lut[(w0 >> 21u) & 7u]);
                  d4[2] = char4(lut[(w0 >> 24u) & 7u], lut[(w0 >> 27u) & 7u], lut[((w0 >> 30u) | (w1 << 2u)) & 7u], lut[(w1 >> 1u) & 7u]);
                  d4[3] = char4(lut[(w1 >> 4u) & 7u], lut[(w1 >> 7u) & 7u], lut[(w1 >> 10u) & 7u], lut[(w1 >> 13u) & 7u]);
                  d4[4] = char4(lut[(w1 >> 16u) & 7u], lut[(w1 >> 19u) & 7u], lut[(w1 >> 22u) & 7u], lut[(w1 >> 25u) & 7u]);
                  d4[5] = char4(lut[(w1 >> 28u) & 7u], lut[((w1 >> 31u) | (w2 << 1u)) & 7u], lut[(w2 >> 2u) & 7u], lut[(w2 >> 5u) & 7u]);
                  d4[6] = char4(lut[(w2 >> 8u) & 7u], lut[(w2 >> 11u) & 7u], lut[(w2 >> 14u) & 7u], lut[(w2 >> 17u) & 7u]);
                  d4[7] = char4(lut[(w2 >> 20u) & 7u], lut[(w2 >> 23u) & 7u], lut[(w2 >> 26u) & 7u], lut[(w2 >> 29u) & 7u]);
                }

                static inline float aff_exact_w(const device uint32_t* wrow, float sc, float bi, uint col_k) {
                  const uint blk = col_k >> 5u;
                  const uint bit_pos = (col_k & 31u) * 3u;
                  const uint wi = bit_pos >> 5u;
                  const uint sh = bit_pos & 31u;
                  const device uint32_t* p = wrow + blk * 3u;
                  uint q = (p[wi] >> sh) & 7u;
                  if (sh > 29u) q |= (p[wi + 1u] << (32u - sh)) & 7u;
                  return fma(float(q), sc, bi);
                }
                """
        case 4:
            return """
                static inline void aff_dec32_norm_i8(
                    const device uint32_t* wrow, uint k_off, float sc, float bi, float inv_rmax,
                    threadgroup int8_t* dst
                ) {
                  const float gs = sc * inv_rmax;
                  const float gb = bi * inv_rmax;
                  int8_t lut[16];
                  #pragma clang loop unroll(full)
                  for (int q = 0; q < 16; ++q) lut[q] = int8_t(clamp(rint(fma(float(q), gs, gb)), -127.0f, 127.0f));
                  const device uint4* w4 = reinterpret_cast<const device uint4*>(wrow + (k_off >> 3u));
                  const uint4 ww = w4[0];
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst);
                  const uint words[4] = { ww.x, ww.y, ww.z, ww.w };
                  #pragma clang loop unroll(full)
                  for (uint p = 0u; p < 4u; ++p) {
                    const uint a = words[p];
                    d4[p * 2u + 0u] = char4(lut[(a >> 0u) & 15u], lut[(a >> 4u) & 15u], lut[(a >> 8u) & 15u], lut[(a >> 12u) & 15u]);
                    d4[p * 2u + 1u] = char4(lut[(a >> 16u) & 15u], lut[(a >> 20u) & 15u], lut[(a >> 24u) & 15u], lut[(a >> 28u) & 15u]);
                  }
                }

                static inline float aff_exact_w(const device uint32_t* wrow, float sc, float bi, uint col_k) {
                  const uint q = (wrow[col_k >> 3u] >> ((col_k & 7u) * 4u)) & 15u;
                  return fma(float(q), sc, bi);
                }
                """
        case 6:
            return """
                static inline void aff_dec32_norm_i8(
                    const device uint32_t* wrow, uint k_off, float sc, float bi, float inv_rmax,
                    threadgroup int8_t* dst
                ) {
                  const float gs = sc * inv_rmax;
                  const float gb = bi * inv_rmax;
                  const device uint32_t* p = wrow + ((k_off >> 4u) * 3u);
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst);
                  #pragma clang loop unroll(full)
                  for (uint h = 0u; h < 2u; ++h) {
                    const uint w0 = p[h * 3u + 0u], w1 = p[h * 3u + 1u], w2 = p[h * 3u + 2u];
                    float4 v0 = fma(float4((w0 >> 0u) & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u), gs, gb);
                    float4 v1 = fma(float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u), gs, gb);
                    float4 v2 = fma(float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u), gs, gb);
                    float4 v3 = fma(float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u), gs, gb);
                    d4[h * 4u + 0u] = char4(clamp(rint(v0), -127.0f, 127.0f));
                    d4[h * 4u + 1u] = char4(clamp(rint(v1), -127.0f, 127.0f));
                    d4[h * 4u + 2u] = char4(clamp(rint(v2), -127.0f, 127.0f));
                    d4[h * 4u + 3u] = char4(clamp(rint(v3), -127.0f, 127.0f));
                  }
                }

                static inline float aff_exact_w(const device uint32_t* wrow, float sc, float bi, uint col_k) {
                  const uint blk = col_k >> 4u;
                  const uint bit_pos = (col_k & 15u) * 6u;
                  const uint wi = bit_pos >> 5u;
                  const uint sh = bit_pos & 31u;
                  const device uint32_t* p = wrow + blk * 3u;
                  uint q = (p[wi] >> sh) & 63u;
                  if (sh > 26u) q |= (p[wi + 1u] << (32u - sh)) & 63u;
                  return fma(float(q), sc, bi);
                }
                """
        case 8:
            return """
                static inline void aff_dec32_norm_i8(
                    const device uint32_t* wrow, uint k_off, float sc, float bi, float inv_rmax,
                    threadgroup int8_t* dst
                ) {
                  const float gs = sc * inv_rmax;
                  const float gb = bi * inv_rmax;
                  const device uchar4* w4 = reinterpret_cast<const device uchar4*>(wrow + (k_off >> 2u));
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(dst);
                  #pragma clang loop unroll(full)
                  for (uint p = 0u; p < 8u; ++p) {
                    d4[p] = char4(clamp(rint(fma(float4(w4[p]), gs, gb)), -127.0f, 127.0f));
                  }
                }

                static inline float aff_exact_w(const device uint32_t* wrow, float sc, float bi, uint col_k) {
                  const uint q = (wrow[col_k >> 2u] >> ((col_k & 3u) * 8u)) & 255u;
                  return fma(float(q), sc, bi);
                }
                """
        default:
            preconditionFailure("AffinePrefillInt8NAX: unsupported bits \(bits)")
        }
    }

    // MARK: - 3. Full-K-Amortized `BK = 64` Single-Accumulator INT8 NAX GEMM

    private static func gemmKernelSource(
        bits: Int, groupSize: Int, outType: String, outlierGuard: Bool, routed: Bool
    ) -> String {
        let maxQ = Float((1 << bits) - 1)
        let tileSetup: String
        if routed {
            tileSetup = """
                const int EXPERTS = meta[3], SEGMENTS = meta[4];
                if (int(tid.y) >= tile_offsets[SEGMENTS]) return;
                int seg_lo = 0, seg_hi = SEGMENTS;
                while (seg_lo < seg_hi) {
                  const int mid = (seg_lo + seg_hi) / 2;
                  if (tile_offsets[mid + 1] <= int(tid.y)) seg_lo = mid + 1; else seg_hi = mid;
                }
                const int y_row = expert_offsets[seg_lo] + (int(tid.y) - tile_offsets[seg_lo]) * BM;
                const int row_end = expert_offsets[seg_lo + 1];
                const int y_col = int(tid.x) * BN;
                const int tgp_bm = min(BM, row_end - y_row);
                const int tgp_bn = min(BN, N - y_col);
                const uint exp_idx = indices[y_row];
                if (exp_idx >= uint(EXPERTS)) {
                  for (int q = int(ltid); q < tgp_bm * tgp_bn; q += 128) {
                    y[(size_t)(y_row + q / tgp_bn) * (size_t)N + (size_t)(y_col + q % tgp_bn)] =
                        \(outType)(as_type<float>(0x7fc00000u));
                  }
                  return;
                }
                const size_t w_exp_base = (size_t)exp_idx * (size_t)N;
                """
        } else {
            tileSetup = """
                const int y_row = int(tid.y) * BM;
                const int y_col = int(tid.x) * BN;
                const int tgp_bm = min(BM, M - y_row);
                const int tgp_bn = min(BN, N - y_col);
                if (tgp_bm <= 0 || tgp_bn <= 0) return;
                const size_t w_exp_base = 0;
                """
        }

        // Register-fed `16x64x32` NAX pipeline (`BM=64, BN=64, BK=64`, double-buffered `Wsh[2]`):
        // zero-stall `ct_a` register prefetch + 1 barrier per K-step + zero `get_multidimensional_index`
        // epilogue, while accumulating ONE `int32_t` `ct_c` across the ENTIRE K dimension (1 float scale
        // multiply + rare 4-outlier KL-gate at end) for BOTH dense and expert-sorted routed MoE.
        let regOutlier = outlierGuard
            ? """
              const size_t obase = (size_t)gr * 4u;
              if (out_col[obase] != 0xFFFFu) {
                const size_t wc_idx = w_exp_base + (size_t)gc;
                const device uint32_t* wr = weight + wc_idx * row_words;
                #pragma clang loop unroll(full)
                for (uint oj = 0u; oj < 4u; ++oj) {
                  const uint oc = out_col[obase + oj];
                  if (oc == 0xFFFFu) break;
                  const size_t so = wc_idx * (size_t)KG + (size_t)(oc / \(groupSize)u);
                  val = fma(out_val[obase + oj],
                            aff_exact_w(wr, float(scales[so]), float(biases[so]), oc), val);
                }
              }
              """
            : ""
        return """
            constexpr int BM = 64, BN = 64, BK = 64, PAD = 80;
            const int M = meta[0], N = meta[1], K = meta[2];
            const int KG = K / \(groupSize);
            const uint3 tid = threadgroup_position_in_grid;
            const uint sgi = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint ltid = sgi * 32u + lane;

            \(tileSetup)

            alignas(16) threadgroup int8_t Wsh[2][BN * PAD];  // 10 KB double-buffered TG SRAM
            threadgroup float w_row_sc[BN];

            const uint bi = ltid >> 1u;
            const uint hf = ltid & 1u;
            const bool w_ok = int(bi) < tgp_bn;
            const size_t row_words = ((size_t)K * \(bits)u) >> 5u;
            const size_t w_row_idx = w_exp_base + (size_t)(y_col + int(bi));
            const device uint32_t* wrow = w_ok ? (weight + w_row_idx * row_words) : weight;
            const size_t s_row_base = w_ok ? (w_row_idx * (size_t)KG) : 0;

            float my_rmax = 0.0f;
            if (w_ok) {
              for (uint g = hf; g < uint(KG); g += 2u) {
                const float s = float(scales[s_row_base + g]);
                const float b = float(biases[s_row_base + g]);
                my_rmax = max(my_rmax, max(abs(b), abs(fma(\(maxQ)f, s, b))));
              }
            }
            const float rmax = max(max(my_rmax, simd_shuffle_xor(my_rmax, 1u)), 1e-8f);
            const float inv_rmax = 127.0f / rmax;
            if (hf == 0u) w_row_sc[bi] = rmax * (1.0f / 127.0f);

            // Prologue: decode k0 = 0 into Wsh[0]
            {
              threadgroup int8_t* dst0 = Wsh[0] + bi * PAD + hf * 32u;
              if (w_ok) {
                const uint k_off = hf * 32u;
                const uint g = k_off / \(groupSize)u;
                aff_dec32_norm_i8(wrow, k_off, float(scales[s_row_base + g]), float(biases[s_row_base + g]), inv_rmax, dst0);
              } else {
                threadgroup ulong* z = reinterpret_cast<threadgroup ulong*>(dst0);
                z[0] = 0ul; z[1] = 0ul; z[2] = 0ul; z[3] = 0ul;
              }
            }

            // Register-fed `16x64x32` fragment coordinates (`BaseNAXFrag::get_coord()`):
            const int sm = int(sgi) * 16;
            const int sg_rows = min(16, tgp_bm - sm);
            const ushort qid = lane >> 2u;
            const int fm = int((qid & 4u) | ((lane >> 1u) & 3u));
            const int fn = int(((qid & 2u) | (lane & 1u)) * 4u);
            const int r0 = min(y_row + sm + fm, M - 1);
            const int r1 = min(y_row + sm + fm + 8, M - 1);
            const device int8_t* x0 = x + (size_t)r0 * (size_t)K + fn;
            const device int8_t* x1 = x + (size_t)r1 * (size_t)K + fn;

            uint a_lo0 = 0u, a_hi0 = 0u, a_lo1 = 0u, a_hi1 = 0u;
            if (sg_rows > 0) {
              a_lo0 = *reinterpret_cast<const device uint*>(x0);
              a_hi0 = *reinterpret_cast<const device uint*>(x0 + 16);
              a_lo1 = *reinterpret_cast<const device uint*>(x1);
              a_hi1 = *reinterpret_cast<const device uint*>(x1 + 16);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            constexpr auto desc = matmul2d_descriptor(
                16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> gemm_op;
            using b_extents = extents<int, 32, 64>;
            using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
            auto ct_a = gemm_op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
            auto ct_c = gemm_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
            #pragma clang loop unroll(full)
            for (short i = 0; i < 32; ++i) ct_c[i] = 0;

            int buf = 0;
            for (int k0 = 0; k0 < K; k0 += BK) {
              const int next_k = k0 + BK;
              const int nbuf = buf ^ 1;
              if (next_k < K) {
                threadgroup int8_t* dstN = Wsh[nbuf] + bi * PAD + hf * 32u;
                if (w_ok) {
                  const uint k_off = uint(next_k) + hf * 32u;
                  const uint g = k_off / \(groupSize)u;
                  aff_dec32_norm_i8(wrow, k_off, float(scales[s_row_base + g]), float(biases[s_row_base + g]), inv_rmax, dstN);
                } else {
                  threadgroup ulong* z = reinterpret_cast<threadgroup ulong*>(dstN);
                  z[0] = 0ul; z[1] = 0ul; z[2] = 0ul; z[3] = 0ul;
                }
              }
              if (sg_rows > 0) {
                threadgroup int8_t* ws = Wsh[buf];
                #pragma clang loop unroll(full)
                for (short s = 0; s < 2; ++s) {
                  const int kn = (s == 0) ? (k0 + 32) : (next_k < K ? next_k : k0);
                  const uint n_lo0 = *reinterpret_cast<const device uint*>(x0 + kn);
                  const uint n_hi0 = *reinterpret_cast<const device uint*>(x0 + kn + 16);
                  const uint n_lo1 = *reinterpret_cast<const device uint*>(x1 + kn);
                  const uint n_hi1 = *reinterpret_cast<const device uint*>(x1 + kn + 16);
                  const char4 c_lo0 = as_type<char4>(a_lo0);
                  const char4 c_hi0 = as_type<char4>(a_hi0);
                  const char4 c_lo1 = as_type<char4>(a_lo1);
                  const char4 c_hi1 = as_type<char4>(a_hi1);
                  #pragma clang loop unroll(full)
                  for (short c = 0; c < 4; ++c) {
                    ct_a[0 + c] = c_lo0[c];
                    ct_a[4 + c] = c_lo1[c];
                    ct_a[8 + c] = c_hi0[c];
                    ct_a[12 + c] = c_hi1[c];
                  }
                  b_tensor tB(ws + 32 * s, b_extents(), array<int, 2>{1, PAD});
                  gemm_op.run(ct_a, tB, ct_c);
                  a_lo0 = n_lo0; a_hi0 = n_hi0; a_lo1 = n_lo1; a_hi1 = n_hi1;
                }
              }
              if (next_k < K) threadgroup_barrier(mem_flags::mem_threadgroup);
              buf = nbuf;
            }

            if (sg_rows > 0) {
              const float xsc0 = xscale[r0];
              const float xsc1 = xscale[r1];
              const bool v0 = (sm + fm) < tgp_bm;
              const bool v1 = (sm + fm + 8) < tgp_bm;
              #pragma clang loop unroll(full)
              for (int n = 0; n < 4; ++n) {
                #pragma clang loop unroll(full)
                for (int e = 0; e < 4; ++e) {
                  const int lc = n * 16 + fn + e;
                  if (lc < tgp_bn) {
                    const int gc = y_col + lc;
                    const float wsc = w_row_sc[lc];
                    if (v0) {
                      const int gr = r0;
                      float val = float(ct_c[n * 8 + e]) * (xsc0 * wsc);
                      \(regOutlier)
                      y[(size_t)gr * (size_t)N + (size_t)gc] = \(outType)(val);
                    }
                    if (v1) {
                      const int gr = r1;
                      float val = float(ct_c[n * 8 + 4 + e]) * (xsc1 * wsc);
                      \(regOutlier)
                      y[(size_t)gr * (size_t)N + (size_t)gc] = \(outType)(val);
                    }
                  }
                }
              }
            }
            """
    }

    private static func gemmKernel(
        bits: Int, groupSize: Int, scaleDType: DType, outDType: DType,
        outlierGuard: Bool, routed: Bool
    ) -> MLXFast.MLXFastKernel {
        let outT = metalType(outDType)
        let scT = metalType(scaleDType)
        let name = "vmlx_aff_i8_reg16x64_v5_b\(bits)_g\(groupSize)_og\(outlierGuard ? 1 : 0)_rt\(routed ? 1 : 0)_\(scT)_\(outT)"
        lock.lock()
        if let cached = kernels[name] { lock.unlock(); return cached }
        lock.unlock()
        let header = mppHeader + decodeWeightsHelper(bits: bits) + "\n"
        var inputs = ["x", "xscale", "weight", "scales", "biases", "meta"]
        if outlierGuard { inputs.append(contentsOf: ["out_col", "out_val"]) }
        if routed { inputs.append(contentsOf: ["indices", "expert_offsets", "tile_offsets"]) }
        // METAL-ONLY: case 2. Guarded by usesNAX + GPU device at call site.
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: inputs,
            outputNames: ["y"],
            source: gemmKernelSource(
                bits: bits, groupSize: groupSize, outType: outT,
                outlierGuard: outlierGuard, routed: routed),
            header: header,
            ensureRowContiguous: false)
        lock.lock()
        kernels[name] = built
        lock.unlock()
        return built
    }
    #endif

    // MARK: - 4. Public Entry Points (Bonsai, Dense Affine, Routed Affine MoE)

    /// Full-K-amortized Bonsai `uint8 x uint2b` (`HadamardQuantizedLinear` / `HadamardProjectionGroup`).
    public static func bonsaiMatmul(
        _ input: MLXArray,
        signs: MLXArray,
        blockSize: Int,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        groupSize: Int,
        bits: Int
    ) -> MLXArray? {
        #if canImport(Metal)
        guard enabled,
            !CompiledDecodeTrace.isActive,
            Device.defaultDevice().deviceType == .gpu,
            bits == 2, groupSize == 128,
            (input.dtype == .bfloat16 || input.dtype == .float16),
            (scales.dtype == .float16 || scales.dtype == .bfloat16),
            biases.dtype == scales.dtype,
            weight.dtype == .uint32, weight.ndim == 2
        else { return nil }
        let k = input.dim(-1)
        let n = weight.dim(0)
        guard k > 0, n > 0, k % groupSize == 0, k <= 65535 else { return nil }
        let m = input.size / k
        guard m >= bonsaiMinRows else { return nil }
        let lead = Array(input.shape.dropLast())
        let x2 = input.reshaped(m, k)
        let xq: MLXArray
        let xscale: MLXArray
        if let fused = fusedBonsaiFWHTQuantizeRowInt8(x2, signs: signs, blockSize: blockSize) {
            xq = fused.xq
            xscale = fused.xscale
        } else {
            let rotated = jangHadamardActivation(x2, signs: signs, blockSize: blockSize)
            guard let q = quantizeRowsInt8KLGated(rotated, outlierGuard: false) else { return nil }
            xq = q.xq
            xscale = q.xscale
        }
        let meta = MLXArray([Int32(m), Int32(n), Int32(k)])
        let kern = gemmKernel(
            bits: 2, groupSize: 128, scaleDType: scales.dtype, outDType: input.dtype,
            outlierGuard: false, routed: false)
        let y = kern(
            [xq, xscale, contiguous(weight), contiguous(scales), contiguous(biases), meta],
            grid: (((n + 63) / 64) * 128, (m + 63) / 64, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [input.dtype])[0]
        return y.reshaped(lead + [n])
        #else
        return nil
        #endif
    }

    /// Dense full-K-amortized KL-gated INT8 x INT8 -> INT32 M5 NAX matmul for MLX / JANG Affine
    /// 2/3/4/6/8-bit (`groupSize in {32, 64, 128}`).
    public static func matmul(
        _ x: MLXArray,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        groupSize: Int,
        bits: Int,
        outlierGuard: Bool = true,
        minRowsOverride: Int? = nil
    ) -> MLXArray? {
        #if canImport(Metal)
        guard enabled,
            !CompiledDecodeTrace.isActive,
            Device.defaultDevice().deviceType == .gpu,
            [2, 3, 4, 6, 8].contains(bits),
            [32, 64, 128].contains(groupSize),
            (x.dtype == .bfloat16 || x.dtype == .float16),
            (scales.dtype == .float16 || scales.dtype == .bfloat16),
            biases.dtype == scales.dtype,
            weight.dtype == .uint32, weight.ndim == 2
        else { return nil }
        let k = x.dim(-1)
        let n = weight.dim(0)
        guard k > 0, n > 0, k % 64 == 0, k % groupSize == 0, k <= 65535,
            weight.dim(1) == (k * bits) / 32,
            scales.shape == [n, k / groupSize],
            biases.shape == scales.shape
        else { return nil }
        let m = x.size / k
        guard m >= (minRowsOverride ?? minRows) else { return nil }
        let lead = Array(x.shape.dropLast())
        let x2 = x.reshaped(m, k)
        guard let q = quantizeRowsInt8KLGated(x2, outlierGuard: outlierGuard) else { return nil }
        let meta = MLXArray([Int32(m), Int32(n), Int32(k)])
        let kern = gemmKernel(
            bits: bits, groupSize: groupSize, scaleDType: scales.dtype, outDType: x.dtype,
            outlierGuard: outlierGuard, routed: false)
        var args = [q.xq, q.xscale, contiguous(weight), contiguous(scales), contiguous(biases), meta]
        if outlierGuard, let oc = q.outCol, let ov = q.outVal {
            args.append(contentsOf: [oc, ov])
        }
        let y = kern(
            args,
            grid: (((n + 63) / 64) * 128, (m + 63) / 64, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [x.dtype])[0]
        return y.reshaped(lead + [n])
        #else
        return nil
        #endif
    }

    /// Expert-sorted full-K-amortized KL-gated INT8 NAX matmul for Affine MoE prefill (`SwitchLayers.swift`).
    static func routedMatmul(
        _ xSorted: MLXArray,
        sortedIndices: MLXArray,
        plan: JANGTPrefillKernel.ExpertTilePlan,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        groupSize: Int,
        bits: Int,
        outlierGuard: Bool = true,
        preQuantized: (xq: MLXArray, xscale: MLXArray, outCol: MLXArray?, outVal: MLXArray?)? = nil
    ) -> MLXArray? {
        #if canImport(Metal)
        guard routedEnabled,
            !CompiledDecodeTrace.isActive,
            Device.defaultDevice().deviceType == .gpu,
            plan.tileRows == 64,
            [2, 3, 4, 6, 8].contains(bits),
            [32, 64, 128].contains(groupSize),
            (xSorted.dtype == .bfloat16 || xSorted.dtype == .float16),
            (scales.dtype == .float16 || scales.dtype == .bfloat16),
            biases.dtype == scales.dtype,
            weight.dtype == .uint32, weight.ndim == 3
        else { return nil }
        let k = xSorted.dim(-1)
        let m = xSorted.size / k
        let experts = weight.dim(0), n = weight.dim(1)
        guard m >= 64, k > 0, n > 0, k % 64 == 0, k % groupSize == 0, k <= 65535,
            weight.dim(2) == (k * bits) / 32,
            scales.shape == [experts, n, k / groupSize],
            biases.shape == scales.shape,
            sortedIndices.size == m
        else { return nil }
        let x2 = xSorted.reshaped(m, k)
        let q: (xq: MLXArray, xscale: MLXArray, outCol: MLXArray?, outVal: MLXArray?)
        if let preQuantized {
            guard preQuantized.xq.dtype == .int8,
                preQuantized.xq.shape == [m, k],
                preQuantized.xscale.shape == [m],
                (!outlierGuard || (preQuantized.outCol != nil && preQuantized.outVal != nil))
            else { return nil }
            q = preQuantized
        } else {
            guard let freshlyQuantized = quantizeRowsInt8KLGated(x2, outlierGuard: outlierGuard) else {
                return nil
            }
            q = freshlyQuantized
        }
        let idxU32 = contiguous(sortedIndices.reshaped(m).asType(.uint32))
        let meta = MLXArray([Int32(m), Int32(n), Int32(k), Int32(experts), Int32(plan.segments)])
        let kern = gemmKernel(
            bits: bits, groupSize: groupSize, scaleDType: scales.dtype, outDType: xSorted.dtype,
            outlierGuard: outlierGuard, routed: true)
        var args = [q.xq, q.xscale, contiguous(weight), contiguous(scales), contiguous(biases), meta]
        if outlierGuard, let oc = q.outCol, let ov = q.outVal {
            args.append(contentsOf: [oc, ov])
        }
        args.append(contentsOf: [idxU32, plan.starts, plan.tiles])
        return kern(
            args,
            grid: (((n + 63) / 64) * 128, (m + 63) / 64 + plan.segments, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [xSorted.dtype])[0]
        #else
        return nil
        #endif
    }
}
