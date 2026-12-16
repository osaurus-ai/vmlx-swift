// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast

/// DeepSeek-V4.1 indexed prefill attention on the M5 matrix units (opt-in; not bit-identical to the heads-16 kernel).
///
/// DeepSeek-V4.1 has ONE key/value head (keys == values, 512 wide) and 64 query heads, and every query row has its own
/// key list: its 128 window rows, then its top-k compressed pool rows. So per query token the attention is a small
/// GEMM pair with the heads as the M dimension: S = Q_t (heads x 512) . K_t^T (512 x keys), softmax over the keys with
/// the per-head sink, O = P . K_t. This kernel runs that per token on NAX fragments, with the schedule of MLX's own
/// head-dim-split NAX attention (`steel_attention_nax.h`, attention_nax_dsplit: 2 x 4 simdgroups, 16 rows x 128
/// columns each, partial scores exchanged through threadgroup memory and summed in a fixed order, online fp32 softmax,
/// P kept fp32 into P.V): one threadgroup per (token, 32-head block). The key rows are read IN PLACE by index from the
/// window rows and the dense pool (no gather, no fp32 copy): a 32-key block's row table is built once in threadgroup
/// memory, each lane reads its fragment elements from its rows. Invisible keys (window rows before the first, picks
/// that are invalid or whose summarized window has not ended) load zeros and are masked to -inf; a block with no
/// visible key is skipped.
///
/// Q.K^T has bf16 / fp16 operands (exact products) with fp32 accumulation in the matrix unit's order; P.V takes the
/// fp32 probabilities as MLX's fused attention does. The summation order differs from the heads-16 kernel's
/// one-key-at-a-time SIMD loop, so the output is equal within rounding, not bit for bit.
public enum DSV41IndexedAttentionNAX {
    /// NAX (M5-class GPUs) only.
    public static var available: Bool { JANGHPrefillKernel.nativeBackend == .nax }

    /// The model routes calls of more than this many query rows here (`VMLX_DSV41_ATTN_NAX_MIN_ROWS`,
    /// default 1 so both DSpark verify `R = 2...8` and prefill chunks run on M5 NAX instead of falling
    /// back to multi-dispatch `tiledPoolAttention`).
    public static var minRows: Int {
        if let raw = getenv("VMLX_DSV41_ATTN_NAX_MIN_ROWS"), let v = Int(String(cString: raw)) {
            return max(0, v)
        }
        return 1
    }

    /// `VMLX_DSV41_ATTN_NAX=0` disables (default ON when NAX matrix units are available).
    /// Read per call (getenv) for in-process A/B.
    public static var enabled: Bool {
        guard available else { return false }
        guard let raw = getenv("VMLX_DSV41_ATTN_NAX") else { return true }
        return String(cString: raw) != "0"
    }

    /// `VMLX_DSV41_ATTN_NAX_FP32_P=1` keeps FP32 probabilities in P.V (slower float x bfloat NAX MMA).
    /// Default casts softmax P in [0, 1] to T (bfloat/half) so P.V runs native T x T -> float NAX MMA.
    public static var fp32Probabilities: Bool {
        guard let raw = getenv("VMLX_DSV41_ATTN_NAX_FP32_P") else { return false }
        return String(cString: raw) == "1"
    }

    static let source = """
        constexpr short kU = 16, BQ = 32, BK = 32, WN = 4, TK = 2, TDh = 8;  // 128 columns per D group
        constexpr int D = 512;
        using stile_t = NAXTile<float, 1, TK>;
        using otile_t = NAXTile<float, 1, TDh>;
        using frag_f = typename BaseNAXFrag::template dtype_frag_t<float>;
        using frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
        using vec4_t = metal::vec<T, 4>;
        constexpr short kEPF = BaseNAXFrag::kElemsPerFrag;

        const int t = int(threadgroup_position_in_grid.x);
        const int hb = int(threadgroup_position_in_grid.y);
        const uint sgid = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = thread_position_in_threadgroup.x;

        const int S = params[0], R = params[1], P = params[2], K = params[3];
        const int offset = params[4], window = params[5], ratio = params[6];
        const int qpos = offset + t;
        const float scale2 = fscale[0] * 1.44269504089f;

        const short row_group = short(sgid) / WN;
        const short d_group = short(sgid) % WN;
        const int h_base = hb * BQ + row_group * kU;
        const int col0 = d_group * (D / WN);
        const size_t hstride = size_t(S) * D;  // between heads of one token

        const short2 sc = BaseNAXFrag::get_coord();
        const short sn = sc.x, sm = sc.y;

        // Q: 16 heads x 128 columns, resident.
        frag_t Qf[TDh];
        {
          const device T* qp = q + (size_t(h_base) * S + t) * D + col0;
          for (short id = 0; id < TDh; id++)
            for (short i = 0; i < 2; i++)
              for (short j = 0; j < 4; j++)
                Qf[id][i * 4 + j] = qp[size_t(sm + i * 8) * hstride + id * kU + sn + j];
        }

        otile_t Otile; Otile.clear();
        float max_score[2], sum_score[2];
        for (short i = 0; i < 2; i++) {
          max_score[i] = 1.44269504089f * sinks[h_base + sm + i * 8];
          sum_score[i] = 1.0f;
        }

        threadgroup int rows_tg[BK];
        threadgroup float s_xchg[2][WN][TK * kEPF * 32];

        // Keep NAX Q.K^T and P.V cooperative tensors live across inner K/ik loops (zero redundant ct_c copies).
        constexpr auto d_qk = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        constexpr auto d_pv = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<d_qk, metal::execution_simdgroup> op_qk;
        mpp::tensor_ops::matmul2d<d_pv, metal::execution_simdgroup> op_pv;

        const int n_win = (window + BK - 1) / BK;
        const int n_blocks = n_win + (K + BK - 1) / BK;
        for (int kb = 0; kb < n_blocks; kb++) {
          const bool is_win = (kb < n_win);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid < uint(BK)) {
            int row = -1;
            const int r = int(tid);
            if (is_win) {
              const int c = kb * BK + r;
              const int j = t + R - S - (window - 1) + c;
              if (c < window && j >= 0) row = j;
            } else {
              const int i = (kb - n_win) * BK + r;
              if (i < K) {
                const int idx = HAS_TOPK ? topk[size_t(t) * K + i] : i;
                if (idx >= 0 && idx < P && (idx + 1) * ratio <= qpos + 1) row = R + idx;
              }
            }
            rows_tg[r] = row;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          bool any = false;
          for (short r = 0; r < BK; r++) any = any || (rows_tg[r] >= 0);
          if (!any) continue;  // uniform across the threadgroup

          // This lane's 4 key rows of the block: fragment ik = 0 / 1, element row i = 0 / 1 -> key ik * 16 + sm + i * 8.
          int krid[TK][2];
          for (short ik = 0; ik < TK; ik++)
            for (short i = 0; i < 2; i++) krid[ik][i] = rows_tg[ik * kU + sm + i * 8];
          VMLX_POOL_PREFETCH
          // Uniform branch on `is_win` avoids per-load `row < R` divergence.
          auto load4 = [&](int row, int c, short ik, short i, short grp_half) -> vec4_t {
            if (row < 0) return vec4_t(0);
            if (is_win) return *(const device vec4_t*)(kv + size_t(row) * D + c);
            VMLX_POOL_LOAD4
          };

          // S = Q . K^T over this D group's 128 columns (2 x 16 keys), keeping cc live across all 8 id steps.
          stile_t Stile;
          {
            auto ca = op_qk.template get_left_input_cooperative_tensor<T, T, float>();
            auto cb = op_qk.template get_right_input_cooperative_tensor<T, T, float>();
            auto cc = op_qk.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
            for (short e = 0; e < 2 * kEPF; e++) cc[e] = 0.0f;
            for (short id = 0; id < TDh; id++) {
              const int c = col0 + id * kU + sn;
              const short gh = id >> 2;
              for (short e = 0; e < kEPF; e++) ca[e] = Qf[id][e];
              for (short i = 0; i < 2; i++) {
                const vec4_t a = load4(krid[0][i], c, 0, i, gh);
                const vec4_t b = load4(krid[1][i], c, 1, i, gh);
                for (short j = 0; j < 4; j++) { cb[i * 4 + j] = a[j]; cb[kEPF + i * 4 + j] = b[j]; }
              }
              op_qk.run(ca, cb, cc);
            }
            for (short e = 0; e < kEPF; e++) {
              Stile.frag_at(0, 0)[e] = cc[e];
              Stile.frag_at(0, 1)[e] = cc[kEPF + e];
            }
          }

          // Partial scores of the 4 D groups, summed in a fixed order (group 0, 1, 2, 3).
          threadgroup float* slot = s_xchg[row_group][d_group];
          const short base = short(lane) * (TK * kEPF);
          for (short ik = 0; ik < TK; ik++)
            for (short e = 0; e < kEPF; e++) slot[base + ik * kEPF + e] = Stile.frag_at(0, ik)[e];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          for (short ik = 0; ik < TK; ik++) {
            thread auto& s = Stile.frag_at(0, ik);
            for (short e = 0; e < kEPF; e++) s[e] = s_xchg[row_group][0][base + ik * kEPF + e];
            for (short g = 1; g < WN; g++)
              for (short e = 0; e < kEPF; e++) s[e] += s_xchg[row_group][g][base + ik * kEPF + e];
          }

          // Scale (base 2) and mask the invisible keys: column ik * 16 + sn + j of this lane.
          for (short ik = 0; ik < TK; ik++) {
            thread auto& s = Stile.frag_at(0, ik);
            for (short j = 0; j < 4; j++) {
              const bool ok = rows_tg[ik * kU + sn + j] >= 0;
              for (short i = 0; i < 2; i++) {
                const float v = s[i * 4 + j] * scale2;
                s[i * 4 + j] = ok ? v : -INFINITY;
              }
            }
          }

          // Online softmax per head row (rows sm and sm + 8 of this lane).
          float new_max[2] = {max_score[0], max_score[1]};
          for (short ik = 0; ik < TK; ik++) {
            thread auto& s = Stile.frag_at(0, ik);
            for (short i = 0; i < 2; i++) {
              float m = max(max(s[i * 4], s[i * 4 + 1]), max(s[i * 4 + 2], s[i * 4 + 3]));
              m = max(m, simd_shuffle_xor(m, ushort(1)));
              m = max(m, simd_shuffle_xor(m, ushort(8)));
              new_max[i] = max(new_max[i], m);
            }
          }
          float factor[2];
          for (short i = 0; i < 2; i++) {
            factor[i] = fast::exp2(max_score[i] - new_max[i]);
            max_score[i] = new_max[i];
            sum_score[i] *= factor[i];
          }
          for (short ik = 0; ik < TK; ik++) {
            thread auto& s = Stile.frag_at(0, ik);
            for (short i = 0; i < 2; i++) {
              for (short j = 0; j < 4; j++) s[i * 4 + j] = fast::exp2(s[i * 4 + j] - new_max[i]);
              float r = (s[i * 4] + s[i * 4 + 1]) + (s[i * 4 + 2] + s[i * 4 + 3]);
              r += simd_shuffle_xor(r, ushort(1));
              r += simd_shuffle_xor(r, ushort(8));
              sum_score[i] += r;
            }
          }
          for (short f = 0; f < TDh; f++)
            for (short i = 0; i < 2; i++)
              for (short j = 0; j < 4; j++) Otile.frag_at(0, f)[i * 4 + j] *= factor[i];

          // O += P . V (V == K rows), keeping pc live across ik=0 and ik=1 (halving Otile register copies).
          if (BF16_P) {
            frag_t Pt[TK];
            for (short ik = 0; ik < TK; ik++)
              for (short e = 0; e < kEPF; e++) Pt[ik][e] = T(Stile.frag_at(0, ik)[e]);
            for (short id = 0; id < TDh; id += 2) {
              const short gh = id >> 2;
              const int c = col0 + id * kU + sn;
              auto pa = op_pv.template get_left_input_cooperative_tensor<T, T, float>();
              auto pb = op_pv.template get_right_input_cooperative_tensor<T, T, float>();
              auto pc = op_pv.template get_destination_cooperative_tensor<
                  metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
              for (short e = 0; e < kEPF; e++) {
                pc[e] = Otile.frag_at(0, id)[e];
                pc[kEPF + e] = Otile.frag_at(0, id + 1)[e];
              }
              for (short ik = 0; ik < TK; ik++) {
                for (short e = 0; e < kEPF; e++) pa[e] = Pt[ik][e];
                for (short i = 0; i < 2; i++) {
                  const vec4_t a = load4(krid[ik][i], c, ik, i, gh);
                  const vec4_t b = load4(krid[ik][i], c + kU, ik, i, gh);
                  for (short j = 0; j < 4; j++) { pb[i * 4 + j] = a[j]; pb[kEPF + i * 4 + j] = b[j]; }
                }
                op_pv.run(pa, pb, pc);
              }
              for (short e = 0; e < kEPF; e++) {
                Otile.frag_at(0, id)[e] = pc[e];
                Otile.frag_at(0, id + 1)[e] = pc[kEPF + e];
              }
            }
          } else {
            for (short id = 0; id < TDh; id += 2) {
              const short gh = id >> 2;
              for (short ik = 0; ik < TK; ik++) {
                frag_t v0, v1;
                const int c = col0 + id * kU + sn;
                for (short i = 0; i < 2; i++) {
                  const vec4_t a = load4(krid[ik][i], c, ik, i, gh);
                  const vec4_t b = load4(krid[ik][i], c + kU, ik, i, gh);
                  for (short j = 0; j < 4; j++) { v0[i * 4 + j] = a[j]; v1[i * 4 + j] = b[j]; }
                }
                BaseNAXFrag::mma(Otile.frag_at(0, id), Otile.frag_at(0, id + 1), Stile.frag_at(0, ik),
                                 metal::false_type{}, v0, v1, metal::false_type{});
              }
            }
          }
        }

        // Normalize and store: 16 heads x 128 columns of token t.
        device T* op = out + (size_t(h_base) * S + t) * D + col0;
        for (short f = 0; f < TDh; f++)
          for (short i = 0; i < 2; i++) {
            const float rcp = 1.0f / sum_score[i];
            for (short j = 0; j < 4; j++)
              op[size_t(sm + i * 8) * hstride + f * kU + sn + j] = T(Otile.frag_at(0, f)[i * 4 + j] * rcp);
          }
        """

    static let densePoolPrefetch = ""
    static let densePoolLoad = "(void)ik; (void)i; (void)grp_half; return *(const device vec4_t*)(pool + size_t(row - R) * D + c);"

    /// Hoist the 2 group scales/biases per key row (when GS == 64, 128 columns = exactly 2 groups)
    /// once per 32-key block instead of reloading them 16x across Q.K^T and P.V.
    static let slabPoolPrefetch = """
        float slab_sc[TK][2][2];
        float slab_bi[TK][2][2];
        if (GS == 64) {
          const int g_base = col0 / 64;
          for (short ik = 0; ik < TK; ik++) {
            for (short i = 0; i < 2; i++) {
              const int row = krid[ik][i];
              if (row >= R) {
                const size_t p = size_t(row - R);
                const size_t g0 = p * (D / 64) + g_base;
                slab_sc[ik][i][0] = float(scales[g0]);
                slab_bi[ik][i][0] = float(biases[g0]);
                slab_sc[ik][i][1] = float(scales[g0 + 1]);
                slab_bi[ik][i][1] = float(biases[g0 + 1]);
              }
            }
          }
        }
        """

    /// The 4-bit contiguous pool slab (`DeepseekV4PoolStorage.nibbleSlab`): row p is D / 2 code bytes, element e of a
    /// 4-element run in nibble e of one 16-bit word; scale / bias per GS columns.
    static let slabPoolLoad = """
        { const size_t p = size_t(row - R);
                      const ushort w = ((const device ushort*)codes)[p * (D / 4) + c / 4];
                      float sc_v, bi_v;
                      if (GS == 64) {
                        sc_v = slab_sc[ik][i][grp_half];
                        bi_v = slab_bi[ik][i][grp_half];
                      } else {
                        const size_t g = p * (D / GS) + c / GS;
                        sc_v = float(scales[g]); bi_v = float(biases[g]);
                      }
                      vec4_t o;
                      for (short e = 0; e < 4; e++) o[e] = T(fma(float((w >> (4 * e)) & 0xFu), sc_v, bi_v));
                      return o; }
        """

    private static let kernel = MLXFast.metalKernel(
        name: "vmlx_dsv41_indexed_attention_nax",
        inputNames: ["q", "kv", "pool", "topk", "sinks", "fscale", "params"],
        outputNames: ["out"],
        source: source
            .replacingOccurrences(of: "VMLX_POOL_PREFETCH", with: densePoolPrefetch)
            .replacingOccurrences(of: "VMLX_POOL_LOAD4", with: densePoolLoad),
        header: JANGHPrefillHeaders.nax,
        ensureRowContiguous: true)

    private static let slabKernel = MLXFast.metalKernel(
        name: "vmlx_dsv41_indexed_attention_nax_slab4",
        inputNames: ["q", "kv", "codes", "scales", "biases", "topk", "sinks", "fscale", "params"],
        outputNames: ["out"],
        source: source
            .replacingOccurrences(of: "VMLX_POOL_PREFETCH", with: slabPoolPrefetch)
            .replacingOccurrences(of: "VMLX_POOL_LOAD4", with: slabPoolLoad),
        header: JANGHPrefillHeaders.nax,
        ensureRowContiguous: true)

    /// As `attend` with the pool read from its 4-bit slab (`codes` (P, 256) uint8, `scales` / `biases` (P, 512 / GS)),
    /// the long-context form (pool rows past the dense-view cap), `poolRows` rows visible.
    /// When `topk2d` is nil (short/medium context where `poolRows <= index_topk`), attends over all `0 ..< poolRows`.
    public static func attendSlab(
        q: MLXArray, kv2d: MLXArray, codes: MLXArray, scales: MLXArray, biases: MLXArray, groupSize: Int,
        poolRows: Int, topk2d: MLXArray?, sinks: MLXArray, offset: Int, window: Int, ratio: Int, scale: Float
    ) -> MLXArray? {
        let hasTopK = topk2d != nil
        let kCount = topk2d?.dim(1) ?? poolRows
        guard available, q.ndim == 4, q.dim(0) == 1, q.dim(1) % 32 == 0, q.dim(3) == 512,
            [.bfloat16, .float16].contains(q.dtype), kv2d.ndim == 2, kv2d.dim(1) == 512,
            (!hasTopK || (topk2d!.ndim == 2 && topk2d!.dim(0) == q.dim(2))),
            kCount > 0, kv2d.dim(0) >= q.dim(2), window > 0, ratio > 0,
            groupSize > 0, 512 % groupSize == 0, groupSize % 4 == 0, codes.dtype == .uint8, poolRows > 0,
            codes.size >= poolRows * 256, scales.size >= poolRows * (512 / groupSize), scales.shape == biases.shape
        else { return nil }
        let heads = q.dim(1), s = q.dim(2)
        let params = MLXArray([
            Int32(s), Int32(kv2d.dim(0)), Int32(poolRows), Int32(kCount), Int32(offset), Int32(window),
            Int32(ratio),
        ])
        let tkArg = topk2d?.asType(.int32) ?? MLXArray([Int32(0)])
        return slabKernel(
            [q, kv2d.asType(q.dtype), codes.reshaped(-1), scales.reshaped(-1), biases.reshaped(-1),
             tkArg, sinks.asType(.float32), MLXArray([scale]), params],
            template: [
                ("T", q.dtype), ("GS", groupSize), ("HAS_TOPK", hasTopK ? 1 : 0),
                ("BF16_P", fp32Probabilities ? 0 : 1),
            ],
            grid: (256 * s, heads / 32, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, heads, s, 512]], outputDTypes: [q.dtype])[0]
    }

    /// q (1, H, S, 512) bf16 / fp16 with H % 32 == 0; window rows `kv2d` (R, 512) whose last S rows are this forward's;
    /// dense pool `pool2d` (P, 512); picks `topk2d` (S, K) int32 (or nil for all `0 ..< P`); `sinks` (H,) fp32.
    public static func attend(
        q: MLXArray, kv2d: MLXArray, pool2d: MLXArray, topk2d: MLXArray?, sinks: MLXArray,
        offset: Int, window: Int, ratio: Int, scale: Float
    ) -> MLXArray? {
        let hasTopK = topk2d != nil
        let kCount = topk2d?.dim(1) ?? pool2d.dim(0)
        guard available, q.ndim == 4, q.dim(0) == 1, q.dim(1) % 32 == 0, q.dim(3) == 512,
            [.bfloat16, .float16].contains(q.dtype), kv2d.ndim == 2, kv2d.dim(1) == 512, pool2d.ndim == 2,
            pool2d.dim(1) == 512, (!hasTopK || (topk2d!.ndim == 2 && topk2d!.dim(0) == q.dim(2))),
            kCount > 0, kv2d.dim(0) >= q.dim(2), window > 0, ratio > 0
        else { return nil }
        let heads = q.dim(1), s = q.dim(2)
        let params = MLXArray([
            Int32(s), Int32(kv2d.dim(0)), Int32(pool2d.dim(0)), Int32(kCount), Int32(offset), Int32(window),
            Int32(ratio),
        ])
        let tkArg = topk2d?.asType(.int32) ?? MLXArray([Int32(0)])
        return kernel(
            [q, kv2d.asType(q.dtype), pool2d.asType(q.dtype), tkArg, sinks.asType(.float32),
             MLXArray([scale]), params],
            template: [
                ("T", q.dtype), ("HAS_TOPK", hasTopK ? 1 : 0),
                ("BF16_P", fp32Probabilities ? 0 : 1),
            ],
            grid: (256 * s, heads / 32, 1), threadGroup: (256, 1, 1),
            outputShapes: [[1, heads, s, 512]], outputDTypes: [q.dtype])[0]
    }
}
