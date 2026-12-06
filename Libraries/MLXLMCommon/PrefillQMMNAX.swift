// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Mixed-precision (`bfloat16` activations x `float16` affine scales/biases) acceleration for
// multi-row speculative verification (`2 <= M <= 16`) and prefill (`M >= 17`).
//
// Why: MLX's `quantized_matmul` and `gather_qmm` only use their `mixed_bf16_f16_qmv` fast path at
// `M == 1`. For `M >= 2`, `promote_types(bfloat16, float16) == float32` promotes `x`, `scales`,
// and `biases` to `float32` and locks out both Metal 3 `qmm_t` / `gather_qmm_rhs` and M5+ Metal 4
// NAX `qmm_t_nax` / `gather_qmm_rhs_nax`.
//
// Lazily casting the compact `scales` and `biases` tensors (`1/64` or `1/128` of weight elements)
// to `bfloat16` preserves checkpoint metadata untouched in RAM (`0` persistent RAM overhead),
// unlocks native `qmm_t` / `qmm_t_nax` (`~58 TFLOP/s` on M5 Max) across every bit width, group
// size, and Apple Silicon chip (M1-M5), and avoids FP32 intermediate allocation.

import Foundation
import MLX
import MLXFast
import MLXNN

public enum PrefillQMMNAX {
    public static let isEnabled: Bool =
        RuntimeEnvironment.value("VMLX_PREFILL_QMM_NAX") != "0"

    public static let dedupMoEVerifyEnabled: Bool =
        RuntimeEnvironment.value("VMLX_DEDUP_AFFINE_MOE_VERIFY") != "0"

    public static let minDenseRows: Int =
        RuntimeEnvironment.value("VMLX_PREFILL_QMM_NAX_MIN_ROWS").flatMap(Int.init) ?? 2

    public static let minMoETokens: Int =
        RuntimeEnvironment.value("VMLX_PREFILL_QMM_NAX_MIN_MOE_TOKENS").flatMap(Int.init) ?? 256

    private static let lock = NSLock()
    nonisolated(unsafe) private static var didInstallHook = false

    #if canImport(Metal)
    /// Single-threadgroup O(nTok) run-length tile planner over already-sorted expert IDs
    /// (`nTok <= 256`). Groups consecutive tokens targeting the same expert into tiles of up to
    /// `MAX_RUN = 4` rows so each unique expert's weights are streamed from HBM once per tile.
    private static let expertRunPlanKernel = MLXFast.metalKernel(
        name: "vmlx_dedup_moe_run_plan_r4",
        inputNames: ["sorted_idx"],
        outputNames: ["tile_expert", "tile_start", "tile_count", "tile_total"],
        source: """
            if (thread_position_in_grid.x != 0u) return;
            const uint n_tok = uint(sorted_idx_shape[0]);
            uint t_out = 0u;
            uint i = 0u;
            while (i < n_tok) {
              const uint e = sorted_idx[i];
              uint j = i + 1u;
              while (j < n_tok && sorted_idx[j] == e && (j - i) < 4u) ++j;
              tile_expert[t_out] = e;
              tile_start[t_out] = i;
              tile_count[t_out] = j - i;
              t_out++;
              i = j;
            }
            tile_total[0] = t_out;
            """,
        ensureRowContiguous: true)

    /// Pure Metal 3 deduplicated 4-bit affine `gate + up + SwiGLU` kernel (`MAX_RUN = 4`,
    /// 4 SGs/TG x 2 cols/SG = 8 cols/TG, zero TG SRAM, zero barriers, zero register spills).
    /// Specializes `cnt == 1` into a 12-register scalar walk and statically unrolls `r = 0..3`
    /// for `cnt == 2..4` using compact `bfloat4` loads so Apple GPU never spills to local DRAM.
    private static let dedupPairSwiGLUQ4Kernel = MLXFast.metalKernel(
        name: "vmlx_dedup_moe_pair_swiglu_q4_v2",
        inputNames: [
            "X", "gw", "gs", "gb", "uw", "us", "ub",
            "tile_expert", "tile_start", "tile_count", "tile_total", "lim",
        ],
        outputNames: ["act"],
        source: """
            const uint tile = threadgroup_position_in_grid.y;
            if (tile >= tile_total[0]) return;
            const ushort lane = thread_index_in_simdgroup;
            const ushort sg = simdgroup_index_in_threadgroup;
            const int col0 = int(threadgroup_position_in_grid.x) * 8 + int(sg) * 2;
            const uint e = tile_expert[tile];
            const int r0 = int(tile_start[tile]);
            const int cnt = int(tile_count[tile]);

            constexpr int K_PACKED = K / 8;
            constexpr int KSG = K / GS;
            constexpr int K_STEPS = K / 256;
            const size_t e_wbase = ((size_t)e * N + (size_t)col0) * K_PACKED;
            const size_t e_sbase = ((size_t)e * N + (size_t)col0) * KSG;

            if (cnt == 1) {
              float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
              const device bfloat4* xp_base = (const device bfloat4*)(X + (size_t)r0 * K);
              for (int ks = 0; ks < K_STEPS; ++ks) {
                const int word_idx = ks * 32 + int(lane);
                const int g_idx = (word_idx * 8) / GS;
                const bfloat4 a0 = xp_base[word_idx * 2];
                const bfloat4 a1 = xp_base[word_idx * 2 + 1];
                const float x0 = float(a0.x), x1 = float(a0.y), x2 = float(a0.z), x3 = float(a0.w);
                const float x4 = float(a1.x), x5 = float(a1.y), x6 = float(a1.z), x7 = float(a1.w);
                const float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);

                const size_t w0 = e_wbase + (size_t)word_idx;
                const size_t s0 = e_sbase + (size_t)g_idx;
                {
                  const uint32_t gww = gw[w0];
                  const float dotg = fma(float((gww >> 0u) & 15u), x0, fma(float((gww >> 4u) & 15u), x1,
                                     fma(float((gww >> 8u) & 15u), x2, fma(float((gww >> 12u) & 15u), x3,
                                     fma(float((gww >> 16u) & 15u), x4, fma(float((gww >> 20u) & 15u), x5,
                                     fma(float((gww >> 24u) & 15u), x6, float((gww >> 28u) & 15u) * x7)))))));
                  g0 = fma(float(gs[s0]), dotg, fma(float(gb[s0]), xsum, g0));
                  const uint32_t uww = uw[w0];
                  const float dotu = fma(float((uww >> 0u) & 15u), x0, fma(float((uww >> 4u) & 15u), x1,
                                     fma(float((uww >> 8u) & 15u), x2, fma(float((uww >> 12u) & 15u), x3,
                                     fma(float((uww >> 16u) & 15u), x4, fma(float((uww >> 20u) & 15u), x5,
                                     fma(float((uww >> 24u) & 15u), x6, float((uww >> 28u) & 15u) * x7)))))));
                  u0 = fma(float(us[s0]), dotu, fma(float(ub[s0]), xsum, u0));
                }
                if (col0 + 1 < N) {
                  const size_t w1 = w0 + K_PACKED;
                  const size_t s1 = s0 + KSG;
                  const uint32_t gww = gw[w1];
                  const float dotg = fma(float((gww >> 0u) & 15u), x0, fma(float((gww >> 4u) & 15u), x1,
                                     fma(float((gww >> 8u) & 15u), x2, fma(float((gww >> 12u) & 15u), x3,
                                     fma(float((gww >> 16u) & 15u), x4, fma(float((gww >> 20u) & 15u), x5,
                                     fma(float((gww >> 24u) & 15u), x6, float((gww >> 28u) & 15u) * x7)))))));
                  g1 = fma(float(gs[s1]), dotg, fma(float(gb[s1]), xsum, g1));
                  const uint32_t uww = uw[w1];
                  const float dotu = fma(float((uww >> 0u) & 15u), x0, fma(float((uww >> 4u) & 15u), x1,
                                     fma(float((uww >> 8u) & 15u), x2, fma(float((uww >> 12u) & 15u), x3,
                                     fma(float((uww >> 16u) & 15u), x4, fma(float((uww >> 20u) & 15u), x5,
                                     fma(float((uww >> 24u) & 15u), x6, float((uww >> 28u) & 15u) * x7)))))));
                  u1 = fma(float(us[s1]), dotu, fma(float(ub[s1]), xsum, u1));
                }
              }
              g0 = simd_sum(g0); u0 = simd_sum(u0);
              g1 = simd_sum(g1); u1 = simd_sum(u1);
              if (lane == 0u) {
                if (CLAMP) {
                  const float L = lim[0];
                  g0 = metal::min(g0, L); u0 = metal::clamp(u0, -L, L);
                  g1 = metal::min(g1, L); u1 = metal::clamp(u1, -L, L);
                }
                act[(size_t)r0 * N + (size_t)col0] =
                    static_cast<bfloat>((g0 / (1.0f + metal::fast::exp(-g0))) * u0);
                if (col0 + 1 < N) {
                  act[(size_t)r0 * N + (size_t)(col0 + 1)] =
                      static_cast<bfloat>((g1 / (1.0f + metal::fast::exp(-g1))) * u1);
                }
              }
              return;
            }

            float g_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float u_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            const int r_id0 = r0;
            const int r_id1 = r0 + 1;
            const int r_id2 = r0 + min(2, cnt - 1);
            const int r_id3 = r0 + min(3, cnt - 1);

            for (int ks = 0; ks < K_STEPS; ++ks) {
              const int word_idx = ks * 32 + int(lane);
              const int k_base = word_idx * 8;
              const int g_idx = k_base / GS;

              bfloat4 xa[4], xb[4];
              float xsum[4];
              const int r_ids[4] = {r_id0, r_id1, r_id2, r_id3};
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const device bfloat4* xp = (const device bfloat4*)(X + (size_t)r_ids[r] * K + (size_t)k_base);
                xa[r] = xp[0];
                xb[r] = xp[1];
                xsum[r] = (float(xa[r].x) + float(xa[r].y) + float(xa[r].z) + float(xa[r].w))
                        + (float(xb[r].x) + float(xb[r].y) + float(xb[r].z) + float(xb[r].w));
              }

              #pragma clang loop unroll(full)
              for (int c = 0; c < 2; ++c) {
                const int col = col0 + c;
                if (col < N) {
                  const size_t w_off = e_wbase + (size_t)c * K_PACKED + (size_t)word_idx;
                  const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;

                  const uint32_t gww = gw[w_off];
                  const float gsv = float(gs[s_off]);
                  const float gbv = float(gb[s_off]);
                  const float gw0 = float((gww >>  0u) & 15u), gw1 = float((gww >>  4u) & 15u);
                  const float gw2 = float((gww >>  8u) & 15u), gw3 = float((gww >> 12u) & 15u);
                  const float gw4 = float((gww >> 16u) & 15u), gw5 = float((gww >> 20u) & 15u);
                  const float gw6 = float((gww >> 24u) & 15u), gw7 = float((gww >> 28u) & 15u);
                  #pragma clang loop unroll(full)
                  for (int r = 0; r < 4; ++r) {
                    const float dot = fma(gw0, float(xa[r].x), fma(gw1, float(xa[r].y),
                                      fma(gw2, float(xa[r].z), fma(gw3, float(xa[r].w),
                                      fma(gw4, float(xb[r].x), fma(gw5, float(xb[r].y),
                                      fma(gw6, float(xb[r].z), gw7 * float(xb[r].w))))))));
                    g_acc[c][r] = fma(gsv, dot, fma(gbv, xsum[r], g_acc[c][r]));
                  }

                  const uint32_t uww = uw[w_off];
                  const float usv = float(us[s_off]);
                  const float ubv = float(ub[s_off]);
                  const float uw0 = float((uww >>  0u) & 15u), uw1 = float((uww >>  4u) & 15u);
                  const float uw2 = float((uww >>  8u) & 15u), uw3 = float((uww >> 12u) & 15u);
                  const float uw4 = float((uww >> 16u) & 15u), uw5 = float((uww >> 20u) & 15u);
                  const float uw6 = float((uww >> 24u) & 15u), uw7 = float((uww >> 28u) & 15u);
                  #pragma clang loop unroll(full)
                  for (int r = 0; r < 4; ++r) {
                    const float dot = fma(uw0, float(xa[r].x), fma(uw1, float(xa[r].y),
                                      fma(uw2, float(xa[r].z), fma(uw3, float(xa[r].w),
                                      fma(uw4, float(xb[r].x), fma(uw5, float(xb[r].y),
                                      fma(uw6, float(xb[r].z), uw7 * float(xb[r].w))))))));
                    u_acc[c][r] = fma(usv, dot, fma(ubv, xsum[r], u_acc[c][r]));
                  }
                }
              }
            }

            #pragma clang loop unroll(full)
            for (int c = 0; c < 2; ++c) {
              const int col = col0 + c;
              if (col >= N) continue;
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                if (r < cnt) {
                  float gv = simd_sum(g_acc[c][r]);
                  float uv = simd_sum(u_acc[c][r]);
                  if (lane == 0u) {
                    if (CLAMP) {
                      const float L = lim[0];
                      gv = metal::min(gv, L);
                      uv = metal::clamp(uv, -L, L);
                    }
                    act[(size_t)(r0 + r) * N + (size_t)col] =
                        static_cast<bfloat>((gv / (1.0f + metal::fast::exp(-gv))) * uv);
                  }
                }
              }
            }
            """,
        ensureRowContiguous: true)

    /// Pure Metal 3 deduplicated 4-bit affine `down` kernel (`MAX_RUN = 4`, 4 SGs/TG x 4 cols/SG
    /// = 16 cols/TG, zero TG SRAM, zero barriers, zero register spills). Specializes `cnt == 1`
    /// and statically unrolls `r = 0..3` for `cnt == 2..4` with `bfloat4` loads.
    private static let dedupDownQ4Kernel = MLXFast.metalKernel(
        name: "vmlx_dedup_moe_down_q4_v2",
        inputNames: [
            "act", "dw", "ds", "db",
            "tile_expert", "tile_start", "tile_count", "tile_total",
        ],
        outputNames: ["out"],
        source: """
            const uint tile = threadgroup_position_in_grid.y;
            if (tile >= tile_total[0]) return;
            const ushort lane = thread_index_in_simdgroup;
            const ushort sg = simdgroup_index_in_threadgroup;
            const int col0 = int(threadgroup_position_in_grid.x) * 16 + int(sg) * 4;
            const uint e = tile_expert[tile];
            const int r0 = int(tile_start[tile]);
            const int cnt = int(tile_count[tile]);

            constexpr int K_PACKED = K / 8;
            constexpr int KSG = K / GS;
            constexpr int K_STEPS = K / 256;
            const size_t e_wbase = ((size_t)e * N + (size_t)col0) * K_PACKED;
            const size_t e_sbase = ((size_t)e * N + (size_t)col0) * KSG;

            if (cnt == 1) {
              float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
              const device bfloat4* xp_base = (const device bfloat4*)(act + (size_t)r0 * K);
              for (int ks = 0; ks < K_STEPS; ++ks) {
                const int word_idx = ks * 32 + int(lane);
                const int g_idx = (word_idx * 8) / GS;
                const bfloat4 v0 = xp_base[word_idx * 2];
                const bfloat4 v1 = xp_base[word_idx * 2 + 1];
                const float x0 = float(v0.x), x1 = float(v0.y), x2 = float(v0.z), x3 = float(v0.w);
                const float x4 = float(v1.x), x5 = float(v1.y), x6 = float(v1.z), x7 = float(v1.w);
                const float xsum = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);

                float vals[4] = {a0, a1, a2, a3};
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                  if (col0 + c < N) {
                    const size_t w_off = e_wbase + (size_t)c * K_PACKED + (size_t)word_idx;
                    const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
                    const uint32_t dww = dw[w_off];
                    const float dot = fma(float((dww >> 0u) & 15u), x0, fma(float((dww >> 4u) & 15u), x1,
                                      fma(float((dww >> 8u) & 15u), x2, fma(float((dww >> 12u) & 15u), x3,
                                      fma(float((dww >> 16u) & 15u), x4, fma(float((dww >> 20u) & 15u), x5,
                                      fma(float((dww >> 24u) & 15u), x6, float((dww >> 28u) & 15u) * x7)))))));
                    vals[c] = fma(float(ds[s_off]), dot, fma(float(db[s_off]), xsum, vals[c]));
                  }
                }
                a0 = vals[0]; a1 = vals[1]; a2 = vals[2]; a3 = vals[3];
              }
              a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
              if (lane == 0u) {
                const size_t ob = (size_t)r0 * N + (size_t)col0;
                if (col0 + 0 < N) out[ob + 0] = static_cast<bfloat>(a0);
                if (col0 + 1 < N) out[ob + 1] = static_cast<bfloat>(a1);
                if (col0 + 2 < N) out[ob + 2] = static_cast<bfloat>(a2);
                if (col0 + 3 < N) out[ob + 3] = static_cast<bfloat>(a3);
              }
              return;
            }

            float acc[4][4];
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) acc[c][r] = 0.0f;
            }
            const int r_id0 = r0;
            const int r_id1 = r0 + 1;
            const int r_id2 = r0 + min(2, cnt - 1);
            const int r_id3 = r0 + min(3, cnt - 1);

            for (int ks = 0; ks < K_STEPS; ++ks) {
              const int word_idx = ks * 32 + int(lane);
              const int k_base = word_idx * 8;
              const int g_idx = k_base / GS;

              bfloat4 xa[4], xb[4];
              float xsum[4];
              const int r_ids[4] = {r_id0, r_id1, r_id2, r_id3};
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                const device bfloat4* xp = (const device bfloat4*)(act + (size_t)r_ids[r] * K + (size_t)k_base);
                xa[r] = xp[0];
                xb[r] = xp[1];
                xsum[r] = (float(xa[r].x) + float(xa[r].y) + float(xa[r].z) + float(xa[r].w))
                        + (float(xb[r].x) + float(xb[r].y) + float(xb[r].z) + float(xb[r].w));
              }

              #pragma clang loop unroll(full)
              for (int c = 0; c < 4; ++c) {
                const int col = col0 + c;
                if (col < N) {
                  const size_t w_off = e_wbase + (size_t)c * K_PACKED + (size_t)word_idx;
                  const size_t s_off = e_sbase + (size_t)c * KSG + (size_t)g_idx;
                  const uint32_t dww = dw[w_off];
                  const float dsv = float(ds[s_off]);
                  const float dbv = float(db[s_off]);
                  const float dw0 = float((dww >>  0u) & 15u), dw1 = float((dww >>  4u) & 15u);
                  const float dw2 = float((dww >>  8u) & 15u), dw3 = float((dww >> 12u) & 15u);
                  const float dw4 = float((dww >> 16u) & 15u), dw5 = float((dww >> 20u) & 15u);
                  const float dw6 = float((dww >> 24u) & 15u), dw7 = float((dww >> 28u) & 15u);
                  #pragma clang loop unroll(full)
                  for (int r = 0; r < 4; ++r) {
                    const float dot = fma(dw0, float(xa[r].x), fma(dw1, float(xa[r].y),
                                      fma(dw2, float(xa[r].z), fma(dw3, float(xa[r].w),
                                      fma(dw4, float(xb[r].x), fma(dw5, float(xb[r].y),
                                      fma(dw6, float(xb[r].z), dw7 * float(xb[r].w))))))));
                    acc[c][r] = fma(dsv, dot, fma(dbv, xsum[r], acc[c][r]));
                  }
                }
              }
            }

            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
              const int col = col0 + c;
              if (col >= N) continue;
              #pragma clang loop unroll(full)
              for (int r = 0; r < 4; ++r) {
                if (r < cnt) {
                  const float v = simd_sum(acc[c][r]);
                  if (lane == 0u) {
                    out[(size_t)(r0 + r) * N + (size_t)col] = static_cast<bfloat>(v);
                  }
                }
              }
            }
            """,
        ensureRowContiguous: true)

    private nonisolated(unsafe) static let zeroLimitF32 = MLXArray([Float(0)])
    #endif

    /// Deduplicated pure-Metal-3 4-bit affine MoE verify (`2 <= rows`, `nTok < minMoETokens`,
    /// works on M1-M5 with native `float16` or `bfloat16` scales/biases). Groups sorted tokens
    /// sharing the same expert into runs of up to 4 rows, streaming each unique expert's weights
    /// once from HBM with fused `gate + up + SwiGLU`. Returns sorted down outputs `[nTok, inputDim]`.
    public static func sortedMoEDedupVerify(
        xSorted: MLXArray,
        sortedIdx: MLXArray,
        gate: QuantizedSwitchLinear,
        up: QuantizedSwitchLinear,
        down: QuantizedSwitchLinear,
        swigluLimit: Float? = nil
    ) -> MLXArray? {
        #if canImport(Metal)
        guard isEnabled, dedupMoEVerifyEnabled,
            !CompiledDecodeTrace.isActive,
            Device.defaultDevice().deviceType == .gpu,
            xSorted.dtype == .bfloat16,
            gate.mode == .affine, up.mode == .affine, down.mode == .affine,
            gate.bias == nil, up.bias == nil, down.bias == nil,
            gate.bits == 4, up.bits == 4, down.bits == 4,
            (gate.groupSize == 64 || gate.groupSize == 128),
            up.groupSize == gate.groupSize,
            (down.groupSize == 64 || down.groupSize == 128),
            gate.weight.dtype == .uint32, up.weight.dtype == .uint32, down.weight.dtype == .uint32,
            (gate.scales.dtype == .float16 || gate.scales.dtype == .bfloat16),
            up.scales.dtype == gate.scales.dtype,
            down.scales.dtype == gate.scales.dtype,
            let gb = gate.biases, let ub = up.biases, let db = down.biases,
            gb.dtype == gate.scales.dtype, ub.dtype == up.scales.dtype, db.dtype == down.scales.dtype
        else { return nil }
        let inputDim = gate.inputDims
        let expertDim = gate.outputDims
        guard inputDim % 256 == 0, expertDim % 256 == 0 else { return nil }
        let nTok = xSorted.size / inputDim
        guard nTok >= 2, nTok < minMoETokens, sortedIdx.size == nTok else { return nil }

        let x2 = xSorted.reshaped(nTok, inputDim)
        let idxFlat = sortedIdx.reshaped(nTok).asType(.uint32)
        let plan = expertRunPlanKernel(
            [idxFlat],
            grid: (32, 1, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[nTok], [nTok], [nTok], [1]],
            outputDTypes: [.uint32, .uint32, .uint32, .uint32])

        let lim = swigluLimit.map { MLXArray([$0]).asType(.float32) } ?? zeroLimitF32
        let pairGridX = ((expertDim + 7) / 8) * 128
        let act = dedupPairSwiGLUQ4Kernel(
            [
                x2, gate.weight, gate.scales, gb, up.weight, up.scales, ub,
                plan[0], plan[1], plan[2], plan[3], lim,
            ],
            template: [
                ("K", inputDim),
                ("N", expertDim),
                ("GS", gate.groupSize),
                ("CLAMP", swigluLimit != nil ? 1 : 0),
            ],
            grid: (pairGridX, nTok, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[nTok, expertDim]],
            outputDTypes: [.bfloat16])[0]

        let downGridX = ((inputDim + 15) / 16) * 128
        return dedupDownQ4Kernel(
            [
                act, down.weight, down.scales, db,
                plan[0], plan[1], plan[2], plan[3],
            ],
            template: [
                ("K", expertDim),
                ("N", inputDim),
                ("GS", down.groupSize),
            ],
            grid: (downGridX, nTok, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[nTok, inputDim]],
            outputDTypes: [.bfloat16])[0]
        #else
        return nil
        #endif
    }

    /// Registers `PrefillQMMNAX.matmul` on `QuantizedLinear` once per process so every dense
    /// `bfloat16 x float16-scales` multi-row verify and prefill projection avoids FP32 fallback.
    public static func installQuantizedLinearHook() {
        lock.lock()
        let shouldInstall = !didInstallHook
        didInstallHook = true
        lock.unlock()
        guard shouldInstall else { return }
        QuantizedLinear.mixedBF16F16PrefillMatmul = { x, weight, scales, biases, groupSize, bits in
            PrefillQMMNAX.matmul(
                x, weight: weight, scales: scales, biases: biases,
                groupSize: groupSize, bits: bits)
        }
    }

    /// Mixed-precision `bfloat16 x float16-scales` dense matmul accelerator (`M >= minDenseRows`,
    /// outside row-exact Native MTP verification). Lazily casts compact `scales`/`biases` to
    /// `bfloat16` so MLX dispatches native `qmm_t` (M1-M4) / `qmm_t_nax` (M5+).
    public static func matmul(
        _ x: MLXArray,
        weight: MLXArray,
        scales: MLXArray,
        biases: MLXArray,
        groupSize: Int,
        bits: Int,
        minRows: Int? = nil
    ) -> MLXArray? {
        guard isEnabled,
            !CompiledDecodeTrace.isActive,
            x.dtype == .bfloat16,
            scales.dtype == .float16,
            biases.dtype == .float16,
            weight.dtype == .uint32,
            weight.ndim == 2
        else { return nil }
        let k = x.dim(-1)
        let n = weight.dim(0)
        guard k > 0, n > 0 else { return nil }
        let m = x.size / k
        guard m >= (minRows ?? minDenseRows) else { return nil }
        if m <= 16, FlashVerificationScope.usesRowExactVerification(inputShape: x.shape) {
            return nil
        }
        return quantizedMM(
            x, weight,
            scales: scales.asType(.bfloat16),
            biases: biases.asType(.bfloat16),
            transpose: true,
            groupSize: groupSize,
            bits: bits,
            mode: .affine)
    }
}
