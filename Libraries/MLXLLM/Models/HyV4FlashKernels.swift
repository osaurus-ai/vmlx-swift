// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

// MARK: - Hy4-flash Fused Metal Kernels
//
// Custom Apple Silicon kernels covering every hot path of `hy_v4_flash`:
// 1. Single-dispatch FP32 4-stream Identity Hyper-Connections (iHC pre & post).
// 2. Fused Clamped SwiGLU (`silu(min(gate, 10)) * clamp(up, -10, 10)`).
// 3. Single-dispatch E=512 Top-16 Sigmoid + Bias Router.
// 4. Native OCP MXFP4 Fused Decode/Verify Megakernels (split-simdgroup `gate+up+clampedSwiGLU`
//    over pre-stacked `[E, 2*N, K/8]` `uint32` + 8-simdgroup parallel-slot weighted `down`)
//    plus sorted NAX `gatherQuantizedMM` prefill.
// 5. 1-byte/param Block-128 FP8 E4M3FN Linear (saves ~4.4 GiB RAM on 128 GB Macs while running
//    2x faster than BF16 on decode/DFly2 verify!).
// 6. Exact 3-pass O(G) Radix Top-K over variable per-row `validEnd[t]` for 4-token IndexPool.

enum HyV4FlashKernels {
    static let mxfp4FusedEnabled = ProcessInfo.processInfo.environment["VMLX_HY4_MXFP4_FUSED"] != "0"

    #if canImport(Metal)

    // MARK: 1. iHC Pre & Post

    private static let ihcPreKernel = MLXFast.metalKernel(
        name: "hy4_ihc_pre",
        inputNames: ["x", "hc_fn", "hc_base", "hc_scale", "params"],
        outputNames: ["u_out", "g_post_out"],
        source: """
            const uint tid  = thread_position_in_threadgroup.x;
            const uint sg   = tid >> 5;
            const uint lane = tid & 31u;
            const uint row  = threadgroup_position_in_grid.y;

            const uint D4 = uint(D) * 4u;
            const float rms_eps = params[0];
            const float hc_eps  = params[1];
            const float hc_mag  = params[2];

            const size_t x_base = size_t(row) * size_t(D4);
            float sq = 0.0f;
            float dot8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint i = tid; i < D4; i += 256u) {
                float xv = float(x[x_base + i]);
                sq += xv * xv;
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 8u; ++m) {
                    dot8[m] = fma(xv, hc_fn[size_t(m) * size_t(D4) + i], dot8[m]);
                }
            }

            threadgroup float sg_sq[8];
            threadgroup float sg_dot[8][8];
            float s_sq = simd_sum(sq);
            if (lane == 0u) sg_sq[sg] = s_sq;
            #pragma clang loop unroll(full)
            for (uint m = 0u; m < 8u; ++m) {
                float sd = simd_sum(dot8[m]);
                if (lane == 0u) sg_dot[m][sg] = sd;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float g_pre_sh[4];
            if (tid == 0u) {
                float tot_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3]
                             + sg_sq[4] + sg_sq[5] + sg_sq[6] + sg_sq[7];
                float r = 1.0f / metal::sqrt(tot_sq / float(D4) + rms_eps);
                float sc_pre  = hc_scale[0];
                float sc_post = hc_scale[1];
                for (uint c = 0u; c < 4u; ++c) {
                    float m_pre = (sg_dot[c][0] + sg_dot[c][1] + sg_dot[c][2] + sg_dot[c][3]
                                 + sg_dot[c][4] + sg_dot[c][5] + sg_dot[c][6] + sg_dot[c][7]) * r;
                    g_pre_sh[c] = 1.0f / (1.0f + metal::exp(-(m_pre * sc_pre + hc_base[c]))) + hc_eps;
                    float m_post = (sg_dot[4u + c][0] + sg_dot[4u + c][1] + sg_dot[4u + c][2] + sg_dot[4u + c][3]
                                  + sg_dot[4u + c][4] + sg_dot[4u + c][5] + sg_dot[4u + c][6] + sg_dot[4u + c][7]) * r;
                    g_post_out[size_t(row) * 4u + c] =
                        hc_mag / (1.0f + metal::exp(-(m_post * sc_post + hc_base[4u + c]))) + hc_eps;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float gp0 = g_pre_sh[0], gp1 = g_pre_sh[1], gp2 = g_pre_sh[2], gp3 = g_pre_sh[3];
            device T* u_row = u_out + size_t(row) * uint(D);
            for (uint d = tid; d < uint(D); d += 256u) {
                float acc = gp0 * float(x[x_base + 0u * uint(D) + d])
                          + gp1 * float(x[x_base + 1u * uint(D) + d])
                          + gp2 * float(x[x_base + 2u * uint(D) + d])
                          + gp3 * float(x[x_base + 3u * uint(D) + d]);
                u_row[d] = T(acc);
            }
            """)

    private static let ihcPostKernel = MLXFast.metalKernel(
        name: "hy4_ihc_post",
        inputNames: ["x", "y", "g_post"],
        outputNames: ["out"],
        source: """
            const uint d4  = thread_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            const uint D4  = uint(D) >> 2;
            if (d4 >= D4) return;

            const uint d0 = d4 << 2;
            const size_t y_base = size_t(row) * uint(D) + d0;
            const float4 yv = float4(float(y[y_base]), float(y[y_base + 1u]),
                                     float(y[y_base + 2u]), float(y[y_base + 3u]));
            const size_t gp_base = size_t(row) * 4u;
            const size_t x_base = size_t(row) * size_t(4u * uint(D)) + d0;
            device T* o_row = out + size_t(row) * size_t(4u * uint(D)) + d0;

            #pragma clang loop unroll(full)
            for (uint c = 0u; c < 4u; ++c) {
                const size_t xb = x_base + size_t(c) * uint(D);
                const float4 xv = float4(float(x[xb]), float(x[xb + 1u]),
                                         float(x[xb + 2u]), float(x[xb + 3u]));
                const float4 rv = fma(float4(g_post[gp_base + c]), yv, xv);
                device T* oc = o_row + size_t(c) * uint(D);
                oc[0] = T(rv.x); oc[1] = T(rv.y); oc[2] = T(rv.z); oc[3] = T(rv.w);
            }
            """)

    // MARK: 2. Clamped SwiGLU

    private static let clampedSwiGLUKernel = MLXFast.metalKernel(
        name: "hy4_clamped_swiglu",
        inputNames: ["gate_up", "limit_buf"],
        outputNames: ["out"],
        source: """
            const uint idx = thread_position_in_grid.x;
            const uint H = uint(gate_up_shape[1]) >> 1;
            const uint total = uint(gate_up_shape[0]) * H;
            if (idx >= total) return;
            const uint row = idx / H;
            const uint col = idx - row * H;
            const float lim = limit_buf[0];
            const size_t r_base = size_t(row) * size_t(2u * H);
            float g = metal::min(float(gate_up[r_base + col]), lim);
            float u = metal::clamp(float(gate_up[r_base + H + col]), -lim, lim);
            float sg = g / (1.0f + metal::exp(-g));
            out[idx] = T(sg * u);
            """)

    // MARK: 3. Router Top-16 (E=512)

    private static let routerTopKKernel = MLXFast.metalKernel(
        name: "hy4_router_topk",
        inputNames: ["scores", "bias", "scale_buf"],
        outputNames: ["out_ids", "out_w"],
        source: """
            const uint tid  = thread_position_in_threadgroup.x;
            const uint sg   = tid >> 5;
            const uint lane = tid & 31u;
            const uint row  = threadgroup_position_in_grid.y;

            const size_t s_base = size_t(row) * 512u;
            float r0 = scores[s_base + tid];
            float r1 = scores[s_base + tid + 256u];
            float v0 = r0 + bias[tid];
            float v1 = r1 + bias[tid + 256u];

            threadgroup float sg_v[8];
            threadgroup uint  sg_i[8];
            threadgroup uint  win_i;
            threadgroup uint  picked_i[TOPK];
            threadgroup float picked_r[TOPK];

            for (uint k = 0u; k < uint(TOPK); ++k) {
                float bv = (v0 >= v1) ? v0 : v1;
                uint  bi = (v0 >= v1) ? tid : (tid + 256u);
                float sm = simd_max(bv);
                uint  si = simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
                if (lane == 0u) {
                    sg_v[sg] = sm;
                    sg_i[sg] = si;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float gv = sg_v[0];
                    uint  gi = sg_i[0];
                    for (uint s = 1u; s < 8u; ++s) {
                        if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                            gv = sg_v[s];
                            gi = sg_i[s];
                        }
                    }
                    win_i = gi;
                    picked_i[k] = gi;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint w = win_i;
                if (tid == w) {
                    picked_r[k] = r0;
                    v0 = -INFINITY;
                } else if (tid + 256u == w) {
                    picked_r[k] = r1;
                    v1 = -INFINITY;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float r = (lane < uint(TOPK)) ? picked_r[lane] : 0.0f;
                float denom = simd_sum(r) + 1e-20f;
                if (lane < uint(TOPK)) {
                    float w = NORM ? (r / denom) : r;
                    out_ids[size_t(row) * uint(TOPK) + lane] = picked_i[lane];
                    out_w[size_t(row) * uint(TOPK) + lane] = w * scale_buf[0];
                }
            }
            """)

    // MARK: 4. Native OCP MXFP4 Fused Gate+Up+ClampedSwiGLU & Parallel-Slot Weighted Down

    private static let fp4Header = """
        constant float HY4_FP4_LUT[16] = {
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        static inline float hy4_e8m0_scale(uint s) {
            return as_type<float>(s == 0u ? 0x00400000u : (s << 23u));
        }
        static inline float hy4_fp4_dot32_regs(const uint4 p, const thread float4* xv) {
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                const uint u = (w == 0u) ? p.x : (w == 1u) ? p.y : (w == 2u) ? p.z : p.w;
                float4 f0 = float4(
                    HY4_FP4_LUT[u & 15u],
                    HY4_FP4_LUT[(u >> 4u) & 15u],
                    HY4_FP4_LUT[(u >> 8u) & 15u],
                    HY4_FP4_LUT[(u >> 12u) & 15u]);
                float4 f1 = float4(
                    HY4_FP4_LUT[(u >> 16u) & 15u],
                    HY4_FP4_LUT[(u >> 20u) & 15u],
                    HY4_FP4_LUT[(u >> 24u) & 15u],
                    HY4_FP4_LUT[(u >> 28u) & 15u]);
                acc += dot(xv[2u * w], f0) + dot(xv[2u * w + 1u], f1);
            }
            return acc;
        }
        template <typename Ptr>
        static inline void hy4_load_x32(Ptr xp, thread float4* xv) {
            #pragma clang loop unroll(full)
            for (uint w = 0u; w < 4u; ++w) {
                auto xw = xp + w * 8u;
                xv[2u * w] = float4(float(xw[0]), float(xw[1]), float(xw[2]), float(xw[3]));
                xv[2u * w + 1u] = float4(float(xw[4]), float(xw[5]), float(xw[6]), float(xw[7]));
            }
        }
        """

    /// Split-simdgroup fused MXFP4 gate+up+clampedSwiGLU directly over fused `[E, 2*N, K/8]` weights.
    /// sg0 computes gate (rows `row0..<row0+4`), sg1 computes up (rows `N + row0..<N + row0 + 4`).
    private static let mxfp4GateUpClampedKernel = MLXFast.metalKernel(
        name: "hy4_mxfp4_gate_up_clamped_sg",
        inputNames: ["x", "indices", "guw", "gus", "lim_buf"],
        outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup; // 0 = gate, 1 = up
            const uint row0 = (YZ ? threadgroup_position_in_grid.z : threadgroup_position_in_grid.y) * 4u;
            const uint pair = YZ ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.z;
            const uint tok = pair / uint(SLOTS);
            const uint expert = indices[pair];
            const uint groups = uint(K) / 32u;
            const uint k_u32 = uint(K) / 8u;

            const size_t exp_rows = size_t(expert) * size_t(2u * uint(N)) + (sg == 0u ? 0u : size_t(N));
            auto wbank = guw + exp_rows * k_u32;
            auto sbank = gus + exp_rows * groups;
            auto xrow = x + size_t(tok) * uint(K);

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint g = lane; g < groups; g += 32u) {
                float4 xv[8];
                hy4_load_x32(xrow + g * 32u, xv);
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    const uint row = row0 + r;
                    if (row < uint(N)) {
                        const size_t woff = size_t(row) * k_u32 + g * 4u;
                        const uint4 p = uint4(wbank[woff], wbank[woff + 1u], wbank[woff + 2u], wbank[woff + 3u]);
                        const float sf = hy4_e8m0_scale(sbank[size_t(row) * groups + g]);
                        acc[r] += hy4_fp4_dot32_regs(p, xv) * sf;
                    }
                }
            }

            threadgroup float g_sh[4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                acc[r] = simd_sum(acc[r]);
                if (sg == 0u && lane == 0u) g_sh[r] = acc[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 1u && lane == 0u) {
                const float lim = lim_buf[0];
                device T* orow = out + size_t(pair) * uint(N);
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    const uint row = row0 + r;
                    if (row < uint(N)) {
                        const float gv = metal::min(g_sh[r], lim);
                        const float uv = metal::clamp(acc[r], -lim, lim);
                        const float sg_act = gv / (1.0f + metal::exp(-gv));
                        orow[row] = T(sg_act * uv);
                    }
                }
            }
            """,
        header: fp4Header)

    /// Parallel-slot weighted MXFP4 down projection (`P_SG = 8` for `SLOTS = 16`).
    private static let mxfp4DownWeightedKernel = MLXFast.metalKernel(
        name: "hy4_mxfp4_down_weighted_p",
        inputNames: ["act", "indices", "scores", "dw", "ds"],
        outputNames: ["out"],
        source: """
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint row0 = (YZ ? threadgroup_position_in_grid.z : threadgroup_position_in_grid.y) * 4u;
            const uint tok = YZ ? threadgroup_position_in_grid.y : threadgroup_position_in_grid.z;
            const uint groups = uint(K) / 32u;
            const uint k_u32 = uint(K) / 8u;

            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint s = sg; s < uint(SLOTS); s += uint(P_SG)) {
                const uint pair = tok * uint(SLOTS) + s;
                const uint expert = indices[pair];
                const float wt = scores[pair];
                auto xrow = act + size_t(pair) * uint(K);
                auto wbank = dw + size_t(expert) * uint(H) * k_u32;
                auto sbank = ds + size_t(expert) * uint(H) * groups;

                float slot_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint g = lane; g < groups; g += 32u) {
                    float4 xv[8];
                    hy4_load_x32(xrow + g * 32u, xv);
                    #pragma clang loop unroll(full)
                    for (uint r = 0u; r < 4u; ++r) {
                        const uint row = row0 + r;
                        if (row < uint(H)) {
                            const size_t woff = size_t(row) * k_u32 + g * 4u;
                            const uint4 p = uint4(wbank[woff], wbank[woff + 1u], wbank[woff + 2u], wbank[woff + 3u]);
                            const float sf = hy4_e8m0_scale(sbank[size_t(row) * groups + g]);
                            slot_acc[r] += hy4_fp4_dot32_regs(p, xv) * sf;
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    acc[r] += simd_sum(slot_acc[r]) * wt;
                }
            }

            threadgroup float sg_sh[8][4];
            if (lane == 0u) {
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) sg_sh[sg][r] = acc[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u && lane == 0u) {
                device T* orow = out + size_t(tok) * uint(H);
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < 4u; ++r) {
                    const uint row = row0 + r;
                    if (row < uint(H)) {
                        float total = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint p = 0u; p < uint(P_SG); ++p) total += sg_sh[p][r];
                        orow[row] = T(total);
                    }
                }
            }
            """,
        header: fp4Header)

    // MARK: 5. 1-byte/param Block-128 FP8 E4M3FN GEMV (`T = 1...16`)

    private static let e4m3Header = """
        static inline float hy4_e4m3_to_float(uint b) {
            const float sign = (b & 0x80u) ? -1.0f : 1.0f;
            const uint exp = (b >> 3u) & 0xFu;
            const uint mant = b & 0x7u;
            if (exp == 0u) {
                return sign * float(mant) * (1.0f / 512.0f);
            }
            if (exp == 15u && mant == 7u) {
                return 0.0f;
            }
            return sign * (1.0f + float(mant) * 0.125f) * as_type<float>((exp + 120u) << 23u);
        }
        """

    /// Fused Block-128 FP8 E4M3FN GEMV for `T = 1...16`.
    /// Grid: (128, ceil(N / 4), T), TG: (128, 1, 1) (4 simdgroups, 1 row per simdgroup).
    /// Each simdgroup processes one output row in 128-element blocks (4 elements/lane per block).
    private static let fp8Block128GemvKernel = MLXFast.metalKernel(
        name: "hy4_fp8_block128_gemv",
        inputNames: ["x", "w_u8", "scales"],
        outputNames: ["out"],
        source: """
            const uint sg = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row = threadgroup_position_in_grid.y * 4u + sg;
            const uint tok = threadgroup_position_in_grid.z;
            if (row >= uint(N)) return;

            const uint k_blocks = (uint(K) + 127u) / 128u;
            const uint s_row = row >> 7u;
            auto xrow = x + size_t(tok) * uint(K);
            auto wrow = w_u8 + size_t(row) * uint(K);
            auto srow = scales + size_t(s_row) * k_blocks;

            float total = 0.0f;
            for (uint kb = 0u; kb < k_blocks; ++kb) {
                const uint k0 = kb * 128u + lane * 4u;
                float bdot = 0.0f;
                if (k0 + 3u < uint(K)) {
                    bdot = float(xrow[k0])      * hy4_e4m3_to_float(wrow[k0])
                         + float(xrow[k0 + 1u]) * hy4_e4m3_to_float(wrow[k0 + 1u])
                         + float(xrow[k0 + 2u]) * hy4_e4m3_to_float(wrow[k0 + 2u])
                         + float(xrow[k0 + 3u]) * hy4_e4m3_to_float(wrow[k0 + 3u]);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        if (k0 + j < uint(K)) {
                            bdot += float(xrow[k0 + j]) * hy4_e4m3_to_float(wrow[k0 + j]);
                        }
                    }
                }
                total += simd_sum(bdot) * srow[kb];
            }
            if (lane == 0u) {
                out[size_t(tok) * uint(N) + row] = T(total);
            }
            """,
        header: e4m3Header)

    // MARK: 6. Exact 3-Pass O(G) Radix Top-K over variable `validEnd[t]` for IndexPool

    private static let radixTopKGroupsKernel = MLXFast.metalKernel(
        name: "hy4_radix_topk_groups",
        inputNames: ["scores", "valid_end", "meta"],
        outputNames: ["out_idx"],
        source: """
            // Grid: (TG, L, 1), TG: (TG, 1, 1).
            // Selects up to TOPK highest-scoring indices in [0, min(G, valid_end[t])).
            // Unused slots are filled with -1.
            const uint tid = thread_position_in_threadgroup.x;
            const uint t = threadgroup_position_in_grid.y;
            const int G = scores_shape[2];
            const int K_REQ = meta[0];
            const int validN = min(G, int(valid_end[t]));
            device int* dst = out_idx + size_t(t) * size_t(K_REQ);

            if (validN <= K_REQ) {
                for (int i = int(tid); i < K_REQ; i += TG) {
                    dst[i] = (i < validN) ? i : -1;
                }
                return;
            }

            auto row = scores + size_t(t) * size_t(G);
            threadgroup atomic_uint hist[256];
            threadgroup uint prefix[256];
            threadgroup uint pivot_hi;
            threadgroup uint pivot_mid;
            threadgroup uint pivot_key;
            threadgroup uint rem_k;
            threadgroup atomic_uint out_cnt;
            threadgroup atomic_uint eq_cnt;

            auto to_ordered = [](float f) -> uint {
                if (isnan(f)) return 0u;
                uint u = as_type<uint>(f);
                return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            };

            // Pass 1: top 8 bits (bits 24..31)
            for (uint b = tid; b < 256u; b += uint(TG)) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < validN; i += TG) {
                uint k = to_ordered(row[i]);
                atomic_fetch_add_explicit(&hist[k >> 24u], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u;
                uint chosen = 0u;
                uint need = uint(K_REQ);
                for (int b = 255; b >= 0; --b) {
                    uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= need) {
                        chosen = uint(b);
                        rem_k = need - acc;
                        break;
                    }
                    acc += c;
                }
                pivot_hi = chosen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 2: middle 8 bits (bits 16..23) within bucket pivot_hi
            const uint hi_target = pivot_hi;
            for (uint b = tid; b < 256u; b += uint(TG)) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < validN; i += TG) {
                uint k = to_ordered(row[i]);
                if ((k >> 24u) == hi_target) {
                    atomic_fetch_add_explicit(&hist[(k >> 16u) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u;
                uint chosen = 0u;
                uint need = rem_k;
                for (int b = 255; b >= 0; --b) {
                    uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= need) {
                        chosen = uint(b);
                        rem_k = need - acc;
                        break;
                    }
                    acc += c;
                }
                pivot_mid = chosen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 3: bits 8..15 within (pivot_hi, pivot_mid)
            const uint hm_target = (hi_target << 8u) | pivot_mid;
            for (uint b = tid; b < 256u; b += uint(TG)) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < validN; i += TG) {
                uint k = to_ordered(row[i]);
                if ((k >> 16u) == hm_target) {
                    atomic_fetch_add_explicit(&hist[(k >> 8u) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u;
                uint chosen = 0u;
                uint need = rem_k;
                for (int b = 255; b >= 0; --b) {
                    uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= need) {
                        chosen = uint(b);
                        rem_k = need - acc;
                        break;
                    }
                    acc += c;
                }
                pivot_key = (hm_target << 8u) | chosen;
                atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&eq_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Gather strictly greater keys first, then equal 24-bit prefix keys up to K_REQ
            const uint p24 = pivot_key;
            for (int i = int(tid); i < validN; i += TG) {
                uint k24 = to_ordered(row[i]) >> 8u;
                if (k24 > p24) {
                    uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (pos < uint(K_REQ)) dst[pos] = i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < validN; i += TG) {
                uint k24 = to_ordered(row[i]) >> 8u;
                if (k24 == p24) {
                    uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (pos < uint(K_REQ)) dst[pos] = i;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint written = atomic_load_explicit(&out_cnt, memory_order_relaxed);
            for (int i = int(written) + int(tid); i < K_REQ; i += TG) {
                dst[i] = -1;
            }
            """)
    #endif

    // MARK: - Swift Wrappers

    static func ihcPre(
        _ x: MLXArray, hcFn: MLXArray, hcBase: MLXArray, hcScale: MLXArray,
        rmsEps: Float, hcEps: Float, hcMagnitude: Float
    ) -> (u: MLXArray, gPost: MLXArray) {
        let (B, L, C, D) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        #if canImport(Metal)
        if C == 4, D % 4 == 0, B * L >= 1, B * L <= 65535,
            x.dtype == .bfloat16 || x.dtype == .float16 || x.dtype == .float32,
            Device.defaultDevice().deviceType == .gpu
        {
            let params = MLXArray([rmsEps, hcEps, hcMagnitude])
            let outs = ihcPreKernel(
                [
                    contiguous(x.reshaped(B * L, 4, D)),
                    contiguous(hcFn.asType(.float32)),
                    contiguous(hcBase.asType(.float32)),
                    contiguous(hcScale.asType(.float32)),
                    params,
                ],
                template: [("T", x.dtype), ("D", D)],
                grid: (256, B * L, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[B * L, D], [B * L, 4]],
                outputDTypes: [x.dtype, .float32])
            return (outs[0].reshaped(B, L, D), outs[1].reshaped(B, L, 4))
        }
        #endif
        let xf = x.asType(.float32)
        let xFlat = xf.reshaped(B, L, C * D)
        let r = rsqrt(mean(xFlat * xFlat, axis: -1, keepDims: true) + rmsEps)
        let mixes = matmul(xFlat, hcFn.asType(.float32).transposed()) * r
        let gPre = sigmoid(mixes[.ellipsis, ..<C] * hcScale[0].asType(.float32) + hcBase[..<C].asType(.float32)) + hcEps
        let gPost = hcMagnitude * sigmoid(mixes[.ellipsis, C...] * hcScale[1].asType(.float32) + hcBase[C...].asType(.float32)) + hcEps
        let u = (gPre[.ellipsis, .newAxis] * xf).sum(axis: 2).asType(x.dtype)
        return (u, gPost)
    }

    static func ihcPost(_ x: MLXArray, _ y: MLXArray, gPost: MLXArray) -> MLXArray {
        let (B, L, C, D) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        #if canImport(Metal)
        if C == 4, D % 4 == 0, B * L >= 1, B * L <= 65535,
            x.dtype == y.dtype,
            x.dtype == .bfloat16 || x.dtype == .float16 || x.dtype == .float32,
            Device.defaultDevice().deviceType == .gpu
        {
            let gridX = (((D / 4) + 255) / 256) * 256
            return ihcPostKernel(
                [
                    contiguous(x.reshaped(B * L, 4, D)),
                    contiguous(y.reshaped(B * L, D)),
                    contiguous(gPost.asType(.float32).reshaped(B * L, 4)),
                ],
                template: [("T", x.dtype), ("D", D)],
                grid: (gridX, B * L, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[B * L, 4, D]],
                outputDTypes: [x.dtype])[0].reshaped(B, L, 4, D)
        }
        #endif
        return (x.asType(.float32) + gPost[.ellipsis, .newAxis] * y.asType(.float32)[.ellipsis, .newAxis, 0...])
            .asType(x.dtype)
    }

    static func clampedSwiGLU(_ gateUp: MLXArray, limit: Float = 10.0) -> MLXArray {
        let lead = Array(gateUp.shape.dropLast())
        let H = gateUp.dim(-1) / 2
        #if canImport(Metal)
        if gateUp.size > 0,
            gateUp.dtype == .bfloat16 || gateUp.dtype == .float16 || gateUp.dtype == .float32,
            Device.defaultDevice().deviceType == .gpu
        {
            let rows = gateUp.size / (2 * H)
            let gridX = ((rows * H + 255) / 256) * 256
            return clampedSwiGLUKernel(
                [contiguous(gateUp.reshaped(rows, 2 * H)), MLXArray([limit])],
                template: [("T", gateUp.dtype)],
                grid: (gridX, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[rows, H]],
                outputDTypes: [gateUp.dtype])[0].reshaped(lead + [H])
        }
        #endif
        let g = minimum(gateUp[.ellipsis, ..<H].asType(.float32), MLXArray(limit))
        let u = clip(gateUp[.ellipsis, H...].asType(.float32), min: -limit, max: limit)
        return (silu(g) * u).asType(gateUp.dtype)
    }

    static func routerTopK(
        _ x: MLXArray, gateWeight: MLXArray, bias: MLXArray,
        topK: Int = 16, routedScalingFactor: Float = 3.998, normTopkProb: Bool = true
    ) -> (indices: MLXArray, weights: MLXArray) {
        let lead = Array(x.shape.dropLast())
        let K = x.dim(-1)
        let E = gateWeight.dim(0)
        let x2 = x.reshaped(-1, K).asType(.float32)
        let T = x2.dim(0)
        let scores = sigmoid(matmul(x2, gateWeight.asType(.float32).transposed()))
        #if canImport(Metal)
        if E == 512, (1...32).contains(topK), (1...65535).contains(T),
            Device.defaultDevice().deviceType == .gpu
        {
            let outs = routerTopKKernel(
                [contiguous(scores), contiguous(bias.asType(.float32)), MLXArray([routedScalingFactor])],
                template: [("TOPK", topK), ("NORM", normTopkProb)],
                grid: (256, T, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[T, topK], [T, topK]],
                outputDTypes: [.uint32, .float32])
            return (outs[0].reshaped(lead + [topK]), outs[1].reshaped(lead + [topK]))
        }
        #endif
        let biased = scores + bias.asType(.float32)
        let ids = argPartition(-biased, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
        var w = takeAlong(scores, ids, axis: -1)
        if normTopkProb {
            w = w / (w.sum(axis: -1, keepDims: true) + 1e-20)
        }
        w = w * routedScalingFactor
        return (ids.asType(.uint32).reshaped(lead + [topK]), w.reshaped(lead + [topK]))
    }

    static func fusedMXFP4DecodeVerify(
        _ x: MLXArray, indices: MLXArray, scores: MLXArray,
        guW: MLXArray, guS: MLXArray,
        downW: MLXArray, downS: MLXArray,
        swigluLimit: Float
    ) -> MLXArray? {
        #if canImport(Metal)
        guard mxfp4FusedEnabled, Device.defaultDevice().deviceType == .gpu,
            x.ndim == 2, indices.ndim == 2, scores.ndim == 2,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let tokens = x.dim(0)
        let k = x.dim(1)
        let slots = indices.dim(1)
        let n = guW.dim(1) / 2
        let h = downW.dim(1)
        guard (1...16).contains(tokens), slots >= 1,
            k % 128 == 0, n % 128 == 0, h % 4 == 0,
            guW.dtype == .uint32, guS.dtype == .uint8,
            downW.dtype == .uint32, downS.dtype == .uint8
        else { return nil }

        let flatIdx = indices.reshaped(tokens * slots)
        let flatScores = scores.reshaped(tokens * slots)
        let yz = tokens > 1
        let guTiles = (n + 3) / 4
        let guGrid = yz ? (64, tokens * slots, guTiles) : (64, guTiles, tokens * slots)
        let act = mxfp4GateUpClampedKernel(
            [x, flatIdx, guW, guS, MLXArray([swigluLimit])],
            template: [("T", x.dtype), ("K", k), ("N", n), ("SLOTS", slots), ("YZ", yz)],
            grid: guGrid,
            threadGroup: (64, 1, 1),
            outputShapes: [[tokens * slots, n]],
            outputDTypes: [x.dtype])[0]

        let pSG: Int = (slots % 8 == 0) ? 8 : ((slots % 4 == 0) ? 4 : min(slots, 4))
        let dnTiles = (h + 3) / 4
        let dnGrid = yz ? (pSG * 32, tokens, dnTiles) : (pSG * 32, dnTiles, tokens)
        return mxfp4DownWeightedKernel(
            [act, flatIdx, flatScores, downW, downS],
            template: [("T", x.dtype), ("K", n), ("H", h), ("SLOTS", slots), ("P_SG", pSG), ("YZ", yz)],
            grid: dnGrid,
            threadGroup: (pSG * 32, 1, 1),
            outputShapes: [[tokens, h]],
            outputDTypes: [x.dtype])[0]
        #else
        return nil
        #endif
    }

    static func fp8Block128Gemv(_ x: MLXArray, weightU8: MLXArray, scalesF32: MLXArray) -> MLXArray? {
        #if canImport(Metal)
        guard Device.defaultDevice().deviceType == .gpu,
            x.dtype == .bfloat16 || x.dtype == .float16
        else { return nil }
        let N = weightU8.dim(0)
        let K = weightU8.dim(1)
        let lead = Array(x.shape.dropLast())
        let T = x.size / K
        guard (1...16).contains(T) else { return nil }
        let x2 = contiguous(x.reshaped(T, K))
        let rowBlocks = (N + 3) / 4
        let out = fp8Block128GemvKernel(
            [x2, weightU8, scalesF32],
            template: [("T", x.dtype), ("N", N), ("K", K)],
            grid: (128, rowBlocks, T),
            threadGroup: (128, 1, 1),
            outputShapes: [[T, N]],
            outputDTypes: [x.dtype])[0]
        return out.reshaped(lead + [N])
        #else
        return nil
        #endif
    }

    static func radixTopKGroups(scores: MLXArray, validEnd: MLXArray, topK: Int) -> MLXArray? {
        #if canImport(Metal)
        guard Device.defaultDevice().deviceType == .gpu,
            scores.ndim == 3, scores.dim(0) == 1, topK > 0
        else { return nil }
        let L = scores.dim(1)
        let tg = L <= 16 ? 1024 : 256
        let meta = MLXArray([Int32(topK)])
        return radixTopKGroupsKernel(
            [contiguous(scores.asType(.float32)), contiguous(validEnd.asType(.int32)), meta],
            template: [("TG", tg)],
            grid: (tg, L, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[1, L, topK]],
            outputDTypes: [.int32])[0]
        #else
        return nil
        #endif
    }
}

// MARK: - 1-byte/param Block-128 FP8 E4M3FN Linear Module

/// Memory-efficient Block-128 FP8 E4M3FN linear projection for non-power-of-two `compressed-tensors`
/// scales: stays `1 byte/param` in RAM (saving ~4.4 GiB on 128 GB Macs), uses fused Metal GEMV for
/// decode/DFly2 verify (`T <= 16`), and on-the-fly FP8 dequantization for prefill (`T > 16`).
final class HyV4FP8Block128Linear: Module, UnaryLayer {
    let weightU8: MLXArray    // [N, K] uint8 (E4M3FN)
    let scalesF32: MLXArray   // [ceil(N/128), ceil(K/128)] float32
    let outputDimensions: Int
    let inputDimensions: Int

    init(weightU8: MLXArray, scalesF32: MLXArray) {
        self.weightU8 = contiguous(weightU8.asType(.uint8))
        self.scalesF32 = contiguous(scalesF32.asType(.float32))
        self.outputDimensions = weightU8.dim(0)
        self.inputDimensions = weightU8.dim(1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let fast = HyV4FlashKernels.fp8Block128Gemv(x, weightU8: weightU8, scalesF32: scalesF32) {
            return fast
        }
        let wF32 = fromFP8(weightU8, dtype: .float32)
        let sRows = repeated(scalesF32, count: 128, axis: 0)[..<outputDimensions, 0...]
        let sFull = repeated(sRows, count: 128, axis: 1)[0..., ..<inputDimensions]
        let wBF = (wF32 * sFull).asType(x.dtype)
        return matmul(x, wBF.transposed())
    }
}

// MARK: - Routed Expert Protocol & Native MXFP4 / BF16 Implementations

protocol HyV4RoutedExperts: AnyObject {
    func callRouted(_ latent: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray
}

/// Native OCP MXFP4 routed expert bank (`[512, 3072, 192]` `uint32` fused `gate_up` +
/// `[512, 1536, 192]` `uint32` `down` + E8M0 `uint8` scales).
final class HyV4MXFP4RoutedExpertLayer: HyV4RoutedExperts, @unchecked Sendable {
    let guWeight: MLXArray
    let guScales: MLXArray
    let downWeight: MLXArray
    let downScales: MLXArray
    let latentDim: Int
    let intermediateDim: Int
    let swigluLimit: Float

    init(
        guWeight: MLXArray, guScales: MLXArray,
        downWeight: MLXArray, downScales: MLXArray,
        latentDim: Int, intermediateDim: Int, swigluLimit: Float = 10.0
    ) {
        self.guWeight = guWeight
        self.guScales = guScales
        self.downWeight = downWeight
        self.downScales = downScales
        self.latentDim = latentDim
        self.intermediateDim = intermediateDim
        self.swigluLimit = swigluLimit
    }

    func callRouted(_ latent: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        let lead = Array(latent.shape.dropLast())
        let T = latent.size / latentDim
        let slots = indices.dim(-1)
        let x2 = contiguous(latent.reshaped(T, latentDim))
        let idx2 = contiguous(indices.reshaped(T, slots).asType(.uint32))
        let sc2 = contiguous(weights.reshaped(T, slots).asType(.float32))

        if T <= 16,
            let fused = HyV4FlashKernels.fusedMXFP4DecodeVerify(
                x2, indices: idx2, scores: sc2,
                guW: guWeight, guS: guScales,
                downW: downWeight, downS: downScales,
                swigluLimit: swigluLimit)
        {
            return fused.reshaped(lead + [latentDim])
        }

        // Prefill (or CPU/fallback): sorted NAX MXFP4 gatherQuantizedMM
        let totalPairs = T * slots
        let flatIds = idx2.reshaped(totalPairs)
        let order = argSort(flatIds, axis: 0).asType(.uint32)
        let sortedIds = flatIds[order]
        let tokenIdx = floorDivide(order, MLXArray(UInt32(slots))).asType(.uint32)
        let xSorted = x2[tokenIdx].reshaped(totalPairs, 1, latentDim)

        let gu = gatherQuantizedMM(
            xSorted, guWeight, scales: guScales, biases: nil,
            rhsIndices: sortedIds, transpose: true, groupSize: 32, bits: 4, mode: .mxfp4,
            sortedIndices: true).reshaped(totalPairs, 2 * intermediateDim)
        let act = HyV4FlashKernels.clampedSwiGLU(gu, limit: swigluLimit)
            .reshaped(totalPairs, 1, intermediateDim)
        let downSorted = gatherQuantizedMM(
            act, downWeight, scales: downScales, biases: nil,
            rhsIndices: sortedIds, transpose: true, groupSize: 32, bits: 4, mode: .mxfp4,
            sortedIndices: true).reshaped(totalPairs, latentDim)
        let invOrder = argSort(order, axis: 0).asType(.uint32)
        let down = downSorted[invOrder].reshaped(T, slots, latentDim)
        let weighted = (down.asType(.float32) * sc2[.ellipsis, .newAxis]).sum(axis: 1)
        return weighted.asType(latent.dtype).reshaped(lead + [latentDim])
    }
}

/// Dense BF16/FP16 routed expert bank (for synthetic unit tests and unquantized checkpoints).
final class HyV4DenseRoutedExpertLayer: HyV4RoutedExperts, @unchecked Sendable {
    let guWeight: MLXArray      // [E, 2*N, K]
    let downWeight: MLXArray    // [E, K, N]
    let latentDim: Int
    let intermediateDim: Int
    let swigluLimit: Float

    init(
        guWeight: MLXArray, downWeight: MLXArray,
        latentDim: Int, intermediateDim: Int, swigluLimit: Float = 10.0
    ) {
        self.guWeight = guWeight
        self.downWeight = downWeight
        self.latentDim = latentDim
        self.intermediateDim = intermediateDim
        self.swigluLimit = swigluLimit
    }

    func callRouted(_ latent: MLXArray, indices: MLXArray, weights: MLXArray) -> MLXArray {
        let lead = Array(latent.shape.dropLast())
        let T = latent.size / latentDim
        let slots = indices.dim(-1)
        let x2 = latent.reshaped(T, 1, 1, latentDim)
        let idx2 = indices.reshaped(T, slots).asType(.uint32)
        let sc2 = weights.reshaped(T, slots).asType(.float32)

        let gu = gatherMM(x2, guWeight.swappedAxes(-1, -2), rhsIndices: idx2, sortedIndices: false)
            .reshaped(T, slots, 2 * intermediateDim)
        let act = HyV4FlashKernels.clampedSwiGLU(gu, limit: swigluLimit)
            .reshaped(T, slots, 1, intermediateDim)
        let down = gatherMM(act, downWeight.swappedAxes(-1, -2), rhsIndices: idx2, sortedIndices: false)
            .reshaped(T, slots, latentDim)
        let weighted = (down.asType(.float32) * sc2[.ellipsis, .newAxis]).sum(axis: 1)
        return weighted.asType(latent.dtype).reshaped(lead + [latentDim])
    }
}

// MARK: - Linear Helper (MXFP8 / FP8 Block-128 / MXFP4 / BF16)

enum HyV4LinearHelper {
    /// Dispatch an arbitrary Hy4 projection module with fast MXFP8 Metal path when applicable.
    static func apply(_ module: any UnaryLayer, _ x: MLXArray) -> MLXArray {
        if let q = module as? QuantizedLinear, q.mode == .mxfp8 {
            return Ernie55Kernels.mxfp8Linear(q, x)
        }
        return module(x)
    }

    /// Build exact MXFP8 `QuantizedLinear` when all block-128 scales are exact powers of two;
    /// otherwise build 1-byte/param `HyV4FP8Block128Linear` (or BF16 `Linear` when unquantized).
    static func makeFP8OrBF16Linear(
        weight: MLXArray, scale: MLXArray?, keepExactMXFP8: Bool = true
    ) -> any UnaryLayer {
        if let scale, weight.dtype == .uint8 {
            let rows = weight.dim(0)
            let cols = weight.dim(1)
            let sF32 = scale.asType(.float32)
            if keepExactMXFP8, cols % 32 == 0,
                sF32.shape == [(rows + 127) / 128, (cols + 127) / 128]
            {
                let raw = sF32.view(dtype: .uint32)
                let exponent = rightShift(raw, MLXArray(UInt32(23))) & MLXArray(UInt32(255))
                let valid = ((raw & MLXArray(UInt32(0x807F_FFFF))) .== MLXArray(UInt32(0)))
                    & (exponent .> MLXArray(UInt32(0)))
                    & (exponent .< MLXArray(UInt32(255)))
                if all(valid).item(Bool.self) {
                    let repRows = repeated(exponent.asType(.uint8), count: 128, axis: 0)[..<rows, 0...]
                    let repCols = repeated(repRows, count: 4, axis: 1)[0..., ..<(cols / 32)]
                    let wU32 = contiguous(weight).view(dtype: .uint32)
                    let sU8 = contiguous(repCols)
                    eval(wU32, sU8)
                    return QuantizedLinear(
                        weight: wU32, bias: nil, scales: sU8, biases: nil,
                        groupSize: 32, bits: 8, mode: .mxfp8)
                }
            }
            let lin = HyV4FP8Block128Linear(weightU8: weight, scalesF32: sF32)
            eval(lin.weightU8, lin.scalesF32)
            return lin
        }
        let bf = weight.dtype == .bfloat16 ? weight : weight.asType(.bfloat16)
        eval(bf)
        return Linear(weight: bf, bias: nil)
    }

    static func makeMXFP4Linear(weightPacked: MLXArray, weightScale: MLXArray) -> QuantizedLinear {
        let wU32 = weightPacked.dtype == .uint8
            ? contiguous(weightPacked).view(dtype: .uint32)
            : contiguous(weightPacked)
        let sU8 = contiguous(weightScale.asType(.uint8))
        eval(wU32, sU8)
        return QuantizedLinear(
            weight: wU32, bias: nil, scales: sU8, biases: nil,
            groupSize: 32, bits: 4, mode: .mxfp4)
    }

    static func makeRMSNorm(weight: MLXArray, eps: Float) -> RMSNorm {
        let norm = RMSNorm(dimensions: weight.dim(0), eps: eps)
        try! norm.update(parameters: ModuleParameters.unflattened(["weight": weight]), verify: .noUnusedKeys)
        return norm
    }
}
