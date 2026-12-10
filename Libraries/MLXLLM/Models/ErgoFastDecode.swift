// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

/// Fast Metal decode kernels for Amazon Ergo JANGHT (ported from vMLX Python `models/ergo/fast_decode.py`).
public enum ErgoFastDecode {
    public static var fastDecodeEnabled: Bool {
        let raw = ProcessInfo.processInfo.environment["ERGO_FAST_DECODE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "1"
        return !["0", "false", "off", "no"].contains(raw)
    }

    public static var gqaSplitKSDPAEnabled: Bool {
        let raw = ProcessInfo.processInfo.environment["ERGO_GQA_SPLITK_SDPA"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "1"
        return !["0", "false", "off", "no"].contains(raw)
    }

    private static let lock = NSLock()
    private nonisolated(unsafe) static var qkvNRKernels: [String: MLXFast.MLXFastKernel] = [:]
    private nonisolated(unsafe) static var qkvNRTKernels: [String: MLXFast.MLXFastKernel] = [:]
    private nonisolated(unsafe) static var splitKS1Kernels: [String: MLXFast.MLXFastKernel] = [:]
    private nonisolated(unsafe) static var splitKS2Kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static func metalType(_ dtype: DType) -> String? {
        switch dtype {
        case .bfloat16: return "bfloat16_t"
        case .float16: return "half"
        case .float32: return "float"
        default: return nil
        }
    }

    private static func lit(_ v: Float) -> String {
        "as_type<float>(\(v.bitPattern)u)"
    }

    // MARK: - Fused QKV Split + RMSNorm + Traditional RoPE

    private static func qkvNormRoPEKernel(
        nQ: Int, nKV: Int, qkvDT: String, outDT: String, eps: Float, doRoPE: Bool, ropeTheta: Float
    ) -> MLXFast.MLXFastKernel {
        let key = "nr_\(nQ)_\(nKV)_\(doRoPE ? 1 : 0)_\(qkvDT)_\(outDT)_\(eps.bitPattern)_\(ropeTheta.bitPattern)"
        lock.lock()
        if let cached = qkvNRKernels[key] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        let totH = nQ + 2 * nKV
        let ropeBody: String = doRoPE ? """
              float pos = float(off[0] + l);
              for (uint p = 0u; p < 2u; p++) {
                uint pair_idx = lane * 2u + p;
                float freq = pos * metal::pow(\(lit(ropeTheta)), -float(pair_idx * 2u) * \(lit(1.0 / 128.0)));
                float c = metal::cos(freq), s = metal::sin(freq);
                float a = vals[p * 2u], b = vals[p * 2u + 1u];
                vals[p * 2u] = a * c - b * s;
                vals[p * 2u + 1u] = a * s + b * c;
              }
            """ : ""

        let src = """
            uint lane = thread_index_in_simdgroup;
            uint h = threadgroup_position_in_grid.x;
            uint l = threadgroup_position_in_grid.y;
            uint b = threadgroup_position_in_grid.z;
            uint L = dims[0];
            size_t in_base = (((size_t)b * L + l) * \(totH)u + h) * 128u + lane * 4u;
            if (h < \(nQ)u) {
              float vals[4];
              float ss = 0.0f;
              for (uint i = 0u; i < 4u; i++) {
                float v = float(qkv[in_base + i]);
                vals[i] = v;
                ss += v * v;
              }
              float inv_r = metal::rsqrt(simd_sum(ss) * \(lit(1.0 / 128.0)) + \(lit(eps)));
              for (uint i = 0u; i < 4u; i++) vals[i] = vals[i] * inv_r * qw[lane * 4u + i];
              \(ropeBody)
              size_t out_base = (((size_t)b * \(nQ)u + h) * L + l) * 128u + lane * 4u;
              for (uint i = 0u; i < 4u; i++) q_out[out_base + i] = \(outDT)(vals[i]);
            } else if (h < \(nQ + nKV)u) {
              uint kh = h - \(nQ)u;
              float vals[4];
              float ss = 0.0f;
              for (uint i = 0u; i < 4u; i++) {
                float v = float(qkv[in_base + i]);
                vals[i] = v;
                ss += v * v;
              }
              float inv_r = metal::rsqrt(simd_sum(ss) * \(lit(1.0 / 128.0)) + \(lit(eps)));
              for (uint i = 0u; i < 4u; i++) vals[i] = vals[i] * inv_r * kw[lane * 4u + i];
              \(ropeBody)
              size_t out_base = (((size_t)b * \(nKV)u + kh) * L + l) * 128u + lane * 4u;
              for (uint i = 0u; i < 4u; i++) k_out[out_base + i] = \(outDT)(vals[i]);
            } else {
              uint vh = h - \(nQ + nKV)u;
              size_t out_base = (((size_t)b * \(nKV)u + vh) * L + l) * 128u + lane * 4u;
              for (uint i = 0u; i < 4u; i++) v_out[out_base + i] = \(outDT)(qkv[in_base + i]);
            }
            """
        let kernel = MLXFast.metalKernel(
            name: "ergo_qkv_nr_q\(nQ)_kv\(nKV)_r\(doRoPE ? 1 : 0)_\(qkvDT)_\(outDT)",
            inputNames: ["qkv", "qw", "kw", "off", "dims"],
            outputNames: ["q_out", "k_out", "v_out"],
            source: src
        )
        lock.lock()
        qkvNRKernels[key] = kernel
        lock.unlock()
        return kernel
    }

    public static func fusedQKVNormRoPE(
        qkv: MLXArray,
        qw: MLXArray,
        kw: MLXArray,
        nHeads: Int,
        nKVHeads: Int,
        eps: Float,
        doRoPE: Bool,
        ropeTheta: Float,
        offset: Int,
        outDType: DType = .bfloat16
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard fastDecodeEnabled,
            let qkvDT = metalType(qkv.dtype),
            let outDT = metalType(outDType)
        else { return nil }
        let B = qkv.dim(0)
        let L = qkv.dim(1)
        let totH = nHeads + 2 * nKVHeads
        let kernel = qkvNormRoPEKernel(
            nQ: nHeads, nKV: nKVHeads, qkvDT: qkvDT, outDT: outDT, eps: eps, doRoPE: doRoPE, ropeTheta: ropeTheta
        )
        let outs = kernel(
            [
                qkv.reshaped([B * L * totH * 128]),
                qw.asType(.float32),
                kw.asType(.float32),
                MLXArray([UInt32(offset)]),
                MLXArray([UInt32(L)]),
            ],
            grid: (totH * 32, L, B),
            threadGroup: (32, 1, 1),
            outputShapes: [
                [B, nHeads, L, 128],
                [B, nKVHeads, L, 128],
                [B, nKVHeads, L, 128],
            ],
            outputDTypes: [outDType, outDType, outDType]
        )
        return (outs[0], outs[1], outs[2])
    }

    // MARK: - Fused QKV Split + RMSNorm + Precomputed Float64 RoPE Tables (>32K context)

    private static func qkvNormRoPETablesKernel(
        nQ: Int, nKV: Int, qkvDT: String, outDT: String, eps: Float
    ) -> MLXFast.MLXFastKernel {
        let key = "nrt_\(nQ)_\(nKV)_\(qkvDT)_\(outDT)_\(eps.bitPattern)"
        lock.lock()
        if let cached = qkvNRTKernels[key] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        let totH = nQ + 2 * nKV
        let ropeBody = """
              for (uint p = 0u; p < 2u; p++) {
                uint pair_idx = lane * 2u + p;
                uint tbl_idx = l * 64u + pair_idx;
                float c = cos_tbl[tbl_idx], s = sin_tbl[tbl_idx];
                float a = vals[p * 2u], b = vals[p * 2u + 1u];
                vals[p * 2u] = a * c - b * s;
                vals[p * 2u + 1u] = a * s + b * c;
              }
            """
        let src = """
            uint lane = thread_index_in_simdgroup;
            uint h = threadgroup_position_in_grid.x;
            uint l = threadgroup_position_in_grid.y;
            uint b = threadgroup_position_in_grid.z;
            uint L = dims[0];
            size_t in_base = (((size_t)b * L + l) * \(totH)u + h) * 128u + lane * 4u;
            if (h < \(nQ)u) {
              float vals[4];
              float ss = 0.0f;
              for (uint i = 0u; i < 4u; i++) {
                float v = float(qkv[in_base + i]);
                vals[i] = v;
                ss += v * v;
              }
              float inv_r = metal::rsqrt(simd_sum(ss) * \(lit(1.0 / 128.0)) + \(lit(eps)));
              for (uint i = 0u; i < 4u; i++) vals[i] = vals[i] * inv_r * qw[lane * 4u + i];
              \(ropeBody)
              size_t out_base = (((size_t)b * \(nQ)u + h) * L + l) * 128u + lane * 4u;
              for (uint i = 0u; i < 4u; i++) q_out[out_base + i] = \(outDT)(vals[i]);
            } else if (h < \(nQ + nKV)u) {
              uint kh = h - \(nQ)u;
              float vals[4];
              float ss = 0.0f;
              for (uint i = 0u; i < 4u; i++) {
                float v = float(qkv[in_base + i]);
                vals[i] = v;
                ss += v * v;
              }
              float inv_r = metal::rsqrt(simd_sum(ss) * \(lit(1.0 / 128.0)) + \(lit(eps)));
              for (uint i = 0u; i < 4u; i++) vals[i] = vals[i] * inv_r * kw[lane * 4u + i];
              \(ropeBody)
              size_t out_base = (((size_t)b * \(nKV)u + kh) * L + l) * 128u + lane * 4u;
              for (uint i = 0u; i < 4u; i++) k_out[out_base + i] = \(outDT)(vals[i]);
            } else {
              uint vh = h - \(nQ + nKV)u;
              size_t out_base = (((size_t)b * \(nKV)u + vh) * L + l) * 128u + lane * 4u;
              for (uint i = 0u; i < 4u; i++) v_out[out_base + i] = \(outDT)(qkv[in_base + i]);
            }
            """
        let kernel = MLXFast.metalKernel(
            name: "ergo_qkv_nrt_q\(nQ)_kv\(nKV)_\(qkvDT)_\(outDT)",
            inputNames: ["qkv", "qw", "kw", "cos_tbl", "sin_tbl", "dims"],
            outputNames: ["q_out", "k_out", "v_out"],
            source: src
        )
        lock.lock()
        qkvNRTKernels[key] = kernel
        lock.unlock()
        return kernel
    }

    public static func fusedQKVNormRoPETables(
        qkv: MLXArray,
        qw: MLXArray,
        kw: MLXArray,
        cosTable: MLXArray,
        sinTable: MLXArray,
        nHeads: Int,
        nKVHeads: Int,
        eps: Float,
        outDType: DType = .bfloat16
    ) -> (MLXArray, MLXArray, MLXArray)? {
        guard fastDecodeEnabled,
            let qkvDT = metalType(qkv.dtype),
            let outDT = metalType(outDType)
        else { return nil }
        let B = qkv.dim(0)
        let L = qkv.dim(1)
        let totH = nHeads + 2 * nKVHeads
        let kernel = qkvNormRoPETablesKernel(
            nQ: nHeads, nKV: nKVHeads, qkvDT: qkvDT, outDT: outDT, eps: eps
        )
        let outs = kernel(
            [
                qkv.reshaped([B * L * totH * 128]),
                qw.asType(.float32),
                kw.asType(.float32),
                cosTable.reshaped([-1]),
                sinTable.reshaped([-1]),
                MLXArray([UInt32(L)]),
            ],
            grid: (totH * 32, L, B),
            threadGroup: (32, 1, 1),
            outputShapes: [
                [B, nHeads, L, 128],
                [B, nKVHeads, L, 128],
                [B, nKVHeads, L, 128],
            ],
            outputDTypes: [outDType, outDType, outDType]
        )
        return (outs[0], outs[1], outs[2])
    }

    // MARK: - Cooperative Threadgroup GQA Split-K Flash-Decoding (Global Layers, H=64, KV=8, D=128)

    private static func splitKS1Kernel(L: Int, v4t: String) -> MLXFast.MLXFastKernel {
        let key = "s1_L\(L)_\(v4t)"
        lock.lock()
        if let cached = splitKS1Kernels[key] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        let src = """
            constexpr uint L = \(L)u;
            constexpr uint BT = 8u;
            uint lane = thread_position_in_threadgroup.x;
            uint sg = thread_position_in_threadgroup.y;
            uint split_id = threadgroup_position_in_grid.y;
            uint h_kv = threadgroup_position_in_grid.z;
            uint S = dims[0];
            uint S_alloc = dims[1];
            uint NS = dims[2];
            uint S_base = dims[3];
            float scale_log2e = as_type<float>(dims[4]);

            uint chunk = (S + NS - 1u) / NS;
            uint k_start = split_id * chunk;
            uint k_end = min(k_start + chunk, S);
            uint h_q = h_kv * 8u + sg;
            if (k_start >= k_end) {
                for (uint r = 0u; r < L; r++) {
                    uint out_idx = (h_q * L + r) * NS + split_id;
                    if (lane == 0u) { M_part[out_idx] = -1e30f; L_part[out_idx] = 0.0f; }
                }
                return;
            }

            const device \(v4t)* Q4 = (const device \(v4t)*)Q;
            const device \(v4t)* K4 = (const device \(v4t)*)K;
            const device \(v4t)* V4 = (const device \(v4t)*)V;

            threadgroup \(v4t) Ks[BT][32];
            threadgroup \(v4t) Vs[BT][32];

            float4 qv[L];
            float4 ov[L];
            float mv[L];
            float lv[L];
            _Pragma("clang loop unroll(full)") for (uint r = 0u; r < L; r++) {
                qv[r] = float4(Q4[(h_q * L + r) * 32u + lane]) * scale_log2e;
                ov[r] = float4(0.0f);
                mv[r] = -1e30f;
                lv[r] = 0.0f;
            }

            size_t kv_head_off = (size_t)h_kv * (size_t)S_alloc * 32ul + (size_t)lane;
            uint k_main_end = min(k_end, S_base);

            uint t = k_start;
            for (; t + BT <= k_main_end; t += BT) {
                size_t off = kv_head_off + (size_t)(t + sg) * 32ul;
                Ks[sg][lane] = K4[off];
                Vs[sg][lane] = V4[off];
                threadgroup_barrier(mem_flags::mem_threadgroup);

                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < L; r++) {
                    float sc[BT];
                    float bmax = mv[r];
                    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < BT; j++) {
                        sc[j] = simd_sum(dot(qv[r], float4(Ks[j][lane])));
                        bmax = max(bmax, sc[j]);
                    }
                    float alpha = fast::exp2(mv[r] - bmax);
                    ov[r] *= alpha;
                    float l_acc = lv[r] * alpha;
                    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < BT; j++) {
                        float p = fast::exp2(sc[j] - bmax);
                        l_acc += p;
                        ov[r] += p * float4(Vs[j][lane]);
                    }
                    mv[r] = bmax;
                    lv[r] = l_acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (; t < k_end; t++) {
                size_t off = kv_head_off + (size_t)t * 32ul;
                float4 kv = float4(K4[off]);
                float4 vv = float4(V4[off]);
                _Pragma("clang loop unroll(full)") for (uint r = 0u; r < L; r++) {
                    if (t <= S_base + r) {
                        float s = simd_sum(dot(qv[r], kv));
                        float m_new = max(mv[r], s);
                        float alpha = fast::exp2(mv[r] - m_new);
                        float beta = fast::exp2(s - m_new);
                        lv[r] = lv[r] * alpha + beta;
                        ov[r] = ov[r] * alpha + beta * vv;
                        mv[r] = m_new;
                    }
                }
            }

            device float4* O4 = (device float4*)O_part;
            _Pragma("clang loop unroll(full)") for (uint r = 0u; r < L; r++) {
                uint out_idx = (h_q * L + r) * NS + split_id;
                float inv_l = (lv[r] > 0.0f) ? (1.0f / lv[r]) : 0.0f;
                O4[out_idx * 32u + lane] = ov[r] * inv_l;
                if (lane == 0u) {
                    M_part[out_idx] = mv[r];
                    L_part[out_idx] = lv[r];
                }
            }
            """
        let kernel = MLXFast.metalKernel(
            name: "ergo_gqa_splitk_s1_L\(L)_\(v4t)",
            inputNames: ["Q", "K", "V", "dims"],
            outputNames: ["O_part", "M_part", "L_part"],
            source: src
        )
        lock.lock()
        splitKS1Kernels[key] = kernel
        lock.unlock()
        return kernel
    }

    private static func splitKS2Kernel(v4t: String) -> MLXFast.MLXFastKernel {
        lock.lock()
        if let cached = splitKS2Kernels[v4t] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        let src = """
            uint lane = thread_position_in_threadgroup.x;
            uint hr = threadgroup_position_in_grid.y;
            uint NS = dims[2];
            const device float4* O4 = (const device float4*)O_part;
            device \(v4t)* Out4 = (device \(v4t)*)Out;
            float m_max = -1e30f;
            for (uint s = 0u; s < NS; s++) {
                if (L_part[hr * NS + s] > 0.0f) m_max = max(m_max, M_part[hr * NS + s]);
            }
            float4 acc = float4(0.0f);
            float l_sum = 0.0f;
            for (uint s = 0u; s < NS; s++) {
                float ls = L_part[hr * NS + s];
                if (ls <= 0.0f) continue;
                float w = ls * fast::exp2(M_part[hr * NS + s] - m_max);
                l_sum += w;
                acc += w * O4[(hr * NS + s) * 32u + lane];
            }
            Out4[hr * 32u + lane] = \(v4t)(acc * ((l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f));
            """
        let kernel = MLXFast.metalKernel(
            name: "ergo_gqa_splitk_s2_\(v4t)",
            inputNames: ["O_part", "M_part", "L_part", "dims"],
            outputNames: ["Out"],
            source: src
        )
        lock.lock()
        splitKS2Kernels[v4t] = kernel
        lock.unlock()
        return kernel
    }

    /// Zero-copy GQA Split-K Flash-Decoding directly over `KVCacheSimple.rawStorageBuffers`.
    public static func gqaSplitKSDPA(
        q: MLXArray,
        cache: KVCache?,
        scale: Float,
        isCausalOrUnmasked: Bool
    ) -> MLXArray? {
        guard fastDecodeEnabled, gqaSplitKSDPAEnabled, isCausalOrUnmasked,
            let simple = cache as? KVCacheSimple,
            let (kBuf, vBuf, S) = simple.rawStorageBuffers
        else { return nil }
        guard q.ndim == 4, kBuf.ndim == 4, vBuf.ndim == 4 else { return nil }
        let B = q.dim(0), H = q.dim(1), L = q.dim(2), D = q.dim(3)
        guard B == 1, H == 64, D == 128, L >= 1, L <= 8 else { return nil }
        guard q.dtype == .bfloat16 || q.dtype == .float16 else { return nil }
        guard kBuf.dim(1) == 8, kBuf.dim(3) == 128, kBuf.dtype == q.dtype, vBuf.dtype == q.dtype else { return nil }
        let SAlloc = kBuf.dim(2)
        guard S >= 1024, S <= SAlloc, vBuf.dim(2) == SAlloc else { return nil }

        let NS = S < 4096 ? 16 : (S < 16384 ? 32 : 64)
        let v4t = q.dtype == .bfloat16 ? "bfloat4" : "half4"
        let scaleLog2e = (scale * Float(1.0 / log(2.0))).bitPattern
        let dims = MLXArray([UInt32(S), UInt32(SAlloc), UInt32(NS), UInt32(S - L), scaleLog2e])

        let k1 = splitKS1Kernel(L: L, v4t: v4t)
        let k2 = splitKS2Kernel(v4t: v4t)
        let s1 = k1(
            [q.reshaped([-1]), kBuf.reshaped([-1]), vBuf.reshaped([-1]), dims],
            grid: (32, 8 * NS, 8),
            threadGroup: (32, 8, 1),
            outputShapes: [[H * L * NS * D], [H * L * NS], [H * L * NS]],
            outputDTypes: [.float32, .float32, .float32]
        )
        let s2 = k2(
            [s1[0], s1[1], s1[2], dims],
            grid: (32, H * L, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [[H * L * D]],
            outputDTypes: [q.dtype]
        )
        return s2[0].reshaped([B, H, L, D])
    }
}
