// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// M5+ NAX INT8xINT8 -> INT32 JANGH (`jh2`/`jh3`/`jh4`) expert-sorted prefill kernel for mixed
// `JANGT gu + JANGH H32 dn` layers (`15/40` of DeepSeek-V4.1 `1214` `JANGHT1.4`, `28/40` of
// `JANGHT3.0`, and Qwen4 `JANGHT2.3`/`3.0`).
//
// Because the input is already Hadamard-32 rotated by `JANGTPrefillInt8Kernel` (`rotateH32: true`),
// activations have flat per-row dynamic range. Quantizing codebook levels once at kernel-build time
// into exact odd-symmetric `int8_t` constants (`q = round(level * 127 / max_abs_level)`) eliminates
// all FP math from the weight tile decoder and runs `matmul2d<int8_t, int8_t, int32_t>` with direct
// device `tA` (`5 KB` TG SRAM) and register-direct `get_multidimensional_index` epilogue.

import Foundation
import MLX
import MLXFast

enum JANGHPrefillInt8Kernel {
    /// `VMLX_JANGH_PREFILL_INT8=0` disables and keeps BF16 `JANGHPrefillKernel`.
    /// Default ON on M5+ NAX GPUs (`JANGTPrefillKernel.usesNAX`).
    static var enabled: Bool {
        guard JANGTPrefillKernel.usesNAX else { return false }
        guard let raw = getenv("VMLX_JANGH_PREFILL_INT8") else { return true }
        return !["0", "false", "off", "no"].contains(String(cString: raw).lowercased())
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    private static let mppHeader = """
        #include <metal_stdlib>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        """

    // MARK: - 1. Fast per-row symmetric INT8 quantization (no rotation; inputs already H32-rotated)

    private static func quantRowsSource(width: Int) -> String {
        return """
            constexpr uint K = \(width)u;
            constexpr uint K4 = K / 4u;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = sg * 32u + lane;
            const uint r = threadgroup_position_in_grid.y;
            if (r >= uint(ROWS)) return;

            threadgroup float sg_max[4];
            const size_t row_off = (size_t)r * K;
            float local_max = 0.0f;

            for (uint c4 = tid; c4 < K4; c4 += 128u) {
              const uint base = c4 * 4u;
              const float v0 = float(x[row_off + base]);
              const float v1 = float(x[row_off + base + 1u]);
              const float v2 = float(x[row_off + base + 2u]);
              const float v3 = float(x[row_off + base + 3u]);
              local_max = max(local_max, max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
            }

            float sm = simd_max(local_max);
            if (lane == 0u) sg_max[sg] = sm;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float rmax = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
            const float safe_max = max(rmax, 1e-8f);
            const float inv_sc = 127.0f / safe_max;
            if (tid == 0u) xscale[r] = safe_max * (1.0f / 127.0f);

            device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
            for (uint c4 = tid; c4 < K4; c4 += 128u) {
              const uint base = c4 * 4u;
              float4 fv = float4(
                  float(x[row_off + base]), float(x[row_off + base + 1u]),
                  float(x[row_off + base + 2u]), float(x[row_off + base + 3u]));
              dst4[c4] = char4(clamp(rint(fv * inv_sc), -127.0f, 127.0f));
            }
            """
    }

    static func quantizeRowsInt8(_ x: MLXArray) -> (xq: MLXArray, xscale: MLXArray)? {
        let rows = x.dim(0), width = x.dim(1)
        guard rows > 0, width > 0, width % 64 == 0,
            [.bfloat16, .float16, .float32].contains(x.dtype)
        else { return nil }
        let name = "vmlx_jh_quant_i8_k\(width)_\(JANGTKernels.metalType(x.dtype))"
        lock.lock()
        let k: MLXFast.MLXFastKernel
        if let cached = kernels[name] {
            k = cached
            lock.unlock()
        } else {
            lock.unlock()
            // METAL-ONLY: case 2. Guarded by usesNAX + GPU device at call site.
            let built = MLXFast.metalKernel(
                name: name,
                inputNames: ["x"],
                outputNames: ["xq", "xscale"],
                source: quantRowsSource(width: width),
                ensureRowContiguous: true)
            lock.lock()
            kernels[name] = built
            k = built
            lock.unlock()
        }
        let outs = k(
            [contiguous(x)],
            template: [("ROWS", rows)],
            grid: (128, rows, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, width], [rows]],
            outputDTypes: [.int8, .float32])
        return (outs[0], outs[1])
    }

    // MARK: - 2. Branchless Odd-Symmetric Int8 Codebook Decoders (`bits = 2, 3, 4`)

    private static func quantizedMagnitudes(bits: Int, alpha: Float, beta: Float) -> (mags: [Int], invScale: Float) {
        let halfCount = 1 << (bits - 1)
        let levels = (0 ..< halfCount).map { idx -> Float in
            let u = Float(idx) + 0.5
            return u * alpha.addingProduct(beta, u * u)
        }
        let maxAbs = max(levels.last ?? 1.0, 1e-8)
        let qScale = Float(127.0) / maxAbs
        let mags = levels.map { max(1, min(127, Int(($0 * qScale).rounded()))) }
        return (mags, maxAbs / 127.0)
    }

    private static func decodeHelperSource(bits: Int, mags: [Int]) -> String {
        switch bits {
        case 2:
            // Branchless 2-bit odd-symmetric decode: 0->-M1, 1->-M0, 2->+M0, 3->+M1
            let m0 = mags[0], m1 = mags[1]
            return """
                static inline int8_t jh_q2(uint c) {
                  const int8_t m = ((c ^ (c >> 1u)) & 1u) ? int8_t(\(m0)) : int8_t(\(m1));
                  return (c & 2u) ? m : int8_t(-m);
                }
                static inline void jh_dec32_i8(const device uint32_t* r, threadgroup int8_t* d) {
                  const uint w0 = r[0], w1 = r[1];
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
                  d4[0] = char4(jh_q2(w0 & 3u), jh_q2((w0 >> 2) & 3u), jh_q2((w0 >> 4) & 3u), jh_q2((w0 >> 6) & 3u));
                  d4[1] = char4(jh_q2((w0 >> 8) & 3u), jh_q2((w0 >> 10) & 3u), jh_q2((w0 >> 12) & 3u), jh_q2((w0 >> 14) & 3u));
                  d4[2] = char4(jh_q2((w0 >> 16) & 3u), jh_q2((w0 >> 18) & 3u), jh_q2((w0 >> 20) & 3u), jh_q2((w0 >> 22) & 3u));
                  d4[3] = char4(jh_q2((w0 >> 24) & 3u), jh_q2((w0 >> 26) & 3u), jh_q2((w0 >> 28) & 3u), jh_q2((w0 >> 30) & 3u));
                  d4[4] = char4(jh_q2(w1 & 3u), jh_q2((w1 >> 2) & 3u), jh_q2((w1 >> 4) & 3u), jh_q2((w1 >> 6) & 3u));
                  d4[5] = char4(jh_q2((w1 >> 8) & 3u), jh_q2((w1 >> 10) & 3u), jh_q2((w1 >> 12) & 3u), jh_q2((w1 >> 14) & 3u));
                  d4[6] = char4(jh_q2((w1 >> 16) & 3u), jh_q2((w1 >> 18) & 3u), jh_q2((w1 >> 20) & 3u), jh_q2((w1 >> 22) & 3u));
                  d4[7] = char4(jh_q2((w1 >> 24) & 3u), jh_q2((w1 >> 26) & 3u), jh_q2((w1 >> 28) & 3u), jh_q2((w1 >> 30) & 3u));
                }
                """
        case 3:
            let (m0, m1, m2, m3) = (mags[0], mags[1], mags[2], mags[3])
            // 32 3-bit values = 96 bits = 3 uint32 words!
            return """
                static inline int8_t jh_q3(uint c) {
                  const uint mi = (c & 4u) ? (c & 3u) : (3u - (c & 3u));
                  const int8_t m01 = (mi & 1u) ? int8_t(\(m1)) : int8_t(\(m0));
                  const int8_t m23 = (mi & 1u) ? int8_t(\(m3)) : int8_t(\(m2));
                  const int8_t m = (mi & 2u) ? m23 : m01;
                  return (c & 4u) ? m : int8_t(-m);
                }
                static inline void jh_dec32_i8(const device uint32_t* r, threadgroup int8_t* d) {
                  const uint w0 = r[0], w1 = r[1], w2 = r[2];
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
                  d4[0] = char4(jh_q3(w0 & 7u), jh_q3((w0 >> 3) & 7u), jh_q3((w0 >> 6) & 7u), jh_q3((w0 >> 9) & 7u));
                  d4[1] = char4(jh_q3((w0 >> 12) & 7u), jh_q3((w0 >> 15) & 7u), jh_q3((w0 >> 18) & 7u), jh_q3((w0 >> 21) & 7u));
                  d4[2] = char4(jh_q3((w0 >> 24) & 7u), jh_q3((w0 >> 27) & 7u), jh_q3(((w0 >> 30) | (w1 << 2)) & 7u), jh_q3((w1 >> 1) & 7u));
                  d4[3] = char4(jh_q3((w1 >> 4) & 7u), jh_q3((w1 >> 7) & 7u), jh_q3((w1 >> 10) & 7u), jh_q3((w1 >> 13) & 7u));
                  d4[4] = char4(jh_q3((w1 >> 16) & 7u), jh_q3((w1 >> 19) & 7u), jh_q3((w1 >> 22) & 7u), jh_q3((w1 >> 25) & 7u));
                  d4[5] = char4(jh_q3((w1 >> 28) & 7u), jh_q3(((w1 >> 31) | (w2 << 1)) & 7u), jh_q3((w2 >> 2) & 7u), jh_q3((w2 >> 5) & 7u));
                  d4[6] = char4(jh_q3((w2 >> 8) & 7u), jh_q3((w2 >> 11) & 7u), jh_q3((w2 >> 14) & 7u), jh_q3((w2 >> 17) & 7u));
                  d4[7] = char4(jh_q3((w2 >> 20) & 7u), jh_q3((w2 >> 23) & 7u), jh_q3((w2 >> 26) & 7u), jh_q3((w2 >> 29) & 7u));
                }
                """
        case 4:
            let m = mags
            // 32 4-bit values = 128 bits = 4 uint32 words!
            return """
                static inline int8_t jh_q4(uint c) {
                  const uint mi = (c & 8u) ? (c & 7u) : (7u - (c & 7u));
                  const int8_t m01 = (mi & 1u) ? int8_t(\(m[1])) : int8_t(\(m[0]));
                  const int8_t m23 = (mi & 1u) ? int8_t(\(m[3])) : int8_t(\(m[2]));
                  const int8_t m45 = (mi & 1u) ? int8_t(\(m[5])) : int8_t(\(m[4]));
                  const int8_t m67 = (mi & 1u) ? int8_t(\(m[7])) : int8_t(\(m[6]));
                  const int8_t m03 = (mi & 2u) ? m23 : m01;
                  const int8_t m47 = (mi & 2u) ? m67 : m45;
                  const int8_t mv = (mi & 4u) ? m47 : m03;
                  return (c & 8u) ? mv : int8_t(-mv);
                }
                static inline void jh_dec32_i8(const device uint32_t* r, threadgroup int8_t* d) {
                  threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
                  #pragma clang loop unroll(full)
                  for (uint wi = 0; wi < 4u; ++wi) {
                    const uint w = r[wi];
                    d4[wi * 2u]      = char4(jh_q4(w & 15u), jh_q4((w >> 4) & 15u), jh_q4((w >> 8) & 15u), jh_q4((w >> 12) & 15u));
                    d4[wi * 2u + 1u] = char4(jh_q4((w >> 16) & 15u), jh_q4((w >> 20) & 15u), jh_q4((w >> 24) & 15u), jh_q4((w >> 28) & 15u));
                  }
                }
                """
        default:
            preconditionFailure("JANGHPrefillInt8Kernel only supports bits 2, 3, 4")
        }
    }

    private static func kernelSource(bits: Int, invScale: Float, outType: String) -> String {
        let wordsPer32 = bits  // 32 * bits / 32 == bits uint32 words!
        let wordsPer64 = 2 * bits
        return """
            constexpr int BM = 64, BN = 64, BK = 64, PAD = 80;
            const int M = meta[0], N = meta[1], K = meta[2], EXPERTS = meta[3], SEGMENTS = meta[4];
            const uint3 tid = threadgroup_position_in_grid;
            const uint sgi = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint ltid = sgi * 32u + lane;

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
            const uint index = indices[y_row];

            if (index >= uint(EXPERTS)) {
              for (int q = int(ltid); q < tgp_bm * tgp_bn; q += 128) {
                y[(size_t)(y_row + q / tgp_bn) * N + (y_col + q % tgp_bn)] = \(outType)(as_type<float>(0x7fc00000u));
              }
              return;
            }

            threadgroup int8_t Wg[BN * PAD];  // 5 KB TG SRAM!

            const uint bi = ltid >> 1u;
            const uint hf = ltid & 1u;
            const bool w_ok = int(bi) < tgp_bn;
            const int row_words = (K / 32) * \(bits);
            const device uint32_t* rg = w_ok
                ? (wg + ((size_t)index * N + (y_col + bi)) * (size_t)row_words + hf * \(wordsPer32)u)
                : wg;

            const uint tm = (sgi / 2u) * 32u;
            const uint tn = (sgi % 2u) * 32u;
            const bool sg_active = (int(tm) < tgp_bm) && (int(tn) < tgp_bn);
            const int valid_m = min(32, max(0, M - (y_row + int(tm))));

            constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tG(Wg + tn * PAD, dextents<int32_t, 2>(PAD, 32));
            auto accG = op.template get_destination_cooperative_tensor<
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>, decltype(tG), int32_t>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < accG.get_capacity(); ++i) accG[i] = 0;

            for (int k0 = 0; k0 < K; k0 += BK) {
              if (w_ok) {
                jh_dec32_i8(rg, Wg + bi * PAD + hf * 32u);
              } else {
                threadgroup ulong* wg8 = reinterpret_cast<threadgroup ulong*>(Wg + bi * PAD + hf * 32u);
                wg8[0] = 0ul; wg8[1] = 0ul; wg8[2] = 0ul; wg8[3] = 0ul;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (sg_active) {
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                    const_cast<device int8_t*>(x) + (size_t)(y_row + tm) * K + k0,
                    dextents<int32_t, 2>(K, valid_m));
                op.run(tA, tG, accG);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              rg += \(wordsPer64)u;
            }

            if (sg_active) {
              #pragma clang loop unroll(full)
              for (uint16_t i = 0; i < accG.get_capacity(); ++i) {
                auto idx2 = accG.get_multidimensional_index(i);
                const int col = int(tn) + int(idx2[0]);
                const int row = int(tm) + int(idx2[1]);
                if (row < tgp_bm && col < tgp_bn) {
                  const float xsc = xscale[y_row + row] * \(invScale)f;
                  const float wsc = float(sg[(size_t)index * N + (y_col + col)]);
                  y[(size_t)(y_row + row) * N + (y_col + col)] = \(outType)(float(accG[i]) * (xsc * wsc));
                }
              }
            }
            """
    }

    private static func kernel(
        bits: Int, alpha: Float, beta: Float, outDType: DType
    ) -> MLXFast.MLXFastKernel {
        let outType = JANGTKernels.metalType(outDType)
        let (mags, invScale) = quantizedMagnitudes(bits: bits, alpha: alpha, beta: beta)
        let magKey = mags.map(String.init).joined(separator: "_")
        let name = "vmlx_jh_pf_i8_b\(bits)_\(magKey)_\(outType)"
        lock.lock()
        if let cached = kernels[name] { lock.unlock(); return cached }
        lock.unlock()

        let header = mppHeader + decodeHelperSource(bits: bits, mags: mags) + "\n"
        // METAL-ONLY: case 2. Guarded by usesNAX + GPU device at call site.
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: ["x", "xscale", "wg", "sg", "indices", "meta", "expert_offsets", "tile_offsets"],
            outputNames: ["y"],
            source: kernelSource(bits: bits, invScale: invScale, outType: outType),
            header: header,
            ensureRowContiguous: false)
        lock.lock()
        kernels[name] = built
        lock.unlock()
        return built
    }

    /// Single-projection INT8 NAX JANGH (`jh2`/`jh3`/`jh4`) down prefill on already-rotated `hidden`.
    static func projectDown(
        _ hidden: MLXArray, packed: MLXArray, scales: MLXArray,
        bits: Int, alpha: Float, beta: Float,
        sortedIDs: MLXArray, plan: JANGTPrefillKernel.ExpertTilePlan,
        outputDType: DType
    ) -> MLXArray? {
        guard enabled, [2, 3, 4].contains(bits), plan.tileRows == 64,
            hidden.ndim == 2, hidden.dim(1) % 64 == 0,
            packed.ndim == 3, scales.dtype == .float16,
            [.bfloat16, .float16].contains(outputDType),
            let (xq, xscale) = quantizeRowsInt8(hidden)
        else { return nil }
        let m = hidden.dim(0), kin = hidden.dim(1), n = packed.dim(1), experts = packed.dim(0)
        guard packed.shape == [experts, n, (kin / 32) * bits], scales.shape == [experts, n]
        else { return nil }
        let meta = MLXArray([Int32(m), Int32(n), Int32(kin), Int32(experts), Int32(plan.segments)])
        let idx = sortedIDs.size < 8
            ? concatenated([sortedIDs, broadcast(sortedIDs[(sortedIDs.size - 1)...], to: [8 - sortedIDs.size])])
            : sortedIDs
        let k = kernel(bits: bits, alpha: alpha, beta: beta, outDType: outputDType)
        return k(
            [xq, xscale, packed, scales, contiguous(idx.asType(.uint32)), meta, plan.starts, plan.tiles],
            grid: (((n + 63) / 64) * 128, (m + 63) / 64 + plan.segments, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [outputDType])[0]
    }
}
