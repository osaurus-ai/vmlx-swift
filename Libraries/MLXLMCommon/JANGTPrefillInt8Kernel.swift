// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// M5+ NAX INT8xINT8 -> INT32 JANGT expert-sorted prefill kernels (`80+ TOPS` realized vs `~30 TFLOPS` BF16).
//
// Because JANGT routed expert inputs are blockwise Hadamard-128 rotated (`H128(x * s)`), activations are
// near-Gaussian with no channel outliers. Symmetric per-row INT8 activation quantization + constant-scale
// INT8 decoding of the 12-bit Gaussian trellis state (`Q = 55.0`, max |q| <= 125.6 < 127) runs native
// `mpp::tensor_ops::matmul2d<int8_t, int8_t, int32_t>` with:
//   - packed `char4` trellis decode + 80-byte padded TG SRAM (0 bank conflicts);
//   - cached `ulong2` indirect `source_rows` load for gate+up (zero `[M, K]` gather copy);
//   - direct device-memory `tA` for down_proj (`5 KB` TG SRAM, zero `Xsh` copy!);
//   - register-direct `get_multidimensional_index` epilogue (zero `store(tC)`, zero `g_i32[32]` spill);
//   - support for layer-wide `gateOutliers` (`1..2`, `1214` L15/L35-39), inline `rotateH32` (`1214` mixed
//     `JANGT gu + JANGH dn` layers), and TG-hoisted per-expert `downOutliers` (`32x` fewer `h_raw` reads).

import Foundation
import MLX
import MLXFast

enum JANGTPrefillInt8Kernel {
    /// `VMLX_JANGT_PREFILL_INT8=0` disables and keeps the BF16 NAX trellis prefill kernel.
    /// Default ON on M5+ NAX GPUs (`JANGHPrefillKernel.nativeBackend == .nax`).
    static var enabled: Bool {
        guard JANGTPrefillKernel.usesNAX else { return false }
        guard let raw = getenv("VMLX_JANGT_PREFILL_INT8") else { return true }
        return !["0", "false", "off", "no"].contains(String(cString: raw).lowercased())
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var kernels: [String: MLXFast.MLXFastKernel] = [:]

    /// Fixed trellis quantization scale: across all 4096 12-bit states (`|raw| < 2.0`, `isd <= 1.14`),
    /// `|(raw - mu) * isd| <= 2.283`, so `Q = 55.0` keeps `|q| <= 125.6 <= 127` with zero saturation.
    static let weightQuantScale: Float = 55.0
    static let weightInvScale: Float = 1.0 / 55.0

    private static let mppHeader = """
        #include <metal_stdlib>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        """

    // MARK: - 1. Fused H128 rotation + per-row symmetric INT8 quantization (1 launch, half TG SRAM, char4 stores)

    private static func rotQuantSource(width: Int, perRowSigns: Bool) -> String {
        let sidx = perRowSigns ? "sidx[r]" : "0u"
        return """
            constexpr uint K = \(width)u;
            constexpr uint NBLK = K / 128u;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = sg * 32u + lane;
            const uint r = threadgroup_position_in_grid.y;
            if (r >= uint(ROWS)) return;

            threadgroup half rot_tg[K];
            threadgroup float sg_max[8];

            const device float* sv = s + (size_t)(\(sidx)) * K;
            const size_t row_off = (size_t)r * K;
            float local_max = 0.0f;

            for (uint blk = sg; blk < NBLK; blk += 8u) {
              const uint base = blk * 128u + lane * 4u;
              float v[4];
              #pragma clang loop unroll(full)
              for (uint i = 0; i < 4u; ++i) {
                v[i] = float(x[row_off + base + i]) * sv[base + i];
              }
              { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
              { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
              for (uint d = 1u; d < 32u; d <<= 1u) {
                bool upper = (lane & d) != 0u;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4u; ++i) {
                  float o = simd_shuffle_xor(v[i], d);
                  v[i] = upper ? (o - v[i]) : (v[i] + o);
                }
              }
              #pragma clang loop unroll(full)
              for (uint i = 0; i < 4u; ++i) {
                const float rv = clamp(v[i] * 0.08838834764831845f, -65504.0f, 65504.0f);
                rot_tg[base + i] = half(rv);
                local_max = max(local_max, abs(rv));
              }
            }

            float sm = simd_max(local_max);
            if (lane == 0u) sg_max[sg] = sm;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float rmax = sg_max[0];
            #pragma clang loop unroll(full)
            for (int i = 1; i < 8; ++i) rmax = max(rmax, sg_max[i]);
            const float safe_max = max(rmax, 1e-8f);
            const float inv_sc = 127.0f / safe_max;
            if (tid == 0u) xscale[r] = safe_max * (1.0f / 127.0f);

            const threadgroup half4* rh4 = reinterpret_cast<const threadgroup half4*>(rot_tg);
            device char4* dst4 = reinterpret_cast<device char4*>(xq + row_off);
            constexpr uint K4 = K / 4u;
            for (uint c4 = tid; c4 < K4; c4 += 256u) {
              float4 fv = clamp(rint(float4(rh4[c4]) * inv_sc), -127.0f, 127.0f);
              dst4[c4] = char4(fv);
            }
            """
    }

    static func rotateAndQuantize(
        _ x: MLXArray, signs: MLXArray, rowExperts: MLXArray? = nil
    ) -> (xq: MLXArray, xscale: MLXArray)? {
        let rows = x.dim(0), width = x.dim(1)
        // TG SRAM holds `half rot_tg[width]` (<= 12 KB for width <= 6144).
        guard rows > 0, width % 128 == 0, width <= 6144,
            [.bfloat16, .float16, .float32].contains(x.dtype)
        else { return nil }
        let perRow = rowExperts != nil
        let name = "vmlx_jt_rot_q8_v2_k\(width)_\(JANGTKernels.metalType(x.dtype))_\(perRow ? 1 : 0)"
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
                inputNames: perRow ? ["x", "s", "sidx"] : ["x", "s"],
                outputNames: ["xq", "xscale"],
                source: rotQuantSource(width: width, perRowSigns: perRow),
                ensureRowContiguous: true)
            lock.lock()
            kernels[name] = built
            k = built
            lock.unlock()
        }
        var inputs = [contiguous(x), contiguous(signs)]
        if let rowExperts { inputs.append(contiguous(rowExperts.asType(.uint32))) }
        let outs = k(
            inputs,
            template: [("ROWS", rows)],
            grid: (256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, width], [rows]],
            outputDTypes: [.int8, .float32])
        return (outs[0], outs[1])
    }

    // MARK: - 2. INT8xINT8 -> INT32 NAX Expert-Aligned Trellis Prefill Kernel (v2)

    private static func decode16Int8Source(k: Double) -> String {
        let (mu0, mu1, isd0, isd1) = JANGTKernelSource.statsLiterals(k)
        let so = JANGTCode.stepOffsets(k, 9)
        let mult = JANGTCode.mult[k]!
        let mask = (1 << JANGTCode.stateBits) - 1
        let load = JANGTKernelSource.windowLoad(k: k, l: JANGTCode.stateBits) { $0 == 0 ? "r[wi]" : "r[wi + \($0)]" }
        var steps: [String] = []
        for j in 0 ..< 4 {
            let ex0 = JANGTKernelSource.stepExtract(so[2 * j], l: JANGTCode.stateBits)
            let ex1 = JANGTKernelSource.stepExtract(so[2 * j + 1], l: JANGTCode.stateBits)
            steps.append(
                "{ uint s0 = (\(ex0)) & \(mask)u; uint s1 = (\(ex1)) & \(mask)u;"
                    + " half2 v0 = fma(as_type<half2>(((s0 * \(mult)u) & \(JANGTCode.mask2)u) | \(JANGTCode.orb2)u), hq_sc, hq_bs);"
                    + " half2 v1 = fma(as_type<half2>(((s1 * \(mult)u) & \(JANGTCode.mask2)u) | \(JANGTCode.orb2)u), hq_sc, hq_bs);"
                    + " d4[\(j)] = char4(char2(rint(v0)), char2(rint(v1))); }")
        }
        return """
            static inline void jt_dec16_i8(const device uint32_t* r, uint b, threadgroup int8_t* d) {
              const half2 hq_sc = half2(half((\(isd0)) * \(weightQuantScale)f), half((\(isd1)) * \(weightQuantScale)f));
              const half2 hq_bs = half2(half(-(\(mu0)) * (\(isd0)) * \(weightQuantScale)f), half(-(\(mu1)) * (\(isd1)) * \(weightQuantScale)f));
              uint wi = b >> 5; uint sh = b & 31u; (void)sh;
              \(load)
              threadgroup char4* d4 = reinterpret_cast<threadgroup char4*>(d);
              \(steps.joined(separator: " "))
            }
            """
    }

    private static func activationHelper(_ activation: JANGTActivation) -> String {
        """
        static inline float jt_act(float g, float u, float lim) {
          if (lim > 0.0f) { g = min(g, lim); u = clamp(u, -lim, lim); }
          return \(activation.metalValue(g: "g", u: "u"));
        }
        """
    }

    private static func kernelSource(
        k: Double, words: Int, outType: String, fused: Bool, hasSrcRows: Bool,
        gateOutliers: Int, downOutliers: Int, rotateH32: Bool, activation: JANGTActivation
    ) -> String {
        let pl16 = JANGTCode.laneBits(k)
        _ = activation
        let rowScaleExpr = hasSrcRows ? "xscale[src_rows[y_row + row]]" : "xscale[y_row + row]"

        // TG SRAM layout:
        //   fused (`gate+up`, `BM=64, BN=64, BK=64`, 8 SGs = 256 threads): `smem[16384]` holds
        //     `Xsh(5120) | Wg(5120) | Wu(5120)` = 15,360 B during K-loop; SGs 0..3 compute Gate (`acc`)
        //     while SGs 4..7 compute Up (`acc`), halving register pressure and per-thread trellis decode!
        //     In epilogue `smem` aliases `float G_ep[64 * 64]` (16,384 B) for Gate->Up handoff (and
        //     cooperative 8-SG H32 butterfly).
        //   single (`down`, `BM=64, BN=64, BK=64`, 4 SGs = 128 threads): direct device `tA`, only `Wg[5120]`
        //     (`5 KB` TG SRAM for max occupancy!), aliased to `tg_oc + tg_h` during `downOutliers` epilogue.
        let bn = 64
        let smemDecl: String
        if fused {
            smemDecl = """
                threadgroup uchar smem[16384];
                threadgroup int8_t* Xsh = reinterpret_cast<threadgroup int8_t*>(smem);
                threadgroup int8_t* Wg  = Xsh + BM * PAD;
                threadgroup int8_t* Wu  = Wg  + BN * PAD;
                """
        } else {
            smemDecl = """
                threadgroup uchar smem[5120];
                threadgroup int8_t* Wg = reinterpret_cast<threadgroup int8_t*>(smem);
                """
        }

        let xPrep: String
        let xLoadInLoop: String
        let tADecl: String
        let tAInLoop: String
        let tAType: String
        if hasSrcRows {
            tAType = "tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>"
            xPrep = """
                // 256 threads -> 1 `ulong2` (16 B) per thread for cooperative 64x64 Xsh load (0 src_rows loads in K-loop).
                const int r0 = int(ltid >> 2u);
                const uint c0 = (ltid & 3u) << 4u;
                const bool v0 = r0 < tgp_bm;
                const device int8_t* xp0 = v0 ? (x + (size_t)src_rows[y_row + r0] * K + c0) : x;
                threadgroup ulong2* xd0 = reinterpret_cast<threadgroup ulong2*>(Xsh + r0 * PAD + c0);
                """
            xLoadInLoop = """
                  *xd0 = v0 ? *reinterpret_cast<const device ulong2*>(xp0 + k0) : ulong2(0ul);
                """
            tADecl = """
                tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tA(Xsh + tm * PAD, dextents<int32_t, 2>(PAD, 32));
                """
            tAInLoop = ""
        } else {
            tAType = "tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>"
            xPrep = """
                const int valid_m = min(32, max(0, M - (y_row + int(tm))));
                """
            xLoadInLoop = ""
            tADecl = ""
            tAInLoop = """
                  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                      const_cast<device int8_t*>(x) + (size_t)(y_row + tm) * K + k0,
                      dextents<int32_t, 2>(K, valid_m));
                """
        }

        let gateOutlSetup: String
        let gateOutlAddGate: String
        let gateOutlAddUp: String
        if fused && gateOutliers > 0 {
            gateOutlSetup = """
                threadgroup float tg_xo[64 * \(gateOutliers)];
                for (int q = int(ltid); q < tgp_bm * \(gateOutliers); q += 256) {
                  const int rr = q / \(gateOutliers);
                  const int oj = q % \(gateOutliers);
                  tg_xo[q] = xo[(size_t)src_rows[y_row + rr] * \(gateOutliers)u + uint(oj)];
                }
                """
            gateOutlAddGate = """
                      const size_t wb = ((size_t)index * N + (y_col + col)) * \(gateOutliers)u;
                      #pragma clang loop unroll(full)
                      for (int oj = 0; oj < \(gateOutliers); ++oj) {
                        gv = fma(tg_xo[row * \(gateOutliers) + oj], float(wog[wb + oj]), gv);
                      }
                """
            gateOutlAddUp = """
                      const size_t wb = ((size_t)index * N + (y_col + col)) * \(gateOutliers)u;
                      #pragma clang loop unroll(full)
                      for (int oj = 0; oj < \(gateOutliers); ++oj) {
                        uv = fma(tg_xo[row * \(gateOutliers) + oj], float(wou[wb + oj]), uv);
                      }
                """
        } else {
            gateOutlSetup = ""
            gateOutlAddGate = ""
            gateOutlAddUp = ""
        }

        let downOutlSetup: String
        let downOutlAdd: String
        if !fused && downOutliers > 0 {
            downOutlSetup = """
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup int* tg_oc = reinterpret_cast<threadgroup int*>(smem);
                threadgroup float* tg_h = reinterpret_cast<threadgroup float*>(smem + 64);
                if (int(ltid) < \(downOutliers)) {
                  tg_oc[ltid] = ocol[(size_t)index * \(downOutliers)u + ltid];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int q = int(ltid); q < tgp_bm * \(downOutliers); q += 128) {
                  const int rr = q / \(downOutliers);
                  const int oj = q % \(downOutliers);
                  const int oc = tg_oc[oj];
                  tg_h[q] = (oc >= 0) ? float(h_raw[(size_t)(y_row + rr) * K + uint(oc)]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                """
            downOutlAdd = """
                  const size_t wb = ((size_t)index * N + (y_col + col)) * \(downOutliers)u;
                  #pragma clang loop unroll(full)
                  for (int oj = 0; oj < \(downOutliers); ++oj) {
                    val = fma(tg_h[row * \(downOutliers) + oj], float(wout[wb + oj]), val);
                  }
                """
        } else {
            downOutlSetup = ""
            downOutlAdd = ""
        }

        let epilogue: String
        if fused && rotateH32 {
            // 8-SG Split Gate/Up epilogue + cooperative 8-SG H32 butterfly (zero separate H32 launch!).
            epilogue = """
                \(gateOutlSetup)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float* G_ep = reinterpret_cast<threadgroup float*>(smem);
                if (!is_up && sg_active) {
                  #pragma clang loop unroll(full)
                  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    auto idx2 = acc.get_multidimensional_index(i);
                    const int col = int(tn) + int(idx2[0]);
                    const int row = int(tm) + int(idx2[1]);
                    if (row < tgp_bm && col < tgp_bn) {
                      const float xsc = \(rowScaleExpr) * \(weightInvScale)f;
                      float gv = float(acc[i]) * (xsc * sg[(size_t)index * N + (y_col + col)]);
                      \(gateOutlAddGate)
                      G_ep[row * 64 + col] = gv;
                    }
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_up && sg_active) {
                  const float lim_v = lim[0];
                  #pragma clang loop unroll(full)
                  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    auto idx2 = acc.get_multidimensional_index(i);
                    const int col = int(tn) + int(idx2[0]);
                    const int row = int(tm) + int(idx2[1]);
                    if (row < tgp_bm && col < tgp_bn) {
                      const float xsc = \(rowScaleExpr) * \(weightInvScale)f;
                      const float gv = G_ep[row * 64 + col];
                      float uv = float(acc[i]) * (xsc * su[(size_t)index * N + (y_col + col)]);
                      \(gateOutlAddUp)
                      G_ep[row * 64 + col] = jt_act(gv, uv, lim_v);
                    }
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                  const uint col_half = sgi & 1u;
                  const int gcol = y_col + int(col_half * 32u + lane);
                  if (gcol < N) {
                    for (int r = int(sgi >> 1u); r < tgp_bm; r += 4) {
                      float v = G_ep[r * 64 + int(col_half * 32u + lane)];
                      #pragma clang loop unroll(full)
                      for (ushort st = 1; st < 32; st <<= 1) {
                        float o = simd_shuffle_xor(v, st);
                        v = (lane & st) ? (o - v) : (v + o);
                      }
                      y[(size_t)(y_row + r) * N + gcol] = \(outType)(v * 0.17677669529663687f);
                    }
                  }
                }
                """
        } else if fused {
            epilogue = """
                \(gateOutlSetup)
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float* G_ep = reinterpret_cast<threadgroup float*>(smem);
                if (!is_up && sg_active) {
                  #pragma clang loop unroll(full)
                  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    auto idx2 = acc.get_multidimensional_index(i);
                    const int col = int(tn) + int(idx2[0]);
                    const int row = int(tm) + int(idx2[1]);
                    if (row < tgp_bm && col < tgp_bn) {
                      const float xsc = \(rowScaleExpr) * \(weightInvScale)f;
                      float gv = float(acc[i]) * (xsc * sg[(size_t)index * N + (y_col + col)]);
                      \(gateOutlAddGate)
                      G_ep[row * 64 + col] = gv;
                    }
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_up && sg_active) {
                  const float lim_v = lim[0];
                  #pragma clang loop unroll(full)
                  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    auto idx2 = acc.get_multidimensional_index(i);
                    const int col = int(tn) + int(idx2[0]);
                    const int row = int(tm) + int(idx2[1]);
                    if (row < tgp_bm && col < tgp_bn) {
                      const float xsc = \(rowScaleExpr) * \(weightInvScale)f;
                      const float gv = G_ep[row * 64 + col];
                      float uv = float(acc[i]) * (xsc * su[(size_t)index * N + (y_col + col)]);
                      \(gateOutlAddUp)
                      y[(size_t)(y_row + row) * N + (y_col + col)] = \(outType)(jt_act(gv, uv, lim_v));
                    }
                  }
                }
                """
        } else {
            epilogue = """
                \(downOutlSetup)
                if (sg_active) {
                  #pragma clang loop unroll(full)
                  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                    auto idx2 = acc.get_multidimensional_index(i);
                    const int col = int(tn) + int(idx2[0]);
                    const int row = int(tm) + int(idx2[1]);
                    if (row < tgp_bm && col < tgp_bn) {
                      const float xsc = \(rowScaleExpr) * \(weightInvScale)f;
                      float val = float(acc[i]) * (xsc * sg[(size_t)index * N + (y_col + col)]);
                      \(downOutlAdd)
                      y[(size_t)(y_row + row) * N + (y_col + col)] = \(outType)(val);
                    }
                  }
                }
                """
        }

        let decodeSetup: String
        let sgMapping: String
        let tWExpr: String
        if fused {
            decodeSetup = """
                const bool is_up = (sgi >= 4u);
                const uint sub_tid = ltid & 127u;
                const uint bi = sub_tid >> 1u;
                const uint hf = sub_tid & 1u;
                const bool w_ok = int(bi) < tgp_bn;
                const device uint32_t* rw = w_ok ? ((is_up ? wu : wg) + ((size_t)index * N + (y_col + bi)) * \(words)u) : wg;
                threadgroup int8_t* W_dst = (is_up ? Wu : Wg) + bi * PAD + hf * 32u;
                """
            sgMapping = """
                const uint sub_sgi = sgi & 3u;
                const uint tm = (sub_sgi / 2u) * 32u;
                const uint tn = (sub_sgi % 2u) * 32u;
                """
            tWExpr = "(is_up ? Wu : Wg) + tn * PAD"
        } else {
            decodeSetup = """
                const uint bi = ltid >> 1u;
                const uint hf = ltid & 1u;
                const bool w_ok = int(bi) < tgp_bn;
                const device uint32_t* rw = w_ok ? (wg + ((size_t)index * N + (y_col + bi)) * \(words)u) : wg;
                threadgroup int8_t* W_dst = Wg + bi * PAD + hf * 32u;
                """
            sgMapping = """
                const uint tm = (sgi / 2u) * 32u;
                const uint tn = (sgi % 2u) * 32u;
                """
            tWExpr = "Wg + tn * PAD"
        }

        let tgThreads = fused ? 256 : 128
        return """
            constexpr int BM = 64, BN = \(bn), BK = 64, PAD = 80;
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
              for (int q = int(ltid); q < tgp_bm * tgp_bn; q += \(tgThreads)) {
                y[(size_t)(y_row + q / tgp_bn) * N + (y_col + q % tgp_bn)] = \(outType)(as_type<float>(0x7fc00000u));
              }
              return;
            }

            \(smemDecl)
            \(decodeSetup)
            \(sgMapping)
            const bool sg_active = (int(tm) < tgp_bm) && (int(tn) < tgp_bn);
            \(xPrep)

            constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            \(tADecl)
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tW(\(tWExpr), dextents<int32_t, 2>(PAD, 32));
            auto acc = op.template get_destination_cooperative_tensor<\(tAType), decltype(tW), int32_t>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;

            uint bp = hf * \(2 * pl16)u;
            for (int k0 = 0; k0 < K; k0 += BK) {
              \(xLoadInLoop)
              if (w_ok) {
                jt_dec16_i8(rw, bp, W_dst);
                jt_dec16_i8(rw, bp + \(pl16)u, W_dst + 16u);
              } else {
                threadgroup ulong* w8 = reinterpret_cast<threadgroup ulong*>(W_dst);
                w8[0] = 0ul; w8[1] = 0ul; w8[2] = 0ul; w8[3] = 0ul;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (sg_active) {
                \(tAInLoop)
                op.run(tA, tW, acc);
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              bp += \(4 * pl16)u;
            }

            \(epilogue)
            """
    }

    private static func kernel(
        k: Double, words: Int, outDType: DType, fused: Bool, hasSrcRows: Bool,
        gateOutliers: Int, downOutliers: Int, rotateH32: Bool, activation: JANGTActivation
    ) -> MLXFast.MLXFastKernel {
        let outType = JANGTKernels.metalType(outDType)
        let act = fused ? activation : .silu
        let name = "vmlx_jt_pf_i8_v3_K\(JANGTKernels.kname(k))_w\(words)_\(outType)_f\(fused ? 1 : 0)_sr\(hasSrcRows ? 1 : 0)_go\(gateOutliers)_do\(downOutliers)_r\(rotateH32 ? 1 : 0)\(act.nameTag)"
        lock.lock()
        if let cached = kernels[name] { lock.unlock(); return cached }
        lock.unlock()

        var inputs = ["x", "xscale", "wg", "sg", "wu", "su", "indices", "meta", "lim", "expert_offsets", "tile_offsets"]
        if hasSrcRows { inputs.append("src_rows") }
        if fused && gateOutliers > 0 { inputs += ["xo", "wog", "wou"] }
        if !fused && downOutliers > 0 { inputs += ["h_raw", "ocol", "wout"] }

        let header = mppHeader + decode16Int8Source(k: k) + "\n" + activationHelper(act) + "\n"
        // METAL-ONLY: case 2. Guarded by usesNAX + GPU device at call site.
        let built = MLXFast.metalKernel(
            name: name,
            inputNames: inputs,
            outputNames: ["y"],
            source: kernelSource(
                k: k, words: words, outType: outType, fused: fused, hasSrcRows: hasSrcRows,
                gateOutliers: gateOutliers, downOutliers: downOutliers, rotateH32: rotateH32,
                activation: act),
            header: header,
            ensureRowContiguous: false)
        lock.lock()
        kernels[name] = built
        lock.unlock()
        return built
    }

    /// Fused gate+up INT8 NAX trellis prefill with indirect `sourceRows` (zero `[M, K]` gather copy!),
    /// optional shared layer-wide `gateOutliers` (`1..2`, `1214` L15/L35-39), and optional inline
    /// `rotateH32` (`1214` mixed `JANGT gu + JANGH dn` layers).
    static func projectGateUp(
        _ x: MLXArray, signs: MLXArray, sourceRows: MLXArray,
        gate: JANGTProjection, up: JANGTProjection,
        sortedIDs: MLXArray, plan: JANGTPrefillKernel.ExpertTilePlan,
        sharedOutlierColumns: MLXArray? = nil,
        limit: Float = 0, activation: JANGTActivation = .silu,
        rotateH32: Bool = false, outputDType: DType
    ) -> MLXArray? {
        let gOut = gate.outlierColumns
        guard enabled, plan.tileRows == 64, gate.k == up.k, gate.inputs % 64 == 0,
            gOut == up.outlierColumns, gOut <= 4,
            (gOut == 0 || sharedOutlierColumns != nil),
            (!rotateH32 || gate.outputs % 32 == 0),
            [.bfloat16, .float16].contains(outputDType),
            let (xq, xscale) = rotateAndQuantize(x, signs: signs)
        else { return nil }
        let m = sortedIDs.size, n = gate.outputs, kin = gate.inputs
        let meta = MLXArray([Int32(m), Int32(n), Int32(kin), Int32(gate.experts), Int32(plan.segments)])
        let idx = sortedIDs.size < 8
            ? concatenated([sortedIDs, broadcast(sortedIDs[(sortedIDs.size - 1)...], to: [8 - sortedIDs.size])])
            : sortedIDs
        let k = kernel(
            k: gate.k, words: gate.words, outDType: outputDType, fused: true, hasSrcRows: true,
            gateOutliers: gOut, downOutliers: 0, rotateH32: rotateH32, activation: activation)
        var inputs: [MLXArray] = [
            xq, xscale, gate.packed, gate.scale, up.packed, up.scale, contiguous(idx.asType(.uint32)),
            meta, MLXArray([limit]), plan.starts, plan.tiles, contiguous(sourceRows.asType(.uint32)),
        ]
        if gOut > 0, let cols = sharedOutlierColumns {
            let xo = contiguous(take(x, cols, axis: 1).asType(.float32))
            inputs += [xo, gate.outlierWeights, up.outlierWeights]
        }
        return k(
            inputs,
            grid: (((n + 63) / 64) * 256, (m + 63) / 64 + plan.segments, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [outputDType])[0]
    }

    /// Single-projection INT8 NAX trellis down prefill with direct device `tA` (`5 KB` TG SRAM)
    /// and TG-hoisted per-expert `downOutliers`.
    static func projectDown(
        _ hidden: MLXArray, signs: MLXArray,
        projection: JANGTProjection, sortedIDs: MLXArray, plan: JANGTPrefillKernel.ExpertTilePlan,
        outputDType: DType
    ) -> MLXArray? {
        let outl = projection.outlierColumns
        guard enabled, plan.tileRows == 64, projection.inputs % 64 == 0,
            outl <= 16,
            [.bfloat16, .float16].contains(outputDType),
            let (xq, xscale) = rotateAndQuantize(hidden, signs: signs, rowExperts: sortedIDs)
        else { return nil }
        let m = hidden.dim(0), n = projection.outputs, kin = projection.inputs
        let meta = MLXArray([Int32(m), Int32(n), Int32(kin), Int32(projection.experts), Int32(plan.segments)])
        let idx = sortedIDs.size < 8
            ? concatenated([sortedIDs, broadcast(sortedIDs[(sortedIDs.size - 1)...], to: [8 - sortedIDs.size])])
            : sortedIDs
        let k = kernel(
            k: projection.k, words: projection.words, outDType: outputDType, fused: false, hasSrcRows: false,
            gateOutliers: 0, downOutliers: outl, rotateH32: false, activation: .silu)
        var inputs: [MLXArray] = [
            xq, xscale, projection.packed, projection.scale, projection.packed, projection.scale,
            contiguous(idx.asType(.uint32)), meta, MLXArray([Float(0)]), plan.starts, plan.tiles,
        ]
        if outl > 0 {
            inputs += [contiguous(hidden.asType(outputDType)), projection.outlierColumnIndices.asType(.int32), projection.outlierWeights]
        }
        return k(
            inputs,
            grid: (((n + 63) / 64) * 128, (m + 63) / 64 + plan.segments, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[m, n]],
            outputDTypes: [outputDType])[0]
    }
}
