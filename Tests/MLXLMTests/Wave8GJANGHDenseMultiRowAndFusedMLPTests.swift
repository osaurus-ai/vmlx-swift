// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("Wave 8G JANGH Dense Multi-Row QMV & Fused GateUp+SiLU MLP", .serialized)
struct Wave8GJANGHDenseMultiRowAndFusedMLPTests {

    private func pack(_ codes: [UInt32], bits: Int) -> [UInt32] {
        let perWord = 32 / bits
        precondition(codes.count.isMultiple(of: perWord))
        var out = [UInt32]()
        out.reserveCapacity(codes.count / perWord)
        for base in stride(from: 0, to: codes.count, by: perWord) {
            var word: UInt32 = 0
            for i in 0 ..< perWord {
                word |= (codes[base + i] & ((1 << bits) - 1)) << (i * bits)
            }
            out.append(word)
        }
        return out
    }

    private func coefficients(_ bits: Int) -> (Double, Double) {
        bits == 2 ? (0.893, 0.05065) : (0.2405, 0.0021)
    }

    private func makeReferenceKernel(bits: Int) throws -> JANGHProjectionKernel {
        let (alpha, beta) = coefficients(bits)
        let book: [String: Any] = [
            "alpha": alpha, "beta": beta,
            "levels": (0 ..< (1 << bits)).map { idx -> Double in
                let u = Double(idx) - Double((1 << bits) - 1) / 2
                return Double(Float(u * (alpha + beta * u * u)))
            },
        ]
        let cfg: [String: Any] = [
            "jangtq": [
                "version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16",
                "codebook_family": "odd-cubic", "rotation": "none",
                "codebooks": ["\(bits)": book],
            ],
            "quantization": [
                "model.layers.0.mlp.gate_proj": [
                    "mode": "jangtq2", "bits": bits, "rotation": "none",
                ],
                "model.layers.0.mlp.up_proj": [
                    "mode": "jangtq2", "bits": bits, "rotation": "none",
                ],
                "model.layers.0.mlp.down_proj": [
                    "mode": "jangtq2", "bits": bits, "rotation": "none",
                ],
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: cfg)
        let contract = try JANGHFormatContract(configuration: data)
        return try JANGHProjectionKernel(contract: contract, module: "model.layers.0.mlp.down_proj")
    }

    @Test("Multi-row JANGHDenseFastQMV (M=1,2,4,5,8,16) is 100% bitwise identical to reference across 2/4-bit & dtypes")
    func testMultiRowQMVBitwiseParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                for bits in [2, 4] {
                    let (alpha, beta) = coefficients(bits)
                    let fast = try #require(JANGHDenseFastQMV(bits: bits, alpha: alpha, beta: beta))
                    let ref = try makeReferenceKernel(bits: bits)
                    let k = 512
                    let n = 16
                    let codes = (0 ..< n * k).map { UInt32(($0 * 17 + $0 / k * 5) % (1 << bits)) }
                    let packed = MLXArray(pack(codes, bits: bits), [1, n, k * bits / 32])
                    let scales = MLXArray((0 ..< n).map { Float16(Float($0 + 1) / 13) }, [1, n])
                    for dtype: DType in [.bfloat16, .float16, .float32] {
                        for m in [1, 2, 4, 5, 8, 12, 16] {
                            let vals = (0 ..< m * k).map { Float(($0 * 19 + 7) % 131 - 65) / 29 }
                            let x = MLXArray(vals, [m, k]).asType(dtype)
                            let gotF32 = fast.project(x, packed: packed, scales: scales, outputDType: .float32)
                            let wantF32 = try ref.project(
                                x, packed: packed, scales: scales,
                                indices: MLXArray.zeros([m], type: UInt32.self))
                            eval(gotF32, wantF32)
                            #expect(
                                JANGHDenseFastAdmission.bitwiseEqual(gotF32, wantF32),
                                "bits=\(bits) dtype=\(dtype) M=\(m) F32 mismatch")
                            // Direct BF16 write matches F32.asType(.bfloat16) bitwise.
                            let gotBF16 = fast.project(x, packed: packed, scales: scales, outputDType: .bfloat16)
                            let wantBF16 = wantF32.asType(.bfloat16)
                            eval(gotBF16, wantBF16)
                            #expect(
                                JANGHDenseFastAdmission.bitwiseEqual(gotBF16, wantBF16),
                                "bits=\(bits) dtype=\(dtype) M=\(m) BF16 direct cast mismatch")
                        }
                    }
                }
            }
        #endif
    }

    @Test("Fused JANGHDenseFastGateUpSiLU (M=1,2,4,8) matches silu(gate)*up across 2/4-bit BF16 & FP16")
    func testFusedGateUpSiLUParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                for bits in [2, 4] {
                    let (alpha, beta) = coefficients(bits)
                    let fast = try #require(JANGHDenseFastQMV(bits: bits, alpha: alpha, beta: beta))
                    let k = 512
                    let n = 16
                    let gCodes = (0 ..< n * k).map { UInt32(($0 * 11 + 3) % (1 << bits)) }
                    let uCodes = (0 ..< n * k).map { UInt32(($0 * 23 + 7) % (1 << bits)) }
                    let gPacked = MLXArray(pack(gCodes, bits: bits), [1, n, k * bits / 32])
                    let uPacked = MLXArray(pack(uCodes, bits: bits), [1, n, k * bits / 32])
                    let gScales = MLXArray((0 ..< n).map { Float16(Float($0 + 1) / 17) }, [1, n])
                    let uScales = MLXArray((0 ..< n).map { Float16(Float(n - $0) / 19) }, [1, n])

                    for outDType: DType in [.bfloat16, .float16] {
                        for m in [1, 2, 4, 8] {
                            let vals = (0 ..< m * k).map { Float(($0 * 29 + 5) % 103 - 51) / 31 }
                            let x = MLXArray(vals, [m, k])
                            let got = fast.projectFusedGateUpSiLU(
                                x, gatePacked: gPacked, gateScales: gScales,
                                upPacked: uPacked, upScales: uScales, outputDType: outDType)
                            let refGate = fast.project(x, packed: gPacked, scales: gScales, outputDType: outDType)
                            let refUp = fast.project(x, packed: uPacked, scales: uScales, outputDType: outDType)
                            let want = silu(refGate) * refUp
                            eval(got, want)
                            let maxDiff = max(abs(got.asType(.float32) - want.asType(.float32))).item(Float.self)
                            let refMag = max(max(abs(want.asType(.float32))).item(Float.self), 1.0)
                            let relErr = maxDiff / refMag
                            #expect(relErr < 1e-2, "bits=\(bits) out=\(outDType) M=\(m) maxDiff=\(maxDiff) relErr=\(relErr)")
                        }
                    }
                }
            }
        #endif
    }

    @Test("Microbenchmark: Qwen3.8-27B-JANGH2 MLP shapes (5120->17408 gate+up+silu & 17408->5120 down) vs Split-K across M=1,2,4,8,16")
    func testMicrobenchmarkQwen38DenseMLPShapes() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let bits = 2
                let (alpha, beta) = coefficients(bits)
                let fast = try #require(JANGHDenseFastQMV(bits: bits, alpha: alpha, beta: beta))
                let book: [String: Any] = [
                    "alpha": alpha, "beta": beta,
                    "levels": (0 ..< 4).map { idx -> Double in
                        let u = Double(idx) - 1.5
                        return Double(Float(u * (alpha + beta * u * u)))
                    },
                ]
                let cfg: [String: Any] = [
                    "jangtq": [
                        "version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16",
                        "codebook_family": "odd-cubic", "rotation": "hadamard32",
                        "codebooks": ["2": book],
                    ],
                    "quantization": [
                        "model.layers.0.mlp.gate_proj": ["mode": "jangtq2", "bits": 2, "rotation": "hadamard32"],
                        "model.layers.0.mlp.up_proj": ["mode": "jangtq2", "bits": 2, "rotation": "hadamard32"],
                        "model.layers.0.mlp.down_proj": ["mode": "jangtq2", "bits": 2, "rotation": "hadamard32"],
                    ],
                ]
                let contract = try JANGHFormatContract(
                    configuration: try JSONSerialization.data(withJSONObject: cfg))
                let gPrefill = try JANGHPrefillKernel(contract: contract, module: "model.layers.0.mlp.gate_proj", enableDenseSmallTile: true)
                let dPrefill = try JANGHPrefillKernel(contract: contract, module: "model.layers.0.mlp.down_proj", enableDenseSmallTile: true)

                let h = 5120
                let inter = 17408
                MLXRandom.seed(807)
                let gPack = MLXRandom.randInt(low: 0, high: 1_000_000, [1, inter, h * bits / 32]).asType(.uint32)
                let uPack = MLXRandom.randInt(low: 0, high: 1_000_000, [1, inter, h * bits / 32]).asType(.uint32)
                let dPack = MLXRandom.randInt(low: 0, high: 1_000_000, [1, h, inter * bits / 32]).asType(.uint32)
                let gSc = MLXArray.ones([1, inter], dtype: .float16) * Float16(0.01)
                let uSc = MLXArray.ones([1, inter], dtype: .float16) * Float16(0.01)
                let dSc = MLXArray.ones([1, h], dtype: .float16) * Float16(0.01)
                eval(gPack, uPack, dPack, gSc, uSc, dSc)
                // Spin GPU clocks up to steady P-state before timing so run 1 != cold-clock noise.
                let spinX = MLXRandom.normal([4, h])
                for _ in 0 ..< 15 {
                    eval(fast.projectFusedGateUpSiLU(spinX, gatePacked: gPack, gateScales: gSc, upPacked: uPack, upScales: uSc, outputDType: .bfloat16))
                }

                for m in [1, 2, 4, 8, 16] {
                    let xF32 = (MLXRandom.normal([m, h]) * 0.1)
                    let xBF = xF32.asType(.bfloat16)
                    let aF32 = (MLXRandom.normal([m, inter]) * 0.1)
                    let aBF = aF32.asType(.bfloat16)
                    eval(xF32, xBF, aF32, aBF)

                    // Warmup BOTH arms so zero PSO compile time leaks into measurements
                    let w1 = fast.projectFusedGateUpSiLU(xF32, gatePacked: gPack, gateScales: gSc, upPacked: uPack, upScales: uSc, outputDType: .bfloat16)
                    let w2 = fast.project(aF32, packed: dPack, scales: dSc, outputDType: .bfloat16)
                    eval(w1, w2)
                    if m >= 2 {
                        let s1 = try #require(gPrefill.projectDenseSplitK(xBF, packed: gPack, scales: gSc))
                        let s2 = try #require(gPrefill.projectDenseSplitK(xBF, packed: uPack, scales: uSc))
                        let s3 = try #require(dPrefill.projectDenseSplitK(aBF, packed: dPack, scales: dSc))
                        eval(silu(s1) * s2, s3)
                    } else {
                        let g0 = fast.project(xF32, packed: gPack, scales: gSc, outputDType: .float32).asType(.bfloat16)
                        let u0 = fast.project(xF32, packed: uPack, scales: uSc, outputDType: .float32).asType(.bfloat16)
                        let o0 = fast.project(aF32, packed: dPack, scales: dSc, outputDType: .float32).asType(.bfloat16)
                        eval(silu(g0) * u0, o0)
                    }

                    let iters = 10
                    let t0 = CFAbsoluteTimeGetCurrent()
                    for _ in 0 ..< iters {
                        let act = fast.projectFusedGateUpSiLU(xF32, gatePacked: gPack, gateScales: gSc, upPacked: uPack, upScales: uSc, outputDType: .bfloat16)
                        let out = fast.project(aF32, packed: dPack, scales: dSc, outputDType: .bfloat16)
                        eval(act, out)
                    }
                    let fastMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(iters)

                    var splitMs = 0.0
                    if m >= 2 {
                        let t1 = CFAbsoluteTimeGetCurrent()
                        for _ in 0 ..< iters {
                            let s1 = try #require(gPrefill.projectDenseSplitK(xBF, packed: gPack, scales: gSc))
                            let s2 = try #require(gPrefill.projectDenseSplitK(xBF, packed: uPack, scales: uSc))
                            let act = silu(s1) * s2
                            let out = try #require(dPrefill.projectDenseSplitK(aBF, packed: dPack, scales: dSc))
                            eval(act, out)
                        }
                        splitMs = (CFAbsoluteTimeGetCurrent() - t1) * 1000.0 / Double(iters)
                    } else {
                        let t1 = CFAbsoluteTimeGetCurrent()
                        for _ in 0 ..< iters {
                            let g = fast.project(xF32, packed: gPack, scales: gSc, outputDType: .float32).asType(.bfloat16)
                            let u = fast.project(xF32, packed: uPack, scales: uSc, outputDType: .float32).asType(.bfloat16)
                            let act = silu(g) * u
                            let out = fast.project(aF32, packed: dPack, scales: dSc, outputDType: .float32).asType(.bfloat16)
                            eval(act, out)
                        }
                        splitMs = (CFAbsoluteTimeGetCurrent() - t1) * 1000.0 / Double(iters)
                    }
                    let ratio = splitMs / max(fastMs, 1e-6)
                    print(String(
                        format: "[W8G-BENCH] M=%2d  baseline=%.3f ms  wave8g=%.3f ms  speedup=%.2fx  (64-layer saved=%.1f ms/step)",
                        m, splitMs, fastMs, ratio, (splitMs - fastMs) * 64.0))
                }
            }
        #endif
    }
}
