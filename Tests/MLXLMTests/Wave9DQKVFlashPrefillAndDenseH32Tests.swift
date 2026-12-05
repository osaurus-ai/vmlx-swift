// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("Wave 9D QKV Flash Prefill & Dense JANGH2 Fused H32 / Prefill", .serialized)
struct Wave9DQKVFlashPrefillAndDenseH32Tests {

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

    /// Creates a minimal valid 1-layer `qwen3_5` dense JANGH safetensors fixture with
    /// `hidden` -> `intermediate` -> `hidden` (`hadamard32` on gate/up/down).
    private func makeDenseQwen35Fixture(
        directory: URL, hidden: Int, intermediate: Int, bits: Int
    ) throws -> (gate: JANGHDenseLinear, up: JANGHDenseLinear, down: JANGHDenseLinear) {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let (alpha, beta) = coefficients(bits)
        let book: [String: Any] = [
            "alpha": alpha, "beta": beta,
            "levels": (0 ..< (1 << bits)).map { idx -> Double in
                let u = Double(idx) - Double((1 << bits) - 1) / 2
                return Double(Float(u * (alpha + beta * u * u)))
            },
        ]
        let modules: [(name: String, input: Int, output: Int, seed: Int)] = [
            ("language_model.model.layers.0.mlp.gate_proj", hidden, intermediate, 11),
            ("language_model.model.layers.0.mlp.up_proj", hidden, intermediate, 23),
            ("language_model.model.layers.0.mlp.down_proj", intermediate, hidden, 37),
        ]
        var headers: [String: Any] = [:]
        var weightMap: [String: String] = [:]
        var blob = Data()
        var plan: [String: Any] = ["mode": "affine", "bits": 8, "group_size": 32]

        for m in modules {
            plan[m.name] = ["mode": "jangtq2", "bits": bits, "rotation": "hadamard32"]
            let codes = (0 ..< (m.output * m.input)).map { idx -> UInt32 in
                UInt32((idx * m.seed + (idx / m.input) * 5 + 3) % (1 << bits))
            }
            let packedWords = pack(codes, bits: bits)
            let packedData = packedWords.withUnsafeBytes { Data($0) }
            let scaleVals = (0 ..< m.output).map { i -> Float16 in
                Float16(Float((i * m.seed) % 19 + 3) / 64.0)
            }
            let scaleData = scaleVals.withUnsafeBytes { Data($0) }

            let packedStart = blob.count
            blob.append(packedData)
            let packedEnd = blob.count
            let scaleStart = blob.count
            blob.append(scaleData)
            let scaleEnd = blob.count

            let pKey = m.name + ".tq2_packed"
            let sKey = m.name + ".tq2_scales"
            headers[pKey] = [
                "dtype": "U32",
                "shape": [1, m.output, m.input * bits / 32],
                "data_offsets": [packedStart, packedEnd],
            ]
            headers[sKey] = [
                "dtype": "F16",
                "shape": [1, m.output],
                "data_offsets": [scaleStart, scaleEnd],
            ]
            weightMap[pKey] = "model.safetensors"
            weightMap[sKey] = "model.safetensors"
        }

        var headerData = try JSONSerialization.data(withJSONObject: headers)
        let padTarget = ((headerData.count + 8 + 4095) / 4096) * 4096 - 8
        headerData.append(Data(repeating: 0x20, count: padTarget - headerData.count))
        var headerLen = UInt64(headerData.count).littleEndian
        var file = withUnsafeBytes(of: &headerLen) { Data($0) }
        file.append(headerData)
        file.append(blob)
        try file.write(to: directory.appendingPathComponent("model.safetensors"))
        try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
            .write(to: directory.appendingPathComponent("model.safetensors.index.json"))

        let cfg: [String: Any] = [
            "model_type": "qwen3_5",
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": 1,
            "jangtq": [
                "version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16",
                "codebook_family": "odd-cubic", "rotation": "hadamard32",
                "codebooks": ["\(bits)": book],
            ],
            "quantization": plan,
            "quantization_config": plan,
        ]
        let cfgData = try JSONSerialization.data(withJSONObject: cfg)
        let prep = try JANGHDenseModelPreparation(
            qwen35Directory: directory, configuration: cfgData, sidecar: nil,
            hiddenSize: hidden, intermediateSize: intermediate, layerCount: 1)
        let projections = try prep.makeProjectionsByPath(sortedThreshold: 2)
        return (
            try #require(projections["language_model.model.layers.0.mlp.gate_proj"]),
            try #require(projections["language_model.model.layers.0.mlp.up_proj"]),
            try #require(projections["language_model.model.layers.0.mlp.down_proj"])
        )
    }

    // MARK: - W9D.1: O(1)-RAM Q4/Q8 FlashAttention Prefill (L > 16)

    @Test("QuantizedFlashDecodeAttention prefill (L > 16) matches stock across D, bits, G, L, N, mask, dtype")
    func testQKVFlashPrefillMatchesReference() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prevEnabled = QuantizedFlashDecodeAttention.enabled
                let prevPrefill = QuantizedFlashDecodeAttention.prefillEnabled
                let prevMaxDequant = QuantizedFlashDecodeAttention.prefillMaxDequantBytes
                defer {
                    QuantizedFlashDecodeAttention.enabled = prevEnabled
                    QuantizedFlashDecodeAttention.prefillEnabled = prevPrefill
                    QuantizedFlashDecodeAttention.prefillMaxDequantBytes = prevMaxDequant
                }

                struct Case {
                    let B: Int
                    let nQ: Int
                    let nKV: Int
                    let L: Int
                    let N: Int
                    let D: Int
                    let bits: Int
                    let groupSize: Int
                    let causal: Bool
                    let dtype: DType
                }

                let cases: [Case] = [
                    // Exact Qwen3.8-27B geometry (D=256, GQA=6, Q4/G64): N > blockCols (2560) causal self-prefill & continuation.
                    .init(B: 1, nQ: 24, nKV: 4, L: 512, N: 3000, D: 256, bits: 4, groupSize: 64, causal: true, dtype: .bfloat16),
                    .init(B: 1, nQ: 24, nKV: 4, L: 65, N: 5000, D: 256, bits: 4, groupSize: 64, causal: true, dtype: .bfloat16),
                    .init(B: 1, nQ: 12, nKV: 2, L: 129, N: 5120, D: 256, bits: 8, groupSize: 64, causal: true, dtype: .float16),
                    // Non-multiple-of-blockCols N, D=128, D=64, G=32, B=2, non-causal & FP32.
                    .init(B: 1, nQ: 8, nKV: 2, L: 32, N: 4500, D: 128, bits: 4, groupSize: 32, causal: true, dtype: .float16),
                    .init(B: 2, nQ: 8, nKV: 4, L: 33, N: 4200, D: 128, bits: 8, groupSize: 64, causal: false, dtype: .bfloat16),
                    .init(B: 1, nQ: 16, nKV: 4, L: 512, N: 4608, D: 128, bits: 4, groupSize: 64, causal: true, dtype: .float16),
                    .init(B: 2, nQ: 6, nKV: 2, L: 49, N: 4100, D: 64, bits: 4, groupSize: 32, causal: true, dtype: .float32),
                    .init(B: 1, nQ: 8, nKV: 2, L: 35, N: 4300, D: 64, bits: 8, groupSize: 32, causal: false, dtype: .float32),
                ]

                let prefillBefore = QuantizedFlashDecodeAttention.servedPrefillCalls

                for (idx, c) in cases.enumerated() {
                    MLXRandom.seed(UInt64(9001 + idx))
                    let scale = 1.0 / sqrt(Float(c.D))
                    let q = (MLXRandom.normal([c.B, c.nQ, c.L, c.D]) * 0.5).asType(c.dtype)
                    let k = (MLXRandom.normal([c.B, c.nKV, c.N, c.D]) * 0.5).asType(c.dtype)
                    let v = (MLXRandom.normal([c.B, c.nKV, c.N, c.D]) * 0.5).asType(c.dtype)

                    // Exercise non-contiguous sliced QuantizedKVCache layout directly!
                    let cache = QuantizedKVCache(groupSize: c.groupSize, bits: c.bits, mode: .affine)
                    let (qK, qV) = cache.updateQuantized(keys: k, values: v)
                    eval(q, qK.0, qK.1, qV.0, qV.1)

                    let mask: MLXFast.ScaledDotProductAttentionMaskMode = c.causal ? .causal : .none

                    QuantizedFlashDecodeAttention.enabled = true
                    QuantizedFlashDecodeAttention.prefillEnabled = true
                    QuantizedFlashDecodeAttention.prefillMaxDequantBytes = 512 * 1024 * 1024
                    let gotTierA = quantizedScaledDotProductAttention(
                        queries: q, quantizedKeys: qK, quantizedValues: qV,
                        scale: scale, mask: mask, groupSize: c.groupSize, bits: c.bits, mode: .affine)
                    eval(gotTierA)

                    QuantizedFlashDecodeAttention.prefillMaxDequantBytes = 0
                    let gotTierB = quantizedScaledDotProductAttention(
                        queries: q, quantizedKeys: qK, quantizedValues: qV,
                        scale: scale, mask: mask, groupSize: c.groupSize, bits: c.bits, mode: .affine)
                    eval(gotTierB)

                    QuantizedFlashDecodeAttention.prefillEnabled = false
                    let want = quantizedScaledDotProductAttention(
                        queries: q, quantizedKeys: qK, quantizedValues: qV,
                        scale: scale, mask: mask, groupSize: c.groupSize, bits: c.bits, mode: .affine)
                    eval(want)

                    #expect(gotTierA.shape == want.shape && gotTierA.dtype == want.dtype)
                    #expect(gotTierB.shape == want.shape && gotTierB.dtype == want.dtype)
                    let tol: Float = c.dtype == .float32 ? 2e-4 : (c.dtype == .float16 ? 5e-3 : 2.5e-2)
                    let maxDiffA = max(abs(gotTierA.asType(.float32) - want.asType(.float32))).item(Float.self)
                    let maxDiffB = max(abs(gotTierB.asType(.float32) - want.asType(.float32))).item(Float.self)
                    #expect(
                        maxDiffA <= tol,
                        "Tier-A case \(idx) L=\(c.L) N=\(c.N) D=\(c.D) b=\(c.bits) causal=\(c.causal) dtype=\(c.dtype): maxDiff=\(maxDiffA) > \(tol)")
                    #expect(
                        maxDiffB <= tol,
                        "Tier-B case \(idx) L=\(c.L) N=\(c.N) D=\(c.D) b=\(c.bits) causal=\(c.causal) dtype=\(c.dtype): maxDiff=\(maxDiffB) > \(tol)")
                }

                #expect(QuantizedFlashDecodeAttention.servedPrefillCalls - prefillBefore == cases.count * 2)
            }
        #endif
    }

    @Test("QuantizedFlashDecodeAttention prefill eliminates O(L*N) memory blowup and benchmarks 512..65536 ctx")
    func testQKVFlashPrefillLongContextMemoryAndSpeed() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prevEnabled = QuantizedFlashDecodeAttention.enabled
                let prevPrefill = QuantizedFlashDecodeAttention.prefillEnabled
                let prevMaxDequant = QuantizedFlashDecodeAttention.prefillMaxDequantBytes
                defer {
                    QuantizedFlashDecodeAttention.enabled = prevEnabled
                    QuantizedFlashDecodeAttention.prefillEnabled = prevPrefill
                    QuantizedFlashDecodeAttention.prefillMaxDequantBytes = prevMaxDequant
                }

                // Qwen3.8-27B attention geometry: Hq=24, Hkv=4, D=256, Q4 G=64, L=512 prefill chunk.
                let B = 1, nQ = 24, nKV = 4, L = 512, D = 256, bits = 4, groupSize = 64
                let scale = 1.0 / sqrt(Float(D))
                MLXRandom.seed(4242)
                let q = (MLXRandom.normal([B, nQ, L, D]) * 0.25).asType(.bfloat16)
                eval(q)

                let backendTag =
                    ProcessInfo.processInfo.environment["VMLX_EMULATE_NO_NAX"] == "1"
                    ? "NO_NAX(M1-M4)" : "NAX(M5)"
                print("\n=== [W9D.1] Two-Tier QKV Flash Prefill (Qwen3.8-27B D=256 Q4 L=512, \(backendTag)) ===")

                for N in [512, 2048, 4096, 16384, 32768, 65536, 131072] {
                    let cache = QuantizedKVCache(groupSize: groupSize, bits: bits, mode: .affine)
                    let (qK, qV): ((MLXArray, MLXArray, MLXArray?), (MLXArray, MLXArray, MLXArray?)) = {
                        let k = (MLXRandom.normal([B, nKV, N, D]) * 0.25).asType(.bfloat16)
                        let v = (MLXRandom.normal([B, nKV, N, D]) * 0.25).asType(.bfloat16)
                        let updated = cache.updateQuantized(keys: k, values: v)
                        eval(updated.0.0, updated.0.1, updated.1.0, updated.1.1)
                        return updated
                    }()
                    Memory.clearCache()

                    // Measure Tier-A FlashAttention-2 prefill latency & pool footprint.
                    QuantizedFlashDecodeAttention.enabled = true
                    QuantizedFlashDecodeAttention.prefillEnabled = true
                    QuantizedFlashDecodeAttention.prefillMaxDequantBytes = 512 * 1024 * 1024
                    let warmFused = quantizedScaledDotProductAttention(
                        queries: q, quantizedKeys: qK, quantizedValues: qV,
                        scale: scale, mask: .causal, groupSize: groupSize, bits: bits, mode: .affine)
                    eval(warmFused)

                    Memory.clearCache()
                    Memory.peakMemory = 0
                    let memBeforeFused = Memory.activeMemory
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let iters = N >= 65536 ? 2 : 3
                    var fusedOut = warmFused
                    for _ in 0 ..< iters {
                        fusedOut = quantizedScaledDotProductAttention(
                            queries: q, quantizedKeys: qK, quantizedValues: qV,
                            scale: scale, mask: .causal, groupSize: groupSize, bits: bits, mode: .affine)
                        eval(fusedOut)
                    }
                    let fusedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(iters)
                    let fusedPeakDeltaMB = Double(max(0, Memory.peakMemory - memBeforeFused)) / (1024 * 1024)
                    let fusedFootprintMB = Double(Memory.activeMemory + Memory.cacheMemory) / (1024 * 1024)

                    // Measure stock quantizedMM reference up to 65536.
                    if N <= 65536 {
                        QuantizedFlashDecodeAttention.prefillEnabled = false
                        let warmStock = quantizedScaledDotProductAttention(
                            queries: q, quantizedKeys: qK, quantizedValues: qV,
                            scale: scale, mask: .causal, groupSize: groupSize, bits: bits, mode: .affine)
                        eval(warmStock)

                        Memory.clearCache()
                        Memory.peakMemory = 0
                        let memBeforeStock = Memory.activeMemory
                        let s0 = CFAbsoluteTimeGetCurrent()
                        var stockOut = warmStock
                        for _ in 0 ..< iters {
                            stockOut = quantizedScaledDotProductAttention(
                                queries: q, quantizedKeys: qK, quantizedValues: qV,
                                scale: scale, mask: .causal, groupSize: groupSize, bits: bits, mode: .affine)
                            eval(stockOut)
                        }
                        let stockMs = (CFAbsoluteTimeGetCurrent() - s0) * 1000.0 / Double(iters)
                        let stockPeakDeltaMB = Double(max(0, Memory.peakMemory - memBeforeStock)) / (1024 * 1024)
                        let stockFootprintMB = Double(Memory.activeMemory + Memory.cacheMemory) / (1024 * 1024)
                        let maxDiff = max(abs(fusedOut.asType(.float32) - stockOut.asType(.float32))).item(Float.self)
                        #expect(maxDiff <= 2.5e-2, "N=\(N) maxDiff=\(maxDiff)")
                        print(
                            String(
                                format: "  N=%6d | flash2=%6.2f ms (peakΔ=%5.1f MB, pool=%6.1f MB) | stock=%6.2f ms (peakΔ=%6.1f MB, pool=%6.1f MB) | speedup=%.2fx | maxDiff=%.5f",
                                N, fusedMs, fusedPeakDeltaMB, fusedFootprintMB,
                                stockMs, stockPeakDeltaMB, stockFootprintMB,
                                stockMs / max(fusedMs, 1e-6), maxDiff))
                        if N >= 16384 {
                            #expect(fusedFootprintMB < stockFootprintMB * 0.5)
                        }
                    } else {
                        print(
                            String(
                                format: "  N=%6d | flash2=%6.2f ms (peakΔ=%5.1f MB, pool=%6.1f MB) | stock=SKIPPED (>3.8 GB transient)",
                                N, fusedMs, fusedPeakDeltaMB, fusedFootprintMB))
                        #expect(fusedFootprintMB < 900.0)
                    }
                    Memory.clearCache()
                }
            }
        #endif
    }

    // MARK: - W9D.2: Dense JANGH2 Vectorized Loads & Fused NAX/Steel Verify/Prefill

    @Test("JANGHDenseFastQMV default fusedPrefillMinRows selects M>=17 cold prefill universally")
    func testDenseFusedPrefillBackendThreshold() {
        let prev = JANGHDenseFastQMV.fusedPrefillMinRowsOverride
        defer { JANGHDenseFastQMV.fusedPrefillMinRowsOverride = prev }
        JANGHDenseFastQMV.fusedPrefillMinRowsOverride = nil
        #expect(JANGHDenseFastQMV.effectiveFusedPrefillMinRows() == 17)
    }

    @Test("JANGHDenseLinear.fusedMLP end-to-end: vectorized M=1..4 & fused verify/prefill M=5,8,16,32,64 parity")
    func testDenseFusedMLPEndToEndParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prevPrefillOverride = JANGHDenseFastQMV.fusedPrefillMinRowsOverride
                defer {
                    JANGHDenseFastQMV.fusedPrefillMinRowsOverride = prevPrefillOverride
                }

                for bits in [2, 4] {
                    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(
                        "wave9d-dense-\(bits)-\(UUID().uuidString)")
                    defer { try? FileManager.default.removeItem(at: dir) }
                    let (gate, up, down) = try makeDenseQwen35Fixture(
                        directory: dir, hidden: 512, intermediate: 1024, bits: bits)
                    let swiglu: (MLXArray, MLXArray) -> MLXArray = { silu($0) * $1 }

                    // 1) Decode M=1..4 with 128-bit float4 / 64-bit half4 loads matches unfused gate/up/down.
                    for dtype: DType in [.bfloat16, .float16] {
                        for m in [1, 2, 3, 4] {
                            let vals = (0 ..< m * 512).map { Float(($0 * 17 + 9) % 97 - 48) / 32 }
                            let x = MLXArray(vals, [1, m, 512]).asType(dtype)
                            let got = JANGHDenseLinear.fusedMLP(
                                gate: gate, up: up, down: down, input: x, swiglu: swiglu)
                            let want = down(swiglu(gate(x), up(x)))
                            eval(got, want)
                            let maxDiff = max(abs(got.asType(.float32) - want.asType(.float32))).item(Float.self)
                            let refMag = max(max(abs(want.asType(.float32))).item(Float.self), 1.0)
                            let tol: Float = dtype == .bfloat16 ? 2.5e-2 : 5e-3
                            #expect(
                                maxDiff / refMag <= tol,
                                "Decode fusedMLP bits=\(bits) dtype=\(dtype) M=\(m) maxDiff=\(maxDiff)")
                        }
                    }

                    // 2) Verify windows (M=5, 8, 16) & Cold prefill (M=32, 64): fused NAX/Steel Gate+Up+SiLU(+H32)
                    // matches unfused prefill on both NAX and M1-M4 Steel.
                    for dtype: DType in [.bfloat16, .float16] {
                        for m in [5, 8, 16, 32, 64] {
                            let vals = (0 ..< m * 512).map { Float(($0 * 13 + 5) % 89 - 44) / 32 }
                            let x = MLXArray(vals, [1, m, 512]).asType(dtype)
                            JANGHDenseFastQMV.fusedPrefillMinRowsOverride = 5
                            let got = JANGHDenseLinear.fusedMLP(
                                gate: gate, up: up, down: down, input: x, swiglu: swiglu)
                            eval(got)

                            JANGHDenseFastQMV.fusedPrefillMinRowsOverride = 0
                            let want = JANGHDenseLinear.fusedMLP(
                                gate: gate, up: up, down: down, input: x, swiglu: swiglu)
                            eval(want)

                            let maxDiff = max(abs(got.asType(.float32) - want.asType(.float32))).item(Float.self)
                            let refMag = max(max(abs(want.asType(.float32))).item(Float.self), 1.0)
                            let relErr = maxDiff / refMag
                            let tol: Float = dtype == .bfloat16 ? 2.5e-2 : 5e-3
                            #expect(
                                relErr <= tol,
                                "Fused verify/prefill MLP bits=\(bits) dtype=\(dtype) M=\(m) maxDiff=\(maxDiff) relErr=\(relErr)")
                        }
                    }
                }
            }
        #endif
    }
}
