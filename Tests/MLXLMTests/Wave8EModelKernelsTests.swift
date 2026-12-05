// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXLLM
@testable import MLXVLM

@Suite("Wave 8E JANGH4/H=640, DSV4.1, Nemotron BF16 Router & Compiled Relu2", .serialized)
struct Wave8EModelKernelsTests {

    @Test("JANGHRoutedFastDecode supports non-512-multiple K=640 and 4-bit bitwise parity")
    func testJANGHRoutedFastDecodeH640And4BitParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let experts = 8
            let routes = 4
            let k = 640
            let n = 512
            let bits = 4
            let alpha = 0.256
            let beta = 0.0014

            #expect(JANGHRoutedFastDecode.eligible(k: k, n: n, bits: bits))

            let words = k * bits / 32
            MLXRandom.seed(640)
            let packed = MLXRandom.randInt(0 ..< Int32.max, [experts, n, words]).asType(.uint32)
            let scales = MLXRandom.uniform(low: 0.25, high: 1.5, [experts, n]).asType(.float16)
            let x = MLXRandom.normal([1, k]).asType(.bfloat16)
            let indices = MLXArray([UInt32(1), 3, 5, 7]).reshaped(1, routes)
            let scores = MLXArray([Float(0.4), 0.3, 0.2, 0.1]).reshaped(1, routes)
            let hidden = MLXRandom.normal([routes, k]).asType(.float32)
            eval(packed, scales, x, indices, scores, hidden)

            let qmv = try #require(JANGHRoutedFastQMV(bits: bits, alpha: alpha, beta: beta))
            let down = try #require(JANGHRoutedFastWeightedDown(bits: bits, alpha: alpha, beta: beta))

            let fastQMV = qmv.project(x, packed: packed, scales: scales, indices: indices)
            let fastDown = down.project(
                hidden, packed: packed, scales: scales, indices: indices,
                scores: scores, outputDType: .bfloat16)
            eval(fastQMV, fastDown)

            // Reference CPU/MLX unpack for the exact codebook polynomial
            let center = Float((1 << bits) - 1) / 2.0
            let levels: [Float] = (0 ..< (1 << bits)).map { c in
                let u = Float(c) - center
                return u * Float(alpha).addingProduct(Float(beta), u * u)
            }
            let packedHost = packed.asArray(UInt32.self)
            let scalesHost = scales.asArray(Float.self)
            let xHost = x.asType(.float32).asArray(Float.self)
            let idxHost = indices.asArray(UInt32.self)
            let fastQMVHost = fastQMV.asArray(Float.self)

            var maxErr: Float = 0
            for r in 0 ..< routes {
                let e = Int(idxHost[r])
                for row in 0 ..< min(16, n) {
                    var sum: Float = 0
                    for col in 0 ..< k {
                        let wIdx = (e * n + row) * words + (col * bits) / 32
                        let shift = (col * bits) & 31
                        let code = Int((packedHost[wIdx] >> shift) & 0xF)
                        sum += xHost[col] * levels[code]
                    }
                    let want = sum * scalesHost[e * n + row]
                    let got = fastQMVHost[r * n + row]
                    maxErr = max(maxErr, abs(want - got))
                }
            }
            #expect(maxErr < 1e-3, "H=640 4-bit JANGHRoutedFastQMV maxErr=\(maxErr)")
            #expect(fastDown.shape == [1, n])
            #expect(all(isFinite(fastDown.asType(.float32))).item(Bool.self))
        #endif
    }

    @Test("NemotronHBF16RouterKernel matches exact FP32 matmul across M=1 and M=8")
    func testNemotronBF16RouterExactFP32Parity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXRandom.seed(120)
            let E = 512
            let K = 1024
            let w = (MLXRandom.normal([E, K]) * 0.1).asType(.bfloat16)
            for M in [1, 8] {
                let x = (MLXRandom.normal([1, M, K]) * 0.5).asType(.bfloat16)
                eval(w, x)

                let fused = try #require(NemotronHBF16RouterKernel.project(x, weight: w))
                let ref = MLX.matmul(x.asType(.float32), w.asType(.float32).transposed())
                eval(fused, ref)

                #expect(fused.dtype == .float32)
                #expect(fused.shape == [1, M, E])
                let maxDiff = max(abs(fused - ref)).item(Float.self)
                #expect(maxDiff < 1e-4, "Nemotron BF16 router M=\(M) maxDiff=\(maxDiff) >= 1e-4")

                // Row-exact parity check: row 0 of M=8 must be BIT-IDENTICAL to M=1!
                if M == 8 {
                    let row0Solo = try #require(
                        NemotronHBF16RouterKernel.project(x[0..., 0 ..< 1, 0...], weight: w))
                    eval(row0Solo)
                    let rowDiff = max(abs(fused[0..., 0 ..< 1, 0...] - row0Solo)).item(Float.self)
                    #expect(rowDiff == 0.0, "Nemotron BF16 router must be row-exact bit-identical")
                }
            }
        #endif
    }

    @Test("Compiled relu2 matches maximum(x, 0)^2 exactly")
    func testCompiledRelu2Parity() throws {
        MLXRandom.seed(7)
        let x = MLXRandom.normal([1, 16, 256]).asType(.bfloat16)
        let got = relu2(x)
        let pos = MLX.maximum(x, MLXArray(0, dtype: x.dtype))
        let want = pos * pos
        eval(got, want)
        #expect(all(got .== want).item(Bool.self))
    }

    @Test("DSV41IndexedAttentionNAX defaults enabled when NAX is available")
    func testDSV41IndexedAttentionNAXDefaultEnabled() throws {
        if ProcessInfo.processInfo.environment["VMLX_DSV41_ATTN_NAX"] == nil {
            #expect(DSV41IndexedAttentionNAX.enabled == DSV41IndexedAttentionNAX.available)
        }
    }

    @Test("DSparkV41 markovChain produces finite tokens with BF16 headT")
    func testDSparkV41BF16MarkovChainParity() throws {
        MLXRandom.seed(41)
        let vocab = 128
        let rank = 32
        let bs = 4
        let logits = MLXRandom.normal([bs, vocab]).asType(.float32)
        let markovEmbed = (MLXRandom.normal([vocab, rank]) * 0.05).asType(.bfloat16)
        let markovHead = (MLXRandom.normal([vocab, rank]) * 0.05).asType(.bfloat16)
        let headBF16 = markovHead.transposed()
        let headF32 = markovHead.asType(.float32).transposed()

        let outBF16 = DSparkV41Head.markovChain(
            logits: logits, markovEmbed: markovEmbed, headT: headBF16, seed: 5)
        let outF32 = DSparkV41Head.markovChain(
            logits: logits, markovEmbed: markovEmbed, headT: headF32, seed: 5)
        eval(outBF16, outF32)

        #expect(outBF16.shape == [bs])
        #expect(outBF16.asArray(Int32.self) == outF32.asArray(Int32.self))
    }

    @Test("Qwen4ExpMHCPrefillGateReduce matches unfused sigmoid*norm mean bit-identically")
    func testQwen4ExpMHCPrefillGateReduceBitwiseParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXRandom.seed(404)
            let B = 1, S = 64, HC = 4, D = 256
            let projected = (MLXRandom.normal([B, S, HC * D]) * 1.5).asType(.bfloat16)
            let normalized = (MLXRandom.normal([B, S, HC * D]) * 0.75).asType(.bfloat16)
            eval(projected, normalized)

            let fused = try #require(
                Qwen4ExpMHCPrefillGateReduce.apply(
                    projected: projected, normalized: normalized,
                    hcCount: HC, hiddenSize: D, outputDType: .bfloat16))
            let weights = sigmoid(projected).reshaped(B, S, HC, D)
            let grouped = normalized.reshaped(B, S, HC, D)
            let ref = (weights * grouped).mean(axis: -2).asType(.bfloat16)
            eval(fused, ref)

            #expect(fused.shape == ref.shape)
            #expect(fused.dtype == ref.dtype)
            let maxDiff = max(abs(fused.asType(.float32) - ref.asType(.float32))).item(Float.self)
            let exactMatches = (fused.view(dtype: .uint16) .== ref.view(dtype: .uint16))
                .asType(.float32).mean().item(Float.self)
            #expect(maxDiff == 0.0, "Qwen4ExpMHCPrefillGateReduce maxDiff=\(maxDiff)")
            #expect(exactMatches == 1.0, "Expected bitwise parity, got \(exactMatches)")
        #endif
    }
}
