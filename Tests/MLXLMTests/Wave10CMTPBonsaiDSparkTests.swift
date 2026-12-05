// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Wave 10C Adaptive Native MTP, Bonsai 2.5 FP16 MultiRow & Unified Metal 3 DSpark", .serialized)
struct Wave10CMTPBonsaiDSparkTests {

    @Test("MultiRowDecodeAttention FP16 matches reference SDPA for causal chain and branching tree at D=128 and D=256")
    func testMultiRowDecodeAttentionFP16Parity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXMetalTestLock.withLock {
                for headDim in [128, 256] {
                    MLXRandom.seed(UInt64(10300 + headDim))
                    let hq = 8, hkv = 2, prefix = 192, rows = 8
                    let q = (MLXRandom.normal([1, hq, rows, headDim]) * 0.25).asType(.float16)
                    let k = (MLXRandom.normal([1, hkv, prefix + rows, headDim]) * 0.25).asType(.float16)
                    let v = (MLXRandom.normal([1, hkv, prefix + rows, headDim]) * 0.25).asType(.float16)
                    let scale = 1.0 / sqrt(Float(headDim))

                    #expect(MultiRowDecodeAttention.eligible(queries: q, keys: k, values: v))

                    // 1) Causal linear chain
                    let gotCausal = MultiRowDecodeAttention.attend(
                        queries: q, keys: k, values: v, scale: scale)
                    let refCausal = MLXFast.scaledDotProductAttention(
                        queries: q, keys: k, values: v, scale: scale, mask: .causal)
                    eval(gotCausal, refCausal)
                    let diffCausal = MLX.abs(gotCausal.asType(.float32) - refCausal.asType(.float32))
                        .max().item(Float.self)
                    #expect(diffCausal < 0.015, "FP16 causal D=\(headDim) maxDiff=\(diffCausal)")

                    // 2) Branching draft tree (root=0, branch A: 0->1->2->3, branch B: 0->4->5, branch C: 0->1->6->7)
                    let paths: [[Int]] = [
                        [0],
                        [0, 1],
                        [0, 1, 2],
                        [0, 1, 2, 3],
                        [0, 4],
                        [0, 4, 5],
                        [0, 1, 6],
                        [0, 1, 6, 7],
                    ]
                    var allowed = Array(repeating: Array(repeating: false, count: rows), count: rows)
                    for (r, path) in paths.enumerated() {
                        for anc in path { allowed[r][anc] = true }
                    }
                    let winBits = MultiRowDecodeAttention.windowBits(allowed)
                    let gotTree = MultiRowDecodeAttention.attend(
                        queries: q, keys: k, values: v, scale: scale, windowBits: winBits)

                    var maskFlat = [Bool](repeating: true, count: rows * (prefix + rows))
                    for r in 0 ..< rows {
                        for c in 0 ..< rows {
                            maskFlat[r * (prefix + rows) + prefix + c] = allowed[r][c]
                        }
                    }
                    let treeMask = MLXArray(maskFlat, [1, 1, rows, prefix + rows])
                    let refTree = MLXFast.scaledDotProductAttention(
                        queries: q, keys: k, values: v, scale: scale, mask: .array(treeMask))
                    eval(gotTree, refTree)
                    let diffTree = MLX.abs(gotTree.asType(.float32) - refTree.asType(.float32))
                        .max().item(Float.self)
                    #expect(diffTree < 0.015, "FP16 tree D=\(headDim) maxDiff=\(diffTree)")
                }
            }
        #endif
    }

    @Test("DFlash2Kernels.topK matches exact top-K across K=16, K=32, and K=64")
    func testWideTopKExactParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(10310)
                let p = 4, v = 32768
                let logits = (MLXRandom.normal([1, p, v]) * 3.0).asType(.float32)
                eval(logits)
                let hostLogits = logits.asArray(Float.self)

                for k in [16, 32, 64] {
                    let res = try #require(DFlash2Kernels.topK(logits: logits, topK: k))
                    eval(res.unary, res.candidates)
                    let gotVals = res.unary.asArray(Float.self)
                    let gotIds = res.candidates.asArray(Int32.self)
                    for pos in 0 ..< p {
                        let base = pos * v
                        var sorted: [(val: Float, idx: Int32)] = []
                        sorted.reserveCapacity(v)
                        for j in 0 ..< v {
                            sorted.append((val: hostLogits[base + j], idx: Int32(j)))
                        }
                        sorted.sort { (a: (val: Float, idx: Int32), b: (val: Float, idx: Int32)) -> Bool in
                            if a.val != b.val { return a.val > b.val }
                            return a.idx < b.idx
                        }
                        for j in 0 ..< k {
                            let idx = pos * k + j
                            #expect(gotIds[idx] == sorted[j].idx, "K=\(k) pos=\(pos) rank=\(j)")
                            #expect(abs(gotVals[idx] - sorted[j].val) < 1e-5)
                        }
                    }
                }
            }
        #endif
    }

    @Test("Unified Metal 3 dsparkMarkovChain matches reference across greedy, Gumbel-coupled, multiMax, and softmax-sampled")
    func testDSparkMarkovChainTopKParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(10320)
                let vocab = 1024, rank = 256, p = 6, k = 32
                let w1 = (MLXRandom.normal([vocab, rank]) * 0.25).asType(.bfloat16)
                let w2 = (MLXRandom.normal([vocab, rank]) * 0.25).asType(.bfloat16)
                let logits = (MLXRandom.normal([1, p, vocab]) * 2.0).asType(.float32)
                let top = try #require(DFlash2Kernels.topK(logits: logits, topK: k))
                let unary = top.unary[0]
                let cands = top.candidates[0]
                let anchor = MLXArray([Int32(42)])
                eval(w1, w2, unary, cands)

                // 1) Greedy
                let greedyFused = try #require(DFlash2Kernels.dsparkMarkovChain(
                    unary: unary, candidates: cands, w1: w1, w2: w2, anchor: anchor))
                eval(greedyFused.path)
                var prev = MLXArray(Int32(42))
                var refGreedy: [Int32] = []
                for step in 0 ..< p {
                    let lat = w1[prev].asType(.float32)
                    let bias = matmul(w2[cands[step]].asType(.float32), lat)
                    let score = unary[step] + bias
                    let tok = take(cands[step], argMax(score), axis: 0).asType(.int32)
                    eval(tok)
                    refGreedy.append(tok.item(Int32.self))
                    prev = tok
                }
                #expect(greedyFused.path.asArray(Int32.self) == refGreedy)

                // 2) Gumbel-coupled + Ernie 5.5 multiMax
                let noise = (MLXRandom.normal([p, vocab]) * 1.5).asType(.float32)
                let invTemp: Float = 1.25
                let ranges = MLXArray([Float(-10.0), Float(10.0), Float(-20.0), Float(20.0)])
                let slopes = MLXArray([Float(0.1), Float(-0.1), Float(0.01), Float(-0.01)])
                let mmFused = try #require(DFlash2Kernels.dsparkMarkovChain(
                    unary: unary, candidates: cands, w1: w1, w2: w2, anchor: anchor,
                    noise: noise, inverseTemperature: invTemp,
                    multiMaxRanges: ranges, multiMaxSlopes: slopes))
                eval(mmFused.path)
                prev = MLXArray(Int32(42))
                var refMM: [Int32] = []
                for step in 0 ..< p {
                    let lat = w1[prev].asType(.float32)
                    let bias = matmul(w2[cands[step]].asType(.float32), lat)
                    var v = unary[step] + bias
                    let a = maximum(ranges[0] - v, MLXArray(Float(0)))
                    let b = maximum(v - ranges[1], MLXArray(Float(0)))
                    let c = maximum(ranges[2] - v, MLXArray(Float(0)))
                    let e = maximum(v - ranges[3], MLXArray(Float(0)))
                    v = v + slopes[0] * a + slopes[1] * b + slopes[2] * (c * c) + slopes[3] * (e * e)
                    let score = v * invTemp + take(noise[step], cands[step], axis: 0)
                    let tok = take(cands[step], argMax(score), axis: 0).asType(.int32)
                    eval(tok)
                    refMM.append(tok.item(Int32.self))
                    prev = tok
                }
                #expect(mmFused.path.asArray(Int32.self) == refMM)

                // 3) Softmax-sampled top-K
                let uniforms = MLXArray([Float(0.15), 0.72, 0.33, 0.91, 0.05, 0.50])
                let sampFused = try #require(DFlash2Kernels.dsparkMarkovChain(
                    unary: unary, candidates: cands, w1: w1, w2: w2, anchor: anchor,
                    inverseTemperature: 1.0 / 0.8, uniforms: uniforms))
                let probs = try #require(sampFused.probs)
                eval(sampFused.path, probs)
                let probSums = probs.sum(axis: -1).asArray(Float.self)
                for s in probSums {
                    #expect(abs(s - 1.0) < 1e-4, "Sampled probabilities must sum to 1.0 (got \(s))")
                }
            }
        #endif
    }

    @Test("Fused full-vocab dsparkFullVocabArgmaxStep matches exact full-vocab matmul+argmax")
    func testDSparkFullVocabArgmaxStepParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(10330)
                let vocab = 8192, rank = 128
                let w1 = (MLXRandom.normal([vocab, rank]) * 0.2).asType(.bfloat16)
                let w2 = (MLXRandom.normal([vocab, rank]) * 0.2).asType(.bfloat16)
                let baseRow = (MLXRandom.normal([vocab]) * 2.5).asType(.float32)
                let noiseRow = (MLXRandom.normal([vocab]) * 1.2).asType(.float32)
                let prev = MLXArray([Int32(137)])
                eval(w1, w2, baseRow, noiseRow)

                let gotGreedy = try #require(DFlash2Kernels.dsparkFullVocabArgmaxStep(
                    baseRow: baseRow, w1: w1, w2: w2, previousId: prev))
                let refBias = matmul(w2.asType(.float32), w1[prev[0]].asType(.float32))
                let refGreedy = argMax(baseRow + refBias).asType(.int32)
                eval(gotGreedy, refGreedy)
                #expect(gotGreedy[0].item(Int32.self) == refGreedy.item(Int32.self))

                let invT: Float = 1.4
                let gotNoisy = try #require(DFlash2Kernels.dsparkFullVocabArgmaxStep(
                    baseRow: baseRow, w1: w1, w2: w2, previousId: prev,
                    noiseRow: noiseRow, inverseTemperature: invT))
                let refNoisy = argMax((baseRow + refBias) * invT + noiseRow).asType(.int32)
                eval(gotNoisy, refNoisy)
                #expect(gotNoisy[0].item(Int32.self) == refNoisy.item(Int32.self))
            }
        #endif
    }
}
