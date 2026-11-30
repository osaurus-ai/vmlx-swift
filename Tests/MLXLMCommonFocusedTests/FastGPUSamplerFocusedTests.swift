// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Fast GPU parallel sampler", .serialized)
struct FastGPUSamplerFocusedTests {

    @Test("TopP, TopK, MinP, and combined support + empirical distribution match exact law")
    func distributionAndSupportParity() throws {
        try FocusedMLXTestSupport.withLock {
            let probs = MLXArray([0.0 as Float, 0.5 as Float, 0.4 as Float, 0.1 as Float])[
                .newAxis, .ellipsis]
            let logits = log(probs)

            // 1. top_p = 0.6 -> only tokens {1, 2} with P(1)=5/9, P(2)=4/9
            do {
                let sampler = TopPSampler(temperature: 1.0, topP: 0.6, randomSeed: 42)
                var counts: [Int: Int] = [:]
                let draws = 2000
                for _ in 0 ..< draws {
                    let t = sampler.sample(logits: logits).item(Int.self)
                    counts[t, default: 0] += 1
                }
                #expect(Set(counts.keys).isSubset(of: [1, 2]))
                #expect(abs(Float(counts[1, default: 0]) / Float(draws) - 0.5556) < 0.06)
                #expect(abs(Float(counts[2, default: 0]) / Float(draws) - 0.4444) < 0.06)
            }

            // 2. top_k = 1 -> strictly argmax (token 1)
            do {
                let sampler = TopPSampler(temperature: 1.0, topP: 0.95, topK: 1, randomSeed: 7)
                for _ in 0 ..< 32 {
                    #expect(sampler.sample(logits: logits).item(Int.self) == 1)
                }
            }

            // 3. min_p = 0.25 -> keeps tokens with p >= 0.5 * 0.25 = 0.125 -> {1, 2}
            do {
                let sampler = TopPSampler(temperature: 1.0, minP: 0.25, randomSeed: 99)
                var seen: Set<Int> = []
                for _ in 0 ..< 300 {
                    seen.insert(sampler.sample(logits: logits).item(Int.self))
                }
                #expect(seen == [1, 2])
            }

            // 4. Tiny top_p = 1e-9 always retains one valid max-score token
            do {
                let tied = MLXArray([1.0 as Float, 3.0 as Float, 3.0 as Float, -2.0 as Float])[
                    .newAxis, .ellipsis]
                let sampler = TopPSampler(temperature: 1.0, topP: 1e-9, randomSeed: 123)
                for _ in 0 ..< 16 {
                    let t = sampler.sample(logits: tied).item(Int.self)
                    #expect(t == 1 || t == 2)
                }
            }

            // 5. Small top_k path (K=2 with top_p=0.95) matches exact distribution {1: 5/9, 2: 4/9}
            do {
                let sampler = TopPSampler(temperature: 1.0, topP: 0.95, topK: 2, randomSeed: 77)
                var counts: [Int: Int] = [:]
                let draws = 2000
                for _ in 0 ..< draws {
                    let t = sampler.sample(logits: logits).item(Int.self)
                    counts[t, default: 0] += 1
                }
                #expect(Set(counts.keys).isSubset(of: [1, 2]))
                #expect(abs(Float(counts[1, default: 0]) / Float(draws) - 0.5556) < 0.06)
                #expect(abs(Float(counts[2, default: 0]) / Float(draws) - 0.4444) < 0.06)
            }

            // 6. Small top_k path (K=3 with top_p=0.6) still enforces exact full-vocab top_p -> {1, 2}
            do {
                let sampler = TopPSampler(temperature: 1.0, topP: 0.6, topK: 3, randomSeed: 88)
                var seen: Set<Int> = []
                for _ in 0 ..< 400 {
                    seen.insert(sampler.sample(logits: logits).item(Int.self))
                }
                #expect(seen == [1, 2])
            }
        }
    }

    @Test("All-tied large vocab with top_p + top_k stays valid and deterministic with seed")
    func tiedLargeVocabAndSeedDeterminism() throws {
        try FocusedMLXTestSupport.withLock {
            let vocab = 157_184
            let uniform = MLXArray.zeros([1, vocab], type: Float.self)
            let s1 = TopPSampler(temperature: 1.0, topP: 0.95, topK: 20, randomSeed: 2026)
            let s2 = TopPSampler(temperature: 1.0, topP: 0.95, topK: 20, randomSeed: 2026)
            for _ in 0 ..< 8 {
                let a = s1.sample(logits: uniform).item(Int.self)
                let b = s2.sample(logits: uniform).item(Int.self)
                #expect(a == b)
                #expect(a >= 0 && a < vocab)
            }
        }
    }

    @Test("Multi-row [4, V] and [1, 1, V] shapes across f32/f16/bf16 and NaN safety")
    func shapesDtypesAndNaNSafety() throws {
        try FocusedMLXTestSupport.withLock {
            let vocab = 200_003
            let sampler = TopPSampler(
                temperature: 1.0, topP: 0.95, topK: 20, minP: 0.01, randomSeed: 55)
            for dtype in [DType.float32, .float16, .bfloat16] {
                let batch = MLXRandom.normal([4, vocab]).asType(dtype)
                let outBatch = sampler.sample(logits: batch)
                MLX.eval(outBatch)
                #expect(outBatch.shape == [4])
                for token in outBatch.asArray(Int32.self) {
                    #expect(token >= 0 && Int(token) < vocab)
                }

                let row3D = MLXRandom.normal([1, 1, vocab]).asType(dtype)
                let out3D = sampler.sample(logits: row3D)
                MLX.eval(out3D)
                #expect(out3D.shape == [1, 1])
                let t3 = out3D.reshaped(-1)[0].item(Int.self)
                #expect(t3 >= 0 && t3 < vocab)
            }

            // NaN logit must return a valid in-vocabulary token (never crash or OOB).
            let nanRow = MLXArray([1.0 as Float, Float.nan, 5.0 as Float, 2.0 as Float])[
                .newAxis, .ellipsis]
            let nanOut = sampler.sample(logits: nanRow).item(Int.self)
            #expect(nanOut >= 0 && nanOut < 4)
        }
    }

    @Test("topKFilteredLogprobs matches full-vocab filteredLogprobs on multi-row batches")
    func topKFilteredLogprobsParity() throws {
        try FocusedMLXTestSupport.withLock {
            let vocab = 8192
            let logits = MLXRandom.normal([4, vocab])
            let sampler = TopPSampler(temperature: 0.8, topP: 0.95, topK: 20, minP: 0.02)

            // Reference full-vocab calculation
            let scaled = logits * (1 / MLXArray(Float(0.8)))
            var ref = scaled - logSumExp(scaled, axis: -1, keepDims: true)
            let sortedIdx = argSort(ref, axis: -1)
            let sortedLP = takeAlong(ref, sortedIdx, axis: -1)
            let cumP = cumsum(exp(sortedLP), axis: -1)
            let negInf = MLXArray(-Float.infinity)
            ref = putAlong(ref, sortedIdx, values: MLX.where(cumP .> (1 - Float(0.95)), sortedLP, negInf), axis: -1)
            let minThresh = ref.max(axis: -1, keepDims: true) + log(MLXArray(Float(0.02)))
            ref = MLX.where(ref .>= minThresh, ref, negInf)
            let maskIdx = argPartition(-ref, kth: 19, axis: -1)[.ellipsis, 20 ..< vocab]
            ref = putAlong(ref, maskIdx, values: negInf, axis: -1)

            let got = sampler.filteredLogprobs(logits)
            MLX.eval(ref, got)

            let refFinite = isFinite(ref)
            let gotFinite = isFinite(got)
            #expect(all(refFinite .== gotFinite).item(Bool.self))
            let diff = abs(MLX.where(refFinite, got - ref, MLXArray(Float(0.0)))).max().item(Float.self)
            #expect(diff < 1e-4, "max logprob diff \(diff)")
        }
    }

    @Test("Paired GPU timing on 200003-vocab row beats full-vocab argSort path")
    func paired200kVocabLatencyCheck() throws {
        try FocusedMLXTestSupport.withLock {
            guard Device.defaultDevice() == .gpu, FastGPUSampler.isEnabled else { return }
            let vocab = 200_003
            let logits = MLXRandom.normal([1, vocab]).asType(.float32)
            MLX.eval(logits)

            for (label, topK) in [
                ("topP=0.95,topK=0", 0), ("topP=0.95,topK=20", 20), ("topP=0.95,topK=64", 64),
            ] {
                let sampler = TopPSampler(temperature: 1.0, topP: 0.95, topK: topK, randomSeed: 1)
                let rng = MLXRandom.RandomState(seed: 1)

                func runLegacy() -> MLXArray {
                    var lp = logits - logSumExp(logits, axis: -1, keepDims: true)
                    let idx = argSort(lp, axis: -1)
                    let slp = takeAlong(lp, idx, axis: -1)
                    let cp = cumsum(exp(slp), axis: -1)
                    let negInf = MLXArray(-Float.infinity)
                    lp = putAlong(lp, idx, values: MLX.where(cp .> Float(0.05), slp, negInf), axis: -1)
                    if topK > 0 {
                        let mi = argPartition(-lp, kth: topK - 1, axis: -1)[.ellipsis, topK ..< vocab]
                        lp = putAlong(lp, mi, values: negInf, axis: -1)
                    }
                    return withRandomState(rng) { categorical(lp) }
                }

                // Warmup
                for _ in 0 ..< 3 {
                    let a = runLegacy()
                    let b = sampler.sample(logits: logits)
                    MLX.eval(a, b)
                }

                let iters = 20
                let t0 = Date().timeIntervalSinceReferenceDate
                for _ in 0 ..< iters {
                    let a = runLegacy()
                    MLX.eval(a)
                }
                let legacyMs = (Date().timeIntervalSinceReferenceDate - t0) * 1000.0 / Double(iters)

                let t1 = Date().timeIntervalSinceReferenceDate
                for _ in 0 ..< iters {
                    let b = sampler.sample(logits: logits)
                    MLX.eval(b)
                }
                let fastMs = (Date().timeIntervalSinceReferenceDate - t1) * 1000.0 / Double(iters)

                let speedup = legacyMs / max(fastMs, 1e-6)
                print(
                    "[FastGPUSamplerBench] \(label) vocab=\(vocab) legacy=\(legacyMs)ms fast=\(fastMs)ms speedup=\(speedup)x")
                #expect(fastMs < legacyMs, "\(label): expected fast (\(fastMs)ms) < legacy (\(legacyMs)ms)")
            }
        }
    }
}
