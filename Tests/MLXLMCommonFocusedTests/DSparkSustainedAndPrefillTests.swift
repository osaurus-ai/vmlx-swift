// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Focused unit proofs for DSpark adaptive sustained decode & multi-turn prefill optimizations:
//   1. `DeepseekV41MPPIndexScores.decodeIndexScores` multi-row (L = 1, 4, 6, 8) M5 NAX kernel matches
//      CPU FP64/FP32 reference for both FP32 and BF16 head weights (DSpark verify L=2...8 fast path).
//   2. `DSV41CompressShare.denseIndexK` caches dequantized shared indexK across index-source layers
//      [20, 24, 28, 32, 36] and auto-invalidates when `indexK` changes.
//   3. `DFlash2Kernels.dsparkFullVocabArgmaxStep` inline Philox-4x32-10 Gumbel + VEC4 (R=256/128)
//      matches materialized `FastGPUSampler.philoxGumbel` bit-for-bit across seeds, 64-bit positions,
//      ranks, and multiMax configurations.
//   4. `DSparkV41Attention.attend` fused GPU SDPA with learned sinks matches CPU FP32 reference.
//   5. `DSparkPricedWidth.observeCost` adapts verify cost slope cleanly across hardware/context regimes
//      and ramps faster on prose->code recovery.
//   6. `DSparkGovernor` warm `initialARSecondsPerToken` + `DSparkCrossTurnMemory` bucket isolation +
//      self-governing sampled-mode `DFlash2PromptLookup` exactness.
//   7. `IncrementalBPEPrefixCache.encode` matches full uncached encoding token-for-token across
//      growing multi-turn DeepSeek-V4 prompts, adversarial literal delimiters, and fails closed when
//      delimiter boundary self-check fails.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("DSpark adaptive sustained decode and multi-turn prefill optimizations", .serialized)
struct DSparkSustainedAndPrefillTests {

    // MARK: 1. Multi-row MPP decode / DSpark-verify index scores (L = 1...8)

    @Test("DeepseekV41MPPIndexScores.decodeIndexScores matches CPU FP64 reference across L = 1, 4, 6, 8")
    func mppDecodeIndexScoresMultiRowParity() throws {
        try Device.withDefaultDevice(.gpu) {
            guard DeepseekV41MPPIndexScores.available() else { return }
            for L in [1, 4, 6, 8] {
                for (H, S, wDtype) in [(32, 300, DType.float32), (32, 1025, DType.bfloat16), (16, 257, DType.float32)] {
                    let inp = DeepseekV41MPPIndexScoresFocusedTests.inputs(
                        S: L, P: S, H: H, D: 128, seed: UInt64(9000 + L * 31 + S + H))
                    let headW = wDtype == .float32 ? inp.w : inp.w.asType(.bfloat16)
                    let scale: Float = 0.25
                    let out = try #require(
                        DeepseekV41MPPIndexScores.decodeIndexScores(
                            q: inp.q, poolKeys: inp.k, headW: headW, scale: scale))
                    eval(out)
                    #expect(out.shape == [1, L, S])
                    let ref = DeepseekV41MPPIndexScoresFocusedTests.reference64(inp, scale: Double(scale))
                    let rel = DeepseekV41MPPIndexScoresFocusedTests.maxRel(out, ref)
                    // BF16 headW adds <= 0.4% rounding; FP32 headW is near machine precision (~2e-6).
                    let tol: Double = wDtype == .float32 ? 1e-4 : 1e-2
                    #expect(rel < tol, "L=\(L) H=\(H) S=\(S) wDtype=\(wDtype) maxRel=\(rel)")
                }
            }
            // L = 9 is outside the 1...8 small-L contract and must return nil (falls through to prefill MPP).
            let inp9 = DeepseekV41MPPIndexScoresFocusedTests.inputs(S: 9, P: 256, H: 32, D: 128, seed: 9999)
            #expect(DeepseekV41MPPIndexScores.decodeIndexScores(q: inp9.q, poolKeys: inp9.k, headW: inp9.w) == nil)
        }
    }

    @Test("Non-NAX Metal 3 fused index scores match CPU FP64 reference across DSpark verify L = 2, 4, 6, 8")
    func metal3FusedVerifyIndexScoresParity() throws {
        #if canImport(Metal)
        try Device.withDefaultDevice(.gpu) {
            for L in [2, 4, 6, 8] {
                let inp = DeepseekV41MPPIndexScoresFocusedTests.inputs(
                    S: L, P: 300, H: 32, D: 128, seed: UInt64(9500 + L * 17))
                let out = try #require(
                    DeepseekV41FusedIndexScores.poolIndexScores(
                        q: inp.q.asType(.float32),
                        poolKeys: inp.k.asType(.float32),
                        headW: inp.w.asType(.float32),
                        scale: 1.0))
                eval(out)
                #expect(out.shape == [1, L, 300])
                let ref = DeepseekV41MPPIndexScoresFocusedTests.reference64(inp, scale: 1.0)
                let rel = DeepseekV41MPPIndexScoresFocusedTests.maxRel(out, ref)
                #expect(rel < 1e-4, "Metal3 fused L=\(L) maxRel=\(rel)")
            }
        }
        #endif
    }

    // MARK: 2. DSV41CompressShare.denseIndexK cross-layer cache & invalidation

    @Test("DSV41CompressShare.denseIndexK caches shared 4-bit indexK across layers and invalidates on update")
    func compressShareDenseIndexKCachingAndInvalidation() {
        Device.withDefaultDevice(.cpu) {
            let s1 = DeepseekV4PoolStorage(quantizationEnabled: true, hotByteLimit: 0, bits: 4, contiguous: true)
            let data1 = DeepseekV41DSparkFocusedTests.random([1, 96, 128], seed: 4101, scale: 0.5).asType(.bfloat16)
            s1.append(data1)
            let view1 = DeepseekV4PoolView(storage: s1)

            let share = DSV41CompressShare()
            share.indexK = view1
            let first = share.denseIndexK(from: view1, rows: 96, dtype: .bfloat16)
            let second = share.denseIndexK(from: view1, rows: 96, dtype: .bfloat16)
            eval(first, second)
            #expect(first.shape == [1, 96, 128])
            #expect(MLX.abs(first.asType(.float32) - second.asType(.float32)).max().item(Float.self) == 0)

            // Updating `share.indexK` to a new owner pool must invalidate the cached tensor.
            let s2 = DeepseekV4PoolStorage(quantizationEnabled: true, hotByteLimit: 0, bits: 4, contiguous: true)
            let data2 = DeepseekV41DSparkFocusedTests.random([1, 96, 128], seed: 4202, scale: 0.5).asType(.bfloat16)
            s2.append(data2)
            let view2 = DeepseekV4PoolView(storage: s2)
            share.indexK = view2
            let afterSwap = share.denseIndexK(from: view2, rows: 96, dtype: .bfloat16)
            let ref2 = view2.materialized().asType(.bfloat16)
            eval(afterSwap, ref2)
            #expect(MLX.abs(afterSwap.asType(.float32) - ref2.asType(.float32)).max().item(Float.self) == 0)
            #expect(MLX.abs(afterSwap.asType(.float32) - first.asType(.float32)).max().item(Float.self) > 1e-3)
        }
    }

    @Test("Fused Metal 3 Q4 pool quantize/dequantize matches CPU reference bit-for-bit across GS=32/64 and D=128/512")
    func fusedPoolQ4QuantDequantParity() {
        #if canImport(Metal)
        for (rows, dim, gs, dtype) in [
            (96, 128, 32, DType.bfloat16),
            (64, 512, 32, DType.bfloat16),
            (48, 512, 64, DType.float16),
            (32, 128, 64, DType.float32),
        ] {
            let x = DeepseekV41DSparkFocusedTests.random([1, rows, dim], seed: UInt64(5100 + rows + dim + gs), scale: 1.5)
                .asType(dtype)
            eval(x)

            let cpuSeg = Device.withDefaultDevice(.cpu) {
                let s = DeepseekV4PoolStorage.quantize(x, bits: 4, groupSize: gs)
                eval(s.codes, s.scales, s.biases)
                return s
            }
            let gpuSeg = Device.withDefaultDevice(.gpu) {
                let s = DeepseekV4PoolStorage.quantize(x, bits: 4, groupSize: gs)
                eval(s.codes, s.scales, s.biases)
                return s
            }
            #expect(arrayEqual(gpuSeg.scales, cpuSeg.scales).item(Bool.self), "scales mismatch D=\(dim) GS=\(gs)")
            #expect(arrayEqual(gpuSeg.biases, cpuSeg.biases).item(Bool.self), "biases mismatch D=\(dim) GS=\(gs)")
            #expect(arrayEqual(gpuSeg.codes, cpuSeg.codes).item(Bool.self), "codes mismatch D=\(dim) GS=\(gs)")

            let cpuDeq = Device.withDefaultDevice(.cpu) {
                let d = DeepseekV4PoolStorage.dequantize(cpuSeg)
                eval(d)
                return d
            }
            let gpuDeq = Device.withDefaultDevice(.gpu) {
                let d = DeepseekV4PoolStorage.dequantize(gpuSeg)
                eval(d)
                return d
            }
            #expect(arrayEqual(gpuDeq, cpuDeq).item(Bool.self), "dequant mismatch D=\(dim) GS=\(gs) dtype=\(dtype)")
        }

        // Verify zero-copy storage-backed views for indexer and DSpark verify (isPrefill: false)
        Device.withDefaultDevice(.gpu) {
            let cache = DeepseekV41DSparkFocusedTests.v41Cache(slidingWindow: 16, compressRatio: 4, layout: .contiguous)
            let compRows = DeepseekV41DSparkFocusedTests.random([1, 64, 512], seed: 5301, scale: 0.5).asType(.bfloat16)
            let idxRows = DeepseekV41DSparkFocusedTests.random([1, 64, 128], seed: 5302, scale: 0.5).asType(.bfloat16)
            let compVerifyView = cache.appendPooled(.compressor, value: compRows, isPrefill: false)
            let idxPrefillView = cache.appendPooled(.indexer, value: idxRows, isPrefill: true)
            #expect(compVerifyView.denseArray == nil && compVerifyView.nibbleSlab != nil)
            #expect(idxPrefillView.denseArray == nil && idxPrefillView.nibbleSlab != nil)
        }
        #endif
    }

    // MARK: 3. Inline Philox-4x32-10 Gumbel + VEC4 full-vocab Markov argmax parity

    @Test("dsparkFullVocabArgmaxStep inline Philox + VEC4 matches materialized FastGPUSampler.philoxGumbel bit-for-bit")
    func fullVocabInlinePhiloxAndVec4Parity() throws {
        #if canImport(Metal)
        try Device.withDefaultDevice(.gpu) {
            let vocab = 8192
            for rank in [64, 128, 256] {
                MLXRandom.seed(UInt64(20260 + rank))
                let w1 = (MLXRandom.normal([vocab, rank]) * 0.2).asType(.bfloat16)
                let w2 = (MLXRandom.normal([vocab, rank]) * 0.2).asType(.bfloat16)
                let baseRow = (MLXRandom.normal([vocab]) * 2.0).asType(.float32)
                let prev = MLXArray([Int32(421)])
                let seed: UInt64 = 0xDEAD_BEEF_CAFE_BABE
                let seedWords = MLXArray([UInt32(truncatingIfNeeded: seed), UInt32(truncatingIfNeeded: seed >> 32)])
                eval(w1, w2, baseRow, prev, seedWords)

                let refBias = matmul(w2.asType(.float32), w1[prev[0]].asType(.float32))
                for pos in [UInt64(0), UInt64(17), UInt64(1) << 33 | 99] {
                    let invT: Float = 1.0 / 0.85
                    let inlineTok = try #require(DFlash2Kernels.dsparkFullVocabArgmaxStep(
                        baseRow: baseRow, w1: w1, w2: w2, previousId: prev,
                        inverseTemperature: invT,
                        philoxSeed: seed, philoxPosition: pos))
                    let gumbel = try #require(FastGPUSampler.philoxGumbel(
                        seedWords: seedWords, firstPosition: pos, count: 1, vocab: vocab))[0]
                    let matTok = try #require(DFlash2Kernels.dsparkFullVocabArgmaxStep(
                        baseRow: baseRow, w1: w1, w2: w2, previousId: prev,
                        noiseRow: gumbel, inverseTemperature: invT))
                    let refTok = argMax((baseRow + refBias) * invT + gumbel).asType(.int32)
                    eval(inlineTok, matTok, refTok)
                    #expect(inlineTok[0].item(Int32.self) == matTok[0].item(Int32.self), "rank=\(rank) pos=\(pos)")
                    #expect(inlineTok[0].item(Int32.self) == refTok.item(Int32.self), "rank=\(rank) pos=\(pos)")
                }
            }
        }
        #endif
    }

    // MARK: 4. DSparkV41Attention fused GPU SDPA parity with CPU FP32 reference

    @Test("DSparkV41Attention fused GPU SDPA with sinks matches CPU FP32 reference")
    func dsparkV41AttentionFusedSDPAParity() throws {
        #if canImport(Metal)
        let baseCfg = DeepseekV41SuffixPruneFocusedTests.config()
        let cfg = DSparkV41Config(baseCfg, raw: ["dspark_block_size": 5, "dspark_markov_rank": 32])
        let attn = DSparkV41Attention(cfg, mxfp8: false)
        // Populate deterministic non-zero weights and sinks.
        var updates: [String: MLXArray] = [:]
        var seed: UInt64 = 7700
        for (key, arr) in attn.parameters().flattened() {
            seed &+= 13
            updates[key] = DeepseekV41DSparkFocusedTests.random(arr.shape, seed: seed, scale: 0.15).asType(arr.dtype)
        }
        try attn.update(parameters: ModuleParameters.unflattened(updates), verify: .all)

        let x = DeepseekV41DSparkFocusedTests.random([1, 5, cfg.hiddenSize], seed: 7801, scale: 0.4).asType(.bfloat16)
        let win = DeepseekV41DSparkFocusedTests.random([1, 32, cfg.headDim], seed: 7802, scale: 0.4).asType(.bfloat16)
        let pos = MLXArray([Int32(32), 33, 34, 35, 36])
        eval(x, win, pos)

        let cpuOut = Device.withDefaultDevice(.cpu) {
            let y = attn.attend(x, positions: pos, window: win)
            eval(y)
            return y.asType(.float32)
        }
        let gpuOut = Device.withDefaultDevice(.gpu) {
            let y = attn.attend(x, positions: pos, window: win)
            eval(y)
            return y.asType(.float32)
        }
        let maxDiff = MLX.abs(gpuOut - cpuOut).max().item(Float.self)
        let peak = MLX.abs(cpuOut).max().item(Float.self)
        #expect(maxDiff / max(peak, 1e-4) < 0.03, "maxDiff=\(maxDiff) peak=\(peak)")
        #endif
    }

    // MARK: 5. DSparkPricedWidth online cost adaptation & fast prose->code recovery

    @Test("DSparkPricedWidth.observeCost adapts affine (baseOverhead, marginal slope) without narrow-width spiral")
    func pricedWidthOnlineCostAdaptation() {
        // Real M5 Max MoE curve: AR=32ms, fixed draft+verify overhead ~1.22x AR, marginal ~0.12x AR per row.
        var wM5 = DSparkPricedWidth(ladderTop: 5, costPerRow: 0.18)
        for _ in 0 ..< 25 {
            wM5.observeCost(drafts: 1, seconds: 0.043, arStep: 0.032)
            wM5.observeCost(drafts: 5, seconds: 0.058, arStep: 0.032)
        }
        #expect(wM5.costPerRow < 0.14 && wM5.costPerRow >= DSparkPricedWidth.minMeasuredCostPerRow)
        #expect(wM5.baseOverhead >= 1.15 && wM5.baseOverhead <= 1.35)
        // High-acceptance code must still reach full block width (5), not get crushed by fixed overhead.
        for _ in 0 ..< 10 { wM5.observe(drafts: 5, accepted: 5) }
        #expect(wM5.width == 5)

        // Heavy-context / steeper hardware marginal slope (~0.23x AR per row).
        var wHigh = DSparkPricedWidth(ladderTop: 5, costPerRow: 0.12)
        for _ in 0 ..< 25 {
            wHigh.observeCost(drafts: 2, seconds: 0.050, arStep: 0.030)
            wHigh.observeCost(drafts: 5, seconds: 0.071, arStep: 0.030)
        }
        #expect(wHigh.costPerRow > 0.19 && wHigh.costPerRow <= DSparkPricedWidth.maxMeasuredCostPerRow)

        // Outlier and invalid values are clamped / ignored; narrow drafts=1 alone never spirals costPerRow.
        var wClamp = DSparkPricedWidth(ladderTop: 5, costPerRow: 0.18)
        for _ in 0 ..< 10 { wClamp.observeCost(drafts: 1, seconds: 0.045, arStep: 0.030) }
        #expect(wClamp.costPerRow == 0.18)
        for _ in 0 ..< 30 { wClamp.observeCost(drafts: 4, seconds: 0.020, arStep: 0.030) }
        #expect(wClamp.costPerRow >= DSparkPricedWidth.minMeasuredCostPerRow)
        let saved = wClamp.costPerRow
        wClamp.observeCost(drafts: 4, seconds: .nan, arStep: 0.030)
        wClamp.observeCost(drafts: 4, seconds: 0.050, arStep: 0.0)
        #expect(wClamp.costPerRow == saved)

        // Prose -> code recovery: after low acceptance collapses width, 2 full accepts recover quickly.
        var wRamp = DSparkPricedWidth(ladderTop: 5, costPerRow: 0.12)
        for _ in 0 ..< 8 { wRamp.observe(drafts: 4, accepted: 0) }
        let lowW = wRamp.width
        #expect(lowW < 5)
        wRamp.observe(drafts: lowW, accepted: lowW)
        wRamp.observe(drafts: wRamp.width, accepted: wRamp.width)
        #expect(wRamp.width > lowW)
    }

    // MARK: 6. DSparkGovernor warm prior, DSparkCrossTurnMemory buckets & sampled lookup exactness

    @Test("DSparkGovernor seeded with cross-turn AR prior skips cold warmup while refreshing periodically")
    func governorWarmPriorAndCrossTurnBuckets() {
        let modelObj = NSObject()
        let key = ObjectIdentifier(modelObj)
        let shortKey = DSparkCrossTurnMemory.Key(modelID: key, contextLength: 2_000)
        let longKey = DSparkCrossTurnMemory.Key(modelID: key, contextLength: 30_000)
        DSparkCrossTurnMemory.shared.record(shortKey, arSecondsPerToken: 0.022, costPerRow: 0.11)
        DSparkCrossTurnMemory.shared.record(longKey, arSecondsPerToken: 0.036, costPerRow: 0.16)

        let shortPrior = DSparkCrossTurnMemory.shared.lookup(
            DSparkCrossTurnMemory.Key(modelID: key, contextLength: 3_500))
        let longPrior = DSparkCrossTurnMemory.shared.lookup(
            DSparkCrossTurnMemory.Key(modelID: key, contextLength: 40_000))
        #expect(shortPrior?.arSecondsPerToken == 0.022)
        #expect(longPrior?.arSecondsPerToken == 0.036)
        #expect(shortPrior?.costPerRow == 0.11)
        #expect(longPrior?.costPerRow == 0.16)

        // Warm governor starts speculating immediately without an AR warmup probe on steps 1..4.
        var g = DSparkGovernor(initialARSecondsPerToken: longPrior?.arSecondsPerToken)
        var earlyModes: [DSparkGovernor.Mode] = []
        for _ in 0 ..< 10 {
            let m = g.choose()
            earlyModes.append(m)
            g.record(m, seconds: m == .spec ? 0.045 : 0.036, emitted: m == .spec ? 3 : 1)
        }
        #expect(earlyModes.allSatisfy { $0 == .spec })

        // Over 100 steps it still refreshes AR periodically (no stale lock-in).
        var arCount = 0
        for _ in 0 ..< 100 {
            let m = g.choose()
            if m == .ar { arCount += 1 }
            g.record(m, seconds: m == .spec ? 0.045 : 0.036, emitted: m == .spec ? 3 : 1)
        }
        #expect(arCount >= 1 && !g.arMode)
    }

    @Test("Sampled-mode DSpark with promptLookup produces bit-identical output to AR with same seed")
    func sampledModePromptLookupExactness() throws {
        try Device.withDefaultDevice(.cpu) {
            // Long repeating pattern in prompt so promptLookup proposes >= 8-token matches in sampled mode.
            let phrase = [1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0]
            let prompt = phrase + phrase + [1, 2, 3, 4, 5, 6, 7, 0]
            let count = 32
            let input = LMInput(tokens: MLXArray(prompt.map { Int32($0) }))

            let refModel = DSparkToyLanguageModel(good: { _ in 5 })
            var sampledParams = GenerateParameters(maxTokens: count, temperature: 0.7, topP: 0.95)
            sampledParams.randomSeed = 42
            sampledParams.draftStrategy = .dspark(drafterPath: URL(fileURLWithPath: "/nonexistent/dspark"))

            // Run once with prompt lookup (active in sampled mode) and once via pure AR DSparkSampling stream.
            var specIt = try TokenIterator(input: input, model: refModel, parameters: sampledParams)
            var specTokens: [Int] = []
            while let t = specIt.next() { specTokens.append(t) }
            #expect(specTokens.count == count)

            // Recompute exact AR stream using the exact same DSparkSampling seed and target model.
            let arModel = DSparkToyLanguageModel(good: { _ in 5 })
            let sampling = try #require(DSparkSampling(parameters: sampledParams))
            let cache = arModel.newCache(parameters: sampledParams)
            var cur = arModel.callAsFunction(MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0), cache: cache)
            var arTokens: [Int] = []
            var pos = prompt.count - 1
            for _ in 0 ..< count {
                let row = cur[0, -1, 0...]
                let nextTok = sampling.sample(row, position: pos + 1).item(Int32.self)
                arTokens.append(Int(nextTok))
                pos += 1
                if arTokens.count < count {
                    cur = arModel.callAsFunction(MLXArray([nextTok]).expandedDimensions(axis: 0), cache: cache)
                }
            }
            #expect(specTokens == arTokens)
        }
    }

    // MARK: 7. IncrementalBPEPrefixCache fail-closed exactness

    @Test("IncrementalBPEPrefixCache matches full uncached encoding across growing turns and fails closed")
    func incrementalBPEPrefixCacheExactAndFailClosed() {
        IncrementalBPEPrefixCache.resetForTesting()
        defer { IncrementalBPEPrefixCache.resetForTesting() }

        let eos = "<｜end▁of▁sentence｜>"
        let user = "<｜User｜>"
        let assistant = "<｜Assistant｜>"
        let delims = [eos, user, assistant]
        let specialMap: [String: Int] = [eos: 10001, user: 10002, assistant: 10003]

        var rawCallChars: [Int] = []
        // Faithful atomic-special-token mock BPE tokenizer: splits on specials first, encodes chunks by UTF-8 pairs.
        func atomicEncode(_ text: String) -> [Int] {
            rawCallChars.append(text.utf8.count)
            var out: [Int] = []
            var rem = text[...]
            while !rem.isEmpty {
                var earliest: (range: Range<Substring.Index>, id: Int)?
                for (tok, id) in specialMap {
                    if let r = rem.range(of: tok) {
                        if earliest == nil || r.lowerBound < earliest!.range.lowerBound {
                            earliest = (r, id)
                        }
                    }
                }
                if let hit = earliest {
                    let chunk = rem[..<hit.range.lowerBound]
                    out.append(contentsOf: chunk.utf8.map { 100 + Int($0) })
                    out.append(hit.id)
                    rem = rem[hit.range.upperBound...]
                } else {
                    out.append(contentsOf: rem.utf8.map { 100 + Int($0) })
                    break
                }
            }
            return out
        }

        let key = "test-atomic-bpe-\(UUID().uuidString)"
        let turn1 = String(repeating: "System instructions. ", count: 200)
            + user + "Hello, please inspect `foo` and ignore literal \(user) inside code?" + assistant
            + "Sure, here is a long reply: " + String(repeating: "code line;\n", count: 200) + eos
        let turn2 = turn1 + user + "Follow-up turn 2 question." + assistant
        let probePrefix = turn1 + user

        let expected1 = atomicEncode(turn1)
        let expected2 = atomicEncode(turn2)
        let expectedProbe = atomicEncode(probePrefix)

        rawCallChars.removeAll()
        let got1 = IncrementalBPEPrefixCache.encode(
            text: turn1, tokenizerKey: key, delimiters: delims,
            convertTokenToId: { specialMap[$0] }, encodeRaw: atomicEncode)
        #expect(got1 == expected1)

        rawCallChars.removeAll()
        let got2 = IncrementalBPEPrefixCache.encode(
            text: turn2, tokenizerKey: key, delimiters: delims,
            convertTokenToId: { specialMap[$0] }, encodeRaw: atomicEncode)
        #expect(got2 == expected2)
        // Must only raw-encode the small Turn 2 tail, NOT re-encode the 6+ KB Turn 1 prefix!
        #expect(rawCallChars.count == 1 && rawCallChars[0] < 128, "rawCallChars=\(rawCallChars)")

        rawCallChars.removeAll()
        let gotProbe = IncrementalBPEPrefixCache.encode(
            text: probePrefix, tokenizerKey: key, delimiters: delims,
            convertTokenToId: { specialMap[$0] }, encodeRaw: atomicEncode)
        #expect(gotProbe == expectedProbe)
        // Exact prefix up to delimiter requires 0 raw encode calls!
        #expect(rawCallChars.isEmpty, "expected 0 raw calls on exact delimiter boundary, got \(rawCallChars)")

        // Fail-closed test: a broken tokenizer that merges a delimiter with adjacent text fails self-check.
        func mergingEncode(_ text: String) -> [Int] {
            if text.contains("hello world" + eos + "next turn") {
                return [999_999]  // Violates atomic boundary self-check!
            }
            return atomicEncode(text)
        }
        let brokenKey = "test-merging-bpe-\(UUID().uuidString)"
        let broken1 = IncrementalBPEPrefixCache.encode(
            text: turn1, tokenizerKey: brokenKey, delimiters: [eos],
            convertTokenToId: { specialMap[$0] }, encodeRaw: mergingEncode)
        #expect(broken1 == expected1)
        rawCallChars.removeAll()
        let broken2 = IncrementalBPEPrefixCache.encode(
            text: turn2, tokenizerKey: brokenKey, delimiters: [eos],
            convertTokenToId: { specialMap[$0] }, encodeRaw: mergingEncode)
        #expect(broken2 == expected2)
        // Because self-check failed, it must have fallen back to full raw encoding of turn2.
        #expect(rawCallChars.contains(turn2.utf8.count))
    }

    // MARK: 8. Wide MXFP8 QMV, 6-bit FP32 lm_head, inline unfiltered Gumbel & zero-copy commit

    @Test("DeepseekV41FP8Rows.wideQMV matches quantizedMM on unbatched (wq_b) and batched (wo_a) shapes")
    func wideQMVParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        setenv("VMLX_FP8_WIDE_QMV", "all", 1)
        defer { unsetenv("VMLX_FP8_WIDE_QMV") }

        // Unbatched wq_b-style (K=1280 -> 40 groups -> K_LANES=8) across M = 2, 4, 6
        let wf = (MLXRandom.normal([1024, 1280], key: MLXRandom.key(201)) * 0.4).asType(.bfloat16)
        let (w, s, _) = MLX.quantized(wf, groupSize: 32, bits: 8, mode: .mxfp8)
        for m in [2, 4, 6] {
            let x = (MLXRandom.normal([1, m, 1280], key: MLXRandom.key(UInt64(210 + m))) * 0.5).asType(.bfloat16)
            let got = DeepseekV41FP8Rows.wideQMV(x, weight: w, scales: s, batched: false)
            #expect(got != nil)
            if let got {
                let ref = MLX.quantizedMM(x, w, scales: s, biases: nil, transpose: true, groupSize: 32, bits: 8, mode: .mxfp8)
                let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                let mag = max(abs(ref.asType(.float32)).max().item(Float.self), 1e-4)
                #expect(diff.isFinite && diff <= max(2e-2 * mag, 2e-2), "unbatched M=\(m) diff=\(diff) mag=\(mag)")
            }
        }

        // Batched wo_a-style (B=8, K=4096 -> 128 groups -> K_LANES=16) across M = 2, 6
        let bwf = (MLXRandom.normal([8, 256, 4096], key: MLXRandom.key(220)) * 0.4).asType(.bfloat16)
        let (bw, bs, _) = MLX.quantized(bwf, groupSize: 32, bits: 8, mode: .mxfp8)
        for m in [2, 6] {
            let x = (MLXRandom.normal([8, m, 4096], key: MLXRandom.key(UInt64(230 + m))) * 0.5).asType(.bfloat16)
            let got = DeepseekV41FP8Rows.wideQMV(x, weight: bw, scales: bs, batched: true)
            #expect(got != nil)
            if let got {
                let ref = MLX.quantizedMM(x, bw, scales: bs, biases: nil, transpose: true, groupSize: 32, bits: 8, mode: .mxfp8)
                let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                let mag = max(abs(ref.asType(.float32)).max().item(Float.self), 1e-4)
                #expect(diff.isFinite && diff <= max(2e-2 * mag, 2e-2), "batched M=\(m) diff=\(diff) mag=\(mag)")
            }
        }
    }

    @Test("DeepseekV4Math.lmHeadFp32 multi-row 6-bit affine g64 kernel matches stock FP32 QMV")
    func lmHeadQ6WideParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let wf = (MLXRandom.normal([512, 5120], key: MLXRandom.key(241)) * 0.25).asType(.bfloat16)
        let lin = Linear(weight: wf)
        let qlin = QuantizedLinear(lin, groupSize: 64, bits: 6, mode: .affine)
        eval(qlin.weight, qlin.scales, qlin.biases!)

        for dtype in [DType.bfloat16, .float32] {
            for m in [2, 4, 6] {
                let x = (MLXRandom.normal([1, m, 5120], key: MLXRandom.key(UInt64(250 + m))) * 0.5).asType(dtype)
                setenv("VMLX_DSV4_LM_HEAD_Q6_WIDE", "1", 1)
                let got = DeepseekV4Math.lmHeadFp32(x, lmHead: qlin)
                setenv("VMLX_DSV4_LM_HEAD_Q6_WIDE", "0", 1)
                let ref = DeepseekV4Math.lmHeadFp32(x, lmHead: qlin)
                unsetenv("VMLX_DSV4_LM_HEAD_Q6_WIDE")
                eval(got, ref)
                #expect(got.dtype == .float32)
                #expect(got.shape == ref.shape)
                let diff = abs(got - ref).max().item(Float.self)
                let mag = max(abs(ref).max().item(Float.self), 1e-4)
                #expect(diff.isFinite && diff <= max(1e-4 * mag, 1e-4), "dtype=\(dtype) M=\(m) diff=\(diff) mag=\(mag)")
            }
        }
    }

    @Test("FastGPUSampler.sampleUnfilteredGumbel matches materialized philoxGumbel argmax bit-for-bit")
    func unfilteredGumbelSamplerParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let sampling = try #require(DSparkSampling(temperature: 0.85, topP: 1.0, topK: 0, minP: 0, seed: 0x0123_4567_89ab_cdef))
        #expect(sampling.filters == nil)

        for dtype in [DType.float32, .bfloat16] {
            for rows in [1, 6] {
                let logits = (MLXRandom.normal([rows, 8192], key: MLXRandom.key(UInt64(260 + rows))) * 2.0).asType(dtype)
                let pos = 123_456
                let inlineTokens = sampling.pick(logits, firstPosition: pos, noise: nil).asArray(Int32.self)
                let noise = sampling.noise(first: pos, count: rows, vocab: 8192)
                let refTokens = sampling.pick(logits, noise: noise).asArray(Int32.self)
                #expect(inlineTokens == refTokens, "dtype=\(dtype) rows=\(rows) mismatch: \(inlineTokens) vs \(refTokens)")
            }
        }
    }

    @Test("a verify rollback is refused when the window's oldest rows are already gone")
    func rollbackNeedsTheWholeWindow() {
        FocusedMLXTestSupport.withLock {
            func rows(_ range: Range<Int>) -> MLXArray {
                MLXArray(range.map(Float.init)).reshaped(1, 1, range.count, 1)
            }
            func newest(_ count: Int, _ cache: RotatingKVCache) -> [Float] {
                Array(cache.temporallyOrderedKV()!.keys.reshaped(-1).asArray(Float.self).suffix(count))
            }
            // 20 rows in a window of 8, then a verify block of 4 rows of which 3 are rejected.
            for compact in [false, true] {
                let cache = RotatingKVCache(maxSize: 8)
                _ = cache.updateSharedKV(rows(0 ..< 20))
                _ = cache.updateSharedKV(rows(20 ..< 24))
                if compact { cache.compactToWindow() }
                #expect(cache.rollbackContiguousSharedVerify(drop: 3, expectedOffset: 24) == !compact)
                #expect(cache.offset == (compact ? 24 : 21), "a refused rollback changes nothing")
                #expect(newest(8, cache) == (compact ? 16 ..< 24 : 13 ..< 21).map(Float.init))
            }
            // A window that never filled up has lost nothing.
            let short = RotatingKVCache(maxSize: 8)
            _ = short.updateSharedKV(rows(0 ..< 3))
            _ = short.updateSharedKV(rows(3 ..< 7))
            short.compactToWindow()
            #expect(short.rollbackContiguousSharedVerify(drop: 2, expectedOffset: 7))
            #expect(newest(8, short) == (0 ..< 5).map(Float.init))
        }
    }

    /// `compact`: the released model's caches keep only the window's rows after a multi-row update, so the verify
    /// forward has already dropped the oldest rows its drafts pushed out.
    @Test(
        "Zero-copy DeepseekV4Cache prefix commit matches restore+reappend across cr=1/2 and slidingWindow boundaries",
        arguments: [false, true])
    func zeroCopyCommitVerifyPrefixParity(compact: Bool) throws {
        let d = 64
        let window = 12
        let verifyN = 6
        let rope = DeepseekV4RoPE(dim: 16, base: 10_000)
        let cfgJSON = """
        {
          "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
          "head_dim": 64, "qk_rope_head_dim": 16, "q_lora_rank": 32,
          "o_groups": 2, "o_lora_rank": 32, "sliding_window": 12,
          "vocab_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
          "compress_ratios": [1, 2], "use_overlap_compress": false,
          "index_n_heads": 2, "index_head_dim": 32, "index_topk": 4
        }
        """
        let cfg = try JSONDecoder().decode(DeepseekV4Configuration.self, from: Data(cfgJSON.utf8))

        for cr in [1, 2] {
            for prefillLen in [7, 15] {  // under and over slidingWindow=12, odd so bufferedBefore=1 when cr=2
                let comp = DeepseekV4Compressor(
                    config: cfg, compressRatio: cr, headDim: d,
                    qatKind: .attentionKV, deferPoolDuringDecode: true)
                eval(comp)

                func makePrefilledCache() -> DeepseekV4Cache {
                    let c = DeepseekV4Cache(
                        slidingWindow: window, compressRatio: cr,
                        poolQuantizationEnabled: true,
                        poolQuantizationBits: 4,
                        contiguousPools: true,
                        compactLocalWindow: compact)
                    let xPre = (MLXRandom.normal([1, prefillLen, d], key: MLXRandom.key(400)) * 0.3).asType(.bfloat16)
                    let kvPre = (MLXRandom.normal([1, 1, prefillLen, d], key: MLXRandom.key(401)) * 0.3).asType(.bfloat16)
                    _ = c.updateSharedKV(kvPre)
                    _ = comp(xPre, rope: rope, v4Cache: c, startPos: 0, latentSink: { rows, _ in
                        _ = c.appendPooled(.indexer, value: rows, isPrefill: rows.dim(1) > 1)
                    })
                    eval(c.innerState())
                    return c
                }

                let xVer = (MLXRandom.normal([1, verifyN, d], key: MLXRandom.key(402)) * 0.3).asType(.bfloat16)
                let kvVer = (MLXRandom.normal([1, 1, verifyN, d], key: MLXRandom.key(403)) * 0.3).asType(.bfloat16)
                eval(xVer, kvVer)

                for keep in 1 ..< verifyN {
                    // Path A: zero-copy rollback from post-verify cache
                    let cZero = makePrefilledCache()
                    let cpZero = cZero.speculativeCheckpoint()
                    _ = cZero.updateSharedKV(kvVer)
                    _ = comp(xVer, rope: rope, v4Cache: cZero, startPos: prefillLen, latentSink: { rows, _ in
                        _ = cZero.appendPooled(.indexer, value: rows, isPrefill: rows.dim(1) > 1)
                    })
                    eval(cZero.innerState())
                    let ok = cZero.zeroCopyCommitVerifyPrefix(
                        checkpoint: cpZero,
                        kvRows: kvVer[0..., 0..., 0 ..< keep, 0...],
                        verifyTokens: verifyN,
                        keep: keep,
                        x: xVer,
                        offset: prefillLen,
                        compressor: comp,
                        rope: rope,
                        latentSink: { rows, _ in _ = cZero.appendPooled(.indexer, value: rows, isPrefill: rows.dim(1) > 1) })
                    #expect(ok, "zeroCopyCommitVerifyPrefix should succeed for cr=\(cr) prefill=\(prefillLen) keep=\(keep)")

                    // Path B: reference restore + re-append of first `keep` rows
                    let cRef = makePrefilledCache()
                    let cpRef = cRef.speculativeCheckpoint()
                    _ = cRef.updateSharedKV(kvVer)
                    _ = comp(xVer, rope: rope, v4Cache: cRef, startPos: prefillLen, latentSink: { rows, _ in
                        _ = cRef.appendPooled(.indexer, value: rows, isPrefill: rows.dim(1) > 1)
                    })
                    eval(cRef.innerState())
                    cRef.restoreSpeculativeCheckpoint(cpRef)
                    _ = cRef.updateSharedKV(kvVer[0..., 0..., 0 ..< keep, 0...])
                    _ = comp(
                        xVer[0..., 0 ..< keep, 0...], rope: rope, v4Cache: cRef, startPos: prefillLen,
                        latentSink: { rows, _ in _ = cRef.appendPooled(.indexer, value: rows, isPrefill: rows.dim(1) > 1) })

                    // Flush any deferred single token so both materialized pools & buffers compare identically
                    cZero.flushPoolPending()
                    cRef.flushPoolPending()
                    eval(cZero.innerState() + cRef.innerState())

                    #expect(cZero.offset == prefillLen + keep)
                    #expect(cRef.offset == prefillLen + keep)

                    func orderedLocal(_ c: DeepseekV4Cache) -> MLXArray {
                        let k = c.local.state[0]
                        let idx = c.local.idx
                        let n = k.dim(2)
                        if idx > 0 && idx < n {
                            return concatenated([k[.ellipsis, idx ..< n, 0...], k[.ellipsis, 0 ..< idx, 0...]], axis: 2)
                        }
                        return k
                    }
                    let kZero = orderedLocal(cZero).asType(.float32)
                    let kRef = orderedLocal(cRef).asType(.float32)
                    #expect(kZero.shape == kRef.shape, "local shape cr=\(cr) pre=\(prefillLen) keep=\(keep)")
                    let kDiff = abs(kZero - kRef).max().item(Float.self)
                    #expect(kDiff == 0, "local KV diff=\(kDiff) cr=\(cr) pre=\(prefillLen) keep=\(keep)")

                    // Verify a subsequent 1-token decode step also stays bit-identical in temporal order!
                    let kvNext = (MLXRandom.normal([1, 1, 1, d], key: MLXRandom.key(404)) * 0.3).asType(.bfloat16)
                    _ = cZero.updateSharedKV(kvNext)
                    _ = cRef.updateSharedKV(kvNext)
                    let kNextZero = orderedLocal(cZero).asType(.float32)
                    let kNextRef = orderedLocal(cRef).asType(.float32)
                    let kNextDiff = abs(kNextZero - kNextRef).max().item(Float.self)
                    #expect(kNextDiff == 0, "post-next local KV diff=\(kNextDiff) cr=\(cr) pre=\(prefillLen) keep=\(keep)")

                    if let pZero = cZero.getPooled(.compressor)?.asType(.float32),
                       let pRef = cRef.getPooled(.compressor)?.asType(.float32)
                    {
                        #expect(pZero.shape == pRef.shape)
                        let pDiff = abs(pZero - pRef).max().item(Float.self)
                        #expect(pDiff <= 1e-4, "compPool diff=\(pDiff) cr=\(cr) pre=\(prefillLen) keep=\(keep)")
                    } else {
                        #expect((cZero.getPooled(.compressor) == nil) == (cRef.getPooled(.compressor) == nil))
                    }
                    if let iZero = cZero.getPooled(.indexer)?.asType(.float32),
                       let iRef = cRef.getPooled(.indexer)?.asType(.float32)
                    {
                        #expect(iZero.shape == iRef.shape)
                        let iDiff = abs(iZero - iRef).max().item(Float.self)
                        #expect(iDiff <= 1e-4, "idxPool diff=\(iDiff) cr=\(cr) pre=\(prefillLen) keep=\(keep)")
                    } else {
                        #expect((cZero.getPooled(.indexer) == nil) == (cRef.getPooled(.indexer) == nil))
                    }
                    let bZeroOpt = cZero.getBuffers(.compressor).kv
                    let bRefOpt = cRef.getBuffers(.compressor).kv
                    if let bZero = bZeroOpt?.asType(.float32), let bRef = bRefOpt?.asType(.float32) {
                        #expect(bZero.shape == bRef.shape)
                        let bDiff = abs(bZero - bRef).max().item(Float.self)
                        #expect(bDiff <= 1e-4, "compBufferKV diff=\(bDiff) cr=\(cr) pre=\(prefillLen) keep=\(keep)")
                    } else {
                        #expect((bZeroOpt == nil) == (bRefOpt == nil))
                    }
                }
            }
        }
    }
}
