// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Qwen4 megakernel, sparse-QSA tree, penalties, and SSD cache parity", .serialized)
struct Qwen4MegaKernelAndTreeTests {

    @Test("DFlash2Kernels.applyPenalties matches RepetitionContext + PresencePenaltyContext on branching trees")
    func penaltyKernelMatchesReferenceOnTree() async throws {
        try await MLXMetalTestLock.withLock {
            let vocab = 512
            let prompt: [Int] = [3, 7, 11, 15, 19]
            let committedGen: [Int] = [23, 27, 31]  // lastToken == 31
            let repCap = 6
            let repPenalty: Float = 1.25
            let presPenalty: Float = 1.5

            // Branching tree of 6 nodes rooted at lastToken (31):
            //   0 (31) -> 1 (40) -> 3 (44) -> 5 (48)
            //          -> 2 (50) -> 4 (54)
            let tokens = [31, 40, 50, 44, 54, 48]
            let parents = [-1, 0, 0, 1, 2, 3]
            let plan = DFlash2TreePlan(tokens: tokens, parents: parents)

            let rawLogits = MLXRandom.normal([1, plan.rows, vocab]).asType(.bfloat16)
            var presMaskHost = [UInt8](repeating: 0, count: vocab)
            for t in committedGen { presMaskHost[t] = 1 }
            let presMask = MLXArray(presMaskHost)
            let repHistory = (prompt + committedGen).suffix(repCap).map(Int32.init)

            let got = DFlash2Kernels.applyPenalties(
                logits: rawLogits,
                presenceMask: presMask,
                repWindow: repHistory,
                repWindowCapacity: repCap,
                blockTokens: MLXArray(tokens.map(Int32.init)),
                parents: parents,
                presencePenalty: presPenalty,
                repetitionPenalty: repPenalty)
            MLX.eval(got)

            for r in 0 ..< plan.rows {
                var repCtx = RepetitionContext(
                    repetitionPenalty: repPenalty, repetitionContextSize: repCap)
                var presCtx = PresencePenaltyContext(
                    presencePenalty: presPenalty, presenceContextSize: nil)
                repCtx.prompt(MLXArray(prompt.map(Int32.init)))
                presCtx.prompt(MLXArray(prompt.map(Int32.init)))
                for t in committedGen {
                    let arr = MLXArray([Int32(t)])
                    repCtx.didSample(token: arr)
                    presCtx.didSample(token: arr)
                }
                for ancestor in plan.paths[r].dropFirst() {
                    let arr = MLXArray([Int32(plan.tokens[ancestor])])
                    repCtx.didSample(token: arr)
                    presCtx.didSample(token: arr)
                }
                let refRow = presCtx.process(
                    logits: repCtx.process(logits: rawLogits[0, r].reshaped(1, vocab)))
                let gotRow = got[0, r].reshaped(1, vocab)
                let diff = abs(gotRow - refRow.asType(.float32)).max().item(Float.self)
                #expect(diff < 1e-4, "row \(r) maxDiff=\(diff)")
            }
        }
    }

    @Test("MultiRowDecodeAttention.attendSparseQSA matches masked SDPA on >2048 ratio=4 branching trees")
    func sparseQSAMultiRowAttentionMatchesReference() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let hq = 16
            let hkv = 2
            let d = 256
            let ratio = 4
            let past = 4186  // 1046 committed blocks + 2 committed tail tokens
            let committedBlocks = past / ratio
            let tailStart = committedBlocks * ratio
            let w = 16
            let n = past + w
            let tailLen = n - tailStart
            let scale = pow(Float(d), -0.5)

            let parents = [-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
            let plan = DFlash2TreePlan(tokens: Array(0 ..< w), parents: parents)

            let q = (MLXRandom.normal([1, hq, w, d]) * 0.2).asType(.bfloat16)
            let k = (MLXRandom.normal([1, hkv, n, d]) * 0.2).asType(.bfloat16)
            let v = (MLXRandom.normal([1, hkv, n, d]) * 0.2).asType(.bfloat16)

            // Build deterministic sparse block selection (512 blocks per row, partial overlap,
            // plus partial committed-tail visibility simulating boundary crossing).
            var blockVisHost = [UInt32](repeating: 0, count: committedBlocks)
            var tailVisHost = [UInt32](repeating: 0, count: tailLen)
            var refMaskHost = [Bool](repeating: false, count: w * n)
            for r in 0 ..< w {
                var selected = Set<Int>()
                for j in 0 ..< 120 { selected.insert((r * 7 + j * 5) % committedBlocks) }
                for b in selected {
                    blockVisHost[b] |= (UInt32(1) << UInt32(r))
                    for off in 0 ..< ratio { refMaskHost[r * n + b * ratio + off] = true }
                }
                for t in tailStart ..< past {
                    // Simulate every other row dropping the newly completed boundary block.
                    if r % 2 == 0 {
                        tailVisHost[t - tailStart] |= (UInt32(1) << UInt32(r))
                        refMaskHost[r * n + t] = true
                    }
                }
                for a in plan.paths[r] {
                    tailVisHost[past + a - tailStart] |= (UInt32(1) << UInt32(r))
                    refMaskHost[r * n + past + a] = true
                }
            }

            var activeBlocksHost: [Int32] = []
            var activeVisHost: [UInt32] = []
            for b in 0 ..< committedBlocks where blockVisHost[b] != 0 {
                activeBlocksHost.append(Int32(b))
                activeVisHost.append(blockVisHost[b])
            }
            let activeCount = MLXArray([Int32(activeBlocksHost.count)])
            let refMask = MLXArray(refMaskHost).reshaped(1, 1, w, n)

            let fast = MultiRowDecodeAttention.attendSparseQSA(
                queries: q, keys: k, values: v, scale: scale,
                activeBlocks: MLXArray(activeBlocksHost),
                activeVis: MLXArray(activeVisHost),
                tailVis: MLXArray(tailVisHost),
                activeCount: activeCount,
                tailStart: tailStart, compressRatio: ratio, tailLen: tailLen)
            let ref = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: .array(refMask))
            MLX.eval(fast, ref)

            let maxDiff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(maxDiff < 0.02, "sparse QSA multi-row maxDiff=\(maxDiff)")
        }
    }

    @Test("QSAKVCache.compactTreeWindow compacts KV and indexerKeys and rewinds derived blocks")
    func qsaCompactTreeWindow() async throws {
        try await MLXMetalTestLock.withLock {
            let cache = QSAKVCache()
            let prefix = 8
            let window = 6
            let d = 16
            let idxD = 8

            let pIdx = MLXArray(Array(0 ..< (prefix * idxD)).map(Float.init))
                .reshaped(1, prefix, idxD).asType(.bfloat16)
            let pK = MLXArray(Array(0 ..< (prefix * d)).map(Float.init))
                .reshaped(1, 1, prefix, d).asType(.bfloat16)
            let pV = pK * 2
            _ = cache.updateIndexerKeys(pIdx)
            _ = cache.update(keys: pK, values: pV)

            let wIdx = MLXArray(Array(100 ..< (100 + window * idxD)).map(Float.init))
                .reshaped(1, window, idxD).asType(.bfloat16)
            let wK = MLXArray(Array(1000 ..< (1000 + window * d)).map(Float.init))
                .reshaped(1, 1, window, d).asType(.bfloat16)
            let wV = wK * 2
            _ = cache.updateIndexerKeys(wIdx)
            _ = cache.update(keys: wK, values: wV)

            let keptRows = [0, 2, 5]
            let ok = cache.compactTreeWindow(window: window, keptRows: keptRows)
            #expect(ok)
            #expect(cache.offset == prefix + keptRows.count)

            let state = cache.state
            #expect(state.count == 3)
            #expect(state[0].dim(2) == prefix + keptRows.count)
            #expect(state[2].dim(1) == prefix + keptRows.count)

            let expectedIdx = concatenated(
                [pIdx, take(wIdx, MLXArray(keptRows.map(Int32.init)), axis: 1)], axis: 1)
            let idxDiff = abs(state[2].asType(.float32) - expectedIdx.asType(.float32))
                .max().item(Float.self)
            #expect(idxDiff == 0)
        }
    }

    @Test("DFlash2Kernels Q4 Markov greedy and sampled selectors match dequantized BF16 reference")
    func markovSelectQ4Parity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let vocab = 128
            let rank = 256
            let p = 5
            let topK = 16

            let predEmb = Embedding(embeddingCount: vocab, dimensions: rank)
            let succEmb = Embedding(embeddingCount: vocab, dimensions: rank)
            let qPred = QuantizedEmbedding(predEmb, groupSize: 64, bits: 4)
            let qSucc = QuantizedEmbedding(succEmb, groupSize: 64, bits: 4)
            let predBF16 = dequantized(
                qPred.weight, scales: qPred.scales, biases: qPred.biases, groupSize: 64, bits: 4
            ).asType(.bfloat16)
            let succBF16 = dequantized(
                qSucc.weight, scales: qSucc.scales, biases: qSucc.biases, groupSize: 64, bits: 4
            ).asType(.bfloat16)

            let unary = (MLXRandom.normal([1, p, topK]) * 2.0).asType(.float32)
            let candidates = MLXArray(
                (0 ..< (p * topK)).map { Int32(($0 * 7 + 3) % vocab) }
            ).reshaped(1, p, topK)
            let hProj = (MLXRandom.normal([1, p, rank]) * 0.25).asType(.bfloat16)
            let anchor = MLXArray([Int32(5)])
            let uniforms = MLXArray([Float(0.15), 0.72, 0.41, 0.88, 0.05])

            let q4Greedy = try #require(DFlash2Kernels.markovSelectGreedyQ4(
                unary: unary, candidates: candidates, hiddenProj: hProj,
                predWeight: qPred.weight, predScales: qPred.scales, predBiases: qPred.biases!,
                succWeight: qSucc.weight, succScales: qSucc.scales, succBiases: qSucc.biases!,
                anchorIds: anchor, cap: 0))
            let bf16Greedy = try #require(DFlash2Kernels.markovSelectGreedy(
                unary: unary, candidates: candidates, hiddenProj: hProj,
                predWeight: predBF16, succWeight: succBF16, anchorIds: anchor, cap: 0))
            MLX.eval(q4Greedy, bf16Greedy)
            #expect(q4Greedy.asArray(Int32.self) == bf16Greedy.asArray(Int32.self))

            let q4Sampled = try #require(DFlash2Kernels.markovSelectSampledQ4(
                unary: unary, candidates: candidates, hiddenProj: hProj,
                predWeight: qPred.weight, predScales: qPred.scales, predBiases: qPred.biases!,
                succWeight: qSucc.weight, succScales: qSucc.scales, succBiases: qSucc.biases!,
                anchorIds: anchor, uniforms: uniforms, temperature: 0.9, cap: 0))
            let bf16Sampled = try #require(DFlash2Kernels.markovSelectSampled(
                unary: unary, candidates: candidates, hiddenProj: hProj,
                predWeight: predBF16, succWeight: succBF16,
                anchorIds: anchor, uniforms: uniforms, temperature: 0.9, cap: 0))
            MLX.eval(q4Sampled.tokens, q4Sampled.probabilities, bf16Sampled.tokens, bf16Sampled.probabilities)
            #expect(q4Sampled.tokens.asArray(Int32.self) == bf16Sampled.tokens.asArray(Int32.self))
            let probDiff = abs(q4Sampled.probabilities - bf16Sampled.probabilities).max().item(Float.self)
            #expect(probDiff < 1e-4, "Q4 sampled probDiff=\(probDiff)")
        }
    }

    @Test("LaneQMM sharedXSum, fusedDual, and fusedGateUpSwiGLU match QuantizedLinear reference")
    func laneQMMFusionsParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard LaneQMM.available() else { return }
            let inFeatures = 256
            let outA = 128
            let outB = 128
            let m = 8

            let linA = Linear(inFeatures, outA, bias: false)
            let linB = Linear(inFeatures, outB, bias: false)
            let qA = QuantizedLinear(linA, groupSize: 64, bits: 8)
            let qB = QuantizedLinear(linB, groupSize: 64, bits: 8)
            let sbtA = LaneQMM.packScales(qA.scales, qA.biases!)
            let sbtB = LaneQMM.packScales(qB.scales, qB.biases!)
            let lA = LaneQuantizedLinear(
                weight: qA.weight, bias: qA.bias, scales: qA.scales, biases: qA.biases!,
                groupSize: 64, bits: 8, sbt: sbtA, tiled: false, untiledMinRows: 4)
            let lB = LaneQuantizedLinear(
                weight: qB.weight, bias: qB.bias, scales: qB.scales, biases: qB.biases!,
                groupSize: 64, bits: 8, sbt: sbtB, tiled: false, untiledMinRows: 4)

            let x = (MLXRandom.normal([1, m, inFeatures]) * 0.25).asType(.bfloat16)
            let refA = qA(x)
            let refB = qB(x)
            let refSwiGLU = silu(refA) * refB

            let shared = try #require(LaneQMM.computeSharedXSum(x, group: 64))
            let gotA = try #require(lA.callWithSharedXSum(shared))
            let gotB = try #require(lB.callWithSharedXSum(shared))
            let (dualA, dualB) = try #require(LaneQMM.fusedDual(x, first: lA, second: lB))
            let gotSwiGLU = try #require(LaneQMM.fusedGateUpSwiGLU(x, gate: lA, up: lB))
            MLX.eval(refA, refB, refSwiGLU, gotA, gotB, dualA, dualB, gotSwiGLU)

            #expect(abs(gotA.asType(.float32) - refA.asType(.float32)).max().item(Float.self) < 0.05)
            #expect(abs(gotB.asType(.float32) - refB.asType(.float32)).max().item(Float.self) < 0.05)
            #expect(abs(dualA.asType(.float32) - refA.asType(.float32)).max().item(Float.self) < 0.05)
            #expect(abs(dualB.asType(.float32) - refB.asType(.float32)).max().item(Float.self) < 0.05)
            #expect(abs(gotSwiGLU.asType(.float32) - refSwiGLU.asType(.float32)).max().item(Float.self) < 0.05)
        }
    }

    @Test("Single-pass V2 disk restore isolates MambaCache handles and pre-populates PLE host history")
    func v2RestoreIsolatesMambaHandlesAndPopulatesPLEHostHistory() async throws {
        try await MLXMetalTestLock.withLock {
            let mambaSrc = MambaCache(slots: 6, persistentSlotCount: 4)
            mambaSrc[0] = MLXArray.ones([1, 3, 16], dtype: .bfloat16)
            mambaSrc[1] = MLXArray.ones([1, 2, 8, 8], dtype: .float32) * 3.0
            mambaSrc[2] = MLXArray([Int32(42), Int32(99)]).reshaped(1, 2)
            mambaSrc[3] = MLXArray.ones([1, 9, 16], dtype: .bfloat16)
            mambaSrc.offset = 12

            let qsaSrc = QSAKVCache()
            _ = qsaSrc.updateIndexerKeys(MLXArray.ones([1, 12, 8], dtype: .bfloat16))
            _ = qsaSrc.update(
                keys: MLXArray.ones([1, 2, 12, 16], dtype: .bfloat16),
                values: MLXArray.ones([1, 2, 12, 16], dtype: .bfloat16))

            let serialized = TQDiskSerializer.serialize(cache: [mambaSrc, qsaSrc])
            MLX.eval(Array(serialized.values))

            let mambaDst = MambaCache(slots: 6, persistentSlotCount: 4)
            let qsaDst = QSAKVCache()
            var target: [any KVCache] = [mambaDst, qsaDst]
            let restored = restoreFromDiskArrays(
                serialized, into: &target, requirePromptBoundary: true)
            #expect(restored == 12)
            #expect(mambaDst.offset == 12)
            #expect(qsaDst.offset == 12)
            #expect(mambaDst.pleHostHistory == [42, 99])

            // Mutating restored MambaCache slot must NOT alias or mutate serialized source tensors.
            let originalBefore = serialized.values.map { $0.asData(access: .copy).data }
            mambaDst[1] = MLXArray.zeros([1, 2, 8, 8], dtype: .float32)
            MLX.eval(mambaDst[1]!)
            let originalAfter = serialized.values.map { $0.asData(access: .copy).data }
            #expect(originalBefore == originalAfter)
        }
    }

    @Test("DFlash2WidthChooser tracks counterfactual tree tokens across narrower widths")
    func treeWidthChooserCounterfactualEvidence() {
        let costs = DFlash2WidthCostTable()
        costs.markWarm([1, 8, 12, 16])
        costs.observe(width: 1, seconds: 0.015)
        costs.observe(width: 8, seconds: 0.022)
        costs.observe(width: 12, seconds: 0.0225)
        costs.observe(width: 16, seconds: 0.023)

        var chooser = DFlash2WidthChooser(widths: [1, 8, 12, 16], costs: costs)
        // Accepted path uses rows [0, 1, 3, 9, 13] -> 5 tokens at w=16, 4 at w=12, 3 at w=8.
        chooser.observe(
            verifyWidth: 16, tokens: 5, seconds: 0.023, treeKeptRows: [0, 1, 3, 9, 13])
        #expect(abs(chooser.expectedTokens(16) - 5.0) < 1e-6)
        #expect(abs(chooser.expectedTokens(12) - 4.0) < 1e-6)
        #expect(abs(chooser.expectedTokens(8) - 3.0) < 1e-6)
        #expect(chooser.width == 16)
    }

    @Test("Wave 4: 6-bit LaneQMM fusions and Metal3LaneQMM (4/6/8-bit, 0 MiB SBt) match QuantizedLinear")
    func wave4SixBitLaneAndMetal3Parity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let inFeatures = 256
            let outA = 128
            let outB = 128
            for bits in [4, 6, 8] {
                let linA = Linear(inFeatures, outA, bias: false)
                let linB = Linear(inFeatures, outB, bias: false)
                let qA0 = QuantizedLinear(linA, groupSize: 64, bits: bits)
                let qB0 = QuantizedLinear(linB, groupSize: 64, bits: bits)
                // Mirror Qwen4 JANGHT F16 affine metadata
                let qA = QuantizedLinear(
                    weight: qA0.weight, bias: nil,
                    scales: qA0.scales.asType(.float16), biases: qA0.biases!.asType(.float16),
                    groupSize: 64, bits: bits, mode: .affine)
                let qB = QuantizedLinear(
                    weight: qB0.weight, bias: nil,
                    scales: qB0.scales.asType(.float16), biases: qB0.biases!.asType(.float16),
                    groupSize: 64, bits: bits, mode: .affine)

                for m in [2, 8, 16] {
                    let x = (MLXRandom.normal([1, m, inFeatures]) * 0.25).asType(.bfloat16)
                    let refA = qA(x).asType(.float32)
                    let refB = qB(x).asType(.float32)
                    let refSwiGLU = (silu(refA) * refB)

                    // Direct Metal3LaneQMM parity (works on both M1-M4 and M5!)
                    let m3A = try #require(Metal3LaneQMM.matmul(
                        x, weight: qA.weight, scales: qA.scales, biases: qA.biases!,
                        bits: bits, groupSize: 64))
                    let (m3DualA, m3DualB) = try #require(Metal3LaneQMM.fusedDual(x, first: qA, second: qB))
                    let m3SwiGLU = try #require(Metal3LaneQMM.fusedGateUpSwiGLU(x, gate: qA, up: qB))
                    MLX.eval(refA, refB, refSwiGLU, m3A, m3DualA, m3DualB, m3SwiGLU)

                    let diffA = abs(m3A.asType(.float32) - refA).max().item(Float.self)
                    let diffDA = abs(m3DualA.asType(.float32) - refA).max().item(Float.self)
                    let diffDB = abs(m3DualB.asType(.float32) - refB).max().item(Float.self)
                    let diffSG = abs(m3SwiGLU.asType(.float32) - refSwiGLU).max().item(Float.self)
                    #expect(diffA < 0.06, "Metal3 bits=\(bits) m=\(m) matmul diff=\(diffA)")
                    #expect(diffDA < 0.06, "Metal3 bits=\(bits) m=\(m) dualA diff=\(diffDA)")
                    #expect(diffDB < 0.06, "Metal3 bits=\(bits) m=\(m) dualB diff=\(diffDB)")
                    #expect(diffSG < 0.08, "Metal3 bits=\(bits) m=\(m) swiglu diff=\(diffSG)")

                    // NAX 6-bit LaneQMM fusions when available
                    if bits == 6 && m >= 4 && LaneQMM.available() {
                        let sbtA = LaneQMM.packScales(qA.scales, qA.biases!)
                        let sbtB = LaneQMM.packScales(qB.scales, qB.biases!)
                        let lA = LaneQuantizedLinear(
                            weight: qA.weight, bias: nil, scales: qA.scales, biases: qA.biases!,
                            groupSize: 64, bits: 6, sbt: sbtA, tiled: false, untiledMinRows: 4)
                        let lB = LaneQuantizedLinear(
                            weight: qB.weight, bias: nil, scales: qB.scales, biases: qB.biases!,
                            groupSize: 64, bits: 6, sbt: sbtB, tiled: false, untiledMinRows: 4)
                        let (naxDA, naxDB) = try #require(LaneQMM.fusedDual(x, first: lA, second: lB))
                        let naxSG = try #require(LaneQMM.fusedGateUpSwiGLU(x, gate: lA, up: lB))
                        MLX.eval(naxDA, naxDB, naxSG)
                        #expect(abs(naxDA.asType(.float32) - refA).max().item(Float.self) < 0.05)
                        #expect(abs(naxDB.asType(.float32) - refB).max().item(Float.self) < 0.05)
                        #expect(abs(naxSG.asType(.float32) - refSwiGLU).max().item(Float.self) < 0.06)
                    }
                }
            }
        }
    }

    @Test("Wave 4: Qwen4ExpHCMegakernel BF16 and Q8 F16-scale match reference for M=1,8,16")
    func wave4HCMegakernelQ8AndMetal3Parity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let hc = 4
            let h = 256
            let w = hc * h
            let r = 64
            let downLin = Linear(w, r, bias: false)
            let upLin = Linear(r, w, bias: false)
            let injLin = Linear(w, hc, bias: false)
            let downBF16 = (downLin.weight * 0.2).asType(.bfloat16)
            let upBF16 = (upLin.weight * 0.2).asType(.bfloat16)
            let injBF16 = (injLin.weight * 0.2).asType(.bfloat16)

            let qDown0 = QuantizedLinear(Linear(weight: downBF16), groupSize: 64, bits: 8)
            let qUp0 = QuantizedLinear(Linear(weight: upBF16), groupSize: 64, bits: 8)
            let qInj0 = QuantizedLinear(Linear(weight: injBF16), groupSize: 64, bits: 8)
            let qDown = QuantizedLinear(
                weight: qDown0.weight, bias: nil,
                scales: qDown0.scales.asType(.float16), biases: qDown0.biases!.asType(.float16),
                groupSize: 64, bits: 8, mode: .affine)
            let qUp = QuantizedLinear(
                weight: qUp0.weight, bias: nil,
                scales: qUp0.scales.asType(.float16), biases: qUp0.biases!.asType(.float16),
                groupSize: 64, bits: 8, mode: .affine)
            let qInj = QuantizedLinear(
                weight: qInj0.weight, bias: nil,
                scales: qInj0.scales.asType(.float16), biases: qInj0.biases!.asType(.float16),
                groupSize: 64, bits: 8, mode: .affine)

            for m in [1, 8, 16] {
                let norm = (MLXRandom.normal([1, m, w]) * 0.5).asType(.bfloat16)
                for combines in [true, false] {
                    // BF16 parity (hits NAX or Metal 3 depending on VMLX_EMULATE_NO_NAX)
                    let (bfOut, bfInj) = try #require(Qwen4ExpHCMegakernel.call(
                        normalized: norm, downWeight: downBF16,
                        injectWeight: combines ? injBF16 : nil, upWeight: upBF16,
                        hcCount: hc, hiddenSize: h))
                    let refActBF = silu(matmul(norm.asType(.float32), downBF16.asType(.float32).T) / Float(hc))
                    let refUpBF = sigmoid(matmul(refActBF, upBF16.asType(.float32).T)).reshaped(1, m, hc, h)
                    let refOutBF = (refUpBF * norm.asType(.float32).reshaped(1, m, hc, h)).mean(axis: -2)
                    MLX.eval(bfOut, refOutBF)
                    let bfDiff = abs(bfOut.asType(.float32) - refOutBF).max().item(Float.self)
                    #expect(bfDiff < 0.03, "BF16 mHC m=\(m) combines=\(combines) diff=\(bfDiff)")
                    if combines {
                        let refInjBF = 2.0 * sigmoid(matmul(norm.asType(.float32), injBF16.asType(.float32).T) / Float(hc))
                        let gotInj = try #require(bfInj)
                        MLX.eval(gotInj, refInjBF)
                        #expect(abs(gotInj.asType(.float32) - refInjBF).max().item(Float.self) < 0.03)
                    }

                    // Q8 parity (hits Q8 NAX or Metal 3 Q8 QMV/MMA!)
                    let (qOut, qInjOut) = try #require(Qwen4ExpHCMegakernel.callQuantized8(
                        normalized: norm, down: qDown,
                        inject: combines ? qInj : nil, up: qUp,
                        hcCount: hc, hiddenSize: h))
                    let refActQ = silu(qDown(norm).asType(.float32) / Float(hc))
                    let refUpQ = sigmoid(qUp(refActQ.asType(.bfloat16)).asType(.float32)).reshaped(1, m, hc, h)
                    let refOutQ = (refUpQ * norm.asType(.float32).reshaped(1, m, hc, h)).mean(axis: -2)
                    MLX.eval(qOut, refOutQ)
                    let qDiff = abs(qOut.asType(.float32) - refOutQ).max().item(Float.self)
                    #expect(qDiff < 0.03, "Q8 mHC m=\(m) combines=\(combines) diff=\(qDiff)")
                    if combines {
                        let refInjQ = 2.0 * sigmoid(qInj(norm).asType(.float32) / Float(hc))
                        let gotInj = try #require(qInjOut)
                        MLX.eval(gotInj, refInjQ)
                        #expect(abs(gotInj.asType(.float32) - refInjQ).max().item(Float.self) < 0.03)
                    }
                }
            }
        }
    }

    @Test("Wave 4: MoEExpertBucketizer and Qwen4ExpGroupedAffineMoE match eager single-row MoE")
    func wave4GroupedAffineMoEParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let experts = 32
            let inputDim = 256
            let expertDim = 128
            let routes = 8
            for (bits, gsVal) in [(2, 64), (3, 64), (4, 64), (4, 128), (5, 64), (6, 64), (8, 64), (8, 128)] {
                let gwF = (MLXRandom.normal([experts, expertDim, inputDim]) * 0.05).asType(.bfloat16)
                let uwF = (MLXRandom.normal([experts, expertDim, inputDim]) * 0.05).asType(.bfloat16)
                let dwF = (MLXRandom.normal([experts, inputDim, expertDim]) * 0.05).asType(.bfloat16)
                let (gw, gs0, gb0) = MLX.quantized(gwF, groupSize: gsVal, bits: bits)
                let (uw, us0, ub0) = MLX.quantized(uwF, groupSize: gsVal, bits: bits)
                let (dw, ds0, db0) = MLX.quantized(dwF, groupSize: gsVal, bits: bits)
                let gs = gs0.asType(.float16), gb = gb0!.asType(.float16)
                let us = us0.asType(.float16), ub = ub0!.asType(.float16)
                let ds = ds0.asType(.float16), db = db0!.asType(.float16)

                for rows in [2, 12, 16] {
                    let x = (MLXRandom.normal([1, rows, inputDim]) * 0.4).asType(.bfloat16)
                    // Zipfian shared routing (hot experts 0..7 heavily reused across rows!)
                    var idsHost = [UInt32]()
                    var scHost = [Float]()
                    for r in 0 ..< rows {
                        for s in 0 ..< routes {
                            let e = s < 4 ? UInt32((r + s) % 6) : UInt32((r * 3 + s * 5) % experts)
                            idsHost.append(e)
                            scHost.append(Float(s + 1) / 36.0)
                        }
                    }
                    let inds = MLXArray(idsHost, [1, rows, routes])
                    let scores = MLXArray(scHost, [1, rows, routes]).asType(.float32)

                    let got = try #require(Qwen4ExpGroupedAffineMoE.reduce(
                        input: x, indices: inds, scores: scores,
                        gateWeight: gw, gateScales: gs, gateBiases: gb, gateBits: bits, gateGroupSize: gsVal,
                        upWeight: uw, upScales: us, upBiases: ub, upBits: bits, upGroupSize: gsVal,
                        downWeight: dw, downScales: ds, downBiases: db, downBits: bits, downGroupSize: gsVal,
                        inputDim: inputDim, expertDim: expertDim, routes: routes,
                        swigluLimit: nil, limitArray: MLXArray([Float(0)]), forceAll: true))

                    // Reference via exact dequantized SwiGLU + weighted down
                    let gW = dequantized(gw, scales: gs, biases: gb, groupSize: gsVal, bits: bits).asType(.float32)
                    let uW = dequantized(uw, scales: us, biases: ub, groupSize: gsVal, bits: bits).asType(.float32)
                    let dW = dequantized(dw, scales: ds, biases: db, groupSize: gsVal, bits: bits).asType(.float32)
                    let xF = x.reshaped(rows, inputDim).asType(.float32)
                    var refRows: [MLXArray] = []
                    for r in 0 ..< rows {
                        var sum = MLXArray.zeros([inputDim], dtype: .float32)
                        for s in 0 ..< routes {
                            let e = Int(idsHost[r * routes + s])
                            let xr = xF[r]
                            let gOut = matmul(gW[e], xr)
                            let uOut = matmul(uW[e], xr)
                            let act = silu(gOut) * uOut
                            let dOut = matmul(dW[e], act)
                            sum = sum + scHost[r * routes + s] * dOut
                        }
                        refRows.append(sum)
                    }
                    let ref = stacked(refRows, axis: 0).reshaped(1, rows, inputDim)
                    MLX.eval(got, ref)
                    let diff = abs(got.asType(.float32) - ref).max().item(Float.self)
                    #expect(diff < 0.04, "GroupedAffineMoE bits=\(bits) gs=\(gsVal) rows=\(rows) diff=\(diff)")
                }
            }
        }
    }

    @Test("Wave 4.5: DFlash2PromptLookup and mergeLookupChain preserve lossless tree invariants")
    func wave45PromptLookupTreeMerge() {
        // Prompt with a repeated coding pattern: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        var lookup = DFlash2PromptLookup(
            minMatch: 4,
            initialTokens: [1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 999, 10, 20, 30, 40])
        let prop = lookup.propose(maxLength: 8)
        #expect(prop.matchLength == 4)
        #expect(prop.tokens == [50, 60, 70, 80, 90, 100, 999, 10])

        // Merge into an existing draft tree that already shares root token 50 and has a branch 51
        let baseTokens = [50, 51, 61, 62, 71]
        let baseParents = [-1, -1, 0, 1, 2]
        let baseScores = [-0.2, -0.5, -0.8, -1.1, -1.4]
        let merged = DFlash2TreeSearch.mergeLookupChain(
            tokens: baseTokens, parents: baseParents, scores: baseScores,
            chain: [50, 60, 70, 80, 90], matchLength: 8, maxNodes: 8)
        #expect(merged.tokens.count == 8)
        // Topological order: every parent strictly precedes its child
        for (i, p) in merged.parents.enumerated() {
            #expect(p >= -1 && p < i)
        }
        // Build full DFlash2TreePlan and verify the entire lookup path [50, 60, 70, 80, 90] is reachable
        let plan = DFlash2TreePlan(
            tokens: [40] + merged.tokens,
            parents: [-1] + merged.parents.map { $0 + 1 })
        var cur = 0
        for want in [50, 60, 70, 80, 90] {
            let next = plan.children[cur].first { plan.tokens[$0] == want }
            #expect(next != nil, "expected lookup token \(want) under parent row \(cur)")
            cur = next!
        }
        // Appending more tokens updates the 4-gram index incrementally
        lookup.append([50, 60])
        let prop2 = lookup.propose(maxLength: 4)
        #expect(prop2.matchLength == 6)
        #expect(prop2.tokens == [70, 80, 90, 100])

        // A short 4-token suffix match must not displace a high-confidence neural chain at capacity
        let hiTokens = [101, 102, 103, 104, 105, 106, 107, 108]
        let hiParents = [-1, 0, 1, 2, 3, 4, 5, 6]
        let hiScores = [-0.05, -0.10, -0.15, -0.20, -0.25, -0.30, -0.35, -0.40]
        let preserved = DFlash2TreeSearch.mergeLookupChain(
            tokens: hiTokens, parents: hiParents, scores: hiScores,
            chain: [901, 902, 903, 904], matchLength: 4, maxNodes: 8)
        #expect(preserved.tokens == hiTokens)
        #expect(preserved.parents == hiParents)
    }

    @Test("Wave 4.5: Active-vocab head callRowSlice matches full QuantizedLinear on both NAX and Metal3")
    func wave45ActiveVocabRowSliceParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let k = 256
            let vocab = 384
            let prefixCount = 192
            let suffixStart = 320
            let wF = (MLXRandom.normal([vocab, k]) * 0.1).asType(.bfloat16)
            for bits in [4, 6, 8] {
                let q0 = QuantizedLinear(Linear(weight: wF), groupSize: 64, bits: bits)
                let q = QuantizedLinear(
                    weight: q0.weight, bias: nil,
                    scales: q0.scales.asType(.float16), biases: q0.biases!.asType(.float16),
                    groupSize: 64, bits: bits, mode: .affine)
                let x = (MLXRandom.normal([1, 12, k]) * 0.4).asType(.bfloat16)
                let fullRef = q(x).asType(.float32)
                let expected = concatenated(
                    [fullRef[0..., 0..., 0 ..< prefixCount], fullRef[0..., 0..., suffixStart ..< vocab]],
                    axis: -1)

                let m3 = Metal3QuantizedLinear(
                    weight: q.weight, bias: nil, scales: q.scales, biases: q.biases!,
                    groupSize: 64, bits: bits)
                let m3P = try #require(m3.callRowSlice(x, range: 0 ..< prefixCount))
                let m3S = try #require(m3.callRowSlice(x, range: suffixStart ..< vocab))
                let m3Got = concatenated([m3P, m3S], axis: -1).asType(.float32)
                MLX.eval(expected, m3Got)
                #expect(abs(m3Got - expected).max().item(Float.self) < 0.04)

                if LaneQMM.available() {
                    let lane = LaneQuantizedLinear(
                        weight: q.weight, bias: nil, scales: q.scales, biases: q.biases!,
                        groupSize: 64, bits: bits, sbt: nil, tiled: false)
                    let shared = LaneQMM.computeSharedXSum(x, group: 64)
                    let lP = try #require(lane.callRowSlice(x, range: 0 ..< prefixCount, sharedXSum: shared))
                    let lS = try #require(lane.callRowSlice(x, range: suffixStart ..< vocab, sharedXSum: shared))
                    let lGot = concatenated([lP, lS], axis: -1).asType(.float32)
                    MLX.eval(lGot)
                    #expect(abs(lGot - expected).max().item(Float.self) < 0.04)
                }
            }
        }
    }
}
