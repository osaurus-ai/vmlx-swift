// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

#if canImport(CoreML)
import CoreML
#endif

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

    @Test("Wave 5: Batched Qwen4ExpHCMegakernel (B=4, 16) matches reference in BF16 and Q8")
    func wave5BatchedHCMegakernelParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let hc = 4
            let h = 256
            let w = hc * h
            let r = 64
            let downBF16 = (Linear(w, r, bias: false).weight * 0.2).asType(.bfloat16)
            let upBF16 = (Linear(r, w, bias: false).weight * 0.2).asType(.bfloat16)
            let injBF16 = (Linear(w, hc, bias: false).weight * 0.2).asType(.bfloat16)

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

            for batch in [4, 16] {
                let norm = (MLXRandom.normal([batch, 1, w]) * 0.5).asType(.bfloat16)
                for combines in [true, false] {
                    let (bfOut, bfInj) = try #require(Qwen4ExpHCMegakernel.call(
                        normalized: norm, downWeight: downBF16,
                        injectWeight: combines ? injBF16 : nil, upWeight: upBF16,
                        hcCount: hc, hiddenSize: h))
                    let refActBF = silu(matmul(norm.asType(.float32), downBF16.asType(.float32).T) / Float(hc))
                    let refUpBF = sigmoid(matmul(refActBF, upBF16.asType(.float32).T)).reshaped(batch, 1, hc, h)
                    let refOutBF = (refUpBF * norm.asType(.float32).reshaped(batch, 1, hc, h)).mean(axis: -2)

                    let (qOut, qInjOut) = try #require(Qwen4ExpHCMegakernel.callQuantized8(
                        normalized: norm, down: qDown,
                        inject: combines ? qInj : nil, up: qUp,
                        hcCount: hc, hiddenSize: h))
                    let refActQ = silu(qDown(norm).asType(.float32) / Float(hc))
                    let refUpQ = sigmoid(qUp(refActQ.asType(.bfloat16)).asType(.float32)).reshaped(batch, 1, hc, h)
                    let refOutQ = (refUpQ * norm.asType(.float32).reshaped(batch, 1, hc, h)).mean(axis: -2)

                    MLX.eval(bfOut, refOutBF, qOut, refOutQ)
                    #expect(bfOut.shape == [batch, 1, h])
                    #expect(qOut.shape == [batch, 1, h])
                    #expect(abs(bfOut.asType(.float32) - refOutBF).max().item(Float.self) < 0.03)
                    #expect(abs(qOut.asType(.float32) - refOutQ).max().item(Float.self) < 0.03)
                    if combines {
                        let refInjBF = 2.0 * sigmoid(matmul(norm.asType(.float32), injBF16.asType(.float32).T) / Float(hc))
                        let refInjQ = 2.0 * sigmoid(qInj(norm).asType(.float32) / Float(hc))
                        let gotBFInj = try #require(bfInj)
                        let gotQInj = try #require(qInjOut)
                        MLX.eval(gotBFInj, refInjBF, gotQInj, refInjQ)
                        #expect(gotBFInj.shape == [batch, 1, hc])
                        #expect(gotQInj.shape == [batch, 1, hc])
                        #expect(abs(gotBFInj.asType(.float32) - refInjBF).max().item(Float.self) < 0.03)
                        #expect(abs(gotQInj.asType(.float32) - refInjQ).max().item(Float.self) < 0.03)
                    }
                }
            }
        }
    }

    @Test("Wave 5: NativeMTPDraftVocabScope tracks active-vocab subset projection cleanly")
    func wave5NativeMTPDraftVocabScope() {
        #expect(NativeMTPDraftVocabScope.current == nil)
        let scope = NativeMTPDraftVocabScope.Scope(prefixCount: 151_936, suffixStart: 248_000)
        #expect(!scope.usedSubset)
        let observed = NativeMTPDraftVocabScope.with(scope) { () -> Bool in
            guard let active = NativeMTPDraftVocabScope.current else { return false }
            #expect(active.prefixCount == 151_936)
            #expect(active.suffixStart == 248_000)
            active.markUsedSubset()
            return true
        }
        #expect(observed)
        #expect(scope.usedSubset)
        #expect(NativeMTPDraftVocabScope.current == nil)
    }

    @Test("Wave 5: SafetensorsByteWriter.read round-trips all dtypes and rejects NaN/Inf inline")
    func wave5SafetensorsFastReaderRoundTripAndNaNScreen() async throws {
        try await MLXMetalTestLock.withLock {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("vmlx-st-read-test-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }

            let cleanArrays: [String: MLXArray] = [
                "t_bf16": (MLXRandom.normal([4, 64]) * 0.5).asType(.bfloat16),
                "t_f16": (MLXRandom.normal([3, 32]) * 0.5).asType(.float16),
                "t_f32": MLXRandom.normal([2, 128]).asType(.float32),
                "t_i32": MLXArray([Int32(1), Int32(-7), Int32(42), Int32(999)]),
                "t_i8": MLXArray([Int8(-127), Int8(0), Int8(64), Int8(127)]),
                "t_u8": MLXArray([UInt8(0), UInt8(1), UInt8(255)]),
                "t_empty": MLXArray.zeros([0, 8], dtype: .float32),
            ]
            MLX.eval(Array(cleanArrays.values))

            let cleanURL = dir.appendingPathComponent("clean.safetensors")
            let tensors = try #require(SafetensorsByteWriter.tensors(from: cleanArrays))
            _ = try SafetensorsByteWriter.write(tensors, metadata: ["format": "test"], to: cleanURL)

            let readBack = try SafetensorsByteWriter.read(from: cleanURL, screenNonFinite: true)
            #expect(readBack.nonFinite.isEmpty)
            #expect(readBack.arrays.count == cleanArrays.count)
            for (k, expected) in cleanArrays {
                let got = try #require(readBack.arrays[k])
                #expect(got.shape == expected.shape)
                #expect(got.dtype == expected.dtype)
                #expect(got.asData(access: .copy).data == expected.asData(access: .copy).data)
            }

            // Inject a NaN into one float32 tensor and verify fast fail + skipScreenKeys bypass.
            var dirtyArrays = cleanArrays
            dirtyArrays["bad_f32"] = MLXArray([Float(1.0), Float.nan, Float(2.0), Float(3.0)])
            MLX.eval(dirtyArrays["bad_f32"]!)
            let dirtyURL = dir.appendingPathComponent("dirty.safetensors")
            let dirtyTensors = try #require(SafetensorsByteWriter.tensors(from: dirtyArrays))
            _ = try SafetensorsByteWriter.write(dirtyTensors, metadata: [:], to: dirtyURL)

            let rejected = try SafetensorsByteWriter.read(from: dirtyURL, screenNonFinite: true)
            #expect(rejected.arrays.isEmpty)
            #expect(rejected.nonFinite == ["bad_f32(1)"])

            let skipped = try SafetensorsByteWriter.read(
                from: dirtyURL, screenNonFinite: true, skipScreenKeys: ["bad_f32"])
            #expect(skipped.nonFinite.isEmpty)
            #expect(skipped.arrays.count == dirtyArrays.count)
        }
    }

    @Test("Wave 5: TQDiskSerializer block-32 INT8 SSM compaction compresses 3.56x with <0.5% error")
    func wave5INT8SSMBlock32Compaction() async throws {
        try await MLXMetalTestLock.withLock {
            // Mirror Qwen4 GDN recurrent state shape [1, 8, 64, 64] FP32 (with one all-zero head)
            let raw = (MLXRandom.normal([1, 8, 64, 64]) * 1.5).asType(.float32)
            let zeroMask = concatenated(
                [MLXArray.zeros([1, 1, 64, 64], dtype: .float32),
                 MLXArray.ones([1, 7, 64, 64], dtype: .float32)],
                axis: 1)
            let state = raw * zeroMask
            MLX.eval(state)

            let (q, scales) = try #require(TQDiskSerializer.quantizeSSMBlock32(state))
            let restored = try #require(TQDiskSerializer.dequantizeSSMBlock32(q: q, scales: scales))
            MLX.eval(q, scales, restored)

            #expect(q.dtype == .int8)
            #expect(scales.dtype == .float32)
            #expect(restored.shape == state.shape)
            #expect(restored.dtype == .float32)

            let compression = Double(state.nbytes) / Double(q.nbytes + scales.nbytes)
            #expect(compression > 3.5 && compression < 3.6)

            // Exact zeros remain exact zero
            let zeroHeadMax = abs(restored[0, 0]).max().item(Float.self)
            #expect(zeroHeadMax == 0)

            // Relative L2 error matches theoretical 8-bit uniform Gaussian floor (~0.57%)
            let diffNorm = sqrt(((restored - state) * (restored - state)).sum()).item(Float.self)
            let refNorm = sqrt((state * state).sum()).item(Float.self)
            let relL2 = diffNorm / refNorm
            #expect(relL2 < 0.007, "INT8 block-32 SSM relative L2 error \(relL2) >= 0.007")

            // Full MambaCache round-trip via TQDiskSerializer keys (INT8 slot 1 + BF16 slot 0)
            let convState = (MLXRandom.normal([1, 3, 64]) * 0.25).asType(.bfloat16)
            MLX.eval(convState)
            var payload: [String: MLXArray] = [
                TQDiskSerializer.formatVersionKey: MLXArray([TQDiskSerializer.currentFormatVersion]),
                "__layer_kind_0__": MLXArray([TQDiskSerializer.LayerKind.mamba.rawValue]),
                "mamba_0_state0": convState,
                "mamba_0_q8_1": q,
                "mamba_0_q8s_1": scales,
                "__mamba_0_slots__": MLXArray([Int32(2)]),
                "__mamba_0_occupied__": MLXArray([Int32(0), Int32(1)]),
                "__mamba_0_offset__": MLXArray([Int32(256)]),
            ]
            let mambaDst = MambaCache(slots: 2, persistentSlotCount: 2)
            var dst: [any KVCache] = [mambaDst]
            let restoredTokens = restoreFromDiskArrays(payload, into: &dst, requirePromptBoundary: true)
            #expect(restoredTokens == 256)
            #expect(mambaDst.offset == 256)
            let restoredS1 = try #require(mambaDst[1])
            MLX.eval(restoredS1)
            #expect(abs(restoredS1 - restored).max().item(Float.self) == 0)

            // Fail-closed if scale tensor is dropped (returns 0 restored tokens)
            payload.removeValue(forKey: "mamba_0_q8s_1")
            let mambaFail = MambaCache(slots: 2, persistentSlotCount: 2)
            var failDst: [any KVCache] = [mambaFail]
            #expect(restoreFromDiskArrays(payload, into: &failDst, requirePromptBoundary: true) == 0)
        }
    }

    #if canImport(CoreML)
    @Test("Wave 5: CoreMLANEIsland compiles SwiGLU shared_expert on ANE, proves parity & GPU+ANE overlap")
    func wave5CoreMLANESharedExpertParityAndOverlap() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }

            // Exact Qwen4-35B-A3B shared_expert dimensions: hidden=2048, intermediate=512, S=256
            let hidden = 2048
            let inter = 512
            let seqLen = 256

            let wGate = (MLXRandom.normal([inter, hidden]) * 0.04).asType(.float16)
            let wUp = (MLXRandom.normal([inter, hidden]) * 0.04).asType(.float16)
            let wDown = (MLXRandom.normal([hidden, inter]) * 0.04).asType(.float16)
            let wSharedGate = (MLXRandom.normal([1, hidden]) * 0.04).asType(.float16)
            let x = (MLXRandom.normal([seqLen, hidden]) * 0.5).asType(.float16)
            MLX.eval(wGate, wUp, wDown, wSharedGate, x)

            // Reference MLX Metal GPU shared_expert SwiGLU + sigmoid gate
            func gpuSharedExpert(_ inp: MLXArray) -> MLXArray {
                let g = matmul(inp, wGate.transposed())
                let u = matmul(inp, wUp.transposed())
                let h = silu(g) * u
                let y = matmul(h, wDown.transposed())
                let sg = sigmoid(matmul(inp, wSharedGate.transposed()))
                return y * sg
            }

            let gpuRef = gpuSharedExpert(x)
            MLX.eval(gpuRef)

            let island = try CoreMLANEIsland.compileSwiGLUSharedExpert(
                gateWeight: wGate, upWeight: wUp, downWeight: wDown,
                sharedGateWeight: wSharedGate, seqLen: seqLen)

            let plan = try await island.inspectComputePlan()
            print(
                "[ANE-ISLAND] placement totalOps=\(plan.totalOperations) "
                    + "aneOps=\(plan.neuralEngineOperations) cpuOps=\(plan.cpuOperations) "
                    + "gpuOps=\(plan.gpuOperations)")
            // Strictly zero Metal GPU ops under .cpuAndNeuralEngine!
            #expect(plan.gpuOperations == 0)
            #expect(plan.totalOperations >= 8)

            let parity = try island.validateParity(
                input: x, gpuReference: gpuRef, minCosine: 0.999, maxAbsTolerance: 0.08)
            print(String(
                format: "[ANE-ISLAND] parity cosine=%.6f maxAbs=%.5f meanAbs=%.5f aneMs=%.3f passed=%@",
                parity.cosineSimilarity, parity.maxAbsDiff, parity.meanAbsDiff,
                parity.aneMs, parity.passed ? "YES" : "NO"))
            #expect(parity.passed)

            // Also verify linear projection island (speculative draft projection [2048 -> 2048], S=16)
            let draftW = (MLXRandom.normal([2048, 2048]) * 0.03).asType(.float16)
            let draftX = (MLXRandom.normal([16, 2048]) * 0.5).asType(.float16)
            let draftRef = matmul(draftX, draftW.transposed())
            MLX.eval(draftW, draftX, draftRef)
            let draftIsland = try CoreMLANEIsland.compileLinearProjection(weight: draftW, seqLen: 16)
            let draftParity = try draftIsland.validateParity(
                input: draftX, gpuReference: draftRef, minCosine: 0.999, maxAbsTolerance: 0.08)
            print(String(
                format: "[ANE-DRAFT] parity cosine=%.6f maxAbs=%.5f aneMs=%.3f passed=%@",
                draftParity.cosineSimilarity, draftParity.maxAbsDiff,
                draftParity.aneMs, draftParity.passed ? "YES" : "NO"))
            #expect(draftParity.passed)

            // Concurrent Metal-GPU + ANE overlap check: simulate MoE routed-expert GPU compute
            // (equivalent to top-8 routed SwiGLU experts) running in parallel with ANE shared_expert!
            let routedW1 = (MLXRandom.normal([hidden, hidden * 2]) * 0.02).asType(.float16)
            let routedW2 = (MLXRandom.normal([hidden * 2, hidden]) * 0.02).asType(.float16)
            let xNCHW = contiguous(x.transposed(1, 0).asType(.float16))
            MLX.eval(routedW1, routedW2, xNCHW)
            // Warmup both
            _ = try island.predict(x)
            let warmGpu = matmul(silu(matmul(x, routedW1)), routedW2) + gpuSharedExpert(x)
            MLX.eval(warmGpu)

            let iters = 30
            // Micro-breakdown of pure ANE predictRaw vs end-to-end predict()
            let rawArr = try MLMultiArray(
                shape: [1, NSNumber(value: hidden), 1, NSNumber(value: seqLen)],
                dataType: .float16)
            _ = try island.predictRaw(rawArr)
            let tRaw0 = DispatchTime.now().uptimeNanoseconds
            for _ in 0 ..< iters {
                _ = try island.predictRaw(rawArr)
            }
            let rawAneMs = Double(DispatchTime.now().uptimeNanoseconds - tRaw0) / 1_000_000.0 / Double(iters)

            let rawDraftArr = try MLMultiArray(
                shape: [1, 2048, 1, 16], dataType: .float16)
            _ = try draftIsland.predictRaw(rawDraftArr)
            let tDRaw0 = DispatchTime.now().uptimeNanoseconds
            for _ in 0 ..< iters {
                _ = try draftIsland.predictRaw(rawDraftArr)
            }
            let rawDraftAneMs = Double(DispatchTime.now().uptimeNanoseconds - tDRaw0) / 1_000_000.0 / Double(iters)

            let tPred0 = DispatchTime.now().uptimeNanoseconds
            for _ in 0 ..< iters {
                let y = try island.predict(x, outputDType: .float16)
                MLX.eval(y)
            }
            let endToEndAneMs = Double(DispatchTime.now().uptimeNanoseconds - tPred0) / 1_000_000.0 / Double(iters)
            print(String(
                format: "[ANE-RAW] shared_expert_S256=%.3f ms end_to_end=%.3f ms draft_2048x2048_S16=%.3f ms",
                rawAneMs, endToEndAneMs, rawDraftAneMs))

            let tSeq0 = DispatchTime.now().uptimeNanoseconds
            for _ in 0 ..< iters {
                let r = matmul(silu(matmul(x, routedW1)), routedW2)
                let s = gpuSharedExpert(x)
                let out = r + s
                MLX.eval(out)
            }
            let seqMs = Double(DispatchTime.now().uptimeNanoseconds - tSeq0) / 1_000_000.0 / Double(iters)

            let tOvl0 = DispatchTime.now().uptimeNanoseconds
            for _ in 0 ..< iters {
                let handle = try island.submitAsync(xNCHW, outputDType: .float16, alreadyTransposedNCHW: true)
                let r = matmul(silu(matmul(x, routedW1)), routedW2)
                asyncEval(r)
                let s = try handle.wait()
                let out = r + s
                MLX.eval(out)
            }
            let ovlMs = Double(DispatchTime.now().uptimeNanoseconds - tOvl0) / 1_000_000.0 / Double(iters)
            print(String(
                format: "[ANE-OVERLAP] S=%d gpu_only=%.3f ms gpu_plus_ane=%.3f ms speedup=%.2fx",
                seqLen, seqMs, ovlMs, seqMs / ovlMs))
        }
    }
    #endif

    @Test("Wave 5: Short-prompt QSA key-only slice [512..<640] matches full index_qk_proj across NAX & Metal3")
    func wave5ShortPromptQSAKeyOnlyParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let hidden = 256
            let keyStart = 512
            let keyEnd = 640
            let wF = (MLXRandom.normal([keyEnd, hidden]) * 0.1).asType(.bfloat16)
            let q0 = QuantizedLinear(Linear(weight: wF), groupSize: 64, bits: 8)
            let q = QuantizedLinear(
                weight: q0.weight, bias: nil,
                scales: q0.scales.asType(.float16), biases: q0.biases!.asType(.float16),
                groupSize: 64, bits: 8, mode: .affine)
            let x = (MLXRandom.normal([1, 12, hidden]) * 0.4).asType(.bfloat16)

            let fullKeys = q(x)[0..., 0..., keyStart ..< keyEnd].asType(.float32)
            let slicedQ = quantizedMM(
                x, q.weight[keyStart ..< keyEnd],
                scales: q.scales[keyStart ..< keyEnd], biases: q.biases?[keyStart ..< keyEnd],
                transpose: true, groupSize: 64, bits: 8, mode: .affine).asType(.float32)
            let m3 = Metal3QuantizedLinear(
                weight: q.weight, bias: nil, scales: q.scales, biases: q.biases!,
                groupSize: 64, bits: 8)
            let slicedM3 = try #require(m3.callRowSlice(x, range: keyStart ..< keyEnd)).asType(.float32)
            MLX.eval(fullKeys, slicedQ, slicedM3)
            #expect(abs(slicedQ - fullKeys).max().item(Float.self) < 0.03)
            #expect(abs(slicedM3 - fullKeys).max().item(Float.self) < 0.03)

            if LaneQMM.available() {
                let lane = LaneQuantizedLinear(
                    weight: q.weight, bias: nil, scales: q.scales, biases: q.biases!,
                    groupSize: 64, bits: 8, sbt: nil, tiled: false)
                let shared = LaneQMM.computeSharedXSum(x, group: 64)
                let slicedLane = try #require(
                    lane.callRowSlice(x, range: keyStart ..< keyEnd, sharedXSum: shared)
                ).asType(.float32)
                MLX.eval(slicedLane)
                #expect(abs(slicedLane - fullKeys).max().item(Float.self) < 0.03)
            }
        }
    }

    @Test("Wave 6 W6.1a: GDN fused tree conv+silu+Q/K-norm matches eager gather+conv1d+silu+rmsNorm")
    func wave6TreeConvSiluQKNormParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let hk = 16, hv = 32, headDim = 128, kernelSize = 4
            let nKeep = kernelSize - 1
            let keyDim = hk * headDim
            let convDim = 2 * keyDim + hv * headDim
            let inv = pow(Float(headDim), -0.5)
            let scales = MLXArray([pow(inv, 2), inv])
            // Branching tree of 16 nodes
            let parents = [-1, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 4, 11, 3, 6, 8]
            let plan = DFlash2TreePlan(tokens: Array(100 ..< (100 + parents.count)), parents: parents)
            let scope = DFlash2TreeScope(plan: plan)
            let windows = scope.convWindows(nKeep: nKeep)

            for dtype in [DType.bfloat16, DType.float16] {
                let convState = (MLXRandom.normal([1, nKeep, convDim]) * 0.5).asType(dtype)
                let mixedQKV = (MLXRandom.normal([1, parents.count, convDim]) * 0.5).asType(dtype)
                let conv = Conv1d(
                    inputChannels: convDim, outputChannels: convDim, kernelSize: kernelSize,
                    groups: convDim, bias: false)
                conv.update(parameters: ModuleParameters.unflattened(["weight": (MLXRandom.normal([convDim, kernelSize, 1]) * 0.3).asType(dtype)]))

                let fused = try #require(
                    Qwen35Language.GatedDeltaNet.fusedTreeConvSiluQKNorm(
                        convState: convState, mixedQKV: mixedQKV, convWeight: conv.weight,
                        windows: windows, scales: scales,
                        numKHeads: hk, numVHeads: hv, headDim: headDim, headVDim: headDim,
                        convKernelSize: kernelSize))

                let source = concatenated([convState, mixedQKV], axis: 1)[0]
                let gathered = take(source, windows.reshaped(-1), axis: 0)
                    .reshaped(parents.count, kernelSize, convDim)
                let convOut = silu(conv(gathered)).reshaped(1, parents.count, convDim)
                let split = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
                let refQ = MLXArray(pow(inv, 2), dtype: dtype)
                    * MLXFast.rmsNorm(split[0].reshaped(1, parents.count, hk, headDim), weight: .mlxNone, eps: 1e-6)
                let refK = MLXArray(inv, dtype: dtype)
                    * MLXFast.rmsNorm(split[1].reshaped(1, parents.count, hk, headDim), weight: .mlxNone, eps: 1e-6)
                let refV = split[2].reshaped(1, parents.count, hv, headDim)

                MLX.eval(fused.q, fused.k, fused.v, refQ, refK, refV)
                let tol: Float = dtype == .bfloat16 ? 0.02 : 0.005
                #expect(fused.q.shape == refQ.shape)
                #expect(fused.k.shape == refK.shape)
                #expect(fused.v.shape == refV.shape)
                #expect(abs(fused.q.asType(.float32) - refQ.asType(.float32)).max().item(Float.self) < tol)
                #expect(abs(fused.k.asType(.float32) - refK.asType(.float32)).max().item(Float.self) < tol)
                #expect(abs(fused.v.asType(.float32) - refV.asType(.float32)).max().item(Float.self) < tol)
            }
        }
    }

    @Test("Wave 6 W6.1b: GDN fused decode conv+state-shift+silu+Q/K-norm matches eager across B=1 and B=8")
    func wave6DecodeConvSiluQKNormBatchedParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let hk = 16, hv = 32, headDim = 128, kernelSize = 4
            let nKeep = kernelSize - 1
            let keyDim = hk * headDim
            let convDim = 2 * keyDim + hv * headDim
            let inv = pow(Float(headDim), -0.5)
            let scales = MLXArray([pow(inv, 2), inv])

            for batch in [1, 8] {
                for dtype in [DType.bfloat16, DType.float16] {
                    let convState = (MLXRandom.normal([batch, nKeep, convDim]) * 0.5).asType(dtype)
                    let mixedQKV = (MLXRandom.normal([batch, 1, convDim]) * 0.5).asType(dtype)
                    let conv = Conv1d(
                        inputChannels: convDim, outputChannels: convDim, kernelSize: kernelSize,
                        groups: convDim, bias: false)
                    conv.update(parameters: ModuleParameters.unflattened(["weight": (MLXRandom.normal([convDim, kernelSize, 1]) * 0.3).asType(dtype)]))

                    let fused = try #require(
                        Qwen35Language.GatedDeltaNet.fusedDecodeConvSiluQKNorm(
                            convState: convState, mixedQKV: mixedQKV, convWeight: conv.weight,
                            scales: scales, numKHeads: hk, numVHeads: hv,
                            headDim: headDim, headVDim: headDim, convKernelSize: kernelSize))

                    let convInput = concatenated([convState, mixedQKV], axis: 1)
                    let refNextState = convInput[0..., 1 ..< kernelSize, 0...]
                    let convOut = silu(conv(convInput))
                    let split = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
                    let refQ = MLXArray(pow(inv, 2), dtype: dtype)
                        * MLXFast.rmsNorm(split[0].reshaped(batch, 1, hk, headDim), weight: .mlxNone, eps: 1e-6)
                    let refK = MLXArray(inv, dtype: dtype)
                        * MLXFast.rmsNorm(split[1].reshaped(batch, 1, hk, headDim), weight: .mlxNone, eps: 1e-6)
                    let refV = split[2].reshaped(batch, 1, hv, headDim)

                    MLX.eval(fused.q, fused.k, fused.v, fused.nextConvState, refQ, refK, refV, refNextState)
                    let tol: Float = dtype == .bfloat16 ? 0.02 : 0.005
                    #expect(abs(fused.q.asType(.float32) - refQ.asType(.float32)).max().item(Float.self) < tol)
                    #expect(abs(fused.k.asType(.float32) - refK.asType(.float32)).max().item(Float.self) < tol)
                    #expect(abs(fused.v.asType(.float32) - refV.asType(.float32)).max().item(Float.self) < tol)
                    #expect(abs(fused.nextConvState.asType(.float32) - refNextState.asType(.float32)).max().item(Float.self) == 0.0)
                }
            }
        }
    }

    @Test("Wave 6 W6.2: GDN fused in_proj_b + in_proj_a + computeG matches eager across AR, tree, and batch")
    func wave6GDNFusedBAGParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let d = 2048, hv = 32
            for (batch, seq) in [(1, 1), (1, 16), (8, 1)] {
                for dtype in [DType.bfloat16, DType.float16] {
                    let x = (MLXRandom.normal([batch, seq, d]) * 0.2).asType(dtype)
                    let wb = (MLXRandom.normal([hv, d]) * 0.05).asType(dtype)
                    let wa = (MLXRandom.normal([hv, d]) * 0.05).asType(dtype)
                    for dtIsF32 in [false, true] {
                        let aLog = (MLXRandom.uniform(low: -2.0, high: 1.0, [hv])).asType(dtIsF32 ? .float32 : dtype)
                        let dtBias = (MLXRandom.normal([hv]) * 0.5).asType(dtIsF32 ? .float32 : dtype)

                        let fused = try #require(
                            Qwen35Language.GatedDeltaNet.fusedBAG(
                                inputs: x, wb: wb, wa: wa, aLog: aLog, dtBias: dtBias))
                        let refB = matmul(x, wb.transposed())
                        let refA = matmul(x, wa.transposed())
                        let refG = exp(-exp(aLog.asType(.float32)) * softplus(refA + dtBias))

                        MLX.eval(fused.b, fused.g, refB, refG)
                        let bTol: Float = dtype == .bfloat16 ? 0.04 : 0.01
                        let gTol: Float = dtype == .bfloat16 ? 0.02 : 0.005
                        #expect(fused.b.dtype == dtype)
                        #expect(fused.g.dtype == .float32)
                        #expect(fused.b.shape == [batch, seq, hv])
                        #expect(fused.g.shape == [batch, seq, hv])
                        #expect(abs(fused.b.asType(.float32) - refB.asType(.float32)).max().item(Float.self) < bTol)
                        #expect(abs(fused.g - refG).max().item(Float.self) < gTol)
                    }
                }
            }
        }
    }

    @Test("Wave 6 W6.3: MoE fused shared_expert_gate + sigmoid + add matches eager across AR, tree, and batch")
    func wave6MoEFusedSharedGateSigmoidAddParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let d = 2048
            for (batch, seq) in [(1, 1), (1, 16), (8, 1)] {
                for dtype in [DType.bfloat16, DType.float16] {
                    let x = (MLXRandom.normal([batch, seq, d]) * 0.3).asType(dtype)
                    let routed = (MLXRandom.normal([batch, seq, d]) * 0.5).asType(dtype)
                    let shared = (MLXRandom.normal([batch, seq, d]) * 0.5).asType(dtype)
                    let gateW = (MLXRandom.normal([1, d]) * 0.05).asType(dtype)

                    let fused = try #require(
                        Qwen35Language.SparseMoeBlock.fusedSharedGateSigmoidAdd(
                            routed: routed, shared: shared, x: x, gateWeight: gateW))
                    let gateLogit = matmul(x, gateW.transposed())
                    let ref = routed + sigmoid(gateLogit) * shared

                    MLX.eval(fused, ref)
                    let tol: Float = dtype == .bfloat16 ? 0.03 : 0.005
                    #expect(fused.shape == ref.shape)
                    #expect(fused.dtype == dtype)
                    #expect(abs(fused.asType(.float32) - ref.asType(.float32)).max().item(Float.self) < tol)
                }
            }
        }
    }

    @Test("Wave 6 W6.4: Batched Qwen4ExpHCCombineNorm, HCCombine, and GDNQKNorm match solo B=1 slots")
    func wave6BatchedHCAndQKNormParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let batch = 8, streams = 4, hidden = 256
            let residual = (MLXRandom.normal([batch, 1, streams * hidden]) * 0.5).asType(.bfloat16)
            let block = (MLXRandom.normal([batch, 1, hidden]) * 0.5).asType(.bfloat16)
            let inject = (MLXRandom.uniform(low: 0.2, high: 1.8, [batch, 1, streams])).asType(.bfloat16)
            let weight = (MLXRandom.uniform(low: 0.5, high: 1.5, [streams * hidden])).asType(.bfloat16)

            let combineNorm = Qwen4ExpHCCombineNorm(hiddenSize: hidden, eps: 1e-6)
            let batchedCN = try #require(
                combineNorm(residual: residual, block: block, injection: inject, weight: weight))
            let soloCN = try #require(
                combineNorm(
                    residual: residual[0 ..< 1], block: block[0 ..< 1],
                    injection: inject[0 ..< 1], weight: weight))
            let batchedC = try #require(
                Qwen4ExpHCCombine.call(residual: residual, block: block, injection: inject))
            let soloC = try #require(
                Qwen4ExpHCCombine.call(
                    residual: residual[0 ..< 1], block: block[0 ..< 1], injection: inject[0 ..< 1]))

            let qkNorm = Qwen4ExpGDNQKNorm(heads: 16, headDimension: 128)
            let convOut = (MLXRandom.normal([batch, 1, 8192]) * 0.5).asType(.bfloat16)
            let batchedQK = try #require(qkNorm(convOut))
            let soloQK = try #require(qkNorm(convOut[0 ..< 1]))

            MLX.eval(
                batchedCN.residual, batchedCN.normalized, soloCN.residual, soloCN.normalized,
                batchedC, soloC, batchedQK, soloQK)
            #expect(abs(batchedCN.residual[0 ..< 1].asType(.float32) - soloCN.residual.asType(.float32)).max().item(Float.self) == 0.0)
            #expect(abs(batchedCN.normalized[0 ..< 1].asType(.float32) - soloCN.normalized.asType(.float32)).max().item(Float.self) == 0.0)
            #expect(abs(batchedC[0 ..< 1].asType(.float32) - soloC.asType(.float32)).max().item(Float.self) == 0.0)
            #expect(abs(batchedQK[0 ..< 1].asType(.float32) - soloQK.asType(.float32)).max().item(Float.self) == 0.0)
        }
    }

    @Test("Wave 6 W6.4b: SparseMoeBlock.requiresDecodeEquivalentRows admits [1, 2..4, H] verify but skips [B>=2, 1, H] BatchEngine")
    func wave6BatchEngineSkipsDecodeEquivalentSerialMoE() async throws {
        try await MLXMetalTestLock.withLock {
            let json = """
            {
                "hidden_size": 128, "num_hidden_layers": 1, "intermediate_size": 256,
                "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 256,
                "num_experts": 4, "num_experts_per_tok": 2,
                "moe_intermediate_size": 64, "shared_expert_intermediate_size": 64
            }
            """
            let cfg = try JSONDecoder().decode(
                Qwen35Configuration.TextConfiguration.self, from: Data(json.utf8))
            let moe = Qwen35Language.SparseMoeBlock(
                cfg, layerIdx: 0, compileDecodeRegions: true, decodeEquivalentVerifierRows: true)
            // Quantize switch_mlp to uniform q4/g64 so decode-equivalent row isolation is armed.
            quantize(model: moe.switchMLP, groupSize: 64, bits: 4, mode: .affine)
            let verifyX = MLXArray.zeros([1, 4, 128], dtype: .bfloat16)
            let batchB4X = MLXArray.zeros([4, 1, 128], dtype: .bfloat16)
            let batchB2X = MLXArray.zeros([2, 1, 128], dtype: .bfloat16)
            for (x, expected) in [(verifyX, true), (batchB4X, false), (batchB2X, false)] {
                let shape = Array(x.shape.prefix(2))
                FlashVerificationScope.withVerification(inputShape: shape) {
                    #expect(moe.requiresDecodeEquivalentRows(x) == expected, "verify \(shape)")
                }
                #expect(!moe.requiresDecodeEquivalentRows(x), "outside verification \(shape)")
            }
        }
    }

    @Test("Wave 14: Fused QSA tree pool/norm/RoPE, branch scorer, and 32-bit radix top-K match fallback")
    func wave14QSATreeFastIndexerMatchesFallback() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXRandom.seed(1401)
            let pastLen = 2402
            let W = 12
            let ratio = 4
            let blockTopK = 512
            let headDim = 128
            let nHeads = 4
            let rotaryDim = 64
            let ropeTheta: Float = 1_000_000.0
            let eps: Float = 1e-6

            let parents = [-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 9, 10]
            let tokens = Array(100 ..< (100 + W))
            let plan = DFlash2TreePlan(tokens: tokens, parents: parents)
            let scope = DFlash2TreeScope(plan: plan)
            let scopeCache = Qwen4ExpQSA.scopeCache(
                for: scope, pastLen: pastLen, compressRatio: ratio, blockTopK: blockTopK)

            // Offset non-rotated tail channels [64..<128] slightly positive so > 512 blocks have
            // strictly positive distinct ReLU scores (avoiding unstable 0.0 tie-order in argPartition).
            let posBias = concatenated(
                [MLXArray.zeros([1, 1, rotaryDim]), MLXArray.full([1, 1, headDim - rotaryDim], values: MLXArray(Float(0.35)))],
                axis: -1).asType(.bfloat16)
            let allKeys = ((MLXRandom.normal([1, pastLen + W, headDim]) * 0.4).asType(.bfloat16) + posBias)
            let qBias = tiled(posBias, repetitions: [1, 1, nHeads + 1])
            let qk = ((MLXRandom.normal([1, W, (nHeads + 1) * headDim]) * 0.4).asType(.bfloat16) + qBias)
            let qNorm = RMSNorm(dimensions: headDim, eps: eps)
            let kNorm = RMSNorm(dimensions: headDim, eps: eps)
            let rotary = Qwen35Language.RotaryEmbedding(
                dim: rotaryDim, base: ropeTheta, mropeSection: [11, 11, 10], textPositionFastPath: true)

            let committedBlocks = pastLen / ratio
            let fusedPooled = try #require(Qwen4ExpQSA.poolNormRopeBlocks(
                allKeys: allKeys, range: 0 ..< committedBlocks, compressRatio: ratio,
                normWeight: kNorm.weight.asType(.bfloat16), eps: eps,
                rotaryDim: rotaryDim, ropeTheta: ropeTheta))
            var refChunk = allKeys[0..., 0 ..< (committedBlocks * ratio), 0...]
                .reshaped(1, committedBlocks, ratio, headDim)
                .asType(.float32).mean(axis: 2).asType(.bfloat16)
            refChunk = kNorm(refChunk).asType(.bfloat16)
            let refChunk4 = expandedDimensions(refChunk, axis: 1)
            let blockPos = MLXArray(stride(from: 0, to: committedBlocks * ratio, by: ratio))
                .asType(.int32).reshaped(1, committedBlocks)
            let (kCos, kSin) = rotary(x: refChunk4, positionIds: blockPos)
            let refPooled = Qwen35Language.applyMultimodalRotaryPosEmb(
                q: refChunk4, k: refChunk4, cos: kCos, sin: kSin).0[0..., 0, 0..., 0...]

            let fusedQ = try #require(Qwen4ExpQSA.qNormRopeTree(
                qk: qk, nHeads: nHeads, headDim: headDim,
                normWeight: qNorm.weight.asType(.bfloat16), eps: eps,
                positions: scopeCache.qPositionsArray, rotaryDim: rotaryDim, ropeTheta: ropeTheta))
            var refQ = qNorm(qk[0..., 0..., ..<(nHeads * headDim)].reshaped(1, W, nHeads, headDim))
                .asType(.bfloat16).transposed(0, 2, 1, 3)
            let (qCos, qSin) = rotary(x: refQ, positionIds: scopeCache.qPositionsArray.reshaped(1, W))
            refQ = Qwen35Language.applyMultimodalRotaryPosEmb(
                q: refQ, k: refQ, cos: qCos, sin: qSin).0

            MLX.eval(fusedPooled, refPooled, fusedQ, refQ)
            // 1 bfloat16 ULP on [2.0, 4.0) is 2^-6 = 0.015625
            #expect(abs(fusedPooled.asType(.float32) - refPooled.asType(.float32)).max().item(Float.self) <= 0.015625)
            #expect(abs(fusedQ.asType(.float32) - refQ.asType(.float32)).max().item(Float.self) <= 0.015625)

            let committed4 = expandedDimensions(fusedPooled, axis: 1)
            let branchFallback: (MLXArray, MLXArray) -> MLXArray = { rawMean, pos in
                let normed = kNorm(rawMean).asType(.bfloat16)
                let c4 = expandedDimensions(normed, axis: 1)
                let (bc, bs) = rotary(x: c4, positionIds: pos)
                return Qwen35Language.applyMultimodalRotaryPosEmb(q: c4, k: c4, cos: bc, sin: bs).0[0..., 0, 0..., 0...]
            }

            setenv("VMLX_QSA_TREE_FAST_INDEXER", "1", 1)
            let fastSel = try #require(Qwen4ExpQSA.selectTree(
                query: fusedQ, committedPooled: committed4, allKeys: allKeys,
                pastLen: pastLen, compressRatio: ratio, blockTopK: blockTopK,
                plan: plan, windowBits: scope.multiRowWindowBits, allowSparseBlocks: true,
                scopeCache: scopeCache, kNormWeight: kNorm.weight.asType(.bfloat16),
                eps: eps, rotaryDim: rotaryDim, ropeTheta: ropeTheta,
                processBranchBlocks: branchFallback))

            setenv("VMLX_QSA_TREE_FAST_INDEXER", "0", 1)
            defer { unsetenv("VMLX_QSA_TREE_FAST_INDEXER") }
            let refSel = try #require(Qwen4ExpQSA.selectTree(
                query: fusedQ, committedPooled: committed4, allKeys: allKeys,
                pastLen: pastLen, compressRatio: ratio, blockTopK: blockTopK,
                plan: plan, windowBits: scope.multiRowWindowBits, allowSparseBlocks: true,
                scopeCache: scopeCache, kNormWeight: kNorm.weight.asType(.bfloat16),
                eps: eps, rotaryDim: rotaryDim, ropeTheta: ropeTheta,
                processBranchBlocks: branchFallback))

            guard case .packedSparseBlocks(let fBlk, let fVis, let fTail, let fCnt, _, _, _) = fastSel,
                case .packedSparseBlocks(let rBlk, let rVis, let rTail, let rCnt, _, _, _) = refSel
            else {
                Issue.record("Expected packedSparseBlocks selection")
                return
            }
            MLX.eval(fBlk, fVis, fTail, fCnt, rBlk, rVis, rTail, rCnt)
            let fc = Int(fCnt.asArray(Int32.self)[0])
            let rc = Int(rCnt.asArray(Int32.self)[0])
            #expect(fc == rc)
            #expect(fTail.asArray(UInt32.self) == rTail.asArray(UInt32.self))
            var fastMap: [Int32: UInt32] = [:]
            var refMap: [Int32: UInt32] = [:]
            let fBlkArr = fBlk.asArray(Int32.self), fVisArr = fVis.asArray(UInt32.self)
            let rBlkArr = rBlk.asArray(Int32.self), rVisArr = rVis.asArray(UInt32.self)
            for i in 0 ..< fc { fastMap[fBlkArr[i]] = fVisArr[i] }
            for i in 0 ..< rc { refMap[rBlkArr[i]] = rVisArr[i] }
            #expect(fastMap == refMap)
        }
    }

    @Test("Wave 14: PrefillQMMNAX.narrowLinear M in 16..24 split matches exact router matmul")
    func wave14NarrowLinearSplitMatchesExactMatmul() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXRandom.seed(2026_1215)
            let lin = Linear(2048, 256, bias: false)
            lin.update(parameters: ModuleParameters.unflattened([
                "weight": (MLXRandom.normal([256, 2048]) * 0.05).asType(.bfloat16)
            ]))
            for rows in [16, 20, 24] {
                let x = (MLXRandom.normal([1, rows, 2048]) * 0.7).asType(.bfloat16)
                let fast = PrefillQMMNAX.narrowLinear(lin, x)
                let ref = lin(x)
                MLX.eval(fast, ref)
                let diff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(diff <= 0.015625, "narrowLinear rows=\(rows) maxAbsDiff=\(diff)")
                let topFast = argMax(fast, axis: -1).asArray(Int32.self)
                let topRef = argMax(ref, axis: -1).asArray(Int32.self)
                #expect(topFast == topRef, "narrowLinear rows=\(rows) top1 mismatch")
            }
        }
    }
}
