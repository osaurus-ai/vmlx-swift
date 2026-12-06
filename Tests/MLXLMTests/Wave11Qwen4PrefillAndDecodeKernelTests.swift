// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 11 Prefill NAX, Macro-Batched QSA, TG-SRAM GDN, SwitchGLU Reduce & DFlash2 Penalties", .serialized)
struct Wave11Qwen4PrefillAndDecodeKernelTests {

    @Test("PrefillQMMNAX dense mixed bf16 x f16-scales matches FP32 reference across 4/8-bit, g64/g128, even/odd M & N")
    func testPrefillQMMNAXDenseParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(11001)
                for bits in [4, 6, 8] {
                    for groupSize in [64, 128] {
                        for (m, n, k) in [(8, 128, 256), (16, 192, 256), (64, 128, 256), (73, 192, 256)] {
                            let wF = (MLXRandom.normal([n, k]) * 0.2).asType(.bfloat16)
                            let (qw, sBF, bBF) = quantized(
                                wF, groupSize: groupSize, bits: bits, mode: .affine)
                            let sF16 = sBF.asType(.float16)
                            let bF16 = bBF!.asType(.float16)
                            let x = (MLXRandom.normal([1, m, k]) * 0.5).asType(.bfloat16)
                            eval(qw, sF16, bF16, x)

                            let got = PrefillQMMNAX.matmul(
                                x, weight: qw, scales: sF16, biases: bF16,
                                groupSize: groupSize, bits: bits, minRows: 2)
                            let actual = try #require(got)
                            let deq = dequantized(
                                qw, scales: sF16, biases: bF16,
                                groupSize: groupSize, bits: bits, mode: .affine)
                            let ref = matmul(x.asType(.float32), deq.asType(.float32).T)
                            eval(actual, ref)
                            #expect(actual.dtype == .bfloat16)
                            #expect(actual.shape == [1, m, n])
                            let maxDiff = MLX.abs(actual.asType(.float32) - ref).max().item(Float.self)
                            #expect(
                                maxDiff < 0.25,
                                "PrefillQMMNAX bits=\(bits) g=\(groupSize) M=\(m) N=\(n) maxDiff=\(maxDiff)")
                        }
                    }
                }
            }
        #endif
    }

    @Test("SwitchGLU.callReduced matches eager SwitchGLU weighted reduction for both NAX prefill and multi-row verify")
    func testSwitchGLUCallReducedParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(11002)
                let experts = 16
                let inputDim = 256
                let expertDim = 256
                let routes = 8
                for limit in [Float?.none, Float?(7.0)] {
                    let activation: SwitchGLUActivation = limit.map { .swiGLU(limit: $0) } ?? .silu
                    let glu = SwitchGLU(
                        inputDims: inputDim, hiddenDims: expertDim, numExperts: experts,
                        activation: activation, allowFusedGateUpCache: false, swigluLimit: limit)
                    func makeQSwitch(inD: Int, outD: Int) -> QuantizedSwitchLinear {
                        let w = (MLXRandom.normal([experts, outD, inD]) * 0.15).asType(.bfloat16)
                        let (qw, s, b) = quantized(w, groupSize: 64, bits: 4, mode: .affine)
                        return QuantizedSwitchLinear(
                            inputDims: inD, outputDims: outD, numExperts: experts,
                            weight: qw, bias: nil,
                            scales: s.asType(.float16), biases: b!.asType(.float16),
                            groupSize: 64, bits: 4, mode: .affine)
                    }
                    glu.update(
                        modules: ModuleChildren(values: [
                            "gate_proj": .value(makeQSwitch(inD: inputDim, outD: expertDim)),
                            "up_proj": .value(makeQSwitch(inD: inputDim, outD: expertDim)),
                            "down_proj": .value(makeQSwitch(inD: expertDim, outD: inputDim)),
                        ]))

                    // rows=4  -> 32 routed tokens (DedupAffineMoE v2 verify path)
                    // rows=12 -> 96 routed tokens (DedupAffineMoE v2 verify path)
                    // rows=48 -> 384 routed tokens (lazy BF16 scales + gather_qmm_rhs_nax prefill path)
                    for rows in [4, 12, 48] {
                        let x = (MLXRandom.normal([1, rows, inputDim]) * 0.4).asType(.bfloat16)
                        let routerLogits = MLXRandom.normal([1, rows, experts])
                        let probs = softmax(routerLogits, axis: -1, precise: true)
                        let kth = experts - routes
                        let inds = argPartition(probs, kth: kth, axis: -1)[.ellipsis, kth...].asType(.uint32)
                        var scores = takeAlong(probs, inds, axis: -1)
                        scores = (scores / scores.sum(axis: -1, keepDims: true)).asType(.bfloat16)
                        eval(x, inds, scores)

                        let refRouted = glu(x, inds)
                        let ref = (refRouted * scores[.ellipsis, .newAxis]).sum(axis: -2)
                        let got = try #require(glu.callReduced(x, indices: inds, scores: scores))
                        eval(ref, got)
                        #expect(got.dtype == .bfloat16)
                        #expect(got.shape == ref.shape)
                        let maxDiff = MLX.abs(got.asType(.float32) - ref.asType(.float32))
                            .max().item(Float.self)
                        #expect(
                            maxDiff < 0.08,
                            "SwitchGLU.callReduced rows=\(rows) limit=\(String(describing: limit)) maxDiff=\(maxDiff)")
                    }
                }
            }
        #endif
    }

    @Test("Macro-batched single-pass sparse QSA prefill matches dense selectedTokenMask SDPA across sparse & boundary tiles")
    func testMacroBatchedSparseQSAPrefillParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(11003)
                let ratio = 4
                let blockTopK = 32  // 128-token budget
                let hIdx = 4, dIdx = 64

                // Cover pure-sparse (past=2560, D=128 & D=256, even & odd M) AND dense->sparse boundary crossing (past=100, M=64)
                let cases: [(past: Int, seqLen: Int, hq: Int, hkv: Int, headDim: Int)] = [
                    (2560, 32, 8, 2, 128),
                    (2560, 53, 8, 2, 128),
                    (2560, 48, 16, 2, 256),
                    (100, 64, 8, 2, 128),
                ]
                for c in cases {
                    let total = c.past + c.seqLen
                    let blocks = total / ratio
                    let scale = 1.0 / sqrt(Float(c.headDim))
                    let q = (MLXRandom.normal([1, c.hq, c.seqLen, c.headDim]) * 0.25).asType(.bfloat16)
                    let k = (MLXRandom.normal([1, c.hkv, total, c.headDim]) * 0.25).asType(.bfloat16)
                    let v = (MLXRandom.normal([1, c.hkv, total, c.headDim]) * 0.25).asType(.bfloat16)
                    let idxQ = (MLXRandom.normal([1, hIdx, c.seqLen, dIdx]) * 0.5).asType(.bfloat16)
                    let pooled = (MLXRandom.normal([1, 1, blocks, dIdx]) * 0.5).asType(.bfloat16)
                    eval(q, k, v, idxQ, pooled)

                    let refMask = try #require(Qwen4ExpQSA.selectedTokenMask(
                        query: idxQ, pooledKeys: pooled, pastLen: c.past,
                        compressRatio: ratio, blockTopK: blockTopK, keyLen: total))
                    let refOut = MLXFast.scaledDotProductAttention(
                        queries: q, keys: k, values: v, scale: scale, mask: .array(refMask))

                    for tileRows in [4, 8, 16] {
                        let packed = try #require(Qwen4ExpQSA.selectPrefillMacroBatch(
                            query: idxQ, pooledKeys: pooled, pastLen: c.past,
                            compressRatio: ratio, blockTopK: blockTopK, keyLen: total,
                            tileRows: tileRows))
                        let gotOut = MultiRowDecodeAttention.attendSparseQSAPrefill(
                            queries: q, keys: k, values: v, scale: scale,
                            activeBlocks: packed.activeBlocks, activeVis: packed.activeVis,
                            tailVis: packed.tailVis, tileMeta: packed.tileMeta,
                            activeCap: packed.activeCap, maxTailLen: packed.maxTailLen,
                            compressRatio: packed.ratio, numTiles: packed.numTiles,
                            tileRows: packed.tileRows)
                        eval(refOut, gotOut)
                        #expect(gotOut.shape == refOut.shape)
                        let maxDiff = MLX.abs(gotOut.asType(.float32) - refOut.asType(.float32))
                            .max().item(Float.self)
                        #expect(
                            maxDiff < 0.03,
                            "Macro-batched QSA prefill past=\(c.past) S=\(c.seqLen) D=\(c.headDim) BQ=\(tileRows) maxDiff=\(maxDiff)")
                    }
                }
            }
        #endif
    }

    @Test("TG-SRAM tiled GDN prefill matches vlmGatedDeltaKernel on even and non-multiple-of-16 lengths")
    func testTGSRAMTiledGDNPrefillParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXMetalTestLock.withLock {
                MLXRandom.seed(11004)
                let b = 1, hk = 4, hv = 8, dk = 128, dv = 64
                for dtype in [DType.bfloat16, DType.float16] {
                    for seqLen in [48, 53] {
                        let q = (MLXRandom.normal([b, seqLen, hk, dk]) * 0.25).asType(dtype)
                        let k = (MLXRandom.normal([b, seqLen, hk, dk]) * 0.25).asType(dtype)
                        let v = (MLXRandom.normal([b, seqLen, hv, dv]) * 0.25).asType(dtype)
                        let g = MLX.exp(-MLX.abs(MLXRandom.normal([b, seqLen, hv]) * 0.1)).asType(.float32)
                        let betaLogits = (MLXRandom.normal([b, seqLen, hv]) * 0.5).asType(dtype)
                        let state = (MLXRandom.normal([b, hv, dv, dk]) * 0.1).asType(.float32)
                        eval(q, k, v, g, betaLogits, state)

                        let (tiled, serial) = Qwen35CausalPrefillMask.testCompareGDNPrefillTiled(
                            q: q, k: k, v: v, g: g, b: betaLogits, state: state)
                        eval(tiled.0, tiled.1, serial.0, serial.1)
                        let yAbs = MLX.abs(tiled.0.asType(.float32) - serial.0.asType(.float32))
                        let yDiff = yAbs.max().item(Float.self)
                        let yMean = yAbs.mean().item(Float.self)
                        let sDiff = MLX.abs(tiled.1 - serial.1).max().item(Float.self)
                        let yTol: Float = dtype == .bfloat16 ? 2e-2 : 2e-3
                        #expect(yDiff < yTol, "GDN tiled yDiff=\(yDiff) yMean=\(yMean) dtype=\(dtype) T=\(seqLen)")
                        #expect(yMean < 1e-4, "GDN tiled yMean=\(yMean) dtype=\(dtype) T=\(seqLen)")
                        #expect(sDiff < 1e-4, "GDN tiled sDiff=\(sDiff) dtype=\(dtype) T=\(seqLen)")
                    }
                }
            }
        #endif
    }

    @Test("gatherSortWithOrder invertPermutation produces exact scatterUnsort round-trip")
    func testInvertPermutationParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXMetalTestLock.withLock {
                MLXRandom.seed(11005)
                for rows in [8, 32, 256] {
                    let routes = 8
                    let d = 16
                    let x = MLXRandom.normal([1, rows, 1, 1, d]).asType(.bfloat16)
                    let idx = MLXRandom.randInt(low: 0, high: 64, [1, rows, routes]).asType(.uint32)
                    let sorted = gatherSortWithOrder(x: x, indices: idx)
                    let refInv = argSort(sorted.order)
                    eval(sorted.inverseOrder, refInv)
                    let eq = MLX.all(MLX.equal(sorted.inverseOrder, refInv)).item(Bool.self)
                    #expect(eq, "invertPermutation mismatch at rows=\(rows)")
                }
            }
        #endif
    }

    @Test("DFlash2Kernels.applyStepPenalties matches applyPenalties bit-for-bit across burst depths")
    func testDFlash2StepPenaltiesParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXMetalTestLock.withLock {
                MLXRandom.seed(11006)
                let vocab = 1024
                let logits = MLXRandom.normal([1, 1, vocab]).asType(.bfloat16)
                var presArr = [UInt8](repeating: 0, count: vocab)
                for id in [3, 17, 42, 511, 999] { presArr[id] = 1 }
                let presMask = MLXArray(presArr)
                let repWindow: [Int32] = [10, 20, 30, 42, 100]
                let extra: [Int32] = [5, 77, 300]
                let extraArr = MLXArray(extra)

                // Compare step penalties (extra=[5, 77, 300]) against tree applyPenalties on 4-node chain
                let blockTokens = MLXArray([Int32(0), 5, 77, 300])
                let parents = [-1, 0, 1, 2]
                let chainLogits = concatenated([logits, logits, logits, logits], axis: 1)
                let refAll = DFlash2Kernels.applyPenalties(
                    logits: chainLogits, presenceMask: presMask,
                    repWindow: repWindow, repWindowCapacity: 6,
                    blockTokens: blockTokens, parents: parents,
                    presencePenalty: 1.5, repetitionPenalty: 1.2)
                let refRow3 = refAll[0..., 3 ..< 4, 0...]

                let got = DFlash2Kernels.applyStepPenalties(
                    logits: logits, presenceMask: presMask,
                    repWindow: repWindow, repWindowCapacity: 6,
                    extraTokens: extraArr, extraCount: extra.count,
                    presencePenalty: 1.5, repetitionPenalty: 1.2)
                eval(refRow3, got)
                let maxDiff = MLX.abs(got - refRow3).max().item(Float.self)
                #expect(maxDiff == 0, "applyStepPenalties diverged from applyPenalties: maxDiff=\(maxDiff)")
            }
        #endif
    }

    @Test("DFlash2Kernels.applyDraftPenalties maps active-vocab subset columns to real token IDs")
    func testDFlash2DraftPenaltiesSubsetMapping() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXMetalTestLock.withLock {
                let fullV = 100
                let prefixCount = 40
                let suffixStart = 80  // active vocab = [0..39] U [80..99] -> vDraft = 60
                let vDraft = 60
                let logits = MLXArray.ones([1, 2, vDraft], type: Float.self) * 4.0
                var presArr = [UInt8](repeating: 0, count: fullV)
                presArr[5] = 1     // in prefix -> col 5
                presArr[85] = 1    // in suffix -> col 40 + (85 - 80) = 45
                presArr[50] = 1    // outside active vocab -> should not affect any col
                let presMask = MLXArray(presArr)

                let out = DFlash2Kernels.applyDraftPenalties(
                    logits: logits, presenceMask: presMask,
                    repWindow: [Int32(82)], repWindowCapacity: 8,
                    presencePenalty: 1.5, repetitionPenalty: 2.0,
                    activeVocabSplit: (prefixCount: prefixCount, suffixStart: suffixStart))
                eval(out)
                let row0 = out[0, 0].asArray(Float.self)
                #expect(abs(row0[5] - 2.5) < 1e-4)      // 4.0 - 1.5
                #expect(abs(row0[45] - 2.5) < 1e-4)     // 4.0 - 1.5 (real token 85)
                #expect(abs(row0[42] - 2.0) < 1e-4)     // 4.0 / 2.0 (real token 82 in repWindow)
                #expect(abs(row0[10] - 4.0) < 1e-4)     // untouched
                #expect(abs(row0[50] - 4.0) < 1e-4)     // real token 90, untouched
            }
        #endif
    }

    @Test("Zero-atomic radix top-K is bitwise deterministic under ReLU zero-score ties")
    func testRadixTopKZeroTieDeterminism() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                // Negative queries against positive keys produce exact 0.0 ReLU scores across
                // all 600 blocks, forcing boundary ties that must resolve deterministically.
                let past = 2400
                let seqLen = 32
                let ratio = 4
                let blockTopK = 32
                let total = past + seqLen
                let blocks = total / ratio
                let idxQ = (-MLXArray.ones([1, 4, seqLen, 64])).asType(.bfloat16)
                let pooled = MLXArray.ones([1, 1, blocks, 64]).asType(.bfloat16)
                eval(idxQ, pooled)

                let first = try #require(Qwen4ExpQSA.selectPrefillMacroBatch(
                    query: idxQ, pooledKeys: pooled, pastLen: past,
                    compressRatio: ratio, blockTopK: blockTopK, keyLen: total, tileRows: 4))
                let second = try #require(Qwen4ExpQSA.selectPrefillMacroBatch(
                    query: idxQ, pooledKeys: pooled, pastLen: past,
                    compressRatio: ratio, blockTopK: blockTopK, keyLen: total, tileRows: 4))
                eval(
                    first.activeBlocks, first.activeVis, first.tileMeta,
                    second.activeBlocks, second.activeVis, second.tileMeta)
                let meta1 = first.tileMeta.asArray(Int32.self)
                let meta2 = second.tileMeta.asArray(Int32.self)
                #expect(meta1 == meta2)
                for tile in 0 ..< first.numTiles {
                    let cnt = Int(meta1[tile * 4])
                    #expect(cnt == blockTopK)
                    let b1 = first.activeBlocks[tile, ..<cnt].asArray(Int32.self)
                    let v1 = first.activeVis[tile, ..<cnt].asArray(UInt32.self)
                    let b2 = second.activeBlocks[tile, ..<cnt].asArray(Int32.self)
                    let v2 = second.activeVis[tile, ..<cnt].asArray(UInt32.self)
                    let map1 = Dictionary(uniqueKeysWithValues: zip(b1, v1))
                    let map2 = Dictionary(uniqueKeysWithValues: zip(b2, v2))
                    #expect(map1 == map2)
                    // Under NO_NAX=1 argPartition tie order may differ from ascending radix,
                    // so assert exact run-to-run determinism everywhere and ascending 0..<K on NAX.
                    if LaneQMM.available() {
                        #expect(Set(b1) == Set((0 ..< Int32(blockTopK))))
                    }
                }
            }
        #endif
    }
}
