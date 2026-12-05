// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 10D 1M Chunked Sparse QSA Prefill, M1-M4 Metal 3 Vector Staging & Persistent BatchKVCache", .serialized)
struct Wave10DQSAPrefillMetal3BatchTests {

    @Test("Chunked BQ=16 O(budget) sparse QSA prefill matches dense selectedTokenMask SDPA on even and odd chunk lengths")
    func testChunkedSparseQSAPrefillParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(10400)
                let past = 2560
                let ratio = 4
                let blockTopK = 32  // 128-token budget -> well below 2560 so every row is sparse!
                let hq = 8, hkv = 2, headDim = 128, hIdx = 4, dIdx = 64
                let scale = 1.0 / sqrt(Float(headDim))

                for seqLen in [32, 37] {
                    let total = past + seqLen
                    let blocks = total / ratio
                    let q = (MLXRandom.normal([1, hq, seqLen, headDim]) * 0.25).asType(.bfloat16)
                    let k = (MLXRandom.normal([1, hkv, total, headDim]) * 0.25).asType(.bfloat16)
                    let v = (MLXRandom.normal([1, hkv, total, headDim]) * 0.25).asType(.bfloat16)
                    let idxQ = (MLXRandom.normal([1, hIdx, seqLen, dIdx]) * 0.5).asType(.bfloat16)
                    let pooled = (MLXRandom.normal([1, 1, blocks, dIdx]) * 0.5).asType(.bfloat16)
                    eval(q, k, v, idxQ, pooled)

                    // Reference: dense boolean [1, 1, seqLen, total] mask + SDPA
                    let refMask = try #require(Qwen4ExpQSA.selectedTokenMask(
                        query: idxQ, pooledKeys: pooled, pastLen: past,
                        compressRatio: ratio, blockTopK: blockTopK, keyLen: total))
                    let refOut = MLXFast.scaledDotProductAttention(
                        queries: q, keys: k, values: v, scale: scale, mask: .array(refMask))

                    // Wave 10D chunked BQ=16 O(budget) sparse prefill (zero [1, 1, seqLen, total] mask!)
                    var chunks: [MLXArray] = []
                    for q0 in stride(from: 0, to: seqLen, by: 16) {
                        let q1 = min(q0 + 16, seqLen)
                        let subLen = q1 - q0
                        let subQ = q[0..., 0..., q0 ..< q1, 0...]
                        let subIdxQ = idxQ[0..., 0..., q0 ..< q1, 0...]
                        let subSel = Qwen4ExpQSA.select(
                            query: subIdxQ, pooledKeys: pooled,
                            pastLen: past + q0, compressRatio: ratio,
                            blockTopK: blockTopK, keyLen: total,
                            allowSparseBlocks: subLen >= 2)
                        if subLen >= 2,
                            case .packedSparseBlocks(
                                let activeBlocks, let activeVis, let tailVis, let activeCount,
                                let tailStart, let r, let tailLen)? = subSel
                        {
                            chunks.append(MultiRowDecodeAttention.attendSparseQSA(
                                queries: subQ, keys: k, values: v, scale: scale,
                                activeBlocks: activeBlocks, activeVis: activeVis,
                                tailVis: tailVis, activeCount: activeCount,
                                tailStart: tailStart, compressRatio: r, tailLen: tailLen))
                        } else if subLen == 1, case .indices(let selIdx)? = subSel {
                            let gK = k[0..., 0..., selIdx, 0...]
                            let gV = v[0..., 0..., selIdx, 0...]
                            chunks.append(MLXFast.scaledDotProductAttention(
                                queries: subQ, keys: gK, values: gV, scale: scale, mask: .none))
                        } else {
                            Issue.record("Expected packedSparseBlocks or indices for subLen=\(subLen)")
                        }
                    }
                    let gotOut = concatenated(chunks, axis: 2)
                    eval(refOut, gotOut)
                    let maxDiff = MLX.abs(gotOut.asType(.float32) - refOut.asType(.float32))
                        .max().item(Float.self)
                    #expect(maxDiff < 0.02, "Chunked sparse QSA prefill S=\(seqLen) maxDiff=\(maxDiff)")
                }
            }
        #endif
    }

    @Test("Metal3LaneQMM vectorized A_sh staging matches quantizedMM across 4/6/8-bit and M=4/12")
    func testMetal3LaneQMMVectorStagingParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                MLXRandom.seed(10410)
                let k = 256, n = 128, groupSize = 64
                for bits in [4, 6, 8] {
                    let wF = (MLXRandom.normal([n, k]) * 0.2).asType(.bfloat16)
                    let (qw, scales, biases) = quantized(
                        wF, groupSize: groupSize, bits: bits, mode: .affine)
                    let qLin = QuantizedLinear(
                        weight: qw, bias: nil, scales: scales, biases: biases,
                        groupSize: groupSize, bits: bits, mode: .affine)
                    for m in [4, 12] {
                        let x = (MLXRandom.normal([1, m, k]) * 0.5).asType(.bfloat16)
                        let ref = qLin(x)
                        let got = try #require(Metal3LaneQMM.matmul(
                            x, weight: qw, scales: scales, biases: biases!,
                            bits: bits, groupSize: groupSize))
                        eval(ref, got)
                        let diff = MLX.abs(got.asType(.float32) - ref.asType(.float32))
                            .max().item(Float.self)
                        #expect(diff < 0.05, "Metal3LaneQMM bits=\(bits) M=\(m) maxDiff=\(diff)")
                    }
                }
            }
        #endif
    }

    @Test("Persistent BatchKVCache reuse stays offset-synchronized across consecutive B=4 decode steps")
    func testPersistentBatchKVCacheMultiStepConsistency() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            MLXMetalTestLock.withLock {
                MLXRandom.seed(10420)
                let slots = (0 ..< 4).map { _ in KVCacheSimple() }
                // Seed heterogeneous prefix lengths: 12, 24, 36, 48
                for (i, slot) in slots.enumerated() {
                    let len = (i + 1) * 12
                    let k = MLXRandom.normal([1, 2, len, 64]).asType(.bfloat16)
                    let v = MLXRandom.normal([1, 2, len, 64]).asType(.bfloat16)
                    _ = slot.update(keys: k, values: v)
                }
                let persistent = BatchKVCache(slotCaches: slots)
                for step in 1 ... 5 {
                    persistent.syncOffsetsFromSlots()
                    let q = MLXRandom.normal([4, 4, 1, 64]).asType(.bfloat16)
                    let k = MLXRandom.normal([4, 2, 1, 64]).asType(.bfloat16)
                    let v = MLXRandom.normal([4, 2, 1, 64]).asType(.bfloat16)
                    let out = persistent.attendZeroCopyDecode(
                        queries: q, keys: k, values: v, scale: 0.125, windowSize: nil)
                    eval(out)
                    #expect(out.shape == [4, 4, 1, 64])
                    for (i, slot) in slots.enumerated() {
                        #expect(slot.offset == (i + 1) * 12 + step)
                    }
                    #expect(persistent.offset == 48 + step)
                }
            }
        #endif
    }
}
