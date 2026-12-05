import Foundation
import MLX
import MLXFast
import MLXNN
import XCTest
@testable import MLXLMCommon
@testable import MLXVLM

final class Wave8CSparseQSABatchAndMoETests: XCTestCase {
    func testLinearQSAPackedSparseAttentionMatchesReferenceMask() throws {
        try MLXMetalTestLock.withLock {
            let ratio = 4
            let blockTopK = 8
            let dIdx = 32
            let hIdx = 4
            let hq = 8
            let hkv = 2
            let headDim = 128
            let scale = 1.0 / sqrt(Float(headDim))

            // Exercise both boundary-crossing (`pastLen = 32`, row 0 complete=8 <= blockTopK so
            // dense_mask != 0 while row 3 complete=9 > blockTopK) and pure-sparse long-context
            // (`pastLen = 200, 1024`, dense_mask == 0 O(W*K) compaction).
            for (pastLen, seqLen) in [(32, 4), (200, 4), (200, 8), (1024, 16)] {
                let keyLen = pastLen + seqLen
                let numBlocks = keyLen / ratio
                MLXRandom.seed(UInt64(pastLen * 31 + seqLen))

                let idxQ = (MLXRandom.normal([1, hIdx, seqLen, dIdx]) * 0.25).asType(.bfloat16)
                let pooledK = (MLXRandom.normal([1, 1, numBlocks, dIdx]) * 0.25).asType(.bfloat16)
                let q = (MLXRandom.normal([1, hq, seqLen, headDim]) * 0.25).asType(.bfloat16)
                let k = (MLXRandom.normal([1, hkv, keyLen, headDim]) * 0.25).asType(.bfloat16)
                let v = (MLXRandom.normal([1, hkv, keyLen, headDim]) * 0.25).asType(.bfloat16)

                guard case .packedSparseBlocks(
                    let activeBlocks, let activeVis, let tailVis, let activeCount,
                    let tailStart, let outRatio, let tailLen)? = Qwen4ExpQSA.select(
                        query: idxQ, pooledKeys: pooledK,
                        pastLen: pastLen, compressRatio: ratio,
                        blockTopK: blockTopK, keyLen: keyLen,
                        allowSparseBlocks: true)
                else {
                    XCTFail("Expected .packedSparseBlocks for pastLen=\(pastLen) seqLen=\(seqLen)")
                    return
                }

                // Pure-sparse long-context compaction allocates at most W * blockTopK entries,
                // never O(committedBlocks) at 1M context.
                if pastLen / ratio > blockTopK {
                    XCTAssertLessThanOrEqual(
                        activeBlocks.dim(0), seqLen * blockTopK,
                        "O(W*K) activeBlocks buffer must stay bounded independent of context length")
                }

                let packedOut = MultiRowDecodeAttention.attendSparseQSA(
                    queries: q, keys: k, values: v, scale: scale,
                    activeBlocks: activeBlocks, activeVis: activeVis,
                    tailVis: tailVis, activeCount: activeCount,
                    tailStart: tailStart, compressRatio: outRatio, tailLen: tailLen)

                guard case .mask(let refSparseMask)? = Qwen4ExpQSA.select(
                    query: idxQ, pooledKeys: pooledK,
                    pastLen: pastLen, compressRatio: ratio,
                    blockTopK: blockTopK, keyLen: keyLen,
                    allowSparseBlocks: false)
                else {
                    XCTFail("Expected reference .mask for pastLen=\(pastLen) seqLen=\(seqLen)")
                    return
                }
                let qPos = MLXArray.arange(pastLen, keyLen, dtype: .int32).reshaped(seqLen, 1)
                let kPos = MLXArray.arange(0, keyLen, dtype: .int32).reshaped(1, keyLen)
                let causal = MLX.lessEqual(kPos, qPos).reshaped(1, 1, seqLen, keyLen)
                let combinedMask = MLX.logicalAnd(causal, refSparseMask)
                let refOut = MLXFast.scaledDotProductAttention(
                    queries: q, keys: k, values: v, scale: scale, mask: .array(combinedMask))

                MLX.eval(packedOut, refOut)
                let maxDiff = MLX.abs(
                    packedOut.asType(.float32) - refOut.asType(.float32)
                ).max().item(Float.self)
                XCTAssertLessThan(
                    maxDiff, 2.5e-2,
                    "Linear packed sparse QSA mismatch pastLen=\(pastLen) S=\(seqLen): maxDiff=\(maxDiff)")
            }
        }
    }

    func testGroupedAffineMoEBatchedDecodeMatchesReferenceAtB8() throws {
        try MLXMetalTestLock.withLock {
            let rows = 8
            let inputDim = 256
            let expertDim = 128
            let experts = 16
            let routes = 4
            let bits = 4
            let groupSize = 64

            MLXRandom.seed(808)
            let x = (MLXRandom.normal([rows, 1, inputDim]) * 0.25).asType(.bfloat16)
            let gateF = (MLXRandom.normal([experts, expertDim, inputDim]) * 0.1).asType(.bfloat16)
            let upF = (MLXRandom.normal([experts, expertDim, inputDim]) * 0.1).asType(.bfloat16)
            let downF = (MLXRandom.normal([experts, inputDim, expertDim]) * 0.1).asType(.bfloat16)
            let (gw, gs, gb) = MLX.quantized(gateF, groupSize: groupSize, bits: bits)
            let (uw, us, ub) = MLX.quantized(upF, groupSize: groupSize, bits: bits)
            let (dw, ds, db) = MLX.quantized(downF, groupSize: groupSize, bits: bits)

            var rawIds: [UInt32] = []
            for r in 0 ..< rows {
                for j in 0 ..< routes {
                    rawIds.append(UInt32((r * 3 + j * 5) % experts))
                }
            }
            let ids = MLXArray(rawIds).reshaped(rows, 1, routes)
            let scores = MLXArray([Float](repeating: 0.25, count: rows * routes))
                .reshaped(rows, 1, routes).asType(.bfloat16)
            let limit = MLXArray([Float(0)])

            guard let grouped = Qwen4ExpGroupedAffineMoE.reduce(
                input: x, indices: ids, scores: scores,
                gateWeight: gw, gateScales: gs, gateBiases: gb!, gateBits: bits, gateGroupSize: groupSize,
                upWeight: uw, upScales: us, upBiases: ub!, upBits: bits, upGroupSize: groupSize,
                downWeight: dw, downScales: ds, downBiases: db!, downBits: bits, downGroupSize: groupSize,
                inputDim: inputDim, expertDim: expertDim, routes: routes,
                swigluLimit: nil, limitArray: limit,
                minNAXRows: 8, forceAll: !LaneQMM.available())
            else {
                XCTFail("Expected grouped affine MoE at B=8")
                return
            }

            // Reference: dequantized FP32 SwitchGLU.
            let xFlat = x.reshaped(rows, inputDim).asType(.float32)
            let gD = MLX.dequantized(gw, scales: gs, biases: gb, groupSize: groupSize, bits: bits).asType(.float32)
            let uD = MLX.dequantized(uw, scales: us, biases: ub, groupSize: groupSize, bits: bits).asType(.float32)
            let dD = MLX.dequantized(dw, scales: ds, biases: db, groupSize: groupSize, bits: bits).asType(.float32)
            var refRows: [MLXArray] = []
            for r in 0 ..< rows {
                var acc = MLXArray.zeros([inputDim], dtype: .float32)
                for j in 0 ..< routes {
                    let e = Int(rawIds[r * routes + j])
                    let gv = matmul(xFlat[r], gD[e].T)
                    let uv = matmul(xFlat[r], uD[e].T)
                    let act = silu(gv) * uv
                    acc = acc + 0.25 * matmul(act, dD[e].T)
                }
                refRows.append(acc)
            }
            let ref = stacked(refRows, axis: 0).reshaped(rows, 1, inputDim)
            MLX.eval(grouped, ref)
            let maxDiff = MLX.abs(grouped.asType(.float32) - ref).max().item(Float.self)
            XCTAssertLessThan(maxDiff, 5e-2, "Grouped affine MoE B=8 mismatch: \(maxDiff)")
        }
    }
}
