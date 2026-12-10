// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast
import MLXLLM
import MLXLMCommon
import XCTest

final class ErgoTests: XCTestCase {
    private func smallArgs() -> ErgoConfiguration {
        ErgoConfiguration(
            vocabSize: 64,
            hiddenSize: 128,
            numHiddenLayers: 4,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 32,
            intermediateSize: 64,
            firstDenseIntermediateSize: 128,
            sharedIntermediateSize: 64,
            moeIntermediateSize: 64,
            numExperts: 8,
            numExpertsPerTok: 2,
            numDenseBlocks: 1,
            globalAttentionEveryNLayers: 4,
            localAttentionWindow: 8
        )
    }

    func testSmallErgoForwardAndHybridCache() {
        let model = ErgoModel(smallArgs())
        let cache = model.newCache(parameters: nil)
        XCTAssertEqual(cache.count, 4)
        XCTAssertTrue(cache[0] is RotatingKVCache)
        XCTAssertTrue(cache[1] is RotatingKVCache)
        XCTAssertTrue(cache[2] is RotatingKVCache)
        XCTAssertTrue(cache[3] is KVCacheSimple)

        let prompt = MLXArray([Int32](1 ... 10), [1, 10])
        let (logits, taps) = model.forwardWithTaps(prompt, cache: cache, captureTaps: [0, 2], tailOnly: true)
        MLX.eval(logits, taps!)
        XCTAssertEqual(logits.shape, [1, 1, 64])
        XCTAssertEqual(taps?.shape, [1, 10, 256])

        // Incremental decode step
        let nextTok = MLXArray([Int32(11)], [1, 1])
        let nextLogits = model(nextTok, cache: cache)
        MLX.eval(nextLogits)
        XCTAssertEqual(nextLogits.shape, [1, 1, 64])
        XCTAssertEqual(cache[3].offset, 11)

        // prefillSegment with keepLast=4
        let cache2 = model.newCache(parameters: nil)
        let feats = ErgoDSpark.prefillSegment(
            model: model, tokens: prompt, cache: cache2, taps: [0, 2], prefillStep: 4, keepLast: 4
        )
        XCTAssertNotNil(feats)
        XCTAssertEqual(feats?.shape, [1, 4, 256])
    }

    func testGQASplitKSDPAMatchesReferenceOnPaddedKVCache() {
        let c = KVCacheSimple()
        let k0 = MLXRandom.normal([1, 8, 2100, 128]).asType(.bfloat16)
        let v0 = MLXRandom.normal([1, 8, 2100, 128]).asType(.bfloat16)
        _ = c.update(keys: k0, values: v0)
        XCTAssertEqual(c.offset, 2100)
        XCTAssertGreaterThan(c.rawStorageBuffers!.keys.dim(2), 2100)

        let scale = pow(Float(128), -0.5)
        for L in [1, 2, 4, 5, 6] {
            let q = MLXRandom.normal([1, 64, L, 128]).asType(.bfloat16)
            let kn = MLXRandom.normal([1, 8, L, 128]).asType(.bfloat16)
            let vn = MLXRandom.normal([1, 8, L, 128]).asType(.bfloat16)
            let (kRef, vRef) = c.update(keys: kn, values: vn)
            let mask: MLXFast.ScaledDotProductAttentionMaskMode = L > 1 ? .causal : .none

            let got = ErgoFastDecode.gqaSplitKSDPA(q: q, cache: c, scale: scale, isCausalOrUnmasked: true)
            XCTAssertNotNil(got)
            let ref = MLXFast.scaledDotProductAttention(queries: q, keys: kRef, values: vRef, scale: scale, mask: mask)
            MLX.eval(got!, ref)
            let diff = abs(got!.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(diff, 5e-3, "Split-K SDPA mismatch for L=\(L): \(diff)")
        }
    }

    func testWrappedRotatingKVRollbackPreservesTemporalOrder() {
        let maxSize = 6
        for kept in [0, 1, 2] {
            let c = RotatingKVCache(maxSize: maxSize)
            for tok in 0 ..< 9 {
                let k = MLXArray.full([1, 2, 1, 4], values: MLXArray(Float(tok)))
                let v = MLXArray.full([1, 2, 1, 4], values: MLXArray(Float(tok + 100)))
                _ = c.update(keys: k, values: v)
            }
            XCTAssertEqual(c.offset, 9)

            let snaps = ErgoDSpark.snapshotCaches([c], blockLength: 4)
            let kVer = concatenated((9 ..< 13).map { MLXArray.full([1, 2, 1, 4], values: MLXArray(Float($0))) }, axis: 2)
            let vVer = concatenated((9 ..< 13).map { MLXArray.full([1, 2, 1, 4], values: MLXArray(Float($0 + 100))) }, axis: 2)
            _ = c.update(keys: kVer, values: vVer)
            ErgoDSpark.rollbackCaches([c], snapshots: snaps, kept: kept, total: 4)
            XCTAssertEqual(c.offset, 9 + kept)

            // Next single-token decode must overwrite oldest slot cleanly.
            let nextTok = 9 + kept
            let (kAfter, _) = c.update(
                keys: MLXArray.full([1, 2, 1, 4], values: MLXArray(Float(nextTok))),
                values: MLXArray.full([1, 2, 1, 4], values: MLXArray(Float(nextTok + 100)))
            )
            MLX.eval(kAfter)
            let got = (0 ..< maxSize).map { Int(kAfter[0, 0, $0, 0].item(Float.self)) }
            let expected = Array((nextTok + 1 - maxSize) ... nextTok)
            XCTAssertEqual(got, expected, "Temporal order broken for kept=\(kept)")
        }
    }

    func testErgoParsersAndRegistry() {
        XCTAssertEqual(ToolCallFormat.infer(from: "ergo"), .ergo)
        let tp = ToolCallFormat.ergo.createParser()
        let call = tp.parse(
            content: #"<ctrl3>{"name": "get_weather", "arguments": {"city": "Austin"}}<ctrl4>"#,
            tools: nil
        )
        XCTAssertEqual(call?.function.name, "get_weather")

        var rp = ReasoningParser.fromCapabilityName("ergo")
        XCTAssertNotNil(rp)
        let events = rp!.feed("<ctrl1>thinking<ctrl2>answer") + rp!.flush()
        var reasoning = ""
        var content = ""
        for ev in events {
            switch ev {
            case .reasoning(let s): reasoning += s
            case .content(let s): content += s
            }
        }
        XCTAssertEqual(reasoning, "thinking")
        XCTAssertEqual(content, "answer")
    }
}
