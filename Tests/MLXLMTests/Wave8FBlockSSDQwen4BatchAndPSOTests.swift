// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 8F BlockDiskCache, Qwen4Exp B>1 Batching & LaneQMM EDGE PSO Unification", .serialized)
struct Wave8FBlockSSDQwen4BatchAndPSOTests {

    @Test("LaneQMM unifies EDGE=1 across all TMR=2 shapes (m=17..128) while keeping m<=16 EDGE=0")
    func testLaneQMMResolvedEdgeUnification() throws {
        #expect(LaneQMM.resolvedEdge(mp: 16, block: 16) == 0)
        if LaneQMM.unifyEdgeEnabled {
            #expect(LaneQMM.resolvedEdge(mp: 32, block: 32) == 1)
            #expect(LaneQMM.resolvedEdge(mp: 48, block: 32) == 1)
            #expect(LaneQMM.resolvedEdge(mp: 64, block: 32) == 1)
            #expect(LaneQMM.resolvedEdge(mp: 96, block: 32) == 1)
            #expect(LaneQMM.resolvedEdge(mp: 128, block: 32) == 1)
        }
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu, LaneQMM.available() else { return }
            MLXRandom.seed(806)
            let k = 256
            let n = 128
            let linear = Linear(k, n, bias: false)
            let q = QuantizedLinear(linear, groupSize: 64, bits: 4, mode: .affine)
            let lane = LaneQuantizedLinear(
                weight: q.weight, bias: nil, scales: q.scales, biases: try #require(q.biases),
                groupSize: 64, bits: 4, sbt: nil, tiled: false, laneGroup: 64, untiledMinRows: 1)
            // Verify both even-32 (m=32, 64) and odd-16 (m=48) match reference quantizedMM accurately.
            for m in [16, 32, 48, 64] {
                let x = (MLXRandom.normal([1, m, k]) * 0.25).asType(.bfloat16)
                eval(x)
                let got = lane(x)
                let ref = quantizedMM(
                    x, q.weight, scales: q.scales, biases: q.biases,
                    transpose: true, groupSize: 64, bits: 4, mode: .affine)
                eval(got, ref)
                #expect(got.shape == [1, m, n])
                let maxDiff = max(abs(got.asType(.float32) - ref.asType(.float32))).item(Float.self)
                #expect(maxDiff < 0.05, "LaneQMM unified-EDGE m=\(m) maxDiff=\(maxDiff)")
            }
        #endif
    }

    @Test("BatchArraysCache merges and splits 6-slot PLE+GDN MambaCache with pleHostHistory")
    func testBatchArraysCacheSixSlotPLEMergeSplit() throws {
        let c0 = MambaCache(slots: 6, persistentSlotCount: 4)
        let c1 = MambaCache(slots: 6, persistentSlotCount: 4)
        c0[0] = MLXArray([Float(1), 2, 3, 4]).reshaped(1, 2, 2)
        c1[0] = MLXArray([Float(5), 6, 7, 8]).reshaped(1, 2, 2)
        c0[1] = MLXArray([Float(10), 20]).reshaped(1, 2)
        c1[1] = MLXArray([Float(30), 40]).reshaped(1, 2)
        c0.setPLEHistory(MLXArray([Int32(11), 12, 13]).reshaped(1, 3), hostValues: [11, 12, 13])
        c1.setPLEHistory(MLXArray([Int32(21), 22, 23]).reshaped(1, 3), hostValues: [21, 22, 23])
        c0[3] = MLXArray([Float(100), 101]).reshaped(1, 1, 2)
        c1[3] = MLXArray([Float(200), 201]).reshaped(1, 1, 2)
        c0.offset = 7
        c1.offset = 19

        let batch = BatchArraysCache(slotCaches: [c0, c1])
        #expect(batch.batchSize == 2)
        #expect(batch.slotCount == 6)
        #expect(batch.persistentSlotCount == 4)
        #expect(batch.pleHostHistory == [11, 12, 13, 21, 22, 23])
        #expect(batch[0]?.shape == [2, 2, 2])
        #expect(batch[2]?.shape == [2, 3])
        #expect(batch[3]?.shape == [2, 1, 2])
        #expect(batch[4] == nil)

        // Mutate merged states + PLE host mirror as a forward step would, then splitBack.
        batch[0] = batch[0]! + 1
        batch.setPLEHistory(
            MLXArray([Int32(12), 13, 99, 22, 23, 88]).reshaped(2, 3),
            hostValues: [12, 13, 99, 22, 23, 88])
        batch.offset += 1
        batch.splitBack()

        #expect(c0.offset == 8)
        #expect(c1.offset == 20)
        #expect(c0.pleHostHistory == [12, 13, 99])
        #expect(c1.pleHostHistory == [22, 23, 88])
        eval(c0[0]!, c1[0]!, c0[2]!, c1[2]!)
        #expect(c0[0]!.asArray(Float.self) == [2, 3, 4, 5])
        #expect(c1[0]!.asArray(Float.self) == [6, 7, 8, 9])
        #expect(c0[2]!.asArray(Int32.self) == [12, 13, 99])
        #expect(c1[2]!.asArray(Int32.self) == [22, 23, 88])
    }

    @Test("DiskCacheBlockStore delta-only multi-turn reuse, exact-multiple tail, cold reload & fail-closed GC")
    func testDiskCacheBlockStoreMultiTurnDedupAndGC() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("vmlx-wave8f-block-disk-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let cache = DiskCache(cacheDir: dir, maxSizeBytes: 512 * 1024 * 1024, modelKey: "w8f-test")
        cache.writeBehind = false
        cache.blockDeduplicationTokens = 256

        MLXRandom.seed(888)
        let maxTok = 768
        let fullK = MLXRandom.normal([1, 2, maxTok, 16]).asType(.bfloat16)
        let fullV = MLXRandom.normal([1, 2, maxTok, 16]).asType(.bfloat16)
        let fullIdx = MLXRandom.normal([1, maxTok, 8]).asType(.bfloat16)
        let fullDF = MLXRandom.normal([1, maxTok, 12]).asType(.bfloat16)
        let ssm1 = MLXRandom.normal([1, 2, 4, 4]).asType(.float32)
        let ssm2 = MLXRandom.normal([1, 2, 4, 4]).asType(.float32)
        eval(fullK, fullV, fullIdx, fullDF, ssm1, ssm2)

        func payload(len: Int, ssm: MLXArray) -> [String: MLXArray] {
            [
                "kv_0_keys": fullK[0..., 0..., 0 ..< len, 0...],
                "kv_0_values": fullV[0..., 0..., 0 ..< len, 0...],
                "kv_0_indexer_keys": fullIdx[0..., 0 ..< len, 0...],
                DFlash2PrefixContext.hiddenKey: fullDF[0..., 0 ..< len, 0...],
                "ssm_0": ssm,
                "__offset__": MLXArray([Int32(len)]),
            ]
        }

        let allTokens = Array(1000 ..< (1000 + maxTok))

        // Turn 1: 600 tokens = 2 full 256-tok blocks + 88-tok tail
        let t1Tokens = Array(allTokens[0 ..< 600])
        let p1 = payload(len: 600, ssm: ssm1)
        cache.store(tokens: t1Tokens, arrays: p1)
        #expect(cache.blockStoreWrites == 2)
        #expect(cache.blockStoreHits == 0)

        // Fetch Turn 1 from a fresh cold DiskCache instance (forces disk read + block reassembly)
        let cold1 = DiskCache(cacheDir: dir, maxSizeBytes: 512 * 1024 * 1024, modelKey: "w8f-test")
        cold1.writeBehind = false
        cold1.blockDeduplicationTokens = 256
        let r1 = try #require(cold1.fetch(tokens: t1Tokens))
        for key in p1.keys {
            let want = p1[key]!
            let got = try #require(r1[key], "missing key \(key)")
            #expect(got.shape == want.shape)
            #expect(got.dtype == want.dtype)
            eval(got, want)
            #expect(all(got .== want).item(Bool.self), "Turn 1 mismatch on \(key)")
        }

        // Turn 2: 700 tokens extending Turn 1 = SAME 2 blocks reused (0 new blocks!) + 188-tok tail
        let t2Tokens = Array(allTokens[0 ..< 700])
        let p2 = payload(len: 700, ssm: ssm2)
        cache.store(tokens: t2Tokens, arrays: p2)
        #expect(cache.blockStoreWrites == 2, "Turn 2 should write 0 new blocks")
        #expect(cache.blockStoreHits == 2, "Turn 2 should reuse both 256-tok blocks")

        let cold2 = DiskCache(cacheDir: dir, maxSizeBytes: 512 * 1024 * 1024, modelKey: "w8f-test")
        cold2.writeBehind = false
        cold2.blockDeduplicationTokens = 256
        let r2 = try #require(cold2.fetch(tokens: t2Tokens))
        for key in p2.keys {
            let want = p2[key]!
            let got = try #require(r2[key], "missing key \(key)")
            eval(got, want)
            #expect(all(got .== want).item(Bool.self), "Turn 2 mismatch on \(key)")
        }

        // Turn 3: exact block multiple (768 = 3 * 256, tailTokens == 0) -> 2 reused + 1 new block!
        let p3 = payload(len: 768, ssm: ssm2)
        cache.store(tokens: allTokens, arrays: p3)
        #expect(cache.blockStoreWrites == 3)
        #expect(cache.blockStoreHits == 4)

        let cold3 = DiskCache(cacheDir: dir, maxSizeBytes: 512 * 1024 * 1024, modelKey: "w8f-test")
        cold3.writeBehind = false
        cold3.blockDeduplicationTokens = 256
        let r3 = try #require(cold3.fetch(tokens: allTokens))
        for key in p3.keys {
            let want = p3[key]!
            let got = try #require(r3[key], "missing key \(key)")
            eval(got, want)
            #expect(all(got .== want).item(Bool.self), "Turn 3 mismatch on \(key)")
        }

        // Verify blocks dir contains exactly 3 deduplicated block files
        let blocksDir = dir.appendingPathComponent(DiskCacheBlockStore.blocksDirectoryName, isDirectory: true)
        let blockFiles = try FileManager.default.contentsOfDirectory(atPath: blocksDir.path)
            .filter { $0.hasSuffix(".safetensors") }
        #expect(blockFiles.count == 3)

        // Fail-closed test: deleting 1 block makes cold fetch cleanly return nil (no corrupt zeros)
        try FileManager.default.removeItem(at: blocksDir.appendingPathComponent(blockFiles[0]))
        let coldMissing = DiskCache(cacheDir: dir, maxSizeBytes: 512 * 1024 * 1024, modelKey: "w8f-test")
        coldMissing.writeBehind = false
        #expect(coldMissing.fetch(tokens: allTokens) == nil)

        // Write-behind path also deduplicates blocks and flushes cleanly.
        cache.clear()
        cache.writeBehind = true
        cache.store(tokens: t1Tokens, arrays: p1)
        #expect(cache.waitForPendingWrites(timeout: 15))
        cache.store(tokens: t2Tokens, arrays: p2)
        #expect(cache.waitForPendingWrites(timeout: 15))
        let coldWB = DiskCache(cacheDir: dir, maxSizeBytes: 512 * 1024 * 1024, modelKey: "w8f-test")
        let rWB = try #require(coldWB.fetch(tokens: t2Tokens))
        for key in p2.keys {
            let want = p2[key]!
            let got = try #require(rWB[key], "WB missing key \(key)")
            eval(got, want)
            #expect(all(got .== want).item(Bool.self), "WB mismatch on \(key)")
        }

        // clear() removes blocks directory cleanly
        cache.clear()
        #expect(!FileManager.default.fileExists(atPath: blocksDir.path))
    }

    @Test("Qwen4Exp B=2 mixed-length decode (dense + sparse QSA & GDN) matches solo B=1")
    func testQwen4ExpBatchedQSADecodeMatchesSoloB1() throws {
        // Build a tiny Qwen4Exp model with 2 layers (1 GDN linear + 1 QSA attention) and tiny
        // indexerBudget = 8 so slot 0 (len=5) runs dense QSA while slot 1 (len=16) runs sparse QSA!
        let cfgJSON = #"""
        {
          "model_type": "qwen4_exp",
          "text_config": {
            "model_type": "qwen4_exp_text",
            "dtype": "bfloat16",
            "mamba_ssm_dtype": "float32",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "layer_types": ["linear_attention", "full_attention"],
            "hc_count": 4,
            "hc_lowrank": 8,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 8,
            "indexer_compress_ratio": 2,
            "ple_layer_ids": []
          }
        }
        """#
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(cfgJSON.utf8))
        let model = Qwen4Exp(config)
        #expect(model.maximumSupportedDecodeBatchSize == (Qwen4Exp.batchDecodeEnabled ? nil : 1))

        MLXRandom.seed(4042)
        let p0 = MLXArray([Int32(1), 5, 9, 13, 17]).reshaped(1, 5)
        let p1 = MLXArray([Int32(2), 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]).reshaped(1, 16)
        let next0 = MLXArray([Int32(21)]).reshaped(1, 1)
        let next1 = MLXArray([Int32(42)]).reshaped(1, 1)

        // Solo B=1 reference
        let soloC0 = model.newCache(parameters: nil)
        let soloC1 = model.newCache(parameters: nil)
        eval(model(p0, cache: soloC0))
        eval(model(p1, cache: soloC1))
        let soloL0 = model(next0, cache: soloC0)
        let soloL1 = model(next1, cache: soloC1)
        eval(soloL0, soloL1)

        // Batched B=2 decode via BatchArraysCache (layer 0 GDN) + BatchKVCache (layer 1 QSA)
        let batC0 = model.newCache(parameters: nil)
        let batC1 = model.newCache(parameters: nil)
        eval(model(p0, cache: batC0))
        eval(model(p1, cache: batC1))

        let batchGDN = BatchArraysCache(slotCaches: [batC0[0] as! ArraysCache, batC1[0] as! ArraysCache])
        let batchQSA = BatchKVCache(slotCaches: [batC0[1], batC1[1]])
        let batchedNext = concatenated([next0, next1], axis: 0)
        let batLogits = model(batchedNext, cache: [batchGDN, batchQSA])
        batchGDN.splitBack()
        eval(batLogits)

        #expect(batLogits.shape == [2, 1, 128])
        #expect(batC0[1].offset == 6)
        #expect(batC1[1].offset == 17)

        let diff0 = max(abs(batLogits[0 ..< 1].asType(.float32) - soloL0.asType(.float32))).item(Float.self)
        let diff1 = max(abs(batLogits[1 ..< 2].asType(.float32) - soloL1.asType(.float32))).item(Float.self)
        // BF16 ULP around 0.5..1.0 is 1/256 = 0.00390625 (batched GEMM vs solo GEMV reduction order).
        #expect(diff0 < 0.01, "Slot 0 (dense QSA, len=5) B=2 vs solo B=1 diff=\(diff0)")
        #expect(diff1 < 0.01, "Slot 1 (sparse QSA, len=16 > budget=8) B=2 vs solo B=1 diff=\(diff1)")
        #expect(argMax(batLogits[0 ..< 1], axis: -1).item(Int.self) == argMax(soloL0, axis: -1).item(Int.self))
        #expect(argMax(batLogits[1 ..< 2], axis: -1).item(Int.self) == argMax(soloL1, axis: -1).item(Int.self))

        // Step 2: verify GDN conv/state + QSA KV + indexer state survive splitBack and match solo B=1.
        let step2_0 = MLXArray([Int32(33)]).reshaped(1, 1)
        let step2_1 = MLXArray([Int32(55)]).reshaped(1, 1)
        let solo2L0 = model(step2_0, cache: soloC0)
        let solo2L1 = model(step2_1, cache: soloC1)
        let batchGDN2 = BatchArraysCache(slotCaches: [batC0[0] as! ArraysCache, batC1[0] as! ArraysCache])
        let batchQSA2 = BatchKVCache(slotCaches: [batC0[1], batC1[1]])
        let bat2Logits = model(concatenated([step2_0, step2_1], axis: 0), cache: [batchGDN2, batchQSA2])
        batchGDN2.splitBack()
        eval(solo2L0, solo2L1, bat2Logits)
        #expect(batC0[1].offset == 7)
        #expect(batC1[1].offset == 18)
        let diff2_0 = max(abs(bat2Logits[0 ..< 1].asType(.float32) - solo2L0.asType(.float32))).item(Float.self)
        let diff2_1 = max(abs(bat2Logits[1 ..< 2].asType(.float32) - solo2L1.asType(.float32))).item(Float.self)
        #expect(diff2_0 < 0.01, "Step 2 Slot 0 diff=\(diff2_0)")
        #expect(diff2_1 < 0.01, "Step 2 Slot 1 diff=\(diff2_1)")
        #expect(argMax(bat2Logits[0 ..< 1], axis: -1).item(Int.self) == argMax(solo2L0, axis: -1).item(Int.self))
        #expect(argMax(bat2Logits[1 ..< 2], axis: -1).item(Int.self) == argMax(solo2L1, axis: -1).item(Int.self))
    }
}
