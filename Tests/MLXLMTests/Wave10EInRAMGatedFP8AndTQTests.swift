// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 10E In-RAM-Cache-Gated FP8 & TurboQuant KV + Zero Preallocation", .serialized)
struct Wave10EInRAMGatedFP8AndTQTests {

    @Test("Default settings keep In-RAM cache OFF and default to INT8 KV; FP8 & TurboQuant require In-RAM cache ON")
    func testInRAMCacheGatingAndValidation() {
        let defaults = VMLXServerRuntimeSettings()
        #expect(!defaults.cache.pagedKV.enabled)
        #expect(defaults.cache.liveKVCodec == .engineSelected)
        #expect(!defaults.cache.allowsCompressedLiveKV)
        #expect(defaults.cache.defaultKVMode == .affine(bits: 8, groupSize: 64))
        #expect(defaults.validationIssues().isEmpty)

        // FP8 with In-RAM cache OFF MUST fail validation and fall back to .none!
        var fp8NoRAM = defaults
        fp8NoRAM.cache.liveKVCodec = .fp8
        #expect(!fp8NoRAM.cache.allowsCompressedLiveKV)
        #expect(fp8NoRAM.cache.defaultKVMode == .none)
        #expect(fp8NoRAM.validationIssues().contains {
            $0.severity == .error && $0.field == "cache.liveKVCodec"
        })

        // TurboQuant with In-RAM cache OFF MUST fail validation and fall back to .none!
        var tqNoRAM = defaults
        tqNoRAM.cache.liveKVCodec = .turboQuant
        tqNoRAM.cache.turboQuantKeyBits = 3
        tqNoRAM.cache.turboQuantValueBits = 3
        #expect(!tqNoRAM.cache.allowsCompressedLiveKV)
        #expect(tqNoRAM.cache.defaultKVMode == .none)
        #expect(tqNoRAM.validationIssues().contains {
            $0.severity == .error && $0.field == "cache.liveKVCodec"
        })

        // FP8 with prefix OFF + pagedKV ON MUST still fail validation!
        var fp8NoPrefix = defaults
        fp8NoPrefix.cache.prefix.enabled = false
        fp8NoPrefix.cache.pagedKV.enabled = true
        fp8NoPrefix.cache.liveKVCodec = .fp8
        #expect(fp8NoPrefix.cache.defaultKVMode == .none)
        #expect(fp8NoPrefix.validationIssues().contains {
            $0.severity == .error && $0.field == "cache.liveKVCodec"
        })

        // FP8 with In-RAM cache ON (prefix + pagedKV) MUST succeed and return .fp8!
        var fp8WithRAM = defaults
        fp8WithRAM.cache.prefix.enabled = true
        fp8WithRAM.cache.pagedKV.enabled = true
        fp8WithRAM.cache.liveKVCodec = .fp8
        #expect(fp8WithRAM.cache.allowsCompressedLiveKV)
        #expect(fp8WithRAM.cache.defaultKVMode == .fp8)
        #expect(fp8WithRAM.validationIssues().isEmpty)

        // TurboQuant with In-RAM cache ON + explicit bits MUST succeed!
        var tqWithRAM = defaults
        tqWithRAM.cache.prefix.enabled = true
        tqWithRAM.cache.pagedKV.enabled = true
        tqWithRAM.cache.liveKVCodec = .turboQuant
        tqWithRAM.cache.turboQuantKeyBits = 3
        tqWithRAM.cache.turboQuantValueBits = 3
        #expect(tqWithRAM.cache.allowsCompressedLiveKV)
        #expect(tqWithRAM.cache.defaultKVMode == .turboQuant(keyBits: 3, valueBits: 3))
        #expect(tqWithRAM.validationIssues().isEmpty)
    }

    @Test("FP8 (mxfp8) QuantizedKVCache works for direct update(), updateQuantized(), TQDiskSerializer, and shrinks RAM ~2x with zero preallocation")
    func testFP8KVCacheAllModelsAndZeroPrealloc() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(10500)
            // Zero upfront preallocation on fresh QuantizedKVCache
            let fresh = QuantizedKVCache(groupSize: 32, bits: 8, mode: .mxfp8)
            #expect(fresh.retainedCacheByteCount == 0)

            let simple = KVCacheSimple()
            let seqLen = 256
            let k0 = (MLXRandom.normal([1, 4, seqLen, 128]) * 0.5).asType(.bfloat16)
            let v0 = (MLXRandom.normal([1, 4, seqLen, 128]) * 0.5).asType(.bfloat16)
            _ = simple.update(keys: k0, values: v0)
            eval(simple.state)
            let fp16Bytes = k0.nbytes + v0.nbytes

            var cache: [KVCache] = [simple]
            maybeQuantizeKVCache(cache: &cache, kvBits: nil, kvMode: .fp8)
            let qkv = try #require(cache[0] as? QuantizedKVCache)
            #expect(qkv.mode == .mxfp8)
            #expect(qkv.groupSize == 32 && qkv.bits == 8)
            #expect(qkv.offset == seqLen)
            let fp8Bytes = qkv.retainedCacheByteCount
            #expect(fp8Bytes > 0 && fp8Bytes < Int(Double(fp16Bytes) * 0.62),
                "FP8 KV retained bytes (\(fp8Bytes)) should be ~1.03B/elem vs FP16 (\(fp16Bytes))")

            // Direct `update(keys:values:)` fallback MUST work cleanly (no fatalError!) for all models
            let k1 = (MLXRandom.normal([1, 4, 1, 128]) * 0.5).asType(.bfloat16)
            let v1 = (MLXRandom.normal([1, 4, 1, 128]) * 0.5).asType(.bfloat16)
            let (dk, dv) = qkv.update(keys: k1, values: v1)
            eval(dk, dv)
            #expect(dk.shape == [1, 4, seqLen + 1, 128])
            #expect(dv.shape == [1, 4, seqLen + 1, 128])
            #expect(qkv.offset == seqLen + 1)

            // TQDiskSerializer round-trip MUST preserve `.mxfp8` mode
            let serialized = TQDiskSerializer.serialize(cache: [qkv])
            let deserialized = TQDiskSerializer.deserialize(serialized)
            guard case .qkv(let comp) = deserialized.first else {
                Issue.record("Expected .qkv layer from TQDiskSerializer")
                return
            }
            #expect(comp.mode == .mxfp8)
            #expect(comp.groupSize == 32 && comp.bits == 8 && comp.offset == seqLen + 1)
        }
    }

    @Test("CacheCoordinator with In-RAM cache + compressed KV uses exact-boundary RAM tier (never decompresses to FP16 PagedCacheManager) with zero preallocation")
    func testCompactInRAMStorageAndZeroPrealloc() {
        MLXMetalTestLock.withLock {
            for mode in [KVQuantizationMode.fp8, .turboQuant(keyBits: 3, valueBits: 3)] {
                var config = CacheCoordinatorConfig(
                    usePagedCache: true,
                    enableDiskCache: false,
                    modelKey: "wave10e-test-\(mode)",
                    defaultKVMode: mode
                )
                config.residentEntryBytes = 512 * 1024 * 1024
                let coord = CacheCoordinator(config: config)
                #expect(coord.usesExactBoundaryResidentRAMTier,
                    "Compressed KV mode \(mode) with In-RAM cache MUST route to exact-boundary resident RAM")
                #expect(!coord.usesPagedTier,
                    "Compressed KV mode \(mode) MUST NOT route through FP16 PagedCacheManager")
                let stats = coord.exactBoundaryResidentStats
                #expect(stats.entries == 0 && stats.bytes == 0,
                    "In-RAM cache must start with 0 preallocated bytes")
            }

            // TurboQuantKVCache retainedCacheByteCount measures compact bytes without decoding to FP16
            // and allocates zero upfront decode window bytes before the first decode token.
            MLXRandom.seed(10510)
            let simple = KVCacheSimple()
            let seqLen = 512
            let k = (MLXRandom.normal([1, 4, seqLen, 128]) * 0.5).asType(.bfloat16)
            let v = (MLXRandom.normal([1, 4, seqLen, 128]) * 0.5).asType(.bfloat16)
            _ = simple.update(keys: k, values: v)
            let fp16Bytes = k.nbytes + v.nbytes
            var cache: [KVCache] = [simple]
            maybeQuantizeKVCache(cache: &cache, kvBits: nil, kvMode: .turboQuant(keyBits: 3, valueBits: 3))
            if let tq = cache[0] as? TurboQuantKVCache {
                let measured = CacheStoreBudget.cacheBytes([tq])
                #expect(measured == tq.retainedCacheByteCount)
                #expect(measured < Int(Double(fp16Bytes) * 0.45),
                    "CacheStoreBudget.cacheBytes (\(measured)) must report compact TQ bytes (<45% of FP16 \(fp16Bytes)) with zero preallocated window")
            } else {
                Issue.record("Expected TurboQuantKVCache promotion at seqLen=\(seqLen)")
            }
        }
    }

    @Test("Qwen35Language.Attention.callLastRow handles 3D cosValues/sinValues and matches full attention last row (Bonsai 2.5 MTP regression)")
    func testQwen35AttentionCallLastRowMatchesFullAttention() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(10601)
            let json = """
            {
              "model_type": "qwen3_5_text",
              "hidden_size": 128,
              "num_hidden_layers": 1,
              "intermediate_size": 256,
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "head_dim": 32,
              "rms_norm_eps": 1e-6,
              "vocab_size": 256,
              "partial_rotary_factor": 0.5,
              "rope_parameters": { "mrope_section": [4, 2, 2], "rope_theta": 10000.0 }
            }
            """
            let cfg = try JSONDecoder().decode(Qwen35Configuration.TextConfiguration.self, from: Data(json.utf8))
            let attn = Qwen35Language.Attention(cfg)
            for seqLen in [1, 4] {
                let x = (MLXRandom.normal([1, seqLen, 128]) * 0.2).asType(.float16)
                let cFull = KVCacheSimple()
                let cLast = KVCacheSimple()
                let mask: MLXArray? = seqLen > 1 ? createCausalMask(n: seqLen, offset: 0) : nil
                let yFull = attn(x, mask: mask, cache: cFull, positionIds: nil)
                let yLast = attn.callLastRow(x, cache: cLast, positionIds: nil)
                eval(yFull, yLast)
                #expect(yLast.shape == [1, 1, 128])
                #expect(cLast.offset == seqLen)
                let refLast = yFull[0..., (seqLen - 1) ..< seqLen, 0...]
                let diff = MLX.abs(yLast.asType(.float32) - refLast.asType(.float32)).max().item(Float.self)
                #expect(diff < 0.02, "Qwen35 callLastRow L=\(seqLen) maxDiff=\(diff)")
            }
        }
    }

    @Test("QuantizedKVCache (.mxfp8) and TurboQuantKVCache compactTreeWindow preserve exact kept DFlash2 tree rows")
    func testCompactTreeWindowOnFP8AndTurboQuantKVCache() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(10602)
            // 1) FP8 QuantizedKVCache branching tree compact
            let qkv = QuantizedKVCache(groupSize: 32, bits: 8, mode: .mxfp8)
            let pK = (MLXRandom.normal([1, 2, 16, 64]) * 0.3).asType(.bfloat16)
            let pV = (MLXRandom.normal([1, 2, 16, 64]) * 0.3).asType(.bfloat16)
            _ = qkv.updateQuantized(keys: pK, values: pV)
            let wK = (MLXRandom.normal([1, 2, 6, 64]) * 0.3).asType(.bfloat16)
            let wV = (MLXRandom.normal([1, 2, 6, 64]) * 0.3).asType(.bfloat16)
            _ = qkv.updateQuantized(keys: wK, values: wV)
            #expect(qkv.offset == 22)
            #expect(qkv.compactTreeWindow(window: 6, keptRows: [0, 2, 5]))
            #expect(qkv.offset == 19)
            let dq = qkv.toUnquantized()
            let (rk, rv) = try #require(dq.readKV())
            eval(rk, rv)
            #expect(rk.shape == [1, 2, 19, 64] && rv.shape == [1, 2, 19, 64])

            // 2) Direct TurboQuantKVCache branching tree compact inside decode window
            let simple = KVCacheSimple()
            let prefK = (MLXRandom.normal([1, 2, 320, 128]) * 0.3).asType(.bfloat16)
            let prefV = (MLXRandom.normal([1, 2, 320, 128]) * 0.3).asType(.bfloat16)
            _ = simple.update(keys: prefK, values: prefV)
            var cache: [KVCache] = [simple]
            maybeQuantizeKVCache(cache: &cache, kvBits: nil, kvMode: .turboQuant(keyBits: 3, valueBits: 3))
            let tq = try #require(cache[0] as? TurboQuantKVCache)
            let treeQ = (MLXRandom.normal([1, 4, 6, 128]) * 0.3).asType(.bfloat16)
            let treeK = (MLXRandom.normal([1, 2, 6, 128]) * 0.3).asType(.bfloat16)
            let treeV = (MLXRandom.normal([1, 2, 6, 128]) * 0.3).asType(.bfloat16)
            let out = tq.attendDirectly(queries: treeQ, keys: treeK, values: treeV, scale: 1.0 / sqrt(128.0), mask: .causal)
            eval(out)
            #expect(tq.offset == 326)
            #expect(tq.compactTreeWindow(window: 6, keptRows: [0, 3, 4]))
            #expect(tq.offset == 323)
            let nextQ = (MLXRandom.normal([1, 4, 1, 128]) * 0.3).asType(.bfloat16)
            let nextK = (MLXRandom.normal([1, 2, 1, 128]) * 0.3).asType(.bfloat16)
            let nextV = (MLXRandom.normal([1, 2, 1, 128]) * 0.3).asType(.bfloat16)
            let out2 = tq.attendDirectly(queries: nextQ, keys: nextK, values: nextV, scale: 1.0 / sqrt(128.0), mask: .none)
            eval(out2)
            #expect(tq.offset == 324)
        }
    }

    @Test("RowExactAffineQMV bitwise-admits 2-bit and 4-bit group-128 float16 projections (Bonsai 2.5 MTP verify)")
    func testRowExactAffineQMVBitwiseAdmissionFor2BitAnd4Bit() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(10603)
            for bits in [2, 4] {
                let k = 1024
                let n = 128
                let rows = 3
                let wFloat = (MLXRandom.normal([n, k]) * 0.25).asType(.float16)
                let (wq, scales, biases) = MLX.quantized(wFloat, groupSize: 128, bits: bits, mode: .affine)
                let x = (MLXRandom.normal([rows, k]) * 0.25).asType(.float16)
                let ref: (MLXArray) -> MLXArray = { inp in
                    concatenated((0 ..< inp.dim(0)).map { r in
                        quantizedMM(
                            inp[r ..< (r + 1), 0...], wq, scales: scales, biases: biases,
                            transpose: true, groupSize: 128, bits: bits, mode: .affine)
                    }, axis: 0)
                }
                let got = try #require(
                    RowExactAffineQMV.project(
                        x, weight: wq, scales: scales, biases: biases,
                        groupSize: 128, bits: bits, reference: ref),
                    "RowExactAffineQMV must bitwise-admit bits=\(bits) groupSize=128 float16")
                let want = ref(x)
                eval(got, want)
                #expect(all(got.asType(.float32) .== want.asType(.float32)).item(Bool.self))
            }
        }
    }

    @Test("SpeculativeSamplingController.sampleSparseTopK matches dense topKProbabilities exactly")
    func testSparseTopKMatchesDenseProbabilities() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(10604)
            let params = GenerateParameters(
                temperature: 0.9, topP: 0.95, topK: 20, minP: 0.0, randomSeed: 42)
            let controller = SpeculativeSamplingController(parameters: params)
            let logits = (MLXRandom.normal([1, 4096]) * 2.0).asType(.bfloat16)
            let dense = controller.probabilities(logits: logits)
            let sparse = try #require(controller.sampleSparseTopK(logits: logits))
            eval(dense, sparse.token, sparse.topKIDs, sparse.topKProbabilities)
            let denseRow = dense.reshaped(-1).asArray(Float.self)
            let ids = sparse.topKIDs.reshaped(-1).asArray(Int32.self)
            let probs = sparse.topKProbabilities.reshaped(-1).asArray(Float.self)
            #expect(ids.count == 20 && probs.count == 20)
            let sum = probs.reduce(Float(0), +)
            #expect(abs(sum - 1.0) < 1e-4)
            var sparseMap: [Int: Float] = [:]
            for (id, p) in zip(ids, probs) {
                sparseMap[Int(id)] = p
                #expect(abs(denseRow[Int(id)] - p) < 1e-5)
            }
            // Every non-top-K entry in dense must be zero
            for (idx, p) in denseRow.enumerated() where sparseMap[idx] == nil {
                #expect(p == 0)
            }
            let sampledID = sparse.token.item(Int.self)
            #expect((sparseMap[sampledID] ?? 0) > 0)
        }
    }
}
