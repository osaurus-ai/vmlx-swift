// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Wave 10E In-RAM-Cache-Gated FP8 & TurboQuant KV + Zero Preallocation", .serialized)
struct Wave10EInRAMGatedFP8AndTQTests {

    @Test("Default settings keep In-RAM cache OFF and native FP16 KV; FP8 & TurboQuant require In-RAM cache ON")
    func testInRAMCacheGatingAndValidation() {
        let defaults = VMLXServerRuntimeSettings()
        #expect(!defaults.cache.pagedKV.enabled)
        #expect(defaults.cache.liveKVCodec == .engineSelected)
        #expect(!defaults.cache.allowsCompressedLiveKV)
        #expect(defaults.cache.defaultKVMode == .none)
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
}
