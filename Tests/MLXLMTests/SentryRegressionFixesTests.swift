// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Sentry Regression Fixes (3FJ, 4JB, 48K)", .serialized)
struct SentryRegressionFixesTests {

    // MARK: - APPLE-MACOS-4JB: Qwen4Exp per-layer quantization alias & error propagation

    @Test("PerLayerQuantization resolves language_model.model.* overrides from language_model.* paths")
    func perLayerQuantizationResolvesLanguageModelModelPrefix() throws {
        let json = """
            {
                "model_type": "qwen4_exp",
                "quantization": {
                    "group_size": 64,
                    "bits": 4,
                    "mode": "affine",
                    "language_model.model.embed_tokens": {
                        "bits": 8,
                        "group_size": 64,
                        "mode": "affine"
                    },
                    "language_model.model.layers.0.mlp.shared_expert.down_proj": {
                        "bits": 8,
                        "group_size": 128,
                        "mode": "affine"
                    },
                    "language_model.model.layers.1.ple.key_proj": {
                        "bits": 8,
                        "group_size": 32,
                        "mode": "affine"
                    },
                    "language_model.lm_head": {
                        "bits": 6,
                        "group_size": 64,
                        "mode": "affine"
                    }
                }
            }
            """
        let config = try JSONDecoder().decode(BaseConfiguration.self, from: Data(json.utf8))
        let plq = try #require(config.perLayerQuantization)

        #expect(
            plq.quantization(layer: "language_model.embed_tokens")
                == .init(groupSize: 64, bits: 8, mode: .affine))
        #expect(
            plq.quantization(layer: "language_model.layers.0.mlp.shared_expert.down_proj")
                == .init(groupSize: 128, bits: 8, mode: .affine))
        #expect(
            plq.quantization(layer: "language_model.layers.1.ple.key_proj")
                == .init(groupSize: 32, bits: 8, mode: .affine))
        #expect(
            plq.quantization(layer: "lm_head")
                == .init(groupSize: 64, bits: 6, mode: .affine))
        #expect(
            plq.quantization(layer: "language_model.layers.0.mlp.switch_mlp.down_proj")
                == .init(groupSize: 64, bits: 4, mode: .affine))
    }

    @Test("Qwen4ExpNGramTable reads quantized PLE shard specs from config.json quantization block")
    func qwen4ExpNGramTableReadsConfigQuantizationShardSpecs() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-ple-spec-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let config = """
            {
              "model_type": "qwen4_moe",
              "quantization": {
                "bits": 4,
                "group_size": 64,
                "language_model.model.layers.1.ple.ngram_embedding.shards.0": {
                  "bits": 4,
                  "group_size": 32
                },
                "language_model.model.layers.1.ple.ngram_embedding.shards.7": {
                  "bits": 8,
                  "group_size": 64
                }
              }
            }
            """
        try Data(config.utf8).write(to: dir.appendingPathComponent("config.json"))
        let specs = try Qwen4ExpNGramTable.readAffineSpecs(modelDirectory: dir, layerIndex: 1)
        #expect(specs[0] == .init(bits: 4, groupSize: 32))
        #expect(specs[7] == .init(bits: 8, groupSize: 64))
        #expect(specs.count == 2)
    }

    @Test("Qwen4Exp prepareText surfaces MLX error cleanly instead of SIGTRAP in QSA indexer")
    func qwen4ExpPrepareTextThrowsMLXErrorInsteadOfSIGTRAP() throws {
        try MLXMetalTestLock.withLock {
            let configJSON = Data("""
                {
                  "model_type":"qwen4_exp",
                  "text_config":{
                    "model_type":"qwen4_exp_text","dtype":"bfloat16",
                    "mamba_ssm_dtype":"float32","mtp_num_hidden_layers":0,
                    "hidden_size":64,"num_hidden_layers":2,"intermediate_size":64,
                    "num_attention_heads":4,"num_key_value_heads":1,"head_dim":16,
                    "linear_num_value_heads":4,"linear_num_key_heads":1,
                    "linear_key_head_dim":16,"linear_value_head_dim":16,
                    "linear_conv_kernel_dim":4,"vocab_size":128,
                    "num_experts":4,"num_experts_per_tok":2,
                    "moe_intermediate_size":16,"shared_expert_intermediate_size":16,
                    "layer_types":["linear_attention","full_attention"],
                    "hc_count":4,"hc_lowrank":8,"ple_layer_ids":[],
                    "ple_embed_dim":64,"ple_conv_kernel_size":4,
                    "ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":101,
                    "make_ngram_vocab_size_divisible_by":128,"seed":null,
                    "split_ngram_parts":4,"indexer_n_heads":2,"indexer_kv_heads":1,
                    "indexer_head_dim":8,"indexer_budget":32,"indexer_compress_ratio":4
                  }
                }
                """.utf8)
            let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: configJSON)
            let model = Qwen4Exp(config)

            // Deliberately inject a QuantizedEmbedding with mismatched (bits=4, gs=64) over an
            // 8-bit packed weight + 32-group scales (the exact failure mode of APPLE-MACOS-4JB).
            // Before the fix, the resulting MLX C++ error left `x` empty (`dim(0) == 0`), which
            // then crashed the entire process with EXC_BREAKPOINT inside Qwen4ExpQSAIndexer.
            let badWeight = MLXArray.zeros([128, 16], dtype: .uint32)
            let badScales = MLXArray.ones([128, 1], dtype: .bfloat16)
            let badBiases = MLXArray.zeros([128, 1], dtype: .bfloat16)
            let badEmbed = QuantizedEmbedding(
                weight: badWeight, scales: badScales, biases: badBiases,
                groupSize: 64, bits: 4, mode: .affine)
            model.update(modules: ModuleChildren.unflattened([("language_model.embed_tokens", badEmbed)]))

            let cache = model.newCache(parameters: nil)
            let input = LMInput(tokens: MLXArray([Int32(1), Int32(2), Int32(3)]).reshaped(1, 3))

            var caughtError: Error?
            do {
                _ = try model.prepare(input, cache: cache, windowSize: 64)
            } catch {
                caughtError = error
            }
            #expect(caughtError != nil, "Expected prepare() to throw a caught MLXError instead of SIGTRAP")
        }
    }

    // MARK: - APPLE-MACOS-48K: NonQuantizableKVCacheSimple protection against TurboQuant promotion & restore

    @Test("NonQuantizableKVCacheSimple is never converted to TurboQuant by maybeQuantize or TQ disk restore")
    func nonQuantizableCacheSurvivesTurboQuantPromotionAndRestore() throws {
        try MLXMetalTestLock.withLock {
            // 1. Build a real TQ-compressed snapshot from a plain KVCacheSimple.
            let plain = KVCacheSimple()
            let k = MLXRandom.normal([1, 2, 160, 64]).asType(.float16)
            let v = MLXRandom.normal([1, 2, 160, 64]).asType(.float16)
            _ = plain.update(keys: k, values: v)
            eval(plain.state)

            var plainArray: [KVCache] = [plain]
            maybeQuantizeKVCache(
                cache: &plainArray, kvBits: nil, quantizedKVStart: 0,
                kvMode: .turboQuant(keyBits: 4, valueBits: 4))
            let tq = try #require(plainArray[0] as? TurboQuantKVCache)
            #expect(tq.phase == .compressed)

            // 2. NonQuantizableKVCacheSimple (used by Inkling2) must stay NonQuantizableKVCacheSimple
            //    under ALL quantization modes (.turboQuant, .affine, .fp8, legacy kvBits).
            let nonQuant = NonQuantizableKVCacheSimple()
            _ = nonQuant.update(keys: k, values: v)
            eval(nonQuant.state)
            var inklingCaches: [KVCache] = [nonQuant]
            maybeQuantizeKVCache(
                cache: &inklingCaches, kvBits: nil, quantizedKVStart: 0,
                kvMode: .turboQuant(keyBits: 4, valueBits: 4))
            #expect(inklingCaches[0] is NonQuantizableKVCacheSimple)
            #expect(!(inklingCaches[0] is TurboQuantKVCache))

            maybeQuantizeKVCache(
                cache: &inklingCaches, kvBits: 4, quantizedKVStart: 0,
                kvMode: .affine(bits: 4, groupSize: 64))
            #expect(inklingCaches[0] is NonQuantizableKVCacheSimple)

            maybeQuantizeKVCache(
                cache: &inklingCaches, kvBits: nil, quantizedKVStart: 0,
                kvMode: .fp8)
            #expect(inklingCaches[0] is NonQuantizableKVCacheSimple)

            // 3. Restoring a TQ or QKV disk snapshot into a NonQuantizableKVCacheSimple or
            //    QSAKVCache must NOT replace it with TurboQuantKVCache or QuantizedKVCache.
            let tqArrays = TQDiskSerializer.serialize(cache: [tq])

            var freshInkling: [KVCache] = [NonQuantizableKVCacheSimple()]
            let restoredInkling = restoreFromDiskArrays(tqArrays, into: &freshInkling)
            #expect(restoredInkling == 0)
            #expect(freshInkling[0] is NonQuantizableKVCacheSimple)
            #expect(!(freshInkling[0] is TurboQuantKVCache))

            var freshQSA: [KVCache] = [QSAKVCache()]
            let restoredQSA = restoreFromDiskArrays(tqArrays, into: &freshQSA)
            #expect(restoredQSA == 0)
            #expect(freshQSA[0] is QSAKVCache)
            #expect(!(freshQSA[0] is TurboQuantKVCache))

            // Verify ordinary KVCacheSimple still restores TQ normally.
            var freshPlain: [KVCache] = [KVCacheSimple()]
            let restoredPlain = restoreFromDiskArrays(tqArrays, into: &freshPlain)
            #expect(restoredPlain == 160)
            #expect(freshPlain[0] is TurboQuantKVCache)

            // Same protection for quantized KV (.qkv) restore.
            let qkvSource = KVCacheSimple()
            _ = qkvSource.update(keys: k, values: v)
            eval(qkvSource.state)
            let qkv = qkvSource.toQuantized(groupSize: 64, bits: 4)
            let qkvArrays = TQDiskSerializer.serialize(cache: [qkv])

            var freshInklingQKV: [KVCache] = [NonQuantizableKVCacheSimple()]
            #expect(restoreFromDiskArrays(qkvArrays, into: &freshInklingQKV) == 0)
            #expect(freshInklingQKV[0] is NonQuantizableKVCacheSimple)

            var freshQSAQKV: [KVCache] = [QSAKVCache()]
            #expect(restoreFromDiskArrays(qkvArrays, into: &freshQSAQKV) == 0)
            #expect(freshQSAQKV[0] is QSAKVCache)
        }
    }

    // MARK: - APPLE-MACOS-3FJ: AdaptivePrefillChunker & Spark25 last-row logits

    @Test("AdaptivePrefillChunker preserves short prompts and bounds long-context & heavy Metal 3 chunks")
    func adaptivePrefillChunkerBoundsLongContextAndHeavyMetal3() {
        // Short prompts (< 16K on Metal 3, < 32K on M5+ NAX) keep full requested step untouched.
        let m3Normal = AdaptivePrefillChunker(
            requestedStep: 512, layerCount: 36, isMetal3: true, activeBytes: 4 * (1 << 30), enabled: true)
        #expect(m3Normal.nextChunkSize(pastTokens: 0) == 512)
        #expect(m3Normal.nextChunkSize(pastTokens: 8_192) == 512)
        #expect(m3Normal.nextChunkSize(pastTokens: 16_384) == 256)
        #expect(m3Normal.nextChunkSize(pastTokens: 32_768) == 128)
        #expect(m3Normal.nextChunkSize(pastTokens: 65_536) == 64)
        #expect(m3Normal.nextChunkSize(pastTokens: 131_072) == 32)

        // Flint 40B post-disk-restore at 65,746 tokens on M2 Max starts at 64 immediately.
        let m3Flint = AdaptivePrefillChunker(
            requestedStep: 512, layerCount: 49, isMetal3: true, activeBytes: 32 * (1 << 30), enabled: true)
        #expect(m3Flint.nextChunkSize(pastTokens: 0) == 128)
        #expect(m3Flint.nextChunkSize(pastTokens: 65_746) == 64)

        // M5+ NAX preserves 2048 up to 32K, then scales gently at 32K / 64K / 128K.
        let m5Large = AdaptivePrefillChunker(
            requestedStep: 2048, layerCount: 64, isMetal3: false, activeBytes: 32 * (1 << 30), enabled: true)
        #expect(m5Large.nextChunkSize(pastTokens: 0) == 2048)
        #expect(m5Large.nextChunkSize(pastTokens: 16_384) == 2048)
        #expect(m5Large.nextChunkSize(pastTokens: 32_768) == 512)
        #expect(m5Large.nextChunkSize(pastTokens: 65_536) == 256)
        #expect(m5Large.nextChunkSize(pastTokens: 131_072) == 128)

        // Closed-loop wall-time feedback shrinks chunks when a chunk exceeds targetChunkSeconds.
        var adaptive = AdaptivePrefillChunker(
            requestedStep: 512, layerCount: 36, isMetal3: true, activeBytes: 4 * (1 << 30),
            enabled: true, targetChunkSeconds: 0.75)
        adaptive.observe(chunkTokens: 512, elapsedSeconds: 0.40)
        #expect(adaptive.nextChunkSize(pastTokens: 0) == 512)
        adaptive.observe(chunkTokens: 512, elapsedSeconds: 1.50)
        let afterSlow = adaptive.nextChunkSize(pastTokens: 0)
        #expect(afterSlow <= 224 && afterSlow >= 32)

        // Small requested step is never inflated, and enabled=false bypasses completely.
        let tinyStep = AdaptivePrefillChunker(
            requestedStep: 8, layerCount: 64, isMetal3: true, activeBytes: 32 * (1 << 30), enabled: true)
        #expect(tinyStep.nextChunkSize(pastTokens: 131_072) == 8)

        let disabled = AdaptivePrefillChunker(
            requestedStep: 512, layerCount: 64, isMetal3: true, activeBytes: 32 * (1 << 30), enabled: false)
        #expect(disabled.nextChunkSize(pastTokens: 131_072) == 512)
    }

    @Test("Spark25 LMInput.Text forward projects only the last token matching full-sequence logits")
    func spark25LastRowLogitsMatchesFullForward() throws {
        try MLXMetalTestLock.withLock {
            let model = Spark25Model(try Spark25Tests.config(["sliding_window": 16]))
            let tokens = MLXArray([Int32(1), Int32(5), Int32(9), Int32(13), Int32(21)]).reshaped(1, 5)
            let fullCache = model.newCache()
            let lastRowCache = model.newCache()

            let full = model(tokens, cache: fullCache)
            let textOut = model(LMInput.Text(tokens: tokens), cache: lastRowCache, state: nil)
            eval(full, textOut.logits)

            #expect(textOut.logits.shape == [1, 1, model.vocabularySize])
            let expectedLast = full[0..., 4 ..< 5, 0...]
            let diff = max(abs(textOut.logits - expectedLast)).item(Float.self)
            #expect(diff < 1e-4)
        }
    }
}
