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
            // Only the prefill's last forward drops the earlier rows; any other caller gets them all.
            let unscoped = model(LMInput.Text(tokens: tokens), cache: model.newCache(), state: nil)
            #expect(unscoped.logits.shape == [1, 5, model.vocabularySize])
            let textOut = PrefillLastRowLogitsScope.$isActive.withValue(true) {
                model(LMInput.Text(tokens: tokens), cache: lastRowCache, state: nil)
            }
            eval(full, textOut.logits)

            #expect(textOut.logits.shape == [1, 1, model.vocabularySize])
            let expectedLast = full[0..., 4 ..< 5, 0...]
            let diff = max(abs(textOut.logits - expectedLast)).item(Float.self)
            #expect(diff < 1e-4)
        }
    }

    // MARK: - Exhaustive End-to-End Proofs (4JB, 48K, 3FJ)

    @Test("PerLayerQuantization resolves vision_tower.* and ple.ple_embedding.* aliases")
    func perLayerQuantizationAliasesVisionTowerAndPLEEmbedding() throws {
        let json = """
            {
                "model_type": "qwen4_exp",
                "quantization": {
                    "group_size": 64,
                    "bits": 4,
                    "mode": "affine",
                    "vision_tower.blocks.0.attn.qkv": {
                        "bits": 8,
                        "group_size": 64,
                        "mode": "affine"
                    },
                    "language_model.model.layers.1.ple.ple_embedding.key_proj": {
                        "bits": 8,
                        "group_size": 32,
                        "mode": "affine"
                    }
                }
            }
            """
        let config = try JSONDecoder().decode(BaseConfiguration.self, from: Data(json.utf8))
        let plq = try #require(config.perLayerQuantization)
        #expect(
            plq.quantization(layer: "visual.blocks.0.attn.qkv")
                == .init(groupSize: 64, bits: 8, mode: .affine))
        #expect(
            plq.quantization(layer: "language_model.layers.1.ple.key_proj")
                == .init(groupSize: 32, bits: 8, mode: .affine))
    }

    @Test("End-to-end Chungulus-layout qwen4_exp bundle loads, reads PLE shards, preserves zero-centered norms, and runs prefill + decode")
    func chungulusStyleQwen4ExpFullLoadAndForward() throws {
        try MLXMetalTestLock.withLock {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("qwen4-chungulus-e2e-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }

            // Mirror Chungulus/Qwen4-35B-A3B-Uncensored-MLX-oQ4e-MTP:
            // - default 4-bit gs=64 affine
            // - 8-bit overrides on embed_tokens, shared_expert, PLE key_proj, MTP fc_hidden, vision_tower
            // - 6-bit override on language_model.lm_head
            // - 4-bit gs=32 PLE shards stored under language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.*
            // - unused weight_scale BF16 [1] tensor
            // - vision_tower.* tensors (unquantized except blocks.0.attn.qkv which is 8-bit)
            // - bare mtp.* tensors with zero-centered pre_fc_norm_* and zero-centered layer norms
            // - language_model.model.* trunk tensors with zero-centered norms
            let configJSON = Data("""
                {
                  "model_type": "qwen4_exp",
                  "quantization": {
                    "group_size": 64,
                    "bits": 4,
                    "mode": "affine",
                    "language_model.model.embed_tokens": {"bits": 8, "group_size": 64, "mode": "affine"},
                    "language_model.model.layers.0.mlp.shared_expert.down_proj": {"bits": 8, "group_size": 64, "mode": "affine"},
                    "language_model.model.layers.1.ple.key_proj": {"bits": 8, "group_size": 32, "mode": "affine"},
                    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0": {"bits": 4, "group_size": 32, "mode": "affine"},
                    "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.1": {"bits": 4, "group_size": 32, "mode": "affine"},
                    "language_model.lm_head": {"bits": 6, "group_size": 64, "mode": "affine"},
                    "mtp.fc_hidden": {"bits": 8, "group_size": 64, "mode": "affine"},
                    "vision_tower.blocks.0.attn.qkv": {"bits": 8, "group_size": 64, "mode": "affine"}
                  },
                  "text_config": {
                    "model_type": "qwen4_exp_text",
                    "dtype": "bfloat16",
                    "mamba_ssm_dtype": "float32",
                    "mtp_num_hidden_layers": 1,
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "intermediate_size": 64,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 1,
                    "head_dim": 16,
                    "linear_num_value_heads": 4,
                    "linear_num_key_heads": 1,
                    "linear_key_head_dim": 16,
                    "linear_value_head_dim": 16,
                    "linear_conv_kernel_dim": 4,
                    "vocab_size": 128,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64,
                    "shared_expert_intermediate_size": 64,
                    "layer_types": ["linear_attention", "full_attention"],
                    "hc_count": 4,
                    "hc_lowrank": 64,
                    "ple_layer_ids": [2],
                    "ple_embed_dim": 128,
                    "ple_conv_kernel_size": 4,
                    "ngram_size": 3,
                    "heads_per_ngram": 2,
                    "ngram_vocab_size_base": 101,
                    "make_ngram_vocab_size_divisible_by": 128,
                    "seed": null,
                    "split_ngram_parts": 2,
                    "indexer_n_heads": 2,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 8,
                    "indexer_budget": 32,
                    "indexer_compress_ratio": 4
                  },
                  "vision_config": {
                    "model_type": "qwen3_vl",
                    "depth": 1,
                    "hidden_size": 64,
                    "intermediate_size": 64,
                    "out_hidden_size": 64,
                    "num_heads": 4,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 64
                  }
                }
                """.utf8)
            try configJSON.write(to: dir.appendingPathComponent("config.json"))

            let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: configJSON)
            let qwenConfig = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: configJSON)
            let plq = try #require(baseConfig.perLayerQuantization)

            // Build a reference model and quantize it with the exact target bit plan so every
            // tensor shape/dtype matches what a real Chungulus converter writes to safetensors.
            let donor = Qwen4Exp(qwenConfig)
            quantize(model: donor) { path, module in
                // Leave vision blocks unquantized except blocks.0.attn.qkv, matching mixed VLM bundles.
                if path.hasPrefix("visual."), path != "visual.blocks.0.attn.qkv" {
                    return nil
                }
                guard let q = plq.quantization(layer: path) else { return nil }
                // Quantize only layers whose input dim is divisible by groupSize.
                if let linear = module as? Linear, linear.weight.dim(-1) % q.groupSize == 0 {
                    return q.asTuple
                }
                if let emb = module as? Embedding, emb.weight.dim(-1) % q.groupSize == 0 {
                    return q.asTuple
                }
                if let sw = module as? SwitchLinear, sw.weight.dim(-1) % q.groupSize == 0 {
                    return q.asTuple
                }
                return nil
            }
            MLX.eval(donor)

            // Rewrite donor parameters into exact Chungulus safetensors keys + zero-centered norms.
            var diskWeights: [String: MLXArray] = [:]
            for (path, arr) in donor.parameters().flattened() {
                var outKey = path
                var outVal = arr
                if path.hasPrefix("language_model.") {
                    outKey = "language_model.model." + path.dropFirst("language_model.".count)
                } else if path.hasPrefix("lm_head.") {
                    outKey = "language_model." + path
                } else if path.hasPrefix("visual.") {
                    outKey = "vision_tower." + path.dropFirst("visual.".count)
                }
                // PLE conv1d stored as [C, K, 1] under .ple.conv1d.weight.
                if outKey.hasSuffix(".ple.conv1d_weight") {
                    outKey = outKey.replacingOccurrences(of: ".ple.conv1d_weight", with: ".ple.conv1d.weight")
                    outVal = arr.expandedDimensions(axis: -1)
                }
                // Zero-center every norm that Qwen4Exp.sanitize must +1 shift!
                if path.contains("hc_norm.weight") || path.contains(".ple.norm_")
                    || path.contains(".q_norm.weight") || path.contains(".k_norm.weight")
                    || path.contains("layernorm.weight")
                {
                    // Distinct recognizable zero-centered value (-0.125 -> +0.875 after +1).
                    outVal = MLXArray.full(arr.shape, values: MLXArray(Float(-0.125)), dtype: .bfloat16)
                }
                if path == "mtp.pre_fc_norm_hidden.weight" {
                    // Zero-centered MTP fusion norm (must remain -0.25, NOT shifted by -1!).
                    outVal = MLXArray.full(arr.shape, values: MLXArray(Float(-0.25)), dtype: .bfloat16)
                }
                diskWeights[outKey] = outVal
            }

            // Add the 2 quantized 4-bit gs=32 PLE shards under Chungulus's exact key layout,
            // plus the unused `weight_scale` scalar and metadata tables.
            let layout = Qwen4ExpNGramHash.headVocabLayout(
                ngramHeads: 4, pleLayerIndex: 0, ngramVocabSizeBase: 101)
            let totalRows = Int(layout.total)
            let rowsPerShard = (totalRows + 1) / 2
            let headDim = 32 // ple_embed_dim (128) / headCount (4)
            for shardIdx in 0 ..< 2 {
                let rows = shardIdx == 0 ? rowsPerShard : (totalRows - rowsPerShard)
                let base = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.\(shardIdx)"
                // 4-bit packed UInt32: 32 cols * 4 bits / 32 = 4 UInt32 words per row; gs=32 -> 1 group.
                diskWeights[base + ".weight"] = MLXArray.zeros([rows, headDim * 4 / 32], dtype: .uint32)
                diskWeights[base + ".scales"] = MLXArray.ones([rows, headDim / 32], dtype: .bfloat16)
                diskWeights[base + ".biases"] = MLXArray.zeros([rows, headDim / 32], dtype: .bfloat16)
            }
            diskWeights["language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"] =
                MLXArray([Float(1.0)]).asType(.bfloat16)
            diskWeights["language_model.model.layers.1.ple.ple_embedding.layer_multipliers"] =
                MLXArray([Int32(3), Int32(5)])
            diskWeights["language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets"] =
                MLXArray(layout.offsets.map(Int32.init))
            diskWeights["language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] =
                MLXArray(layout.sizes.map(Int32.init))

            MLX.eval(Array(diskWeights.values))
            let shardFile = "model-00001-of-00001.safetensors"
            try MLX.save(arrays: diskWeights, url: dir.appendingPathComponent(shardFile))
            let weightMap = Dictionary(uniqueKeysWithValues: diskWeights.keys.map { ($0, shardFile) })
            try JSONSerialization.data(withJSONObject: ["weight_map": weightMap], options: [.sortedKeys])
                .write(to: dir.appendingPathComponent("model.safetensors.index.json"))

            // 1. Load FULL (vision + text + MTP + PLE) through real loadWeights + configureModelDirectory.
            let loaded = Qwen4Exp(qwenConfig)
            try loadWeights(
                modelDirectory: dir,
                model: loaded,
                quantization: baseConfig.quantization,
                perLayerQuantization: baseConfig.perLayerQuantization)
            try loaded.configure(modelDirectory: dir)

            // Verify zero-centered norms were shifted by +1 (to 0.875), NOT skipped!
            let params = Dictionary(uniqueKeysWithValues: loaded.parameters().flattened())
            let hcNorm = try #require(params["language_model.layers.0.attn_hyper_connection.hc_norm.weight"])
            #expect(abs(hcNorm.asType(.float32)[0].item(Float.self) - 0.875) < 1e-3)
            // Verify vision_tower.blocks.0.attn.qkv loaded under visual.* at 8-bit.
            #expect(params["visual.blocks.0.attn.qkv.scales"] != nil)

            // Verify Chungulus MTP norm sanitization directly (generic loadWeights filters mtp.*
            // unless native MTP preload is active): mtp.layers.0.*.k_norm gets +1 (to 0.875),
            // while bare mtp.pre_fc_norm_hidden stays -0.25 (NOT double-unfolded to -1.25!).
            let sanitizedWithMTP = loaded.sanitize(weights: diskWeights)
            let mtpKNorm = try #require(sanitizedWithMTP["mtp.layers.0.self_attn.k_norm.weight"])
            #expect(abs(mtpKNorm.asType(.float32)[0].item(Float.self) - 0.875) < 1e-3)
            let mtpPreFC = try #require(sanitizedWithMTP["mtp.pre_fc_norm_hidden.weight"])
            #expect(abs(mtpPreFC.asType(.float32)[0].item(Float.self) - (-0.25)) < 1e-3)
            // Unused weight_scale tensor must be stripped by sanitize() and excluded from generic load.
            #expect(sanitizedWithMTP["language_model.layers.1.ple.ngram_embedding.weight_scale"] == nil)
            #expect(loaded.excludeFromGenericSafetensorsLoad(
                key: "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"))

            // Verify real multi-chunk prefill (exercising SSD PLE pread + QSA indexer + GDN + MoE)
            // and autoregressive decode succeed cleanly with finite logits.
            let cache = loaded.newCache(parameters: nil)
            let prompt = LMInput(tokens: MLXArray((1 ... 12).map(Int32.init)).reshaped(1, 12))
            let prep = try loaded.prepare(prompt, cache: cache, windowSize: 4)
            let prefillLogits: MLXArray
            switch prep {
            case .logits(let out): prefillLogits = out.logits
            case .tokens(let rest): prefillLogits = loaded(rest.tokens, cache: cache)
            }
            MLX.eval(prefillLogits)
            #expect(prefillLogits.dim(-1) == 128)
            #expect(!MLX.isNaN(prefillLogits).any().item(Bool.self))

            let nextToken = MLXArray([Int32(7)]).reshaped(1, 1)
            let decodeLogits = loaded(nextToken, cache: cache)
            MLX.eval(decodeLogits)
            #expect(decodeLogits.shape == [1, 1, 128])
            #expect(!MLX.isNaN(decodeLogits).any().item(Bool.self))

            // 2. Load TEXT-ONLY (no vision tower) against the same Chungulus bundle — vision_tower.*
            //    must be cleanly dropped without unused-key failure.
            let textOnlyConfigData = Qwen4ExpTextOnlyBundle.textOnlyConfiguration(
                configJSON, modelDirectory: dir)
            let textOnlyConfig = try JSONDecoder().decode(
                Qwen4ExpConfiguration.self, from: textOnlyConfigData)
            let textOnly = Qwen4Exp(textOnlyConfig)
            #expect(!textOnly.plan.builds(.visionTower))
            try loadWeights(
                modelDirectory: dir,
                model: textOnly,
                quantization: baseConfig.quantization,
                perLayerQuantization: baseConfig.perLayerQuantization)
            try textOnly.configure(modelDirectory: dir)
        }
    }

    @Test("CacheFamily excludes NonQuantizableKVCacheSimple and QSAKVCache from compiled .simple promotion")
    func cacheFamilyExcludesNonQuantizableAndQSA() {
        #expect(CacheFamily.classify([NonQuantizableKVCacheSimple()]) == .heterogeneous)
        #expect(CacheFamily.classify([QSAKVCache()]) == .heterogeneous)
        #expect(CacheFamily.classify([KVCacheSimple(), NonQuantizableKVCacheSimple()]) == .heterogeneous)
        #expect(CacheFamily.classify([KVCacheSimple(), KVCacheSimple()]) == .simple)
    }

    private func makeTinyInkling2Model() throws -> Inkling2LoopModel {
        let json = Data("""
            {
              "model_type": "inkling2_loop",
              "hidden_size": 64,
              "num_hidden_layers": 3,
              "vocab_size": 256,
              "unpadded_vocab_size": 256,
              "num_attention_heads": 2,
              "num_key_value_heads": 1,
              "head_dim": 32,
              "d_rel": 16,
              "rel_extent": 32,
              "sliding_window_size": 16,
              "local_layer_ids": [0, 1],
              "sconv_kernel_size": 4,
              "n_layers_per_attn_res_block": 1,
              "n_routed_experts": 4,
              "num_experts_per_tok": 2,
              "intermediate_size": 64,
              "eos_token_id": [255],
              "loop_config": {
                "core_start": 1,
                "core_end": 2,
                "num_passes": 2,
                "gate_rank": 16
              }
            }
            """.utf8)
        let config = try JSONDecoder().decode(Inkling2LoopConfiguration.self, from: json)
        let model = Inkling2LoopModel(config)
        MLX.eval(model)
        return model
    }

    @Test("Inkling2 through BatchEngine with TurboQuant KV ON + compiled decode + L2 DiskCache survives cold, warm, and poisoned pre-fix disk restore")
    func inkling2EndToEndBatchEngineWithTurboQuantAndDiskCache() async throws {
        let diskDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling2-tq-disk-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: diskDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: diskDir) }

        let model = try makeTinyInkling2Model()
        let processor = TestInputProcessor()
        nonisolated(unsafe) let context = ModelContext(
            configuration: processor.configuration,
            model: model,
            processor: processor,
            tokenizer: processor.tokenizer)
        let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
            usePagedCache: false,
            enableDiskCache: true,
            diskCacheMaxGB: 1.0,
            diskCacheDir: diskDir))
        let engine = BatchEngine(
            context: context,
            maxBatchSize: 1,
            cacheCoordinator: coordinator)

        let params = GenerateParameters(
            maxTokens: 6,
            kvMode: .turboQuant(keyBits: 4, valueBits: 4),
            enableCompiledBatchDecode: true,
            temperature: 0)

        func runPrompt(_ ids: [Int32]) async -> (tokens: [Int], info: GenerateCompletionInfo?) {
            let input = LMInput(tokens: MLXArray(ids))
            let (_, stream) = await engine.submit(input: input, parameters: params)
            var tokens: [Int] = []
            var info: GenerateCompletionInfo?
            for await event in stream {
                switch event {
                case .token(let id): tokens.append(id)
                case .info(let i): info = i
                case .prefillProgress: break
                }
            }
            return (tokens, info)
        }

        // Turn 1: cold prefill + decode with TurboQuant KV ON & compiled decode ON -> saves to L2 disk cache.
        let basePrompt: [Int32] = Array(1 ... 20)
        let turn1 = await runPrompt(basePrompt)
        #expect(turn1.tokens.count == 6)
        #expect(turn1.info != nil)

        // Turn 2: extended prompt sharing prefix -> restores from L2 disk cache + suffix prefill + decode.
        let turn2 = await runPrompt(basePrompt + [21, 22, 23, 24])
        #expect(turn2.tokens.count == 6)
        #expect(turn2.info != nil)

        // Verify that a poisoned pre-1.0.21 TQ disk snapshot matching Inkling2's layer count
        // fails closed (returns 0 restored tokens and preserves NonQuantizableKVCacheSimple)
        // instead of swapping in TurboQuantKVCache and crashing with SIGABRT on cast.
        var inklingCache = model.newCache(parameters: params)
        #expect(inklingCache.contains { $0 is NonQuantizableKVCacheSimple })
        let fullIdx = try #require(inklingCache.firstIndex { $0 is NonQuantizableKVCacheSimple })
        var poisonedArrays: [String: MLXArray] = [:]
        for idx in inklingCache.indices {
            if idx == fullIdx {
                let s = KVCacheSimple()
                _ = s.update(
                    keys: MLXRandom.normal([1, 1, 20, 32]).asType(.float16),
                    values: MLXRandom.normal([1, 1, 20, 32]).asType(.float16))
                eval(s.state)
                let tq = TurboQuantKVCache.fromSimpleCache(
                    s, keyBits: 4, valueBits: 4, sinkTokens: 4, residualTokens: 0)
                for (k, v) in TQDiskSerializer.serialize(cache: [tq]) {
                    poisonedArrays[k.replacingOccurrences(of: "layer_0.", with: "layer_\(idx).")] = v
                }
            }
        }
        let restoredPoisoned = restoreFromDiskArrays(poisonedArrays, into: &inklingCache)
        #expect(restoredPoisoned == 0)
        #expect(inklingCache[fullIdx] is NonQuantizableKVCacheSimple)
        #expect(!(inklingCache[fullIdx] is TurboQuantKVCache))
    }

    @Test("Inkling2Loop.prepare reports monotonic prefill progress and matches full forward logits")
    func inkling2PrepareReportsProgressAndMatchesFullForward() throws {
        try MLXMetalTestLock.withLock {
            let model = try makeTinyInkling2Model()
            let tokens = MLXArray((1 ... 20).map(Int32.init)).reshaped(1, 20)

            let fullCache = model.newCache(parameters: nil)
            let fullLogits = model(tokens, cache: fullCache)[0..., 19 ..< 20, 0...]
            eval(fullLogits)

            let chunkedCache = model.newCache(parameters: nil)
            final class ProgressBox: @unchecked Sendable {
                let lock = NSLock()
                var updates: [Int] = []
                func record(_ value: Int) {
                    lock.lock()
                    updates.append(value)
                    lock.unlock()
                }
            }
            let progressBox = ProgressBox()
            let prepared = try PrefillProgressReporter.withHandler({ completed in
                progressBox.record(completed)
            }) {
                try model.prepare(LMInput(tokens: tokens), cache: chunkedCache, windowSize: 6)
            }
            let progressUpdates = progressBox.updates
            guard case .logits(let out) = prepared else {
                Issue.record("Expected .logits from Inkling2LoopModel.prepare")
                return
            }
            eval(out.logits)

            #expect(!progressUpdates.isEmpty)
            #expect(progressUpdates.last == 20)
            for (a, b) in zip(progressUpdates, progressUpdates.dropFirst()) {
                #expect(a <= b)
            }
            let diff = max(abs(out.logits.asType(.float32) - fullLogits.asType(.float32))).item(Float.self)
            #expect(diff < 5e-3)
        }
    }
}
