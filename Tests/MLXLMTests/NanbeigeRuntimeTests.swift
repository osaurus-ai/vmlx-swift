// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
@testable import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
import VMLXJinja

@Suite("Nanbeige 4.2 / 4.3 looped runtime", .serialized)
struct NanbeigeRuntimeTests {
    private static func configuration(runtimeCacheSlots: Int = 4) -> Data {
        """
        {
          "model_type": "nanbeige",
          "vocab_size": 32,
          "hidden_size": 8,
          "intermediate_size": 16,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 4,
          "kv_channels": 4,
          "rms_norm_eps": 1e-5,
          "rope_theta": 70000000,
          "max_position_embeddings": 1024,
          "tie_word_embeddings": false,
          "num_loops": 2,
          "loop_loss_weights": [],
          "skip_loop_final_norm": false,
          "jang_runtime": {
            "architecture": "looped_transformer",
            "cache_layout": "looped_kv_v1",
            "num_loops": 2,
            "num_hidden_layers": 2,
            "cache_slots": \(runtimeCacheSlots),
            "cache_slot_formula": "layer_idx + loop_idx * num_hidden_layers",
            "loop_final_norm": "every_loop",
            "shared_layer_weights_across_loops": true,
            "position_ids_shared_across_loops": true,
            "norm_convention": "llama_rmsnorm_no_plus_one"
          }
        }
        """.data(using: .utf8)!
    }

    @Test("factory registers Nanbeige and the model creates one cache per loop-layer slot")
    func registryAndCacheTopologyUseEffectiveDepth() async throws {
        let config = try JSONDecoder.json5().decode(
            NanbeigeConfiguration.self,
            from: Self.configuration())
        #expect(config.hiddenLayers == 2)
        #expect(config.totalLoops == 2)
        #expect(config.cacheSlots == 4)
        #expect(config.headDimensions == 4)

        let model = NanbeigeModel(config)
        #expect(model.kvHeads == [1, 1, 1, 1])
        #expect(model.newCache(parameters: nil).count == 4)
        #expect(model.newCache(parameters: nil).count == config.runtime?.cacheSlots)

        let created = try await LLMTypeRegistry.shared.createModel(
            configuration: Self.configuration(),
            modelType: "nanbeige")
        #expect(created is NanbeigeModel)
    }

    @Test("every loop owns independent KV slots and all offsets advance together")
    func everyLoopAdvancesItsOwnCacheSlots() throws {
        try MLXMetalTestLock.withLock {
            let config = try JSONDecoder.json5().decode(
                NanbeigeConfiguration.self,
                from: Self.configuration())
            let model = NanbeigeModel(config)
            let cache = model.newCache(parameters: nil)
            let input = MLXArray([1, 2, 3])[.newAxis, .ellipsis]

            let logits = model(input, cache: cache)
            MLX.eval(logits)

            #expect(logits.shape == [1, 3, 32])
            #expect(cache.map(\.offset) == [3, 3, 3, 3])
        }
    }

    @Test("loop loss weights override num_loops with count plus one")
    func loopLossWeightsOverrideLoopCount() throws {
        let data = """
        {
          "vocab_size": 32,
          "hidden_size": 8,
          "intermediate_size": 16,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 4,
          "rms_norm_eps": 1e-5,
          "num_loops": 9,
          "loop_loss_weights": [0.25, 0.5],
          "skip_loop_final_norm": false
        }
        """.data(using: .utf8)!
        let config = try JSONDecoder.json5().decode(
            NanbeigeConfiguration.self,
            from: data)
        #expect(config.totalLoops == 3)
        #expect(config.cacheSlots == 6)
    }

    @Test("bundle runtime cache contract mismatch is rejected")
    func mismatchedRuntimeCacheContractIsRejected() {
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder.json5().decode(
                NanbeigeConfiguration.self,
                from: Self.configuration(runtimeCacheSlots: 2))
        }
    }

    @Test(
        "future Nanbeige architecture flags are rejected instead of silently using the 4.2 path",
        arguments: [
            #""enable_double_loop_split": true"#,
            #""loop_share_kv": true"#,
            #""enable_hyper_connection": true"#,
            #""enable_mhc": true"#,
            #""enable_depth_attention": true"#,
            #""qk_layernorm": true"#,
            #""emb_neighbor_num": 2"#,
        ])
    func unsupportedArchitectureFlagIsRejected(flag: String) {
        let data = """
        {
          "vocab_size": 32,
          "hidden_size": 8,
          "intermediate_size": 16,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 4,
          "rms_norm_eps": 1e-5,
          "num_loops": 2,
          \(flag)
        }
        """.data(using: .utf8)!

        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder.json5().decode(
                NanbeigeConfiguration.self,
                from: data)
        }
    }

    @Test("runtime source uses the non-aliasing loop-layer cache formula")
    func sourceUsesIndependentLoopLayerCacheFormula() throws {
        let sourcePath = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Libraries/MLXLLM/Models/Nanbeige.swift")
        let source = try String(contentsOf: sourcePath, encoding: .utf8)

        #expect(source.contains("layerIndex + loopIndex * layers.count"))
        #expect(!source.contains("layerIndex % layers.count"))
        #expect(source.contains("cache == nil || cache?.count == expectedCacheSlots"))
        #expect(source.contains("let mask = createAttentionMask(h: hidden, cache: cache?.first)"))
    }

    @Test("Nanbeige 4.3 config contract, parser fallbacks, and cacheComputationIdentity")
    func nanbeige43ContractAndParserFallbacks() throws {
        let data = """
        {
          "model_type": "nanbeige",
          "vocab_size": 166144,
          "hidden_size": 3072,
          "intermediate_size": 10752,
          "num_hidden_layers": 22,
          "num_attention_heads": 48,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "kv_channels": 128,
          "rms_norm_eps": 1e-5,
          "rope_theta": 120000000,
          "max_position_embeddings": 524288,
          "tie_word_embeddings": false,
          "num_loops": 2,
          "loop_loss_weights": [],
          "skip_loop_final_norm": false,
          "jang_runtime": {
            "architecture": "looped_transformer",
            "cache_layout": "looped_kv_v1",
            "num_loops": 2,
            "num_hidden_layers": 22,
            "cache_slots": 44,
            "cache_slot_formula": "layer_idx + loop_idx * num_hidden_layers",
            "loop_final_norm": "every_loop",
            "shared_layer_weights_across_loops": true,
            "position_ids_shared_across_loops": true,
            "norm_convention": "llama_rmsnorm_no_plus_one"
          }
        }
        """.data(using: .utf8)!
        let config = try JSONDecoder.json5().decode(NanbeigeConfiguration.self, from: data)
        #expect(config.hiddenLayers == 22)
        #expect(config.totalLoops == 2)
        #expect(config.cacheSlots == 44)
        #expect(config.headDimensions == 128)
        #expect(config.maxPositionEmbeddings == 524_288)
        #expect(config.ropeTheta == 120_000_000)

        // Fallback resolution for non-JANG / config-only Nanbeige bundles.
        #expect(ToolCallFormat.infer(from: "nanbeige") == .xmlFunction)
        #expect(reasoningStampFromModelType("nanbeige") == "think_xml")

        // LoopCD cache identity stays nil when disabled and isolates when enabled.
        let smallConfig = try JSONDecoder.json5().decode(
            NanbeigeConfiguration.self, from: Self.configuration())
        let model = NanbeigeModel(smallConfig)
        model.loopCDConfiguration = .disabled
        #expect(model.cacheComputationIdentity == nil)
        model.loopCDConfiguration = LoopCDConfiguration(mode: .hidden(strength: 0.25), referencePass: 0)
        #expect(model.cacheComputationIdentity?.hasPrefix("nanbeige.") == true)
    }

    @Test("Nanbeige 4.3 reasoning parser handles both thinking-on and thinking-off prompt tails")
    func nanbeige43ReasoningParserOnAndOff() {
        let thinkingOnTail = "<|im_start|>assistant\n<think>\n"
        var onParser = ReasoningParser.forPrompt(stampName: "qwen3", promptTail: thinkingOnTail)!
        #expect(onParser.isInsideReasoning == true)
        let onSegs = onParser.feed("Let me compute 6*7=42.\n</think>\n\n42") + onParser.flush()
        let onReasoning = onSegs.compactMap { if case .reasoning(let s) = $0 { return s } else { return nil } }.joined()
        let onContent = onSegs.compactMap { if case .content(let s) = $0 { return s } else { return nil } }.joined()
        #expect(onReasoning.contains("6*7=42"))
        #expect(onContent.trimmingCharacters(in: .whitespacesAndNewlines) == "42")
        #expect(!onContent.contains("<think>") && !onContent.contains("</think>"))

        let thinkingOffTail = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        var offParser = ReasoningParser.forPrompt(stampName: "qwen3", promptTail: thinkingOffTail)!
        #expect(offParser.isInsideReasoning == false)
        let offSegs = offParser.feed("42") + offParser.flush()
        let offReasoning = offSegs.compactMap { if case .reasoning(let s) = $0 { return s } else { return nil } }.joined()
        let offContent = offSegs.compactMap { if case .content(let s) = $0 { return s } else { return nil } }.joined()
        #expect(offReasoning.isEmpty)
        #expect(offContent == "42")
    }

    @Test("Nanbeige 4.3 XML and JSON tool-call formats parse cleanly without marker leaks")
    func nanbeige43XMLAndJSONToolCalls() {
        let xmlParser = ToolCallFormat.xmlFunction.createParser()
        let xmlPayload = """
        <function=write_note>
        <parameter=path>
        notes/todo.txt
        </parameter>
        <parameter=body>
        line one
        line two
        </parameter>
        </function>
        """
        let xmlCall = xmlParser.parse(content: xmlPayload, tools: nil)
        #expect(xmlCall?.function.name == "write_note")
        #expect(xmlCall?.function.arguments["path"] == .string("notes/todo.txt"))
        #expect(xmlCall?.function.arguments["body"] == .string("line one\nline two"))

        // Nanbeige 4.3 also supports `tool_call_format="json"` inside `<tool_call>...</tool_call>`.
        let jsonPayload = """
        {"name": "get_weather", "arguments": {"city": "Seoul", "units": "celsius"}}
        """
        let jsonCall = xmlParser.parse(content: jsonPayload, tools: nil)
        #expect(jsonCall?.function.name == "get_weather")
        #expect(jsonCall?.function.arguments["city"] == .string("Seoul"))
        #expect(jsonCall?.function.arguments["units"] == .string("celsius"))

        // Streaming processor with multiple tool calls emits both calls and zero tag leaks.
        let processor = ToolCallProcessor(format: .xmlFunction)
        let streamChunks = [
            "<tool_call>\n<function=ping>\n<parameter=host>\n",
            "alpha\n</parameter>\n</function>\n</tool_call>\n",
            "<tool_call>\n<function=ping>\n<parameter=host>\nbeta\n</parameter>\n</function>\n</tool_call>",
        ]
        var emittedText = ""
        for chunk in streamChunks {
            if let text = processor.processChunk(chunk) {
                emittedText += text
            }
        }
        #expect(processor.toolCalls.count == 2)
        #expect(processor.toolCalls[0].function.arguments["host"] == .string("alpha"))
        #expect(processor.toolCalls[1].function.arguments["host"] == .string("beta"))
        #expect(!emittedText.contains("<tool_call>") && !emittedText.contains("</tool_call>"))
        #expect(!emittedText.contains("<function=") && !emittedText.contains("<parameter="))
    }

    @Test("NanbeigeFusedQMV matches LlamaAttention and LlamaMLP for affine 6-bit and 8-bit g32 BF16", arguments: [6, 8])
    func fusedQMVMatchesStandardLlamaBlocks(bits: Int) throws {
        try MLXMetalTestLock.withLock {
            let k = 512
            let nq = 256
            let nk = 64
            let nv = 64
            let nMlp = 256
            let headDim = 64
            let groupSize = 32

            let llamaCfg = LlamaConfiguration(
                hiddenSize: k,
                hiddenLayers: 1,
                intermediateSize: nMlp,
                attentionHeads: nq / headDim,
                headDimensions: headDim,
                rmsNormEps: 1e-5,
                vocabularySize: 64,
                kvHeads: nk / headDim,
                maxPositionEmbeddings: 1024,
                ropeTheta: 120_000_000,
                ropeTraditional: false,
                tieWordEmbeddings: false,
                attentionBias: false,
                mlpBias: false)

            MLXRandom.seed(101)
            let block = LlamaTransformerBlock(llamaCfg)
            MLXNN.quantize(model: block, groupSize: groupSize, bits: bits, mode: .affine)
            block.apply { $0.dtype == .float32 ? $0.asType(.bfloat16) : $0 }

            for rows in [1, 2] {
                MLXRandom.seed(UInt64(300 + rows + bits))
                let x = (MLXRandom.normal([rows, 1, k]) * 0.25).asType(.bfloat16)

                // Verify at non-zero cache offset so in-register NeoX RoPE is exercised too.
                let refCache = KVCacheSimple()
                let fusedCache = KVCacheSimple()
                let seedK = MLX.zeros([rows, nk / headDim, 7, headDim], dtype: .bfloat16)
                let seedV = MLX.zeros([rows, nk / headDim, 7, headDim], dtype: .bfloat16)
                _ = refCache.update(keys: seedK, values: seedV)
                _ = fusedCache.update(keys: seedK, values: seedV)

                let refH = x + block.attention(block.inputLayerNorm(x), mask: .none, cache: refCache)
                let fusedH = try #require(
                    NanbeigeFusedQMV.attentionBlock(
                        x, norm: block.inputLayerNorm, attention: block.attention,
                        mask: .none, cache: fusedCache))
                let attnDiff = MLX.max(MLX.abs(refH.asType(.float32) - fusedH.asType(.float32))).item(Float.self)
                #expect(attnDiff <= 2e-2, "bits=\(bits) rows=\(rows) attnBlock max diff \(attnDiff)")

                let refOut = refH + block.mlp(block.postAttentionLayerNorm(refH))
                let fusedOut = try #require(
                    NanbeigeFusedQMV.mlpBlock(refH, norm: block.postAttentionLayerNorm, mlp: block.mlp))
                let mlpDiff = MLX.max(MLX.abs(refOut.asType(.float32) - fusedOut.asType(.float32))).item(Float.self)
                #expect(mlpDiff <= 3e-2, "bits=\(bits) rows=\(rows) mlpBlock max diff \(mlpDiff)")
            }
        }
    }

    @Test("Nanbeige 4.3 chat_template.jinja renders all thinking, preserve_thinking, and tool branches in VMLXJinja")
    func nanbeige43ChatTemplateRendersInVMLXJinja() throws {
        // Test against the real bundle template if present, else skip cleanly on CI without local bundle.
        let templateURL = URL(fileURLWithPath: "/Users/eric/.osaurus/models/OsaurusAI/Nanbeige4.3-3B-JANG_6M/chat_template.jinja")
        guard FileManager.default.fileExists(atPath: templateURL.path) else { return }
        let source = try String(contentsOf: templateURL, encoding: .utf8)
        let template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))

        let baseMessages: Value = .array([
            .object(["role": .string("system"), "content": .string("You are helpful.")]),
            .object(["role": .string("user"), "content": .array([.object(["type": .string("text"), "text": .string("First question")])])]),
            .object([
                "role": .string("assistant"),
                "reasoning_content": .string("Prior thought"),
                "content": .string("First answer"),
            ]),
            .object(["role": .string("user"), "content": .string("Second question")]),
        ])

        // 1. Default thinking ON + preserve_thinking default (true).
        let renderedOn = try template.render([
            "messages": baseMessages,
            "add_generation_prompt": .boolean(true),
        ])
        #expect(renderedOn.hasPrefix("<|im_start|>system\nYou are helpful.<|im_end|>\n"))
        #expect(renderedOn.contains("<|im_start|>user\nFirst question<|im_end|>\n"))
        #expect(renderedOn.contains("<|im_start|>assistant\n<think>\nPrior thought\n</think>\n\nFirst answer<|im_end|>\n"))
        #expect(renderedOn.hasSuffix("<|im_start|>assistant\n<think>\n"))

        // 2. Thinking OFF + preserve_thinking=false.
        let renderedOff = try template.render([
            "messages": baseMessages,
            "add_generation_prompt": .boolean(true),
            "enable_thinking": .boolean(false),
            "preserve_thinking": .boolean(false),
        ])
        #expect(renderedOff.contains("<|im_start|>assistant\n<think>\n\n</think>\n\nFirst answer<|im_end|>\n"))
        #expect(!renderedOff.contains("Prior thought"))
        #expect(renderedOff.hasSuffix("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

        // 3. XML tools + assistant tool_calls + two consecutive role=tool responses.
        let tools: Value = .array([
            .object([
                "type": .string("function"),
                "function": .object([
                    "name": .string("get_weather"),
                    "description": .string("Fetch weather"),
                ]),
            ])
        ])
        let toolMessages: Value = .array([
            .object(["role": .string("user"), "content": .string("Weather in Seoul and Tokyo?")]),
            .object([
                "role": .string("assistant"),
                "reasoning_content": .string("Call both cities."),
                "content": .string(""),
                "tool_calls": .array([
                    .object([
                        "function": .object([
                            "name": .string("get_weather"),
                            "arguments": .object(["city": .string("Seoul"), "days": .int(2)]),
                        ])
                    ])
                ]),
            ]),
            .object(["role": .string("tool"), "content": .string("{\"temp\":22}")]),
            .object(["role": .string("tool"), "content": .string("{\"temp\":24}")]),
        ])
        let renderedXMLTools = try template.render([
            "messages": toolMessages,
            "tools": tools,
            "add_generation_prompt": .boolean(true),
        ])
        #expect(renderedXMLTools.contains("<function=get_weather>\n"))
        #expect(renderedXMLTools.contains("<parameter=city>\nSeoul\n</parameter>\n"))
        #expect(renderedXMLTools.contains("<parameter=days>\n2\n</parameter>\n"))
        #expect(renderedXMLTools.contains("<|im_start|>user\n<tool_response>\n{\"temp\":22}\n</tool_response>\n<tool_response>\n{\"temp\":24}\n</tool_response><|im_end|>\n"))

        // 4. JSON tool_call_format override.
        let renderedJSONTools = try template.render([
            "messages": toolMessages,
            "tools": tools,
            "tool_call_format": .string("json"),
            "add_generation_prompt": .boolean(true),
        ])
        #expect(renderedJSONTools.contains("return a json object with function name and arguments"))
        #expect(renderedJSONTools.contains("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "))
    }
}
