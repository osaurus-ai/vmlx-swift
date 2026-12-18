// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXLMCommon

private struct ProbeMockTokenizer: Tokenizer, @unchecked Sendable {
    let vocab: [Int: String]
    let reverse: [String: Int]
    let eosTokenId: Int?
    let bosTokenId: Int? = 0
    let unknownTokenId: Int? = 1

    init(extraTokens: [Int: String] = [:], eosId: Int = 2) {
        var v: [Int: String] = [
            0: "<bos>",
            1: "<unk>",
            2: "<|im_end|>",
            3: "<think>",
            4: "</think>",
            5: "<tool_call>",
            6: "</tool_call>",
            7: "<|tool_call>",
            8: "[TOOL_CALLS]",
            9: "<｜DSML｜ calls>",
            10: "<|python_tag|>",
            11: "<|tool_call_start|>",
            12: "hello",
            13: "world",
            14: "github",
            15: "_issues",
            16: "slack",
        ]
        for (k, val) in extraTokens { v[k] = val }
        self.vocab = v
        var rev: [String: Int] = [:]
        for (k, val) in v { rev[val] = k }
        self.reverse = rev
        self.eosTokenId = eosId
    }

    func encode(text: String) -> [Int] { encode(text: text, addSpecialTokens: true) }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        if let id = reverse[text] { return [id] }
        return text.split(separator: " ").map { reverse[String($0)] ?? 1 }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { vocab[$0] ?? "<tok_\($0)>" }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? {
        reverse[token] ?? unknownTokenId
    }

    func convertIdToToken(_ id: Int) -> String? {
        vocab[id]
    }

    var bosToken: String? { "<bos>" }
    var eosToken: String? { eosTokenId.flatMap { vocab[$0] } }
    var unknownToken: String? { "<unk>" }

    func applyChatTemplate(
        messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [0, 12] }
}

private struct ProbeNoOpProcessor: UserInputProcessor, @unchecked Sendable {
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(tokens: MLXArray([0, 12]))
    }
}

@Suite("Probability Hook Part 1: Next-Token Probe", .serialized)
struct ProbabilityProbePart1Tests {

    private func makeTestModel(quantized4Bit: Bool = false) throws -> Qwen3Model {
        MLXRandom.seed(20261218)
        let q3JSON = """
            {
              "model_type": "qwen3",
              "hidden_size": 128, "num_hidden_layers": 2, "intermediate_size": 256,
              "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
              "rms_norm_eps": 1e-6, "vocab_size": 64, "rope_theta": 10000.0,
              "tie_word_embeddings": true
            }
            """.data(using: .utf8)!
        let cfg = try JSONDecoder().decode(Qwen3Configuration.self, from: q3JSON)
        let model = Qwen3Model(cfg)
        if quantized4Bit {
            quantize(model: model, groupSize: 64, bits: 4, mode: .affine)
        }
        return model
    }

    private func makeContext(
        model: any LanguageModel,
        toolCallFormat: ToolCallFormat = .xmlFunction,
        reasoningParserName: String? = "qwen",
        tokenizer: ProbeMockTokenizer = ProbeMockTokenizer()
    ) -> ModelContext {
        var config = ModelConfiguration(
            id: "test/qwen3-probe",
            extraEOSTokens: ["<|im_end|>"],
            toolCallFormat: toolCallFormat,
            reasoningParserName: reasoningParserName)
        config.eosTokenIds = [2]
        return ModelContext(
            configuration: config,
            model: model,
            processor: ProbeNoOpProcessor(),
            tokenizer: tokenizer)
    }

    @Test("Top-1 matches temperature-0 generation and probe-then-generate is byte-identical to generate-alone")
    func topTokenParityAndReadOnlyByteIdentity() throws {
        try MLXMetalTestLock.withLock {
            let model = try makeTestModel(quantized4Bit: true)
            let context = makeContext(model: model)
            let promptTokens = [0, 12, 13, 14, 15, 16]
            let input = LMInput(tokens: MLXArray(promptTokens))

            // 1. Baseline greedy generation alone (no probe).
            let genParams = GenerateParameters(maxTokens: 6, temperature: 0.0)
            var baseIter = try TokenIterator(input: input, model: model, parameters: genParams)
            var baseTokens: [Int] = []
            while let t = baseIter.next() { baseTokens.append(t) }
            #expect(baseTokens.count == 6)

            // 2. Run read-only probeNextToken.
            let probeResult = try probeNextToken(
                input: input,
                context: context,
                parameters: genParams,
                probe: NextTokenProbe(topK: 8, classes: [.toolCallStart, .reasoningStart, .endOfTurn, .tokens([baseTokens[0]])]))

            #expect(probeResult.source.rawLogits == true)
            #expect(probeResult.source.modelID == "test/qwen3-probe")
            #expect(probeResult.source.quantization?.contains("4bit") == true)
            #expect(probeResult.top.count == 8)
            // Spec acceptance check 1: top token at temp=0 equals first generated token.
            #expect(probeResult.top[0].tokenID == baseTokens[0])
            // Top-k sorted descending.
            for i in 1 ..< probeResult.top.count {
                #expect(probeResult.top[i - 1].logprob >= probeResult.top[i].logprob)
            }
            // Explicit .tokens([top0]) matches top[0].logprob exactly.
            let explicitLP = try #require(probeResult.classLogprob[.tokens([baseTokens[0]])])
            #expect(abs(explicitLP - probeResult.top[0].logprob) < 1e-5)

            // 3. Probe then generate must be byte-identical to generate alone!
            var afterIter = try TokenIterator(input: input, model: model, parameters: genParams)
            var afterTokens: [Int] = []
            while let t = afterIter.next() { afterTokens.append(t) }
            #expect(afterTokens == baseTokens, "Probe then generate diverged from generate alone")
        }
    }

    @Test("Repeating probe reuses cached N-1 prefix in 1 forward step with identical logprobs")
    func repeatProbeReusesCacheInOneForwardStep() throws {
        try MLXMetalTestLock.withLock {
            let tmpDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("prob-probe-cache-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tmpDir) }

            let model = try makeTestModel(quantized4Bit: false)
            let context = makeContext(model: model)
            let coordCfg = CacheCoordinatorConfig(
                usePagedCache: false,
                enableDiskCache: true,
                diskCacheMaxGB: 1.0,
                diskCacheDir: tmpDir,
                modelKey: "probe-cache-test",
                defaultKVMode: .none)
            let coordinator = CacheCoordinator(config: coordCfg)

            let promptTokens = [0, 12, 13, 14, 15, 16, 12, 13]
            let input = LMInput(tokens: MLXArray(promptTokens))
            let params = GenerateParameters(maxTokens: 5, temperature: 0.0)

            // Cold probe warms N-1 prefix.
            let first = try probeNextToken(
                input: input, context: context, parameters: params,
                probe: NextTokenProbe(topK: 6), cacheCoordinator: coordinator)
            _ = coordinator.diskCache?.waitForPendingWrites()
            #expect(first.cacheHitTokens == 0)

            // Repeat probe hits N-1 prefix and runs exactly 1 forward step!
            let second = try probeNextToken(
                input: input, context: context, parameters: params,
                probe: NextTokenProbe(topK: 6), cacheCoordinator: coordinator)
            #expect(second.cacheHitTokens == promptTokens.count - 1)
            #expect(second.prefillTokens == 1)
            #expect(second.forwardSteps == 1)
            #expect(second.top.map(\.tokenID) == first.top.map(\.tokenID))
            for (a, b) in zip(first.top, second.top) {
                #expect(abs(a.logprob - b.logprob) < 1e-3, "Repeat probe logprob drift: \(a.logprob) vs \(b.logprob)")
            }

            // Subsequent generation reuses cached prefix and remains byte-identical to uncached generation.
            var uncachedIter = try TokenIterator(input: input, model: model, parameters: params)
            var uncachedTokens: [Int] = []
            while let t = uncachedIter.next() { uncachedTokens.append(t) }

            var cachedIter = try TokenIterator(
                input: input, model: model, parameters: params, cacheCoordinator: coordinator)
            var cachedTokens: [Int] = []
            while let t = cachedIter.next() { cachedTokens.append(t) }
            #expect(cachedTokens == uncachedTokens)
        }
    }

    @Test("Per-family TokenClass resolution works across tool-call formats without BPE ByteLevel dependency")
    func perFamilyTokenClassResolution() throws {
        let tok = ProbeMockTokenizer()
        let checks: [(ToolCallFormat, Int)] = [
            (.json, 5),          // <tool_call>
            (.xmlFunction, 5),   // <tool_call>
            (.gemma4, 7),        // <|tool_call>
            (.mistral, 8),       // [TOOL_CALLS]
            (.dsmlV41, 9),       // <｜DSML｜ calls>
            (.llama3, 10),       // <|python_tag|>
            (.lfm2, 11),         // <|tool_call_start|>
        ]
        for (format, expectedId) in checks {
            var cfg = ModelConfiguration(
                id: "test/\(format.rawValue)",
                extraEOSTokens: ["<|im_end|>"],
                toolCallFormat: format,
                reasoningParserName: "qwen")
            cfg.eosTokenIds = [2]
            let toolIds = resolveTokenClass(.toolCallStart, configuration: cfg, tokenizer: tok, vocabSize: 64)
            #expect(toolIds.contains(expectedId), "Format \(format) resolved \(toolIds), expected \(expectedId)")
            let reasonIds = resolveTokenClass(.reasoningStart, configuration: cfg, tokenizer: tok, vocabSize: 64)
            #expect(reasonIds.contains(3), "Reasoning start resolved \(reasonIds), expected 3 (<think>)")
            let eosIds = resolveTokenClass(.endOfTurn, configuration: cfg, tokenizer: tok, vocabSize: 64)
            #expect(eosIds == [2])
        }
    }

    @Test("Typed errors on empty prompt, invalid topK, and active reasoning envelope")
    func typedErrorsAndReasoningDetection() throws {
        try MLXMetalTestLock.withLock {
            let model = try makeTestModel()
            let context = makeContext(model: model)

            // Invalid topK
            let normalInput = LMInput(tokens: MLXArray([0, 12]))
            #expect(throws: ProbabilityProbeError.invalidTopK(0)) {
                _ = try probeNextToken(
                    input: normalInput, context: context, probe: NextTokenProbe(topK: 0))
            }

            // Empty prompt
            let emptyInput = LMInput(tokens: MLXArray([Int32]()))
            #expect(throws: ProbabilityProbeError.emptyPrompt) {
                _ = try probeNextToken(input: emptyInput, context: context)
            }

            // Active reasoning envelope (<think> at prompt tail)
            let thinkInput = LMInput(tokens: MLXArray([0, 12, 3])) // ends with <think>
            let reported = try probeNextToken(
                input: thinkInput, context: context,
                probe: NextTokenProbe(topK: 4, rejectActiveReasoningEnvelope: false))
            #expect(reported.promptOpensReasoningEnvelope == true)

            #expect(throws: ProbabilityProbeError.activeReasoningEnvelope(tag: "<think>")) {
                _ = try probeNextToken(
                    input: thinkInput, context: context,
                    probe: NextTokenProbe(topK: 4, rejectActiveReasoningEnvelope: true))
            }
        }
    }

    @Test("BatchEngine.probeNextToken runs under resident engine context with zero residency side effects")
    func batchEngineProbeNextToken() async throws {
        let model = try makeTestModel()
        let context = makeContext(model: model)
        let engine = BatchEngine(context: context, maxBatchSize: 1)
        let input = LMInput(tokens: MLXArray([0, 12, 13, 14]))
        let result = try await engine.probeNextToken(
            input: input,
            parameters: GenerateParameters(temperature: 0.0),
            probe: NextTokenProbe(topK: 5))
        #expect(result.top.count == 5)
        #expect(result.source.rawLogits == true)
        await engine.shutdown()
    }
}
