// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXLMCommon

/// Subword-splitting mock tokenizer so multi-token & prefix-sharing candidates
/// like `github`, `github_issues`, `github_prs`, and tool-call envelopes tokenize
/// deterministically with shared prefixes and closing delimiters.
private struct ChoiceMockTokenizer: Tokenizer, @unchecked Sendable {
    let vocab: [Int: String]
    let reverse: [String: Int]
    let sortedPieces: [(String, Int)]
    let eosTokenId: Int? = 2
    let bosTokenId: Int? = 0
    let unknownTokenId: Int? = 1

    init() {
        let v: [Int: String] = [
            0: "<bos>",
            1: "<unk>",
            2: "<|im_end|>",
            3: "<think>",
            4: "</think>",
            5: "<tool_call>",
            6: "</tool_call>",
            7: "\n",
            8: "{\"name\": \"",
            9: "gateway",
            10: "\", \"arguments\": {\"",
            11: "capability",
            12: "\": \"",
            13: "\"",
            14: "github",
            15: "_issues",
            16: "_prs",
            17: "slack",
            18: "_messages",
            19: "calendar",
            20: "hello",
            21: "world",
            22: "<function=",
            23: "<parameter=",
            24: ">",
            25: "</parameter>",
            26: "<|tool_call>",
            27: "call:",
            28: "{",
            29: ":",
            30: "<|\"|>",
            31: "a",
            32: "b",
            33: "c",
            34: "d",
            35: "_",
        ]
        self.vocab = v
        var rev: [String: Int] = [:]
        for (k, val) in v { rev[val] = k }
        self.reverse = rev
        // Greedy longest-piece matching (excluding specials 0, 1) for deterministic subword encoding.
        self.sortedPieces = v
            .filter { $0.key >= 2 }
            .map { ($0.value, $0.key) }
            .sorted { a, b in
                if a.0.count != b.0.count { return a.0.count > b.0.count }
                return a.1 < b.1
            }
    }

    func encode(text: String) -> [Int] { encode(text: text, addSpecialTokens: true) }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        guard !text.isEmpty else { return [] }
        var ids: [Int] = []
        var idx = text.startIndex
        while idx < text.endIndex {
            var matched = false
            for (piece, tid) in sortedPieces {
                if text[idx...].hasPrefix(piece) {
                    ids.append(tid)
                    idx = text.index(idx, offsetBy: piece.count)
                    matched = true
                    break
                }
            }
            if !matched {
                // Unknown single character -> deterministic token in 36..<64
                let scalarVal = Int(text[idx].unicodeScalars.first?.value ?? 0)
                ids.append(36 + (scalarVal % 24))
                idx = text.index(after: idx)
            }
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { vocab[$0] ?? "<tok_\($0)>" }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { reverse[token] }
    func convertIdToToken(_ id: Int) -> String? { vocab[id] }

    var bosToken: String? { "<bos>" }
    var eosToken: String? { "<|im_end|>" }
    var unknownToken: String? { "<unk>" }

    func applyChatTemplate(
        messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [0, 20] }
}

private struct ChoiceNoOpProcessor: UserInputProcessor, @unchecked Sendable {
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(tokens: MLXArray([0, 20]))
    }
}

@Suite("Probability Hook Part 2: Choice Probe", .serialized)
struct ProbabilityProbePart2Tests {

    private func makeTestModel(quantized4Bit: Bool = false) throws -> Qwen3Model {
        MLXRandom.seed(20261219)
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
        toolCallFormat: ToolCallFormat = .json,
        reasoningParserName: String? = "qwen"
    ) -> ModelContext {
        var config = ModelConfiguration(
            id: "test/qwen3-choice-probe",
            extraEOSTokens: ["<|im_end|>"],
            toolCallFormat: toolCallFormat,
            reasoningParserName: reasoningParserName)
        config.eosTokenIds = [2]
        return ModelContext(
            configuration: config,
            model: model,
            processor: ChoiceNoOpProcessor(),
            tokenizer: ChoiceMockTokenizer())
    }

    /// Reference brute-force sequence scorer: evaluates each token sequence from scratch
    /// one token at a time using the exact same model to verify trie math independently.
    private func bruteForceSequenceLogProb(
        promptTokens: [Int],
        sequenceTokens: [Int],
        model: any LanguageModel,
        parameters: GenerateParameters
    ) throws -> Float {
        let cache = model.newCache(parameters: parameters)
        var currentInput = MLXArray(promptTokens.map(Int32.init)).reshaped([1, promptTokens.count])
        var out = model(LMInput.Text(tokens: currentInput), cache: cache, state: nil)
        var lp = try rawLogProbabilities(from: out.logits)
        var total: Double = 0.0
        for (i, tok) in sequenceTokens.enumerated() {
            let val = lp[tok]
            MLX.eval(val)
            total += Double(val.item(Float.self))
            if i + 1 < sequenceTokens.count {
                currentInput = MLXArray([Int32(tok)]).reshaped([1, 1])
                out = model(LMInput.Text(tokens: currentInput), cache: cache, state: nil)
                lp = try rawLogProbabilities(from: out.logits)
            }
        }
        return Float(total)
    }

    @Test("Single-token candidates match renormalized Part 1 distribution and sum to 1.0 with 0 trie steps")
    func singleTokenMatchesPart1AndSumsToOne() throws {
        try MLXMetalTestLock.withLock {
            let model = try makeTestModel(quantized4Bit: true)
            let context = makeContext(model: model)
            let promptTokens = [0, 20, 21, 14]
            let input = LMInput(tokens: MLXArray(promptTokens))
            let params = GenerateParameters(maxTokens: 4, temperature: 0.0)

            let candidates = ["github", "slack", "calendar", "hello"]
            // Each candidate is a single token in ChoiceMockTokenizer: [14], [17], [19], [20]
            let part1 = try probeNextToken(
                input: input, context: context, parameters: params,
                probe: NextTokenProbe(topK: 64, classes: []))
            let part1Map = Dictionary(uniqueKeysWithValues: part1.top.map { ($0.tokenID, $0.logprob) })

            let choice = try probeChoice(
                input: input, context: context, parameters: params,
                candidates: candidates, slot: .continuation)

            #expect(choice.trieForwardSteps == 0, "Single-token candidates need 0 trie forward steps")
            #expect(choice.logprob.count == candidates.count)

            // Acceptance check 1: probabilities sum to 1.0.
            let probSum = choice.logprob.values.reduce(0.0) { $0 + Foundation.exp(Double($1)) }
            #expect(abs(probSum - 1.0) < 1e-5, "Probabilities summed to \(probSum), expected 1.0")

            // Acceptance check 2: matches Part 1 renormalized over those exact tokens.
            let expectedRaw: [String: Float] = [
                "github": try #require(part1Map[14]),
                "slack": try #require(part1Map[17]),
                "calendar": try #require(part1Map[19]),
                "hello": try #require(part1Map[20]),
            ]
            let logZ = stableLogSumExp(Array(expectedRaw.values))
            for c in candidates {
                let actual = try #require(choice.logprob[c])
                let expected = try #require(expectedRaw[c]) - logZ
                #expect(abs(actual - expected) < 1e-4, "Mismatch for \(c): actual=\(actual) expected=\(expected)")
            }
        }
    }

    @Test("Prefix-sharing candidates (github vs github_issues vs github_prs) match brute-force and are order-independent")
    func prefixSharingOrderIndependenceAndBruteForceParity() throws {
        try MLXMetalTestLock.withLock {
            let model = try makeTestModel(quantized4Bit: false)
            let context = makeContext(model: model, toolCallFormat: .json)
            let promptTokens = [0, 20, 21]
            let input = LMInput(tokens: MLXArray(promptTokens))
            let params = GenerateParameters(maxTokens: 4, temperature: 0.0)

            let orderA = ["github", "github_issues", "github_prs", "slack", "slack_messages", "calendar"]
            let orderB = ["calendar", "slack_messages", "github_prs", "github", "slack", "github_issues"]
            let orderWithDup = ["github_issues", "github", "github", "calendar", "slack", "slack_messages", "github_prs"]

            let resA = try probeChoice(input: input, context: context, parameters: params, candidates: orderA, slot: .continuation)
            let resB = try probeChoice(input: input, context: context, parameters: params, candidates: orderB, slot: .continuation)
            let resDup = try probeChoice(input: input, context: context, parameters: params, candidates: orderWithDup, slot: .continuation)

            // Acceptance check 3: reordering (and duplicates) must not change any value.
            #expect(resA.logprob == resB.logprob)
            #expect(resA.unnormalizedLogprob == resB.unnormalizedLogprob)
            #expect(resA.trieForwardSteps == resB.trieForwardSteps)
            #expect(resA.logprob == resDup.logprob)

            // Probabilities sum to 1.0.
            let probSum = resA.logprob.values.reduce(0.0) { $0 + Foundation.exp(Double($1)) }
            #expect(abs(probSum - 1.0) < 1e-5)

            // Verify exact conditional log-probability product against brute-force per-candidate forward!
            // Trie structure:
            //   root -> github [terminal] -> {_issues, _prs} (1 trie step for [github])
            //   root -> slack [terminal] -> _messages        (1 trie step for [slack])
            //   root -> calendar [terminal]                  (0 trie steps)
            #expect(resA.trieForwardSteps == 2, "Expected 2 trie forward steps (github branch + slack chain), got \(resA.trieForwardSteps)")

            let tok = context.tokenizer
            for c in orderA {
                let seq = tok.encode(text: c, addSpecialTokens: false)
                let expectedRaw = try bruteForceSequenceLogProb(
                    promptTokens: promptTokens, sequenceTokens: seq, model: model, parameters: params)
                let actualRaw = try #require(resA.unnormalizedLogprob[c])
                #expect(abs(actualRaw - expectedRaw) < 1e-3, "Raw logprob mismatch for \(c): actual=\(actualRaw) expected=\(expectedRaw)")
            }

            // Acceptance check 5 (continuation): temp-0 greedy over single-token candidates matches top candidate.
            let singleCands = ["github", "slack", "calendar", "hello"]
            let singleChoice = try probeChoice(
                input: input, context: context, parameters: params,
                candidates: singleCands, slot: .continuation)
            let topCandidate = try #require(singleChoice.logprob.max(by: { $0.value < $1.value })?.key)
            let topToken = tok.encode(text: topCandidate, addSpecialTokens: false)[0]
            let part1 = try probeNextToken(input: input, context: context, parameters: params, probe: NextTokenProbe(topK: 64, classes: []))
            let allowedSet = Set(singleCands.map { tok.encode(text: $0, addSpecialTokens: false)[0] })
            let greedyAllowedBest = try #require(part1.top.first(where: { allowedSet.contains($0.tokenID) }))
            #expect(topToken == greedyAllowedBest.tokenID)
        }
    }

    @Test("Tool-argument slot writes family opening + closing delimiter, matches brute-force, and leaves generation & cache untouched")
    func toolArgumentSlotBruteForceAndReadOnlyCache() throws {
        try MLXMetalTestLock.withLock {
            let tmpDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("choice-probe-cache-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tmpDir) }

            let model = try makeTestModel(quantized4Bit: true)
            let context = makeContext(model: model, toolCallFormat: .json)
            let coordCfg = CacheCoordinatorConfig(
                usePagedCache: false,
                enableDiskCache: true,
                diskCacheMaxGB: 1.0,
                diskCacheDir: tmpDir,
                modelKey: "choice-probe-test",
                defaultKVMode: .none)
            let coordinator = CacheCoordinator(config: coordCfg)

            let promptTokens = [0, 20, 21, 14, 17]
            let input = LMInput(tokens: MLXArray(promptTokens))
            let params = GenerateParameters(maxTokens: 6, temperature: 0.0)

            // 1. Baseline generation alone (no probe).
            var baseIter = try TokenIterator(input: input, model: model, parameters: params)
            var baseTokens: [Int] = []
            while let t = baseIter.next() { baseTokens.append(t) }

            // 2. Run probeChoice on .toolArgument(tool: "gateway", argument: "capability")
            let candidates = ["github", "github_issues", "slack"]
            let slot: ChoiceSlot = .toolArgument(tool: "gateway", argument: "capability")
            let res1 = try probeChoice(
                input: input, context: context, parameters: params,
                candidates: candidates, slot: slot, cacheCoordinator: coordinator)
            _ = coordinator.diskCache?.waitForPendingWrites()

            let probSum = res1.logprob.values.reduce(0.0) { $0 + Foundation.exp(Double($1)) }
            #expect(abs(probSum - 1.0) < 1e-5)

            // Verify against brute-force with the exact JSON tool-call opening + closing `"`.
            let delims = try toolArgumentSlotDelimiters(
                for: .json, tool: "gateway", argument: "capability", tokenizer: context.tokenizer)
            let prefixIds = context.tokenizer.encode(text: delims.prefix, addSpecialTokens: false)
            for c in candidates {
                let fullIds = context.tokenizer.encode(
                    text: delims.prefix + c + delims.closingDelimiter, addSpecialTokens: false)
                let candIds = Array(fullIds.dropFirst(prefixIds.count))
                let expectedRaw = try bruteForceSequenceLogProb(
                    promptTokens: promptTokens + prefixIds,
                    sequenceTokens: candIds,
                    model: model,
                    parameters: params)
                let actualRaw = try #require(res1.unnormalizedLogprob[c])
                #expect(abs(actualRaw - expectedRaw) < 5e-3, "Tool-slot raw logprob mismatch for \(c): actual=\(actualRaw) expected=\(expectedRaw)")
            }

            // 3. Repeat probeChoice reuses cached N-1 base prompt (never corrupted by slot tokens!).
            let res2 = try probeChoice(
                input: input, context: context, parameters: params,
                candidates: candidates.reversed(), slot: slot, cacheCoordinator: coordinator)
            #expect(res2.cacheHitTokens == promptTokens.count - 1)
            #expect(res2.prefillTokens == 1)
            for c in candidates {
                #expect(abs((res1.logprob[c] ?? 0) - (res2.logprob[c] ?? 0)) < 1e-3)
            }

            // 4. Subsequent generation using the SAME coordinator is byte-identical to baseline!
            var afterIter = try TokenIterator(
                input: input, model: model, parameters: params, cacheCoordinator: coordinator)
            var afterTokens: [Int] = []
            while let t = afterIter.next() { afterTokens.append(t) }
            #expect(afterTokens == baseTokens, "probeChoice mutated subsequent generation!")
        }
    }

    @Test("Quantized INT8 KV cache and all ToolCallFormat slot delimiters work cleanly")
    func quantizedKVAndAllToolFormats() throws {
        try MLXMetalTestLock.withLock {
            let model = try makeTestModel(quantized4Bit: false)
            let context = makeContext(model: model, toolCallFormat: .gemma4)
            let input = LMInput(tokens: MLXArray([0, 20, 21]))
            let int8Params = GenerateParameters(
                maxTokens: 4, kvMode: .affine(bits: 8, groupSize: 64), temperature: 0.0)

            let res = try probeChoice(
                input: input, context: context, parameters: int8Params,
                candidates: ["github", "github_issues", "slack"],
                slot: .toolArgument(tool: "gateway", argument: "capability"))
            let probSum = res.logprob.values.reduce(0.0) { $0 + Foundation.exp(Double($1)) }
            #expect(abs(probSum - 1.0) < 1e-5)

            // Verify every ToolCallFormat produces non-empty prefix and closing delimiter.
            let tok = ChoiceMockTokenizer()
            for format in ToolCallFormat.allCases {
                let d = try toolArgumentSlotDelimiters(
                    for: format, tool: "gateway", argument: "capability", tokenizer: tok)
                #expect(!d.prefix.isEmpty, "Empty prefix for \(format)")
                #expect(!d.closingDelimiter.isEmpty, "Empty closer for \(format)")
                #expect(d.prefix.contains("gateway"), "Prefix missing tool name for \(format)")
                #expect(d.prefix.contains("capability"), "Prefix missing argument name for \(format)")
            }
        }
    }

    @Test("Typed errors and BatchEngine.probeChoice under resident engine context")
    func typedErrorsAndBatchEngineChoice() async throws {
        try await MLXMetalTestLock.withLock {
            let model = try makeTestModel()
            let context = makeContext(model: model)
            let input = LMInput(tokens: MLXArray([0, 20, 21]))

            // Empty candidates
            #expect(throws: ProbabilityProbeError.emptyCandidates) {
                _ = try probeChoice(input: input, context: context, candidates: [])
            }
            // > 1024 candidates
            let tooMany = (0 ..< 1025).map { "cand_\($0)" }
            #expect(throws: ProbabilityProbeError.tooManyCandidates(count: 1025, max: 1024)) {
                _ = try probeChoice(input: input, context: context, candidates: tooMany)
            }
            // Empty candidate string in .continuation
            #expect(throws: ProbabilityProbeError.emptyCandidateTokenization(candidate: "")) {
                _ = try probeChoice(input: input, context: context, candidates: [""], slot: .continuation)
            }
            // Empty tool or argument name
            #expect(throws: ProbabilityProbeError.invalidToolSlot("Tool and argument names must be non-empty.")) {
                _ = try probeChoice(
                    input: input, context: context, candidates: ["github"],
                    slot: .toolArgument(tool: "", argument: "capability"))
            }
            // Active reasoning envelope rejection
            let thinkInput = LMInput(tokens: MLXArray([0, 20, 3]))
            #expect(throws: ProbabilityProbeError.activeReasoningEnvelope(tag: "<think>")) {
                _ = try probeChoice(
                    input: thinkInput, context: context, candidates: ["github", "slack"],
                    options: ChoiceProbeOptions(rejectActiveReasoningEnvelope: true))
            }

            // BatchEngine.probeChoice
            let engine = BatchEngine(context: context, maxBatchSize: 1)
            let result = try await engine.probeChoice(
                input: input,
                parameters: GenerateParameters(temperature: 0.0),
                candidates: ["github", "github_issues", "slack"],
                slot: .toolArgument(tool: "gateway", argument: "capability"))
            let sum = result.logprob.values.reduce(0.0) { $0 + Foundation.exp(Double($1)) }
            #expect(abs(sum - 1.0) < 1e-5)
            #expect(result.source.rawLogits == true)
            await engine.shutdown()
        }
    }

    @Test("Non-trimmable cache branch-copy rollback matches brute-force identically")
    func nonTrimmableCacheBranchCopyRollback() throws {
        try MLXMetalTestLock.withLock {
            // Wrap Qwen3Model to hand out RotatingKVCache(maxSize: 4) so cacheCanSafelyTrim == false
            // and the branch-copy rollback path (used for hybrid SSM/GDN and rotated caches) runs.
            final class RotatingCacheWrapperModel: Module, LanguageModel, @unchecked Sendable {
                let inner: Qwen3Model
                init(_ inner: Qwen3Model) {
                    self.inner = inner
                    super.init()
                }
                func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
                    try inner.prepare(input, cache: cache, windowSize: windowSize)
                }
                func callAsFunction(_ inputs: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
                    inner(inputs, cache: cache, state: state)
                }
                func newCache(parameters: GenerateParameters?) -> [KVCache] {
                    (0 ..< 2).map { _ in RotatingKVCache(maxSize: 4, keep: 0) }
                }
            }

            let inner = try makeTestModel(quantized4Bit: false)
            let wrapped = RotatingCacheWrapperModel(inner)
            let context = makeContext(model: wrapped, toolCallFormat: .json)
            let promptTokens = [0, 20, 21, 14] // offset == 4 == maxSize -> RotatingKVCache rotates on branch!
            let input = LMInput(tokens: MLXArray(promptTokens))
            let params = GenerateParameters(maxTokens: 4, temperature: 0.0)

            let cands = ["github", "github_issues", "github_prs", "slack", "slack_messages"]
            let resA = try probeChoice(input: input, context: context, parameters: params, candidates: cands, slot: .continuation)
            let resB = try probeChoice(input: input, context: context, parameters: params, candidates: cands.reversed(), slot: .continuation)
            #expect(resA.logprob == resB.logprob)
            #expect(resA.unnormalizedLogprob == resB.unnormalizedLogprob)

            let tok = context.tokenizer
            for c in cands {
                let seq = tok.encode(text: c, addSpecialTokens: false)
                let expected = try bruteForceSequenceLogProb(
                    promptTokens: promptTokens, sequenceTokens: seq, model: wrapped, parameters: params)
                let actual = try #require(resA.unnormalizedLogprob[c])
                #expect(abs(actual - expected) < 1e-3, "Non-trimmable branch copy mismatch for \(c): actual=\(actual) expected=\(expected)")
            }
        }
    }
}
