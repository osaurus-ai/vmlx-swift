// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

final class ToolChoiceGrammarTests: XCTestCase {
    private static let weatherTool: [String: any Sendable] = [
        "type": "function",
        "function": [
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": [
                "type": "object",
                "properties": [
                    "city": ["type": "string"],
                    "unit": ["type": "string"],
                ],
                "required": ["city"],
                "additionalProperties": false,
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]

    private static let notesTool: [String: any Sendable] = [
        "type": "function",
        "function": [
            "name": "search_notes",
            "description": "Search notes",
            "parameters": [
                "type": "object",
                "properties": [
                    "query": ["type": "string"],
                ],
                "required": ["query"],
                "additionalProperties": false,
            ] as [String: any Sendable],
        ] as [String: any Sendable],
    ]

    private static let twoTools: [[String: any Sendable]] = [weatherTool, notesTool]

    private func allows(_ mask: JSONSchemaTokenMask, _ token: Int) -> Bool {
        !mask.needsApply || (mask.words[token / 32] & (UInt32(1) << UInt32(token % 32))) != 0
    }

    private func checkSampleAccepted(
        format: ToolCallFormat,
        constraint: ToolChoiceConstraint,
        validOutput: String,
        rejectedOutputs: [String],
        expectedToolName: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let allowedTools = ToolChoiceGrammar.resolveAllowedTools(
            constraint: constraint, toolSchemas: Self.twoTools)
        let ebnf = try XCTUnwrap(
            ToolChoiceGrammar.buildEBNF(format: format, tools: allowedTools),
            "Missing EBNF for \(format.rawValue)", file: file, line: line)

        // Tokenize character-by-character using raw vocabulary covering all UTF-8 bytes
        // plus EOS at ID 0 so every string can be tested byte-faithfully against XGrammar.
        var vocab: [String] = ["<eos>"]
        var pieceToID: [String: Int] = ["<eos>": 0]
        func ensurePieces(for text: String) -> [Int] {
            var ids: [Int] = []
            for ch in text {
                let s = String(ch)
                if let existing = pieceToID[s] {
                    ids.append(existing)
                } else {
                    let id = vocab.count
                    vocab.append(s)
                    pieceToID[s] = id
                    ids.append(id)
                }
            }
            return ids
        }

        let validIDs = ensurePieces(for: validOutput)
        let rejectedIDLists = rejectedOutputs.map { ensurePieces(for: $0) }

        let tokenizer = try JSONSchemaGrammarTokenizer(
            vocabulary: vocab, vocabularyType: .raw, stopTokenIDs: [0])
        let grammar = try JSONSchemaGrammar(tokenizer: tokenizer, ebnf: ebnf)

        // Valid output must be accepted token-by-token and terminate on EOS.
        for (idx, id) in validIDs.enumerated() {
            let mask = try grammar.nextTokenMask()
            XCTAssertTrue(
                allows(mask, id),
                "\(format.rawValue): expected token \(idx) (\(vocab[id].debugDescription)) accepted in \(validOutput.debugDescription)",
                file: file, line: line)
            try grammar.accept(tokenID: id)
        }
        let endMask = try grammar.nextTokenMask()
        XCTAssertTrue(
            allows(endMask, 0),
            "\(format.rawValue): expected EOS accepted after \(validOutput.debugDescription)",
            file: file, line: line)
        try grammar.accept(tokenID: 0)
        XCTAssertTrue(try grammar.isTerminated(), "\(format.rawValue): expected terminated", file: file, line: line)

        // Round-trip verify with the real ToolCallParser for this format!
        let parser = format.createParser()
        let parsed = parser.parseEOS(validOutput, tools: Self.twoTools)
        XCTAssertFalse(
            parsed.isEmpty,
            "\(format.rawValue): parser failed to parse accepted sample \(validOutput.debugDescription)",
            file: file, line: line)
        XCTAssertTrue(
            parsed.allSatisfy { $0.function.name == expectedToolName },
            "\(format.rawValue): expected parsed tool \(expectedToolName), got \(parsed.map(\.function.name))",
            file: file, line: line)

        // Every rejected output (prose, undeclared tool, wrong named tool) must fail either
        // mid-sequence or at EOS!
        for (rIdx, ids) in rejectedIDLists.enumerated() {
            let g = try JSONSchemaGrammar(tokenizer: tokenizer, ebnf: ebnf)
            var rejected = false
            for id in ids {
                let m = try g.nextTokenMask()
                if !allows(m, id) {
                    rejected = true
                    break
                }
                try g.accept(tokenID: id)
            }
            if !rejected {
                let finalMask = try g.nextTokenMask()
                if !allows(finalMask, 0) {
                    rejected = true
                }
            }
            XCTAssertTrue(
                rejected,
                "\(format.rawValue): expected rejected sample #\(rIdx) (\(rejectedOutputs[rIdx].debugDescription)) to be disallowed",
                file: file, line: line)
        }
    }

    func testAllToolCallFormatsCompileAndEnforceAllowedNames() throws {
        let samples: [(ToolCallFormat, String, String)] = [
            (
                .xmlFunction,
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=wrong_tool>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>"
            ),
            (
                .json,
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>",
                "<tool_call>\n{\"name\": \"wrong_tool\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>"
            ),
            (
                .mimo,
                "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=wrong_tool>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>"
            ),
            (
                .step,
                "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=wrong_tool>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>"
            ),
            (
                .nemotron,
                "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=wrong_tool>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>"
            ),
            (
                .zayaXml,
                "<zyphra_tool_call><function=get_weather><parameter=city>Tokyo</parameter></function></zyphra_tool_call>",
                "<zyphra_tool_call><function=wrong_tool><parameter=city>Tokyo</parameter></function></zyphra_tool_call>"
            ),
            (
                .glm4,
                "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>",
                "<tool_call>wrong_tool<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>"
            ),
            (
                .gemma4,
                "<|tool_call>call:get_weather{city:<|\"|>Tokyo<|\"|>}<tool_call|>",
                "<|tool_call>call:wrong_tool{city:<|\"|>Tokyo<|\"|>}<tool_call|>"
            ),
            (
                .gemma,
                "<start_function_call>call:get_weather{city:<escape>Tokyo<escape>}<end_function_call>",
                "<start_function_call>call:wrong_tool{city:<escape>Tokyo<escape>}<end_function_call>"
            ),
            (
                .minimaxM2,
                "<minimax:tool_call><invoke name=\"get_weather\"><parameter name=\"city\">Tokyo</parameter></invoke></minimax:tool_call>",
                "<minimax:tool_call><invoke name=\"wrong_tool\"><parameter name=\"city\">Tokyo</parameter></invoke></minimax:tool_call>"
            ),
            (
                .minimaxM3,
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">\n]<]minimax[>[<city>Tokyo]<]minimax[>[</city>\n]<]minimax[>[</invoke>\n</tool_call>",
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"wrong_tool\">\n]<]minimax[>[<city>Tokyo]<]minimax[>[</city>\n]<]minimax[>[</invoke>\n</tool_call>"
            ),
            (
                .atem,
                "<atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke></atem:function_calls>",
                "<atem:function_calls><atem:invoke name=\"wrong_tool\"><atem:parameter name=\"city\">Tokyo</atem:parameter></atem:invoke></atem:function_calls>"
            ),
            (
                .mistral,
                "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}",
                "[TOOL_CALLS]wrong_tool[ARGS]{\"city\":\"Tokyo\"}"
            ),
            (
                .lfm2,
                "<|tool_call_start|>[get_weather(city=\"Tokyo\")]<|tool_call_end|>",
                "<|tool_call_start|>[wrong_tool(city=\"Tokyo\")]<|tool_call_end|>"
            ),
            (
                .hunyuan,
                "<tool_calls><tool_call>get_weather<tool_sep><arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call></tool_calls>",
                "<tool_calls><tool_call>wrong_tool<tool_sep><arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call></tool_calls>"
            ),
            (
                .minicpm5,
                "<function name=\"get_weather\"><param name=\"city\">Tokyo</param></function>",
                "<function name=\"wrong_tool\"><param name=\"city\">Tokyo</param></function>"
            ),
            (
                .kimiK2,
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"Tokyo\"}<|tool_call_end|><|tool_calls_section_end|>",
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.wrong_tool:0<|tool_call_argument_begin|>{\"city\":\"Tokyo\"}<|tool_call_end|><|tool_calls_section_end|>"
            ),
            (
                .llama3,
                "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Tokyo\"}}",
                "<|python_tag|>{\"name\":\"wrong_tool\",\"parameters\":{\"city\":\"Tokyo\"}}"
            ),
            (
                .dsml,
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"wrong_tool\"><｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
            ),
            (
                .dsmlV41,
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"get_weather\"><｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
                "<｜DSML｜ calls><｜DSML｜ invoke name=\"wrong_tool\"><｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
            ),
            (
                .ernie55,
                "<ernie:tool_call><invoke name=\"get_weather\"><parameter name=\"city\">Tokyo</parameter></invoke></ernie:tool_call>",
                "<ernie:tool_call><invoke name=\"wrong_tool\"><parameter name=\"city\">Tokyo</parameter></invoke></ernie:tool_call>"
            ),
            (
                .inkling,
                "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|>",
                "<|content_invoke_tool_json|>{\"name\":\"wrong_tool\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|>"
            ),
            (
                .k2Horizon,
                "<ifm|tool_calls><ifm|tool_call>get_weather<ifm|arg_key>city</ifm|arg_key><ifm|arg_value>Tokyo</ifm|arg_value></ifm|tool_call></ifm|tool_calls>",
                "<ifm|tool_calls><ifm|tool_call>wrong_tool<ifm|arg_key>city</ifm|arg_key><ifm|arg_value>Tokyo</ifm|arg_value></ifm|tool_call></ifm|tool_calls>"
            ),
        ]

        XCTAssertEqual(
            Set(samples.map(\.0)), Set(ToolCallFormat.allCases),
            "Every ToolCallFormat case must be covered by ToolChoiceGrammar tests")

        for (format, valid, wrongTool) in samples {
            try checkSampleAccepted(
                format: format,
                constraint: .required,
                validOutput: valid,
                rejectedOutputs: ["Hello", "", wrongTool],
                expectedToolName: "get_weather")
        }
    }

    func testXMLFunctionAlsoAcceptsQwen3JSONAndRejectsOtherToolWhenNamed() throws {
        // Qwen3 non-coder uses .xmlFunction with JSON inside <tool_call>.
        try checkSampleAccepted(
            format: .xmlFunction,
            constraint: .function("search_notes"),
            validOutput: "<tool_call>\n{\"name\": \"search_notes\", \"arguments\": {\"query\": \"budget\"}}\n</tool_call>",
            rejectedOutputs: [
                "Hello",
                "<tool_call>\n<function=get_weather>\n<parameter=city>Tokyo</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>",
            ],
            expectedToolName: "search_notes")
    }

    func testSpecialProtocolTokensAreAdmittedWhileControlTokensStayMasked() throws {
        try MLXMetalTestLock.withLock {
            // Simulate Qwen4-35B where <tool_call> and </tool_call> are special: true,
            // while <|im_start|> is an unrelated special control token.
            let tokenizer = ToolChoiceSyntheticTokenizer(
                specialIDs: [0, 1, 2, 3] // 0=EOS, 1=<|im_start|>, 2=<tool_call>, 3=</tool_call>
            )
            let processor = try ToolChoiceLogitProcessor(
                constraint: .required,
                format: .xmlFunction,
                toolSchemas: Self.twoTools,
                tokenizer: tokenizer,
                stopTokenIDs: [0],
                reasoningParserName: "qwen3",
                promptTail: "<|im_start|>assistant\n<think>\n\n</think>\n\n")
            XCTAssertTrue(processor.isArmed)

            let logits = MLXArray(Array(repeating: Float(0), count: tokenizer.pieces.count))
                .reshaped(1, tokenizer.pieces.count)
            let masked = processor.process(logits: logits).asArray(Float.self)
            XCTAssertNil(processor.constraintFailure)
            XCTAssertEqual(masked[0], -.infinity, "EOS must be masked before tool call")
            XCTAssertEqual(masked[1], -.infinity, "Unrelated special token <|im_start|> must be masked")
            XCTAssertEqual(masked[2], 0, "Protocol token <tool_call> must be admitted even when marked special")
            XCTAssertEqual(masked[4], -.infinity, "Prose token Hello must be masked")
        }
    }

    func testOpenReasoningPassesUnconstrainedThenArmsImmediatelyAfterCloseTag() throws {
        try MLXMetalTestLock.withLock {
            let tokenizer = ToolChoiceSyntheticTokenizer(specialIDs: [0, 1, 2, 3, 14, 15])
            var processor = try ToolChoiceLogitProcessor(
                constraint: .function("search_notes"),
                format: .xmlFunction,
                toolSchemas: Self.twoTools,
                tokenizer: tokenizer,
                stopTokenIDs: [0],
                reasoningParserName: "qwen3",
                promptTail: "<|im_start|>assistant\n<think>\n")

            XCTAssertFalse(processor.isArmed, "Must not constrain while inside open reasoning")

            let zeros = MLXArray(Array(repeating: Float(0), count: tokenizer.pieces.count))
                .reshaped(1, tokenizer.pieces.count)
            // Inside reasoning: prose token 4 ("Hello") and closer token 15 ("</think>") stay finite.
            let thinkingMask = processor.process(logits: zeros).asArray(Float.self)
            XCTAssertEqual(thinkingMask[4], 0, "Prose inside reasoning must stay unconstrained")
            XCTAssertEqual(thinkingMask[15], 0, "Closing tag </think> must stay unconstrained")

            processor.didSample(token: MLXArray(Int32(4))) // "Hello" inside reasoning
            XCTAssertFalse(processor.isArmed)

            processor.didSample(token: MLXArray(Int32(15))) // "</think>" naturally closes reasoning
            XCTAssertTrue(processor.isArmed, "Grammar must arm immediately on </think>")

            // Next token MUST be constrained: "Hello" is now -inf, "<tool_call>" is 0!
            let postThinkMask = processor.process(logits: zeros).asArray(Float.self)
            XCTAssertNil(processor.constraintFailure)
            XCTAssertEqual(postThinkMask[4], -.infinity, "Prose must be masked right after </think>")
            XCTAssertEqual(postThinkMask[2], 0, "<tool_call> must be admitted right after </think>")
        }
    }

    func testBatchEngineEnforcesRequiredAndNamedToolWhileLeavingAutoUnchanged() async throws {
        try await MLXMetalTestLock.withLock {
            let tokenizer = ToolChoiceSyntheticTokenizer(specialIDs: [0, 1, 2, 3, 14, 15])
            let model = ProsePreferringToolModel(vocabSize: tokenizer.pieces.count)
            let config = ModelConfiguration(
                id: "tool-choice-test-qwen",
                toolCallFormat: .xmlFunction,
                reasoningParserName: "qwen3")
            let processor = ToolChoiceTestInputProcessor(tokenizer: tokenizer, configuration: config)
            let context = ModelContext(
                configuration: config, model: model, processor: processor, tokenizer: tokenizer)
            let engine = BatchEngine(context: context, maxBatchSize: 2)
            defer { Task { await engine.shutdown() } }

            // Prompt ending with closed thinking: "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            func makePromptInput() -> LMInput {
                LMInput(
                    text: .init(tokens: MLXArray([Int32(1), 14, 15])),
                    toolSchemas: Self.twoTools)
            }

            // 1. Auto (toolChoiceConstraint == nil): prose-preferring model outputs "Hello".
            let autoParams = GenerateParameters(maxTokens: 16, temperature: 0)
            let autoRes = await Self.collect(await engine.generate(input: makePromptInput(), parameters: autoParams))
            XCTAssertEqual(autoRes.text, "Hello")
            XCTAssertTrue(autoRes.toolCalls.isEmpty)
            XCTAssertNil(autoRes.info?.generationFailure)

            // 2. Required: grammar blocks "Hello" and "wrong_tool", forcing a valid declared tool call.
            var reqParams = GenerateParameters(maxTokens: 32, temperature: 0)
            reqParams.toolChoiceConstraint = .required
            let reqRes = await Self.collect(await engine.generate(input: makePromptInput(), parameters: reqParams))
            XCTAssertNil(reqRes.info?.generationFailure)
            XCTAssertEqual(reqRes.info?.stopReason, .stop)
            XCTAssertEqual(reqRes.toolCalls.count, 1)
            XCTAssertEqual(reqRes.toolCalls.first?.function.name, "get_weather")
            XCTAssertTrue(reqRes.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

            // 3. Named function("search_notes"): even though model prefers get_weather over search_notes,
            // grammar forces search_notes!
            var namedParams = GenerateParameters(maxTokens: 32, temperature: 0)
            namedParams.toolChoiceConstraint = .function("search_notes")
            let namedRes = await Self.collect(await engine.generate(input: makePromptInput(), parameters: namedParams))
            XCTAssertNil(namedRes.info?.generationFailure)
            XCTAssertEqual(namedRes.info?.stopReason, .stop)
            XCTAssertEqual(namedRes.toolCalls.count, 1)
            XCTAssertEqual(namedRes.toolCalls.first?.function.name, "search_notes")

            // 4. Max tokens cut short mid-call retains stopReason == .length with NO fake schema error.
            var shortParams = GenerateParameters(maxTokens: 2, temperature: 0)
            shortParams.toolChoiceConstraint = .required
            let shortRes = await Self.collect(await engine.generate(input: makePromptInput(), parameters: shortParams))
            XCTAssertEqual(shortRes.info?.stopReason, .length)
            XCTAssertNil(shortRes.info?.generationFailure)
        }
    }

    private static func collect(_ stream: AsyncStream<Generation>) async -> (
        text: String, reasoning: String, toolCalls: [ToolCall], info: GenerateCompletionInfo?
    ) {
        var text = ""
        var reasoning = ""
        var toolCalls: [ToolCall] = []
        var info: GenerateCompletionInfo?
        for await event in stream {
            switch event {
            case .chunk(let s): text += s
            case .reasoning(let r): reasoning += r
            case .toolCall(let tc): toolCalls.append(tc)
            case .info(let i): info = i
            default: break
            }
        }
        return (text, reasoning, toolCalls, info)
    }
}

private struct ToolChoiceSyntheticTokenizer: Tokenizer {
    // 0: <eos>
    // 1: <|im_start|>
    // 2: <tool_call>
    // 3: </tool_call>
    // 4: Hello
    // 5: <function=
    // 6: wrong_tool
    // 7: get_weather
    // 8: search_notes
    // 9: >
    // 10: <parameter=city>
    // 11: <parameter=query>
    // 12: Tokyo</parameter>
    // 13: </function>
    // 14: <think>
    // 15: </think>
    let pieces: [String] = [
        "<eos>",
        "<|im_start|>",
        "<tool_call>",
        "</tool_call>",
        "Hello",
        "<function=",
        "wrong_tool",
        "get_weather",
        "search_notes",
        ">",
        "<parameter=city>",
        "<parameter=query>",
        "Tokyo</parameter>",
        "</function>",
        "<think>",
        "</think>",
    ]
    let specialIDs: Set<Int>

    var grammarTokenVocabulary: GrammarTokenVocabulary? {
        GrammarTokenVocabulary(
            vocabulary: pieces, vocabularyType: .raw, specialTokenIDs: specialIDs)
    }
    var bosToken: String? { nil }
    var eosToken: String? { "<eos>" }
    var unknownToken: String? { nil }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        if let idx = pieces.firstIndex(of: text) { return [idx] }
        return []
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { id in
            guard pieces.indices.contains(id) else { return nil }
            if skipSpecialTokens && specialIDs.contains(id) { return nil }
            return pieces[id]
        }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? { pieces.firstIndex(of: token) }
    func convertIdToToken(_ id: Int) -> String? { pieces.indices.contains(id) ? pieces[id] : nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [1, 14, 15] }
}

private struct ToolChoiceTestInputProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let configuration: ModelConfiguration
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(text: .init(tokens: MLXArray([Int32(1), 14, 15])), toolSchemas: input.tools)
    }
}

/// Deterministic mock model whose unmasked logits ALWAYS strongly prefer prose ("Hello" -> EOS),
/// and inside a tool call strongly prefer "wrong_tool" > "get_weather" > "search_notes".
/// Only decoding-time grammar masking can steer it to emit the allowed tool!
private final class ProsePreferringToolModel: Module, LanguageModel, KVCacheDimensionProvider,
    @unchecked Sendable
{
    let vocabSize: Int
    var kvHeads: [Int] { [1] }

    init(vocabSize: Int) {
        self.vocabSize = vocabSize
        super.init()
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        let batch = input.dim(0)
        let seqLen = input.dim(1)
        let lastToken = input[0, seqLen - 1].item(Int.self)
        var scores = Array(repeating: Float(-10), count: vocabSize)
        switch lastToken {
        case 4: // After "Hello", emit EOS
            scores[0] = 100
        case 2: // After "<tool_call>", emit "<function="
            scores[5] = 50
        case 5: // After "<function=", prefer wrong_tool > get_weather > search_notes
            scores[6] = 100
            scores[7] = 50
            scores[8] = 25
        case 6, 7, 8: // After tool name, emit ">"
            scores[9] = 50
        case 9: // After ">", prefer city param > query param
            scores[10] = 50
            scores[11] = 25
        case 10, 11: // After "<parameter=...>", emit value + "</parameter>"
            scores[12] = 50
        case 12: // After "Tokyo</parameter>", close "</function>"
            scores[13] = 50
        case 13: // After "</function>", close "</tool_call>"
            scores[3] = 50
        case 3: // After "</tool_call>", emit EOS
            scores[0] = 50
        default: // Initial token after prompt: strongly prefer "Hello", fallback "<tool_call>"
            scores[4] = 100
            scores[2] = 10
        }
        let row = MLXArray(scores).reshaped(1, 1, vocabSize)
        if batch == 1 && seqLen == 1 { return row }
        return MLX.broadcast(row, to: [batch, seqLen, vocabSize])
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }
}
