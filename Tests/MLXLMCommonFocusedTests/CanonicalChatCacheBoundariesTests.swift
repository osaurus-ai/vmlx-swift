// Copyright © 2026 Osaurus AI. All rights reserved.

@testable import MLXLMCommon
import Testing

@Suite("Canonical chat cache boundaries")
struct CanonicalChatCacheBoundariesTests {
    private enum RequiredUserError: Error {
        case missingUser
    }

    private struct BoundaryTokenizer: GenerationPromptControllableTokenizer {
        let breakStablePrefix: Bool

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: additionalContext,
                addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            var result = [1]
            let leadingInstructions = messages.prefix {
                let role = $0["role"] as? String
                return role == "system" || role == "developer"
            }
            if breakStablePrefix, messages.count == leadingInstructions.count {
                result = [7]
            }
            for message in leadingInstructions {
                result.append((message["role"] as? String) == "system" ? 10 : 11)
            }
            if tools?.isEmpty == false {
                result.append(20)
            }
            if let thinking = additionalContext?["enable_thinking"] as? Bool {
                result.append(thinking ? 21 : 22)
            }
            for message in messages.dropFirst(leadingInstructions.count) {
                switch message["role"] as? String {
                case "user": result.append(30)
                case "assistant": result.append(40)
                default: result.append(50)
                }
            }
            if addGenerationPrompt {
                result.append(99)
            }
            return result
        }
    }

    private struct ContentBoundaryTokenizer: GenerationPromptControllableTokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: additionalContext,
                addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            var result = [1]
            for message in messages {
                switch message["role"] as? String {
                case "system":
                    result.append(10)
                    result.append(contentsOf: contentTokens(message))
                case "developer":
                    result.append(11)
                    result.append(contentsOf: contentTokens(message))
                case "user":
                    result.append(30)
                    result.append(contentsOf: contentTokens(message))
                case "assistant":
                    result.append(40)
                    result.append(contentsOf: contentTokens(message))
                default:
                    result.append(50)
                    result.append(contentsOf: contentTokens(message))
                }
            }
            if tools?.isEmpty == false {
                result.append(20)
            }
            if addGenerationPrompt {
                result.append(99)
            }
            return result
        }

        private func contentTokens(_ message: [String: any Sendable]) -> [Int] {
            let content = message["content"] as? String ?? ""
            return content.unicodeScalars.map { 1_000 + Int($0.value) }
        }
    }

    private let tools: [[String: any Sendable]] = [["type": "function"]]

    /// Minimal Qwen 3.5-shaped tokenizer: system/tool-only renders are
    /// rejected, while a user query makes the same leading instruction rail
    /// renderable. The user content token is deliberately different for each
    /// probe so the stable boundary stops before user-controlled text.
    private struct RequiredUserTokenizer: GenerationPromptControllableTokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: additionalContext,
                addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            guard let user = messages.first(where: { $0["role"] as? String == "user" }),
                  let content = user["content"] as? String
            else {
                throw RequiredUserError.missingUser
            }

            var result = [1]
            if messages.first?["role"] as? String == "system" {
                result.append(10)
            }
            if tools?.isEmpty == false {
                result.append(20)
            }
            result.append(30) // user-turn header
            switch content.first {
            case "0": result.append(60)
            case "z": result.append(61)
            default: result.append(62)
            }
            result.append(31) // user-turn close
            if addGenerationPrompt {
                result.append(99)
            }
            return result
        }
    }

    /// DSV4-shaped: the generation rail is appended only after a
    /// user/developer turn, so a transcript ending in an assistant turn (an
    /// agent-loop continuation) renders identically with and without the
    /// generation prompt.
    private struct ContinuationRailTokenizer: GenerationPromptControllableTokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages,
                tools: tools,
                additionalContext: additionalContext,
                addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            var result = [1]
            for message in messages {
                switch message["role"] as? String {
                case "system":
                    result.append(10)
                    // Tool schemas render inside the system turn, as they do in
                    // every real template — keeping them here is what makes an
                    // earlier message list a true token prefix of a later one.
                    if tools?.isEmpty == false { result.append(20) }
                case "user": result.append(30)
                case "assistant": result.append(40)
                default: result.append(50)
                }
            }
            // The rail exists only when an assistant turn is being OPENED.
            let lastRole = messages.last?["role"] as? String
            if addGenerationPrompt, lastRole != "assistant", lastRole != "tool" {
                result.append(99)
            }
            return result
        }
    }

    /// Raptor/Qwen-shaped separator rewrite: an open generation rail carries a
    /// newline before `<role>`, while materialising the assistant continuation
    /// removes that newline. A no-generation render alone therefore publishes
    /// one token too far into history.
    private struct RewrittenAssistantSeparatorTokenizer: GenerationPromptControllableTokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools,
                additionalContext: additionalContext, addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            var result = [1]
            for message in messages {
                switch message["role"] as? String {
                case "system": result.append(10)
                case "user": result.append(30)
                case "assistant":
                    result.append(157_151) // <role>
                    let content = message["content"] as? String ?? ""
                    result.append(content.first == "0" ? 60 : 61)
                default: result.append(50)
                }
            }
            if addGenerationPrompt {
                result.append(198) // newline present only on the open rail
                result.append(157_151)
                result.append(40)
            } else if messages.last?["role"] as? String == "user" {
                result.append(198)
            }
            return result
        }
    }

    @Test("history boundary excludes a separator rewritten by the next assistant continuation")
    func rewrittenAssistantSeparatorIsExcludedFromHistoryBoundary() throws {
        let tokenizer = RewrittenAssistantSeparatorTokenizer()
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "rules"],
            ["role": "user", "content": "read two files"],
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil,
            addGenerationPrompt: true)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: prompt)

        #expect(prompt == [1, 10, 30, 198, 157_151, 40])
        // The old no-generation boundary was 4 and included token 198. The
        // future structured assistant render has <role> at index 3, so only
        // the first three tokens are cross-turn stable.
        #expect(boundaries.all.contains(3))
        #expect(!boundaries.all.contains(4))
    }

    @Test("a trailing assistant continuation still publishes a history boundary")
    func trailingAssistantContinuationPublishesHistoryBoundary() {
        let tokenizer = ContinuationRailTokenizer()
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "instructions"],
            ["role": "user", "content": "build it"],
            ["role": "assistant", "content": "working"],
        ]
        let promptTokens = try! tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil,
            addGenerationPrompt: true)

        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: promptTokens)

        // Without the continuation fallback the whole-list render equals the
        // prompt, the strict `<` rejects it, and `all` collapses to the stable
        // prefix only — which is what made every DSV4 agent-loop turn
        // cold-prefill the entire growing transcript.
        let history = boundaries.all.filter { !boundaries.stable.contains($0) }
        #expect(!history.isEmpty, "history boundary was dropped for a continuation turn")

        // Whatever it published must still be a real, strictly shorter,
        // exact token prefix of the prompt.
        for boundary in boundaries.all {
            #expect(boundary < promptTokens.count)
            let rendered = try! tokenizer.applyChatTemplate(
                messages: Array(messages.dropLast()), tools: tools,
                additionalContext: nil, addGenerationPrompt: false)
            if boundary == rendered.count {
                #expect(promptTokens.prefix(boundary).elementsEqual(rendered))
            }
        }
    }

    @Test("a transcript ending in a tool result still publishes a history boundary")
    func trailingToolResultPublishesHistoryBoundary() {
        // The post-turn re-warm after a TOOL call ends with the tool result,
        // not with an assistant turn. Live DSV4 rows showed those re-warms
        // missing in a fixed pattern — stored N, next fetch asks N+2, MISS:
        //   store 2084 -> fetch 2086 MISS
        //   store 2286 -> fetch 2288 MISS
        //   store 2756 -> fetch 2758 MISS
        // while the visible turn that followed restored the same entry fine.
        // If a format appends no rail for this shape either, the same strict
        // `<` drops the boundary, so the fallback must cover it.
        let tokenizer = ContinuationRailTokenizer()
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "instructions"],
            ["role": "user", "content": "write a file"],
            ["role": "assistant", "content": "calling the tool"],
            ["role": "tool", "content": "{\"ok\":true}"],
        ]
        let promptTokens = try! tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil,
            addGenerationPrompt: true)

        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: promptTokens)

        let history = boundaries.all.filter { !boundaries.stable.contains($0) }
        #expect(!history.isEmpty, "history boundary was dropped for a tool-result turn")
        for boundary in boundaries.all { #expect(boundary < promptTokens.count) }
    }

    @Test("stable system and tool prefix is distinct from full history")
    func stableSystemToolPrefix() throws {
        let tokenizer = BoundaryTokenizer(breakStablePrefix: false)
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "rules"],
            ["role": "user", "content": "first task"],
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: prompt)

        #expect(prompt == [1, 10, 20, 30, 99])
        #expect(boundaries.stable == [3])
        #expect(boundaries.all == [3, 4])
    }

    @Test("tool-only stable prefix is reusable when the template proves it")
    func toolOnlyStablePrefix() throws {
        let tokenizer = BoundaryTokenizer(breakStablePrefix: false)
        let messages: [[String: any Sendable]] = [
            ["role": "user", "content": "first task"]
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: prompt)

        #expect(prompt == [1, 20, 30, 99])
        #expect(boundaries.stable == [2])
        #expect(boundaries.all == [2, 3])
    }

    @Test("template rewrites fail closed instead of storing a false prefix")
    func nonPrefixStableRenderIsRejected() throws {
        let tokenizer = BoundaryTokenizer(breakStablePrefix: true)
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "rules"],
            ["role": "user", "content": "first task"],
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: prompt)

        #expect(boundaries.stable.isEmpty)
        #expect(boundaries.all == [4])
    }

    @Test("a bare BOS without system instructions or tools is not persisted")
    func noStableMaterialDoesNotCreateBoundary() throws {
        let tokenizer = BoundaryTokenizer(breakStablePrefix: false)
        let messages: [[String: any Sendable]] = [
            ["role": "user", "content": "first task"]
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: nil,
            additionalContext: nil,
            promptTokens: prompt)

        #expect(boundaries.stable.isEmpty)
        #expect(boundaries.all == [2])
    }

    @Test("required-user templates derive a stable prefix without user content")
    func requiredUserTemplateUsesProbeDerivedStablePrefix() throws {
        let tokenizer = RequiredUserTokenizer()
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "rules"],
            ["role": "user", "content": "actual request"],
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: prompt)

        #expect(prompt == [1, 10, 20, 30, 62, 31, 99])
        #expect(boundaries.stable == [4])
        #expect(boundaries.all == [4, 6])
        #expect(Array(prompt.prefix(try #require(boundaries.stable.first)))
            == [1, 10, 20, 30])
    }

    /// Gemma 3 and Mistral 7B have no system turn: the template writes the instructions into the first user turn, so
    /// without a user message it writes the start token alone.
    private struct InstructionsInUserTurnTokenizer: GenerationPromptControllableTokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) + 1000 } }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext, addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            func content(_ message: [String: any Sendable]) -> [Int] {
                encode(text: message["content"] as? String ?? "", addSpecialTokens: false)
            }
            var result = [1]
            let instructions = messages.prefix { $0["role"] as? String == "system" }
            for (index, message) in messages.dropFirst(instructions.count).enumerated() {
                result.append(message["role"] as? String == "user" ? 30 : 40)
                if index == 0 { instructions.forEach { result += content($0) + [2] } }
                result += content(message) + [31]
            }
            return result + (addGenerationPrompt ? [40] : [])
        }
    }

    @Test("instructions that a template writes into the first user turn are a stable prefix",
          arguments: [["You are the archive."], ["0"], ["You are the archive.", "Answer briefly."]])
    func instructionsInTheUserTurnAreStable(instructions: [String]) throws {
        let tokenizer = InstructionsInUserTurnTokenizer()
        let system: [[String: any Sendable]] = instructions.map { ["role": "system", "content": $0] }
        func chat(_ question: String) throws -> (tokens: [Int], boundaries: CanonicalChatCacheBoundaries) {
            let messages = system + [["role": "user", "content": question]]
            let tokens = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
            return (
                tokens,
                canonicalChatCacheBoundaries(
                    tokenizer: tokenizer, messages: messages, tools: nil, additionalContext: nil,
                    promptTokens: tokens)
            )
        }

        // The start token, the user turn's token, and each instruction with its separator.
        let expected = 2 + instructions.reduce(0) { $0 + $1.count + 1 }
        let first = try chat("What does rule 3 say?")
        let second = try chat("Name a crate.")

        #expect(first.boundaries.stable == [expected])
        #expect(second.boundaries.stable == [expected])
        #expect(first.tokens.prefix(expected) == second.tokens.prefix(expected))
        #expect(first.boundaries.all.contains(expected))
    }

    @Test("instructions with a turn of their own keep the boundary at their end", arguments: ["archive", "0"])
    func instructionsWithTheirOwnTurnKeepTheirBoundary(instructions: String) throws {
        let tokenizer = ContentBoundaryTokenizer()
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": instructions], ["role": "user", "content": "question"],
        ]
        let alone = try tokenizer.applyChatTemplate(
            messages: [messages[0]], tools: nil, additionalContext: nil, addGenerationPrompt: false)
        let prompt = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)

        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer, messages: messages, tools: nil, additionalContext: nil, promptTokens: prompt)

        #expect(boundaries.stable == [alone.count])
    }

    @Test("static system hint preserves an earlier reusable boundary inside a mutable system message")
    func staticSystemHintAddsEarlierBoundaryInsideMutableSystemMessage() throws {
        let tokenizer = ContentBoundaryTokenizer()
        let staticPrefix = "STATIC PROMPT"
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": staticPrefix + "\nmutable-db-schema-v1"],
            ["role": "user", "content": "create the next table"],
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: nil)
        let withoutHint = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: prompt)
        let withHint = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: nil,
            promptTokens: prompt,
            staticSystemPrefix: staticPrefix)

        let hintedBoundary = try #require(withHint.stable.first)
        let fullSystemBoundary = try #require(withoutHint.stable.first)
        #expect(hintedBoundary < fullSystemBoundary)
        #expect(withHint.stable.contains(fullSystemBoundary))
        #expect(withHint.all.contains(hintedBoundary))
        #expect(Array(prompt.prefix(hintedBoundary)).last == 1_010)
    }

    @Test("template configuration changes produce a different stable token prefix")
    func configurationChangeInvalidatesStablePrefix() throws {
        let tokenizer = BoundaryTokenizer(breakStablePrefix: false)
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "rules"],
            ["role": "user", "content": "first task"],
        ]
        let enabledContext: [String: any Sendable] = ["enable_thinking": true]
        let disabledContext: [String: any Sendable] = ["enable_thinking": false]
        let enabledPrompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: enabledContext)
        let disabledPrompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: tools, additionalContext: disabledContext)
        let enabled = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: enabledContext,
            promptTokens: enabledPrompt)
        let disabled = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: tools,
            additionalContext: disabledContext,
            promptTokens: disabledPrompt)

        let enabledBoundary = try #require(enabled.stable.first)
        let disabledBoundary = try #require(disabled.stable.first)
        #expect(Array(enabledPrompt.prefix(enabledBoundary))
            != Array(disabledPrompt.prefix(disabledBoundary)))
    }

    /// Builds a long alternating transcript: one 600-scalar system message
    /// plus `turns` further 600-scalar messages. `ContentBoundaryTokenizer`
    /// emits one token per scalar, so each message is ~601 tokens — wide
    /// enough to clear the ladder's 512-token minimum gap.
    private func longTranscript(turns: Int) -> [[String: any Sendable]] {
        var messages: [[String: any Sendable]] = [
            ["role": "system", "content": String(repeating: "s", count: 600)]
        ]
        for index in 0..<turns {
            messages.append([
                "role": index.isMultiple(of: 2) ? "user" : "assistant",
                "content": String(repeating: index.isMultiple(of: 2) ? "u" : "a", count: 600)
                    + String(index),
            ])
        }
        return messages
    }

    /// Every published boundary must be reproducible as the exact token
    /// render of some message prefix. This is the invariant the ladder must
    /// not weaken: more rungs, but never a rung that isn't byte-identical.
    private func assertEveryBoundaryIsAnExactMessagePrefix(
        _ boundaries: CanonicalChatCacheBoundaries,
        tokenizer: some GenerationPromptControllableTokenizer,
        messages: [[String: any Sendable]],
        promptTokens: [Int]
    ) {
        for boundary in boundaries.all {
            #expect(boundary > 0)
            #expect(boundary < promptTokens.count)
            let matchesSomeMessagePrefix = (0...messages.count).contains { count in
                guard let rendered = try? tokenizer.applyChatTemplate(
                    messages: Array(messages.prefix(count)), tools: nil,
                    additionalContext: nil, addGenerationPrompt: false),
                    rendered.count == boundary
                else { return false }
                return promptTokens.prefix(boundary).elementsEqual(rendered)
            }
            #expect(
                matchesSomeMessagePrefix,
                "a published boundary is not an exact render of any message prefix")
        }
    }

    @Test("intermediate history rungs are published between the stable prefix and the newest turn")
    func historyLadderFillsTheGapAboveTheStablePrefix() throws {
        // Live DSV4 published all=[1114, 2643, 5434] for a 5436-token prompt:
        // a 2.8k-token span with no stored entry. Two sends in that session
        // fell back to the frozen 2643 stable prefix and re-prefilled 1948 and
        // 2044 tokens that were still valid prefixes.
        let tokenizer = ContentBoundaryTokenizer()
        let messages = longTranscript(turns: 10)
        let promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil,
            addGenerationPrompt: true)

        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: nil,
            additionalContext: nil,
            promptTokens: promptTokens)

        let stableFloor = try #require(boundaries.stable.last)
        let history = boundaries.all.filter { !boundaries.stable.contains($0) }
        let historyTop = try #require(history.max())

        // The regression: a single history boundary leaves the whole span
        // between the stable floor and the newest turn uncovered.
        #expect(
            history.count > 1,
            "only one history boundary published; a mid-transcript divergence still falls back to the stable prefix")

        let rungs = history.filter { $0 != historyTop }.sorted()
        #expect(rungs.count <= 3, "ladder must stay bounded: extra rungs cost a disk store each")
        for (index, rung) in rungs.enumerated() {
            #expect(rung - stableFloor >= 512)
            let nextHigher = index + 1 < rungs.count ? rungs[index + 1] : historyTop
            #expect(nextHigher - rung >= 512, "rungs must be spaced to be worth their store")
        }

        assertEveryBoundaryIsAnExactMessagePrefix(
            boundaries, tokenizer: tokenizer, messages: messages,
            promptTokens: promptTokens)
    }

    @Test("a short transcript publishes no extra rungs")
    func historyLadderStaysOffWhenTheGapIsSmall() throws {
        // The rungs are only worth their disk store when they skip real
        // prefill; a two-turn chat must keep the old single-boundary shape.
        let tokenizer = ContentBoundaryTokenizer()
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "instructions"],
            ["role": "user", "content": "hello"],
        ]
        let promptTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil,
            addGenerationPrompt: true)

        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer,
            messages: messages,
            tools: nil,
            additionalContext: nil,
            promptTokens: promptTokens)

        let history = boundaries.all.filter { !boundaries.stable.contains($0) }
        #expect(history.count <= 1)
        assertEveryBoundaryIsAnExactMessagePrefix(
            boundaries, tokenizer: tokenizer, messages: messages,
            promptTokens: promptTokens)
    }

    /// Two shapes of real templates in which the start of the last user message was not found. One token per scalar;
    /// the other tokens are below 40.
    enum TemplateShape: CaseIterable, Sendable {
        /// Nothing follows the last message, so the prompt ends where the history ends: Inkling 2, Mistral 3, K2-Think.
        case noGenerationPrompt
        /// An answer shows its thinking block only while no user message follows it: Qwen 3.6, gpt-oss, Olmo 3. The
        /// chat without its last message is then not a prefix of the prompt.
        case thinkingInLastAnswer
    }

    private struct ShapedTokenizer: GenerationPromptControllableTokenizer {
        let shape: TemplateShape
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) } }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext, addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?, addGenerationPrompt: Bool
        ) throws -> [Int] {
            let lastUser = messages.lastIndex { $0["role"] as? String == "user" } ?? -1
            var tokens: [Int] = []
            for (index, message) in messages.enumerated() {
                let role = message["role"] as? String
                tokens.append(role == "system" ? 1 : role == "user" ? 2 : 3)
                if shape == .thinkingInLastAnswer, role == "assistant", index > lastUser { tokens += [30, 31] }
                for part in message["content"] as? [[String: any Sendable]] ?? [["text": message["content"] ?? ""]] {
                    tokens += (part["text"] as? String).map { encode(text: $0, addSpecialTokens: false) } ?? [7]
                }
                tokens.append(9)
            }
            return addGenerationPrompt && shape == .thinkingInLastAnswer ? tokens + [3, 30] : tokens
        }
    }

    private func boundaries(
        _ messages: [[String: any Sendable]], _ shape: TemplateShape
    ) throws -> (prompt: [Int], boundaries: CanonicalChatCacheBoundaries) {
        let tokenizer = ShapedTokenizer(shape: shape)
        let prompt = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        return (
            prompt,
            canonicalChatCacheBoundaries(
                tokenizer: tokenizer, messages: messages, tools: nil, additionalContext: nil, promptTokens: prompt)
        )
    }

    @Test(
        "The start of the last user message is found, whatever the message is",
        arguments: TemplateShape.allCases, ["Which pier?", "0 crates?", "z"])
    func lastUserMessageStart(shape: TemplateShape, text: String) throws {
        let earlier = longTranscript(turns: 2)
        let (prompt, found) = try boundaries(earlier + [["role": "user", "content": text]], shape)
        let boundary = try #require(found.preFinalUserBoundary)
        // One token for the role, 600 + 1 for the text, one for the end; the first message has no number.
        let start = 602 + 603 + 603
        #expect((start ... start + 1).contains(boundary), "found \(boundary), the message starts at \(start)")

        let (edited, again) = try boundaries(earlier + [["role": "user", "content": "Name the crate."]], shape)
        #expect(again.preFinalUserBoundary == boundary)
        #expect(edited.prefix(boundary).elementsEqual(prompt.prefix(boundary)))
    }

    @Test("A picture in the last user message stays behind the boundary", arguments: TemplateShape.allCases)
    func lastUserMessageWithPicture(shape: TemplateShape) throws {
        let parts: [[String: any Sendable]] = [["type": "image"], ["type": "text", "text": "Which pier?"]]
        let (prompt, found) = try boundaries(longTranscript(turns: 2) + [["role": "user", "content": parts]], shape)
        let boundary = try #require(found.preFinalUserBoundary)
        #expect(boundary <= (try #require(prompt.firstIndex(of: 7))))
        #expect(boundary >= 602 + 603 + 603)
    }

    /// Caches that cannot be rolled back (sliding windows, recurrent state) are kept only at the last entry of `all`.
    @Test("Without a generation prompt, the history ends where the last user message starts")
    func lastUserMessageStartEndsTheHistory() throws {
        let messages = longTranscript(turns: 2) + [["role": "user", "content": "Which pier?"]]
        let (_, found) = try boundaries(messages, .noGenerationPrompt)
        #expect(found.all.last == (try #require(found.preFinalUserBoundary)))

        // With one, the boundary before it is further on.
        let (_, usual) = try boundaries(messages, .thinkingInLastAnswer)
        #expect(try #require(usual.all.last) > (try #require(usual.preFinalUserBoundary)))
    }

    @Test("A template without a generation prompt has history rungs, too")
    func rungsWithoutGenerationPrompt() throws {
        let messages = longTranscript(turns: 11)
        let (prompt, found) = try boundaries(messages, .noGenerationPrompt)
        let rungs = found.all.filter { !found.stable.contains($0) }
        #expect((1 ... 3).contains(rungs.count), "\(rungs)")
        assertEveryBoundaryIsAnExactMessagePrefix(
            found, tokenizer: ShapedTokenizer(shape: .noGenerationPrompt), messages: messages, promptTokens: prompt)
    }

    /// K2 Horizon shape: the template requires a thinking field on assistant messages and, under
    /// swift-jinja, renders error text (here 900…) for one without it instead of throwing. Real history
    /// carries `reasoning_content` (K2HorizonTemplateContract.prepare); the continuation probe's bare
    /// assistant message does not. The history boundary must fall back to the exact no-generation
    /// boundary, not the probe's 1-token LCP.
    private struct ThinkingFieldTokenizer: GenerationPromptControllableTokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext,
                addGenerationPrompt: true)
        }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?, addGenerationPrompt: Bool
        ) throws -> [Int] {
            if messages.contains(where: {
                ($0["role"] as? String) == "assistant" && $0["reasoning_content"] == nil
            }) {
                return [1, 900, 901, 902, 903, 904, 905, 906, 907, 908, 909, 910, 911, 912]
            }
            var result = [1]
            for message in messages {
                switch message["role"] as? String {
                case "system": result += [10, 11, 12]
                case "user": result += [30, 31, 32, 33]
                case "assistant": result += [40, 41, 42, 43]
                default: result += [50]
                }
                result.append(60)  // end of message
            }
            // Generation rail that history renders differently (`<ifm|think_faster>` vs `<ifm|think>`).
            if addGenerationPrompt { result += [70, 71, 72] }
            return result
        }
    }

    @Test("A rejected continuation probe does not collapse the history boundary to BOS")
    func rejectedContinuationProbeFallsBackToExactBoundary() throws {
        let tokenizer = ThinkingFieldTokenizer()
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "s"],
            ["role": "user", "content": "u1"],
            ["role": "assistant", "content": "a1", "reasoning_content": ""],
            ["role": "user", "content": "u2"],
        ]
        let prompt = try tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil)
        let noGeneration = try tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil, addGenerationPrompt: false)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer, messages: messages, tools: nil, additionalContext: nil,
            promptTokens: prompt)
        #expect(!boundaries.all.contains(1), "bogus 1-token boundary: \(boundaries.all)")
        #expect(boundaries.all.contains(noGeneration.count), "all=\(boundaries.all)")
        // The next turn's prompt (history rendered, generation rail gone) starts with it.
        var next = messages
        next.append(["role": "assistant", "content": "a2", "reasoning_content": ""])
        next.append(["role": "user", "content": "u3"])
        let nextPrompt = try tokenizer.applyChatTemplate(
            messages: next, tools: nil, additionalContext: nil)
        #expect(Array(nextPrompt.prefix(noGeneration.count)) == noGeneration)
    }

    /// Models Qwen3.5 / Holo4-35B's `loop.index0 > ns.last_query_index` rule:
    /// assistant messages after the last user query include `<think>\n`, while
    /// earlier assistant messages strip `<think>` once a newer user turn arrives.
    private struct LastQueryThinkingStripTokenizer: GenerationPromptControllableTokenizer {
        func encode(text: String) -> [Int] { [] }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var eosTokenId: Int? { nil }
        var unknownToken: String? { nil }
        var unknownTokenId: Int? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext,
                addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            let lastUserIdx = messages.lastIndex { ($0["role"] as? String) == "user" } ?? -1
            var result: [Int] = []
            for (idx, message) in messages.enumerated() {
                switch message["role"] as? String {
                case "user":
                    result += [10, 11, 12, 13, 14]  // <|im_start|>user\n...<|im_end|>\n
                case "assistant":
                    result += [20, 21]              // <|im_start|>assistant\n
                    if idx > lastUserIdx {
                        result += [30, 31]          // <think>\n (kept only after last user query)
                    }
                    let c = (message["content"] as? String) ?? ""
                    result.append(c == "z" ? 42 : 41)
                    result += [14]                  // <|im_end|>\n
                default:
                    break
                }
            }
            if addGenerationPrompt {
                result += [20, 21, 30, 31]          // <|im_start|>assistant\n<think>\n
            }
            return result
        }
    }

    @Test("Thinking-stripping templates place the history boundary BEFORE <think> so follow-up user turns hit")
    func lastQueryThinkingStripBoundaryHitsOnFollowupUserTurn() throws {
        let tokenizer = LastQueryThinkingStripTokenizer()
        let turn1: [[String: any Sendable]] = [["role": "user", "content": "u1"]]
        let prompt1 = try tokenizer.applyChatTemplate(
            messages: turn1, tools: nil, additionalContext: nil)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer, messages: turn1, tools: nil, additionalContext: nil,
            promptTokens: prompt1)
        let top = try #require(boundaries.all.max())
        // Turn 2 adds an assistant reply + a new user turn; the template strips [30, 31] (<think>\n)
        // from assistant1. Turn 1's top boundary MUST be a prefix of Turn 2's prompt!
        let turn2: [[String: any Sendable]] = [
            ["role": "user", "content": "u1"],
            ["role": "assistant", "content": "a1"],
            ["role": "user", "content": "u2"],
        ]
        let prompt2 = try tokenizer.applyChatTemplate(
            messages: turn2, tools: nil, additionalContext: nil)
        // Not 7 (after <|im_start|>assistant\n) either: that would miss when the reply itself is dropped.
        #expect(top == 5, "expected boundary at the end of the user message (5), got \(top)")
        #expect(Array(prompt2.prefix(top)) == Array(prompt1.prefix(top)))
    }

    /// Qwen3.8-shaped with thinking on: the generation rail opens `<think>\n`, and history renders a reply without
    /// reasoning as `<think>\n\n</think>\n\n`, so the rail's `<think>` is shared with a reply that comes back.
    private struct ThinkingRailTokenizer: GenerationPromptControllableTokenizer {
        enum ConsecutiveUsers { case rendered, thrown, renderedAsError }
        struct RolesMustAlternate: Error {}

        var consecutiveUsers = ConsecutiveUsers.rendered

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext,
                addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            let (start, end, newline, blankLine, think, endThink) = (1, 2, 3, 4, 5, 6)
            let roles = ["system": 10, "user": 11, "assistant": 12, "tool": 13]
            var result: [Int] = []
            var previous: String?
            for message in messages {
                let role = message["role"] as? String ?? ""
                if role == "user", previous == "user" {
                    switch consecutiveUsers {
                    case .rendered: break
                    case .thrown: throw RolesMustAlternate()
                    case .renderedAsError: return [start, 99]
                    }
                }
                previous = role
                result += [start, roles[role] ?? 14, newline]
                if role == "assistant" { result += [think, blankLine, endThink, blankLine] }
                result += (message["content"] as? String ?? "").unicodeScalars.map { 1_000 + Int($0.value) }
                result += [end, newline]
            }
            if addGenerationPrompt { result += [start, roles["assistant"]!, newline, think, newline] }
            return result
        }
    }

    /// A reply that is all reasoning, cut off before any visible text, comes back from an OpenAI-style client as an
    /// empty assistant message, and a host may drop that. The next user turn then follows this one directly.
    @Test("the history boundary survives a reply that is dropped from the next prompt", arguments: ["user", "tool"])
    func historyBoundarySurvivesDroppedReply(lastRole: String) throws {
        let tokenizer = ThinkingRailTokenizer()
        var messages: [[String: any Sendable]] = [
            ["role": "system", "content": "s"], ["role": "user", "content": "q1"],
        ]
        if lastRole == "tool" {
            messages += [["role": "assistant", "content": "call"], ["role": "tool", "content": "result"]]
        }
        let prompt = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        let history = try tokenizer.applyChatTemplate(
            messages: messages, tools: nil, additionalContext: nil, addGenerationPrompt: false)
        let top = try #require(
            canonicalChatCacheBoundaries(
                tokenizer: tokenizer, messages: messages, tools: nil, additionalContext: nil, promptTokens: prompt
            ).all.max())

        #expect(top == history.count + 1, "the newest message, and the turn opener that every role shares")
        let nextUser: [String: any Sendable] = ["role": "user", "content": "q2"]
        for reply in [[], [["role": "assistant", "content": "a"]]] as [[[String: any Sendable]]] {
            let next = try tokenizer.applyChatTemplate(
                messages: messages + reply + [nextUser], tools: nil, additionalContext: nil)
            #expect(next.prefix(top) == prompt.prefix(top), "\(reply.isEmpty ? "dropped" : "kept") reply")
        }
    }

    @Test("a template that rejects two user turns in a row keeps its continuation boundary", arguments: [false, true])
    func rejectedDroppedReplyProbeKeepsContinuationBoundary(rendersError: Bool) throws {
        let tokenizer = ThinkingRailTokenizer(consecutiveUsers: rendersError ? .renderedAsError : .thrown)
        let messages: [[String: any Sendable]] = [
            ["role": "system", "content": "s"], ["role": "user", "content": "q1"],
        ]
        let prompt = try tokenizer.applyChatTemplate(messages: messages, tools: nil, additionalContext: nil)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tokenizer, messages: messages, tools: nil, additionalContext: nil, promptTokens: prompt)
        #expect(boundaries.all.max() == prompt.count - 1, "through the rail's <think>: \(boundaries.all)")
    }
}
