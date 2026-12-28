import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import Testing

/// Every engine cuts a chat before its last user message, and keeps the state there, only if the processor says
/// where that message starts. A processor that leaves it out makes an edited message prefill the whole chat again.
@Suite("Processors declare where the last user message starts", .serialized)
struct LastUserMessageBoundaryTests {
    /// One token per byte, one per role and one per message end.
    struct ChatTokenizer: GenerationPromptControllableTokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map { 100 + Int($0) } }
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
            let roles = ["system": 10, "user": 11, "assistant": 12]
            var tokens = [1]
            for message in messages {
                let content = message["content"]
                let text = content as? String
                    ?? (content as? [[String: any Sendable]] ?? []).compactMap { $0["text"] as? String }.joined()
                tokens += [roles[message["role"] as? String ?? ""] ?? 13] + encode(text: text, addSpecialTokens: false)
                tokens.append(20)
            }
            return addGenerationPrompt ? tokens + [12, 14] : tokens
        }
    }

    static let last = "And now the last question"

    private func check(_ processor: any UserInputProcessor) async throws {
        try await MLXMetalTestLock.withLock {
            let prepared = try await processor.prepare(input: UserInput(chat: [
                .system(String(repeating: "s", count: 300)), .user(String(repeating: "u", count: 300)),
                .assistant(String(repeating: "a", count: 300)), .user(Self.last),
            ]))
            let ids = try #require(prepared.text.tokenIds)
            #expect(!prepared.cacheStablePrefixTokenCounts.isEmpty)
            let boundary = try #require(prepared.cachePreFinalUserBoundary)
            #expect(Array(ids[boundary...]) == [11] + Self.last.utf8.map { 100 + Int($0) } + [20, 12, 14])
        }
    }

    @Test("GLM-5 processor") func glm() async throws {
        let config = try JSONDecoder().decode(
            Glm5NextImageProcessorConfiguration.self,
            from: Data(
                """
                {"image_mean":[0,0,0],"image_std":[1,1,1],"patch_size":14,
                 "merge_size":2,"temporal_patch_size":2,"min_image_tokens":1,"max_image_tokens":16}
                """.utf8))
        try await check(Glm5NextProcessor(config: config, tokenizer: ChatTokenizer(), imageToken: 99))
    }

    @Test("MiniCPM-V 4.7 processor") func miniCPM() async throws {
        try await check(MiniCPMV47Processor(MiniCPMV47ProcessorConfiguration(), tokenizer: ChatTokenizer()))
    }
}
