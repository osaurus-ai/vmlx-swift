import Foundation
import MLXLMCommon
import Testing

@testable import MLXVLM

/// A vision model also answers with tool calls. Its message generator must hand them on, with the results: without
/// them the model sees an empty answer, and the Mistral templates refuse the chat from the next turn on.
@Suite("Vision models see the tool calls of a chat")
struct VLMToolCallMessageTests {
    struct Family: Sendable, CustomTestStringConvertible {
        var testDescription: String
        var generator: any MessageGenerator
    }

    /// A tool result as a list of parts is printed as such by these templates: "[{'type': 'text', …}]".
    static let plainResults = [
        Family(testDescription: "Mistral 3", generator: Mistral3MessageGenerator()),
        Family(testDescription: "GLM-4V", generator: Glm4vMessageGenerator()),
        Family(testDescription: "GLM-OCR", generator: GlmOcrMessageGenerator()),
    ]
    static let all =
        plainResults + [
            Family(testDescription: "FastVLM", generator: FastVLMMessageGenerator()),
            Family(testDescription: "GLM 5", generator: Glm5NextMessageGenerator()),
            Family(testDescription: "LFM 3", generator: LFM3MessageGenerator()),
            Family(testDescription: "Muse-Glimmer", generator: MuseGlimmerMessageGenerator()),
            Family(testDescription: "Qwen 2 VL", generator: Qwen2VLMessageGenerator()),
            Family(testDescription: "Qwen 3 VL", generator: Qwen3VLMessageGenerator()),
        ]

    private static func messages(_ family: Family) -> [Message] {
        family.generator.generate(messages: [
            .user("What time is it in Bern?"),
            .init(
                role: .assistant, content: "", reasoningContent: "I need a clock.",
                toolCalls: [
                    ToolCall(
                        id: "call-1",
                        function: .init(name: "clock", arguments: ["city": JSONValue.string("Bern")]))
                ]),
            .tool("12:00", toolCallId: "call-1"),
        ])
    }

    @Test("The call and its result stay linked", arguments: all) func calls(_ family: Family) throws {
        let messages = Self.messages(family)
        try #require(messages.map { $0["role"] as? String } == ["user", "assistant", "tool"])
        let calls = try #require(messages[1]["tool_calls"] as? [[String: any Sendable]])
        let function = try #require(calls.first?["function"] as? [String: any Sendable])
        #expect(function["name"] as? String == "clock")
        #expect((function["arguments"] as? [String: any Sendable])?["city"] as? String == "Bern")
        #expect(calls.first?["id"] as? String == "call-1")
        #expect(messages[1]["reasoning_content"] as? String == "I need a clock.")
        #expect(messages[2]["tool_call_id"] as? String == "call-1")
    }

    @Test("A result is plain text", arguments: plainResults) func results(_ family: Family) {
        #expect(Self.messages(family)[2]["content"] as? String == "12:00")
    }

    @Test("A result with a picture keeps the picture", arguments: plainResults)
    func pictures(_ family: Family) throws {
        let message = family.generator.generate(
            message: .init(role: .tool, content: "Done.", images: [.url(URL(fileURLWithPath: "/a.png"))]))
        let parts = try #require(message["content"] as? [[String: String]])
        #expect(Set(parts.compactMap { $0["type"] }) == ["image", "text"])
    }
}
