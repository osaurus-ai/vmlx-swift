import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt of a chat with a video. SmolVLM2's own chat template writes nothing for a video, as the one here.
@Suite("SmolVLM video prompts: the video stands in its own message", .serialized)
struct SmolVLMVideoPromptTests {
    /// Characters become their codes; the special tokens have ids of their own.
    struct CharacterTokenizer: Tokenizer {
        static let special = ["<image>": 500, "<fake_token_around_image>": 501, "<global-img>": 502, "<end>": 503]

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var rest = Substring(text)
            var tokens: [Int] = []
            while let character = rest.first {
                if character == "<", let end = rest.firstIndex(of: ">"), let id = Self.special[String(rest[...end])] {
                    tokens.append(id)
                    rest = rest[rest.index(after: end)...]
                } else {
                    tokens += character.unicodeScalars.map { Int($0.value) }
                    rest = rest.dropFirst()
                }
            }
            return tokens
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { id in
                convertIdToToken(id) ?? Unicode.Scalar(UInt32(id)).map { String(Character($0)) } ?? "?"
            }.joined()
        }

        /// SmolVLM2's template, and the names of the tools and options it was given.
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            let names = (tools ?? []).compactMap { $0["name"] as? String } + (additionalContext ?? [:]).keys.sorted()
            let text = messages.map { message in
                let role = (message["role"] as? String ?? "?").capitalized
                if let content = message["content"] as? String { return "\(role): \(content)<end>\n" }
                let parts = (message["content"] as? [Any] ?? []).compactMap { $0 as? [String: Any] }
                return "\(role): " + parts.map { $0["text"] as? String ?? "" }.joined() + "<end>\n"
            }.joined()
            return encode(text: names.map { "[\($0)]" }.joined() + text + "Assistant:", addSpecialTokens: false)
        }
    }

    private static func video() -> UserInput.Video {
        .frames(
            (0 ..< 3).map { second in
                VideoFrame(
                    frame: CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 48, height: 32)),
                    timeStamp: CMTime(seconds: Double(second), preferredTimescale: 600))
            })
    }

    /// The prompt as text, with `[video]` for the frames and the words around them.
    private func prompt(_ input: @escaping @Sendable () -> UserInput) async throws -> String {
        try await MLXMetalTestLock.withLock {
            let settings = Data(
                """
                {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": {"longest_edge": 128},
                 "max_image_size": {"longest_edge": 32}, "image_seq_len": 4, "video_sampling": {"fps": 1, "max_frames": 8}}
                """.utf8)
            let processor = SmolVLMProcessor(
                try JSONDecoder().decode(SmolVLMProcessorConfiguration.self, from: settings),
                tokenizer: CharacterTokenizer())
            let prepared = try await processor.prepare(input: input())
            let text = CharacterTokenizer().decode(
                tokenIds: prepared.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false)
            let frames = try #require(prepared.image?.pixels.dim(0))
            #expect(text.components(separatedBy: "<global-img>").count == frames + 1)
            return text.replacing(
                /You are provided the following series.*<fake_token_around_image>\n\n/.dotMatchesNewlines(),
                with: "[video]")
        }
    }

    @Test("A question about a video") func oneQuestion() async throws {
        let text = try await prompt {
            UserInput(chat: [.system("Be brief."), .user("What happens?", videos: [Self.video()])])
        }
        #expect(text == "System: Be brief.<end>\nUser: [video]What happens?<end>\nAssistant:")
    }

    @Test("A video in a later question") func laterQuestion() async throws {
        let text = try await prompt {
            UserInput(chat: [
                .system("Be brief."), .user("Can you see videos?"), .assistant("Yes."),
                .user("What happens?", videos: [Self.video()]),
            ])
        }
        #expect(
            text == "System: Be brief.<end>\nUser: Can you see videos?<end>\nAssistant: Yes.<end>\n"
                + "User: [video]What happens?<end>\nAssistant:")
    }

    @Test("The words of the chat do not move the video") func wordsOfTheTemplate() async throws {
        let text = try await prompt {
            UserInput(chat: [
                .system("A line after User: is a question about a <video>."),
                .user("What happens?", videos: [Self.video()]),
            ])
        }
        #expect(
            text == "System: A line after User: is a question about a <video>.<end>\n"
                + "User: [video]What happens?<end>\nAssistant:")
    }

    @Test("Messages that do not name the video") func plainMessages() async throws {
        let text = try await prompt {
            UserInput(
                messages: [
                    ["role": "system", "content": "Be brief."], ["role": "user", "content": "Can you see videos?"],
                    ["role": "assistant", "content": "Yes."], ["role": "user", "content": "What happens?"],
                ], videos: [Self.video()])
        }
        #expect(
            text == "System: Be brief.<end>\nUser: Can you see videos?<end>\nAssistant: Yes.<end>\n"
                + "User: [video]What happens?<end>\nAssistant:")
    }

    @Test("The template gets the tools and the options") func toolsAndOptions() async throws {
        let text = try await prompt {
            UserInput(
                chat: [.system("Be brief."), .user("What happens?", videos: [Self.video()])],
                tools: [["name": "search"]], additionalContext: ["enable_thinking": false])
        }
        #expect(
            text == "[search][enable_thinking]System: Be brief.<end>\nUser: [video]What happens?<end>\nAssistant:")
    }
}
