import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt of a picture as the reference builds it (transformers, Gemma3Processor): the template's start token
/// becomes a blank line, the start token, the image tokens, the end token and a blank line, before the text is
/// tokenized. The expected tokens were compared with the tokenizer of gemma-3-4b-it.
@Suite("Gemma 3 image prompts have a start, an end and blank lines", .serialized)
struct Gemma3ImagePromptTests {
    /// Characters become their codes. As in Gemma's vocabulary, a run of newlines is one token.
    struct NewlineTokenizer: Tokenizer {
        static let special = ["<bos>": 2, "<start_of_image>": 255_999, "<end_of_image>": 256_000]
        static func newlines(_ count: Int) -> Int { 1000 + count }

        var bosToken: String? { "<bos>" }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var rest = Substring(text)
            var tokens = addSpecialTokens ? [2] : []
            while let character = rest.first {
                if let (token, id) = Self.special.first(where: { rest.hasPrefix($0.key) }) {
                    tokens.append(id)
                    rest = rest.dropFirst(token.count)
                } else if character == "\n" {
                    let run = rest.prefix { $0 == "\n" }
                    tokens.append(Self.newlines(run.count))
                    rest = rest.dropFirst(run.count)
                } else {
                    tokens += character.unicodeScalars.map { Int($0.value) }
                    rest = rest.dropFirst()
                }
            }
            return tokens
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { id in
                (1001 ..< 1032).contains(id)
                    ? String(repeating: "\n", count: id - 1000)
                    : convertIdToToken(id) ?? Unicode.Scalar(UInt32(id)).map { String(Character($0)) } ?? "?"
            }.joined()
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            let text = messages.map { message in
                let parts = message["content"] as? [Any] ?? [["type": "text", "text": message["content"]]]
                return "user\n" + parts.compactMap { $0 as? [String: Any] }
                    .map { $0["type"] as? String == "image" ? "<start_of_image>" : $0["text"] as? String ?? "" }
                    .joined() + "."
            }.joined()
            return encode(text: text, addSpecialTokens: true)
        }
    }

    /// The tokens of a chat of user messages, each with its number of pictures.
    private func prepare(_ messages: (text: String, pictures: Int)...) async throws -> [Int] {
        let configuration = try JSONDecoder().decode(
            Gemma3ProcessorConfiguration.self,
            from: Data(
                """
                {"processor_class": "Gemma3Processor", "image_processor_type": "Gemma3ImageProcessor",
                 "do_normalize": true, "do_rescale": true, "do_resize": true, "image_mean": [0.5, 0.5, 0.5],
                 "image_std": [0.5, 0.5, 0.5], "image_seq_length": 4, "resample": 2, "rescale_factor": 0.0039,
                 "size": {"height": 28, "width": 28}}
                """.utf8))
        return try await MLXMetalTestLock.withLock {
            let picture = UserInput.Image.ciImage(
                CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 28, height: 28)))
            let chat = messages.map { message in
                Chat.Message.user(message.text, images: Array(repeating: picture, count: message.pictures))
            }
            return try await Gemma3Processor(configuration, tokenizer: NewlineTokenizer())
                .prepare(input: UserInput(chat: chat)).text.tokens.reshaped(-1).asArray(Int.self)
        }
    }

    /// What the reference tokenizes, with `[picture]` for the whole sequence.
    private func expected(_ text: String) -> [Int] {
        let picture = "\n\n<start_of_image>" + String(repeating: "#", count: 4) + "<end_of_image>\n\n"
        return NewlineTokenizer()
            .encode(text: text.replacingOccurrences(of: "[picture]", with: picture), addSpecialTokens: true)
            .map { $0 == Int(Character("#").asciiValue!) ? 262_144 : $0 }
    }

    @Test("A picture after the text") func afterText() async throws {
        let prompt = try await prepare(("What is this?", 1))
        #expect(prompt == expected("user\nWhat is this?[picture]."))
    }

    @Test("Newlines beside a picture merge with its blank lines, as in the reference") func newlines() async throws {
        let prompt = try await prepare(("Look:\n", 1))
        #expect(prompt == expected("user\nLook:\n[picture]."))
        let alone = try await prepare(("", 1))
        #expect(alone == expected("user\n[picture]."))
    }

    @Test("Two pictures in a row, and one in each of two messages") func several() async throws {
        let two = try await prepare(("Compare", 2))
        #expect(two == expected("user\nCompare[picture][picture]."))
        let chat = try await prepare(("One", 1), ("Two\n\n\nlines", 1))
        #expect(chat == expected("user\nOne[picture].user\nTwo\n\n\nlines[picture]."))
    }

    @Test("A chat without pictures stays as the template wrote it") func text() async throws {
        #expect(try await prepare(("Two\n\nlines", 0)) == expected("user\nTwo\n\nlines."))
    }
}
