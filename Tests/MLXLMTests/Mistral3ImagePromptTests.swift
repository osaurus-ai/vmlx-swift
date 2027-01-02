import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt of a picture as the reference builds it (transformers, PixtralProcessor): one `[IMG]` per 28 × 28
/// pixels, `[IMG_BREAK]` after each row but the last, `[IMG_END]` after the last.
@Suite("Mistral 3 image prompts have rows", .serialized)
struct Mistral3ImagePromptTests {
    /// Characters become their codes, special tokens one token each. As some Mistral tokenizers do, it adds `<s>`
    /// whenever it encodes with special tokens.
    struct RowTokenizer: Tokenizer {
        static let special = ["<s>": 1, "[INST]": 3, "[/INST]": 4, "[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13]

        var bosToken: String? { "<s>" }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var rest = Substring(text)
            var tokens = addSpecialTokens ? [1] : []
            while let character = rest.first {
                if let (token, id) = Self.special.first(where: { rest.hasPrefix($0.key) }) {
                    tokens.append(id)
                    rest = rest.dropFirst(token.count)
                } else {
                    tokens += character.unicodeScalars.map { Int($0.value) + 100 }  // a line break is 10, as [IMG]
                    rest = rest.dropFirst()
                }
            }
            return tokens
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { id in
                convertIdToToken(id)
                    ?? UInt32(exactly: id - 100).flatMap(Unicode.Scalar.init).map { String(Character($0)) } ?? "?"
            }.joined()
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            var text = ""
            for message in messages {
                let parts = message["content"] as? [Any] ?? [["type": "text", "text": message["content"]]]
                let content = parts.compactMap { $0 as? [String: Any] }
                    .map { $0["type"] as? String == "image" ? "[IMG]" : $0["text"] as? String ?? "" }.joined()
                text += message["role"] as? String == "user" ? "[INST]\(content)[/INST]" : content
            }
            return encode(text: text, addSpecialTokens: true)
        }
    }

    private struct Prompt: Sendable {
        var text = ""
        var size: [Int] = []
        var pixels: [Int] = []
        /// The darkest value of the first channel, without the edge, which the scaling filter darkens.
        var minimum: Float = 0
    }

    /// The checks stay outside the lock: an issue recorded under it loses the name of its test.
    private func prepare(_ text: String, width: Int, height: Int, longestEdge: Int = 1540) async throws -> Prompt {
        let configuration = try JSONDecoder().decode(
            Mistral3VLMProcessorConfiguration.self,
            from: Data(
                """
                {"image_mean": [0, 0, 0], "image_std": [1, 1, 1], "size": {"longest_edge": \(longestEdge)},
                 "patch_size": 14, "spatial_merge_size": 2}
                """.utf8))
        return try await MLXMetalTestLock.withLock {
            let tokenizer = RowTokenizer()
            let picture = CIImage(color: .white).cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
            let input = try await Mistral3VLMProcessor(configuration, tokenizer: tokenizer)
                .prepare(input: UserInput(chat: [.user(text, images: [.ciImage(picture)])]))
            let pixels = try #require(input.image?.pixels)
            return Prompt(
                text: tokenizer.decode(
                    tokenIds: input.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false),
                size: input.image?.frames?.first.map { [$0.h, $0.w] } ?? [], pixels: pixels.shape,
                minimum: pixels[0, 0, 2 ..< (pixels.dim(2) - 2), 2 ..< (pixels.dim(3) - 2)].min().item(Float.self))
        }
    }

    private static func rows(_ rows: Int, _ columns: Int) -> String {
        Array(repeating: String(repeating: "[IMG]", count: columns), count: rows).joined(separator: "[IMG_BREAK]")
            + "[IMG_END]"
    }

    @Test("Each row ends with a break, the picture with an end; <s> stands once at the start")
    func rowTokens() async throws {
        let prompt = try await prepare("What is this?", width: 84, height: 56)
        #expect(prompt.text == "<s>[INST]\(Self.rows(2, 3))What is this?[/INST]")
        #expect(prompt.size == [56, 84])
        #expect(prompt.pixels == [1, 3, 56, 84])
    }

    @Test("A size between two steps is stretched up to the next 28 pixels, without a black edge")
    func odd() async throws {
        let prompt = try await prepare("", width: 60, height: 40)
        #expect(prompt.text == "<s>[INST]\(Self.rows(2, 3))[/INST]")
        #expect(prompt.size == [56, 84])
        #expect(prompt.minimum > 0.9)
    }

    @Test("A large picture shrinks to the longest edge first") func large() async throws {
        let prompt = try await prepare("", width: 600, height: 200, longestEdge: 280)
        // 280 × 93.3, rounded down to 93, then up to 112
        #expect(prompt.text == "<s>[INST]\(Self.rows(4, 10))[/INST]")
        #expect(prompt.size == [112, 280])
    }

    @Test("A placeholder in the text is refused: it would take the codes of the picture")
    func placeholderInText() async throws {
        await #expect(throws: VLMError.self) {
            try await prepare("What does [IMG] mean?", width: 28, height: 28)
        }
    }
}
