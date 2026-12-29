import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt and the pictures of a chat as the reference builds them (transformers, PixtralProcessor and
/// PixtralImageProcessor). Pixtral has one token per patch of 16 x 16 pixels, without Mistral 3's merging. The sizes
/// below come from the reference's `get_resize_output_image_size`, with a longest edge of 64.
@Suite("Pixtral prompts: the whole chat, pictures with rows", .serialized)
struct PixtralImagePromptTests {
    private struct TemplateError: Error { var message: String }

    /// The template of mlx-community/pixtral-12b-4bit: strings for the system and the assistant, and a text part is
    /// read from the key "content".
    private struct PixtralTokenizer: Tokenizer {
        let base = Mistral3ImagePromptTests.RowTokenizer()

        var bosToken: String? { base.bosToken }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
        func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            base.encode(text: text, addSpecialTokens: addSpecialTokens)
        }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            func string(_ value: Any?, _ what: String) throws -> String {
                guard let string = value as? String else { throw TemplateError(message: "\(what) is not a string") }
                return string
            }
            var messages = messages[...]
            var system = ""
            if messages.first?["role"] as? String == "system" {
                system = try string(messages.removeFirst()["content"], "system") + "\n\n"
            }
            var text = "<s>"
            for (index, message) in messages.enumerated() {
                guard (message["role"] as? String == "user") == (index % 2 == 0) else {
                    throw TemplateError(message: "roles must alternate")
                }
                guard index % 2 == 0 else {
                    text += try string(message["content"], "assistant") + "</s>"
                    continue
                }
                text += "[INST]" + (index == messages.count - 1 ? system : "")
                if let parts = message["content"] as? [Any] {
                    for part in parts.compactMap({ $0 as? [String: Any] }) {
                        text += part["type"] as? String == "image" ? "[IMG]" : try string(part["content"], "text part")
                    }
                } else {
                    text += try string(message["content"], "user")
                }
                text += "[/INST]"
            }
            return encode(text: text, addSpecialTokens: false)
        }
    }

    private struct Prompt: Sendable {
        var text = ""
        var sizes: [[Int]] = []
        var shape: [Int]?
        /// Mean color of each picture, within its own size.
        var colors: [[Float]] = []
    }

    private static func picture(_ color: CIColor, _ width: Int, _ height: Int) -> UserInput.Image {
        .ciImage(CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: width, height: height)))
    }

    private static func rows(_ rows: Int, _ columns: Int) -> String {
        Array(repeating: String(repeating: "[IMG]", count: columns), count: rows).joined(separator: "[IMG_BREAK]")
            + "[IMG_END]"
    }

    private static func configuration() throws -> PixtralProcessorConfiguration {
        try JSONDecoder().decode(
            PixtralProcessorConfiguration.self,
            from: Data(
                """
                {"image_processor": {"image_mean": [0, 0, 0], "image_std": [1, 1, 1], "size": {"longest_edge": 64},
                 "patch_size": 16}, "patch_size": 16}
                """.utf8))
    }

    private func prepare(_ chat: @Sendable @escaping () -> [Chat.Message]) async throws -> Prompt {
        try await MLXMetalTestLock.withLock {
            let tokenizer = PixtralTokenizer()
            let input = try PixtralProcessor(Self.configuration(), tokenizer: tokenizer)
                .prepare(input: UserInput(chat: chat()))
            var prompt = Prompt(
                text: tokenizer.decode(
                    tokenIds: input.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false),
                sizes: input.image?.frames?.map { [$0.h, $0.w] } ?? [], shape: input.image?.pixels.shape)
            for (index, size) in prompt.sizes.enumerated() {
                let own = input.image!.pixels[index, 0..., 2 ..< (size[0] - 2), 2 ..< (size[1] - 2)]
                prompt.colors.append(own.mean(axes: [1, 2]).asArray(Float.self))
            }
            return prompt
        }
    }

    @Test("The settings of mlx-community/pixtral-12b-4bit are read") func settings() throws {
        let configuration = try JSONDecoder().decode(
            PixtralProcessorConfiguration.self,
            from: Data(
                """
                {"image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
                 "image_processor_type": "PixtralImageProcessor", "processor_class": "PixtralProcessor", "resample": 3,
                 "patch_size": {"height": 16, "width": 16}, "size": {"longest_edge": 1024}}
                """.utf8))
        #expect(configuration.patchSize == 16)
        #expect(configuration.imageProcessor.size.longestEdge == 1024)
    }

    @Test("The system prompt and earlier turns stay in the prompt") func wholeChat() async throws {
        let prompt = try await prepare {
            [.system("Be brief."), .user("One?"), .assistant("Two."), .user("Three?")]
        }
        #expect(prompt.text == "<s>[INST]One?[/INST]Two.</s>[INST]Be brief.\n\nThree?[/INST]")
        #expect(prompt.shape == nil)
    }

    @Test(
        "Each row ends with a break, the picture with an end",
        arguments: [(90, 30, 2, 4), (150, 190, 4, 4), (20, 10, 1, 2), (300, 20, 1, 4), (65, 64, 4, 4)])
    func rowTokens(width: Int, height: Int, rows: Int, columns: Int) async throws {
        let prompt = try await prepare { [.user("What is this?", images: [Self.picture(.white, width, height)])] }
        #expect(prompt.text == "<s>[INST]\(Self.rows(rows, columns))What is this?[/INST]")
        #expect(prompt.sizes == [[rows * 16, columns * 16]])
        #expect(prompt.shape == [1, 3, rows * 16, columns * 16])
    }

    @Test("Each picture stands in its own message") func severalPictures() async throws {
        let prompt = try await prepare {
            [
                .system("Be brief."), .user("A", images: [Self.picture(.white, 64, 32)]), .assistant("B"),
                .user("C", images: [Self.picture(.red, 16, 48), Self.picture(.white, 16, 16)]),
            ]
        }
        #expect(
            prompt.text
                == "<s>[INST]\(Self.rows(2, 4))A[/INST]B</s>[INST]Be brief.\n\n\(Self.rows(3, 1))\(Self.rows(1, 1))C[/INST]")
        #expect(prompt.sizes == [[32, 64], [48, 16], [16, 16]])
        #expect(prompt.shape == [3, 3, 48, 64])
        let expected: [[Float]] = [[1, 1, 1], [1, 0, 0], [1, 1, 1]]
        try #require(prompt.colors.count == expected.count)
        for (color, expected) in zip(prompt.colors, expected) {
            #expect(zip(color, expected).allSatisfy { abs($0 - $1) < 0.05 }, "\(color) is not \(expected)")
        }
    }

    // MARK: The model

    private static func model() throws -> PixtralVLM {
        MLXRandom.seed(461)
        let model = PixtralVLM(
            try JSONDecoder().decode(
                PixtralConfiguration.self,
                from: Data(
                    """
                    {"model_type": "pixtral", "image_token_index": 1,
                     "vision_config": {"model_type": "pixtral", "hidden_size": 8, "num_hidden_layers": 2,
                        "num_attention_heads": 2, "intermediate_size": 16, "patch_size": 2, "image_size": 16},
                     "text_config": {"model_type": "mistral", "hidden_size": 16, "num_hidden_layers": 2,
                        "intermediate_size": 32, "num_attention_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 32,
                        "head_dim": 8, "rope_theta": 10000}}
                    """.utf8)))
        eval(model)
        return model
    }

    private static func logits(_ model: PixtralVLM, _ tokens: [Int], _ pixels: MLXArray, _ frames: [THW]?) throws
        -> MLXArray
    {
        let input = LMInput(text: .init(tokens: MLXArray(tokens)[.newAxis]), image: .init(pixels: pixels, frames: frames))
        guard case .logits(let output) = try model.prepare(input, cache: model.newCache(parameters: nil), windowSize: nil)
        else { throw VLMError.processing("no logits") }
        return output.logits
    }

    /// Two pictures of 1 x 2 and 2 x 1 patches share an array of 2 x 2 patches.
    @Test("Each picture is seen alone and up to its own size") func ownSize() async throws {
        let (first, padding, second): (Float, Float, Float) = try await MLXMetalTestLock.withLock {
            let model = try Self.model()
            let pixels = MLXRandom.normal([3, 3, 4, 4], key: MLXRandom.key(7))
            func both(second: Int, filling: Float) throws -> MLXArray {
                let wide = concatenated([pixels[0 ..< 1, 0..., 0 ..< 2], full([1, 3, 2, 4], values: filling)], axis: 2)
                let tall = concatenated(
                    [pixels[second ..< second + 1, 0..., 0..., 0 ..< 2], full([1, 3, 4, 2], values: filling)], axis: 3)
                return try Self.logits(
                    model, [2, 1, 1, 3, 1, 1, 4], concatenated([wide, tall], axis: 0), [THW(1, 2, 4), THW(1, 4, 2)])
            }
            func largest(_ difference: MLXArray) -> Float { abs(difference).max().item(Float.self) }
            let reference = try both(second: 1, filling: 0)
            // What comes before the second picture cannot depend on it, so it equals the prompt with the first alone.
            let alone = try Self.logits(model, [2, 1, 1, 3], pixels[0 ..< 1, 0..., 0 ..< 2], [THW(1, 2, 4)])
            return (
                largest(reference[0..., 0 ..< 4] - alone), largest(reference - (try both(second: 1, filling: 5))),
                largest(reference[0..., 4...] - (try both(second: 2, filling: 0))[0..., 4...])
            )
        }
        #expect(first < 1e-4, "the first picture gives the same codes as alone")
        #expect(padding == 0, "what fills up the array is not seen")
        #expect(second > 1e-3, "the second picture counts")
    }

    @Test("A prompt whose placeholders do not match the patches is refused") func mismatch() async throws {
        await #expect(throws: VLMError.self) {
            try await MLXMetalTestLock.withLock {
                eval(try Self.logits(try Self.model(), [2, 1, 3], MLXArray.zeros([1, 3, 4, 4]), nil))
            }
        }
    }
}
