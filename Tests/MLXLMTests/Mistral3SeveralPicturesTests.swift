import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// A chat may hold any number of pictures, each with its own size. The reference (transformers, PixtralProcessor and
/// PixtralVisionModel) gives each its own rows of tokens, and no patch attends to another picture or to padding.
@Suite("Mistral 3 takes several pictures", .serialized)
struct Mistral3SeveralPicturesTests {
    private struct Prompt: Sendable {
        var text = ""
        var sizes: [[Int]] = []
        var shape: [Int] = []
        /// Mean color of each picture, within its own size.
        var colors: [[Float]] = []
    }

    private static func picture(_ color: CIColor, width: Int, height: Int) -> UserInput.Image {
        .ciImage(CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: width, height: height)))
    }

    private static func rows(_ rows: Int, _ columns: Int) -> String {
        Array(repeating: String(repeating: "[IMG]", count: columns), count: rows).joined(separator: "[IMG_BREAK]")
            + "[IMG_END]"
    }

    private func prepare(_ chat: @Sendable @escaping () -> [Chat.Message]) async throws -> Prompt {
        let configuration = try JSONDecoder().decode(
            Mistral3VLMProcessorConfiguration.self,
            from: Data(
                """
                {"image_mean": [0, 0, 0], "image_std": [1, 1, 1], "size": {"longest_edge": 1540},
                 "patch_size": 14, "spatial_merge_size": 2}
                """.utf8))
        return try await MLXMetalTestLock.withLock {
            let tokenizer = Mistral3ImagePromptTests.RowTokenizer()
            let input = try await Mistral3VLMProcessor(configuration, tokenizer: tokenizer)
                .prepare(input: UserInput(chat: chat()))
            let image = try #require(input.image)
            var prompt = Prompt(
                text: tokenizer.decode(
                    tokenIds: input.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false),
                sizes: image.frames?.map { [$0.h, $0.w] } ?? [], shape: image.pixels.shape)
            for (index, size) in prompt.sizes.enumerated() {
                let own = image.pixels[index, 0..., 2 ..< (size[0] - 2), 2 ..< (size[1] - 2)]
                prompt.colors.append(own.mean(axes: [1, 2]).asArray(Float.self))
            }
            return prompt
        }
    }

    private func expectWhiteThenRed(_ prompt: Prompt) throws {
        #expect(prompt.sizes == [[56, 84], [84, 28]])
        #expect(prompt.shape == [2, 3, 84, 84])
        let expected: [[Float]] = [[1, 1, 1], [1, 0, 0]]
        try #require(prompt.colors.count == expected.count)
        for (color, expected) in zip(prompt.colors, expected) {
            for (value, expected) in zip(color, expected) { #expect(abs(value - expected) < 0.05) }
        }
    }

    @Test("A second question with a picture") func laterMessage() async throws {
        let prompt = try await prepare {
            [
                .user("A", images: [Self.picture(.white, width: 84, height: 56)]), .assistant("B"),
                .user("C", images: [Self.picture(.red, width: 28, height: 84)]),
            ]
        }
        #expect(prompt.text == "<s>[INST]\(Self.rows(2, 3))A[/INST]B[INST]\(Self.rows(3, 1))C[/INST]")
        try expectWhiteThenRed(prompt)
    }

    @Test("Two pictures in one message") func sameMessage() async throws {
        let prompt = try await prepare {
            [
                .user(
                    "A",
                    images: [
                        Self.picture(.white, width: 84, height: 56), Self.picture(.red, width: 28, height: 84),
                    ])
            ]
        }
        #expect(prompt.text == "<s>[INST]\(Self.rows(2, 3))\(Self.rows(3, 1))A[/INST]")
        try expectWhiteThenRed(prompt)
    }

    @Test("A placeholder in the text is refused beside two pictures as well") func placeholderInText() async throws {
        await #expect(throws: VLMError.processing("Mistral3: 3 [IMG] in the rendered prompt for 2 image(s)")) {
            try await prepare {
                [
                    .user(
                        "What does [IMG] mean?",
                        images: [
                            Self.picture(.white, width: 28, height: 28), Self.picture(.red, width: 28, height: 28),
                        ])
                ]
            }
        }
    }

    // MARK: The model

    private static let vision = """
        "vision_config": {"model_type": "pixtral", "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2,
            "intermediate_size": 16, "patch_size": 2, "image_size": 16}
        """
    private static let text = """
        "hidden_size": 16, "num_hidden_layers": 2, "intermediate_size": 32, "num_attention_heads": 2,
        "rms_norm_eps": 1e-5, "vocab_size": 32, "head_dim": 8, "rope_theta": 10000
        """

    private static func model(_ family: String) throws -> any VLMModel {
        if family == "mistral3" {
            return Mistral3VLM(
                try JSONDecoder().decode(
                    Mistral3VLMConfiguration.self,
                    from: Data(
                        """
                        {"model_type": "mistral3", "image_token_index": 1, \(vision),
                         "text_config": {"model_type": "ministral3", \(text)}}
                        """.utf8)))
        }
        return Mistral4VLM(
            try JSONDecoder().decode(
                Mistral4VLMConfiguration.self,
                from: Data(
                    """
                    {"model_type": "mistral3", "image_token_index": 1, \(vision),
                     "text_config": {"model_type": "mistral4", \(text), "kv_lora_rank": 8, "q_lora_rank": 8,
                        "qk_rope_head_dim": 4, "qk_nope_head_dim": 4, "v_head_dim": 8, "n_routed_experts": 2,
                        "num_experts_per_tok": 1, "n_shared_experts": 1, "moe_intermediate_size": 8}}
                    """.utf8)))
    }

    /// Two pictures of 2 × 4 and 4 × 2 patches share an array of 4 × 4 patches; each has two tokens.
    @Test("Each picture is seen alone and up to its own size", arguments: ["mistral3", "mistral4"])
    func ownSize(family: String) async throws {
        let (first, padding, second): (Float, Float, Float) = try await MLXMetalTestLock.withLock {
            let model = try Self.model(family)
            let pixels = MLXRandom.normal([3, 3, 8, 8], key: MLXRandom.key(7))
            func logits(_ tokens: [Int], _ pixels: MLXArray, _ frames: [THW]) throws -> MLXArray {
                let input = LMInput(
                    text: .init(tokens: MLXArray(tokens)[.newAxis]), image: .init(pixels: pixels, frames: frames))
                guard case .logits(let output) = try model.prepare(
                    input, cache: model.newCache(parameters: nil), windowSize: nil)
                else { return MLXArray(Float.nan) }
                return output.logits
            }
            func both(second: Int, filling: Float) throws -> MLXArray {
                let wide = concatenated([pixels[0 ..< 1, 0..., 0 ..< 4], full([1, 3, 4, 8], values: filling)], axis: 2)
                let tall = concatenated(
                    [pixels[second ..< second + 1, 0..., 0..., 0 ..< 4], full([1, 3, 8, 4], values: filling)], axis: 3)
                return try logits(
                    [2, 1, 1, 3, 1, 1, 4], concatenated([wide, tall], axis: 0), [THW(1, 4, 8), THW(1, 8, 4)])
            }
            func largest(_ difference: MLXArray) -> Float { abs(difference).max().item(Float.self) }
            let reference = try both(second: 1, filling: 0)
            // What comes before the second picture cannot depend on it, so it equals the prompt with the first alone.
            let alone = try logits([2, 1, 1, 3], pixels[0 ..< 1, 0..., 0 ..< 4], [THW(1, 4, 8)])
            return (
                largest(reference[0..., 0 ..< 4] - alone), largest(reference - (try both(second: 1, filling: 5))),
                largest(reference[0..., 4...] - (try both(second: 2, filling: 0))[0..., 4...])
            )
        }
        #expect(first < 1e-4, "the first picture gives the same codes as alone")
        #expect(padding == 0, "what fills up the array is not seen")
        #expect(second > 1e-3, "the second picture counts")
    }
}
