import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt and the pixels of a picture as the reference builds them (transformers, Lfm2VlProcessor): a start and an
/// end token around each picture; a large picture as a grid of tiles, each announced by its row and column, and a small
/// version of the whole after them. All sizes here come from the reference.
@Suite("LFM2-VL pictures are cut into tiles", .serialized)
struct LFM2VLImagePromptTests {
    private static let start = 498, end = 499, overview = 497, image = 396

    private static func tile(_ row: Int, _ column: Int) -> Int { 1000 + 100 * row + column }

    struct ImageTokenizer: Tokenizer {
        var vocabulary: [String: Int] = {
            var tokens = [
                "<|image_start|>": start, "<|image_end|>": end, "<|img_thumbnail|>": overview, "<image>": image,
            ]
            for row in 1 ... 10 {
                for column in 1 ... 10 { tokens["<|img_row_\(row)_col_\(column)|>"] = tile(row, column) }
            }
            return tokens
        }()

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { vocabulary[token] }
        func convertIdToToken(_ id: Int) -> String? { vocabulary.first { $0.value == id }?.key }
        /// A media token counts only if its id decodes back to it.
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { id in
                convertIdToToken(id) ?? Unicode.Scalar(UInt32(id)).map { String(Character($0)) } ?? "?"
            }.joined()
        }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            vocabulary[text].map { [$0] } ?? text.unicodeScalars.map { Int($0.value) }
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            messages.flatMap { message in
                let parts = message["content"] as? [Any] ?? [["type": "text", "text": message["content"]]]
                return parts.compactMap { $0 as? [String: Any] }.flatMap {
                    encode(
                        text: $0["type"] as? String == "image" ? "<image>" : $0["text"] as? String ?? "",
                        addSpecialTokens: false)
                }
            }
        }
    }

    private struct Prompt: Sendable {
        var tokens: [Int] = []
        /// Height and width of each tile, in patches.
        var grids: [[Int]] = []
        /// Mean red, green and blue of each tile, from -1 to 1.
        var colors: [[Float]] = []
    }

    private static let standard = #"{"image_processor_type": "Lfm2VlImageProcessorFast"}"#

    private func prepare(
        _ text: String = "", settings: String = Self.standard, tokenizer: ImageTokenizer = .init(),
        pictures: @Sendable @escaping () -> [CIImage]
    ) async throws -> Prompt {
        let configuration = try JSONDecoder().decode(LFM2VLProcessorConfiguration.self, from: Data(settings.utf8))
        return try await MLXMetalTestLock.withLock {
            try await withError { error in
                let input = try await LFM2VLProcessor(configuration, tokenizer: tokenizer)
                    .prepare(input: UserInput(chat: [.user(text, images: pictures().map { .ciImage($0) })]))
                try error.check()
                var prompt = Prompt(tokens: input.text.tokens.reshaped(-1).asArray(Int.self))
                guard let image = input.image else { return prompt }
                prompt.grids = image.frames?.map { [$0.h, $0.w] } ?? []
                for (index, grid) in prompt.grids.enumerated() {
                    let pixels = image.pixels[index, 0 ..< grid[0] * grid[1]]
                    prompt.colors.append(pixels.reshaped(-1, 3).mean(axis: 0).asArray(Float.self))
                }
                try error.check()
                return prompt
            }
        }
    }

    private func prepare(
        _ sizes: [(height: Int, width: Int)], settings: String = Self.standard
    ) async throws -> Prompt {
        try await prepare(settings: settings) {
            sizes.map {
                CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: $0.width, height: $0.height))
            }
        }
    }

    private func tokens(_ count: Int) -> [Int] { Array(repeating: Self.image, count: count) }

    /// The tokens of a picture cut into tiles, with an overview of `overview` tokens.
    private func tiled(rows: Int, columns: Int, overview: Int?) -> [Int] {
        var result = [Self.start]
        for row in 1 ... rows { for column in 1 ... columns { result += [Self.tile(row, column)] + tokens(256) } }
        if let overview { result += [Self.overview] + tokens(overview) }
        return result + [Self.end]
    }

    @Test(
        "A small picture stays whole and keeps its shape",
        arguments: [
            (480, 640, [26, 36]), (64, 64, [16, 16]), (20, 300, [6, 62]), (512, 512, [32, 32]), (300, 300, [18, 18]),
        ])
    func small(height: Int, width: Int, grid: [Int]) async throws {
        let prompt = try await prepare([(height, width)])
        #expect(prompt.grids == [grid])
        #expect(prompt.tokens == [Self.start] + tokens(grid[0] * grid[1] / 4) + [Self.end])
    }

    @Test(
        "A large picture is cut into tiles and followed by an overview",
        arguments: [
            (725, 725, [2, 2], [32, 32]), (1080, 1920, [2, 4], [24, 42]), (2000, 3000, [2, 3], [26, 38]),
            (1754, 1240, [3, 2], [38, 26]), (800, 3000, [1, 4], [16, 60]), (3000, 500, [6, 1], [78, 12]),
        ])
    func large(height: Int, width: Int, tiles: [Int], overview: [Int]) async throws {
        let prompt = try await prepare([(height, width)])
        #expect(prompt.grids == Array(repeating: [32, 32], count: tiles[0] * tiles[1]) + [overview])
        #expect(prompt.tokens == tiled(rows: tiles[0], columns: tiles[1], overview: overview[0] * overview[1] / 4))
    }

    @Test("Tiles run row by row from the top left") func order() async throws {
        let prompt = try await prepare {
            // Core Image counts from the bottom.
            let quarters: [(CIColor, Int, Int)] = [(.red, 0, 512), (.green, 512, 512), (.blue, 0, 0), (.white, 512, 0)]
            return [
                quarters.reduce(CIImage.empty()) { picture, quarter in
                    CIImage(color: quarter.0)
                        .cropped(to: CGRect(x: quarter.1, y: quarter.2, width: 512, height: 512))
                        .composited(over: picture)
                }
            ]
        }
        let expected: [[Float]] = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1], [1, 1, 1], [0, 0, 0]]
        try #require(prompt.colors.count == expected.count)
        for (color, expected) in zip(prompt.colors, expected) {
            for (value, expected) in zip(color, expected) { #expect(abs(value - expected) < 0.05) }
        }
    }

    @Test("Several pictures of different sizes keep their order") func several() async throws {
        let prompt = try await prepare([(480, 640), (725, 725), (300, 300)])
        #expect(prompt.grids == [[26, 36]] + Array(repeating: [32, 32], count: 5) + [[18, 18]])
        #expect(
            prompt.tokens == [Self.start] + tokens(234) + [Self.end] + tiled(rows: 2, columns: 2, overview: 256)
                + [Self.start] + tokens(81) + [Self.end])
    }

    @Test("Settings count at the top level and inside image_processor", arguments: [true, false])
    func settings(nested: Bool) async throws {
        func settings(_ values: String) -> String { nested ? #"{"image_processor": \#(values)}"# : values }
        let whole = try await prepare(
            [(2000, 3000)], settings: settings(#"{"do_image_splitting": false, "max_image_tokens": 256}"#))
        #expect(whole.grids == [[26, 38]])
        let noOverview = try await prepare([(2000, 3000)], settings: settings(#"{"use_thumbnail": false}"#))
        #expect(noOverview.tokens == tiled(rows: 2, columns: 3, overview: nil))
    }

    /// LiquidAI's MLX bundles have both settings off, left over from an image processor of mlx-vlm that could not cut
    /// tiles yet. Today's mlx-vlm ignores them. The original models have both on.
    @Test("The settings of an MLX bundle do not switch the tiles off") func convertedBundle() async throws {
        let prompt = try await prepare(
            [(2000, 3000)],
            settings: """
                {"image_processor": {"image_processor_type": "Lfm2VlNumpyImageProcessor",
                                     "do_image_splitting": false, "use_thumbnail": false}}
                """)
        #expect(prompt.tokens == tiled(rows: 2, columns: 3, overview: 247))
    }

    @Test("Tokens the vocabulary lacks are left out") func missingTokens() async throws {
        var tokenizer = ImageTokenizer()
        tokenizer.vocabulary = ["<image>": Self.image]
        let prompt = try await prepare("A", tokenizer: tokenizer) {
            [CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 640, height: 480))]
        }
        #expect(prompt.tokens.filter { $0 != 65 } == tokens(234))
    }

    @Test("Text without a picture stays as it is") func text() async throws {
        #expect(try await prepare("AB") { [] }.tokens == [65, 66])
    }

    /// Pictures of different sizes share one array, so the smaller ones are followed by padding.
    @Test("What fills up a small picture does not change the answer") func padding() async throws {
        let configuration = try JSONDecoder().decode(
            LFM2VLConfiguration.self,
            from: Data(
                """
                {"model_type": "lfm2_vl", "image_token_id": 1, "projector_hidden_size": 16,
                 "projector_use_layernorm": false,
                 "text_config": {"model_type": "lfm2", "hidden_size": 16, "num_hidden_layers": 2,
                    "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 32,
                    "layer_types": ["conv", "full_attention"]},
                 "vision_config": {"model_type": "siglip2_vision_model", "hidden_size": 8, "intermediate_size": 16,
                    "num_hidden_layers": 2, "num_attention_heads": 2, "patch_size": 2, "num_patches": 16}}
                """.utf8))
        let difference: Float = try await MLXMetalTestLock.withLock {
            let model = LFM2VL(configuration)
            let pixels = MLXRandom.normal([2, 64, 12], key: MLXRandom.key(7))
            func logits(filling: Float) throws -> MLXArray {
                let small = concatenated([pixels[0 ..< 1, 0 ..< 16], full([1, 48, 12], values: filling)], axis: 1)
                let input = LMInput(
                    text: .init(tokens: MLXArray([2] + Array(repeating: 1, count: 4 + 16) + [3])[.newAxis]),
                    image: .init(
                        pixels: concatenated([small, pixels[1 ..< 2]], axis: 0), frames: [THW(1, 4, 4), THW(1, 8, 8)]))
                guard case .logits(let output) = try model.prepare(
                    input, cache: model.newCache(parameters: nil), windowSize: nil)
                else { return MLXArray(Float.nan) }
                return output.logits
            }
            return abs(try logits(filling: 0) - logits(filling: 5)).max().item(Float.self)
        }
        #expect(difference == 0)
    }
}
