import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt of a picture as the reference builds it (transformers, MuseGlimmerProcessor): the template writes a bare
/// `<|patch|>`, the processor puts `<|image_start|>` and `<|image_end|>` around the tokens of the picture.
@Suite("Muse-Glimmer image prompts have a start and an end", .serialized)
struct MuseGlimmerImagePromptTests {
    struct PatchTokenizer: Tokenizer {
        static let special = ["<|image_start|>": 200_080, "<|image_end|>": 200_081, "<|patch|>": 200_092]

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }

        /// The processor takes a token only if its id decodes back to it.
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.compactMap(convertIdToToken).joined()
        }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            Self.special[text].map { [$0] } ?? text.unicodeScalars.map { Int($0.value) }
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            messages.flatMap { message in
                let parts = message["content"] as? [Any] ?? [["type": "text", "text": message["content"]]]
                return parts.compactMap { $0 as? [String: Any] }.flatMap {
                    encode(
                        text: $0["type"] as? String == "image" ? "<|patch|>" : $0["text"] as? String ?? "",
                        addSpecialTokens: false)
                }
            }
        }
    }

    private struct Prompt: Sendable {
        var tokens: [Int] = []
        /// Height and width of each picture, in patches.
        var grids: [[Int]] = []
    }

    private func prepare(
        _ text: String, pictures: [CGSize], maxImageTokens: Int = 4096
    ) async throws -> Prompt {
        let configuration = try JSONDecoder().decode(
            MuseGlimmerProcessorConfiguration.self,
            from: Data(
                """
                {"image_processor": {"patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
                                     "max_image_tokens": \(maxImageTokens)}}
                """.utf8))
        return try await MLXMetalTestLock.withLock {
            let images = pictures.map {
                UserInput.Image.ciImage(CIImage(color: .red).cropped(to: CGRect(origin: .zero, size: $0)))
            }
            let input = try await MuseGlimmerProcessor(configuration, tokenizer: PatchTokenizer())
                .prepare(input: UserInput(chat: [.user(text, images: images)]))
            return Prompt(
                tokens: input.text.tokens.reshaped(-1).asArray(Int.self),
                grids: input.image?.frames?.map { [$0.h, $0.w] } ?? [])
        }
    }

    private func picture(_ tokens: Int) -> [Int] { [200_080] + Array(repeating: 200_092, count: tokens) + [200_081] }

    @Test("Each picture has a start and an end token") func delimiters() async throws {
        let one = try await prepare("A", pictures: [CGSize(width: 84, height: 56)])
        #expect(one.tokens == picture(6) + [65])
        let two = try await prepare(
            "A", pictures: [CGSize(width: 84, height: 56), CGSize(width: 28, height: 28)])
        #expect(two.tokens == picture(6) + picture(1) + [65])
    }

    /// Computed with the reference's `smart_resize` (patches of 28 pixels), given here in patches of 14. So is the limit
    /// below.
    @Test(
        "The size is the grid closest to the shape of the picture",
        arguments: [
            (40, 60, [4, 6]), (100, 300, [8, 22]), (480, 640, [34, 46]), (1080, 1920, [78, 138]),
            (3000, 2000, [156, 104]), (4000, 6000, [104, 156]), (10, 500, [2, 36]), (20, 20, [2, 2]),
        ])
    func size(height: Int, width: Int, grid: [Int]) async throws {
        let prompt = try await prepare("", pictures: [CGSize(width: width, height: height)])
        #expect(prompt.grids == [grid])
        #expect(prompt.tokens == picture(grid[0] * grid[1] / 4))
    }

    /// Two grids fit a square equally well. The reference takes either; here it is the one closer to the picture's size.
    @Test("A square keeps the closer of two square grids", arguments: [(60, 4), (80, 6)])
    func square(side: Int, grid: Int) async throws {
        let prompt = try await prepare("", pictures: [CGSize(width: side, height: side)])
        #expect(prompt.grids == [[grid, grid]])
    }

    @Test("The token limit holds") func limit() async throws {
        let prompt = try await prepare("", pictures: [CGSize(width: 640, height: 480)], maxImageTokens: 20)
        #expect(prompt.grids == [[8, 10]])
        #expect(prompt.tokens == picture(20))
    }
}
