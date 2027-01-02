import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// Sizes and prompts of pictures and videos for GLM-4.1V, GLM-4.5V, GLM-4.6V and GLM-OCR. The expected values come from
/// the reference (transformers main): `smart_resize`, `Glm4vProcessor` and `Glm46VProcessor`.
@Suite("GLM-4V pictures and videos keep to the model's limits", .serialized)
struct Glm4vMediaPromptTests {
    /// Special tokens and characters as numbers, and a template like GLM's.
    private struct MediaTokenizer: Tokenizer {
        static let special = [
            "<|begin_of_image|>": 200_001, "<|image|>": 200_002, "<|end_of_image|>": 200_003,
            "<|begin_of_video|>": 200_004, "<|video|>": 200_005, "<|end_of_video|>": 200_006,
        ]

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var tokens: [Int] = []
            var rest = Substring(text)
            while let first = rest.first {
                if first == "<", let token = Self.special.first(where: { rest.hasPrefix($0.key) }) {
                    tokens.append(token.value)
                    rest = rest.dropFirst(token.key.count)
                } else {
                    tokens += first.unicodeScalars.map { Int($0.value) }
                    rest = rest.dropFirst()
                }
            }
            return tokens
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { convertIdToToken($0) ?? String(UnicodeScalar(UInt32($0)).map(Character.init) ?? "?") }
                .joined()
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            let text = messages.flatMap { $0["content"] as? [[String: any Sendable]] ?? [] }.map { part in
                switch part["type"] as? String {
                case "image": "<|begin_of_image|><|image|><|end_of_image|>"
                case "video": "<|begin_of_video|><|video|><|end_of_video|>"
                default: part["text"] as? String ?? ""
                }
            }
            return encode(text: text.joined(), addSpecialTokens: false)
        }
    }

    private struct Prompt: Sendable {
        var text = ""
        var grids: [[Int]] = []
    }

    /// `limit`: the pixels of a picture, with its repetition; `videoLimit`: those of all frames of a video.
    private func prepare(
        _ processor: String = "Glm46VProcessor", limit: Int = 9_633_792, videoLimit: Int = 150_528, size: CGSize,
        video times: [Double]? = nil
    ) async throws -> Prompt {
        let settings = """
            {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "merge_size": 2, "patch_size": 14,
             "temporal_patch_size": 2, "size": {"shortest_edge": 12544, "longest_edge": \(limit)},
             "video_preprocessor_config": {"size": {"shortest_edge": 12544, "longest_edge": \(videoLimit)}}}
            """
        let tokenizer = MediaTokenizer()
        let made = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(settings.utf8), processorType: processor, tokenizer: tokenizer)
        return try await MLXMetalTestLock.withLock {
            let picture = CIImage(color: .red).cropped(to: CGRect(origin: .zero, size: size))
            let videos: [UserInput.Video] =
                times.map { times in
                    [
                        .frames(
                            times.map {
                                .init(frame: picture, timeStamp: CMTime(seconds: $0, preferredTimescale: 600))
                            })
                    ]
                } ?? []
            let input = try await made.prepare(
                input: UserInput(
                    chat: [.user("A", images: times == nil ? [.ciImage(picture)] : [], videos: videos)]))
            return Prompt(
                text: tokenizer.decode(
                    tokenIds: input.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false),
                grids: input.image?.frames?.map { [$0.t, $0.h, $0.w] } ?? [])
        }
    }

    private func picture(_ tokens: Int) -> String {
        "<|begin_of_image|>" + String(repeating: "<|image|>", count: tokens) + "<|end_of_image|>"
    }

    /// The model doubles a picture in time, and the limits count both copies.
    @Test(
        "Pictures",
        arguments: [
            (4032, 3024, 9_633_792, [134, 180]), (3840, 2160, 9_633_792, [116, 208]),
            (4032, 3024, 11_760_000, [150, 200]), (640, 480, 9_633_792, [34, 46]), (120, 90, 9_633_792, [6, 8]),
            (300, 20, 9_633_792, [2, 30]),
        ])
    func pictures(width: Int, height: Int, limit: Int, grid: [Int]) async throws {
        let prompt = try await prepare(limit: limit, size: CGSize(width: width, height: height))
        #expect(prompt.grids == [[1] + grid])
        #expect(prompt.text == "A" + picture(grid[0] * grid[1] / 4))
    }

    /// The limit of a video is for all its frames together. The sampling keeps one frame less than it gets here.
    @Test("Frames of videos", arguments: [(6, 320, 240, [8, 12]), (5, 320, 240, [12, 16]), (4, 56, 28, [4, 6])])
    func frames(count: Int, width: Int, height: Int, grid: [Int]) async throws {
        let prompt = try await prepare(
            size: CGSize(width: width, height: height), video: (0 ..< count).map { Double($0) / 2 })
        #expect(prompt.grids == Array(repeating: [1] + grid, count: count / 2))
    }

    /// Two frames each second for 2.5 seconds; the sampling keeps five of the six.
    @Test(
        "A video keeps its start and end, and each version writes the times its own way",
        arguments: [
            ("Glm4vProcessor", ["0", "1", "2"]), ("Glm46VProcessor", ["0.0 seconds", "1.0 seconds", "2.5 seconds"]),
        ])
    func times(processor: String, times: [String]) async throws {
        let prompt = try await prepare(
            processor, size: CGSize(width: 320, height: 240), video: [0, 0.5, 1, 1.5, 2, 2.5])
        #expect(
            prompt.text == "A<|begin_of_video|>" + times.map { picture(24) + $0 }.joined() + "<|end_of_video|>")
    }

    @Test("Without settings for videos, the reference's limits hold") func defaultLimits() throws {
        let settings = """
            {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "merge_size": 2, "patch_size": 14,
             "temporal_patch_size": 2, "size": {"shortest_edge": 12544, "longest_edge": 9633792}}
            """
        let config = try JSONDecoder().decode(GlmOcrProcessorConfiguration.self, from: Data(settings.utf8))
        #expect(config.videoMinPixels == 12_544)
        #expect(config.videoMaxPixels == 47_040_000)
    }
}
