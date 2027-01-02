import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// Qwen3-VL and all later Qwen models were trained on videos in which each pair of frames is a picture of its own,
/// after the time it was taken. The expected text and positions come from the reference (transformers main,
/// `Qwen3VLProcessor` and `get_rope_index` of Qwen 3.5).
@Suite("Qwen3-VL videos have a time before each pair of frames", .serialized)
struct Qwen3VLVideoPromptTests {
    /// Special tokens and characters as numbers, and a template like Qwen's.
    private struct VideoTokenizer: Tokenizer {
        static let special = [
            "<|vision_start|>": 200_001, "<|vision_end|>": 200_002, "<|image_pad|>": 200_003, "<|video_pad|>": 200_004,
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
            let text = messages.map { message in
                let parts = message["content"] as? [[String: any Sendable]] ?? []
                return parts.map { part in
                    switch part["type"] as? String {
                    case "image": "<|vision_start|><|image_pad|><|vision_end|>"
                    case "video": "<|vision_start|><|video_pad|><|vision_end|>"
                    default: part["text"] as? String ?? ""
                    }
                }.joined()
            }.joined(separator: "\n")
            return encode(text: text, addSpecialTokens: false)
        }
    }

    private struct Prompt: Sendable {
        var text = ""
        var grids: [[Int]] = []
    }

    private static let settings = """
        {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "image_processor_type": "Qwen2VLImageProcessor",
         "merge_size": 2, "patch_size": 16, "temporal_patch_size": 2,
         "size": {"longest_edge": 16777216, "shortest_edge": 1024}}
        """

    /// The prompt of messages that each have a text and videos of 64 x 32 pixels, given as the times of their frames.
    private func prepare(
        _ messages: [(text: String, images: Int, videos: [[Double]])],
        with processor: @escaping @Sendable (Qwen3VLProcessorConfiguration, any Tokenizer) -> any UserInputProcessor = {
            Qwen3VLProcessor($0, tokenizer: $1)
        }
    ) async throws -> Prompt {
        let configuration = try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self, from: Data(Self.settings.utf8))
        return try await MLXMetalTestLock.withLock {
            let picture = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 32))
            let chat: [Chat.Message] = messages.map { message in
                .user(
                    message.text, images: (0 ..< message.images).map { _ in .ciImage(picture) },
                    videos: message.videos.map { times in
                        .frames(
                            times.map {
                                .init(frame: picture, timeStamp: CMTime(seconds: $0, preferredTimescale: 600))
                            })
                    })
            }
            let tokenizer = VideoTokenizer()
            let input = try await processor(configuration, tokenizer).prepare(input: UserInput(chat: chat))
            return Prompt(
                text: tokenizer.decode(
                    tokenIds: input.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false),
                grids: input.video?.frames?.map { [$0.t, $0.h, $0.w] } ?? [])
        }
    }

    private func video(_ times: [String]) -> String {
        times.map { "<\($0) seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>" }.joined()
    }

    /// Two frames each second for 2.5 seconds; the sampling keeps five of the six.
    private static let clip = [0, 0.5, 1, 1.5, 2, 2.5]

    @Test("Each pair of frames has the mean of its times, a last single frame its own") func times() async throws {
        let prompt = try await prepare([("What happens?", 0, [Self.clip])])
        #expect(prompt.grids == [[3, 2, 4]])
        #expect(prompt.text == video(["0.2", "1.2", "2.5"]) + "What happens?")
    }

    @Test("Several videos and a picture in one chat") func severalVideos() async throws {
        let prompt = try await prepare([("A", 1, [Self.clip, [0, 1, 2, 3]]), ("B", 0, [Self.clip])])
        #expect(prompt.grids == [[3, 2, 4], [2, 2, 4], [3, 2, 4]])
        let picture = "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"
        let clip = video(["0.2", "1.2", "2.5"])
        #expect(prompt.text == picture + clip + video(["0.5", "2.5"]) + "A\n" + clip + "B")
    }

    @Test("Ling 3 VL, which has other positions for videos, keeps one block without times") func ling() async throws {
        let prompt = try await prepare([("A", 0, [Self.clip])]) { BailingMM2Processor($0, tokenizer: $1) }
        #expect(prompt.grids == [[3, 2, 4]])
        #expect(
            prompt.text == "<|vision_start|>" + String(repeating: "<|video_pad|>", count: 6) + "<|vision_end|>A")
    }

    /// Text, a picture of 2 x 2 tokens, text, two pairs of frames of 2 x 3 tokens with text between them, text.
    @Test("Each pair of frames gets the positions of a picture") func positions() async throws {
        let (start, end, image, video) = (Int32(103), Int32(104), Int32(101), Int32(102))
        let pair = [start] + Array(repeating: video, count: 6) + [end]
        let tokens =
            [1, 2, start] + Array(repeating: image, count: 4) + [end, 5, 6, 7] + pair + [8, 9] + pair + [10, 11, 12]
        let (positions, delta) = try await MLXMetalTestLock.withLock {
            let (positions, delta) = Qwen3VLLanguage.getRopeIndex(
                inputIds: MLXArray(tokens).expandedDimensions(axis: 0), imageGridTHW: [THW(1, 4, 4)],
                videoGridTHW: [THW(2, 4, 6)], spatialMergeSize: 2, imageTokenId: Int(image),
                videoTokenId: Int(video), visionStartTokenId: Int(start))
            return ((0 ..< 3).map { positions[$0, 0].asArray(Int.self) }, delta.asArray(Int.self))
        }
        #expect(
            positions[0] == [
                0, 1, 2, 3, 3, 3, 3, 5, 6, 7, 8, 9, 10, 10, 10, 10, 10, 10, 13, 14, 15, 16, 17, 17, 17, 17, 17, 17, 20,
                21, 22, 23,
            ])
        #expect(
            positions[1] == [
                0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 10, 10, 10, 11, 11, 11, 13, 14, 15, 16, 17, 17, 17, 18, 18, 18, 20,
                21, 22, 23,
            ])
        #expect(
            positions[2] == [
                0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 17, 18, 19, 20,
                21, 22, 23,
            ])
        #expect(delta == [-8])
    }

    /// The end of the first message stays a place where a later chat can continue: its state holds the whole video.
    @Test("A cache boundary after a video moves with it") func boundary() throws {
        let tokenizer = VideoTokenizer()
        let placeholder = "<|vision_start|><|video_pad|><|vision_end|>"
        let start = tokenizer.encode(text: "a" + placeholder, addSpecialTokens: false)
        let pairs = [Array(repeating: 7, count: 5), Array(repeating: 8, count: 3)]
        let expanded = try QwenVL.expandPaddingTokens(
            in: start + tokenizer.encode(text: "b" + placeholder + "c", addSpecialTokens: false),
            frames: [THW(3, 2, 4), THW(1, 2, 4)], paddingToken: "<|video_pad|>", mergeSize: 2, tokenizer: tokenizer,
            boundaries: .init(all: [1, 3, start.count + 1], stable: [1]), replacements: pairs)
        #expect(expanded.tokens == [97] + pairs[0] + [98] + pairs[1] + [99])
        #expect(expanded.boundaries.all == [1, 7])
        #expect(expanded.boundaries.stable == [1])
    }
}
