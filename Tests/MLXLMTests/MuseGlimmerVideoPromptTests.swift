import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// The prompt of a video as the reference builds it (transformers, MuseGlimmerProcessor; vLLM for 1.5): the time, the
/// tokens of two frames, a separator, and so on, between a start and an end token.
@Suite("Muse-Glimmer video prompts have times and separators", .serialized)
struct MuseGlimmerVideoPromptTests {
    struct VideoTokenizer: Tokenizer {
        static let special = [
            "<|vid_start|>": 200_082, "<|vid_end|>": 200_083, "<|vid_frame_separator|>": 200_087,
            "<|video|>": 200_091,
        ]

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            Self.special[text].map { [$0] } ?? text.unicodeScalars.map { Int($0.value) }
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { convertIdToToken($0) ?? String(UnicodeScalar(UInt32($0)).map(Character.init) ?? "?") }
                .joined()
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            messages.flatMap { message in
                let parts = message["content"] as? [Any] ?? [["type": "text", "text": message["content"]]]
                return parts.compactMap { $0 as? [String: Any] }.flatMap {
                    encode(
                        text: $0["type"] as? String == "video" ? "<|video|>" : $0["text"] as? String ?? "",
                        addSpecialTokens: false)
                }
            }
        }
    }

    private struct Prompt: Sendable {
        var text = ""
        /// Pairs of frames, height and width in patches, for each video.
        var grids: [[Int]] = []
    }

    /// `second`: the version 1.5, which compresses videos.
    private func prepare(
        second: Bool, _ videos: [(size: CGSize, times: [Double])], frames: Int = 600
    ) async throws -> Prompt {
        let version =
            second
            ? #""max_video_frame_tokens": 256, "video_compression_ratio": 4"# : #""max_video_frame_tokens": 144"#
        let configuration = try JSONDecoder().decode(
            MuseGlimmerProcessorConfiguration.self,
            from: Data(
                """
                {"image_processor": {"patch_size": 14, "merge_size": 2, "temporal_patch_size": 2},
                 "video_processor": {"fps": 2.0, "num_frames": \(frames), \(version)}}
                """.utf8))
        return try await MLXMetalTestLock.withLock {
            let inputs: [UserInput.Video] = videos.map { video in
                .frames(
                    video.times.map { time in
                        UserInput.VideoFrame(
                            frame: CIImage(color: .red).cropped(to: CGRect(origin: .zero, size: video.size)),
                            timeStamp: CMTime(seconds: time, preferredTimescale: 600))
                    })
            }
            let tokenizer = VideoTokenizer()
            let input = try await MuseGlimmerProcessor(configuration, tokenizer: tokenizer)
                .prepare(input: UserInput(chat: [.user("A", videos: inputs)]))
            return Prompt(
                text: tokenizer.decode(
                    tokenIds: input.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false),
                grids: input.video?.frames?.map { [$0.t, $0.h, $0.w] } ?? [])
        }
    }

    private func video(_ tokens: Int, times: [String]) -> String {
        "<|vid_start|>"
            + times.map { "Time: \($0)s" + String(repeating: "<|video|>", count: tokens) }
            .joined(separator: "<|vid_frame_separator|>") + "<|vid_end|>"
    }

    /// Two frames each second for 2.5 seconds; the sampling keeps five of the six.
    private static let clip = [0, 0.5, 1, 1.5, 2, 2.5]

    @Test("Each pair of frames has its time, and a separator before the next", arguments: [false, true])
    func timesAndSeparators(second: Bool) async throws {
        let prompt = try await prepare(second: second, [(CGSize(width: 224, height: 112), Self.clip)])
        #expect(prompt.grids == [[3, 8, 16]])
        #expect(prompt.text == video(second ? 8 : 32, times: ["0.0", "1.0", "2.5"]) + "A")
    }

    @Test("Two videos in one message") func twoVideos() async throws {
        let prompt = try await prepare(
            second: true,
            [(CGSize(width: 224, height: 112), [0, 0.5, 1]), (CGSize(width: 56, height: 56), [0])])
        #expect(prompt.grids == [[1, 8, 16], [1, 4, 4]])
        #expect(prompt.text == video(8, times: ["0.0"]) + video(1, times: ["0.0"]) + "A")
    }

    /// Computed with the reference's `smart_resize`: 1.0 with patches of 28 pixels and 144 tokens, 1.5 with 56 and 256.
    @Test(
        "Frames keep to the limit for videos",
        arguments: [
            (false, 720, 1280, [18, 32]), (true, 720, 1280, [48, 84]), (false, 480, 640, [20, 26]),
            (true, 480, 640, [36, 48]), (true, 100, 300, [8, 24]),
        ])
    func size(second: Bool, height: Int, width: Int, grid: [Int]) async throws {
        let prompt = try await prepare(second: second, [(CGSize(width: width, height: height), [0])])
        #expect(prompt.grids == [[1] + grid])
        #expect(prompt.text == video(grid[0] * grid[1] / (second ? 16 : 4), times: ["0.0"]) + "A")
    }

    @Test("No more frames than the model takes") func limit() async throws {
        let times = (0 ..< 40).map { Double($0) / 2 }
        let prompt = try await prepare(second: true, [(CGSize(width: 56, height: 56), times)], frames: 4)
        #expect(prompt.grids == [[2, 4, 4]])
    }
}
