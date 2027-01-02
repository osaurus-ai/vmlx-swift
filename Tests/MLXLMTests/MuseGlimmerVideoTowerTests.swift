import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXVLM

/// Muse Glimmer 1.5 averages blocks of 2 x 2 patches of a video before it merges 2 x 2 of the results into a token.
@Suite("Muse-Glimmer 1.5 compresses videos", .serialized)
struct MuseGlimmerVideoTowerTests {
    private static let vision = """
        "hidden_size": 16, "num_hidden_layers": 2, "intermediate_size": 32, "num_attention_heads": 2,
        "patch_size": 2, "patch_temporal": 2, "merge_size": 2, "pos_emb_height": 4, "pos_emb_width": 4,
        "use_ij_pos_encoding": true, "video_compression_ratio": 4
        """

    /// The largest difference between two arrays; infinite when their shapes differ.
    private static func distance(_ a: MLXArray, _ b: MLXArray) -> Float {
        a.shape == b.shape ? abs(a - b).max().item(Float.self) : .infinity
    }

    /// As a picture, a grid gives one token for each block of 2 x 2 patches, all four values of a feature together. So
    /// the mean over these four is what the compression makes of the block.
    @Test("A token is the merge of four means, each video in its own grid") func means() async throws {
        let configuration = try JSONDecoder().decode(
            MuseGlimmerVisionConfiguration.self, from: Data("{\(Self.vision)}".utf8))
        let (square, wide, both): (Float, Float, Float) = try await MLXMetalTestLock.withLock {
            let tower = MuseGlimmerVisionModel(configuration)
            let patches = MLXRandom.normal([80, 24], key: MLXRandom.key(3))
            func means(_ patches: MLXArray, _ frame: THW) -> MLXArray {
                tower(patches, frames: [frame]).reshaped(-1, 16, 4).mean(axis: -1)
            }
            func token(_ blocks: [MLXArray]) -> MLXArray { stacked(blocks, axis: -1).reshaped(1, 64) }

            // Two pairs of frames, 4 x 4 patches each: the four blocks of a pair make one token.
            let first = means(patches[0 ..< 32], THW(2, 4, 4))
            let squareTokens = concatenated([
                token([first[0], first[1], first[2], first[3]]), token([first[4], first[5], first[6], first[7]]),
            ])
            // 4 x 8 patches: two rows of four blocks, of which each token takes two rows and two columns.
            let second = means(patches[32 ..< 64], THW(1, 4, 8))
            let wideTokens = concatenated([
                token([second[0], second[1], second[4], second[5]]),
                token([second[2], second[3], second[6], second[7]]),
            ])
            let picture = tower(patches[64 ..< 80], frames: [THW(1, 4, 4)])
            let mixed = concatenated([patches[64 ..< 80], patches[0 ..< 64]])
            return (
                Self.distance(tower(patches[0 ..< 32], frames: [THW(2, 4, 4)], videos: 1), squareTokens),
                Self.distance(tower(patches[32 ..< 64], frames: [THW(1, 4, 8)], videos: 1), wideTokens),
                Self.distance(
                    tower(mixed, frames: [THW(1, 4, 4), THW(2, 4, 4), THW(1, 4, 8)], videos: 2),
                    concatenated([picture, squareTokens, wideTokens]))
            )
        }
        #expect(square < 1e-4)
        #expect(wide < 1e-4)
        #expect(both < 1e-4, "a picture beside videos stays as it is")
    }

    /// `tokens` video tokens for two pairs of frames of `side` x `side` patches: the shape of the logits.
    private func answer(tokens: Int, side: Int) async throws -> [Int] {
        let configuration = try JSONDecoder().decode(
            MuseGlimmerConfiguration.self,
            from: Data(
                """
                {"model_type": "muse_glimmer", "image_token_id": 60, "video_token_id": 61, "projector_hidden_size": 16,
                 "text_config": {"model_type": "muse_glimmer_text", "hidden_size": 32, "num_hidden_layers": 2,
                    "intermediate_size": 64, "num_attention_heads": 2, "head_dim": 16, "num_key_value_heads": 1,
                    "vocab_size": 64, "sliding_window": 64},
                 "vision_config": {\(Self.vision)}}
                """.utf8))
        return try await MLXMetalTestLock.withLock {
            let model = MuseGlimmer(configuration)
            let input = LMInput(
                text: .init(tokens: MLXArray([1] + Array(repeating: 61, count: tokens) + [2])[.newAxis]),
                video: .init(pixels: MLXArray.zeros([2 * side * side, 24]), frames: [THW(2, side, side)]))
            guard case .logits(let output) = try model.prepare(input, cache: model.newCache(), windowSize: 64)
            else { return [] }
            return output.logits.shape
        }
    }

    @Test("The model takes the compressed video, and refuses a prompt for one without compression")
    func counts() async throws {
        #expect(try await answer(tokens: 2, side: 4).last == 64)
        await #expect(throws: VLMError.processing("the prompt has 8 image and video tokens for 2 features")) {
            try await answer(tokens: 8, side: 4)
        }
        await #expect(throws: VLMError.processing("6 x 6 patches cannot be divided by 4")) {
            try await answer(tokens: 18, side: 6)
        }
    }

    @Test("A compression that is no square is refused") func ratio() {
        #expect([1, 4, 16, 0, -4, 2, 8].map(MuseGlimmerVisionConfiguration.poolFactor) == [1, 2, 4, nil, nil, nil, nil])
    }
}
