import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// The language model gets embeddings with a root mean square of 1: from the table through a norm without weights, and
/// from pictures through the same norm after the projection (transformers: `perception_emb_norm`).
@Suite("Muse-Glimmer picture features are normed", .serialized)
struct MuseGlimmerFeatureNormTests {
    /// A projection whose features all point where the embedding of token 7 points makes a picture read like token 7,
    /// whatever its length (far above the epsilon of the norm).
    @Test("A picture that points like a token reads like it", arguments: [300, 30_000] as [Float])
    func likeAToken(length: Float) async throws {
        let configuration = try JSONDecoder().decode(
            MuseGlimmerConfiguration.self,
            from: Data(
                """
                {"model_type": "muse_glimmer", "image_token_id": 60, "video_token_id": 61, "projector_hidden_size": 16,
                 "text_config": {"model_type": "muse_glimmer_text", "hidden_size": 32, "num_hidden_layers": 2,
                    "intermediate_size": 64, "num_attention_heads": 2, "head_dim": 16, "num_key_value_heads": 1,
                    "vocab_size": 64, "sliding_window": 64},
                 "vision_config": {"hidden_size": 16, "num_hidden_layers": 2, "intermediate_size": 32,
                    "num_attention_heads": 2, "patch_size": 2, "patch_temporal": 2, "merge_size": 2,
                    "pos_emb_height": 4, "pos_emb_width": 4}}
                """.utf8))
        let (same, other): (Float, Float) = try await MLXMetalTestLock.withLock {
            MLXRandom.seed(11)
            let model = MuseGlimmer(configuration)
            // They start at zero (loading a checkpoint adds 1), which would switch the layers off.
            let norms = model.parameters().flattened().filter { $0.0.hasSuffix("norm.weight") }
            try model.update(
                parameters: ModuleParameters.unflattened(norms.map { ($0.0, MLXArray.ones($0.1.shape)) }), verify: [])
            let table = try #require(
                model.parameters().flattened().first { $0.0.hasSuffix("embed_tokens.weight") }?.1)
            func logits(_ tokens: [Int], picture: Bool = false) throws -> MLXArray {
                let input = LMInput(
                    text: .init(tokens: MLXArray(tokens)[.newAxis]),
                    image: picture
                        ? .init(pixels: MLXRandom.normal([4, 24], key: MLXRandom.key(1)), frames: [THW(1, 2, 2)]) : nil)
                guard case .logits(let output) = try model.prepare(input, cache: model.newCache(), windowSize: 64)
                else { return MLXArray(Float.nan) }
                return output.logits
            }
            // The sum of what the adapter gives may be negative; then the opposite projection points like the token.
            let toToken = repeated(table[7][0..., .newAxis], count: 16, axis: 1) * length
            var distances: [Float] = []
            for sign in [1, -1] as [Float] {
                try model.update(
                    parameters: ModuleParameters.unflattened(["vision_projection.weight": toToken * sign]),
                    verify: [])
                distances.append(
                    abs(try logits([1, 60, 2], picture: true) - (try logits([1, 7, 2]))).max().item(Float.self))
            }
            return (
                distances.min() ?? .nan, abs(try logits([1, 8, 2]) - (try logits([1, 7, 2]))).max().item(Float.self)
            )
        }
        #expect(same < 1e-3)
        #expect(other > 1e-2, "another token gives other logits")
    }
}
