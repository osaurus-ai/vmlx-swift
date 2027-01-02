import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing

@testable import MLXVLM

/// These models read a prompt from left to right, count positions in tokens and put a picture's features only at its
/// placeholders. So a stored chat can be continued with a picture; nothing before the picture has to be read again.
@Suite("A stored chat is continued with a picture", .serialized)
struct ReuseBeforePictureTests {
    enum Family: String, CaseIterable, Sendable {
        case gemma3, gemma4, mistral3, mistral4, lfm2, inkling2, apertus
    }

    /// A small random model, and the size of one picture. Token 1 is the picture's placeholder.
    private struct Small {
        var model: any LanguageModel
        var tokens: Int
        var shape: [Int]
        var frames: [THW]
    }

    private static func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder.json5().decode(type, from: Data(json.utf8))
    }

    private static func small(_ family: Family) throws -> Small {
        let pixtral = """
            "model_type": "mistral3", "image_token_index": 1,
            "vision_config": {"model_type": "pixtral", "hidden_size": 8, "num_hidden_layers": 2,
                "num_attention_heads": 2, "intermediate_size": 16, "patch_size": 2, "image_size": 16}
            """
        let mistral = """
            "hidden_size": 16, "num_hidden_layers": 2, "intermediate_size": 32, "num_attention_heads": 2,
            "rms_norm_eps": 1e-5, "vocab_size": 32, "head_dim": 8, "rope_theta": 10000
            """
        switch family {
        case .gemma3:
            // The sliding window is shorter than the prompt.
            let configuration = try decode(
                Gemma3Configuration.self,
                """
                {"model_type": "gemma3", "image_token_id": 1, "mm_tokens_per_image": 4,
                 "text_config": {"model_type": "gemma3_text", "hidden_size": 16, "num_hidden_layers": 6,
                    "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                    "query_pre_attn_scalar": 8, "sliding_window": 8},
                 "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 8, "num_hidden_layers": 2,
                    "intermediate_size": 16, "num_attention_heads": 2, "patch_size": 2, "image_size": 4}}
                """)
            return Small(model: Gemma3(configuration), tokens: 4, shape: [1, 3, 4, 4], frames: [THW(1, 4, 4)])
        case .gemma4:
            let configuration = try decode(
                Gemma4Configuration.self,
                """
                {"model_type": "gemma4_unified", "image_token_id": 1, "audio_token_id": 31,
                 "text_config": {"model_type": "gemma4_text", "hidden_size": 8, "intermediate_size": 16,
                    "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 8,
                    "global_head_dim": 8, "vocab_size": 32, "sliding_window": 8,
                    "layer_types": ["sliding_attention", "full_attention"]},
                 "vision_config": {"model_type": "gemma4_unified_vision", "hidden_size": 8, "patch_size": 2,
                    "model_patch_size": 6, "pooling_kernel_size": 3, "mm_embed_dim": 8, "mm_posemb_size": 16,
                    "num_soft_tokens": 4, "output_proj_dims": 8}}
                """)
            return Small(
                model: try Gemma4(configuration, requesting: [.text, .vision]), tokens: 4, shape: [1, 3, 12, 12],
                frames: [THW(1, 12, 12)])
        case .mistral3:
            let configuration = try decode(
                Mistral3VLMConfiguration.self,
                "{\(pixtral), \"text_config\": {\"model_type\": \"ministral3\", \(mistral)}}")
            return Small(model: Mistral3VLM(configuration), tokens: 2, shape: [1, 3, 4, 8], frames: [THW(1, 4, 8)])
        case .mistral4:
            let configuration = try decode(
                Mistral4VLMConfiguration.self,
                """
                {\(pixtral),
                 "text_config": {"model_type": "mistral4", \(mistral), "kv_lora_rank": 8, "q_lora_rank": 8,
                    "qk_rope_head_dim": 4, "qk_nope_head_dim": 4, "v_head_dim": 8, "n_routed_experts": 2,
                    "num_experts_per_tok": 1, "n_shared_experts": 1, "moe_intermediate_size": 8}}
                """)
            return Small(model: Mistral4VLM(configuration), tokens: 2, shape: [1, 3, 4, 8], frames: [THW(1, 4, 8)])
        case .lfm2:
            let configuration = try decode(
                LFM2VLConfiguration.self,
                """
                {"model_type": "lfm2_vl", "image_token_id": 1, "projector_hidden_size": 16,
                 "projector_use_layernorm": false,
                 "text_config": {"model_type": "lfm2", "hidden_size": 16, "num_hidden_layers": 2,
                    "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": 32,
                    "layer_types": ["conv", "full_attention"]},
                 "vision_config": {"model_type": "siglip2_vision_model", "hidden_size": 8, "intermediate_size": 16,
                    "num_hidden_layers": 2, "num_attention_heads": 2, "patch_size": 2, "num_patches": 16}}
                """)
            return Small(model: LFM2VL(configuration), tokens: 4, shape: [1, 16, 12], frames: [THW(1, 4, 4)])
        case .inkling2:
            let configuration = try decode(
                Inkling2LoopConfiguration.self,
                """
                {"model_type": "inkling2_loop", "image_token_id": 1,
                 "text_config": {"hidden_size": 32, "num_hidden_layers": 4, "vocab_size": 64, "unpadded_vocab_size": 64,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "d_rel": 4, "rel_extent": 32,
                    "sliding_window_size": 16, "local_layer_ids": [0, 1, 2], "n_layers_per_attn_res_block": 1,
                    "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 32,
                    "loop_config": {"core_start": 1, "core_end": 3, "num_passes": 3, "gate_rank": 8}},
                 "vision_config": {"hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 2,
                    "spatial_merge_size": 2, "posemb_grid_size": 4, "projection_hidden_dim": 16}}
                """)
            return Small(
                model: Inkling2LoopModel(configuration), tokens: 2, shape: [2, 4, 4, 3], frames: [THW(1, 1, 2)])
        case .apertus:
            let configuration = try decode(
                Apertus1p5Configuration.self,
                """
                {"image_token_id": 1, "image_token_offset": 32,
                 "text_config": {"model_type": "apertus", "hidden_size": 16, "intermediate_size": 32,
                    "num_hidden_layers": 2, "num_attention_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 96},
                 "vision_tokenizer_config": {"codebook_size": 64, "embed_dim": 4, "latent_channels": 4,
                    "base_channels": 32, "channel_multiplier": [1, 1], "num_res_blocks": 1, "attn_resolutions": [],
                    "resolution": 4, "in_channels": 3}}
                """)
            return Small(model: Apertus1p5(configuration), tokens: 4, shape: [1, 4, 4, 3], frames: [THW(1, 4, 4)])
        }
    }

    /// The model's scores for the token after `input`.
    private static func scores(_ model: any LanguageModel, _ input: LMInput, _ cache: [KVCache]) throws -> MLXArray {
        let logits: MLXArray
        switch try model.prepare(input, cache: cache, windowSize: nil) {
        case .tokens(let rest):
            logits = model(LMInput.Text(tokens: rest.tokens.reshaped(1, -1)), cache: cache, state: nil).logits
        case .logits(let output):
            logits = output.logits
        }
        let last = logits[0, -1].asType(.float32)
        eval([last] + cache.flatMap(\.state))
        return last
    }

    private struct Outcome: Sendable {
        var startsOver = true
        /// Largest difference from the complete run.
        var continued = Float.nan
        var otherPicture = Float.nan
        var otherChat = Float.nan
    }

    @Test("The answer is the one of a complete run", arguments: Family.allCases)
    func continued(family: Family) async throws {
        let outcome: Outcome = try await MLXMetalTestLock.withLock {
            MLXRandom.seed(7)
            let small = try Self.small(family)
            let model = small.model
            let pixels = MLXRandom.normal([2] + small.shape, key: MLXRandom.key(3))
            let chat = (0 ..< 20).map { 2 + ($0 * 7) % 29 }
            let question = Array(repeating: 1, count: small.tokens) + [5, 9, 4]

            func prompt(_ tokens: [Int], picture: Int) -> LMInput {
                LMInput(
                    text: .init(tokens: MLXArray(tokens)[.newAxis], tokenIds: tokens),
                    image: .init(pixels: pixels[picture], frames: small.frames), mediaTokenIds: [1])
            }
            let complete = try Self.scores(
                model, prompt(chat + question, picture: 0), model.newCache(parameters: nil))
            func difference(_ scores: MLXArray) -> Float { abs(scores - complete).max().item(Float.self) }

            /// Reads `chat` alone, then the question with its picture.
            func continuing(_ chat: [Int]) throws -> (startsOver: Bool, scores: MLXArray) {
                let cache = model.newCache(parameters: nil)
                _ = try Self.scores(
                    model, LMInput(text: .init(tokens: MLXArray(chat)[.newAxis], tokenIds: chat)), cache)
                let whole = prompt(chat + question, picture: 0)
                let plan = CacheBoundarySaltPlan.make(
                    requestSalt: "picture", input: whole, lookupTokenIds: chat + question, model: model,
                    parameters: GenerateParameters())
                return (
                    cacheHitSuffixRequiresMediaRollback(
                        input: whole, remainingTokens: question, matchedTokens: chat.count, plan: plan),
                    try Self.scores(
                        model,
                        mediaCarryingSuffixInput(from: whole, remainingTokens: question, matchedTokens: chat.count),
                        cache)
                )
            }
            let continued = try continuing(chat)
            var otherChat = chat
            otherChat[17] = otherChat[17] == 3 ? 4 : 3
            return Outcome(
                startsOver: continued.startsOver, continued: difference(continued.scores),
                otherPicture: difference(
                    try Self.scores(model, prompt(chat + question, picture: 1), model.newCache(parameters: nil))),
                otherChat: difference(try continuing(otherChat).scores))
        }
        #expect(!outcome.startsOver, "the stored chat is kept")
        #expect(outcome.continued * 100 < outcome.otherPicture, "\(outcome)")
        #expect(outcome.continued * 100 < outcome.otherChat, "\(outcome)")
    }
}
