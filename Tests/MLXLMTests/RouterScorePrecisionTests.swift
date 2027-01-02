import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// Routers compute their scores in float32 (transformers; mlx-lm: `mx.sigmoid(gates.astype(mx.float32))`). In bf16
/// scores close to 1 have steps of 1/256, so experts with different logits get the same score and the sort decides.
///
/// Each block here has 16 experts. The router reads one logit per expert from the input, and expert number i writes
/// only to output number i: the output shows which experts were taken, and with which weight.
@Suite("Router scores in bf16 models", .serialized)
struct RouterScorePrecisionTests {
    enum Family: String, CaseIterable, Sendable {
        case glm4MoE = "glm4_moe"
        case glm4MoELite = "glm4_moe_lite"
        case miMoV2Flash = "mimo_v2_flash"
        case afMoE = "afmoe"
    }

    private static let experts = 16
    private static let hidden = 32

    private static func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder.json5().decode(type, from: Data(json.utf8))
    }

    private static func makeBlock(_ family: Family) throws -> Module & UnaryLayer {
        let common = """
            "model_type":"\(family.rawValue)","vocab_size":64,"hidden_size":\(hidden),"intermediate_size":32,
            "moe_intermediate_size":4,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,
            "max_position_embeddings":2048,"rms_norm_eps":1e-5,"rope_theta":10000.0,"num_experts_per_tok":2,
            "n_group":1,"topk_group":1,"tie_word_embeddings":false
            """
        let deepseek = """
            "n_routed_experts":\(experts),"routed_scaling_factor":1.0,"norm_topk_prob":false,
            "first_k_dense_replace":1,"attention_bias":false,"partial_rotary_factor":0.5
            """
        switch family {
        case .glm4MoE:
            return GLM4MoE(
                try decode(
                    GLM4MoEConfiguration.self, "{\(common),\(deepseek),\"head_dim\":16,\"use_qk_norm\":true}"),
                layerIdx: 1)
        case .glm4MoELite:
            return GLM4MoELiteMoE(
                try decode(
                    GLM4MoELiteConfiguration.self,
                    """
                    {\(common),\(deepseek),"kv_lora_rank":8,"q_lora_rank":8,"qk_rope_head_dim":8,
                     "qk_nope_head_dim":8,"v_head_dim":8}
                    """),
                layerIdx: 1)
        case .miMoV2Flash:
            return MiMoV2FlashMoE(
                try decode(
                    MiMoV2FlashConfiguration.self,
                    """
                    {\(common),\(deepseek),"hybrid_layer_pattern":[0,0],"moe_layer_freq":[0,1],
                     "add_swa_attention_sink_bias":false,"add_full_attention_sink_bias":false,
                     "sliding_window_size":64,"topk_method":"noaux_tc","scoring_func":"sigmoid",
                     "layernorm_epsilon":1e-5,"swa_rope_theta":10000.0,"swa_num_attention_heads":2,
                     "swa_num_key_value_heads":2,"head_dim":16,"v_head_dim":16,"swa_head_dim":16,
                     "swa_v_head_dim":16}
                    """),
                layerIdx: 1)
        case .afMoE:
            return AfMoEMoE(
                try decode(
                    AfMoEConfiguration.self,
                    """
                    {\(common),"head_dim":16,"num_experts":\(experts),"num_shared_experts":0,"num_dense_layers":1,
                     "route_norm":false,"route_scale":1.0,"score_func":"sigmoid",
                     "layer_types":["full_attention","full_attention"],"sliding_window":64,"mup_enabled":false}
                    """))
        }
    }

    /// Input number 16 is always 1. All experts read it the same way; only their output differs.
    private static func fill(_ block: Module & UnaryLayer, _ family: Family) {
        let router = concatenated([eye(experts), zeros([experts, hidden - experts])], axis: 1)
        let read = zeros([experts, 4, hidden])
        read[0..., 0, experts] = MLXArray(Float(1))
        let write = zeros([experts, hidden, 4])
        for expert in 0 ..< experts { write[expert, expert, 0] = MLXArray(Float(1)) }
        let (gate, bias, bank) =
            family == .afMoE
            ? ("router.gate.weight", "expert_bias", "experts")
            : ("gate.weight", "gate.e_score_correction_bias", "switch_mlp")
        block.update(
            parameters: ModuleParameters.unflattened([
                gate: router.asType(.bfloat16),
                bias: zeros([experts]),
                "\(bank).gate_proj.weight": read.asType(.bfloat16),
                "\(bank).up_proj.weight": read.asType(.bfloat16),
                "\(bank).down_proj.weight": write.asType(.bfloat16),
            ]))
    }

    /// Eight neighbouring bf16 logits from 4.03 to 4.25 all have the bf16 sigmoid 0.984375.
    @Test("the best experts are taken when their scores are nearly equal", arguments: Family.allCases)
    func nearlyEqualScores(_ family: Family) async throws {
        let (outputs, dtype) = try await MLXMetalTestLock.withLock {
            let block = try Self.makeBlock(family)
            Self.fill(block, family)
            var input = [Float]()
            for shift in 0 ..< 8 {
                var row = [Float](repeating: -4, count: Self.experts)
                for step in 0 ..< 8 { row[(step + shift) % 8] = 4.03125 + 0.03125 * Float(step) }
                input += row + [1] + [Float](repeating: 0, count: Self.hidden - Self.experts - 1)
            }
            let y = block(MLXArray(input, [1, 8, Self.hidden]).asType(.bfloat16))
            MLX.eval(y)
            let flat = y.asType(.float32).asArray(Float.self)
            return ((0 ..< 8).map { Array(flat[($0 * Self.hidden) ..< (($0 + 1) * Self.hidden)]) }, y.dtype)
        }
        // silu(1), what every expert computes, times a score of about 0.985.
        let value = 0.985 / (1 + exp(Float(-1)))
        for (shift, row) in outputs.enumerated() {
            let taken = row.indices.filter { row[$0] != 0 }
            #expect(Set(taken) == [(6 + shift) % 8, (7 + shift) % 8], "rotated by \(shift)")
            for expert in taken { #expect(abs(row[expert] - value) < 0.01) }
        }
        #expect(dtype == .bfloat16, "the layers after the router keep the model's type")
    }
}
