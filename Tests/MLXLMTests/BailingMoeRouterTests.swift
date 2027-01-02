import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM

/// The router of Ling 1.5 and 2.0 (`bailing_moe`) against the rules of the models' own code: the correction bias
/// decides which experts are taken, and their weights are the scores without it. All logits are hand-made: the router's
/// matrix is the identity, so the input holds one logit per expert.
@Suite("Ling (bailing_moe) router", .serialized)
struct BailingMoeRouterTests {

    private static let required = """
        "model_type":"bailing_moe","hidden_size":16,"intermediate_size":32,"max_position_embeddings":2048,
        "moe_intermediate_size":8,"num_experts":16,"num_shared_experts":1,"norm_topk_prob":false,
        "num_attention_heads":2,"num_experts_per_tok":2,"num_hidden_layers":2,"num_key_value_heads":1,
        "rms_norm_eps":1e-6,"rope_theta":10000.0,"vocab_size":64,"first_k_dense_replace":1
        """

    /// Every optional field is spelled out, so that these cases do not depend on the defaults.
    private static func configuration(
        score: String = "sigmoid", groups: Int = 2, keep: Int = 1, scale: Float = 1
    ) throws -> BailingMoeConfiguration {
        try decode(
            """
            {\(required),"use_bias":false,"use_qkv_bias":false,"use_qk_norm":true,"tie_word_embeddings":false,
             "partial_rotary_factor":0.5,"moe_router_enable_expert_bias":true,"routed_scaling_factor":\(scale),
             "score_function":"\(score)","n_group":\(groups),"topk_group":\(keep)}
            """)
    }

    private static func decode(_ json: String) throws -> BailingMoeConfiguration {
        try JSONDecoder.json5().decode(BailingMoeConfiguration.self, from: Data(json.utf8))
    }

    private static func route(
        _ configuration: BailingMoeConfiguration, _ logits: [[Float]], bias: [Float]? = nil,
        dtype: DType = .float32
    ) async throws -> (weights: [[Int: Float]], dtype: DType) {
        try await MLXMetalTestLock.withLock {
            try withError {
                let gate = BailingMoeGate(configuration)
                gate.update(
                    parameters: ModuleParameters.unflattened([
                        "gate_proj.weight": eye(16, dtype: dtype),
                        "expert_bias": MLXArray(bias ?? [Float](repeating: 0, count: 16)),
                    ]))
                let x = MLXArray(logits.flatMap { $0 }, [1, logits.count, 16]).asType(dtype)
                let (indices, scores) = gate.groupSelect(x)
                MLX.eval(indices, scores)
                let experts = indices.asType(.int32).asArray(Int32.self).map(Int.init)
                let values = scores.asType(.float32).asArray(Float.self)
                let k = configuration.numExpertsPerToken
                return (
                    logits.indices.map { row in
                        Dictionary(
                            uniqueKeysWithValues: (row * k ..< (row + 1) * k).map { (experts[$0], values[$0]) })
                    }, scores.dtype
                )
            }
        }
    }

    private static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

    /// Group 0 holds the experts 0 to 7, group 1 the experts 8 to 15.
    private static func logits(_ values: [Int: Float], others: Float = -4) -> [Float] {
        (0 ..< 16).map { values[$0] ?? others }
    }

    @Test("the bias decides which experts are taken and does not enter their weights")
    func biasOnlyChooses() async throws {
        var bias = [Float](repeating: 0, count: 16)
        bias[9] = 2
        bias[12] = 1.5
        let row = Self.logits([0: 3, 1: 2, 9: -1, 12: 0.5])
        let (weights, _) = try await Self.route(Self.configuration(), [row], bias: bias)
        #expect(Set(weights[0].keys) == [9, 12])
        #expect(abs((weights[0][9] ?? 0) - Self.sigmoid(-1)) < 1e-6)
        #expect(abs((weights[0][12] ?? 0) - Self.sigmoid(0.5)) < 1e-6)
    }

    @Test("an expert of a dropped group stays out when the kept scores are negative")
    func droppedGroupsStayOut() async throws {
        var bias = [Float](repeating: -1, count: 16)
        bias[3] = -0.9
        let row = Self.logits([2: 2, 3: 1, 10: 0])
        let (weights, _) = try await Self.route(Self.configuration(), [row], bias: bias)
        #expect(Set(weights[0].keys) == [2, 3])
    }

    @Test("score_function softmax gives softmax weights")
    func softmaxScores() async throws {
        let row = Self.logits([5: 2, 11: 1], others: 0)
        let (weights, _) = try await Self.route(
            Self.configuration(score: "softmax", groups: 1, keep: 1, scale: 2.5), [row])
        let sum = exp(Float(2)) + exp(Float(1)) + 14
        #expect(Set(weights[0].keys) == [5, 11])
        #expect(abs((weights[0][5] ?? 0) - 2.5 * exp(2) / sum) < 1e-5)
        #expect(abs((weights[0][11] ?? 0) - 2.5 * exp(1) / sum) < 1e-5)
    }

    /// Eight neighbouring bf16 logits above 4 have the same sigmoid in bf16.
    @Test("the best experts win in bf16 when the scores are nearly equal")
    func nearlyEqualScores() async throws {
        let rows = (0 ..< 8).map { shift in
            Self.logits(
                Dictionary(uniqueKeysWithValues: (0 ..< 8).map { (($0 + shift) % 8, 4.03125 + 0.03125 * Float($0)) }))
        }
        let (weights, dtype) = try await Self.route(Self.configuration(), rows, dtype: .bfloat16)
        for (shift, row) in weights.enumerated() {
            #expect(Set(row.keys) == [(6 + shift) % 8, (7 + shift) % 8], "rotated by \(shift)")
        }
        #expect(dtype == .bfloat16)
    }

    /// Ling-lite-1.5 names no groups, no score function, no bias and no rotary factor.
    @Test("a config without the optional fields loads and runs with one group and softmax")
    func olderConfiguration() async throws {
        let configuration = try Self.decode(
            "{\(Self.required),\"rope_scaling\":null,\"use_bias\":false,\"use_qkv_bias\":false,\"tie_word_embeddings\":false}")
        #expect(configuration.scoreFunction == "softmax")
        #expect(configuration.nGroup == 1)
        #expect(configuration.partialRotaryFactor == 1)
        let row = Self.logits([5: 2, 11: 1], others: 0)
        let (weights, _) = try await Self.route(configuration, [row])
        #expect(Set(weights[0].keys) == [5, 11])
        #expect(abs((weights[0][5] ?? 0) - exp(2) / (exp(2) + exp(1) + 14)) < 1e-5)
        let logits = try await MLXMetalTestLock.withLock {
            try withError {
                let output = BailingMoeModel(configuration)(MLXArray([1, 2, 3], [1, 3]), cache: nil)
                MLX.eval(output)
                return (output.shape, output.asArray(Float.self))
            }
        }
        #expect(logits.0 == [1, 3, 64])
        #expect(logits.1.allSatisfy { $0.isFinite })
    }
}
