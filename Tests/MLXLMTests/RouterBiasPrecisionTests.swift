import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXVLM

/// A mixture of experts adds a correction bias to the scores before it takes the best experts. Trained values can lie
/// far from zero and close together: 35 to 55 in Nemotron 3.5, where a layer's values span about 0.1. bf16 has steps of
/// 0.25 there, so the loader's conversion to bf16 made most of them equal. transformers keeps them in float32, too.
@Suite("Router correction bias through the production loader", .serialized)
struct RouterBiasPrecisionTests {
    enum Family: String, CaseIterable, Sendable {
        case nemotronH = "nemotron_h"
        case glm4MoE = "glm4_moe"
        case deepseekV3 = "deepseek_v3"
        case deepseekV4 = "deepseek_v4"
        case hy3 = "hy_v3"
        case glm5Next = "glm5_next"
    }

    /// Experts 3 and 7 have the largest bias. In bf16 all eight values are 40.
    static let bias: [Float] = [40.00, 40.03, 40.01, 40.07, 40.02, 40.05, 40.04, 40.06]
    static let best: Set<Int32> = [3, 7]

    private static func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder.json5().decode(type, from: Data(json.utf8))
    }

    static func makeModel(_ family: Family) throws -> any LanguageModel {
        switch family {
        case .nemotronH:
            return NemotronHModel(
                NemotronHConfiguration(
                    vocabSize: 100, hiddenSize: 64, numHiddenLayers: 3, numAttentionHeads: 4,
                    numKeyValueHeads: 2, mambaNumHeads: 4, mambaHeadDim: 16, ssmStateSize: 16,
                    convKernel: 4, nGroups: 2, intermediateSize: 128, moeIntermediateSize: 64,
                    moeSharedExpertIntermediateSize: 64, nRoutedExperts: 8, numExpertsPerTok: 2,
                    hybridOverridePattern: "ME*", layerNormEpsilon: 1e-5, nGroup: 1, topkGroup: 1))
        case .glm4MoE:
            return GLM4MoEModel(
                try decode(
                    GLM4MoEConfiguration.self,
                    """
                    {"model_type":"glm4_moe","vocab_size":100,"hidden_size":64,"intermediate_size":128,
                     "max_position_embeddings":2048,"moe_intermediate_size":32,"norm_topk_prob":true,
                     "num_attention_heads":4,"n_group":1,"head_dim":16,"topk_group":1,"n_shared_experts":1,
                     "n_routed_experts":8,"routed_scaling_factor":1.0,"num_experts_per_tok":2,
                     "first_k_dense_replace":1,"num_hidden_layers":3,"num_key_value_heads":2,
                     "rms_norm_eps":1e-5,"rope_theta":10000.0,"use_qk_norm":true,
                     "tie_word_embeddings":false,"attention_bias":false,"partial_rotary_factor":0.5}
                    """))
        case .deepseekV3:
            return DeepseekV3Model(
                try decode(
                    DeepseekV3Configuration.self,
                    """
                    {"model_type":"deepseek_v3","hidden_size":64,"num_hidden_layers":3,
                     "intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,
                     "rms_norm_eps":1e-6,"vocab_size":100,"max_position_embeddings":2048,
                     "rope_theta":10000.0,"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":8,
                     "qk_rope_head_dim":8,"v_head_dim":8,"moe_intermediate_size":32,
                     "first_k_dense_replace":1,"moe_layer_freq":1,"n_routed_experts":8,
                     "num_experts_per_tok":2,"norm_topk_prob":true,"attention_bias":false,
                     "topk_group":1,"n_group":1,"routed_scaling_factor":1.0}
                    """))
        case .deepseekV4:
            var config = DeepseekV4Configuration()
            config.vocabSize = 128
            config.hiddenSize = 64
            config.numHiddenLayers = 4
            config.numAttentionHeads = 2
            config.headDim = 64
            config.qkRopeHeadDim = 16
            config.qLoraRank = 64
            config.oLoraRank = 64
            config.oGroups = 2
            config.slidingWindow = 8
            config.hcMult = 2
            config.hcSinkhornIters = 4
            config.moeIntermediateSize = 64
            config.rmsNormEps = 1e-6
            config.nRoutedExperts = 8
            config.numExpertsPerTok = 2
            config.compressRatios = [0, 0, 0, 0]
            return DeepseekV4Model(config)
        case .hy3:
            return Hy3Model(
                try decode(
                    Hy3Configuration.self,
                    """
                    {"model_type":"hy_v3","architectures":["HYV3ForCausalLM"],"hidden_size":64,
                     "num_hidden_layers":3,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
                     "intermediate_size":128,"moe_intermediate_size":32,"expert_hidden_dim":32,
                     "first_k_dense_replace":1,"num_experts":8,"num_experts_per_tok":2,
                     "num_shared_experts":1,"qk_norm":true,"rms_norm_eps":1e-5,
                     "rope_parameters":{"rope_theta":11158840.0,"rope_type":"default"},
                     "max_position_embeddings":2048,"route_norm":true,"router_scaling_factor":1.0,
                     "moe_router_enable_expert_bias":true,"moe_router_use_sigmoid":true,
                     "tie_word_embeddings":false,"vocab_size":100}
                    """))
        case .glm5Next:
            return try Glm5Next(
                try decode(Glm5NextConfiguration.self, Glm5NextConstructionTests.tinyJSON),
                requesting: [.text])
        }
    }

    static func isRouterBias(_ key: String) -> Bool {
        key.hasSuffix(".e_score_correction_bias") || key.hasSuffix(".mlp.gate.bias")
    }

    /// DeepSeek V4 checkpoints use short names and store every expert on its own. The constants that the modules keep
    /// as arrays are not in the checkpoint.
    static func deepseekV4CheckpointNames(_ tensors: [String: MLXArray]) -> [String: MLXArray] {
        let names = [
            ("model.embed_tokens.", "embed."), ("lm_head.", "head."), ("model.norm.", "norm."),
            ("model.hc_head.", ""), ("model.layers.", "layers."), (".input_layernorm.", ".attn_norm."),
            (".post_attention_layernorm.", ".ffn_norm."), (".attn_hc.", ".hc_attn_"), (".ffn_hc.", ".hc_ffn_"),
            (".self_attn.", ".attn."), (".mlp.", ".ffn."), (".gate_proj.", ".w1."), (".down_proj.", ".w2."),
            (".up_proj.", ".w3."),
        ]
        let constants = [".hcHeadRMSOnes", ".scalingFactorArray", ".invFreq"]
        var renamed = [String: MLXArray]()
        for (key, value) in tensors where !constants.contains(where: key.hasSuffix) {
            let name = names.reduce(key) { $0.replacingOccurrences(of: $1.0, with: $1.1) }
            if name.contains(".switch_mlp.") {
                for expert in 0 ..< value.dim(0) {
                    renamed[name.replacingOccurrences(of: ".switch_mlp.", with: ".experts.\(expert).")] = value[expert]
                }
            } else {
                renamed[name] = value
            }
        }
        return renamed
    }

    /// Writes a small F16 bundle with a float32 router bias, as the converters do, and loads it.
    static func load(_ family: Family) throws -> any LanguageModel {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("router-bias-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        var tensors = [String: MLXArray]()
        for (key, value) in try makeModel(family).parameters().flattened() {
            if isRouterBias(key) {
                tensors[key] = MLXArray(bias)
            } else if key.hasSuffix(".gate.weight") {
                // Every expert gets the same score, so the bias alone decides.
                tensors[key] = MLXArray.zeros(value.shape, dtype: .float16)
            } else {
                tensors[key] = value.dtype.isFloatingPoint ? value.asType(.float16) : value
            }
        }
        if family == .deepseekV4 { tensors = deepseekV4CheckpointNames(tensors) }
        try MLX.save(arrays: tensors, url: directory.appendingPathComponent("model.safetensors"))
        try Data("{\"model_type\":\"\(family.rawValue)\"}".utf8)
            .write(to: directory.appendingPathComponent("config.json"))

        let model = try makeModel(family)
        try loadWeights(modelDirectory: directory, model: model)
        return model
    }

    @Test("The bias keeps the values of the checkpoint", arguments: Family.allCases)
    func biasKeepsItsValues(family: Family) throws {
        try MLXMetalTestLock.withLock {
            let parameters = try Self.load(family).parameters().flattened()
            let biases = parameters.filter { Self.isRouterBias($0.0) }
            #expect(!biases.isEmpty)
            for (key, value) in biases {
                #expect(value.dtype == .float32, "\(key)")
                #expect(value.asType(.float32).asArray(Float.self) == Self.bias, "\(key)")
            }
            // The other weights did go through the conversion.
            let weights = parameters.filter { $0.0.hasSuffix("_proj.weight") }
            #expect(!weights.isEmpty)
            #expect(weights.allSatisfy { $0.1.dtype == .bfloat16 })
        }
    }

    @Test("The router takes the experts that the bias prefers")
    func routerFollowsTheBias() throws {
        try MLXMetalTestLock.withLock {
            let model = try Self.load(.nemotronH)
            let gate = try #require(
                model.namedModules().compactMap { $0.1 as? NemotronHMoEGate }.first)
            // One token takes the decode kernel, 20 tokens the path of a prompt.
            for tokens in [1, 20] {
                let (experts, _) = gate(MLXArray.ones([1, tokens, 64], dtype: .bfloat16))
                let chosen = experts.asType(.int32).asArray(Int32.self)
                for token in 0 ..< tokens {
                    #expect(Set(chosen[(2 * token) ..< (2 * token + 2)]) == Self.best, "\(tokens)")
                }
            }
        }
    }

    /// The bias only takes part in the choice. It must not turn the layers behind the router to float32.
    @Test("Logits and chat memory keep their type", arguments: Family.allCases)
    func layersKeepTheirType(family: Family) throws {
        try MLXMetalTestLock.withLock {
            let model = try Self.load(family)
            func types() -> [DType] {
                let cache = model.newCache(parameters: nil)
                let logits = model(MLXArray([Int32(1), 2, 3, 4, 5]).reshaped(1, 5), cache: cache)
                let arrays = [logits] + cache.flatMap { $0.state }
                MLX.eval(arrays)
                return arrays.map { $0.dtype }
            }
            let loaded = types()
            let rounded = model.parameters().flattened().filter { Self.isRouterBias($0.0) }
                .map { ($0.0, $0.1.asType(.bfloat16)) }
            try model.update(parameters: ModuleParameters.unflattened(rounded), verify: [])
            #expect(loaded == types())
        }
    }
}
