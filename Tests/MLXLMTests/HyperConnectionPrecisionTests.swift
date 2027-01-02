import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXRandom
import Testing

@testable import MLXLLM
@testable import MLXVLM

/// Hyper-connections mix four copies of the hidden state in every layer. Their weights come from a small projection
/// (`fn`), three scales and a bias. Checkpoints store these in float32, transformers keeps them there, and the modules
/// compute with them in float32. The loader's conversion to bf16 must leave them alone.
@Suite("Hyper-connection parameters through the production loader", .serialized)
struct HyperConnectionPrecisionTests {
    enum Family: String, CaseIterable, Sendable {
        case deepseekV4 = "deepseek_v4"
        case glm5Next = "glm5_next"

        /// The parameters that the family's checkpoints store in float32. GLM-5.3 stores the projection in bf16.
        var float32Names: [String] {
            switch self {
            case .deepseekV4:
                return [
                    "_hc.fn", "_hc.base", "_hc.scale", ".hc_head.hc_head_fn", ".hc_head.hc_head_base",
                    ".hc_head.hc_head_scale",
                ]
            case .glm5Next: return ["_hc.base", "_hc.scale"]
            }
        }

        func storesInFloat32(_ key: String) -> Bool { float32Names.contains(where: key.hasSuffix) }
    }

    static func makeModel(_ family: Family) throws -> any LanguageModel {
        switch family {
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
            config.hcMult = 4
            config.hcSinkhornIters = 4
            config.moeIntermediateSize = 64
            config.rmsNormEps = 1e-6
            config.nRoutedExperts = 8
            config.numExpertsPerTok = 2
            config.compressRatios = [0, 0, 0, 0]
            return DeepseekV4Model(config)
        case .glm5Next:
            return try Glm5Next(
                try JSONDecoder().decode(
                    Glm5NextConfiguration.self, from: Data(Glm5NextConstructionTests.tinyJSON.utf8)),
                requesting: [.text])
        }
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

    /// Writes a small F16 bundle with float32 hyper-connections, as the converters do, and loads it. Returns the
    /// model and the float32 values of the checkpoint under the model's names.
    static func load(_ family: Family) throws -> (model: any LanguageModel, stored: [String: MLXArray]) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("hyper-connections-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        var tensors = [String: MLXArray]()
        var stored = [String: MLXArray]()
        for (index, entry) in try makeModel(family).parameters().flattened().enumerated() {
            let (key, value) = entry
            if family.storesInFloat32(key) {
                // Trained biases reach from -30 to 13.
                let values = MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(index))) * 3
                values.eval()
                tensors[key] = values
                stored[key] = values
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
        return (model, stored)
    }

    @Test("The parameters keep the values of the checkpoint", arguments: Family.allCases)
    func parametersKeepTheirValues(family: Family) throws {
        try MLXMetalTestLock.withLock {
            let (model, stored) = try Self.load(family)
            let parameters = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            for name in family.float32Names {
                #expect(stored.keys.contains { $0.hasSuffix(name) }, "\(name)")
            }
            for (key, expected) in stored.sorted(by: { $0.key < $1.key }) {
                let value = try #require(parameters[key], "\(key)")
                let same = value.asType(.float32).asArray(Float.self) == expected.asArray(Float.self)
                #expect(value.dtype == .float32, "\(key)")
                #expect(same, "\(key)")
            }
            // The other weights did go through the conversion.
            let weights = parameters.filter { $0.key.hasSuffix("_proj.weight") }
            #expect(!weights.isEmpty)
            #expect(weights.allSatisfy { $0.value.dtype == .bfloat16 })
        }
    }

    /// The mixing runs in float32 and returns the type of the hidden state. The layers behind it must stay in bf16.
    @Test("Logits and chat memory keep their type", arguments: Family.allCases)
    func layersKeepTheirType(family: Family) throws {
        try MLXMetalTestLock.withLock {
            let (model, stored) = try Self.load(family)
            func types(_ tokens: [Int32]) -> [DType] {
                let cache = model.newCache(parameters: nil)
                // A prompt and one further token: the two take different paths through the hyper-connections.
                let prompt = model(MLXArray(tokens).reshaped(1, tokens.count), cache: cache)
                let next = model(MLXArray([Int32(6)]).reshaped(1, 1), cache: cache)
                let arrays = [prompt, next] + cache.flatMap { $0.state }
                MLX.eval(arrays)
                return arrays.map { $0.dtype }
            }
            let short: [Int32] = [1, 2, 3, 4, 5]
            let long = (0 ..< 40).map { Int32($0) }
            let loaded = [types(short), types(long)]
            let rounded = stored.map { ($0.key, $0.value.asType(.bfloat16)) }
            try model.update(parameters: ModuleParameters.unflattened(rounded), verify: [])
            #expect(loaded == [types(short), types(long)])
        }
    }
}
