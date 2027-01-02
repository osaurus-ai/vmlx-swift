import Foundation
import MLX
import MLXLLM
@testable import MLXLMCommon
import MLXNN
import Testing

/// A conversion of an incomplete download is a valid bundle, but whole layers are missing. Those would keep the random
/// values that the model was created with.
@Suite("Loading a bundle with missing layers", .serialized)
struct MissingLayerLoadTests {
    private static func llama() throws -> LlamaModel {
        let config = """
            {"model_type": "llama", "hidden_size": 32, "num_hidden_layers": 4, "intermediate_size": 64,
             "num_attention_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 64, "num_key_value_heads": 2}
            """
        return LlamaModel(try JSONDecoder().decode(LlamaConfiguration.self, from: Data(config.utf8)))
    }

    /// The error of loading a bundle whose weights lack the given layers, or nil if it loads.
    private func loadError(without layers: Set<Int>) async throws -> String? {
        try await MLXMetalTestLock.withLock {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent("missing-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            try Data(#"{"model_type": "llama"}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
            let weights = try Self.llama().parameters().flattened().filter { key, _ in
                !layers.contains { key.hasPrefix("model.layers.\($0).") }
            }
            try MLX.save(
                arrays: Dictionary(uniqueKeysWithValues: weights),
                url: directory.appendingPathComponent("model.safetensors"))
            do {
                try loadWeights(modelDirectory: directory, model: try Self.llama())
                return nil
            } catch { return error.localizedDescription }
        }
    }

    @Test func aCompleteBundleLoads() async throws {
        #expect(try await loadError(without: []) == nil)
    }

    @Test func missingLayersAreNamed() async throws {
        let message = try await loadError(without: [1, 2])
        #expect(message?.contains("model.layers.1, model.layers.2") == true, "\(message ?? "loaded")")
    }

    @Test func onlyAGapInAListCounts() {
        let model = (0 ..< 4).flatMap { ["model.layers.\($0).norm.weight", "model.layers.\($0).mlp.up.weight"] }
            + (0 ..< 3).map { "vision.layers.\($0).norm.weight" } + ["model.norm.weight"]
        func missing(_ gone: String...) -> [String] {
            layersMissing(from: model.filter { key in !gone.contains { key.hasPrefix($0) } }, in: model)
        }
        #expect(missing() == [])
        #expect(missing("model.layers.0.", "model.layers.2.") == ["model.layers.0", "model.layers.2"])
        // A single weight may be absent for good reasons, such as the biases of a quantization without them.
        #expect(missing("model.layers.1.norm") == [])
        // Bundles leave out layers that the model does not use: the last one of a vision tower, or a whole part.
        #expect(missing("vision.layers.2.") == [])
        #expect(missing("vision.") == [])
    }
}
