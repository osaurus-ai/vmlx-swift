import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// Apertus 1.5 reads pictures and sound as codes. The expected ones come from the reference's own classes
/// (transformers main, 2026-12-29: `modeling_apertus1p5.py`, `modeling_wavtokenizer.py`) with the same weights:
/// numbers from an integer formula, so that no file is needed. In each list the chosen entry leads the next best by
/// at least 0.0015, far more than the rounding differs between the two.
@Suite("Apertus 1.5 turns pictures and sound into the reference's codes", .serialized)
struct Apertus1p5MediaCodesTests {
    private static let vision = """
        {"codebook_size": 64, "embed_dim": 8, "latent_channels": 32, "base_channels": 32,
         "channel_multiplier": [1, 2, 2], "num_res_blocks": 1, "attn_resolutions": [16], "resolution": 64,
         "in_channels": 3}
        """
    private static let audio = #"{"codebook_size": 4096, "codebook_dim": 512}"#

    private static func decoded<T: Decodable>(_ json: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    /// Pseudo-random numbers in -0.5 ..< 0.5, the same in every language.
    private static func noise(_ range: Range<Int>) -> MLXArray {
        let i = MLXArray(range.lowerBound ..< range.upperBound)
        let a = i % 10007
        return ((a * a % 10007 * 17 + a * 7919 + floorDivide(i, 10007) * 4999) % 10007).asType(.float32) / 10007 - 0.5
    }

    private static func weights(of module: Module) -> [String: MLXArray] {
        var start = 0
        var weights: [String: MLXArray] = [:]
        for (name, value) in module.parameters().flattened().sorted(by: { $0.0 < $1.0 }) {
            let values = noise(start ..< start + value.size).reshaped(value.shape)
            start += value.size
            if value.ndim > 1 {
                weights[name] = values * sqrt(12 / Float(value.size / value.dim(0)))
            } else {
                weights[name] = name.contains("norm") && name.hasSuffix("weight") ? 1 + values : values * 0.2
            }
        }
        return weights
    }

    private static func inPyTorchOrder(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.mapValues { $0.ndim == 4 ? $0.transposed(0, 3, 1, 2) : $0 }
    }

    /// The checks stay outside the lock: an issue recorded under it loses the name of its test.
    private func compute<T: Sendable>(_ body: @escaping @Sendable () throws -> T) async throws -> T {
        try await MLXMetalTestLock.withLock {
            // Without it, an MLX error ends the whole test run.
            try withError { error in
                let result = try body()
                try error.check()
                return result
            }
        }
    }

    @Test("A picture gets the reference's codes, from a file in PyTorch's order and from one in MLX's")
    func pictureCodes() async throws {
        let codes = try await compute {
            let tokenizer = Apertus1p5VisionTokenizer(try Self.decoded(Self.vision))
            let weights = Self.weights(of: tokenizer)
            let picture = Self.noise(0 ..< 24 * 32 * 3).reshaped(1, 24, 32, 3) * 2
            return try [Self.inPyTorchOrder(weights), weights].map { file in
                try tokenizer.update(
                    parameters: ModuleParameters.unflattened(tokenizer.sanitize(weights: file)), verify: .all)
                return tokenizer.encode(picture).asArray(Int.self)
            }
        }
        let expected = [
            27, 8, 29, 16, 27, 31, 31, 37, 29, 16, 36, 44, 51, 51, 31, 35, 44, 59, 30, 16, 44, 26, 16, 34,
            51, 16, 29, 29, 16, 16, 49, 29, 51, 16, 4, 16, 13, 36, 51, 30, 27, 15, 16, 51, 13, 13, 16, 33,
        ]
        #expect(codes[0] == expected, "PyTorch's order")
        #expect(codes[1] == expected, "MLX's order")
    }

    @Test(
        "A clip gets the reference's codes, one for each 600 samples begun",
        arguments: [
            (100, [2821]), (1200, [1030, 1420]),
            (
                12345,
                [
                    2726, 2206, 2821, 3456, 2977, 3555, 1315, 2846, 1097, 384, 3456, 3134, 696, 178, 1590, 1573,
                    1573, 90, 2599, 1573, 2121,
                ]
            ),
        ])
    func clipCodes(samples: Int, expected: [Int]) async throws {
        let codes = try await compute {
            let tokenizer = Apertus1p5AudioTokenizer(try Self.decoded(Self.audio))
            try tokenizer.update(
                parameters: ModuleParameters.unflattened(Self.weights(of: tokenizer)), verify: .all)
            return tokenizer.encode(Self.noise(0 ..< samples)).asArray(Int.self)
        }
        #expect(codes == expected)
    }

    @Test("The two encoders stay in float32 when a bundle is loaded, the language model does not")
    func loadedPrecision() async throws {
        let kinds = try await compute {
            let configuration: Apertus1p5Configuration = try Self.decoded(
                """
                {"text_config": {"hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 1,
                                 "num_attention_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 64},
                 "vision_tokenizer_config": \(Self.vision), "audio_tokenizer_config": \(Self.audio),
                 "image_token_id": 1, "image_token_offset": 100, "audio_token_id": 2, "audio_token_offset": 200}
                """)
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent("apertus-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            try Data(#"{"model_type": "apertus1p5"}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
            try MLX.save(
                arrays: Dictionary(uniqueKeysWithValues: Apertus1p5(configuration).parameters().flattened()),
                url: directory.appendingPathComponent("model.safetensors"))
            let model = Apertus1p5(configuration)
            try loadWeights(modelDirectory: directory, model: model)
            return Dictionary(grouping: model.parameters().flattened()) { $0.0.split(separator: ".")[0] }
                .mapValues { Set($0.map { "\($0.1.dtype)" }) }
        }
        #expect(kinds["vision_tokenizer"] == ["float32"])
        #expect(kinds["audio_tokenizer"] == ["float32"])
        #expect(kinds["language_model"] == ["bfloat16"])
    }

    @Test(
        "A picture is resized as in the reference",
        arguments: [
            ((600, 800), (608, 800)), ((480, 640), (480, 640)), ((1080, 1920), (1040, 1856)),
            ((3024, 4032), (1200, 1616)), ((2000, 1500), (1616, 1200)), ((1170, 2532), (944, 2048)),
            ((90, 400), (96, 400)), ((100, 100), (128, 128)),
        ])
    func pictureSize(side: (Int, Int), expected: (Int, Int)) throws {
        let config: Apertus1p5ProcessorConfiguration = try Self.decoded("{}")
        let size = try Apertus1p5Processor.smartResize(
            height: side.0, width: side.1, factor: config.spatialFactor, minPixels: config.minPixels,
            maxPixels: config.maxPixels)
        #expect(size.height == expected.0 && size.width == expected.1, "\(size)")
    }

    @Test("The size limits are read where processor_config.json has them")
    func sizeLimits() throws {
        func limits(_ json: String) throws -> [Int] {
            let config: Apertus1p5ProcessorConfiguration = try Self.decoded(json)
            return [config.minPixels, config.maxPixels, config.spatialFactor]
        }
        #expect(
            try limits(#"{"image_processor": {"size": {"min_pixels": 1024, "max_pixels": 4096}, "spatial_factor": 8}}"#)
                == [1024, 4096, 8])
        #expect(
            try limits(#"{"min_pixels": 256, "max_pixels": 1048576, "spatial_factor": 16}"#) == [256, 1_048_576, 16])
    }
}
