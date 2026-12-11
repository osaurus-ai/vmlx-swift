import Foundation
import MLX
import MLXNN
import Testing
@testable import MLXLMCommon
@testable import MLXVLM

/// Native MTP's output law: a verify forward of 2...8 rows reproduces, row for row and bit for bit, the logits that
/// one-token decode steps compute. Without row-exact routes MLX runs a multi-row verify through other kernels
/// (gemm or qmm for gemv or qmv, full attention for the vector kernel), whose bfloat16 rounding differs, and greedy
/// speculative decoding parts from plain decoding at near-ties. On the GPU, in bfloat16, dense and 8-bit affine
/// (the 2B checkpoint's language model). The text model has the 500M checkpoint's dimensions (two layers, seeded
/// random weights): at the fixtures' toy sizes MLX happens to run the same kernels for one row and for several, so
/// a test there passes without any row-exact route.
@Suite("Granite Docling v2 row-exact native-MTP verify", .serialized)
struct GraniteDoclingRowExactVerifyTests {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("VMLXLinuxTests/Fixtures/GraniteDocling")

    static func model(quantized: Bool) throws -> GraniteDocling {
        var json = try JSONSerialization.jsonObject(
            with: Data(contentsOf: fixtures.appendingPathComponent("config.json"))) as! [String: Any]
        var text = json["text_config"] as! [String: Any]
        for (key, value) in [
            "hidden_size": 1024, "intermediate_size": 2048, "num_hidden_layers": 2,
            "num_attention_heads": 16, "num_key_value_heads": 4, "vocab_size": 133_800,
        ] {
            text[key] = value
        }
        json["text_config"] = text
        var vision = json["vision_config"] as! [String: Any]
        vision["out_hidden_size"] = 1024
        json["vision_config"] = vision
        let config = try JSONDecoder().decode(
            GraniteDoclingConfiguration.self, from: JSONSerialization.data(withJSONObject: json))
        MLXRandom.seed(1)
        let model = GraniteDocling(config)
        let bf16 = model.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }
        try model.update(parameters: ModuleParameters.unflattened(bf16), verify: .all)
        if quantized {
            // The 2B checkpoint's layout: the language model, its embedding included, in 8-bit affine groups of 64.
            quantize(model: model.languageModel, groupSize: 64, bits: 8)
        }
        eval(model)
        return model
    }

    /// Logits of `tokens` fed one at a time after `prompt`, and the same tokens as one verify forward.
    static func decodeAndVerify(_ model: GraniteDocling, prompt: [Int32], tokens: [Int32])
        -> (decoded: [MLXArray], verified: MLXArray)
    {
        let decodeCache = model.newCache(parameters: nil)
        _ = model.nativeBackboneForward(MLXArray(prompt).reshaped(1, -1), cache: decodeCache)
        let decoded = tokens.map { token in
            model.nativeBackboneForward(MLXArray([token]).reshaped(1, 1), cache: decodeCache).logits[0, 0]
        }
        let verifyCache = model.newCache(parameters: nil)
        _ = model.nativeBackboneForward(MLXArray(prompt).reshaped(1, -1), cache: verifyCache)
        let verified = model.nativeBackboneMTPVerifyForward(
            MLXArray(tokens).reshaped(1, -1), cache: verifyCache
        ).logits[0]
        eval(decoded, verified)
        return (decoded, verified)
    }

    /// (quantized, prompt length): a page's prompt is thousands of tokens, where a decode step's attention runs
    /// MLX's two-pass vector kernel over the long key range.
    @Test("Every verify row equals its decode step bit for bit, for 2 to 8 rows",
          arguments: [(false, 13), (true, 13), (false, 2500), (true, 2500)])
    func verifyRowsAreDecodeSteps(quantized: Bool, promptLength: Int) throws {
        let model = try Self.model(quantized: quantized)
        let prompt = (0 ..< promptLength).map { Int32(($0 * 7919 + 17) % 133_000) }
        let continuation: [Int32] = [11, 23, 47, 95, 191, 131, 7, 63]
        for rows in 2 ... 8 {
            let (decoded, verified) = Self.decodeAndVerify(
                model, prompt: prompt, tokens: Array(continuation.prefix(rows)))
            #expect(verified.dim(0) == rows)
            for row in 0 ..< rows {
                let equal = (decoded[row] .== verified[row]).all().item(Bool.self)
                let worst = abs(decoded[row].asType(.float32) - verified[row].asType(.float32)).max().item(Float.self)
                #expect(equal, "quantized \(quantized), prompt \(promptLength), \(rows) rows: row \(row) differs by up to \(worst)")
            }
            if !quantized {
                // Dense weights stream once for all rows (RowExactDenseGEMV), not once per row: the kernel was
                // admitted for the projections and for the tied-embedding logits. A refused shape would still be
                // exact through the one-row calls, so exactness alone cannot show this.
                for (k, n) in [(1024, 1024), (1024, 256), (1024, 2048), (2048, 1024), (1024, 133_800)] {
                    #expect(RowExactDenseGEMV.verdict(dtype: .bfloat16, k: k, n: n, rows: rows) == true,
                            "K \(k) N \(n), \(rows) rows")
                }
            }
        }
    }

    /// MLX launches a custom Metal kernel only on the GPU: anywhere else, Linux included, the launch is a fatal error.
    /// There a verify takes the one-row calls, which are its decode steps by construction, dense and affine alike.
    @Test("On the CPU, every verify row equals its decode step through the one-row calls", arguments: [false, true])
    func verifyRowsOnTheCPU(quantized: Bool) throws {
        try Device.withDefaultDevice(.cpu) {
            let model = try Self.model(quantized: quantized)
            let prompt = (0 ..< 13).map { Int32(($0 * 7919 + 17) % 133_000) }
            let continuation: [Int32] = [11, 23, 47, 95]
            let (decoded, verified) = Self.decodeAndVerify(model, prompt: prompt, tokens: continuation)
            #expect(verified.dim(0) == continuation.count)
            for row in 0 ..< continuation.count {
                #expect((decoded[row] .== verified[row]).all().item(Bool.self), "quantized \(quantized): row \(row)")
            }
        }
    }
}
