import Foundation
import MLX
import MLXHuggingFace
import MLXNN
import Testing
@preconcurrency import VMLXTokenizers
@testable import MLXLMCommon
@testable import MLXVLM

/// Granite Docling v2 on a released MLX bundle against mlx-vlm 0.8.2 on the GPU, or against transformers'
/// PyTorch implementation (`generate_torch_fixtures.py`, float32 only).
///
/// `GRANITE_DOCLING_BUNDLE`: the bundle directory. `GRANITE_DOCLING_REF`: that bundle's fixture
/// directory from `scripts/granite_docling_fixtures/generate_bundle_fixtures.py --vision-act tanh32`,
/// one `<page>-<route>.json` and `.safetensors` per case; each JSON names its page image.
/// Skipped unless both are set.
///
/// With `GRANITE_DOCLING_FP32=1` (fixtures from `--float32`) both sides run in float32, where equal
/// implementations agree to rounding: the vision outputs and logits within 1e-3 of the reference's largest
/// value, and every greedy token equal. In bfloat16 the reference disagrees with itself across devices by
/// more than that (mlx-vlm CPU vs GPU: up to 38% of the largest encoder value, 2% on average; greedy decoding
/// parts at near-ties), so there the test bounds the average error and reports how far greedy decoding agrees.
@Suite("Granite Docling v2 released bundle", .serialized)
struct GraniteDoclingBundleTests {

    struct Case {
        let name: String
        let meta: [String: Any]
        let tensors: [String: MLXArray]

        func tensor(_ key: String) throws -> MLXArray { try #require(tensors[key]) }
    }

    static func cases(_ directory: String) throws -> [Case] {
        try FileManager.default.contentsOfDirectory(atPath: directory)
            .filter { $0.hasSuffix(".json") }.sorted()
            .map { file in
                let base = URL(fileURLWithPath: directory).appendingPathComponent(file)
                    .deletingPathExtension()
                let meta = try JSONSerialization.jsonObject(
                    with: Data(contentsOf: base.appendingPathExtension("json"))) as! [String: Any]
                let tensors = try MLX.loadArrays(url: base.appendingPathExtension("safetensors"))
                return Case(name: base.lastPathComponent, meta: meta, tensors: tensors)
            }
    }

    /// The largest difference relative to the reference's largest magnitude, and the mean difference
    /// relative to its mean magnitude.
    static func relative(_ actual: MLXArray, _ expected: MLXArray) -> (max: Float, mean: Float) {
        let diff = abs(actual.asType(.float32) - expected.asType(.float32))
        let ref = abs(expected.asType(.float32))
        return (
            diff.max().item(Float.self) / max(ref.max().item(Float.self), 1e-6),
            diff.mean().item(Float.self) / max(ref.mean().item(Float.self), 1e-12)
        )
    }

    @Test("Processor, router, vision, logits and greedy tokens match mlx-vlm")
    func bundleMatchesReference() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let bundle = env["GRANITE_DOCLING_BUNDLE"], let refDir = env["GRANITE_DOCLING_REF"]
        else { return }
        let context = try await VLMModelFactory.shared.load(
            from: URL(fileURLWithPath: bundle), using: #huggingFaceTokenizerLoader())
        let model = try #require(context.model as? GraniteDocling)
        let fp32 = env["GRANITE_DOCLING_FP32"] == "1"
        if fp32 {
            let upcast = model.parameters().flattened().map { key, value in
                (key, value.dtype == .bfloat16 || value.dtype == .float16 ? value.asType(.float32) : value)
            }
            try model.update(parameters: ModuleParameters.unflattened(upcast), verify: .none)
            eval(model)
        }
        let cases = try Self.cases(refDir)
        #expect(!cases.isEmpty)

        for c in cases {
            let fine = c.meta["route"] as? String == "fine"
            let page = URL(fileURLWithPath: try #require(c.meta["page"] as? String))

            // Processor: token ids exactly, pixels to float rounding.
            let input = UserInput(
                chat: [.user("<doclang>", images: [.url(page)])], additionalContext: ["fine_route": fine])
            let prepared = try await context.processor.prepare(input: input)
            let ids = prepared.text.tokens.reshaped(-1).asArray(Int32.self)
            let refIds = try c.tensor("input_ids").reshaped(-1).asArray(Int32.self)
            #expect(ids == refIds, "\(c.name): \(ids.count) ids vs \(refIds.count)")
            let pixels = try #require(prepared.image?.pixels)
            let refPixels = try c.tensor("pixel_values").transposed(0, 2, 3, 1)
            #expect(pixels.shape == refPixels.shape, "\(c.name)")
            let pixelDiff = abs(pixels - refPixels).max().item(Float.self)
            #expect(pixelDiff <= 1e-6, "\(c.name): pixels differ by up to \(pixelDiff)")

            // Router (500M): the same decision for the page.
            if let routerFine = c.meta["router_fine"] as? Bool {
                let decision = try model.predictFineRoute(tiles: pixels, tilesPerPage: [pixels.dim(0)])
                #expect(decision == [routerFine], "\(c.name): router")
            }

            // Vision on the same pixels.
            let (hidden, taps) = model.encode(tiles: pixels)
            let (features, deepstack) = try model.imageFeatures(hidden: hidden, taps: taps, fine: fine)
            let errors = [
                ("encoded", Self.relative(hidden, try c.tensor("encoded"))),
                ("features", Self.relative(features, try c.tensor("image_features"))),
                ("deepstack", Self.relative(deepstack, try c.tensor("deepstack"))),
            ]
            print("[GraniteDocling] \(c.name): " + errors.map { "\($0.0) max \($0.1.max) mean \($0.1.mean)" }
                .joined(separator: ", "))
            for (name, error) in errors {
                #expect(fp32 ? error.max < 1e-3 : error.mean < 0.05, "\(c.name): \(name) \(error)")
            }

            // First-step logits through the chunked prefill.
            let cache = model.newCache(parameters: nil)
            guard case .logits(let out) = try model.prepare(prepared, cache: cache, windowSize: 512)
            else { Issue.record("prepare returned tokens"); continue }
            let logits = out.logits[0, -1].asType(.float32)
            let refLogits = try c.tensor("last_logits")
            #expect(argMax(logits).item(Int.self) == argMax(refLogits).item(Int.self), "\(c.name)")
            let logitError = Self.relative(logits, refLogits)
            print("[GraniteDocling] \(c.name): first logits \(logitError)")
            #expect(logitError.max < (fp32 ? 1e-3 : 0.02), "\(c.name): \(logitError)")

            // Greedy decoding end to end.
            let refGreedy = try c.tensor("greedy").asArray(Int32.self).map(Int.init)
            var iterator = try TokenIterator(
                input: prepared, model: model,
                parameters: GenerateParameters(maxTokens: refGreedy.count, temperature: 0))
            var greedy = [Int]()
            while greedy.count < refGreedy.count, let token = iterator.next() { greedy.append(token) }
            let prefix = zip(greedy, refGreedy).prefix { $0 == $1 }.count
            print("[GraniteDocling] \(c.name): greedy prefix \(prefix)/\(refGreedy.count): "
                + context.tokenizer.decode(tokenIds: Array(greedy.prefix(48))))
            if fp32 { #expect(prefix == refGreedy.count, "\(c.name): greedy diverged at \(prefix)") }
        }
    }
}
