import Foundation
import MLX
@testable import MLXLMCommon
import MLXNN
@testable import MLXVLM
import Testing

/// Granite Docling v2's chained MTP heads against mlx-vlm 0.8.2's GraniteDoclingMTPDraftModel, on tiny synthetic
/// weights, CPU float32, on macOS and on Linux. Generator: scripts/granite_docling_fixtures/generate_mtp_fixture.py.
@Suite("Granite Docling v2 MTP heads reference parity", .serialized)
struct GraniteDoclingMTPTests {
    static let fixtures = GraniteDoclingTests.fixtures

    struct Reference {
        let model: GraniteDocling
        let tensors: [String: MLXArray]
        let commits: [[String: Any]]

        func tensor(_ name: String) throws -> MLXArray { try #require(tensors[name]) }
    }

    /// The tiny target's configuration with three heads, as the bundles' text_config.num_mtp_layers declares.
    static func configuration(heads: Int = 3) throws -> GraniteDoclingConfiguration {
        var json = try JSONSerialization.jsonObject(
            with: Data(contentsOf: fixtures.appendingPathComponent("config.json"))) as! [String: Any]
        var text = json["text_config"] as! [String: Any]
        text["num_mtp_layers"] = heads
        json["text_config"] = text
        return try JSONDecoder().decode(
            GraniteDoclingConfiguration.self, from: JSONSerialization.data(withJSONObject: json))
    }

    /// The target's weights plus mtp/model.safetensors under "mtp.", as the loader merges them.
    static func reference() throws -> Reference {
        let model = GraniteDocling(try configuration())
        var weights = try MLX.loadArrays(url: fixtures.appendingPathComponent("model-weights.safetensors"))
        let heads = try MLX.loadArrays(url: fixtures.appendingPathComponent("mtp/model.safetensors"))
        for (key, value) in heads { weights["mtp." + key] = value }
        try model.update(
            parameters: ModuleParameters.unflattened(
                model.sanitize(weights: weights.mapValues { $0.asType(.float32) })),
            verify: .all)
        let tensors = try MLX.loadArrays(url: fixtures.appendingPathComponent("mtp-reference.safetensors"))
        let meta = try JSONSerialization.jsonObject(
            with: Data(contentsOf: fixtures.appendingPathComponent("mtp-reference.json"))) as! [String: Any]
        return Reference(model: model, tensors: tensors, commits: meta["commits"] as! [[String: Any]])
    }

    /// One commit: the head logits in drafting order and the draft tokens (greedy, as the reference ran).
    static func commit(
        _ model: GraniteDocling, hidden: MLXArray, tokens: MLXArray, depth: Int, cache: [KVCache]
    ) -> (logits: [MLXArray], drafts: [Int]) {
        var logits: [MLXArray] = []
        _ = model.nativeMTPChainDraft(
            hiddenStates: hidden.expandedDimensions(axis: 0), nextTokenIds: tokens.expandedDimensions(axis: 0),
            depth: depth, cache: cache
        ) { headLogits in
            logits.append(headLogits.reshaped(-1))
            return argMax(headLogits, axis: -1)
        }
        let drafts = logits.map { argMax($0).item(Int.self) }
        return (logits, drafts)
    }

    func inputs(_ r: Reference, _ index: Int) throws -> (hidden: MLXArray, tokens: MLXArray, depth: Int) {
        (try r.tensor("commit_\(index)_hidden"), try r.tensor("commit_\(index)_tokens"),
         r.commits[index]["depth"] as! Int)
    }

    func expectCommit(
        _ r: Reference, _ index: Int, _ got: (logits: [MLXArray], drafts: [Int]),
        _ label: String = ""
    ) throws {
        let expected = try r.tensor("commit_\(index)_logits")
        let drafts = try r.tensor("commit_\(index)_drafts").asArray(Int32.self).map(Int.init)
        #expect(got.logits.count == expected.dim(0), "\(label) commit \(index): heads that drafted")
        #expect(got.drafts == drafts, "\(label) commit \(index): drafts")
        guard got.logits.count == expected.dim(0) else { return }
        let actual = stacked(got.logits)
        let worst = abs(actual - expected).max().item(Float.self) / abs(expected).max().item(Float.self)
        #expect(worst < 1e-4, "\(label) commit \(index): head logits, largest relative difference \(worst)")
    }

    @Test("The configuration's num_mtp_layers builds the heads; without it the model has none")
    func heads() throws {
        #expect(GraniteDocling(try Self.configuration()).nativeMTPAvailable)
        #expect(GraniteDocling(try Self.configuration()).nativeMTPChainDepthLimit == 3)
        #expect(!GraniteDocling(try Self.configuration(heads: 0)).nativeMTPAvailable)
        #expect(!GraniteDocling(try GraniteDoclingTests.configuration()).nativeMTPAvailable)
    }

    @Test("Every commit's head logits and drafts match mlx-vlm's drafter: full, partial and no acceptance, depth 1 and 3")
    func oracle() throws {
        try GraniteDoclingTests.cpu {
            let r = try Self.reference()
            let cache = r.model.makeNativeMTPCache()
            #expect(r.commits.count == 9)
            for index in r.commits.indices {
                let (hidden, tokens, depth) = try inputs(r, index)
                try expectCommit(r, index, Self.commit(r.model, hidden: hidden, tokens: tokens, depth: depth, cache: cache))
            }
        }
    }

    @Test("A prompt committed in pieces, the first without drafting, drafts as the whole prompt does")
    func primedInPieces() throws {
        try GraniteDoclingTests.cpu {
            let r = try Self.reference()
            let cache = r.model.makeNativeMTPCache()
            let (hidden, tokens, depth) = try inputs(r, 0)
            let split = tokens.dim(0) / 2
            r.model.nativeMTPPrime(
                hiddenStates: hidden[..<split].expandedDimensions(axis: 0),
                nextTokenIds: tokens[..<split].expandedDimensions(axis: 0), cache: cache)
            try expectCommit(
                r, 0, Self.commit(r.model, hidden: hidden[split...], tokens: tokens[split...], depth: depth, cache: cache),
                "primed")
            let (hidden1, tokens1, depth1) = try inputs(r, 1)
            try expectCommit(r, 1, Self.commit(r.model, hidden: hidden1, tokens: tokens1, depth: depth1, cache: cache), "primed")
        }
    }

    /// The coarse two-page prompt of model-reference.safetensors, with its pixels and page geometry.
    static func imageInput() throws -> LMInput {
        let tensors = try MLX.loadArrays(url: fixtures.appendingPathComponent("model-reference.safetensors"))
        let ids = try #require(tensors["coarse_input_ids"]).asType(.int32).expandedDimensions(axis: 0)
        let pixels = try #require(tensors["pixel_values"]).asType(.float32)
        return LMInput(text: .init(tokens: ids), image: .init(pixels: pixels, frames: GraniteDoclingTests.frames))
    }

    @Test("Greedy native MTP on an image prompt decodes exactly as plain greedy, with every prompt position primed")
    func exactDecode() throws {
        try GraniteDoclingTests.cpu {
            let r = try Self.reference()
            let input = try Self.imageInput()
            let count = 24
            var plain = try TokenIterator(
                input: input, model: r.model, parameters: GenerateParameters(maxTokens: count, temperature: 0))
            var expected: [Int] = []
            while expected.count < count, let token = plain.next() { expected.append(token) }

            var parameters = GenerateParameters(maxTokens: count, temperature: 0)
            parameters.draftStrategy = .nativeMTP(depth: 3)
            #expect(parameters.canUseNativeMTP(for: input, model: r.model), "an image prompt may speculate")
            var mtp = try NativeMTPTokenIterator(input: input, model: r.model, parameters: parameters, depth: 3)
            var tokens: [Int] = []
            while tokens.count < count, let token = mtp.next() { tokens.append(token) }

            #expect(tokens == expected)
            #expect(mtp.verifyCalls > 0 && mtp.mtpForwardCount > 0, "the heads drafted and the target verified")
            #expect(mtp.promptPrimedRows == input.text.tokens.size, "one head row per prompt position")
        }
    }

    /// A bundle laid out as the released ones: config.json (num_mtp_layers `heads`), the target's weights,
    /// and mtp/ with the drafter's config and its "layers.N.*" weights.
    static func withBundle<R>(heads: Int = 3, _ body: (URL) throws -> R) throws -> R {
        let bundle = FileManager.default.temporaryDirectory
            .appendingPathComponent("granite-docling-mtp-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: bundle.appendingPathComponent("mtp"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: bundle) }
        try JSONEncoder().encode(try configuration(heads: heads)).write(to: bundle.appendingPathComponent("config.json"))
        for name in ["model-weights.safetensors", "mtp/config.json", "mtp/model.safetensors"] {
            try FileManager.default.copyItem(
                at: fixtures.appendingPathComponent(name),
                to: bundle.appendingPathComponent(name == "model-weights.safetensors" ? "model.safetensors" : name))
        }
        return try body(bundle)
    }

    @Test("The bundle inspector counts the mtp/ drafter as complete MTP evidence")
    func inspector() throws {
        try Self.withBundle { bundle in
            let status = try MTPBundleInspector.inspect(modelDirectory: bundle)
            #expect(status.bundleHasMTP)
            #expect(status.configuredLayers == 3)
            #expect(status.tensorCount == 39)
            #expect(status.incompleteTopologyReason == nil)
            #expect(status.mode == .preservedEnabled)
            #expect(status.configEvidence.contains("nested_drafter=mtp/ num_mtp_layers=3"))
            #expect(status.tensorSamples.allSatisfy { $0.hasPrefix("mtp.layers.") })
        }
    }

    @Test("With MTP loaded the heads get mtp/'s weights; a plain load leaves mtp/ alone")
    func loading() throws {
        try Self.withBundle { bundle in
            let model = GraniteDocling(try Self.configuration())
            try loadWeights(modelDirectory: bundle, model: model, loadPreservedMTP: true)
            let heads = try MLX.loadArrays(url: Self.fixtures.appendingPathComponent("mtp/model.safetensors"))
            let loaded = try #require(model.mtp?.layers[2].ehProj.weight)
            // loadWeights stores float16 and float32 parameters as bfloat16 (Load.swift), so the heads hold
            // the file's values in that dtype, exactly.
            let expected = try #require(heads["layers.2.eh_proj.weight"]).asType(loaded.dtype)
            #expect(loaded.shape == expected.shape && (loaded .== expected).all().item(Bool.self))

            // A plain load has its heads scrubbed from the configuration (the factory's
            // scrubInactiveMTPConfig, `activation()`), so it builds no heads and reads no mtp/ tensor.
            // loadWeights verifies only unused keys: heads left in the configuration would keep their
            // initial weights without an error, which is why the scrub is required.
            let plain = GraniteDocling(try Self.configuration(heads: 0))
            try loadWeights(modelDirectory: bundle, model: plain)
            #expect(!plain.nativeMTPAvailable)
            let unloaded = GraniteDocling(try Self.configuration())
            try loadWeights(modelDirectory: bundle, model: unloaded)
            let initial = try #require(unloaded.mtp?.layers[2].ehProj.weight)
            #expect(!(initial.shape == expected.shape && allClose(initial, expected).item(Bool.self)))
        }
    }

    @Test("granite_docling may load native MTP; a plain load scrubs num_mtp_layers, other families keep theirs")
    func activation() throws {
        #expect(NativeMTPActivation.isSupportedNativeMTPModelType("granite_docling"))
        let config = try JSONEncoder().encode(try Self.configuration())
        let scrubbed = try JSONDecoder().decode(
            GraniteDoclingConfiguration.self, from: NativeMTPActivation.scrubInactiveMTPConfig(config))
        #expect(scrubbed.textConfig.numMtpLayers == 0)
        let other = try JSONSerialization.data(withJSONObject: [
            "model_type": "qwen3_5", "text_config": ["num_mtp_layers": 2],
        ])
        let kept = try JSONSerialization.jsonObject(
            with: NativeMTPActivation.scrubInactiveMTPConfig(other)) as! [String: Any]
        #expect((kept["text_config"] as? [String: Any])?["num_mtp_layers"] as? Int == 2)
    }

    @Test("The chain state lives in each request's cache: two interleaved requests do not see each other")
    func perRequestState() throws {
        try GraniteDoclingTests.cpu {
            let r = try Self.reference()
            let a = r.model.makeNativeMTPCache()
            let b = r.model.makeNativeMTPCache()
            for index in 0 ..< 3 {
                let (hidden, tokens, depth) = try inputs(r, index)
                try expectCommit(r, index, Self.commit(r.model, hidden: hidden, tokens: tokens, depth: depth, cache: a), "a")
                if index == 0 {
                    try expectCommit(r, 0, Self.commit(r.model, hidden: hidden, tokens: tokens, depth: depth, cache: b), "b")
                }
            }
            let (hidden, tokens, depth) = try inputs(r, 1)
            try expectCommit(r, 1, Self.commit(r.model, hidden: hidden, tokens: tokens, depth: depth, cache: b), "b")
        }
    }
}
