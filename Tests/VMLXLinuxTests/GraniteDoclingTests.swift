import Foundation
import MLX
import MLXLMCommon
import MLXNN
@testable import MLXVLM
import Testing

/// Granite Docling v2 against mlx-vlm 0.8.2 on tiny synthetic weights, CPU float32, on macOS and on Linux.
/// Generator: scripts/granite_docling_fixtures/generate_model_fixture.py.
@Suite("Granite Docling v2 reference parity", .serialized)
struct GraniteDoclingTests {
    static let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .appendingPathComponent("Fixtures/GraniteDocling")

    struct Reference {
        let model: GraniteDocling
        let tensors: [String: MLXArray]
        let meta: [String: Any]

        func tensor(_ name: String) throws -> MLXArray { try #require(tensors[name]) }
        func ids(_ name: String) throws -> [Int] { try tensor(name).asArray(Int32.self).map(Int.init) }
    }

    static func configuration() throws -> GraniteDoclingConfiguration {
        try JSONDecoder().decode(
            GraniteDoclingConfiguration.self,
            from: Data(contentsOf: fixtures.appendingPathComponent("config.json")))
    }

    static func reference() throws -> Reference {
        let model = GraniteDocling(try configuration())
        let weights = try MLX.loadArrays(url: fixtures.appendingPathComponent("model-weights.safetensors"))
            .mapValues { $0.asType(.float32) }
        try model.update(
            parameters: ModuleParameters.unflattened(model.sanitize(weights: weights)), verify: .all)
        let tensors = try MLX.loadArrays(url: fixtures.appendingPathComponent("model-reference.safetensors"))
        let meta = try JSONSerialization.jsonObject(
            with: Data(contentsOf: fixtures.appendingPathComponent("model-reference.json"))) as! [String: Any]
        return Reference(model: model, tensors: tensors, meta: meta)
    }

    static func close(_ a: MLXArray, _ b: MLXArray, rtol: Float = 1e-4, atol: Float = 1e-5) -> Bool {
        a.shape == b.shape && allClose(a, b, rtol: Double(rtol), atol: Double(atol)).item(Bool.self)
    }

    static func cpu<R>(_ body: () throws -> R) rethrows -> R {
        try Device.withDefaultDevice(.cpu, body)
    }

    func pixels(_ r: Reference) throws -> MLXArray { try r.tensor("pixel_values").asType(.float32) }

    // Page 1: a 1x2 grid and its global tile; page 2: one tile.
    static let frames = [THW(1, 1, 2), THW(1, 1, 1)]

    func input(_ r: Reference, _ name: String, frames: [THW]? = GraniteDoclingTests.frames) throws -> LMInput {
        LMInput(
            text: .init(tokens: try r.tensor(name).asType(.int32).expandedDimensions(axis: 0)),
            image: .init(pixels: try pixels(r), frames: frames))
    }

    @Test("The configuration decodes the bundle format")
    func configuration() throws {
        let config = try Self.configuration()
        #expect(config.modelType == "granite_docling")
        #expect(config.imageTokenId == 200)
        #expect(config.densityRouterHiddenSize == 16)
        #expect(config.textConfig.hiddenSize == 64)
        #expect(config.textConfig.numKeyValueHeads == 2)
        #expect(config.textConfig.ropeTheta == 10_000_000)
        #expect(config.textConfig.attentionMultiplier == 0.0625)
        #expect(config.visionConfig.deepstackVisualIndexes == [0, 2, 3])
        #expect(config.visionConfig.useFineRoute)
        #expect(config.coarseTokensPerTile == 4)
        #expect(config.fineTokensPerTile == 16)
    }

    @Test("The VLM registry builds the model from a bundle's config.json")
    func registered() async throws {
        let data = try Data(contentsOf: Self.fixtures.appendingPathComponent("config.json"))
        let model = try await VLMTypeRegistry.shared.createModel(
            configuration: data, modelType: "granite_docling")
        #expect(model is GraniteDocling)
    }

    @Test("Encoder output, DeepStack taps and router logits match the reference")
    func vision() throws {
        try Self.cpu {
            let r = try Self.reference()
            let (hidden, taps) = r.model.encode(tiles: try pixels(r))
            #expect(Self.close(hidden, try r.tensor("encoded")))
            #expect(taps.count == 3)
            for (i, tap) in taps.enumerated() {
                #expect(Self.close(tap, try r.tensor("tap_\(i)")), "tap \(i)")
            }
            let logits = try r.model.routerLogits(hidden: hidden, tilesPerPage: [3, 1])
            #expect(Self.close(logits, try r.tensor("router_logits")))
            #expect(try r.model.predictFineRoute(tiles: try pixels(r), tilesPerPage: [3, 1]) == [true, false])
        }
    }

    @Test("Image features and DeepStack features match on the coarse and the fine path")
    func connector() throws {
        try Self.cpu {
            let r = try Self.reference()
            let (hidden, taps) = r.model.encode(tiles: try pixels(r))
            for route in ["coarse", "fine"] {
                let (features, deepstack) = try r.model.imageFeatures(
                    hidden: hidden, taps: taps, fine: route == "fine")
                #expect(Self.close(features, try r.tensor("\(route)_image_features")), "\(route)")
                #expect(Self.close(deepstack, try r.tensor("\(route)_deepstack")), "\(route)")
            }
        }
    }

    @Test("Each tile's route is read from the length of its run of image tokens")
    func routesFromPrompt() throws {
        let r = try Self.reference()
        let config = try Self.configuration()
        func routes(_ name: String) throws -> [Bool] {
            try GraniteDocling.tileRoutes(tokens: try r.ids(name), configuration: config)
        }
        #expect(try routes("coarse_input_ids") == [false, false, false, false])
        #expect(try routes("fine_input_ids") == [true, true, true, true])
        #expect(try routes("auto_expanded_ids") == [true, true, true, false])
        // A run of any other length is not a tile of this model.
        var broken = try r.ids("coarse_input_ids")
        broken.remove(at: try #require(broken.firstIndex(of: config.imageTokenId)))
        #expect(throws: GraniteDoclingError.self) {
            try GraniteDocling.tileRoutes(tokens: broken, configuration: config)
        }
    }

    @Test("Prompt logits match unchunked and chunked, and decoding continues from the cache", arguments: [
        "coarse", "fine",
    ])
    func language(route: String) throws {
        try Self.cpu {
            let r = try Self.reference()
            let expected = try r.tensor("\(route)_logits")
            let decode = try r.tensor("\(route)_decode_logits")
            let forced = try #require(r.meta["forced_decode_tokens"] as? [Int])
            for window in [Int.max, 7] {
                let cache = r.model.newCache(parameters: nil)
                guard case .logits(let out) = try r.model.prepare(
                    try input(r, "\(route)_input_ids"), cache: cache, windowSize: window)
                else { Issue.record("prepare returned tokens"); return }
                let rows = out.logits.dim(1)
                #expect(
                    Self.close(out.logits[0], expected[(expected.dim(0) - rows)...]),
                    "window \(window), last \(rows) rows")
                #expect(out.effectivePromptTokens == nil)
                for (step, token) in forced.enumerated() {
                    let logits = r.model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)
                    #expect(Self.close(logits[0, -1], decode[step]), "window \(window), step \(step)")
                }
            }
        }
    }

    @Test("Automatic routing expands the fine page and reports the prompt it ran")
    func automaticRoute() throws {
        try Self.cpu {
            let r = try Self.reference()
            r.model.automaticFineRoute = true
            let forced = try #require(r.meta["forced_decode_tokens"] as? [Int])
            let expected = try r.tensor("auto_logits")
            for window in [Int.max, 9] {
                let cache = r.model.newCache(parameters: nil)
                guard case .logits(let out) = try r.model.prepare(
                    try input(r, "auto_input_ids"), cache: cache, windowSize: window)
                else { Issue.record("prepare returned tokens"); return }
                #expect(out.effectivePromptTokens == (try r.ids("auto_expanded_ids")))
                let rows = out.logits.dim(1)
                #expect(Self.close(out.logits[0], expected[(expected.dim(0) - rows)...]), "window \(window)")
                for (step, token) in forced.enumerated() {
                    let logits = r.model(MLXArray([Int32(token)]).reshaped(1, 1), cache: cache)
                    #expect(
                        Self.close(logits[0, -1], try r.tensor("auto_decode_logits")[step]),
                        "window \(window), step \(step)")
                }
            }
            // Off by default: the prompt's own routes are used, and nothing is expanded.
            r.model.automaticFineRoute = false
            guard case .logits(let out) = try r.model.prepare(
                try input(r, "auto_input_ids"), cache: r.model.newCache(parameters: nil), windowSize: nil)
            else { Issue.record("prepare returned tokens"); return }
            #expect(out.effectivePromptTokens == nil)
            #expect(Self.close(out.logits[0], try r.tensor("coarse_logits")))
        }
    }

    @Test("Without page geometry, automatic routing treats every tile as one page")
    func automaticRouteWithoutFrames() throws {
        try Self.cpu {
            let r = try Self.reference()
            r.model.automaticFineRoute = true
            let tiles = try pixels(r)
            let onePage = try r.model.predictFineRoute(tiles: tiles, tilesPerPage: [4])
            guard case .logits(let out) = try r.model.prepare(
                try input(r, "auto_input_ids", frames: nil), cache: r.model.newCache(parameters: nil),
                windowSize: nil)
            else { Issue.record("prepare returned tokens"); return }
            let config = try Self.configuration()
            let routes = try GraniteDocling.tileRoutes(
                tokens: out.effectivePromptTokens ?? (try r.ids("auto_input_ids")), configuration: config)
            #expect(routes == Array(repeating: onePage[0], count: 4))
        }
    }

    @Test("Sanitize maps the transformers key names and drops the MTP heads")
    func sanitize() throws {
        let config = try Self.configuration()
        let model = GraniteDocling(config)
        let patch = MLXArray.zeros([32, 3, 8, 8])  // PyTorch layout: out, in, kH, kW
        let out = model.sanitize(weights: [
            "model.text_model.layers.0.self_attn.q_proj.weight": MLXArray.zeros([64, 64]),
            "model.vision_model.embeddings.patch_embedding.weight": patch,
            "model.vision_model.embeddings.position_ids": MLXArray.zeros([1, 64]),
            "model.density_router.fc1.weight": MLXArray.zeros([16, 32]),
            "lm_head.weight": MLXArray.zeros([256, 64]),
            "mtp.layers.0.eh_proj.weight": MLXArray.zeros([64, 128]),
        ])
        #expect(Set(out.keys) == [
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "vision_model.embeddings.patch_embedding.weight",
            "density_router.fc1.weight",
        ])
        #expect(out["vision_model.embeddings.patch_embedding.weight"]?.shape == [32, 8, 8, 3])
    }
}
