import Foundation
import MLX
import MLXLMCommon
@testable import MLXVLM
import Testing

/// The Granite Docling v2 image processor against Pillow 12.0 and mlx-vlm 0.8.2.
/// Generator: scripts/granite_docling_fixtures/generate_processor_fixture.py.
@Suite("Granite Docling v2 processor reference parity", .serialized)
struct GraniteDoclingProcessorTests {
    static let fixtures = GraniteDoclingTests.fixtures

    static func reference() throws -> ([String: MLXArray], [String: Any]) {
        let tensors = try MLX.loadArrays(url: fixtures.appendingPathComponent("processor-reference.safetensors"))
        let meta = try JSONSerialization.jsonObject(
            with: Data(contentsOf: fixtures.appendingPathComponent("processor-reference.json"))) as! [String: Any]
        return (tensors, meta)
    }

    static func image(_ array: MLXArray) -> PillowImage {
        PillowImage(
            width: array.dim(1), height: array.dim(0), channels: array.dim(2),
            bytes: array.asArray(UInt8.self))
    }

    /// The image settings of a checkpoint's processor_config.json, with overrides.
    static func configuration(_ overrides: [String: Any] = [:], seqLen: Int = 64) throws
        -> GraniteDoclingProcessorConfiguration
    {
        var image: [String: Any] = [
            "crop_to_patches": true, "dense_max_aspect": 2.5, "dense_max_patches": 54,
            "dense_max_scale": 0.75, "dense_min_aspect": 1.2, "do_convert_rgb": true,
            "do_normalize": true, "do_rescale": true, "do_resize": true, "fine_route": false,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_processor_type": "GraniteDoclingImageProcessor",
            "image_std": [0.26862954, 0.26130258, 0.27577711], "max_patches": 32, "min_patches": 1,
            "resample": 3, "rescale_factor": 0.00392156862745098, "size": ["height": 512, "width": 512],
        ]
        image.merge(overrides) { $1 }
        let json: [String: Any] = [
            "image_processor": image, "image_seq_len": seqLen, "processor_class": "GraniteDoclingProcessor",
        ]
        return try JSONDecoder().decode(
            GraniteDoclingProcessorConfiguration.self, from: JSONSerialization.data(withJSONObject: json))
    }

    @Test("Bicubic resizing reproduces Pillow's bytes, down, up and mixed")
    func resize() throws {
        let (tensors, meta) = try Self.reference()
        let cases = try #require(meta["resizes"] as? [[Int]])
        #expect(cases.count == 8)
        for c in cases {
            let (i, h, w) = (c[0], c[1], c[2])
            let source = Self.image(try #require(tensors["src_\(i)"]))
            let expected = Self.image(try #require(tensors["resized_\(i)_\(h)x\(w)"]))
            let actual = PillowResample.resizeBicubic(source, width: w, height: h)
            #expect(actual == expected, "src_\(i) to \(h)x\(w)")
        }
    }

    @Test("RGBA pages are composited onto white as PIL does")
    func alpha() throws {
        let (tensors, _) = try Self.reference()
        let rgba = Self.image(try #require(tensors["rgba"]))
        let expected = Self.image(try #require(tensors["rgba_on_white"]))
        #expect(PillowResample.compositeOverOpaque(rgba) == expected)
        #expect(try GraniteDoclingImageProcessor.page(from: .array(try #require(tensors["rgba"]))) == expected)
    }

    @Test("The tile grid of a page matches the reference for both checkpoints' settings")
    func grids() throws {
        let (_, meta) = try Self.reference()
        let grids = try #require(meta["grids"] as? [String: [[Int]]])
        for (name, minAspect) in [("500m", 1.2), ("2b", 0.0)] {
            let processor = GraniteDoclingImageProcessor(
                try Self.configuration(["dense_min_aspect": minAspect]))
            let cases = try #require(grids[name])
            #expect(cases.count == 22)
            for c in cases {
                let grid = processor.tileGrid(height: c[0], width: c[1])
                #expect(grid.rows == c[2] && grid.cols == c[3], "\(name) \(c[0])x\(c[1]): \(grid)")
            }
        }
    }

    @Test("Page prompts lay out markers, image tokens and the global tile as the reference")
    func pagePrompts() throws {
        let (_, meta) = try Self.reference()
        let prompts = try #require(meta["prompts"] as? [[String: Any]])
        #expect(prompts.count == 20)
        for p in prompts {
            let seqLen = try #require(p["seq_len"] as? Int)
            let processor = GraniteDoclingImageProcessor(try Self.configuration(seqLen: seqLen))
            let rows = try #require(p["rows"] as? Int)
            let cols = try #require(p["cols"] as? Int)
            let fine = try #require(p["fine"] as? Bool)
            #expect(
                processor.pagePrompt(rows: rows, cols: cols, fine: fine) == (p["prompt"] as? String),
                "\(rows)x\(cols) fine \(fine) seq \(seqLen)")
        }
    }

    @Test("A page's tiles, resized, cropped and normalised, match the reference pixels")
    func pixels() throws {
        let (tensors, meta) = try Self.reference()
        let processor = GraniteDoclingImageProcessor(
            try Self.configuration(["size": ["height": 32, "width": 32], "max_patches": 6]))
        let page = Self.image(try #require(tensors["page"]))
        let (pixels, grids) = processor.pixelValues(pages: [page])
        let expected = try #require(tensors["page_pixels"])
        #expect(grids.count == 1 && grids[0].t == 1 && grids[0].h == 3 && grids[0].w == 2)
        let pageGrid: [Int]? = meta["page_grid"] as? [Int]
        #expect(pageGrid == [3, 2])
        #expect(pixels.shape == expected.shape)
        let worst = abs(pixels - expected).max().item(Float.self)
        #expect(worst <= 1e-6, "largest difference \(worst)")
    }

    /// Enough of a tokenizer for the registry to build a processor; the processor needs no Apple framework.
    private struct NoTokenizer: Tokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    @Test("The processor registry builds the Granite Docling processor on every platform, Linux included")
    func registered() async throws {
        let data = try JSONEncoder().encode(try Self.configuration())
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: data, processorType: "GraniteDoclingProcessor", tokenizer: NoTokenizer())
        #expect(processor is GraniteDoclingProcessor)
    }

    @Test("processor_config.json decodes from its nested image_processor block")
    func configuration() throws {
        let config = try Self.configuration(seqLen: 256)
        #expect(config.imageSeqLen == 256)
        #expect(config.denseMaxPatches == 54)
        #expect(config.denseMinAspect == 1.2)
        #expect(config.size.height == 512)
        #expect(!config.fineRoute)
        #expect(throws: DecodingError.self) { try Self.configuration(["resample": 2]) }
    }
}
