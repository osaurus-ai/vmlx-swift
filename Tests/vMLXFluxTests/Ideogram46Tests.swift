import Foundation
import XCTest
@preconcurrency import MLX
@testable import vMLXFlux
@testable import vMLXFluxKit
@testable import vMLXFluxModels

final class Ideogram46Tests: XCTestCase {

    // MARK: - Canonical Naming & Registry

    func testCanonicalNameSeparatesIdeogram46FromIdeogram4() {
        XCTAssertEqual(MLXStudioModelStore.canonicalName(for: "OsaurusAI/Ideogram-4.6-dev-mflux-8bit"), "ideogram-4.6")
        XCTAssertEqual(MLXStudioModelStore.canonicalName(for: "OsaurusAI/Ideogram-4.6-dev-mflux-6bit"), "ideogram-4.6")
        XCTAssertEqual(MLXStudioModelStore.canonicalName(for: "OsaurusAI/Ideogram-4.6-dev-mflux-4bit"), "ideogram-4.6")
        XCTAssertEqual(MLXStudioModelStore.canonicalName(for: "Ideogram-4.6-dev"), "ideogram-4.6")
        XCTAssertEqual(MLXStudioModelStore.canonicalName(for: "ideogram46"), "ideogram-4.6")
        XCTAssertEqual(MLXStudioModelStore.canonicalName(for: "ideogram-4-fp8"), "ideogram")
        XCTAssertEqual(MLXStudioModelStore.canonicalName(for: "ideogram-4-nf4"), "ideogram")
    }

    func testModelRegistryEntry() {
        VMLXFluxModels.registerAll()
        let entry = ModelRegistry.lookup(name: "ideogram-4.6")
        XCTAssertNotNil(entry)
        XCTAssertEqual(entry?.displayName, "Ideogram 4.6")
        XCTAssertEqual(entry?.kind, .imageGen)
        XCTAssertEqual(entry?.defaultSteps, 12)
        XCTAssertEqual(entry?.defaultGuidance, 1)
        XCTAssertEqual(entry?.supportsLoRA, false)
    }

    // MARK: - Bundle Preflight & Store Inspection

    func testSyntheticBundlePreflightAndStoreReadiness() throws {
        let dir = try makeSyntheticIdeogram46Bundle(bits: 4)
        defer { try? FileManager.default.removeItem(at: dir) }

        let bundle = try Ideogram46Bundle(modelPath: dir)
        XCTAssertEqual(bundle.stamp.family, "ideogram-4.6")
        XCTAssertEqual(bundle.stamp.quantization.bits, 4)
        XCTAssertEqual(bundle.stamp.defaults.steps, 12)
        XCTAssertNil(bundle.stamp.defaults.guidance)
        XCTAssertEqual(bundle.stamp.defaults.mu, 1.25)
        XCTAssertEqual(bundle.stamp.defaults.std, 2.25)
        XCTAssertEqual(bundle.stamp.defaults.alpha, 0.25)
        XCTAssertTrue(bundle.stamp.defaults.snapback)

        let limits = bundle.limits
        XCTAssertEqual(limits.dimensionMultiple, 16)
        XCTAssertEqual(limits.minDimension, 64)
        XCTAssertEqual(limits.maxDimension, 4096)
        XCTAssertEqual(limits.minimumSteps, 1)
        XCTAssertFalse(limits.supportsNegativePrompt)
        XCTAssertFalse(limits.supportsEditNegativePrompt)
        XCTAssertTrue(limits.ignoresNegativePrompt)
        XCTAssertEqual(limits.maxSourceImages, 10)
        XCTAssertEqual(limits.defaultScheduler, "ideogram-logit-normal")

        // Negative prompt is accepted and ignored (never throws on CFG-free checkpoint).
        let genReq = ImageGenRequest(
            prompt: "a glowing neon sign reading HELLO",
            negativePrompt: "blurry, distorted",
            width: 1024,
            height: 1024,
            steps: 12,
            guidance: 1,
            outputDir: dir
        )
        XCTAssertNoThrow(try limits.validate(genReq))

        // LocalModelStore must mark Ideogram 4.6 ready without unconditional_transformer.
        let local = try MLXStudioModelStore.inspect(directory: dir)
        XCTAssertEqual(local.canonicalName, "ideogram-4.6")
        XCTAssertEqual(local.displayName, "Ideogram 4.6")
        XCTAssertEqual(local.quantizationBits, 4)
        XCTAssertEqual(local.readiness, .loadableScaffold)
        XCTAssertTrue(local.blockedReasons.isEmpty)

        // Removing a required shard must fail preflight cleanly.
        try FileManager.default.removeItem(at: dir.appendingPathComponent("transformer/0.safetensors"))
        XCTAssertThrowsError(try Ideogram46Bundle(modelPath: dir))
    }

    // MARK: - Prompt Template Formatting

    func testPromptFormattingT2IVsEdit() throws {
        let t2i = try Ideogram46Tokenizer.formatPrompt("A red fox", hasReferences: false)
        XCTAssertEqual(t2i, "<|im_start|>user\nA red fox<|im_end|>\n<|im_start|>assistant\n")

        let edit = try Ideogram46Tokenizer.formatPrompt("Make the hat blue", hasReferences: true)
        XCTAssertEqual(edit, "<|im_start|>user\nMake the hat blue<|im_end|>\n")

        XCTAssertThrowsError(try Ideogram46Tokenizer.formatPrompt("   \n  ", hasReferences: false))
    }

    // MARK: - Schedule Math

    func testResolutionShiftedLogitNormalSchedule() throws {
        let s512 = try Ideogram46Schedule(steps: 12, width: 512, height: 512, mu: 1.25, std: 2.25, alpha: 0.25)
        let s1024 = try Ideogram46Schedule(steps: 12, width: 1024, height: 1024, mu: 1.25, std: 2.25, alpha: 0.25)

        XCTAssertEqual(s512.tValues.count, 12)
        XCTAssertEqual(s512.sValues.count, 12)
        // Schedule is 1 - sigmoid(mean + std * invCDF(p)): monotonically decreasing from tMax to tMin.
        // The Euler loop walks i = steps-1 down to 0, moving from tValues[i] up to sValues[i] (dt > 0).
        for i in 0 ..< 12 {
            XCTAssertGreaterThan(s512.sValues[i], s512.tValues[i])
            if i > 0 {
                XCTAssertLessThanOrEqual(s512.tValues[i], s512.tValues[i - 1])
            }
        }
        // Higher resolution shifts mean upward -> midpoint timestep is smaller (1 - sigmoid(y)).
        XCTAssertLessThan(s1024.tValues[5], s512.tValues[5])
        XCTAssertThrowsError(try Ideogram46Schedule(steps: 0, width: 512, height: 512))
    }

    // MARK: - Reference Geometry & M-RoPE Positions

    func testReferenceSizeSnappingAndTokenBudget() throws {
        let s1 = Ideogram46ReferenceGeometry.snapReferenceSize(width: 1000, height: 750)
        XCTAssertEqual(s1.width, 992)
        XCTAssertEqual(s1.height, 736)

        let s2 = Ideogram46ReferenceGeometry.snapReferenceSize(width: 5000, height: 5000)
        XCTAssertEqual(s2.width, 4096)
        XCTAssertEqual(s2.height, 4096)

        let sTiny = Ideogram46ReferenceGeometry.snapReferenceSize(width: 10, height: 12)
        XCTAssertEqual(sTiny.width, 32)
        XCTAssertEqual(sTiny.height, 32)

        XCTAssertNoThrow(try Ideogram46ReferenceGeometry.validateReferenceTokenBudget(snappedSizes: [(4096, 4096)]))
        XCTAssertThrowsError(
            try Ideogram46ReferenceGeometry.validateReferenceTokenBudget(snappedSizes: [(4096, 4096), (4096, 4096)])
        )
    }

    func testReferenceMRoPEPositions() {
        // Single 2x2 grid starting at position 10 -> [10,10,10], [10,10,11], [10,11,10], [10,11,11]
        let single = Ideogram46ReferenceGeometry.referencePositions(grids: [(2, 2)], startPosition: 10)
        XCTAssertEqual(single, [10, 10, 10, 10, 10, 11, 10, 11, 10, 10, 11, 11])

        // Second ref after (2, 2): first offset=1, nextStart=1+2=3 -> second offset=4 -> shifted by +9 gives 13
        let multi = Ideogram46ReferenceGeometry.referencePositions(grids: [(2, 2), (1, 2)], startPosition: 10)
        XCTAssertEqual(multi.count, 6 * 3)
        XCTAssertEqual(Array(multi[12 ..< 18]), [13, 13, 13, 13, 13, 14])
    }

    // MARK: - VAE Latent Packing & Unpacking

    func testVAELatentPackAndUnpackShapes() {
        let latent = MLXArray.zeros([1, 32, 8, 8], dtype: .float32)
        let (packed, gh, gw) = Ideogram46VAE.packReferenceLatent(latent)
        XCTAssertEqual(gh, 2)
        XCTAssertEqual(gw, 2)
        XCTAssertEqual(packed.shape, [4, 512])

        let outputTokens = MLXArray.zeros([1, 16, 128], dtype: .float32)
        let unpacked = Ideogram46VAE.unpackOutputLatents(outputTokens, gridH: 4, gridW: 4)
        XCTAssertEqual(unpacked.shape, [1, 32, 8, 8])
        XCTAssertEqual(unpacked.dtype, .float32)
    }

    // MARK: - Snapback, EDT, and Bicubic Resize

    func testExactEuclideanDistanceTransformMatchesBruteForce() {
        let w = 17, h = 13
        var core = [Bool](repeating: false, count: w * h)
        let seeds = [(2, 3), (12, 9), (7, 1), (15, 11)]
        for (x, y) in seeds { core[y * w + x] = true }

        let edt = Ideogram46Snapback.euclideanDistanceTransform(core: core, width: w, height: h)
        for y in 0 ..< h {
            for x in 0 ..< w {
                var best = Float.greatestFiniteMagnitude
                for (sx, sy) in seeds {
                    let dx = Float(x - sx)
                    let dy = Float(y - sy)
                    best = min(best, sqrt(dx * dx + dy * dy))
                }
                XCTAssertEqual(edt[y * w + x], best, accuracy: 1e-4)
            }
        }
    }

    func testDiffSnapbackPreservesUneditedPixelsAndKeepsEditedPatch() throws {
        let w = 256, h = 256
        var refBytes = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0 ..< h {
            for x in 0 ..< w {
                let p = (y * w + x) * 3
                refBytes[p] = UInt8((x * 200) / w + 20)
                refBytes[p + 1] = UInt8((y * 200) / h + 20)
                refBytes[p + 2] = 100
            }
        }
        let ref = try Flux3Pixels(width: w, height: h, rgb: refBytes)

        // Identical output -> exact identity.
        let identical = try Ideogram46Snapback.diffSnapback(output: ref, reference: ref)
        XCTAssertEqual(identical.rgb, ref.rgb)

        // Localized edit in center 48x48 box + tiny 3-LSB global drift outside.
        var outBytes = refBytes.map { UInt8(clamping: Int($0) + 3) }
        for y in 104 ..< 152 {
            for x in 104 ..< 152 {
                let p = (y * w + x) * 3
                outBytes[p] = 240
                outBytes[p + 1] = 30
                outBytes[p + 2] = 30
            }
        }
        let edited = try Flux3Pixels(width: w, height: h, rgb: outBytes)
        let snapped = try Ideogram46Snapback.diffSnapback(output: edited, reference: ref)

        // Far corner (outside feather=60 from center box) must be restored bit-for-bit to ref.
        let cornerIdx = (10 * w + 10) * 3
        XCTAssertEqual(snapped.rgb[cornerIdx], ref.rgb[cornerIdx])
        XCTAssertEqual(snapped.rgb[cornerIdx + 1], ref.rgb[cornerIdx + 1])
        XCTAssertEqual(snapped.rgb[cornerIdx + 2], ref.rgb[cornerIdx + 2])

        // Center of edited patch must strongly preserve the red edit.
        let centerIdx = (128 * w + 128) * 3
        XCTAssertGreaterThan(Int(snapped.rgb[centerIdx]), 200)
        XCTAssertLessThan(Int(snapped.rgb[centerIdx + 1]), 70)
    }

    func testBicubicResizePreservesConstantImage() throws {
        let src = try Flux3Pixels(width: 64, height: 48, rgb: [UInt8](repeating: 142, count: 64 * 48 * 3))
        let dst = try Ideogram46Snapback.bicubicResizeRGB(src, width: 96, height: 32)
        XCTAssertEqual(dst.width, 96)
        XCTAssertEqual(dst.height, 32)
        XCTAssertTrue(dst.rgb.allSatisfy { abs(Int($0) - 142) <= 1 })
    }

    // MARK: - Live Disk Bundle Preflight (if staged)

    func testStagedRealBundlePreflightIfPresent() throws {
        let staged = URL(fileURLWithPath: "/tmp/ideogram46-bundles/Ideogram-4.6-dev-mflux-4bit")
        guard FileManager.default.fileExists(atPath: staged.appendingPathComponent("model_index.json").path) else {
            throw XCTSkip("Staged Ideogram 4.6 4bit bundle not present at \(staged.path)")
        }
        let bundle = try Ideogram46Bundle(modelPath: staged)
        XCTAssertEqual(bundle.stamp.quantization.bits, 4)
        XCTAssertEqual(bundle.stamp.defaults.steps, 12)

        let local = try MLXStudioModelStore.inspect(directory: staged)
        XCTAssertEqual(local.canonicalName, "ideogram-4.6")
        XCTAssertEqual(local.readiness, .loadableScaffold)
    }

    func testLiveT2IAndEditOnStagedBundleWhenEnabled() async throws {
        guard ProcessInfo.processInfo.environment["VMLX_IDEOGRAM46_LIVE"] == "1" else {
            throw XCTSkip("Set VMLX_IDEOGRAM46_LIVE=1 to run live Ideogram 4.6 T2I + Edit verification")
        }
        let bundlePath = ProcessInfo.processInfo.environment["VMLX_IDEOGRAM46_BUNDLE"]
            ?? "/tmp/ideogram46-bundles/Ideogram-4.6-dev-mflux-4bit"
        let modelURL = URL(fileURLWithPath: bundlePath)
        guard FileManager.default.fileExists(atPath: modelURL.appendingPathComponent("model_index.json").path) else {
            throw XCTSkip("Ideogram 4.6 bundle not found at \(bundlePath)")
        }

        let outDir = URL(fileURLWithPath: "/tmp/ideogram46-live-out", isDirectory: true)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        VMLXFluxModels.registerAll()
        let engine = FluxEngine()
        let tLoad0 = Date()
        try await engine.load(name: "ideogram-4.6", modelPath: modelURL, quantize: nil)
        let loadSec = Date().timeIntervalSince(tLoad0)
        print("[Ideogram46Live] loaded in \(String(format: "%.2f", loadSec))s active_mb=\(MLX.Memory.activeMemory / (1024 * 1024))")

        // 1. Text-to-image (with negativePrompt passed to confirm clean CFG-free ignore)
        var t2iURL: URL?
        var t2iStepsSeen = 0
        let genReq = ImageGenRequest(
            prompt: "A crisp minimalist coffee shop chalkboard sign reading 'OSAURUS 4.6' in white chalk on matte black slate, studio lighting",
            negativePrompt: "blurry, watermark",
            width: 512,
            height: 512,
            steps: 12,
            guidance: 1,
            seed: 42,
            outputDir: outDir
        )
        for try await event in await engine.generate(genReq) {
            switch event {
            case .step(let s, let total, _):
                if total > 0 { t2iStepsSeen = max(t2iStepsSeen, s) }
            case .completed(let url, let seed, let effective):
                t2iURL = url
                XCTAssertEqual(seed, 42)
                XCTAssertEqual(effective?.width, 512)
                XCTAssertEqual(effective?.height, 512)
                XCTAssertEqual(effective?.steps, 12)
                XCTAssertEqual(effective?.scheduler, "ideogram-logit-normal")
            case .failed(let msg, _):
                XCTFail("T2I failed: \(msg)")
            default:
                break
            }
        }
        let generatedURL = try XCTUnwrap(t2iURL, "Expected T2I output PNG")
        XCTAssertEqual(t2iStepsSeen, 12)
        XCTAssertTrue(FileManager.default.fileExists(atPath: generatedURL.path))
        let genPixels = try Flux3ImageReader.read(generatedURL)
        XCTAssertEqual(genPixels.width, 512)
        XCTAssertEqual(genPixels.height, 512)
        // Must not be flat/NaN/solid black
        let genStd = pixelStdDev(genPixels.rgb)
        print("[Ideogram46Live] T2I saved=\(generatedURL.path) stddev=\(String(format: "%.2f", genStd)) peak_mb=\(MLX.Memory.peakMemory / (1024 * 1024))")
        XCTAssertGreaterThan(genStd, 15.0, "Generated image appears blank/collapsed")

        // 2. Image edit using the generated image as reference + snapback
        var editURL: URL?
        var editStepsSeen = 0
        let editReq = try ImageEditRequest(
            prompt: "Change the chalk text color to glowing bright yellow neon chalk while keeping the slate background identical",
            sourceImages: [generatedURL],
            width: nil,
            height: nil,
            steps: 12,
            guidance: 1,
            seed: 42,
            outputDir: outDir
        )
        for try await event in await engine.edit(editReq) {
            switch event {
            case .step(let s, let total, _):
                if total > 0 { editStepsSeen = max(editStepsSeen, s) }
            case .completed(let url, let seed, let effective):
                editURL = url
                XCTAssertEqual(seed, 42)
                XCTAssertEqual(effective?.width, 512)
                XCTAssertEqual(effective?.height, 512)
                XCTAssertEqual(effective?.steps, 12)
            case .failed(let msg, _):
                XCTFail("Edit failed: \(msg)")
            default:
                break
            }
        }
        let editedURL = try XCTUnwrap(editURL, "Expected Edit output PNG")
        XCTAssertEqual(editStepsSeen, 12)
        let editPixels = try Flux3ImageReader.read(editedURL)
        XCTAssertEqual(editPixels.width, 512)
        XCTAssertEqual(editPixels.height, 512)
        let editStd = pixelStdDev(editPixels.rgb)
        let meanAbsDiff = zip(genPixels.rgb, editPixels.rgb).reduce(0.0) { $0 + abs(Double($1.0) - Double($1.1)) } / Double(genPixels.rgb.count)
        print("[Ideogram46Live] Edit saved=\(editedURL.path) stddev=\(String(format: "%.2f", editStd)) mean_abs_diff=\(String(format: "%.2f", meanAbsDiff)) peak_mb=\(MLX.Memory.peakMemory / (1024 * 1024))")
        XCTAssertGreaterThan(editStd, 15.0, "Edited image appears blank/collapsed")
        XCTAssertGreaterThan(meanAbsDiff, 1.0, "Edited image is identical to source")
        await engine.unload()
    }

    private func pixelStdDev(_ bytes: [UInt8]) -> Double {
        let n = Double(bytes.count)
        guard n > 0 else { return 0 }
        let mean = bytes.reduce(0.0) { $0 + Double($1) } / n
        let variance = bytes.reduce(0.0) { $0 + (Double($1) - mean) * (Double($1) - mean) } / n
        return sqrt(variance)
    }

    // MARK: - Helpers

    private func makeSyntheticIdeogram46Bundle(bits: Int) throws -> URL {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("Ideogram-4.6-dev-mflux-\(bits)bit-\(UUID().uuidString)", isDirectory: true)
        let fm = FileManager.default
        for sub in ["tokenizer", "transformer", "text_encoder", "vae", "scheduler"] {
            try fm.createDirectory(at: root.appendingPathComponent(sub), withIntermediateDirectories: true)
        }

        let modelIndex = """
        {
          "_class_name": "Ideogram46Pipeline",
          "osaurus_image": {
            "family": "ideogram-4.6",
            "variant": "dev",
            "mflux_model": "ideogram-4.6-dev",
            "quantization": { "library": "mflux", "mode": "affine", "bits": \(bits), "group_size": 64 },
            "defaults": { "steps": 12, "guidance": null, "width": 1024, "height": 1024, "mu": 1.25, "std": 2.25, "alpha": 0.25, "snapback": true },
            "limits": { "size_multiple": 16, "reference_size_multiple": 32, "min_side": 64, "max_side": 4096, "max_reference_pixels": 16777216, "max_reference_tokens": 20480, "max_prompt_tokens": 2048 },
            "capabilities": { "text_to_image": true, "image_edit": true, "multiple_source_images": true, "negative_prompt": false, "guidance": false, "snapback": true }
          }
        }
        """
        try modelIndex.write(to: root.appendingPathComponent("model_index.json"), atomically: true, encoding: .utf8)

        let transformerConfig = """
        {
          "_class_name": "Ideogram46Transformer2DModel",
          "adaln_dim": 512, "attention_head_dim": 256, "in_channels": 128,
          "intermediate_size": 12288, "llm_features_dim": 53248,
          "mrope_section": [24, 20, 20], "norm_eps": 1e-5,
          "num_attention_heads": 18, "num_layers": 34, "ref_in_channels": 512, "rope_theta": 5000000
        }
        """
        try transformerConfig.write(to: root.appendingPathComponent("transformer/config.json"), atomically: true, encoding: .utf8)

        let textConfig = """
        {
          "text_config": {
            "attention_bias": false, "head_dim": 128, "hidden_act": "silu",
            "hidden_size": 4096, "intermediate_size": 12288,
            "num_attention_heads": 32, "num_hidden_layers": 36, "num_key_value_heads": 8,
            "rms_norm_eps": 1e-6, "rope_parameters": { "rope_theta": 5000000 }, "vocab_size": 151936
          }
        }
        """
        try textConfig.write(to: root.appendingPathComponent("text_encoder/config.json"), atomically: true, encoding: .utf8)

        let vaeConfig = """
        {
          "_class_name": "AutoencoderKLFlux2",
          "act_fn": "silu", "block_out_channels": [128, 256, 512, 512],
          "in_channels": 3, "latent_channels": 32, "layers_per_block": 2,
          "mid_block_add_attention": true, "norm_num_groups": 32, "out_channels": 3,
          "patch_size": [2, 2], "use_post_quant_conv": true, "use_quant_conv": true
        }
        """
        try vaeConfig.write(to: root.appendingPathComponent("vae/config.json"), atomically: true, encoding: .utf8)

        try "{}".write(to: root.appendingPathComponent("tokenizer/tokenizer.json"), atomically: true, encoding: .utf8)
        try "{}".write(to: root.appendingPathComponent("tokenizer/tokenizer_config.json"), atomically: true, encoding: .utf8)

        let indices: [(String, [String])] = [
            ("transformer", [
                "input_proj.weight", "ref_latent_proj.weight", "llm_cond_proj.weight",
                "embed_image_indicator.weight", "reference_latent_indicator.weight",
                "layers.0.attention.to_q.weight", "layers.33.feed_forward.w3.weight", "final_layer.linear.weight",
            ]),
            ("text_encoder", [
                "embed_tokens.weight", "layers.0.self_attn.q_proj.weight",
                "layers.35.mlp.down_proj.weight", "norm.weight",
            ]),
            ("vae", [
                "encoder.conv_in.weight", "quant_conv.weight", "post_quant_conv.weight",
                "decoder.conv_in.weight", "decoder.conv_out.weight",
            ]),
        ]
        for (comp, keys) in indices {
            var map: [String: String] = [:]
            for k in keys { map[k] = "0.safetensors" }
            let payload = try JSONSerialization.data(withJSONObject: ["weight_map": map])
            try payload.write(to: root.appendingPathComponent("\(comp)/model.safetensors.index.json"))
            // Minimal valid 8-byte safetensors header ("{}" -> length 2)
            let emptyHeader = Data([2, 0, 0, 0, 0, 0, 0, 0, 0x7b, 0x7d])
            try emptyHeader.write(to: root.appendingPathComponent("\(comp)/0.safetensors"))
        }
        return root
    }
}
