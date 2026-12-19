import Foundation
import MLX
@testable import MLXLLM
@testable import MLXLMCommon
import MLXNN
@testable import MLXVLM
import XCTest

final class MuseGlimmer15RuntimeTests: XCTestCase {

    private func makeTinyMuseTextConfig(
        hiddenSize: Int = 64,
        intermediateSize: Int = 128,
        layers: Int = 4,
        slidingWindow: Int = 12,
        vocabSize: Int = 64
    ) throws -> MuseGlimmerTextConfiguration {
        let json: [String: Any] = [
            "model_type": "muse_glimmer_text",
            "hidden_size": hiddenSize,
            "num_hidden_layers": layers,
            "intermediate_size": intermediateSize,
            "num_attention_heads": 4,
            "head_dim": 16,
            "num_key_value_heads": 2,
            "vocab_size": vocabSize,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "sliding_window": slidingWindow,
            "max_position_embeddings": 1024,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
        ]
        let data = try JSONSerialization.data(withJSONObject: json)
        return try JSONDecoder().decode(MuseGlimmerTextConfiguration.self, from: data)
    }

    func testRotatingKVCacheStagedVerifyAndCommitPastWrap() throws {
        MLXRandom.seed(42)
        let window = 12
        let rot = RotatingKVCache(maxSize: window, keep: 0, step: window)

        // Prefill 18 tokens (> window=12) so the ring has wrapped and isTrimmable == false.
        let kPre = MLXRandom.normal([1, 2, 18, 16]).asType(.float32)
        let vPre = MLXRandom.normal([1, 2, 18, 16]).asType(.float32)
        _ = rot.update(keys: kPre, values: vPre)
        eval(rot)
        XCTAssertEqual(rot.offset, 18)
        XCTAssertFalse(rot.isTrimmable)

        // Run staged verify for a 5-row speculative block.
        let q = MLXRandom.normal([1, 4, 5, 16]).asType(.float32)
        let kBlk = MLXRandom.normal([1, 2, 5, 16]).asType(.float32)
        let vBlk = MLXRandom.normal([1, 2, 5, 16]).asType(.float32)
        let scale: Float = pow(16.0, -0.5)

        let stagedOut = rot.stagedVerifyAttention(
            queries: q, keys: kBlk, values: vBlk, scale: scale, slidingWindow: window)
        eval(stagedOut)

        // Ring state must remain untouched during staged verify; trim must be a no-op.
        XCTAssertEqual(rot.offset, 18)
        XCTAssertTrue(rot.hasPendingStagedVerify)
        XCTAssertEqual(rot.trim(3), 0)
        XCTAssertEqual(rot.offset, 18)

        // Verify numerical match against explicit temporal-order causal sliding-window SDPA.
        let (pastK, pastV) = try XCTUnwrap(rot.temporallyOrderedKV())
        let refK = concatenated([pastK, kBlk], axis: 2)
        let refV = concatenated([pastV, vBlk], axis: 2)
        let ctxLen = pastK.dim(2)
        let qPos = (MLXArray(0 ..< 5) + Int32(ctxLen)).reshaped(5, 1)
        let kPos = MLXArray(0 ..< (ctxLen + 5)).reshaped(1, ctxLen + 5)
        let mask = (kPos .<= qPos) .&& ((qPos - kPos) .< Int32(window))
        let refOut = MLXFast.scaledDotProductAttention(
            queries: q, keys: refK, values: refV, scale: scale, mask: .array(mask))
        eval(refOut)

        let maxDiff = MLX.max(MLX.abs(stagedOut - refOut)).item(Float.self)
        XCTAssertLessThan(maxDiff, 1e-4, "Staged ring attention diverged from reference by \(maxDiff)")

        // Commit only the first 3 accepted rows.
        XCTAssertTrue(rot.commitStagedVerify(acceptedInputs: 3))
        XCTAssertFalse(rot.hasPendingStagedVerify)
        XCTAssertEqual(rot.offset, 21)
    }

    func testMuseGlimmerTextDFlash2CaptureStagedVerifyAndPrefillLastRow() throws {
        MLXRandom.seed(7)
        let cfg = try makeTinyMuseTextConfig()
        let model = MuseGlimmerTextModel(cfg)
        eval(model.parameters())

        // 1. Capture parity + PrefillLastRowLogitsScope
        let prompt = MLXArray([Int32](repeating: 3, count: 16)).reshaped(1, 16)
        let c1 = model.newCache()
        let c2 = model.newCache()
        let plainLogits = model(prompt, cache: c1)
        let (capLogits, captured) = model.callAsFunction(prompt, cache: c2, captureLayerIDs: [1, 3])
        eval(plainLogits, capLogits)

        XCTAssertEqual(captured.keys.sorted(), [1, 3])
        XCTAssertEqual(captured[1]?.shape, [1, 16, 64])
        let diff = MLX.max(MLX.abs(plainLogits - capLogits)).item(Float.self)
        XCTAssertLessThan(diff, 1e-4)

        let c3 = model.newCache()
        let lastOnly = PrefillLastRowLogitsScope.$isActive.withValue(true) {
            model(prompt, cache: c3)
        }
        eval(lastOnly)
        XCTAssertEqual(lastOnly.shape, [1, 1, 64])
        let lastDiff = MLX.max(MLX.abs(lastOnly - plainLogits[0..., 15 ..< 16, 0...])).item(Float.self)
        XCTAssertLessThan(lastDiff, 1e-4)

        // 2. Staged verify past slidingWindow=12 (offset=16 > 12 -> RotatingKVCache wrapped!)
        XCTAssertFalse(c2[0].isTrimmable)
        let verifyInput = MLXArray([Int32(4), 5, 6, 7]).reshaped(1, 4)
        let (vLogits, vCap) = NativeMTPVerifierStatePolicy.withVerifierMode("input_capture_staged") {
            model.callAsFunction(verifyInput, cache: c2, captureLayerIDs: [1, 3])
        }
        eval(vLogits)
        XCTAssertEqual(vLogits.shape, [1, 4, 64])
        XCTAssertEqual(vCap[1]?.shape, [1, 4, 64])
        // Sliding layer offset stays 16 while full layer advanced to 20.
        XCTAssertEqual(c2[0].offset, 16)
        XCTAssertEqual(c2[3].offset, 20)

        // Simulate accepting 2 of 4 rows: full layer trims 2, rotating commits 2.
        for layer in c2 where layer.isTrimmable { _ = layer.trim(2) }
        XCTAssertTrue(model.commitStagedVerifiedBlock(cache: c2, acceptedInputs: 2, blockLength: 4))
        XCTAssertEqual(c2[0].offset, 18)
        XCTAssertEqual(c2[3].offset, 18)
        XCTAssertTrue(model.dflash2SupportsTree(cache: c2))
    }

    func testMuseGlimmerReasoningContextAndToolFormatAndVisionConfig() throws {
        // Both 1.0 (`reasoning_strength`) and 1.5 (`reasoning_effort`) keys populated canonically
        let ctxEffort = MuseGlimmerReasoningTemplateContext.apply(
            additionalContext: ["reasoning_effort": "max", "enable_thinking": true],
            modelType: "muse_glimmer")
        XCTAssertEqual(ctxEffort?["reasoning_effort"] as? String, "xhigh")
        XCTAssertEqual(ctxEffort?["reasoning_strength"] as? String, "xhigh")
        XCTAssertNil(ctxEffort?["enable_thinking"])

        let ctxStrength = MuseGlimmerReasoningTemplateContext.apply(
            additionalContext: ["reasoning_strength": "xhigh"],
            modelType: "muse_glimmer")
        XCTAssertEqual(cacheScopeSalt(from: ctxEffort), cacheScopeSalt(from: ctxStrength))

        let ctxOff = MuseGlimmerReasoningTemplateContext.apply(
            additionalContext: ["reasoning_effort": "minimal"],
            modelType: "muse_glimmer")
        XCTAssertEqual(ctxOff?["reasoning_effort"] as? String, "low")
        XCTAssertEqual(ctxOff?["reasoning_strength"] as? String, "low")

        // Tool format fallback for non-JANG MuseGlimmer
        XCTAssertEqual(ToolCallFormat.infer(from: "muse_glimmer"), .atem)

        // Non-conforming model rejected cleanly by unservableReason instead of crashing
        struct DummyModel {}
        XCTAssertNotNil(
            DFlash2TokenIterator.unservableReason(GenerateParameters(), input: nil, model: DummyModel()))

        // 1.5 vision config decodes use_ij_pos_encoding & video_compression_ratio
        let vJSON = """
        {"hidden_size": 1536, "use_ij_pos_encoding": true, "video_compression_ratio": 4}
        """
        let vCfg = try JSONDecoder().decode(
            MuseGlimmerVisionConfiguration.self, from: Data(vJSON.utf8))
        XCTAssertTrue(vCfg.useIJPosEncoding)
        XCTAssertEqual(vCfg.videoCompressionRatio, 4)
    }

    func testMuseGlimmerJANGHConfigurationPartitionAdmitsVLMAndText() throws {
        let jangtq: [String: Any] = [
            "version": 2,
            "packing": "lsb-bitstream",
            "scale_dtype": "float16",
            "rotation": "hadamard32",
            "codebook_family": "odd-cubic",
            "codebooks": [
                "2": [
                    "alpha": 0.8929999999999999,
                    "beta": 0.05065,
                    "levels": [
                        -1.5104438066482544,
                        -0.4528312385082245,
                        0.4528312385082245,
                        1.5104438066482544,
                    ],
                ]
            ],
        ]
        let vlmPlan: [String: Any] = [
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
            "language_model.model.layers.0.mlp.gate_proj": ["bits": 2, "rotation": "hadamard32", "mode": "jangtq2"],
            "language_model.model.layers.0.mlp.up_proj": ["bits": 2, "rotation": "hadamard32", "mode": "jangtq2"],
            "language_model.model.layers.0.mlp.down_proj": ["bits": 2, "rotation": "hadamard32", "mode": "jangtq2"],
        ]
        let vlmConfig: [String: Any] = [
            "model_type": "muse_glimmer",
            "quantization": vlmPlan,
            "quantization_config": vlmPlan,
            "jangtq": jangtq,
        ]
        let sidecar: [String: Any] = [
            "format": "jangtq2",
            "format_version": 2,
            "jangtq": jangtq,
            "quantization_summary": ["profile": "JANGH2"],
        ]
        let vlmPartition = try JANGHConfigurationPartition(
            configuration: JSONSerialization.data(withJSONObject: vlmConfig),
            sidecar: JSONSerialization.data(withJSONObject: sidecar))
        XCTAssertEqual(vlmPartition.modelType, "muse_glimmer")
        XCTAssertEqual(vlmPartition.customModules.count, 3)

        let textPlan: [String: Any] = [
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
            "model.layers.0.mlp.gate_proj": ["bits": 2, "rotation": "hadamard32", "mode": "jangtq2"],
            "model.layers.0.mlp.up_proj": ["bits": 2, "rotation": "hadamard32", "mode": "jangtq2"],
            "model.layers.0.mlp.down_proj": ["bits": 2, "rotation": "hadamard32", "mode": "jangtq2"],
        ]
        let textConfig: [String: Any] = [
            "model_type": "muse_glimmer_text",
            "quantization": textPlan,
            "quantization_config": textPlan,
            "jangtq": jangtq,
        ]
        let textPartition = try JANGHConfigurationPartition(
            configuration: JSONSerialization.data(withJSONObject: textConfig),
            sidecar: JSONSerialization.data(withJSONObject: sidecar))
        XCTAssertEqual(textPartition.modelType, "muse_glimmer_text")
        XCTAssertEqual(textPartition.customModules.count, 3)
    }
}
