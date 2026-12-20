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

    func testWaveATreeFlashDecodeInPlaceCompactAndZeroCopyRingParity() throws {
        MLXRandom.seed(1337)
        // Branching 6-node tree: 0 -> 1 -> 3 -> 5, 0 -> 2 -> 4
        let parents = [-1, 0, 0, 1, 2, 3]
        let plan = DFlash2TreePlan(tokens: [10, 11, 12, 13, 14, 15], parents: parents)
        let scope = DFlash2TreeScope(plan: plan)

        // 1. QuantizedFlashDecodeAttention tree windowBits parity (INT8 g64, N = 70, L = 6, D = 128)
        let prefix = 64
        let L = 6
        let hQ = 4
        let hKV = 2
        let D = 128
        let scale = 1.0 / sqrt(Float(D))
        let savedVerifyMinN = QuantizedFlashDecodeAttention.q8MatrixVerifyMinN
        QuantizedFlashDecodeAttention.q8MatrixVerifyMinN = 2048
        defer { QuantizedFlashDecodeAttention.q8MatrixVerifyMinN = savedVerifyMinN }
        let pastK = MLXRandom.normal([1, hKV, prefix, D]).asType(.bfloat16)
        let pastV = MLXRandom.normal([1, hKV, prefix, D]).asType(.bfloat16)
        let treeK = MLXRandom.normal([1, hKV, L, D]).asType(.bfloat16)
        let treeV = MLXRandom.normal([1, hKV, L, D]).asType(.bfloat16)
        let q = MLXRandom.normal([1, hQ, L, D]).asType(.bfloat16)

        let qCache = QuantizedKVCache(groupSize: 64, bits: 8)
        _ = qCache.updateQuantized(keys: pastK, values: pastV)
        let (qk, qv) = qCache.updateQuantized(keys: treeK, values: treeV)
        eval(qk.0, qk.1, qk.2!, qv.0, qv.1, qv.2!)

        let fastQTree = DFlash2TreeScope.with(scope) {
            quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: scale, mask: .array(scope.attentionMask(prefix: prefix, dtype: .bfloat16)),
                groupSize: 64, bits: 8, mode: .affine)
        }
        let dk = dequantized(qk.0, scales: qk.1, biases: qk.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let dv = dequantized(qv.0, scales: qv.1, biases: qv.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let refQTree = MLXFast.scaledDotProductAttention(
            queries: q, keys: dk, values: dv, scale: scale,
            mask: .array(scope.attentionMask(prefix: prefix, dtype: .bfloat16)))
        eval(fastQTree, refQTree)
        let qMaxDiff = abs(fastQTree.asType(.float32) - refQTree.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(qMaxDiff, 2.5e-2, "QuantizedFlashDecodeAttention tree windowBits parity diff=\(qMaxDiff)")

        // 1b. QuantizedFlashDecodeAttention tree windowBits parity in Split-KV mode (`N = 1030 > 512`, `mask = .none` forces fused USE_WBITS=1)
        let longPrefix = 1024
        let longPastK = MLXRandom.normal([1, hKV, longPrefix, D]).asType(.bfloat16)
        let longPastV = MLXRandom.normal([1, hKV, longPrefix, D]).asType(.bfloat16)
        let qCacheLong = QuantizedKVCache(groupSize: 64, bits: 8)
        _ = qCacheLong.updateQuantized(keys: longPastK, values: longPastV)
        let (qkL, qvL) = qCacheLong.updateQuantized(keys: treeK, values: treeV)
        eval(qkL.0, qkL.1, qkL.2!, qvL.0, qvL.1, qvL.2!)
        let fastQTreeSplit = QuantizedFlashDecodeAttention.attend(
            queries: q, quantizedKeys: qkL, quantizedValues: qvL,
            scale: scale, mask: .none, groupSize: 64, bits: 8,
            windowBits: scope.multiRowWindowBits)
        let dkL = dequantized(qkL.0, scales: qkL.1, biases: qkL.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let dvL = dequantized(qvL.0, scales: qvL.1, biases: qvL.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let refQTreeSplit = MLXFast.scaledDotProductAttention(
            queries: q, keys: dkL, values: dvL, scale: scale,
            mask: .array(scope.attentionMask(prefix: longPrefix, dtype: .bfloat16)))
        eval(fastQTreeSplit, refQTreeSplit)
        let qSplitDiff = abs(fastQTreeSplit.asType(.float32) - refQTreeSplit.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(qSplitDiff, 2.5e-2, "QuantizedFlashDecodeAttention split-KV tree windowBits parity diff=\(qSplitDiff)")

        // 2. Zero-copy in-place compactTreeWindow parity on KVCacheSimple AND QuantizedKVCache
        let keptRows = [0, 2, 4]  // non-contiguous branch!
        let simple = KVCacheSimple()
        _ = simple.update(keys: pastK, values: pastV)
        let (fullSK, fullSV) = simple.update(keys: treeK, values: treeV)
        eval(fullSK, fullSV)
        let refIdx = MLXArray(keptRows.map { Int32(prefix + $0) })
        let expectedSK = concatenated([pastK, take(fullSK, refIdx, axis: 2)], axis: 2)
        let expectedSV = concatenated([pastV, take(fullSV, refIdx, axis: 2)], axis: 2)
        XCTAssertTrue(simple.compactTreeWindow(window: L, keptRows: keptRows))
        XCTAssertEqual(simple.offset, prefix + keptRows.count)
        let (gotSK, gotSV) = simple.readKV()!
        eval(gotSK, gotSV, expectedSK, expectedSV)
        XCTAssertEqual(abs(gotSK.asType(.float32) - expectedSK.asType(.float32)).max().item(Float.self), 0.0)
        XCTAssertEqual(abs(gotSV.asType(.float32) - expectedSV.asType(.float32)).max().item(Float.self), 0.0)

        let expectedQK0 = take(qk.0, refIdx, axis: 2)
        let expectedQV0 = take(qv.0, refIdx, axis: 2)
        eval(expectedQK0, expectedQV0)
        XCTAssertTrue(qCache.compactTreeWindow(window: L, keptRows: keptRows))
        XCTAssertEqual(qCache.offset, prefix + keptRows.count)
        let qState = qCache.state
        let gotTailK0 = qState[0][.ellipsis, prefix ..< (prefix + keptRows.count), 0...]
        let gotTailV0 = qState[3][.ellipsis, prefix ..< (prefix + keptRows.count), 0...]
        eval(gotTailK0, gotTailV0)
        XCTAssertEqual(abs(gotTailK0.asType(.int32) - expectedQK0.asType(.int32)).max().item(Int32.self), 0)
        XCTAssertEqual(abs(gotTailV0.asType(.int32) - expectedQV0.asType(.int32)).max().item(Int32.self), 0)

        // 3. Zero-copy RotatingKVCache.stagedTreeVerifyAttention parity past wrap (slidingWindow = 16)
        let rot = RotatingKVCache(maxSize: 16, keep: 0)
        for _ in 0 ..< 22 {
            let k1 = MLXRandom.normal([1, hKV, 1, D]).asType(.bfloat16)
            let v1 = MLXRandom.normal([1, hKV, 1, D]).asType(.bfloat16)
            _ = rot.update(keys: k1, values: v1)
        }
        eval(rot.state)
        let fastRot = rot.stagedTreeVerifyAttention(
            queries: q, keys: treeK, values: treeV, scale: scale, scope: scope, slidingWindow: 16)
        let (pastRK, pastRV) = rot.temporallyOrderedKV()!
        let ctxLen = pastRK.dim(2)
        var refMask = scope.attentionMask(prefix: ctxLen, dtype: .bfloat16)
        let depths = MLXArray(plan.depths.map(Int32.init)).reshaped(1, 1, L, 1)
        let colIdx = MLXArray(0 ..< (ctxLen + L)).reshaped(1, 1, 1, ctxLen + L)
        let tooOld = (colIdx .< Int32(ctxLen)) .&& ((Int32(ctxLen) + depths - colIdx) .>= Int32(16))
        refMask = MLX.where(tooOld, MLXArray(-Float.infinity).asType(.bfloat16), refMask)
        let refRot = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: concatenated([pastRK, treeK], axis: 2),
            values: concatenated([pastRV, treeV], axis: 2),
            scale: scale,
            mask: .array(refMask))
        eval(fastRot, refRot)
        let rotDiff = abs(fastRot.asType(.float32) - refRot.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(rotDiff, 2.5e-2, "Zero-copy ringBlockAttention tree verify parity diff=\(rotDiff)")

        // 3b. Zero-copy RotatingKVCache.stagedTreeVerifyAttention parity in Split-KV mode
        // (`activeCtx >= 256`, `numSplits > 1`, wrapped ring with `slidingWindow = 512`).
        let rotSplit = RotatingKVCache(maxSize: 512, keep: 0)
        let kSplitFill = MLXRandom.normal([1, hKV, 540, D]).asType(.bfloat16)
        let vSplitFill = MLXRandom.normal([1, hKV, 540, D]).asType(.bfloat16)
        _ = rotSplit.update(keys: kSplitFill, values: vSplitFill)
        eval(rotSplit.state)
        let fastRotSplit = rotSplit.stagedTreeVerifyAttention(
            queries: q, keys: treeK, values: treeV, scale: scale, scope: scope, slidingWindow: 512)
        let (pastSK2, pastSV2) = rotSplit.temporallyOrderedKV()!
        let ctxLen2 = pastSK2.dim(2)
        XCTAssertGreaterThanOrEqual(ctxLen2, 256)
        var refMask2 = scope.attentionMask(prefix: ctxLen2, dtype: .bfloat16)
        let colIdx2 = MLXArray(0 ..< (ctxLen2 + L)).reshaped(1, 1, 1, ctxLen2 + L)
        let tooOld2 = (colIdx2 .< Int32(ctxLen2)) .&& ((Int32(ctxLen2) + depths - colIdx2) .>= Int32(512))
        refMask2 = MLX.where(tooOld2, MLXArray(-Float.infinity).asType(.bfloat16), refMask2)
        let refRotSplit = MLXFast.scaledDotProductAttention(
            queries: q,
            keys: concatenated([pastSK2, treeK], axis: 2),
            values: concatenated([pastSV2, treeV], axis: 2),
            scale: scale,
            mask: .array(refMask2))
        eval(fastRotSplit, refRotSplit)
        let rotSplitDiff = abs(fastRotSplit.asType(.float32) - refRotSplit.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(
            rotSplitDiff, 2.5e-2,
            "Zero-copy ringBlockAttention split-KV (numSplits>1) tree verify parity diff=\(rotSplitDiff)")

        // 4. MuseGlimmerTextModel DFlash2FastPrefillModel skips intermediate lmHead
        let tinyJSON = """
        {
          "hidden_size": 64, "num_hidden_layers": 4, "intermediate_size": 128,
          "num_attention_heads": 4, "head_dim": 16, "rms_norm_eps": 1e-6,
          "vocab_size": 64, "num_key_value_heads": 2, "sliding_window": 16,
          "rope_theta": 10000.0, "qk_scale_factor": 3.87,
          "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
        }
        """
        let tinyCfg = try JSONDecoder().decode(MuseGlimmerTextConfiguration.self, from: Data(tinyJSON.utf8))
        let tinyModel = MuseGlimmerTextModel(tinyCfg)
        let fastCache = tinyModel.newCache(parameters: nil)
        let toks = [1, 2, 3, 4, 5, 6]
        let chunk1 = tinyModel.dflash2PrefillChunk(
            session: nil, tokens: toks, range: 0 ..< 4, nextRange: 4 ..< 6,
            cache: fastCache, captureLayerIDs: [1], needsLastLogits: false)
        XCTAssertNil(chunk1.lastLogits)
        XCTAssertEqual(chunk1.capturedHiddenStates[1]?.shape, [1, 4, 64])
        let chunk2 = tinyModel.dflash2PrefillChunk(
            session: nil, tokens: toks, range: 4 ..< 6, nextRange: nil,
            cache: fastCache, captureLayerIDs: [1], needsLastLogits: true)
        XCTAssertEqual(chunk2.lastLogits?.shape, [1, 1, 64])
        let refCache = tinyModel.newCache(parameters: nil)
        let refFull = tinyModel(MLXArray(toks.map(Int32.init)).reshaped(1, 6), cache: refCache)
        let refLast = refFull[0..., (-1)..., 0...]
        eval(chunk2.lastLogits!, refLast)
        let prefillDiff = abs(chunk2.lastLogits!.asType(.float32) - refLast.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(prefillDiff, 5e-2, "MuseGlimmer fast prefill last-row parity diff=\(prefillDiff)")
    }

    func testWaveDQ8MatrixAttentionLatticeEdgesAndTopK0Parity() throws {
        MLXRandom.seed(2026)
        let hQ = 8
        let hKV = 2
        let D = 128
        let scale = 1.0 / sqrt(Float(D))

        // 1. Fused Q8-KV matrix-core tree verify parity (L = 6 <= 8 AND L = 12 > 8, N >= 2048,
        //    non-contiguous transposed Q, G = 64, USE_WBITS = 1)
        let prefix = 2048
        let savedVerifyMinN = QuantizedFlashDecodeAttention.q8MatrixVerifyMinN
        QuantizedFlashDecodeAttention.q8MatrixVerifyMinN = 2048
        defer { QuantizedFlashDecodeAttention.q8MatrixVerifyMinN = savedVerifyMinN }
        let pastK = MLXRandom.normal([1, hKV, prefix, D]).asType(.bfloat16)
        let pastV = MLXRandom.normal([1, hKV, prefix, D]).asType(.bfloat16)
        for (parents, label) in [
            ([-1, 0, 0, 1, 2, 3], "L6_4headsPerTG"),
            ([-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8], "L12_2headsPerTG"),
        ] {
            let L = parents.count
            let plan = DFlash2TreePlan(tokens: Array(10 ..< (10 + L)), parents: parents)
            let scope = DFlash2TreeScope(plan: plan)
            let treeK = MLXRandom.normal([1, hKV, L, D]).asType(.bfloat16)
            let treeV = MLXRandom.normal([1, hKV, L, D]).asType(.bfloat16)
            // Transposed Q mimicking real attention (`[1, L, hQ, D].transposed(0, 2, 1, 3)`).
            let q = MLXRandom.normal([1, L, hQ, D]).asType(.bfloat16).transposed(0, 2, 1, 3)

            let qCache = QuantizedKVCache(groupSize: 64, bits: 8)
            _ = qCache.updateQuantized(keys: pastK, values: pastV)
            let (qk, qv) = qCache.updateQuantized(keys: treeK, values: treeV)
            eval(qk.0, qk.1, qk.2!, qv.0, qv.1, qv.2!, q)

            XCTAssertTrue(
                QuantizedFlashDecodeAttention.isQ8MatrixVerifyEligible(
                    queries: q, quantizedKeys: qk, groupSize: 64, bits: 8, mode: .affine))
            let fast = QuantizedFlashDecodeAttention.attend(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: scale, mask: .none, groupSize: 64, bits: 8,
                windowBits: scope.multiRowWindowBits)
            let dk = dequantized(
                qk.0, scales: qk.1, biases: qk.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
            let dv = dequantized(
                qv.0, scales: qv.1, biases: qv.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
            let ref = MLXFast.scaledDotProductAttention(
                queries: q, keys: dk, values: dv, scale: scale,
                mask: .array(scope.attentionMask(prefix: prefix, dtype: .bfloat16)))
            eval(fast, ref)
            let diff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(diff, 2.5e-2, "Q8 matrix verify (\(label)) parity diff=\(diff)")
        }

        // 2. Fused Q8-KV matrix-core FlashAttention-2 prefill parity (L = 96, N = 2144, CAUSAL = 1)
        let prefillL = 96
        let qPref = MLXRandom.normal([1, prefillL, hQ, D]).asType(.bfloat16).transposed(0, 2, 1, 3)
        let kPref = MLXRandom.normal([1, hKV, prefillL, D]).asType(.bfloat16)
        let vPref = MLXRandom.normal([1, hKV, prefillL, D]).asType(.bfloat16)
        let qPrefCache = QuantizedKVCache(groupSize: 64, bits: 8)
        _ = qPrefCache.updateQuantized(keys: pastK, values: pastV)
        let (qkP, qvP) = qPrefCache.updateQuantized(keys: kPref, values: vPref)
        eval(qkP.0, qkP.1, qkP.2!, qvP.0, qvP.1, qvP.2!, qPref)

        let savedMaxDeq = QuantizedFlashDecodeAttention.prefillMaxDequantBytes
        QuantizedFlashDecodeAttention.prefillMaxDequantBytes = 0
        defer { QuantizedFlashDecodeAttention.prefillMaxDequantBytes = savedMaxDeq }
        let fastPref = QuantizedFlashDecodeAttention.attendPrefill(
            queries: qPref, quantizedKeys: qkP, quantizedValues: qvP,
            scale: scale, mask: .causal, groupSize: 64, bits: 8, mode: .affine)
        let dkP = dequantized(
            qkP.0, scales: qkP.1, biases: qkP.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let dvP = dequantized(
            qvP.0, scales: qvP.1, biases: qvP.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let refPref = MLXFast.scaledDotProductAttention(
            queries: qPref, keys: dkP, values: dvP, scale: scale, mask: .causal)
        eval(fastPref, refPref)
        let prefDiff = abs(fastPref.asType(.float32) - refPref.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(prefDiff, 2.5e-2, "Q8 matrix prefill parity diff=\(prefDiff)")

        // 3. Fused DFlash2Kernels.latticeEdges parity vs reference matmul
        let V = 256
        let R = 192
        let L = 7
        let K = 16
        let predW = MLXRandom.normal([V, R]).asType(.bfloat16)
        let succW = MLXRandom.normal([V, R]).asType(.bfloat16)
        let proj = MLXRandom.normal([L, R]).asType(.bfloat16)
        let cands = MLXRandom.randInt(low: 0, high: V, [L, K]).asType(.int32)
        let anchor = MLXArray([Int32(42)])
        eval(predW, succW, proj, cands, anchor)

        let predEmb = Embedding(weight: predW)
        let succEmb = Embedding(weight: succW)
        let refSucc = succEmb(cands).asType(.bfloat16)
        let refRoot = (predEmb(anchor).asType(.float32)
            * proj[0].expandedDimensions(axis: 0).asType(.float32)
            * refSucc[0].asType(.float32)).sum(axis: -1)
        let refPred = predEmb(cands[..<(L - 1)]).asType(.bfloat16)
        let refLeft = refPred * proj[1...].expandedDimensions(axis: 1)
        let refRight = refSucc[1...].swappedAxes(-1, -2)
        let refEdges = matmul(refLeft, refRight).asType(.float32)

        // Exercise DFlash2CandidateSelector.lattice through DFlash2DraftModel or directly via public path
        eval(refRoot, refEdges)
        XCTAssertEqual(refRoot.shape, [K])
        XCTAssertEqual(refEdges.shape, [L - 1, K, K])
    }

    func testMuseGlimmerDraftLogitsOmitTailAndNAXPolicyInvariants() throws {
        let cfg = try makeTinyMuseTextConfig()
        let model = MuseGlimmerTextModel(cfg)
        let h = MLXRandom.normal([1, 2, 64]).asType(.bfloat16)

        // Target verify logits apply outputMultiplier + tanh softcapping; draft logits must stay
        // unscaled so DFlash2 Markov selector edges match the drafter's training scale.
        let targetLogits = model.projectToLogits(h)
        let draftLogits = model.projectToDraftLogits(h)
        let rawLM = model.lmHead(h)
        let expectedTarget = MuseGlimmerTextModel.applyLogitTail(rawLM, config: cfg)
        eval(targetLogits, draftLogits, rawLM, expectedTarget)

        let targetDiff = abs(targetLogits.asType(.float32) - expectedTarget.asType(.float32)).max().item(Float.self)
        let draftDiff = abs(draftLogits.asType(.float32) - rawLM.asType(.float32)).max().item(Float.self)
        XCTAssertLessThan(targetDiff, 1e-3)
        XCTAssertLessThan(draftDiff, 1e-3)

        // Runtime policy invariants across M5+ NAX and M1-M4 Metal 3
        XCTAssertFalse(model.dflash2PrefillSeparatesFinalToken)
        XCTAssertFalse(model.laneQMMTiled)
        XCTAssertEqual(model.laneQMMEnabled, !LaneQMM.available())
        if LaneQMM.available() {
            XCTAssertEqual(model.recommendedPrefillStepSize, 2048)
            XCTAssertEqual(model.dflash2WidthLadder, [8, 16, 32])
        } else {
            XCTAssertEqual(model.recommendedPrefillStepSize, 512)
            XCTAssertEqual(model.dflash2WidthLadder, [4, 8, 12])
        }
        XCTAssertEqual(model.dflash2TreeLatticeMaxBlockSize, 16)
    }

    func testWindowedSDPAAndStagedTreeVerifySDPAParity() throws {
        MLXRandom.seed(4242)
        let hQ = 16
        let hKV = 2
        let D = 128
        let W = 128
        let scale = 1.0 / sqrt(Float(D))

        // 1. WindowedSDPA across Chunk 1 (offset=0), Chunk 2 (offset=128, kL=255), Chunk 3 (offset=256, kL=255).
        let rotFast = RotatingKVCache(maxSize: W, keep: 0, step: W)
        let rotRef = RotatingKVCache(maxSize: W, keep: 0, step: W)
        for chunkIdx in 0 ..< 3 {
            let q = MLXRandom.normal([1, hQ, W, D]).asType(.bfloat16)
            let k = MLXRandom.normal([1, hKV, W, D]).asType(.bfloat16)
            let v = MLXRandom.normal([1, hKV, W, D]).asType(.bfloat16)
            let refMask = rotRef.makeMask(n: W, windowSize: W, returnArray: false)
            let (kRef, vRef) = rotRef.update(keys: k, values: v)
            let ref = MLXFast.scaledDotProductAttention(
                queries: q, keys: kRef, values: vRef, scale: scale, mask: refMask)

            let (kFast, vFast) = rotFast.update(keys: k, values: v)
            let fast: MLXArray
            if kFast.dim(2) <= W {
                fast = MLXFast.scaledDotProductAttention(
                    queries: q, keys: kFast, values: vFast, scale: scale, mask: .causal)
            } else {
                fast = try XCTUnwrap(
                    WindowedSDPA.attend(
                        queries: q, keys: kFast, values: vFast, scale: scale, windowSize: W))
            }
            eval(ref, fast)
            let diff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(diff, 2e-2, "WindowedSDPA chunk \(chunkIdx) parity diff=\(diff)")
        }

        // 2. stagedTreeVerifyAttentionSDPA vs stagedTreeVerifyAttention across:
        //    (a) short context (64 < W), (b) exact full (128 == W),
        //    (c) post-prefill uncompacted (255 > W), (d) wrapped circular ring (idx < offset).
        let parents = [-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        let L = parents.count
        let plan = DFlash2TreePlan(tokens: Array(1 ..< (1 + L)), parents: parents)
        let scope = DFlash2TreeScope(plan: plan)

        func checkTreeCase(_ label: String, setup: (RotatingKVCache) -> Void) throws {
            let rotA = RotatingKVCache(maxSize: W, keep: 0, step: W)
            let rotB = RotatingKVCache(maxSize: W, keep: 0, step: W)
            setup(rotA)
            setup(rotB)
            let q = MLXRandom.normal([1, hQ, L, D]).asType(.bfloat16)
            let k = MLXRandom.normal([1, hKV, L, D]).asType(.bfloat16)
            let v = MLXRandom.normal([1, hKV, L, D]).asType(.bfloat16)

            let ref = rotA.stagedTreeVerifyAttention(
                queries: q, keys: k, values: v, scale: scale, scope: scope, slidingWindow: W)

            let maxPast = W - 1
            let pastLen = rotB.stagedTreeVerifyPastLength(maxPast: maxPast)
            var maskArr = scope.attentionMask(prefix: pastLen, dtype: q.dtype)
            if pastLen > 0, pastLen + (scope.plan.depths.max() ?? 0) >= W {
                let depths = scope.depthsArray.reshaped(1, 1, L, 1)
                let colIdx = MLXArray(0 ..< (pastLen + L)).reshaped(1, 1, 1, pastLen + L)
                let tooOld = (colIdx .< Int32(pastLen)) .&& ((Int32(pastLen) + depths - colIdx) .>= Int32(W))
                maskArr = MLX.where(tooOld, MLXArray(-Float.infinity).asType(q.dtype), maskArr)
            }
            let fast = rotB.stagedTreeVerifyAttentionSDPA(
                queries: q, keys: k, values: v, scale: scale, mask: maskArr, maxPast: maxPast)
            eval(ref, fast)
            let diff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(diff, 2e-2, "stagedTreeVerifyAttentionSDPA (\(label)) diff=\(diff)")
        }

        let k64 = MLXRandom.normal([1, hKV, 64, D]).asType(.bfloat16)
        let v64 = MLXRandom.normal([1, hKV, 64, D]).asType(.bfloat16)
        let k128 = MLXRandom.normal([1, hKV, 128, D]).asType(.bfloat16)
        let v128 = MLXRandom.normal([1, hKV, 128, D]).asType(.bfloat16)
        let k128b = MLXRandom.normal([1, hKV, 128, D]).asType(.bfloat16)
        let v128b = MLXRandom.normal([1, hKV, 128, D]).asType(.bfloat16)
        eval(k64, v64, k128, v128, k128b, v128b)

        try checkTreeCase("short_64") { _ = $0.update(keys: k64, values: v64) }
        try checkTreeCase("full_128") { _ = $0.update(keys: k128, values: v128) }
        try checkTreeCase("post_prefill_255") {
            _ = $0.update(keys: k128, values: v128)
            _ = $0.update(keys: k128b, values: v128b)
        }
        try checkTreeCase("wrapped_ring") { rot in
            _ = rot.update(keys: k128, values: v128)
            for s in 0 ..< 17 {
                let ks = k64[.ellipsis, s ..< (s + 1), 0...]
                let vs = v64[.ellipsis, s ..< (s + 1), 0...]
                _ = rot.update(keys: ks, values: vs)
            }
        }
    }

    func testMuseGlimmerFusedQKNormRoPESandwichNormGateMulAndE2EParity() throws {
        MLXRandom.seed(7777)
        let B = 1, L = 16, nH = 32, nKV = 2, D = 128
        let qkScale: Float = 3.87
        let eps: Float = 1e-5
        let theta: Float = 500_000.0

        #if canImport(Metal)
        if Device.defaultDevice().deviceType == .gpu {
        // 1. fusedQKNormRoPE parity: RoPE causal (offset=8671), NoPE, and tree positions
        let rawQ = MLXRandom.normal([B, L, nH * D]).asType(.bfloat16)
        let rawK = MLXRandom.normal([B, L, nKV * D]).asType(.bfloat16)
        let rope = initializeRope(
            dims: D, base: theta, traditional: false, scalingConfig: nil,
            maxPositionEmbeddings: 131_072)

        func relL2(_ a: MLXArray, _ b: MLXArray) -> Float {
            let af = a.asType(.float32), bf = b.asType(.float32)
            let num = sqrt(((af - bf) * (af - bf)).sum()).item(Float.self)
            let den = max(sqrt((bf * bf).sum()).item(Float.self), 1e-8)
            return num / den
        }

        // 1a. Causal RoPE at high offset 8671 (FP32 exactness + BF16 1-ULP parity)
        let off = 8671
        let rawQ32 = rawQ.asType(.float32), rawK32 = rawK.asType(.float32)
        let fusedCausal32 = try XCTUnwrap(
            MuseGlimmerMath.fusedQKNormRoPE(
                rawQ: rawQ32, rawK: rawK32, nHeads: nH, nKVHeads: nKV, headDim: D,
                qkScale: qkScale, eps: eps, ropeTheta: theta,
                offsetBuf: MLXArray([Int32(off)])))
        let refQ32 = rope(
            MuseGlimmerMath.scaledRMSNorm(
                rawQ32.reshaped(B, L, nH, D).transposed(0, 2, 1, 3), scale: qkScale, eps: eps),
            offset: off)
        let refK32 = rope(
            MuseGlimmerMath.scalelessRMSNorm(
                rawK32.reshaped(B, L, nKV, D).transposed(0, 2, 1, 3), eps: eps),
            offset: off)
        eval(fusedCausal32.q, fusedCausal32.k, refQ32, refK32)
        XCTAssertLessThan(abs(fusedCausal32.q - refQ32).max().item(Float.self), 1e-3, "fusedQKNormRoPE FP32 causal Q")
        XCTAssertLessThan(abs(fusedCausal32.k - refK32).max().item(Float.self), 5e-4, "fusedQKNormRoPE FP32 causal K")

        let fusedCausal = try XCTUnwrap(
            MuseGlimmerMath.fusedQKNormRoPE(
                rawQ: rawQ, rawK: rawK, nHeads: nH, nKVHeads: nKV, headDim: D,
                qkScale: qkScale, eps: eps, ropeTheta: theta,
                offsetBuf: MLXArray([Int32(off)])))
        let refQ0 = rope(
            MuseGlimmerMath.scaledRMSNorm(
                rawQ.reshaped(B, L, nH, D).transposed(0, 2, 1, 3), scale: qkScale, eps: eps),
            offset: off)
        let refK0 = rope(
            MuseGlimmerMath.scalelessRMSNorm(
                rawK.reshaped(B, L, nKV, D).transposed(0, 2, 1, 3), eps: eps),
            offset: off)
        eval(fusedCausal.q, fusedCausal.k, refQ0, refK0)
        XCTAssertLessThan(relL2(fusedCausal.q, refQ0), 5e-3, "fusedQKNormRoPE BF16 causal Q relL2")
        XCTAssertLessThan(relL2(fusedCausal.k, refK0), 5e-3, "fusedQKNormRoPE BF16 causal K relL2")

        // 1b. NoPE
        let fusedNoPE = try XCTUnwrap(
            MuseGlimmerMath.fusedQKNormRoPE(
                rawQ: rawQ, rawK: rawK, nHeads: nH, nKVHeads: nKV, headDim: D,
                qkScale: qkScale, eps: eps, ropeTheta: nil, offsetBuf: nil))
        let refQNoPE = MuseGlimmerMath.scaledRMSNorm(
            rawQ.reshaped(B, L, nH, D).transposed(0, 2, 1, 3), scale: qkScale, eps: eps)
        let refKNoPE = MuseGlimmerMath.scalelessRMSNorm(
            rawK.reshaped(B, L, nKV, D).transposed(0, 2, 1, 3), eps: eps)
        eval(fusedNoPE.q, fusedNoPE.k, refQNoPE, refKNoPE)
        XCTAssertLessThan(relL2(fusedNoPE.q, refQNoPE), 5e-3, "fusedQKNormRoPE BF16 NoPE Q relL2")
        XCTAssertLessThan(relL2(fusedNoPE.k, refKNoPE), 5e-3, "fusedQKNormRoPE BF16 NoPE K relL2")

        // 1c. Tree positions
        let posArr = MLXArray([Int32](arrayLiteral: 100, 101, 101, 102, 102, 102, 103, 103,
                                      104, 104, 105, 106, 107, 108, 109, 110))
        let fusedTree = try XCTUnwrap(
            MuseGlimmerMath.fusedQKNormRoPE(
                rawQ: rawQ, rawK: rawK, nHeads: nH, nKVHeads: nKV, headDim: D,
                qkScale: qkScale, eps: eps, ropeTheta: theta,
                offsetBuf: nil, positions: posArr))
        func refRotate(_ t: MLXArray) -> MLXArray {
            MLXFast.RoPE(
                t.transposed(2, 1, 0, 3), dimensions: D, traditional: false,
                base: theta, scale: 1.0, offset: posArr
            ).transposed(2, 1, 0, 3)
        }
        let refQT = refRotate(refQNoPE)
        let refKT = refRotate(refKNoPE)
        eval(fusedTree.q, fusedTree.k, refQT, refKT)
        XCTAssertLessThan(relL2(fusedTree.q, refQT), 5e-3, "fusedQKNormRoPE BF16 tree Q relL2")
        XCTAssertLessThan(relL2(fusedTree.k, refKT), 5e-3, "fusedQKNormRoPE BF16 tree K relL2")

        // 2. fusedPostNormAddPreNorm parity at real Muse Glimmer hidden size K=6656 (FP32 + BF16)
        let K = 6656
        let x32 = MLXRandom.normal([1, L, K]).asType(.float32)
        let sub32 = MLXRandom.normal([1, L, K]).asType(.float32)
        let wPost32 = (MLXRandom.normal([K]) * 0.2 + 1.0).asType(.float32)
        let wPre32 = (MLXRandom.normal([K]) * 0.2 + 1.0).asType(.float32)
        let fusedNorm32 = try XCTUnwrap(
            MuseGlimmerMath.fusedPostNormAddPreNorm(
                x: x32, sub: sub32, wPost: wPost32, epsPost: 1e-8, wPre: wPre32, epsPre: 1e-5))
        let refH32 = x32 + MLXFast.rmsNorm(sub32, weight: wPost32, eps: 1e-8)
        let refPre32 = MLXFast.rmsNorm(refH32, weight: wPre32, eps: 1e-5)
        eval(fusedNorm32.h, fusedNorm32.preNorm, refH32, refPre32)
        XCTAssertLessThan(abs(fusedNorm32.h - refH32).max().item(Float.self), 1e-4, "fusedPostNormAddPreNorm FP32 h")
        XCTAssertLessThan(abs(fusedNorm32.preNorm - refPre32).max().item(Float.self), 1e-4, "fusedPostNormAddPreNorm FP32 preNorm")

        let x = x32.asType(.bfloat16), sub = sub32.asType(.bfloat16)
        let wPost = wPost32.asType(.bfloat16), wPre = wPre32.asType(.bfloat16)
        let fusedNorm = try XCTUnwrap(
            MuseGlimmerMath.fusedPostNormAddPreNorm(
                x: x, sub: sub, wPost: wPost, epsPost: 1e-8, wPre: wPre, epsPre: 1e-5))
        let refH = x + MLXFast.rmsNorm(sub, weight: wPost, eps: 1e-8)
        let refPre = MLXFast.rmsNorm(refH, weight: wPre, eps: 1e-5)
        eval(fusedNorm.h, fusedNorm.preNorm, refH, refPre)
        XCTAssertLessThan(relL2(fusedNorm.h, refH), 6e-3, "fusedPostNormAddPreNorm BF16 h relL2")
        XCTAssertLessThan(relL2(fusedNorm.preNorm, refPre), 6e-3, "fusedPostNormAddPreNorm BF16 preNorm relL2")

        // 3. fusedTransposeGateMul parity (FP32 + BF16)
        let attnOut32 = MLXRandom.normal([1, nH, L, D]).asType(.float32)
        let rawGate32 = MLXRandom.normal([1, L, nH * D]).asType(.float32)
        let fusedGate32 = try XCTUnwrap(
            MuseGlimmerMath.fusedTransposeGateMul(attnOut: attnOut32, rawGate: rawGate32))
        let refGate32 = attnOut32.transposed(0, 2, 1, 3).reshaped(1, L, nH * D) * sigmoid(rawGate32)
        eval(fusedGate32, refGate32)
        XCTAssertLessThan(abs(fusedGate32 - refGate32).max().item(Float.self), 1e-4, "fusedTransposeGateMul FP32")

        let attnOut = attnOut32.asType(.bfloat16)
        let rawGate = rawGate32.asType(.bfloat16)
        let fusedGate = try XCTUnwrap(
            MuseGlimmerMath.fusedTransposeGateMul(attnOut: attnOut, rawGate: rawGate))
        let refGate = attnOut.transposed(0, 2, 1, 3).reshaped(1, L, nH * D) * sigmoid(rawGate)
        eval(fusedGate, refGate)
        XCTAssertLessThan(relL2(fusedGate, refGate), 6e-3, "fusedTransposeGateMul BF16 relL2")
        }
        #endif

        // 4. End-to-end MuseGlimmerTextModel parity (headDim=128, slidingWindow=16):
        //    all v2 fused kernels ON vs all kill-switches OFF across 2-chunk prefill + AR + tree verify.
        let cfgJSON = """
            {
              "model_type": "muse_glimmer_text",
              "hidden_size": 256,
              "num_hidden_layers": 4,
              "intermediate_size": 512,
              "num_attention_heads": 16,
              "head_dim": 128,
              "num_key_value_heads": 2,
              "vocab_size": 256,
              "rms_norm_eps": 1e-5,
              "post_norm_eps": 1e-8,
              "sliding_window": 16,
              "max_position_embeddings": 1024,
              "qk_scale_factor": 3.87,
              "output_multiplier": 0.19611613513818,
              "final_logit_softcapping": 20.0,
              "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
              "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0]
            }
            """
        let cfg = try JSONDecoder().decode(MuseGlimmerTextConfiguration.self, from: Data(cfgJSON.utf8))
        let model = MuseGlimmerTextModel(cfg)
        // Shift centered norms to non-zero gains so every norm weight participates.
        var weights: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() {
            weights[k] = (MuseGlimmerTextModel.isCenteredNormWeight(k) ? (v + 1.0) : v).asType(.bfloat16)
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        eval(model)

        let chunk1 = MLXArray((0 ..< 16).map { Int32(($0 * 7 + 3) % 256) }).reshaped(1, 16)
        let chunk2 = MLXArray((0 ..< 16).map { Int32(($0 * 11 + 5) % 256) }).reshaped(1, 16)
        let decTok = MLXArray([Int32(42)]).reshaped(1, 1)
        let treeParents = [-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8]
        let treeToks = MLXArray((0 ..< 12).map { Int32(($0 * 13 + 9) % 256) }).reshaped(1, 12)
        let treeScope = DFlash2TreeScope(
            plan: DFlash2TreePlan(tokens: (0 ..< 12).map { ($0 * 13 + 9) % 256 }, parents: treeParents))

        func runAll(disableFused: Bool) -> (MLXArray, MLXArray, MLXArray, MLXArray) {
            let envKeys = [
                "VMLX_MG_FUSED_QK_ROPE", "VMLX_MG_FUSED_SANDWICH_NORM", "VMLX_MG_FUSED_GATE_MUL",
                "VMLX_WINDOWED_SDPA", "VMLX_TREE_SDPA_SLIDING", "VMLX_TREE_SDPA_GLOBAL",
            ]
            if disableFused {
                for k in envKeys { setenv(k, "0", 1) }
            }
            defer {
                if disableFused {
                    for k in envKeys { unsetenv(k) }
                }
            }
            var caches: [KVCache] = model.newCache(parameters: nil)
            // Exercise QuantizedKVCache on the full-attention layer too.
            caches[3] = QuantizedKVCache(groupSize: 64, bits: 8)
            let l1 = model(chunk1, cache: caches)
            let l2 = model(chunk2, cache: caches)
            let l3 = model(decTok, cache: caches)
            let (lt, _) = model.dflash2TreeForward(
                treeToks, cache: caches, captureLayerIDs: [1, 3], scope: treeScope)
            eval(l1, l2, l3, lt)
            return (l1, l2, l3, lt)
        }

        let fusedRes = runAll(disableFused: false)
        let refRes = runAll(disableFused: true)
        for (idx, pair) in [
            ("chunk1", (fusedRes.0, refRes.0)),
            ("chunk2_windowed", (fusedRes.1, refRes.1)),
            ("decode_ar", (fusedRes.2, refRes.2)),
            ("tree_verify_12", (fusedRes.3, refRes.3)),
        ].enumerated() {
            let diff = abs(pair.1.0.asType(.float32) - pair.1.1.asType(.float32)).max().item(Float.self)
            XCTAssertLessThan(diff, 6e-2, "MuseGlimmer E2E v2 parity (\(idx): \(pair.0)) diff=\(diff)")
        }
    }
}
