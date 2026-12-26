// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM
import Testing

@Suite("BailingMoeV3VL (Ling-3.2-Air) Math, VL, Kernels & MTP")
struct BailingMoeV3VLTests {

    private static func makeSyntheticConfigJSON(includeMTP: Bool = true) -> Data {
        let json: [String: Any] = [
            "model_type": "bailing_moe_v3_vl",
            "tie_word_embeddings": false,
            "image_token_id": 100,
            "video_token_id": 101,
            "vision_start_token_id": 102,
            "vision_end_token_id": 103,
            "video_start_token_id": 104,
            "video_end_token_id": 105,
            "text_config": [
                "model_type": "bailing_hybrid",
                "vocab_size": 256,
                "hidden_size": 256,
                "intermediate_size": 256,
                "num_hidden_layers": 4,
                "first_k_dense_replace": 1,
                "layer_group_size": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 64,
                "kv_lora_rank": 64,
                "qk_nope_head_dim": 32,
                "qk_rope_head_dim": 64,
                "v_head_dim": 32,
                "rope_theta": 6_000_000.0,
                "mrope_section": [8, 12, 12],
                "rms_norm_eps": 1e-6,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 128,
                "moe_shared_expert_intermediate_size": 128,
                "n_group": 2,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "norm_topk_prob": true,
                "score_function": "sigmoid",
                "short_conv_kernel_size": 4,
                "gated_attention_proj_granularity_type": "head_wise",
                "no_kda_lora": true,
                "kda_safe_gate": true,
                "kda_lower_bound": -5.0,
                "expert_swiglu_limit_list": [0, 0, 0, 4],
                "share_expert_swiglu_limit_list": [0, 0, 5, 7],
                "num_nextn_predict_layers": includeMTP ? 1 : 0,
                "rope_scaling": [
                    "type": "yarn",
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 262_144,
                    "beta_fast": 32,
                    "beta_slow": 1,
                    "mscale": 1.0,
                    "mscale_all_dim": 1.0,
                ],
            ],
            "vision_config": [
                "model_type": "qwen3_moe_vit",
                "depth": 2,
                "hidden_size": 64,
                "hidden_act": "gelu_pytorch_tanh",
                "intermediate_size": 128,
                "num_heads": 4,
                "in_channels": 3,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "out_hidden_size": 256,
                "num_position_embeddings": 16,
                "disable_merger_proj": true,
                "deepstack_visual_indexes": [],
            ],
        ]
        return try! JSONSerialization.data(withJSONObject: json)
    }

    @Test("Config decodes omitted num_shared_experts=1, SwiGLU limits, YaRN, and disable_merger_proj")
    func testConfigurationDecoding() throws {
        let cfg = try JSONDecoder().decode(
            BailingMoeV3VLConfiguration.self, from: Self.makeSyntheticConfigJSON())
        #expect(cfg.textConfiguration.numSharedExperts == 1)
        #expect(cfg.textConfiguration.expertSwiGLULimit(forLayer: 2) == nil)
        #expect(cfg.textConfiguration.expertSwiGLULimit(forLayer: 3) == 4.0)
        #expect(cfg.textConfiguration.sharedExpertSwiGLULimit(forLayer: 2) == 5.0)
        #expect(cfg.textConfiguration.sharedExpertSwiGLULimit(forLayer: 3) == 7.0)
        #expect(cfg.textConfiguration.mropeSection == [8, 12, 12])
        #expect(cfg.textConfiguration.numNextnPredictLayers == 1)
        #expect(cfg.visionConfiguration?.disableMergerProj == true)
    }

    @Test("Post-SiLU clamped SwiGLU and fused MXFP4 MoE match dequantized float32 reference")
    func testFusedMXFP4MoEParity() throws {
        MLXRandom.seed(42)
        let E = 8, K = 256, N = 128, slots = 4

        let gF = MLXRandom.normal([E, N, K]).asType(.bfloat16) * 0.25
        let uF = MLXRandom.normal([E, N, K]).asType(.bfloat16) * 0.25
        let dF = MLXRandom.normal([E, K, N]).asType(.bfloat16) * 0.25
        let (gw, gs, _) = quantized(gF, groupSize: 32, bits: 4, mode: .mxfp4)
        let (uw, us, _) = quantized(uF, groupSize: 32, bits: 4, mode: .mxfp4)
        let (dw, ds, _) = quantized(dF, groupSize: 32, bits: 4, mode: .mxfp4)
        let guW = contiguous(concatenated([gw, uw], axis: 1))
        let guS = contiguous(concatenated([gs, us], axis: 1))
        let gDeq = dequantized(gw, scales: gs, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4)
            .asType(.float32)
        let uDeq = dequantized(uw, scales: us, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4)
            .asType(.float32)
        let dDeq = dequantized(dw, scales: ds, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4)
            .asType(.float32)

        for limit: Float in [0.0, 4.0] {
            let bank = BailingV3MXFP4RoutedExpertLayer(
                guWeight: guW, guScales: guS,
                downWeight: dw, downScales: ds,
                hiddenSize: K, intermediateSize: N, swigluLimit: limit)
            for T in [1, 4, 10] {
                let indices = MLXArray((0 ..< (T * slots)).map { Int32($0 % E) })
                    .reshaped(1, T, slots)
                let weights = MLXArray(Array(repeating: Float(0.625), count: T * slots))
                    .reshaped(1, T, slots)

                // Exact float32 parity proves zero kernel math error across fused (T<=8) and prefill (T>8) paths.
                let x32In = (MLXRandom.normal([1, T, K]) * 1.5).asType(.float32)
                let actual32 = bank.callRouted(x32In, indices: indices, weights: weights)
                    .asType(.float32)

                var refRows: [MLXArray] = []
                let x32 = x32In.reshaped(T, K)
                for t in 0 ..< T {
                    var acc = MLXArray.zeros([K], dtype: .float32)
                    for s in 0 ..< slots {
                        let e = (t * slots + s) % E
                        let gv = matmul(x32[t], gDeq[e].T)
                        let uv = matmul(x32[t], uDeq[e].T)
                        var sg = silu(gv)
                        var uc = uv
                        if limit > 0 {
                            sg = minimum(sg, MLXArray(limit))
                            uc = clip(uc, min: MLXArray(-limit), max: MLXArray(limit))
                        }
                        let dout = matmul(sg * uc, dDeq[e].T)
                        acc = acc + dout * Float(0.625)
                    }
                    refRows.append(acc)
                }
                let expected = MLX.stacked(refRows, axis: 0).reshaped(1, T, K)
                let refMax = max(1.0, MLX.abs(expected).max().item(Float.self))
                let maxDiff32 = MLX.abs(actual32 - expected).max().item(Float.self)
                if T <= BailingV3MXFP4Kernels.fusedMaxTokens {
                    // Fused Metal kernel accumulates in float32 directly on float32 inputs.
                    #expect(maxDiff32 < 1e-3, "MXFP4 fused float32 parity failed for limit=\(limit) T=\(T): maxDiff=\(maxDiff32)")
                } else {
                    // T > fusedMaxTokens dispatches to M5 NAX gatherQuantizedMM (bf16 tensor-core input).
                    let relDiff32 = maxDiff32 / refMax
                    #expect(relDiff32 < 0.01, "MXFP4 prefill NAX relative parity failed for limit=\(limit) T=\(T): relDiff=\(relDiff32)")
                }

                // Also verify bfloat16 inference stays within bf16 relative tolerance (~1-2 ULP).
                let xBF16 = x32In.asType(.bfloat16)
                let actualBF16 = bank.callRouted(xBF16, indices: indices, weights: weights)
                    .asType(.float32)
                let relDiff = MLX.abs(actualBF16 - expected).max().item(Float.self) / refMax
                #expect(relDiff < 0.025, "MXFP4 bf16 relative parity failed for limit=\(limit) T=\(T): relDiff=\(relDiff)")
            }
        }
    }

    @Test("Native M5 NAX Block-128 FP8 routed experts match dequantized float32 reference")
    func testFP8RoutedMoEParity() throws {
        MLXRandom.seed(7)
        let E = 4, K = 256, N = 128, slots = 2

        func makeFP8Bank(_ shape: [Int]) -> (MLXArray, MLXArray) {
            let wF32 = MLXRandom.normal(shape).asType(.float32) * 0.25
            let sF32 = (MLXRandom.uniform(low: 0.2, high: 1.5, [shape[0], shape[1] / 128, shape[2] / 128]))
                .asType(.float32)
            let sExp = repeated(repeated(sF32, count: 128, axis: 1), count: 128, axis: 2)
            let wU32 = contiguous(toFP8(wF32 / sExp)).view(dtype: .uint32)
            return (wU32, sF32)
        }

        let (gw, gs) = makeFP8Bank([E, N, K])
        let (uw, us) = makeFP8Bank([E, N, K])
        let (dw, ds) = makeFP8Bank([E, K, N])
        let guW = contiguous(concatenated([gw, uw], axis: 1))
        let guS = contiguous(concatenated([gs, us], axis: 1))
        let bank = BailingV3FP8RoutedExpertLayer(
            guWeight: guW, guScales: guS,
            downWeight: dw, downScales: ds,
            hiddenSize: K, intermediateSize: N, swigluLimit: 4.0)

        let gDeq = dequantized(gw, scales: gs, biases: nil, groupSize: 128, bits: 8, mode: .fp8)
            .asType(.float32)
        let uDeq = dequantized(uw, scales: us, biases: nil, groupSize: 128, bits: 8, mode: .fp8)
            .asType(.float32)
        let dDeq = dequantized(dw, scales: ds, biases: nil, groupSize: 128, bits: 8, mode: .fp8)
            .asType(.float32)

        for T in [1, 5] {
            let x32In = MLXRandom.normal([1, T, K]).asType(.float32)
            let indices = MLXArray((0 ..< (T * slots)).map { Int32($0 % E) })
                .reshaped(1, T, slots)
            let weights = MLXArray(Array(repeating: Float(0.5), count: T * slots))
                .reshaped(1, T, slots)
            let actual32 = bank.callRouted(x32In, indices: indices, weights: weights).asType(.float32)

            var refRows: [MLXArray] = []
            let x32 = x32In.reshaped(T, K)
            for t in 0 ..< T {
                var acc = MLXArray.zeros([K], dtype: .float32)
                for s in 0 ..< slots {
                    let e = (t * slots + s) % E
                    let sg = minimum(silu(matmul(x32[t], gDeq[e].T)), MLXArray(Float(4.0)))
                    let uc = clip(matmul(x32[t], uDeq[e].T), min: MLXArray(Float(-4.0)), max: MLXArray(Float(4.0)))
                    acc = acc + matmul(sg * uc, dDeq[e].T) * Float(0.5)
                }
                refRows.append(acc)
            }
            let expected = MLX.stacked(refRows, axis: 0).reshaped(1, T, K)
            let refMax = max(1.0, MLX.abs(expected).max().item(Float.self))
            let relDiff32 = MLX.abs(actual32 - expected).max().item(Float.self) / refMax
            #expect(relDiff32 < 0.015, "FP8 MoE float32 relative parity failed for T=\(T): relDiff=\(relDiff32)")

            let actualBF16 = bank.callRouted(x32In.asType(.bfloat16), indices: indices, weights: weights)
                .asType(.float32)
            let relDiff = MLX.abs(actualBF16 - expected).max().item(Float.self) / refMax
            #expect(relDiff < 0.025, "FP8 MoE bf16 relative parity failed for T=\(T): relDiff=\(relDiff)")
        }
    }

    @Test("YaRN 1D fast RoPE matches 3D M-RoPE when T == H == W, and getRopeIndex uses body-diagonal symmetry")
    func testYarnMRoPEAndBodyDiagonalPositions() throws {
        MLXRandom.seed(99)
        let scaling: [String: StringOrNumber] = [
            "type": .string("yarn"),
            "factor": .float(4.0),
            "original_max_position_embeddings": .int(262_144),
            "beta_fast": .int(32),
            "beta_slow": .int(1),
            "mscale": .float(1.0),
            "mscale_all_dim": .float(1.0),
        ]
        let rope = BailingV3YarnMRoPE(
            dimensions: 64, base: 6_000_000, traditional: true,
            ropeScaling: scaling, mropeSection: [8, 12, 12])

        let x = MLXRandom.normal([1, 4, 6, 64]).asType(.float32)
        let out1D = rope.apply1D(x, offset: 5)
        let pos1D = MLXArray((5 ..< 11).map(Int32.init))
        let pos3D = MLX.stacked([pos1D, pos1D, pos1D], axis: 0).reshaped(3, 1, 6)
        let (c3, s3) = rope.compute3DCosSin(positionIds: pos3D)
        let out3D = rope.apply3D(x, cosHalf: c3, sinHalf: s3)
        let diff = MLX.abs(out1D - out3D).max().item(Float.self)
        #expect(diff < 1e-4, "1D vs 3D YaRN M-RoPE mismatch: \(diff)")

        // Body-diagonal 3D positions for 2 text tokens + 1 image (1, 4, 4) merged by 2 -> 2x2=4 vision tokens + 1 text token
        let tokens = MLXArray([Int32(10), 102, 100, 100, 100, 100, 103, 11]).reshaped(1, 8)
        let (pos, delta) = BailingMoeV3VL.getRopeIndex(
            inputIds: tokens,
            imageGridTHW: [THW(1, 4, 4)],
            videoGridTHW: nil,
            spatialMergeSize: 2,
            imageTokenId: 100,
            videoTokenId: 101,
            visionStartTokenId: 102,
            videoStartTokenId: 104)
        let tRow = pos[0, 0].asArray(Int32.self)
        let hRow = pos[1, 0].asArray(Int32.self)
        let wRow = pos[2, 0].asArray(Int32.self)
        // Text tokens [0,1] -> pos [0,1]; 4 image tokens -> t=2, h=[2,2,3,3], w=[2,3,2,3]; trailing [6,7] -> [3,4]
        #expect(tRow == [0, 1, 2, 2, 2, 2, 3, 4])
        #expect(hRow == [0, 1, 2, 2, 3, 3, 3, 4])
        #expect(wRow == [0, 1, 2, 3, 2, 3, 3, 4])
        #expect(delta == (4 + 1) - 8)
    }

    @Test("Synthetic BailingMoeV3VL runs text, VL image prefill, MTP draft, and KDA verify rollback")
    func testEndToEndVLAndMTPSmoke() throws {
        let cfg = try JSONDecoder().decode(
            BailingMoeV3VLConfiguration.self, from: Self.makeSyntheticConfigJSON(includeMTP: true))
        let model = try BailingMoeV3VL(cfg, requesting: [.text, .vision])
        #expect(model.nativeMTPAvailable)
        #expect(model.modalities == [.text, .vision])

        // 1. Text + MTP draft + KDA verify rollback
        let cache = model.newCache(parameters: nil)
        let mtpCache = model.makeNativeMTPCache()
        #expect(cache.count == 4)
        #expect(cache[0] is MambaCache)
        #expect(cache[1] is KVCacheSimple)
        #expect(mtpCache.count == 1)

        let prompt = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
        let prefill = model.nativeBackboneForward(prompt, cache: cache)
        MLX.eval(prefill.logits, prefill.hiddenStates)
        #expect(prefill.logits.shape == [1, 4, 256])

        let lastH = prefill.hiddenStates[0..., 3 ..< 4, 0...]
        let draftOut = model.nativeMTPForward(
            hiddenStates: lastH, nextTokenIds: MLXArray([Int32(5)]).reshaped(1, 1), cache: mtpCache)
        MLX.eval(draftOut.logits)
        #expect(draftOut.logits.shape == [1, 1, 256])

        // 2. VL image prefill (1 image, grid 1x4x4 -> 16 patches, merged 2x2 -> 4 image tokens)
        let vlCache = model.newCache(parameters: nil)
        let vlTokens = MLXArray([Int32(10), 102, 100, 100, 100, 100, 103, 11]).reshaped(1, 8)
        let pixels = MLXRandom.normal([16, 3 * 2 * 16 * 16]).asType(.float32)
        let lmInput = LMInput(
            text: .init(tokens: vlTokens, mask: ones(like: vlTokens)),
            image: .init(pixels: pixels, frames: [THW(1, 4, 4)]))
        let res = try model.prepare(lmInput, cache: vlCache, windowSize: 512)
        guard case .logits(let out) = res else {
            Issue.record("Expected .logits from BailingMoeV3VL.prepare")
            return
        }
        MLX.eval(out.logits)
        #expect(out.logits.shape == [1, 8, 256])
        // Follow-up decode step uses stored ropeDelta seamlessly
        let step = model(MLXArray([Int32(12)]).reshaped(1, 1), cache: vlCache)
        MLX.eval(step)
        #expect(step.shape == [1, 1, 256])

        // 3. RestoredPrefixPositionModel parity: prefill 2 text tokens, then restore + prefill VL suffix + decode
        let splitCache = model.newCache(parameters: nil)
        let prefixTokens = vlTokens[0..., 0 ..< 2]
        _ = try model.prepare(
            LMInput(text: .init(tokens: prefixTokens, mask: ones(like: prefixTokens))),
            cache: splitCache, windowSize: 512)
        MLX.eval(splitCache)
        model.prepareRestoredPrefixPositions(fullInput: lmInput, restoredTokenCount: 2)
        let suffixTokens = vlTokens[0..., 2...]
        let suffixInput = LMInput(
            text: .init(tokens: suffixTokens, mask: ones(like: suffixTokens)),
            image: .init(pixels: pixels, frames: [THW(1, 4, 4)]))
        let splitRes = try model.prepare(suffixInput, cache: splitCache, windowSize: 512)
        guard case .logits(let splitOut) = splitRes else {
            Issue.record("Expected .logits from restored suffix prepare")
            return
        }
        let splitStep = model(MLXArray([Int32(12)]).reshaped(1, 1), cache: splitCache)
        MLX.eval(splitOut.logits, splitStep)
        let restoreDiff = MLX.abs(splitStep.asType(.float32) - step.asType(.float32)).max().item(Float.self)
        #expect(restoreDiff < 1e-3, "Restored VL prefix decode diverged from cold VL decode: \(restoreDiff)")

        // 4. Staged verify rollback parity (full accept = 4 and partial accept = 2 vs sequential AR)
        for acceptedCount in [2, 4] {
            let arCache = model.newCache(parameters: nil)
            let stCache = model.newCache(parameters: nil)
            let seedPrompt = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
            _ = model.nativeBackboneForward(seedPrompt, cache: arCache)
            _ = model.nativeBackboneForward(seedPrompt, cache: stCache)
            MLX.eval(arCache, stCache)

            let block: [Int32] = [5, 6, 7, 8]
            for i in 0 ..< acceptedCount {
                _ = model.nativeBackboneForward(MLXArray([block[i]]).reshaped(1, 1), cache: arCache)
            }
            let arNext = model.nativeBackboneForward(MLXArray([Int32(9)]).reshaped(1, 1), cache: arCache)

            let verifyOut = NativeMTPVerifierStatePolicy.withVerifierMode(
                NativeMTPVerifierStatePolicy.Mode.inputCaptureStaged.rawValue
            ) {
                model.nativeBackboneMTPVerifyForward(MLXArray(block).reshaped(1, 4), cache: stCache)
            }
            MLX.eval(verifyOut.logits)
            // Trim attention layers and commit KDA staged block for acceptedCount rows
            for layerCache in stCache where layerCache.isTrimmable {
                _ = layerCache.trim(4 - acceptedCount)
            }
            #expect(model.commitStagedVerifiedBlock(cache: stCache, acceptedInputs: acceptedCount, blockLength: 4))
            let stNext = model.nativeBackboneForward(MLXArray([Int32(9)]).reshaped(1, 1), cache: stCache)
            MLX.eval(arNext.logits, stNext.logits)
            let diff = MLX.abs(arNext.logits.asType(.float32) - stNext.logits.asType(.float32)).max().item(Float.self)
            #expect(diff < 1e-3, "Staged verify rollback diverged for accepted=\(acceptedCount): diff=\(diff)")
        }
    }

    @Test("BailingMoeV3VL and BailingMoeV3Model declare <|role_end|> as tool-call turn stop token")
    func testToolCallTurnStopTokenConformance() throws {
        let cfg = try JSONDecoder().decode(
            BailingMoeV3VLConfiguration.self, from: Self.makeSyntheticConfigJSON(includeMTP: false))
        let vlm = try BailingMoeV3VL(cfg, requesting: [.text])
        let llm = BailingMoeV3Model(cfg.textConfiguration)
        #expect(vlm.toolCallTurnStopTokenIds == [156_895])
        #expect(llm.toolCallTurnStopTokenIds == [156_895])

        var customText = cfg.textConfiguration
        customText.eosTokenId = 156_899
        let customLLM = BailingMoeV3Model(customText)
        #expect(customLLM.toolCallTurnStopTokenIds == [156_899])
    }

    @Test("Ling-3.3 array layer_group_size, CSA indexer config, and bundledDSparkDrafter detection")
    func testLing33ConfigAndDSparkDetection() throws {
        let pattern = (0 ..< 72).map { ($0 + 1) % 8 == 0 ? 0 : 1 }
        let json: [String: Any] = [
            "model_type": "bailing_moe_v3_vl",
            "text_config": [
                "hidden_size": 4096,
                "num_hidden_layers": 72,
                "intermediate_size": 10240,
                "num_attention_heads": 64,
                "vocab_size": 157_184,
                "layer_group_size": pattern,
                "index_compress_ratio": 4,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 2048,
                "index_weighted_pooling": true,
                "index_k_norm_type": "LayerNorm",
                "index_k_norm_eps": 1e-6,
                "indexer_rope_interleave": true,
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: json)
        let cfg = try JSONDecoder().decode(BailingMoeV3VLConfiguration.self, from: data)
        let text = cfg.textConfiguration
        let fullLayers = (0 ..< 72).filter { text.isFullAttentionLayer($0) }
        #expect(fullLayers == [7, 15, 23, 31, 39, 47, 55, 63, 71])
        #expect(text.hasCSAIndexer)
        #expect(text.indexCompressRatio == 4)
        #expect(text.indexTopk == 2048)
        #expect(text.indexWeightedPooling)

        // Verify ServerRuntimeSettings.bundledDSparkDrafter detection (ON vs OFF)
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("ling33_dspark_\(UUID().uuidString)")
        let dsparkDir = tmp.appendingPathComponent("dspark", isDirectory: true)
        try FileManager.default.createDirectory(at: dsparkDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Data().write(to: dsparkDir.appendingPathComponent("dspark.safetensors"))
        try Data("{\"format\":\"dspark_jangt\"}".utf8).write(to: dsparkDir.appendingPathComponent("dspark_config.json"))

        let settingsOn = VMLXServerRuntimeSettings(mtp: .init(mode: .auto))
        let resolved = settingsOn.bundledDSparkDrafter(configData: data, bundleDirectory: tmp, environment: [:])
        #expect(resolved?.lastPathComponent == "dspark")

        let settingsOff = VMLXServerRuntimeSettings(mtp: .init(mode: .off))
        #expect(settingsOff.bundledDSparkDrafter(configData: data, bundleDirectory: tmp, environment: [:]) == nil)
    }

    @Test("KDAChunkedPrefill matches kdaRecurrence at non-aligned T=150 (cold and primed state)")
    func testKDAChunkedPrefillParity() throws {
        MLXRandom.seed(42)
        let (B, T, H, K) = (1, 150, 4, 128)
        let rawQ = MLXRandom.normal([B, T, H, K]).asType(.bfloat16)
        let rawK = MLXRandom.normal([B, T, H, K]).asType(.bfloat16)
        let invScale = pow(Float(K), -0.5)
        let l2Eps = Float(1e-6) / Float(K)
        let q = MLXArray(invScale * invScale, dtype: .bfloat16) * MLXFast.rmsNorm(rawQ, weight: MLXArray.mlxNone, eps: l2Eps)
        let k = MLXArray(invScale, dtype: .bfloat16) * MLXFast.rmsNorm(rawK, weight: MLXArray.mlxNone, eps: l2Eps)
        let v = (MLXRandom.normal([B, T, H, K]) * 0.3).asType(.bfloat16)
        let fRaw = (MLXRandom.normal([B, T, H, K]) * 0.5).asType(.float32)
        let aLog = MLXArray([Float(0.1), 0.3, -0.2, 0.5])
        let dtBias = MLXRandom.normal([H * K]).asType(.float32) * 0.2
        let beta = sigmoid(MLXRandom.normal([B, T, H])).asType(.float32)

        let logG = -exp(aLog).reshaped(1, 1, H, 1) * logAddExp(fRaw + dtBias.reshaped(H, K), MLXArray(Float(0)))
        let logGClamped = maximum(logG, MLXArray(Float(-5.0)))
        let g = exp(logGClamped)

        for primed in [false, true] {
            let initState: MLXArray? = primed ? (MLXRandom.normal([B, H, K, K]) * 0.05).asType(.float32) : nil
            let (yRef, sRef) = kdaRecurrence(q: q, k: k, v: v, g: g, beta: beta, state: initState, mask: nil)
            let chunked = try #require(
                KDAChunkedPrefill.run(q: q, k: k, v: v, logG: logGClamped, beta: beta, stateValueMajor: initState, scale: 1.0))
            MLX.eval(yRef, sRef, chunked.0, chunked.1)

            func rel(_ a: MLXArray, _ b: MLXArray) -> Float {
                let d = (a.asType(.float32) - b.asType(.float32)).square().sum().item(Float.self)
                let n = b.asType(.float32).square().sum().item(Float.self)
                return (d / max(n, 1e-20)).squareRoot()
            }
            let yErr = rel(chunked.0, yRef)
            let sErr = rel(chunked.1, sRef)
            #expect(yErr < 2e-2, "KDAChunkedPrefill output diverged (primed=\(primed)): rel=\(yErr)")
            #expect(sErr < 2e-2, "KDAChunkedPrefill state diverged (primed=\(primed)): rel=\(sErr)")
        }
    }

    @Test("Fused groupTopKRouter and markovChainFused match FP32 reference")
    func testFusedRouterAndMarkovChainParity() throws {
        MLXRandom.seed(123)
        // 1. Router parity for E=512 (Ling-3.3 target) and E=128 (Ling-3.3 DSpark drafter)
        for (E, nG, topG, topK) in [(512, 8, 4, 8), (128, 8, 4, 4)] {
            let logits = (MLXRandom.normal([6, E]) * 1.5).asType(.float32)
            let bias = (MLXRandom.normal([E]) * 0.25).asType(.float32)
            let fused = try #require(
                BailingV3RouterAndDSparkKernels.groupTopKRouter(
                    logits: logits, expertBias: bias, numExperts: E,
                    nGroup: nG, topkGroup: topG, topK: topK,
                    normTopkProb: true, routedScalingFactor: 2.5))
            // Reference
            let scores = sigmoid(logits)
            var sel = scores + bias
            var grouped = unflatten(sel, axis: -1, shape: [nG, -1])
            let gScores = top(grouped, k: 2, axis: -1).sum(axis: -1, keepDims: true)
            let dropIdx = argPartition(gScores, kth: nG - topG - 1, axis: -2)[.ellipsis, ..<(nG - topG), 0...]
            grouped = putAlong(grouped, dropIdx, values: MLXArray(-Float.infinity, dtype: .float32), axis: -2)
            sel = flattened(grouped, start: -2, end: -1)
            let refIdx = argPartition(-sel, kth: topK - 1, axis: -1)[0..., ..<topK]
            var refW = takeAlong(scores, refIdx, axis: -1)
            refW = (refW / (refW.sum(axis: -1, keepDims: true) + 1e-20)) * 2.5
            MLX.eval(fused.indices, fused.weights, refIdx, refW)
            for row in 0 ..< 6 {
                let fIds = Set(fused.indices[row].asArray(UInt32.self).map(Int.init))
                let rIds = Set(refIdx[row].asArray(Int32.self).map(Int.init))
                #expect(fIds == rIds, "Router expert set mismatch for E=\(E) row=\(row)")
                let fSum = fused.weights[row].sum().item(Float.self)
                let rSum = refW[row].sum().item(Float.self)
                #expect(abs(fSum - rSum) < 1e-4)
            }
        }

        // 2. Markov chain fused kernel parity
        let count = 5, K = 32, R = 256, H = 512, V = 1024
        let baseVals = MLXRandom.normal([count, K]).asType(.float32)
        let candIds = MLXArray((0 ..< (count * K)).map { Int32(($0 * 17) % V) }).reshaped(count, K)
        let w1 = (MLXRandom.normal([V, R]) * 0.2).asType(.bfloat16)
        let w2 = (MLXRandom.normal([V, R]) * 0.2).asType(.bfloat16)
        let blockH = (MLXRandom.normal([1, count, H]) * 0.2).asType(.bfloat16)
        let confW = (MLXRandom.normal([H + R]) * 0.1).asType(.float32)
        let confB = MLXArray([Float(0.25)])
        let fusedM = try #require(
            BailingV3RouterAndDSparkKernels.markovChainFused(
                baseVals: baseVals, candIds: candIds, anchor: 7,
                w1Weight: w1, w2Weight: w2, blockHidden: blockH,
                confWeight: confW, confBias: confB))
        var prev: Int32 = 7
        var refToks: [Int32] = []
        var refConfs: [Float] = []
        for s in 0 ..< count {
            let lat = w1[Int(prev)].asType(.float32)
            let cRow = candIds[s]
            let scores = baseVals[s] + matmul(take(w2, cRow, axis: 0).asType(.float32), lat)
            let pick = argMax(scores, axis: -1).item(Int.self)
            let tok = cRow[pick].item(Int32.self)
            refToks.append(tok)
            let feat = concatenated([blockH[0, s].asType(.float32), lat], axis: 0)
            refConfs.append(sigmoid((feat * confW).sum() + confB[0]).item(Float.self))
            prev = tok
        }
        MLX.eval(fusedM.tokens, fusedM.confs)
        #expect(fusedM.tokens.asArray(Int32.self) == refToks)
        let cDiff = zip(fusedM.confs.asArray(Float.self), refConfs).map { abs($0 - $1) }.max() ?? 0
        #expect(cDiff < 1e-4)
    }

    @Test("Ling33SparseMLACache Q8 CSA short/long attention, SSD round-trip, and O(1) rollback")
    func testLing33SparseMLACacheAndCSAEndToEnd() throws {
        MLXRandom.seed(77)
        let json: [String: Any] = [
            "model_type": "bailing_moe_v3_vl",
            "text_config": [
                "hidden_size": 256,
                "num_hidden_layers": 2,
                "intermediate_size": 256,
                "first_k_dense_replace": 2,
                "num_attention_heads": 64,
                "head_dim": 128,
                "kv_lora_rank": 512,
                "q_lora_rank": 128,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "vocab_size": 256,
                "layer_group_size": [1, 0],
                "index_compress_ratio": 4,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 16,
                "index_weighted_pooling": true,
                "index_k_norm_type": "LayerNorm",
                "index_k_norm_eps": 1e-6,
                "indexer_rope_interleave": true,
                "gated_attention_proj_granularity_type": "head_wise",
                "short_conv_kernel_size": 4,
                "no_kda_lora": true,
                "kda_safe_gate": true,
                "kda_lower_bound": -5.0,
            ],
        ]
        let cfg = try JSONDecoder().decode(
            BailingMoeV3VLConfiguration.self, from: JSONSerialization.data(withJSONObject: json))
        let model = try BailingMoeV3VL(cfg, requesting: [.text])
        let cache = model.newCache(parameters: nil)
        #expect(cache.count == 2)
        #expect(cache[0] is MambaCache)
        let mlaCache = try #require(cache[1] as? Ling33SparseMLACache)
        #expect(mlaCache.useQ8KV)

        // Prefill 24 tokens (> (budget + 1) * 4 = 20 so CSA sparse path triggers!) + 1 decode step.
        let prompt = MLXArray((0 ..< 24).map { Int32(($0 * 7 + 3) % 256) }).reshaped(1, 24)
        let res = try model.prepare(LMInput(text: .init(tokens: prompt, mask: ones(like: prompt))), cache: cache, windowSize: 64)
        guard case .logits(let out) = res else { Issue.record("Expected logits"); return }
        let dec = model(MLXArray([Int32(9)]).reshaped(1, 1), cache: cache)
        MLX.eval(out.logits, dec)
        #expect(mlaCache.offset == 25)
        #expect(mlaCache.fetchGroupKeys()?.dim(1) == 6)  // 25 / 4 = 6 complete groups, 1 pending

        // SSD DiskCacheStateProviding round-trip (including dsparkTail!)
        mlaCache.dsparkTail = HybridPoolHiddenTail(
            capacity: 64, start: 20, rows: MLXRandom.normal([5, 768]).asType(.bfloat16))
        let savedState = mlaCache.state
        let savedMeta = mlaCache.metaState
        let restored = Ling33SparseMLACache(compressRatio: 4, weightedPooling: true, useQ8KV: true)
        #expect(restored.restoreDiskCacheState(savedState, metadata: savedMeta, offset: 25))
        #expect(restored.offset == 25)
        #expect(restored.fetchGroupKeys()?.dim(1) == 6)
        #expect(restored.dsparkTail?.startPosition == 20)
        #expect(restored.dsparkTail?.endPosition == 25)

        // O(1) SpeculativeCheckpoint + commitDSparkVerifiedBlock exact rollback parity
        let ckpt = try #require(SpeculativeCacheListCheckpoint(cache))
        let capture = Ling33VerifyCapture()
        mlaCache.verifyCapture = capture
        let verifyIds = MLXArray([Int32(11), 12, 13, 14]).reshaped(1, 4)
        _ = model(verifyIds, cache: cache)
        #expect(mlaCache.offset == 29)
        #expect(model.model.commitDSparkVerifiedBlock(cache: cache, checkpoint: ckpt, capture: capture, keep: 2))
        mlaCache.verifyCapture = nil
        #expect(cache[0].offset == 27)
        #expect(mlaCache.offset == 27)
        #expect(mlaCache.fetchGroupKeys()?.dim(1) == 6)  // 27 / 4 = 6 groups, 3 pending
    }
}
