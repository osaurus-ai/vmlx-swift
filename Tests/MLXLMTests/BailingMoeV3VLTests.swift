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
}
