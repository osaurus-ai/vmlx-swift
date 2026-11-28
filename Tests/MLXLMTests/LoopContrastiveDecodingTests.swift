// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
@testable import MLXLLM
import MLXLMCommon
import Testing

@Suite("Apple LoopCD for Nanbeige and Inkling-2-Mini", .serialized)
struct LoopContrastiveDecodingTests {
    private static func nanbeigeConfigData() -> Data {
        """
        {
          "model_type": "nanbeige",
          "vocab_size": 32,
          "hidden_size": 8,
          "intermediate_size": 16,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 4,
          "kv_channels": 4,
          "rms_norm_eps": 1e-5,
          "rope_theta": 70000000,
          "max_position_embeddings": 1024,
          "tie_word_embeddings": false,
          "num_loops": 2,
          "loop_loss_weights": [],
          "skip_loop_final_norm": false
        }
        """.data(using: .utf8)!
    }

    @Test("Nanbeige hidden LoopCD matches fixed logit LoopCD and leaves KV caches bit-identical")
    func nanbeigeHiddenMatchesFixedLogitsAndPreservesKV() throws {
        try MLXMetalTestLock.withLock {
            let cfg = try JSONDecoder.json5().decode(
                NanbeigeConfiguration.self, from: Self.nanbeigeConfigData())
            let model = NanbeigeModel(cfg)
            let input = MLXArray([1, 4, 7])[.newAxis, .ellipsis]

            model.loopCDConfiguration = .disabled
            let baseCache = model.newCache(parameters: nil)
            let baseLogits = model(input, cache: baseCache)
            MLX.eval(baseLogits)

            model.loopCDConfiguration = LoopCDConfiguration(mode: .hidden(strength: 0.35))
            let hidCache = model.newCache(parameters: nil)
            let hidLogits = model(input, cache: hidCache)
            MLX.eval(hidLogits)

            model.loopCDConfiguration = LoopCDConfiguration(mode: .fixedLogits(strength: 0.35))
            let logCache = model.newCache(parameters: nil)
            let logLogits = model(input, cache: logCache)
            MLX.eval(logLogits)

            // Hidden contrast before unbiased linear lm_head == exact fixed logit contrast
            // (within fp32/TF32 GEMM batch-width rounding).
            let maxDiff = MLX.max(MLX.abs(hidLogits - logLogits)).item(Float.self)
            #expect(maxDiff < 1e-3)

            // Contrast actually shifts logits relative to unguided baseline.
            let baseDiff = MLX.max(MLX.abs(hidLogits - baseLogits)).item(Float.self)
            #expect(baseDiff > 1e-4)

            // Every KV cache slot is untouched by post-loop LoopCD.
            for idx in 0 ..< baseCache.count {
                let s0 = baseCache[idx].state
                let s1 = hidCache[idx].state
                #expect(s0.count == s1.count)
                for (a, b) in zip(s0, s1) {
                    let kvDiff = MLX.max(MLX.abs(a - b)).item(Float.self)
                    #expect(kvDiff == 0)
                }
            }
        }
    }

    @Test("Adaptive LoopCD-Logits scales strength by top-2 probability margin and supports T > 16")
    func adaptiveLogitsMarginGatingMath() throws {
        try MLXMetalTestLock.withLock {
            // Row 0: settled top-1 (margin ~ 1.0 -> omega ~ 0 -> output ~ zF).
            // Row 1: tied top-1/top-2 (margin == 0.0 -> omega == omegaMax -> full contrast).
            let zFinal = MLXArray(
                [
                    Float(12.0), Float(0.0), Float(0.0), Float(0.0),
                    Float(4.0), Float(4.0), Float(0.0), Float(0.0),
                ],
                [1, 2, 4])
            let zRef = MLXArray(
                [
                    Float(1.0), Float(2.0), Float(3.0), Float(4.0),
                    Float(1.0), Float(3.0), Float(0.0), Float(0.0),
                ],
                [1, 2, 4])

            let out = LoopContrastiveDecoding.blendAdaptiveLogits(
                finalLogits: zFinal, referenceLogits: zRef, maxStrength: 0.8)
            MLX.eval(out)

            // Row 0: p1 - p2 > 0.9999 -> output closely matches zFinal.
            let settledErr = MLX.max(MLX.abs(out[0, 0] - zFinal[0, 0])).item(Float.self)
            #expect(settledErr < 1e-3)

            // Row 1: p1 == p2 -> margin == 0 -> omega == 0.8 -> zFinal + 0.8 * (zFinal - zRef).
            let expectedRow1 = zFinal[0, 1] + MLXArray(Float(0.8)) * (zFinal[0, 1] - zRef[0, 1])
            let tiedErr = MLX.max(MLX.abs(out[0, 1] - expectedRow1)).item(Float.self)
            #expect(tiedErr < 1e-5)

            // Verify Nanbeige long-chunk path (T = 20 > 16) preserves shape and finite logits.
            let cfg = try JSONDecoder.json5().decode(
                NanbeigeConfiguration.self, from: Self.nanbeigeConfigData())
            let model = NanbeigeModel(cfg)
            model.loopCDConfiguration = LoopCDConfiguration(mode: .adaptiveLogits(maxStrength: 0.75))
            let cache = model.newCache(parameters: nil)
            let longIn = MLXArray((0 ..< 20).map { Int32($0 % 16) })[.newAxis, .ellipsis]
            let longOut = model(longIn, cache: cache)
            MLX.eval(longOut)
            #expect(longOut.shape == [1, 20, 32])
            #expect(MLX.all(MLX.isFinite(longOut)).item(Bool.self))
        }
    }

    @Test("Environment overrides resolve family-specific LoopCD configurations")
    func environmentOverridesResolveCleanly() {
        let off = LoopContrastiveDecoding.nanbeigeConfiguration(environment: ["VMLX_LOOPCD": "0"])
        #expect(off == .disabled)

        let adaptive = LoopContrastiveDecoding.nanbeigeConfiguration(environment: [
            "VMLX_LOOPCD_NANBEIGE": "adaptive_logits",
            "VMLX_LOOPCD_STRENGTH": "0.6",
            "VMLX_LOOPCD_REF_PASS": "0",
        ])
        #expect(adaptive.mode == .adaptiveLogits(maxStrength: 0.6))

        let inkling = LoopContrastiveDecoding.inkling2Configuration(environment: [
            "VMLX_LOOPCD_INKLING": "hidden",
            "VMLX_LOOPCD_STRENGTH": "0.25",
            "VMLX_LOOPCD_STACK": "1",
            "VMLX_LOOPCD_DECODE_ONLY": "1",
        ])
        #expect(inkling.mode == .hidden(strength: 0.25))
        #expect(inkling.contrastBlockStack == true)
        #expect(inkling.decodeOnly == true)

        // Proven defaults: Inkling-2-Mini ON at hidden(0.25), Nanbeige OFF by default.
        let defaultInk = LoopContrastiveDecoding.inkling2Configuration(environment: [:])
        #expect(defaultInk.mode == .hidden(strength: 0.25))
        #expect(defaultInk.referencePass == 0)
        #expect(defaultInk.contrastBlockStack == false)
        #expect(defaultInk.cacheIdentityTag == "loopcd_h0.250_r0")
        #expect(LoopContrastiveDecoding.inkling2Configuration(environment: ["VMLX_LOOPCD": "0"]) == .disabled)
        #expect(LoopContrastiveDecoding.nanbeigeConfiguration(environment: [:]) == .disabled)
    }

    @Test("Inkling2LoopModel applies hidden LoopCD, shifts logits, and isolates cacheComputationIdentity")
    func inkling2LoopCDAndCacheIdentityIsolation() throws {
        try MLXMetalTestLock.withLock {
            let json = """
            {
              "model_type": "inkling2_loop",
              "hidden_size": 32,
              "num_hidden_layers": 4,
              "vocab_size": 64,
              "unpadded_vocab_size": 64,
              "num_attention_heads": 2,
              "num_key_value_heads": 1,
              "head_dim": 16,
              "d_rel": 4,
              "rel_extent": 32,
              "sliding_window_size": 16,
              "local_layer_ids": [0, 1, 2],
              "n_layers_per_attn_res_block": 1,
              "n_routed_experts": 4,
              "num_experts_per_tok": 2,
              "intermediate_size": 32,
              "loop_config": {
                "core_start": 1,
                "core_end": 3,
                "num_passes": 3,
                "gate_rank": 8
              }
            }
            """
            let cfg = try JSONDecoder.json5().decode(Inkling2LoopConfiguration.self, from: Data(json.utf8))
            let model = Inkling2LoopModel(cfg)
            let input = MLXArray([Int32(3), 7, 11])[.newAxis, .ellipsis]

            // Default ON isolates cacheComputationIdentity from pre-LoopCD "inkling2_loop.v1".
            model.model.loopCDConfiguration = LoopContrastiveDecoding.inkling2Default
            #expect(model.cacheComputationIdentity == "inkling2_loop.v1.loopcd_h0.250_r0")
            let onCache = model.newCache(parameters: nil)
            let onLogits = model(input, cache: onCache)
            MLX.eval(onLogits)
            #expect(MLX.all(MLX.isFinite(onLogits)).item(Bool.self))

            // Disabled reverts cacheComputationIdentity to "inkling2_loop.v1" and produces distinct logits.
            model.model.loopCDConfiguration = .disabled
            #expect(model.cacheComputationIdentity == "inkling2_loop.v1")
            let offCache = model.newCache(parameters: nil)
            let offLogits = model(input, cache: offCache)
            MLX.eval(offLogits)
            #expect(MLX.all(MLX.isFinite(offLogits)).item(Bool.self))

            let logitDiff = MLX.max(MLX.abs(onLogits - offLogits)).item(Float.self)
            #expect(logitDiff > 1e-4, "Expected LoopCD to shift Inkling2LoopModel logits, got diff \(logitDiff)")

            // Pre-loop slot 0 KV cache must remain bit-identical between LoopCD ON and OFF.
            for (a, b) in zip(onCache[0].state, offCache[0].state) {
                #expect(MLX.max(MLX.abs(a - b)).item(Float.self) == 0)
            }
        }
    }
}
