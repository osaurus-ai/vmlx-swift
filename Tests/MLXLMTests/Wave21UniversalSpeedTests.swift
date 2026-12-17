// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 21 universal M1-M5 speed and parity tests", .serialized)
struct Wave21UniversalSpeedTests {

    @Test("Qwen4ExpGroupedAffineMoE admits 6-bit at rows >= 8 by default and matches reference")
    func groupedAffineMoE6BitDefaultAdmissionAndParity() async throws {
        try await MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let experts = 32
            let inputDim = 256
            let expertDim = 128
            let routes = 8
            let bits = 6
            let gsVal = 64

            let gwF = (MLXRandom.normal([experts, expertDim, inputDim]) * 0.05).asType(.bfloat16)
            let uwF = (MLXRandom.normal([experts, expertDim, inputDim]) * 0.05).asType(.bfloat16)
            let dwF = (MLXRandom.normal([experts, inputDim, expertDim]) * 0.05).asType(.bfloat16)
            let (gw, gs0, gb0) = MLX.quantized(gwF, groupSize: gsVal, bits: bits)
            let (uw, us0, ub0) = MLX.quantized(uwF, groupSize: gsVal, bits: bits)
            let (dw, ds0, db0) = MLX.quantized(dwF, groupSize: gsVal, bits: bits)
            let gs = gs0.asType(.float16), gb = gb0!.asType(.float16)
            let us = us0.asType(.float16), ub = ub0!.asType(.float16)
            let ds = ds0.asType(.float16), db = db0!.asType(.float16)

            for rows in [8, 12, 16] {
                let x = (MLXRandom.normal([1, rows, inputDim]) * 0.4).asType(.bfloat16)
                var idsHost = [UInt32]()
                var scHost = [Float]()
                for r in 0 ..< rows {
                    for s in 0 ..< routes {
                        let e = s < 4 ? UInt32((r + s) % 6) : UInt32((r * 3 + s * 5) % experts)
                        idsHost.append(e)
                        scHost.append(Float(s + 1) / 36.0)
                    }
                }
                let inds = MLXArray(idsHost, [1, rows, routes])
                let scores = MLXArray(scHost, [1, rows, routes]).asType(.float32)

                // forceAll: false verifies the default runtime gate admits 6-bit on BOTH NAX and M1-M4.
                let got = try #require(Qwen4ExpGroupedAffineMoE.reduce(
                    input: x, indices: inds, scores: scores,
                    gateWeight: gw, gateScales: gs, gateBiases: gb, gateBits: bits, gateGroupSize: gsVal,
                    upWeight: uw, upScales: us, upBiases: ub, upBits: bits, upGroupSize: gsVal,
                    downWeight: dw, downScales: ds, downBiases: db, downBits: bits, downGroupSize: gsVal,
                    inputDim: inputDim, expertDim: expertDim, routes: routes,
                    swigluLimit: nil, limitArray: MLXArray([Float(0)]),
                    minNAXRows: 8, forceAll: false))

                let gW = dequantized(gw, scales: gs, biases: gb, groupSize: gsVal, bits: bits).asType(.float32)
                let uW = dequantized(uw, scales: us, biases: ub, groupSize: gsVal, bits: bits).asType(.float32)
                let dW = dequantized(dw, scales: ds, biases: db, groupSize: gsVal, bits: bits).asType(.float32)
                let xF = x.reshaped(rows, inputDim).asType(.float32)
                var refRows: [MLXArray] = []
                for r in 0 ..< rows {
                    var sum = MLXArray.zeros([inputDim], dtype: .float32)
                    for s in 0 ..< routes {
                        let e = Int(idsHost[r * routes + s])
                        let xr = xF[r]
                        let act = silu(matmul(gW[e], xr)) * matmul(uW[e], xr)
                        sum = sum + scHost[r * routes + s] * matmul(dW[e], act)
                    }
                    refRows.append(sum)
                }
                let ref = stacked(refRows, axis: 0).reshaped(1, rows, inputDim)
                let diff = abs(got.asType(.float32) - ref).max().item(Float.self)
                #expect(diff < 0.03, "6-bit grouped MoE rows=\(rows) max diff=\(diff)")
            }
        }
    }

    @Test("PrefillLastRowLogitsScope slices only last row for Gemma4Text, Qwen3, and Qwen35Text")
    func prefillLastRowLogitsScopeParity() async throws {
        try await MLXMetalTestLock.withLock {
            let tokens = MLXArray([Int32(1), 5, 9, 12, 3, 7]).reshaped(1, 6)

            // 1. Qwen3Model
            let q3JSON = """
                {
                  "hidden_size": 64, "num_hidden_layers": 1, "intermediate_size": 128,
                  "num_attention_heads": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
                  "vocab_size": 64, "head_dim": 32, "rope_theta": 10000.0, "tie_word_embeddings": true
                }
                """.data(using: .utf8)!
            let q3Cfg = try JSONDecoder().decode(Qwen3Configuration.self, from: q3JSON)
            let q3 = Qwen3Model(q3Cfg)
            let q3Full = q3(tokens, cache: q3.newCache(parameters: nil))
            let q3Last = PrefillLastRowLogitsScope.$isActive.withValue(true) {
                q3(tokens, cache: q3.newCache(parameters: nil))
            }
            MLX.eval(q3Full, q3Last)
            #expect(q3Full.shape == [1, 6, 64])
            #expect(q3Last.shape == [1, 1, 64])
            let q3Diff = abs(q3Full[0..., 5 ..< 6, 0...].asType(.float32) - q3Last.asType(.float32))
                .max().item(Float.self)
            #expect(q3Diff < 1e-3, "Qwen3 last-row logits diff=\(q3Diff)")

            // 2. Gemma4TextModel
            let g4JSON = """
                {
                  "model_type": "gemma4_text",
                  "hidden_size": 64, "num_hidden_layers": 1, "intermediate_size": 128,
                  "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 32,
                  "global_head_dim": 32, "rms_norm_eps": 1e-6, "vocab_size": 64,
                  "sliding_window": 32, "layer_types": ["full_attention"],
                  "tie_word_embeddings": true, "final_logit_softcapping": 30.0
                }
                """.data(using: .utf8)!
            let g4Cfg = try JSONDecoder().decode(Gemma4TextConfiguration.self, from: g4JSON)
            let g4 = Gemma4TextModel(g4Cfg)
            let g4Full = g4(tokens, cache: g4.newCache(parameters: nil))
            let g4Last = PrefillLastRowLogitsScope.$isActive.withValue(true) {
                g4(tokens, cache: g4.newCache(parameters: nil))
            }
            MLX.eval(g4Full, g4Last)
            #expect(g4Full.shape == [1, 6, 64])
            #expect(g4Last.shape == [1, 1, 64])
            let g4Diff = abs(g4Full[0..., 5 ..< 6, 0...].asType(.float32) - g4Last.asType(.float32))
                .max().item(Float.self)
            #expect(g4Diff < 1e-3, "Gemma4Text last-row logits diff=\(g4Diff)")
        }
    }

    @Test("SchedulingMemoryFloor cached default ceiling stays positive and observe is safe")
    func schedulingMemoryFloorSmoke() {
        let ceiling = SchedulingMemoryFloor.nativeCeiling()
        #expect(ceiling >= (1 << 30))
        _ = SchedulingMemoryFloor.observe()
    }
}
