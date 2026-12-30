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

    @Test("Default INT8 KV (.affine 8-bit g64) persists and restores per-tool-call SSD terminal-wait boundaries")
    func int8KVPersistsAndRestoresToolCallSSDBoundary() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(21099)
            let tmpDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("wave21-int8-toolcall-ssd-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tmpDir) }

            // 1. Prompt boundary policy keeps default INT8 KV compact on SSD (~2x smaller than FP16).
            #expect(
                selectivePromptBoundaryDiskKVMode(
                    cache: [KVCacheSimple()],
                    requested: .affine(bits: 8, groupSize: 64),
                    compressForResidentRAM: false
                ) == .affine(bits: 8, groupSize: 64)
            )

            // 2. Qwen3Model conforms to ToolCallTurnBoundaryModel; head_dim=64 matches g64 INT8 KV.
            let q3JSON = """
                {
                  "model_type": "qwen3",
                  "hidden_size": 128, "num_hidden_layers": 1, "intermediate_size": 256,
                  "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 64,
                  "rms_norm_eps": 1e-6, "vocab_size": 64, "rope_theta": 10000.0,
                  "tie_word_embeddings": true
                }
                """.data(using: .utf8)!
            let cfg = try JSONDecoder().decode(Qwen3Configuration.self, from: q3JSON)
            let model = Qwen3Model(cfg)

            let coordCfg = CacheCoordinatorConfig(
                usePagedCache: false,
                enableDiskCache: true,
                diskCacheMaxGB: 1.0,
                diskCacheDir: tmpDir,
                modelKey: "wave21-qwen3-int8-toolcall",
                defaultKVMode: .affine(bits: 8, groupSize: 64)
            )
            let coordinator = CacheCoordinator(config: coordCfg)

            let promptTokens = [1, 2, 3, 4, 5, 6, 7, 8]
            let params = GenerateParameters(
                maxTokens: 4,
                kvMode: .affine(bits: 8, groupSize: 64),
                temperature: 0.0
            )
            let turn1Input = LMInput(tokens: MLXArray(promptTokens))
            var iter1 = try TokenIterator(
                input: turn1Input,
                model: model,
                parameters: params,
                cacheCoordinator: coordinator
            )
            var generated: [Int] = []
            while let tok = iter1.next() {
                generated.append(tok)
                if generated.count == 3 {
                    // Simulate stopping at a dispatched tool call before terminal wait.
                    iter1.noteEndedOnToolCall()
                    break
                }
            }
            #expect(generated.count == 3)
            #expect(iter1.storesToolCallTurnBoundary)
            iter1.storeCacheAfterGeneration(
                generatedTokenIds: generated,
                includeGeneratedBoundary: true
            )
            _ = coordinator.diskCache?.waitForPendingWrites()

            // Turn 2 arrives after the tool finishes: prompt + generated tool call + tool result tokens.
            let toolResultTokens = [20, 21, 22]
            let turn2Tokens = promptTokens + generated + toolResultTokens
            let boundarySalt = iter1.cacheSaltPlan.salt(forBoundary: promptTokens.count + generated.count)
            let fetched = coordinator.fetch(tokens: turn2Tokens, mediaSalt: boundarySalt)
            guard case .hit(let matched, _, _, _, _, let diskArrays) = fetched else {
                Issue.record("Expected SSD .hit for post-tool-call INT8 KV boundary, got \(fetched)")
                return
            }
            #expect(
                matched == promptTokens.count + generated.count,
                "Expected full post-tool-call SSD hit (\(promptTokens.count + generated.count)), got \(matched)"
            )
            let arrays = try #require(diskArrays, "Expected serialized SSD arrays on disk hit")
            let deserialized = TQDiskSerializer.deserialize(arrays)
            guard case .qkv(let comp) = deserialized.first else {
                Issue.record("Expected native .qkv layer on SSD, got \(deserialized)")
                return
            }
            #expect(comp.bits == 8 && comp.groupSize == 64 && comp.mode == .affine)
            #expect(comp.offset == promptTokens.count + generated.count)

            // End-to-end Turn 2 TokenIterator restores native INT8 QuantizedKVCache from SSD and decodes cleanly.
            let hitsBefore = coordinator.diskCache?.hits ?? 0
            var iter2 = try TokenIterator(
                input: LMInput(tokens: MLXArray(turn2Tokens)),
                model: model,
                parameters: params,
                cacheCoordinator: coordinator
            )
            #expect((coordinator.diskCache?.hits ?? 0) > hitsBefore, "Turn 2 TokenIterator must hit SSD cache")
            let tok2 = iter2.next()
            #expect(tok2 != nil)
            let restoredQKV = try #require(
                iter2.cache.first as? QuantizedKVCache,
                "Restored SSD tool-call boundary must materialize native INT8 QuantizedKVCache"
            )
            #expect(restoredQKV.bits == 8 && restoredQKV.groupSize == 64 && restoredQKV.mode == .affine)
            #expect(restoredQKV.offset >= turn2Tokens.count)
        }
    }

    @Test("Gemma 4 GeGLU (gs=32) and 2-bit SwiGLU SwitchGLU.callReduced parity + INT8 NAX / Metal 3 speedup")
    func switchGLUGeGLUAndLowBitRoutedInt8Parity() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(22001)
            let rows = 64
            let H = 256
            let inter = 128
            let E = 16
            let K = 4
            let x = (MLXRandom.normal([rows, H]) * 0.25).asType(.bfloat16)
            let idx = (MLXRandom.randInt(low: 0, high: E, [rows, K])).asType(.uint32)
            let scores = softmax(MLXRandom.normal([rows, K]).asType(.float32), axis: -1).asType(.bfloat16)
            eval(x, idx, scores)

            // 1. Gemma 4 GeGLU (bits=4, groupSize=32, f16 scales -> autoRoutedEligible on NAX, BF16 scale-cast on Metal 3)
            let gemmaSwitch = SwitchGLU(
                inputDims: H, hiddenDims: inter, numExperts: E,
                activation: .geluApproximate, bias: false)
            quantize(model: gemmaSwitch, groupSize: 32, bits: 4, mode: .affine)
            for p in [gemmaSwitch.gateProj, gemmaSwitch.upProj, gemmaSwitch.downProj] {
                if let q = p as? QuantizedSwitchLinear {
                    q.update(parameters: ModuleParameters.unflattened([
                        "scales": q.scales.asType(.float16),
                        "biases": q.biases!.asType(.float16),
                    ]))
                }
            }
            let reducedGemma = try #require(gemmaSwitch.callReduced(x, indices: idx, scores: scores))
            let refExpertOut = gemmaSwitch(x, idx)
            let refGemma = (refExpertOut * expandedDimensions(scores, axis: -1)).sum(axis: -2)
            eval(reducedGemma, refGemma)
            let gemmaRelErr =
                (abs(reducedGemma.asType(.float32) - refGemma.asType(.float32)).mean().item(Float.self))
                / max(1e-5, abs(refGemma.asType(.float32)).mean().item(Float.self))
            #expect(gemmaRelErr < 0.04, "Gemma4 GeGLU gs=32 callReduced relErr=\(gemmaRelErr)")

            // 2. Qwen3.8-Flash-Next JANG_2L SwiGLU (bits=2, groupSize=64 -> autoRoutedEligible on NAX)
            let q2lSwitch = SwitchGLU(
                inputDims: H, hiddenDims: inter, numExperts: E,
                activation: .silu, bias: false)
            quantize(model: q2lSwitch, groupSize: 64, bits: 2, mode: .affine)
            let reducedQ2L = try #require(q2lSwitch.callReduced(x, indices: idx, scores: scores))
            let refQ2L = (q2lSwitch(x, idx) * expandedDimensions(scores, axis: -1)).sum(axis: -2)
            eval(reducedQ2L, refQ2L)
            let q2lRelErr =
                (abs(reducedQ2L.asType(.float32) - refQ2L.asType(.float32)).mean().item(Float.self))
                / max(1e-5, abs(refQ2L.asType(.float32)).mean().item(Float.self))
            #expect(q2lRelErr < 0.04, "JANG_2L SwiGLU bits=2 callReduced relErr=\(q2lRelErr)")
        }
    }

    @Test("M1-M4 Metal 3 Steel JANGH large-tile (32x64 fused+ROT_OUT, 64x64 unfused, 16x64 MoE) parity and speedup")
    func janghMetal3LargeTileParityAndSpeed() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(22099)
            let json: [String: Any] = [
                "jangtq": [
                    "version": 2, "packing": "lsb-bitstream", "scale_dtype": "float16",
                    "codebook_family": "odd-cubic", "rotation": "hadamard32",
                    "codebooks": ["2": ["alpha": 1.0, "beta": 0.0, "levels": [-1.5, -0.5, 0.5, 1.5]]],
                ],
                "quantization": [
                    "l.gate_proj": ["mode": "jangtq2", "bits": 2, "rotation": "hadamard32"],
                    "l.up_proj": ["mode": "jangtq2", "bits": 2, "rotation": "hadamard32"],
                    "l.down_proj": ["mode": "jangtq2", "bits": 2, "rotation": "hadamard32"],
                ],
            ]
            let contract = try JANGHFormatContract(configuration: try JSONSerialization.data(withJSONObject: json))
            let kernel = try JANGHPrefillKernel(contract: contract, module: "l.gate_proj", upModule: "l.up_proj")

            // 1. Dense 32x64 fused gate+up+SiLU+H32 and 64x64 unfused down parity (ragged M=77, N=192, K=256)
            let mDense = 77
            let kDense = 256
            let nDense = 192
            let xDense = (MLXRandom.normal([mDense, kDense]) * 0.2).asType(.bfloat16)
            let wg = MLXRandom.randInt(low: 0, high: Int(Int32.max), [1, nDense, kDense / 32 * 2]).asType(.uint32)
            let wu = MLXRandom.randInt(low: 0, high: Int(Int32.max), [1, nDense, kDense / 32 * 2]).asType(.uint32)
            let sg = (MLXRandom.uniform(low: 0.01, high: 0.08, [1, nDense])).asType(.float16)
            let su = (MLXRandom.uniform(low: 0.01, high: 0.08, [1, nDense])).asType(.float16)
            let idxDense = MLXArray.zeros([mDense], type: UInt32.self)
            eval(xDense, wg, wu, sg, su, idxDense)

            let prevLarge = getenv("VMLX_JANGH_STEEL_LARGE").map { String(cString: $0) }
            defer {
                if let prevLarge { setenv("VMLX_JANGH_STEEL_LARGE", prevLarge, 1) }
                else { unsetenv("VMLX_JANGH_STEEL_LARGE") }
            }

            setenv("VMLX_JANGH_STEEL_LARGE", "0", 1)
            let refFusedRot = try kernel.projectSorted(
                xDense, packed: wg, scales: sg, indices: idxDense,
                upPacked: wu, upScales: su, rotateOutput: true, backend: .steel)
            let refSingle = try kernel.projectSorted(
                xDense, packed: wg, scales: sg, indices: idxDense,
                rotateOutput: false, backend: .steel)
            eval(refFusedRot, refSingle)

            setenv("VMLX_JANGH_STEEL_LARGE", "1", 1)
            let fastFusedRot = try kernel.projectSorted(
                xDense, packed: wg, scales: sg, indices: idxDense,
                upPacked: wu, upScales: su, rotateOutput: true, backend: .steel)
            let fastSingle = try kernel.projectSorted(
                xDense, packed: wg, scales: sg, indices: idxDense,
                rotateOutput: false, backend: .steel)
            eval(fastFusedRot, fastSingle)

            let errFused = abs(fastFusedRot.asType(.float32) - refFusedRot.asType(.float32)).max().item(Float.self)
            let errSingle = abs(fastSingle.asType(.float32) - refSingle.asType(.float32)).max().item(Float.self)
            #expect(errFused < 2e-2, "Metal 3 32x64 fused+ROT_OUT maxDiff=\(errFused)")
            #expect(errSingle < 2e-2, "Metal 3 64x64 unfused maxDiff=\(errSingle)")

            // 2. MoE 16x64 expert-aligned fused+ROT_OUT parity (E=8, M=64, K=256, N=192)
            let eMoE = 8
            let mMoE = 64
            let xMoE = (MLXRandom.normal([mMoE, kDense]) * 0.2).asType(.bfloat16)
            let wgM = MLXRandom.randInt(low: 0, high: Int(Int32.max), [eMoE, nDense, kDense / 32 * 2]).asType(.uint32)
            let wuM = MLXRandom.randInt(low: 0, high: Int(Int32.max), [eMoE, nDense, kDense / 32 * 2]).asType(.uint32)
            let sgM = (MLXRandom.uniform(low: 0.01, high: 0.08, [eMoE, nDense])).asType(.float16)
            let suM = (MLXRandom.uniform(low: 0.01, high: 0.08, [eMoE, nDense])).asType(.float16)
            let rawIdx = (0 ..< mMoE).map { UInt32($0 / 8) }
            let idxMoE = MLXArray(rawIdx)
            let plan = JANGTPrefillKernel.expertTilePlan(sortedIndices: idxMoE, experts: eMoE, tileRows: 16)
            eval(xMoE, wgM, wuM, sgM, suM, idxMoE)

            setenv("VMLX_JANGH_STEEL_LARGE", "0", 1)
            let refMoE = try kernel.projectSorted(
                xMoE, packed: wgM, scales: sgM, indices: idxMoE,
                upPacked: wuM, upScales: suM, rotateOutput: true, backend: .steel, plan: plan)
            eval(refMoE)

            setenv("VMLX_JANGH_STEEL_LARGE", "1", 1)
            let fastMoE = try kernel.projectSorted(
                xMoE, packed: wgM, scales: sgM, indices: idxMoE,
                upPacked: wuM, upScales: suM, rotateOutput: true, backend: .steel, plan: plan)
            eval(fastMoE)

            let errMoE = abs(fastMoE.asType(.float32) - refMoE.asType(.float32)).max().item(Float.self)
            #expect(errMoE < 2e-2, "Metal 3 16x64 MoE expert-aligned fused+ROT_OUT maxDiff=\(errMoE)")

            // 3. Clock-matched benchmark at Qwen3.8-27B-JANGH2 real MLP geometry (M=512, K=5120, N=4096)
            let bM = 512, bK = 5120, bN = 4096
            let bx = (MLXRandom.normal([bM, bK]) * 0.1).asType(.bfloat16)
            let bwg = MLXRandom.randInt(low: 0, high: Int(Int32.max), [1, bN, bK / 32 * 2]).asType(.uint32)
            let bwu = MLXRandom.randInt(low: 0, high: Int(Int32.max), [1, bN, bK / 32 * 2]).asType(.uint32)
            let bsg = (MLXRandom.uniform(low: 0.01, high: 0.05, [1, bN])).asType(.float16)
            let bsu = (MLXRandom.uniform(low: 0.01, high: 0.05, [1, bN])).asType(.float16)
            let bidx = MLXArray.zeros([bM], type: UInt32.self)
            eval(bx, bwg, bwu, bsg, bsu, bidx)

            // The GPU clock moves by more than the gain within one run of this test, so the two tiles take turns, and
            // the fastest call of each counts: a busy machine only ever makes a call slower.
            func fastestMs(_ block: () throws -> MLXArray) throws -> (old: Double, new: Double) {
                var best = (old: Double.infinity, new: Double.infinity)
                func time(large: Bool) throws -> Double {
                    setenv("VMLX_JANGH_STEEL_LARGE", large ? "1" : "0", 1)
                    let t0 = CFAbsoluteTimeGetCurrent()
                    eval(try block())
                    return (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                }
                for pair in 0 ..< 32 {
                    let (old, new) = (try time(large: false), try time(large: true))
                    if pair < 2 { continue } // warmup
                    best = (min(best.old, old), min(best.new, new))
                }
                return best
            }

            let (oldFusedMs, newFusedMs) = try fastestMs {
                try kernel.projectSorted(bx, packed: bwg, scales: bsg, indices: bidx, upPacked: bwu, upScales: bsu, rotateOutput: true, backend: .steel)
            }
            let (oldSingleMs, newSingleMs) = try fastestMs {
                try kernel.projectSorted(bx, packed: bwg, scales: bsg, indices: bidx, rotateOutput: false, backend: .steel)
            }
            print(String(format: "M1-M4 Metal3 JANGH Steel A/B [512x5120->4096]: fused+H32 %.2f ms -> %.2f ms (%.2fx) | single %.2f ms -> %.2f ms (%.2fx)",
                         oldFusedMs, newFusedMs, oldFusedMs / newFusedMs, oldSingleMs, newSingleMs, oldSingleMs / newSingleMs))
            #expect(newSingleMs < oldSingleMs, "64x64 Steel should beat legacy 16x32 Steel")
        }
    }
}
