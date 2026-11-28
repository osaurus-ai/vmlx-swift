// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
@testable import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

@Suite("HyV4FlashTests", .serialized)
struct HyV4FlashTests {

    @Test("NumPy PCG64 Engram multipliers match Python reference bit-for-bit")
    func engramPCG64Parity() {
        // Exact reference values from Python:
        //   half_bound = (np.iinfo(np.int64).max // 50000) // 2
        //   np.random.default_rng(0 + 10007 * lid).integers(0, half_bound, size=(3,), dtype=np.int64) * 2 + 1
        let expected: [(Int, [Int64])] = [
            (2, [151_625_563_810_655, 73_521_914_385_541, 44_883_494_579_647]),
            (12, [36_043_902_959_891, 82_857_030_479_899, 157_045_273_353_299]),
            (22, [135_177_463_758_157, 39_883_287_369_349, 103_730_801_237_113]),
            (32, [53_957_651_114_107, 31_018_725_360_075, 41_631_927_371_985]),
        ]
        for (lid, ref) in expected {
            let got = HyV4NumPyPCG64.multipliers(
                seed: 0, layerId1Based: lid, maxNgram: 3, compressedVocabSize: 50000)
            #expect(got == ref, "PCG64 mismatch for lid=\(lid): got \(got) vs \(ref)")
        }
    }

    @Test("Engram hasher multi-chunk tail continuity matches single-pass hashing")
    func engramHasherChunkContinuity() throws {
        let json = """
        {
          "model_type": "hy_v4_flash",
          "hidden_size": 128,
          "num_hidden_layers": 2,
          "vocab_size": 64,
          "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
          "mlp_layer_types": ["dense", "sparse"],
          "engram_layer_ids": [2],
          "engram_max_ngram_size": 3,
          "engram_n_embed_per_ngram": 32,
          "engram_n_head_per_ngram": 2,
          "engram_pad_id": 0,
          "engram_seed": 0,
          "engram_layer_head_vocab_sizes": {
            "2": [[101, 103], [107, 109]]
          }
        }
        """
        let cfg = try HyV4FlashConfiguration.decode(Data(json.utf8))
        let table: [Int32] = (0 ..< 50).map { Int32($0 % 37) }
        let hasher = try HyV4EngramHasher(config: cfg, lookupTable: table)

        let fullIds: [Int32] = [5, 12, 3, 55, 7, 19, 0, 42]
        let (fullH, fullTail, fullValid) = hasher.hashForLayers(inputIds: fullIds, prevCompressed: [])

        // Split into chunks [0..<3] and [3..<8]
        let (h1, tail1, v1) = hasher.hashForLayers(inputIds: Array(fullIds[0 ..< 3]), prevCompressed: [])
        let (h2, tail2, v2) = hasher.hashForLayers(inputIds: Array(fullIds[3 ..< 8]), prevCompressed: tail1)

        #expect(h1[1]! + h2[1]! == fullH[1]!)
        #expect(tail2 == fullTail)
        #expect(v1 + v2 == fullValid)
        #expect(fullValid[6] == false)  // pad token id 0
        #expect(fullValid[3] == true)   // out-of-table token 55 maps to pad compressed id, valid=true
    }

    @Test("Disk-backed HyV4DiskEngramTable reads exact BF16 rows via pread")
    func diskEngramTablePread() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("hy4_engram_test_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let rows = 64
        let dim = 16
        let weight = MLXRandom.normal([rows, dim]).asType(.bfloat16)
        eval(weight)
        let shardURL = tmpDir.appendingPathComponent("engram.safetensors")
        let key = "model.layers.1.engram_layer.multi_head_embedding.embedding.weight"
        try save(arrays: [key: weight], url: shardURL)

        let tblPread = try HyV4DiskEngramTable(shardURL: shardURL, tensorName: key, forceIOMode: .pread)
        let tblMmap = try HyV4DiskEngramTable(shardURL: shardURL, tensorName: key, forceIOMode: .mmap)
        #expect(tblPread.rowCount == rows)
        #expect(tblPread.headDim == dim)
        #expect(tblPread.diskBytes == Int64(rows * dim * 2))

        let queryIds: [Int64] = [63, 0, 17, 0, 63, 42, 7, 17]
        let gotPread = tblPread.finish(tblPread.prefetch(ids: queryIds, shape: [1, 2, 4], after: nil).wait())
        let gotMmap = tblMmap.finish(tblMmap.prefetch(ids: queryIds, shape: [1, 2, 4], after: nil).wait())
        let expected = weight[MLXArray(queryIds.map { Int32($0) })].reshaped(1, 2, 4, dim)
        eval(gotPread, gotMmap, expected)

        #expect(abs(gotPread.asType(.float32) - expected.asType(.float32)).max().item(Float.self) == 0.0)
        #expect(abs(gotMmap.asType(.float32) - expected.asType(.float32)).max().item(Float.self) == 0.0)
    }

    @Test("Fused Metal iHC, Clamped SwiGLU, Router Top-16, and FP8 Block-128 parity")
    func fusedMetalKernelParity() {
        // 1. iHC pre & post
        let x = MLXRandom.normal([1, 3, 4, 128]).asType(.bfloat16)
        let hcFn = MLXRandom.normal([8, 512]).asType(.float32) * 0.05
        let hcBase = MLXRandom.normal([8]).asType(.float32) * 0.1
        let hcScale = MLXArray([Float(0.25), Float(0.35)])
        let (u, gp) = HyV4FlashKernels.ihcPre(
            x, hcFn: hcFn, hcBase: hcBase, hcScale: hcScale,
            rmsEps: 1e-5, hcEps: 1e-6, hcMagnitude: 2.0)

        let xf = x.asType(.float32)
        let xFlat = xf.reshaped(1, 3, 512)
        let r = rsqrt(mean(xFlat * xFlat, axis: -1, keepDims: true) + 1e-5)
        let mixes = matmul(xFlat, hcFn.transposed()) * r
        let refPre = sigmoid(mixes[.ellipsis, ..<4] * 0.25 + hcBase[..<4]) + 1e-6
        let refPost = 2.0 * sigmoid(mixes[.ellipsis, 4...] * 0.35 + hcBase[4...]) + 1e-6
        let refU = (refPre[.ellipsis, .newAxis] * xf).sum(axis: 2).asType(.bfloat16)
        eval(u, gp, refU, refPost)
        #expect(abs(u.asType(.float32) - refU.asType(.float32)).max().item(Float.self) < 2e-2)
        #expect(abs(gp - refPost).max().item(Float.self) < 5e-4)

        let y = MLXRandom.normal([1, 3, 128]).asType(.bfloat16)
        let postOut = HyV4FlashKernels.ihcPost(x, y, gPost: gp)
        let refPostOut = (xf + gp[.ellipsis, .newAxis] * y.asType(.float32)[.ellipsis, .newAxis, 0...]).asType(.bfloat16)
        eval(postOut, refPostOut)
        #expect(abs(postOut.asType(.float32) - refPostOut.asType(.float32)).max().item(Float.self) < 2e-2)

        // 2. Clamped SwiGLU (limit = 10.0)
        let gu = MLXArray([Float(15.0), -20.0, 2.0, 12.0, -15.0, 3.0], [1, 6]).asType(.bfloat16)
        let act = HyV4FlashKernels.clampedSwiGLU(gu, limit: 10.0)
        let gRef = minimum(gu[0..., ..<3].asType(.float32), MLXArray(Float(10.0)))
        let uRef = clip(gu[0..., 3...].asType(.float32), min: -10.0, max: 10.0)
        let actRef = (silu(gRef) * uRef).asType(.bfloat16)
        eval(act, actRef)
        #expect(abs(act.asType(.float32) - actRef.asType(.float32)).max().item(Float.self) < 1e-1)

        // 3. Router Top-16 (E = 512)
        let rx = MLXRandom.normal([1, 2, 128]).asType(.bfloat16)
        let rw = MLXRandom.normal([512, 128]).asType(.bfloat16) * 0.05
        let rb = MLXRandom.normal([512]).asType(.float32) * 0.02
        let (ids, weights) = HyV4FlashKernels.routerTopK(
            rx, gateWeight: rw, bias: rb, topK: 16, routedScalingFactor: 3.998, normTopkProb: true)
        eval(ids, weights)
        #expect(ids.shape == [1, 2, 16])
        let wSum = weights.sum(axis: -1).asArray(Float.self)
        for s in wSum {
            #expect(abs(s - 3.998) < 1e-3)
        }

        // 4. 1-byte/param FP8 Block-128 multi-row GEMV (T=1, T=6, T=10) & fused prefill dequant (T=24)
        let fp8W = MLXArray((0 ..< (256 * 256)).map { UInt8(($0 * 17) & 0x77) }, [256, 256])
        let fp8S = MLXArray([Float(0.013), 0.027, 0.041, 0.019], [2, 2])
        let fp8Lin = HyV4FP8Block128Linear(weightU8: fp8W, scalesF32: fp8S)
        let wRef = (fromFP8(fp8W, dtype: .float32) * repeated(repeated(fp8S, count: 128, axis: 0), count: 128, axis: 1)).asType(.bfloat16)
        for tLen in [1, 6, 10, 24] {
            let fx = MLXRandom.normal([1, tLen, 256]).asType(.bfloat16)
            let fastOut = fp8Lin(fx)
            let refOut = matmul(fx, wRef.transposed())
            eval(fastOut, refOut)
            let maxDiff = abs(fastOut.asType(.float32) - refOut.asType(.float32)).max().item(Float.self)
            let maxRef = maximum(abs(refOut.asType(.float32)).max(), MLXArray(Float(1.0))).item(Float.self)
            #expect(maxDiff / maxRef < 2e-2, "FP8 Block-128 rel mismatch at T=\(tLen): diff=\(maxDiff) refMax=\(maxRef)")
        }

        // 5. 3-Pass Radix Top-K over variable validEnd[t]
        let rScores = MLXRandom.normal([1, 3, 1024]).asType(.float32)
        let validEnds = MLXArray([Int32(200), Int32(700), Int32(1024)])
        let rOut = HyV4FlashKernels.radixTopKGroups(scores: rScores, validEnd: validEnds, topK: 511)!
        eval(rOut)
        #expect(rOut.shape == [1, 3, 511])
        let row0 = rOut[0, 0, 0...].asArray(Int32.self)
        #expect(Set(row0.filter { $0 >= 0 }) == Set(Int32(0) ..< Int32(200)))
        let row1 = rOut[0, 1, 0...].asArray(Int32.self)
        let s1 = rScores[0, 1, ..<700].asArray(Float.self)
        let expectedTop = Set(s1.enumerated().sorted { $0.element > $1.element }.prefix(511).map { Int32($0.offset) })
        #expect(Set(row1) == expectedTop)
    }

    @Test("Fused MXFP4 routed expert megakernel matches sorted gatherQuantizedMM prefill")
    func mxfp4RoutedExpertParity() {
        let E = 8, K = 128, N = 128
        let rawGU = MLXRandom.normal([E, 2 * N, K]).asType(.bfloat16) * 0.1
        let rawDN = MLXRandom.normal([E, K, N]).asType(.bfloat16) * 0.1
        let (guW, guS, _) = quantized(rawGU, groupSize: 32, bits: 4, mode: .mxfp4)
        let (dnW, dnS, _) = quantized(rawDN, groupSize: 32, bits: 4, mode: .mxfp4)
        eval(guW, guS, dnW, dnS)

        let layer = HyV4MXFP4RoutedExpertLayer(
            guWeight: guW, guScales: guS, downWeight: dnW, downScales: dnS,
            latentDim: K, intermediateDim: N, swigluLimit: 10.0)

        let x1 = MLXRandom.normal([1, 1, K]).asType(.bfloat16)
        let idx = MLXArray([UInt32(0), 2, 5, 7], [1, 1, 4])
        let sc = MLXArray([Float(0.4), 0.3, 0.2, 0.1], [1, 1, 4])
        let fast = layer.callRouted(x1, indices: idx, weights: sc)

        // Compare T=1 fused megakernel against sorted gatherQuantizedMM prefill/verify path (T = 6)
        let x6 = tiled(x1.reshaped(1, K), repetitions: [6, 1]).reshaped(1, 6, K)
        let idx6 = tiled(idx.reshaped(1, 4), repetitions: [6, 1]).reshaped(1, 6, 4)
        let sc6 = tiled(sc.reshaped(1, 4), repetitions: [6, 1]).reshaped(1, 6, 4)
        let prefill = layer.callRouted(x6, indices: idx6, weights: sc6)[0..., ..<1, 0...]
        eval(fast, prefill)

        let maxDiff = abs(fast.asType(.float32) - prefill.asType(.float32)).max().item(Float.self)
        #expect(maxDiff < 5e-2, "MXFP4 megakernel vs gatherQuantizedMM diff: \(maxDiff)")
    }

    @Test("HyV4FlashLayerCache SSD state round-trip and O(1) speculative rollback")
    func cacheSerializationAndRollback() {
        let dsa = HyV4FlashLayerCache(isDSA: true, maxWindow: 512, compressRatio: 4)
        let swa = HyV4FlashLayerCache(isDSA: false, maxWindow: 4, compressRatio: 4)

        let kv1 = MLXRandom.normal([1, 1, 6, 32]).asType(.bfloat16)
        let pe1 = MLXRandom.normal([1, 1, 6, 16]).asType(.bfloat16)
        _ = dsa.update(keys: kv1, values: pe1)
        _ = dsa.appendGroupKeys(MLXRandom.normal([1, 1, 32]).asType(.bfloat16))
        dsa.tailKeys = MLXRandom.normal([1, 2, 32]).asType(.bfloat16)
        dsa.tailLen = 2
        dsa.tailBasePos = 4
        dsa.engramTail = [11, 22]

        _ = swa.update(keys: kv1, values: pe1)
        #expect(swa.offset == 6)
        #expect(swa.fetchKV()!.cKV.dim(2) == 4)  // rotating capped at maxWindow=4

        // SSD DiskCacheStateProviding round-trip
        let dsaRestored = HyV4FlashLayerCache(isDSA: true, maxWindow: 512, compressRatio: 4)
        #expect(dsaRestored.restoreDiskCacheState(dsa.state, metadata: dsa.metaState, offset: dsa.offset))
        #expect(dsaRestored.offset == 6)
        #expect(dsaRestored.tailLen == 2)
        #expect(dsaRestored.tailBasePos == 4)
        #expect(dsaRestored.engramTail == [11, 22])

        let swaRestored = HyV4FlashLayerCache(isDSA: false, maxWindow: 4, compressRatio: 4)
        #expect(swaRestored.restoreDiskCacheState(swa.state, metadata: swa.metaState, offset: swa.offset))
        #expect(swaRestored.offset == 6)
        #expect(swaRestored.fetchKV()!.cKV.dim(2) == 4)

        // O(1) speculative checkpoint & rollback
        let cp = SpeculativeCacheListCheckpoint([dsa, swa])
        #expect(cp != nil)
        _ = dsa.update(keys: MLXRandom.normal([1, 1, 3, 32]).asType(.bfloat16),
                       values: MLXRandom.normal([1, 1, 3, 16]).asType(.bfloat16))
        _ = swa.update(keys: MLXRandom.normal([1, 1, 3, 32]).asType(.bfloat16),
                       values: MLXRandom.normal([1, 1, 3, 16]).asType(.bfloat16))
        #expect(dsa.offset == 9)
        cp?.restore()
        #expect(dsa.offset == 6)
        #expect(swa.offset == 6)
        #expect(dsa.engramTail == [11, 22])
    }

    @Test("Hy4-flash reasoning effort policy, parser, and tool-call parser contract")
    func parserAndEffortPolicyContract() {
        // Effort policy: ONLY no_think / high, default high
        #expect(Hy4FlashEffortPolicy.applies(to: "hy_v4_flash"))
        #expect(!Hy3EffortPolicy.applies(to: "hy_v4_flash"))
        let cap = ReasoningCapabilityRegistry.capability(modelType: "hy_v4_flash")
        #expect(cap.defaultLevel == 1)
        #expect(cap.levels == [0, 1])
        #expect(cap.efforts == ["high"])
        #expect(cap.offEffort == "no_think")

        // Template context adapter never leaks "low"/"medium" to Hy4 template
        let ctxMed = Hy3ReasoningTemplateContext.apply(
            additionalContext: ["reasoning_effort": "medium"], modelType: "hy_v4_flash")
        #expect((ctxMed?["reasoning_effort"] as? String) == "high")
        let ctxOff = Hy3ReasoningTemplateContext.apply(
            additionalContext: ["enable_thinking": false], modelType: "hy_v4_flash")
        #expect((ctxOff?["reasoning_effort"] as? String) == "no_think")

        // Reasoning parser: `<think:opensource>...</think:opensource>`
        let stamp = reasoningStampFromModelType("hy_v4_flash")
        var rParser = ReasoningParser.fromCapabilityName(stamp)!
        let segs = rParser.feed("plan step</think:opensource>Final answer.") + rParser.flush()
        #expect(segs == [.reasoning("plan step"), .content("Final answer.")])

        // Tool-call parser: Hy4 format (NO `<tool_sep>`!) + zero-arg + Hy3 backward compat
        #expect(ToolCallFormat.infer(from: "hy_v4_flash") == .hunyuan)
        let tParser = ToolCallFormat.hunyuan.createParser()
        let hy4Calls = tParser.parseEOS(
            "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource><tool_call:opensource>get_time</tool_call:opensource></tool_calls:opensource>",
            tools: nil)
        #expect(hy4Calls.count == 2)
        #expect(hy4Calls[0].function.name == "get_weather")
        #expect(hy4Calls[0].function.arguments["city"] == JSONValue.string("Tokyo"))
        #expect(hy4Calls[1].function.name == "get_time")
        #expect(hy4Calls[1].function.arguments.isEmpty)

        // Legacy Hy3 `<tool_sep>` still works
        let hy3Calls = tParser.parseEOS(
            "<tool_calls><tool_call>lookup<tool_sep><arg_key>id</arg_key><arg_value>42</arg_value></tool_call></tool_calls>",
            tools: nil)
        #expect(hy3Calls.count == 1)
        #expect(hy3Calls[0].function.name == "lookup")
    }

    @Test("Synthetic HyV4FlashModel chunked prefill + DFly2 zero-refeed commit parity")
    func syntheticModelAndDFly2Parity() throws {
        let json = """
        {
          "model_type": "hy_v4_flash",
          "vocab_size": 128,
          "hidden_size": 128,
          "num_hidden_layers": 2,
          "intermediate_size": 256,
          "rms_norm_eps": 1e-5,
          "enable_lm_head_fp32": true,
          "hc_mult": 4,
          "hc_magnitude": 2.0,
          "hc_eps": 1e-6,
          "layer_types": ["deepseek_sparse_attention", "sliding_attention"],
          "mlp_layer_types": ["dense", "dense"],
          "num_attention_heads": 4,
          "swa_num_attention_heads": 4,
          "q_lora_rank": 64,
          "kv_lora_rank": 64,
          "qk_nope_head_dim": 32,
          "qk_rope_head_dim": 32,
          "v_head_dim": 32,
          "sliding_window": 4,
          "use_compressed_indexer": true,
          "index_n_heads": 4,
          "index_head_dim": 64,
          "compressed_indexer_compress_ratio": 4,
          "compressed_indexer_group_topk": 4,
          "compressed_indexer_candidate_topk": 16,
          "engram_layer_ids": [2],
          "engram_max_ngram_size": 3,
          "engram_n_embed_per_ngram": 32,
          "engram_n_head_per_ngram": 2,
          "engram_pad_id": 0,
          "engram_seed": 0,
          "engram_layer_head_vocab_sizes": {
            "2": [[17, 19], [23, 29]]
          },
          "dfly_num_hidden_layers": 1,
          "dfly_block_size": 4,
          "dfly_mask_token_id": 127,
          "dfly_target_kv_layers": [0],
          "dfly_enable_hidden_correction": true
        }
        """
        let cfg = try HyV4FlashConfiguration.decode(Data(json.utf8))
        let model = HyV4FlashModel(cfg, routed: [:], excluded: [])
        // Initialize non-zero weights on layers & Engram so forward signal is non-trivial
        let embW = (MLXRandom.normal([128, 128]) * 0.1).asType(.bfloat16)
        model.model.embedTokens = Embedding(weight: embW)
        model.lmHeadWeight = contiguous((MLXRandom.normal([128, 128]) * 0.1).asType(.bfloat16))
        for layer in model.model.layers {
            layer.selfAttn.setKVBWeight((MLXRandom.normal([4 * 64, 64]) * 0.05).asType(.bfloat16))
        }
        let lookup: [Int32] = (0 ..< 128).map { Int32($0 % 31) }
        model.model.engramHasher = try HyV4EngramHasher(config: cfg, lookupTable: lookup)
        model.model.layers[1].engramLayer?.table = HyV4InMemoryEngramTable(
            weight: (MLXRandom.normal([100, 16]) * 0.1).asType(.bfloat16))
        model.model.layers[1].engramLayer?.prepareRuntime()

        // 1. Chunked prefill (step 4) MUST match single-shot prefill!
        let promptIds: [Int32] = [5, 11, 23, 7, 19, 3, 41, 12, 9]
        let promptArr = MLXArray(promptIds, [1, promptIds.count])
        let cFull = model.newCache(parameters: nil)
        let lgFull = model(promptArr, cache: cFull)[0, promptIds.count - 1, 0...]
        eval(lgFull)

        let cChunk = model.newCache(parameters: nil)
        let prepRes = try model.prepare(LMInput(tokens: promptArr), cache: cChunk, windowSize: 4)
        guard case .logits(let lmOut) = prepRes else {
            Issue.record("Expected .logits from prepare")
            return
        }
        let lgChunk = lmOut.logits[0, 0, 0...]
        eval(lgChunk)
        let chunkDiff = abs(lgFull - lgChunk).max().item(Float.self)
        #expect(chunkDiff < 2e-2, "Chunked vs full prefill logit diff: \(chunkDiff)")

        // 2. DFly2 verify capture + partial prefix commit (keep=2 of 4) MUST match exact 2-token AR!
        let drafter = HyV4DFly2Drafter(cfg, intermediateSize: 256)
        drafter.layers[0].selfAttn.setKVBWeight((MLXRandom.normal([4 * 64, 64]) * 0.05).asType(.bfloat16))
        model.dflyDrafter = drafter
        let session = model.makeDSparkDraftSession()!
        let seed = Int(argMax(lgFull, axis: -1).item(Int32.self))
        let proposed = session.draft(seed: seed, cache: cFull, count: 3)
        #expect(proposed.count == 3)

        // Compare committing keep=2 of [seed, p0, p1, p2] vs plain 2-token AR on copy of cFull
        let cRef = cFull.map { $0.copy() }
        let verifyIds: [Int32] = [Int32(seed), Int32(proposed[0]), Int32(proposed[1]), Int32(proposed[2])]
        let cp = SpeculativeCacheListCheckpoint(cFull)!
        #expect(session.beginVerifyCapture(cache: cFull))
        _ = model(MLXArray(verifyIds, [1, 4]), cache: cFull)
        #expect(session.commitVerifiedPrefix(cache: cFull, checkpoint: cp, keep: 2))

        _ = model(MLXArray(Array(verifyIds.prefix(2)), [1, 2]), cache: cRef)

        // Next token logits MUST match bit-close!
        let probe = MLXArray([Int32(17)], [1, 1])
        let lgCommit = model(probe, cache: cFull)
        let lgRef = model(probe, cache: cRef)
        eval(lgCommit, lgRef)
        let commitDiff = abs(lgCommit - lgRef).max().item(Float.self)
        #expect(commitDiff < 2e-2, "DFly2 partial commit vs AR diff: \(commitDiff)")
    }
}
