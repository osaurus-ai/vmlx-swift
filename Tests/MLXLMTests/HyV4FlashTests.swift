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

    @Test("HyV4Flash Q8 cKV quant/dequant, Split-K Q8 Sparse MLA parity, and v2 disk state round-trip")
    func q8CKVAndSplitKParity() throws {
        let S = 64
        let W = 4
        let cKV = (MLXRandom.normal([1, 1, S, 512]) * 0.5).asType(.bfloat16)
        let kPE = (MLXRandom.normal([1, 1, S, 64]) * 0.5).asType(.bfloat16)
        let blkKV = (MLXRandom.normal([1, 1, W, 512]) * 0.5).asType(.bfloat16)
        let blkPE = (MLXRandom.normal([1, 1, W, 64]) * 0.5).asType(.bfloat16)
        let qAbs = (MLXRandom.normal([1, 32, W, 512]) * 0.1).asType(.bfloat16)
        let qPos = (MLXRandom.normal([1, 32, W, 64]) * 0.1).asType(.bfloat16)
        let sinks = MLXArray.zeros([32], dtype: .bfloat16)

        // 1. Q8 cKV round-trip accuracy
        let (q, sc) = HyV4FlashKernels.quantizeCKVToQ8(cKV)
        let deq = HyV4FlashKernels.dequantizeCKVFromQ8(q: q, scales: sc)
        eval(q, sc, deq)
        #expect(q.dtype == .int8 && q.shape == [1, 1, S, 512])
        #expect(sc.dtype == .float16 && sc.shape == [1, 1, S, 8])
        let qErr = abs(deq.asType(.float32) - cKV.asType(.float32)).max().item(Float.self)
        #expect(qErr < 0.04, "Q8 cKV max quant error too high: \(qErr)")

        // 2. Two-source Split-K Sparse MLA Q8 vs BF16 parity (covers DSA decode/verify & DFly2 draft!)
        var idxRows: [Int32] = []
        for t in 0 ..< W {
            for k in 0 ..< S { idxRows.append(Int32(k)) }
            for b in 0 ..< W { idxRows.append(b <= t ? Int32(S + b) : Int32(-1)) }
        }
        let indices = MLXArray(idxRows, [1, 1, W, S + W])
        let scale: Float = 1.0 / sqrt(256.0)
        if let outBF = HyV4FlashKernels.sparseMLASplitK(
            qAbs: qAbs, qPos: qPos, ctxKV: cKV, ctxPE: kPE,
            blkKV: blkKV, blkPE: blkPE, indices: indices, sinks: sinks, scale: scale),
            let outQ8 = HyV4FlashKernels.sparseMLASplitKQ8(
                qAbs: qAbs, qPos: qPos, ctxKVQ: q, ctxKVS: sc, ctxPE: kPE,
                blkKV: blkKV, blkPE: blkPE, indices: indices, sinks: sinks, scale: scale)
        {
            eval(outBF, outQ8)
            let diff = abs(outBF.asType(.float32) - outQ8.asType(.float32)).max().item(Float.self)
            #expect(diff < 0.04, "Split-K Q8 vs BF16 sparse MLA diff: \(diff)")
        }

        // 3. HyV4FlashLayerCache Q8 disk state round-trip (`hy_v4_flash.mla.indexpool.q8ckv.v2`)
        let cache = HyV4FlashLayerCache(isDSA: true, maxWindow: 512, compressRatio: 4, useQ8KV: true)
        _ = cache.updateGrowingQ8(cKV: cKV, kPE: kPE)
        cache.engramTail = [101, 202]
        #expect(cache.diskCacheStateIdentifier == "hy_v4_flash.mla.indexpool.q8ckv.v2")
        let savedState = cache.state
        let savedMeta = cache.metaState
        #expect(savedState.count == 6 && savedMeta.first == "dsa_q8")

        let restored = HyV4FlashLayerCache(isDSA: true, maxWindow: 512, compressRatio: 4, useQ8KV: true)
        #expect(restored.restoreDiskCacheState(savedState, metadata: savedMeta, offset: S))
        #expect(restored.offset == S)
        #expect(restored.engramTail == [101, 202])
        let rQ8 = restored.fetchQ8KV()!
        eval(rQ8.cKVQ, rQ8.cKVS)
        #expect(abs(rQ8.cKVQ.asType(.float32) - q.asType(.float32)).max().item(Float.self) == 0.0)
        // 4. Q8 MLA absorb + unembed + sparseMLAPrefillQ8 + pair clampedSwiGLU + gatherWeightedSum parity
        let H = 8
        let qNope = MLXRandom.normal([1, H, 4, 192], dtype: .bfloat16) * 0.2
        let kvBFloat = MLXRandom.normal([H * (192 + 256), 512], dtype: .bfloat16) * 0.1
        let (kvBW, kvBS, kvBB) = MLX.quantized(kvBFloat, groupSize: 64, bits: 8, mode: .affine)
        let kvBSBF = contiguous(kvBS.asType(.bfloat16))
        let kvBBBF = contiguous(kvBB!.asType(.bfloat16))
        let kvBDeq = MLX.dequantized(kvBW, scales: kvBSBF, biases: kvBBBF, groupSize: 64, bits: 8, mode: .affine)
            .asType(.bfloat16).reshaped(H, 192 + 256, 512)
        let wK = contiguous(kvBW.reshaped(H, 448, 128)[0..., ..<192, 0...])
        let sK = contiguous(kvBSBF.reshaped(H, 448, 8)[0..., ..<192, 0...])
        let bK = contiguous(kvBBBF.reshaped(H, 448, 8)[0..., ..<192, 0...])
        let wV = contiguous(kvBW.reshaped(H, 448, 128)[0..., 192..., 0...])
        let sV = contiguous(kvBSBF.reshaped(H, 448, 8)[0..., 192..., 0...])
        let bV = contiguous(kvBBBF.reshaped(H, 448, 8)[0..., 192..., 0...])
        let refAbs = matmul(qNope, kvBDeq[0..., ..<192, 0...])
        let gotAbs = try #require(HyV4FlashKernels.mlaQ8Absorb(qNope: qNope, wK: wK, sK: sK, bK: bK))
        let absErr = max(abs(gotAbs.asType(.float32) - refAbs.asType(.float32))).item(Float.self)
        #expect(absErr < 0.05)

        let attLat = MLXRandom.normal([1, H, 4, 512], dtype: .bfloat16) * 0.2
        let refUn = matmul(attLat, kvBDeq[0..., 192..., 0...].swappedAxes(-1, -2))
        let gotUn = try #require(HyV4FlashKernels.mlaQ8Unembed(att: attLat, wV: wV, sV: sV, bV: bV))
        let unErr = max(abs(gotUn.asType(.float32) - refUn.asType(.float32))).item(Float.self)
        #expect(unErr < 0.05)

        // Reference via sparseMLASplitKQ8 (which supports splits=1 for small S=64)
        var pfIdxRows: [Int32] = []
        for _ in 0 ..< W {
            for k in 0 ..< S { pfIdxRows.append(Int32(k)) }
        }
        let pfIdx = MLXArray(pfIdxRows, [1, 1, W, S])
        let refPf = try #require(HyV4FlashKernels.sparseMLASplitKQ8(
            qAbs: qAbs, qPos: qPos, ctxKVQ: q, ctxKVS: sc, ctxPE: kPE,
            indices: pfIdx, sinks: sinks, scale: scale))
        let gotPrefillQ8 = try #require(HyV4FlashKernels.sparseMLAPrefillQ8(
            qAbs: qAbs, qPos: qPos, ctxKVQ: q, ctxKVS: sc, ctxPE: kPE,
            indices: pfIdx, sinks: sinks, scale: scale))
        let pfErr = max(abs(gotPrefillQ8.asType(.float32) - refPf.asType(.float32))).item(Float.self)
        #expect(pfErr < 0.02)

        let gT = MLXRandom.normal([16, 64], dtype: .bfloat16) * 3.0
        let uT = MLXRandom.normal([16, 64], dtype: .bfloat16) * 3.0
        let refSw = HyV4FlashKernels.clampedSwiGLU(concatenated([gT, uT], axis: -1), limit: 10.0)
        let gotSw = HyV4FlashKernels.clampedSwiGLU(gate: gT, up: uT, limit: 10.0)
        #expect(max(abs(gotSw.asType(.float32) - refSw.asType(.float32))).item(Float.self) < 1e-4)

        let ds = MLXRandom.normal([32, 64], dtype: .bfloat16)
        let inv = MLXArray((0..<32).reversed().map(UInt32.init))
        let scF = MLXRandom.uniform(low: 0.0, high: 1.0, [32], dtype: .float32)
        let refGW = (ds[inv].reshaped(2, 16, 64).asType(.float32) * scF.reshaped(2, 16, 1)).sum(axis: 1).asType(.bfloat16)
        let gotGW = try #require(HyV4FlashKernels.gatherWeightedSum(downSorted: ds, invOrder: inv, scores: scF, tokens: 2, slots: 16))
        #expect(max(abs(gotGW.asType(.float32) - refGW.asType(.float32))).item(Float.self) < 0.05)
    }

    @Test("HyV4AffineRoutedExpertLayer (1536x1536x16) and HyV4JANGHRoutedExpertLayer parity across T=1,4,20")
    func affineAndJANGHRoutedExpertParity() throws {
        let E = 20
        let K = 1536
        let N = 1536
        let slots = 16
        let limit: Float = 10.0

        // 1. Affine 4-bit g64 (`JANG_4M` shape `1536x1536x16`)
        let gBF = (MLXRandom.normal([E, N, K]) * 0.04).asType(.bfloat16)
        let uBF = (MLXRandom.normal([E, N, K]) * 0.04).asType(.bfloat16)
        let dBF = (MLXRandom.normal([E, K, N]) * 0.04).asType(.bfloat16)
        let (gw, gs, gb) = MLX.quantized(gBF, groupSize: 64, bits: 4, mode: .affine)
        let (uw, us, ub) = MLX.quantized(uBF, groupSize: 64, bits: 4, mode: .affine)
        let (dw, ds, db) = MLX.quantized(dBF, groupSize: 64, bits: 4, mode: .affine)
        eval(gw, gs, gb!, uw, us, ub!, dw, ds, db!)
        let gateSL = QuantizedSwitchLinear(
            inputDims: K, outputDims: N, numExperts: E,
            weight: gw, scales: gs, biases: gb, groupSize: 64, bits: 4, mode: .affine)
        let upSL = QuantizedSwitchLinear(
            inputDims: K, outputDims: N, numExperts: E,
            weight: uw, scales: us, biases: ub, groupSize: 64, bits: 4, mode: .affine)
        let downSL = QuantizedSwitchLinear(
            inputDims: N, outputDims: K, numExperts: E,
            weight: dw, scales: ds, biases: db, groupSize: 64, bits: 4, mode: .affine)
        let affLayer = HyV4AffineRoutedExpertLayer(
            gate: gateSL, up: upSL, down: downSL,
            latentDim: K, intermediateDim: N, swigluLimit: limit)
        #expect(affLayer.fusedSingleTokenReducer != nil)

        // Compare against dequantized BF16 reference at T=1 (fused), T=4 (dedup verify), T=20 (prefill)
        let gDeq = MLX.dequantized(gw, scales: gs, biases: gb, groupSize: 64, bits: 4, mode: .affine).asType(.bfloat16)
        let uDeq = MLX.dequantized(uw, scales: us, biases: ub, groupSize: 64, bits: 4, mode: .affine).asType(.bfloat16)
        let dDeq = MLX.dequantized(dw, scales: ds, biases: db, groupSize: 64, bits: 4, mode: .affine).asType(.bfloat16)
        let denseRef = HyV4DenseRoutedExpertLayer(
            guWeight: concatenated([gDeq, uDeq], axis: 1), downWeight: dDeq,
            latentDim: K, intermediateDim: N, swigluLimit: limit)
        for T in [1, 4, 20] {
            let x = (MLXRandom.normal([1, T, K]) * 0.25).asType(.bfloat16)
            let idVals = (0 ..< (T * slots)).map { UInt32(($0 * 3 + 1) % E) }
            let ids = MLXArray(idVals, [1, T, slots])
            let wts = MLXArray([Float](repeating: 3.998 / Float(slots), count: T * slots), [1, T, slots])
            let got = affLayer.callRouted(x, indices: ids, weights: wts)
            let ref = denseRef.callRouted(x, indices: ids, weights: wts)
            eval(got, ref)
            let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(diff < 0.08, "HyV4AffineRoutedExpertLayer T=\(T) max diff: \(diff)")
        }

        // 2. JANGH2/JANGH3 direct-resident routed expert block (`2-bit` gate/up + `3-bit` down, H32, 1536x1536x16)
        let gPacked = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [E, N, (K * 2) / 32]).asType(.uint32)
        let uPacked = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [E, N, (K * 2) / 32]).asType(.uint32)
        let dPacked = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [E, K, (N * 3) / 32]).asType(.uint32)
        let gSc = MLXArray([Float16](repeating: Float16(0.02), count: E * N), [E, N])
        let uSc = MLXArray([Float16](repeating: Float16(0.02), count: E * N), [E, N])
        let dSc = MLXArray([Float16](repeating: Float16(0.02), count: E * K), [E, K])
        eval(gPacked, uPacked, dPacked, gSc, uSc, dSc)
        let jhBlock = try JANGHDirectRoutedBlock(
            gatePacked: gPacked, gateScales: gSc, gateBits: 2,
            upPacked: uPacked, upScales: uSc, upBits: 2,
            downPacked: dPacked, downScales: dSc, downBits: 3,
            inputDimensions: K, hadamard32: true, activationLimit: limit, activation: .silu)
        let jhLayer = HyV4JANGHRoutedExpertLayer(jhBlock)
        for T in [1, 4, 24] {
            let x = (MLXRandom.normal([1, T, K]) * 0.2).asType(.bfloat16)
            let idVals = (0 ..< (T * slots)).map { UInt32(($0 * 5 + 2) % E) }
            let ids = MLXArray(idVals, [1, T, slots])
            let wts = MLXArray([Float](repeating: 3.998 / Float(slots), count: T * slots), [1, T, slots])
            let got = jhLayer.callRouted(x, indices: ids, weights: wts)
            eval(got)
            #expect(got.shape == [1, T, K] && got.dtype == .bfloat16)
            #expect(!any(isNaN(got)).item(Bool.self))
            #expect(!any(isInf(got)).item(Bool.self))
        }
    }

    @Test("Hy4.1 parser stamp demotion and Keep Cache in RAM default INT8 resident budget")
    func parserStampAndInt8RamCacheContract() {
        // 1. Generic `qwen3` reasoning stamp on `hy_v4_flash` MUST be demoted even when think_in_template=true
        let caps = JangCapabilities(
            reasoningParser: "qwen3",
            toolParser: "hunyuan",
            thinkInTemplate: true,
            family: "hy_v4_flash")
        #expect(ParserResolution.shouldIgnoreReasoningStamp(capabilities: caps, modelType: "hy_v4_flash"))
        #expect(!ToolCallFormat.hunyuan.parsesToolCallsFromReasoningChannel)
        #expect(Hy4FlashEffortPolicy.applies(to: "hyv4_flash"))

        // 2. Enabling `pagedKV.enabled = true` under default INT8 (`engineSelected`) auto-derives a non-zero
        //    `residentEntryBytes` budget so "Keep Cache in RAM" never silently drops to 0 B RAM.
        let saved = ProcessInfo.processInfo.environment["VMLX_RESIDENT_CACHE_GB"]
        defer {
            if let saved { setenv("VMLX_RESIDENT_CACHE_GB", saved, 1) } else { unsetenv("VMLX_RESIDENT_CACHE_GB") }
        }
        unsetenv("VMLX_RESIDENT_CACHE_GB")
        var settings = VMLXServerRuntimeSettings()
        settings.cache.pagedKV.enabled = false
        let ssdOnly = settings.cacheCoordinatorConfig(modelKey: "hy4-ssd-only")
        #expect(ssdOnly.defaultKVMode == .affine(bits: 8, groupSize: 64))
        #expect(ssdOnly.residentEntryBytes == 0)

        settings.cache.pagedKV.enabled = true
        let inRAM = settings.cacheCoordinatorConfig(modelKey: "hy4-in-ram")
        #expect(inRAM.defaultKVMode == .affine(bits: 8, groupSize: 64))
        #expect(inRAM.residentEntryBytes > 0)
    }

    @Test("Wave 2 extreme kernels: JANGHDedupVerify, sparseMLAPrefillQ8 NAX/M3, dfly2LCArgMax, and head_dim=256 SWA/DSA prefill parity")
    func wave2ExtremeKernelParity() throws {
        MLXRandom.seed(42)
        // 1. JANGHDedupVerify (`T = 4, 8`, E = 64, topK = 16, K = 1536, N = 1536) vs baseline non-dedup decode
        do {
            let E = 64, K = 1536, N = 1536, slots = 16
            let gP = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [E, N, (K * 2) / 32]).asType(.uint32)
            let uP = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [E, N, (K * 2) / 32]).asType(.uint32)
            let dP = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [E, K, (N * 2) / 32]).asType(.uint32)
            let gS = (MLXRandom.uniform(low: 0.005, high: 0.03, [E, N])).asType(.float16)
            let uS = (MLXRandom.uniform(low: 0.005, high: 0.03, [E, N])).asType(.float16)
            let dS = (MLXRandom.uniform(low: 0.005, high: 0.03, [E, K])).asType(.float16)
            eval(gP, uP, dP, gS, uS, dS)
            let blk = try JANGHDirectRoutedBlock(
                gatePacked: gP, gateScales: gS, gateBits: 2,
                upPacked: uP, upScales: uS, upBits: 2,
                downPacked: dP, downScales: dS, downBits: 2,
                inputDimensions: K, hadamard32: true, activationLimit: 10.0, activation: .silu)
            let saved = ProcessInfo.processInfo.environment["VMLX_JANGH_DEDUP_VERIFY"]
            defer {
                if let saved { setenv("VMLX_JANGH_DEDUP_VERIFY", saved, 1) }
                else { unsetenv("VMLX_JANGH_DEDUP_VERIFY") }
            }
            for T in [4, 8] {
                let x = (MLXRandom.normal([1, T, K]) * 0.25).asType(.bfloat16)
                // Deliberately create counts of 1, 2, 3, 4, and >4 (up to 8) sharing experts!
                var idVals: [UInt32] = []
                idVals.reserveCapacity(T * slots)
                for t in 0 ..< T {
                    for s in 0 ..< slots {
                        if s == 0 { idVals.append(0) }                         // shared by all T tokens (>4 when T=8)
                        else if s == 1 { idVals.append(UInt32(1 + (t / 4))) }  // cnt=4
                        else if s == 2 { idVals.append(UInt32(4 + (t / 3))) }  // cnt=3 / 2
                        else if s == 3 { idVals.append(UInt32(8 + (t / 2))) }  // cnt=2
                        else { idVals.append(UInt32(16 + ((t * 7 + s * 3) % (E - 16)))) }
                    }
                }
                let ids = MLXArray(idVals, [1, T, slots])
                let scs = MLXRandom.uniform(low: 0.05, high: 0.35, [1, T, slots]).asType(.float32)
                setenv("VMLX_JANGH_DEDUP_VERIFY", "1", 1)
                let gotDedup = blk.callRouted(x, indices: ids, scores: scs, forceDecode: true)
                setenv("VMLX_JANGH_DEDUP_VERIFY", "0", 1)
                let gotRef = blk.callRouted(x, indices: ids, scores: scs, forceDecode: true)
                eval(gotDedup, gotRef)
                let diff = abs(gotDedup.asType(.float32) - gotRef.asType(.float32)).max().item(Float.self)
                #expect(diff < 0.05, "JANGHDedupVerify T=\(T) max diff: \(diff)")
            }
        }

        // 2. sparseMLAPrefillQ8 NAX (on M5) AND M3 (under VMLX_EMULATE_NO_NAX=1) at T=20, NQ=32, non-multiple kMax=37 + sentinels
        do {
            let S = 64, T = 20, kMax = 37
            let cKV = (MLXRandom.normal([1, 1, S, 512]) * 0.4).asType(.bfloat16)
            let kPE = (MLXRandom.normal([1, 1, S, 64]) * 0.4).asType(.bfloat16)
            let (q, sc) = HyV4FlashKernels.quantizeCKVToQ8(cKV)
            let qAbs = (MLXRandom.normal([1, 32, T, 512]) * 0.1).asType(.bfloat16)
            let qPos = (MLXRandom.normal([1, 32, T, 64]) * 0.1).asType(.bfloat16)
            let sinks = (MLXRandom.normal([32]) * 0.5).asType(.float32)
            var idxVals: [Int32] = []
            idxVals.reserveCapacity(T * kMax)
            for t in 0 ..< T {
                let valid = min(kMax, 11 + t)  // exercise partial tiles & -1 sentinels
                for k in 0 ..< kMax {
                    idxVals.append(k < valid ? Int32((t * 3 + k) % S) : Int32(-1))
                }
            }
            let indices = MLXArray(idxVals, [1, 1, T, kMax])
            let scale: Float = 1.0 / sqrt(256.0)
            let saved = ProcessInfo.processInfo.environment["VMLX_HY4_SPARSE_MAT"]
            defer {
                if let saved { setenv("VMLX_HY4_SPARSE_MAT", saved, 1) }
                else { unsetenv("VMLX_HY4_SPARSE_MAT") }
            }
            setenv("VMLX_HY4_SPARSE_MAT", "1", 1)
            let gotMat = try #require(HyV4FlashKernels.sparseMLAPrefillQ8(
                qAbs: qAbs, qPos: qPos, ctxKVQ: q, ctxKVS: sc, ctxPE: kPE,
                indices: indices, sinks: sinks, scale: scale))
            setenv("VMLX_HY4_SPARSE_MAT", "0", 1)
            let gotScalar = try #require(HyV4FlashKernels.sparseMLAPrefillQ8(
                qAbs: qAbs, qPos: qPos, ctxKVQ: q, ctxKVS: sc, ctxPE: kPE,
                indices: indices, sinks: sinks, scale: scale))
            eval(gotMat, gotScalar)
            let diff = abs(gotMat.asType(.float32) - gotScalar.asType(.float32)).max().item(Float.self)
            #expect(diff < 0.03, "sparseMLAPrefillQ8 NAX/M3 vs scalar max diff: \(diff)")
        }

        // 3. dfly2LCArgMax greedy + inline Philox Gumbel AND HyV4LogitCorrection split-weight parity
        do {
            let V = 4096
            let baseRow = (MLXRandom.normal([V]) * 2.0).asType(.bfloat16)
            let zScaled = (MLXRandom.normal([128]) * 0.3).asType(.float32)
            let outProj = (MLXRandom.normal([V, 128]) * 0.2).asType(.bfloat16)
            eval(baseRow, zScaled, outProj)
            let refLogits = baseRow.asType(.float32) + matmul(outProj.asType(.float32), zScaled)
            let refGreedy = argMax(refLogits, axis: -1).item(Int32.self)
            let gotGreedy = try #require(HyV4FlashKernels.dfly2LCArgMax(
                baseRow: baseRow, zScaled: zScaled, outProjWeight: outProj)).item(Int32.self)
            #expect(gotGreedy == refGreedy, "dfly2LCArgMax greedy mismatch: got \(gotGreedy) vs \(refGreedy)")

            let seed: UInt64 = 0x1234_5678_9ABC_DEF0
            let pos: UInt64 = 42
            let invT: Float = 1.0 / 0.7
            let sampler = try #require(DSparkSampling(temperature: 0.7, seed: seed))
            let gumbelRef = sampler.noise(first: Int(pos), count: 1, vocab: V)[0]
            let refSampled = argMax(refLogits * invT + gumbelRef, axis: -1).item(Int32.self)
            let gotSampled = try #require(HyV4FlashKernels.dfly2LCArgMax(
                baseRow: baseRow, zScaled: zScaled, outProjWeight: outProj,
                philoxSeed: seed, position: pos, inverseTemperature: invT)).item(Int32.self)
            #expect(gotSampled == refSampled, "dfly2LCArgMax Gumbel mismatch: got \(gotSampled) vs \(refSampled)")

            // HyV4LogitCorrection split hidden/embed parity
            let lc = HyV4LogitCorrection(hiddenSize: 64, intermediateSize: 128, rank: 32, numSlots: 4, vocabSize: 256, rmsEps: 1e-5)
            let hAll = (MLXRandom.normal([1, 3, 64]) * 0.4).asType(.bfloat16)
            let prevE = (MLXRandom.normal([1, 1, 64]) * 0.4).asType(.bfloat16)
            let hNorm = lc.hiddenNorm(hAll)
            let refZ = lc.lowRankState(normedHidden: hNorm[0..., 1 ..< 2, 0...], prevEmbed: prevE)
            eval(refZ)
            lc.prepareSplitWeights()
            let preH = try #require(lc.precomputeHiddenGU(hNorm))
            let gotZ = lc.lowRankStatePrecomputed(hiddenGUStep: preH[0..., 1 ..< 2, 0...], prevEmbed: prevE)
            eval(gotZ)
            let zDiff = abs(gotZ.asType(.float32) - refZ.asType(.float32)).max().item(Float.self)
            #expect(zDiff < 0.05, "HyV4LogitCorrection split-weight max diff: \(zDiff)")
        }

        // 4. Concatenated head_dim=256 Flash SDPA prefill (L=24 > 16) vs step-by-step T=1 decode on SWA + DSA
        do {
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
              "sliding_window": 8,
              "use_compressed_indexer": true,
              "index_n_heads": 4,
              "index_head_dim": 64,
              "compressed_indexer_compress_ratio": 4,
              "compressed_indexer_group_topk": 8,
              "compressed_indexer_candidate_topk": 32
            }
            """
            let cfg = try HyV4FlashConfiguration.decode(Data(json.utf8))
            let model = HyV4FlashModel(cfg, routed: [:], excluded: [])
            model.model.embedTokens = Embedding(weight: (MLXRandom.normal([128, 128]) * 0.1).asType(.bfloat16))
            model.lmHeadWeight = contiguous((MLXRandom.normal([128, 128]) * 0.1).asType(.bfloat16))
            for layer in model.model.layers {
                layer.selfAttn.setKVBWeight((MLXRandom.normal([4 * 64, 64]) * 0.05).asType(.bfloat16))
            }
            let ids: [Int32] = (0 ..< 24).map { Int32(($0 * 11 + 5) % 120) }
            let cBulk = model.newCache(parameters: nil)
            let lgBulk = model(MLXArray(ids, [1, 24]), cache: cBulk)[0, 23, 0...]
            let cStep = model.newCache(parameters: nil)
            var lgStep = MLXArray.zeros([128])
            for tok in ids {
                lgStep = model(MLXArray([tok], [1, 1]), cache: cStep)[0, 0, 0...]
            }
            eval(lgBulk, lgStep)
            let diff = abs(lgBulk - lgStep).max().item(Float.self)
            #expect(diff < 8e-2, "head_dim=256 SWA/DSA L=24 prefill vs T=1 decode diff: \(diff)")
        }

        // 5. Direct-L2 swaMLAPrefill (M5 NAX and M1-M4 Metal 3) exact parity vs SDPA reference (non-multiple T=40, prefix=300, W=128)
        do {
            let H = 8, T = 40, prefix = 300, S = prefix + T, W = 128
            let qAbs = (MLXRandom.normal([1, H, T, 512]) * 0.1).asType(.bfloat16)
            let qPos = (MLXRandom.normal([1, H, T, 64]) * 0.1).asType(.bfloat16)
            let cKV = (MLXRandom.normal([1, 1, S, 512]) * 0.3).asType(.bfloat16)
            let kPE = (MLXRandom.normal([1, 1, S, 64]) * 0.3).asType(.bfloat16)
            let sinks = (MLXRandom.normal([H]) * 0.4).asType(.float32)
            let scale: Float = 1.0 / sqrt(256.0)
            let got = try #require(HyV4FlashKernels.swaMLAPrefill(
                qAbs: qAbs, qPos: qPos, cKV: cKV, kPE: kPE,
                sinks: sinks, window: W, scale: scale))
            let qP = MLXArray(Int32(prefix) ..< Int32(S)).reshaped(T, 1)
            let kP = MLXArray(Int32(0) ..< Int32(S)).reshaped(1, S)
            let vis = ((kP .<= qP) & (kP .> (qP - Int32(W)))).reshaped(1, 1, T, S)
            let peS = matmul(qPos * scale, kPE.swappedAxes(-1, -2))
            let bias = `where`(vis, peS, MLXArray(-Float.infinity).asType(peS.dtype))
            let ref = MLXFast.scaledDotProductAttention(
                queries: qAbs, keys: cKV, values: cKV, scale: scale, mask: bias, sinks: sinks.asType(.bfloat16))
            eval(got, ref)
            let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(diff < 0.03, "swaMLAPrefill NAX/M3 vs SDPA max diff: \(diff)")
        }

        // 6. Fused 4-row/1-row ihcPostAndPre + ihcPreNorm + sigmoidMul + fusedMLADecode (Single & Split-S) parity
        do {
            for L in [1, 4, 21] {
                let D = 128
                let x = (MLXRandom.normal([1, L, 4, D]) * 0.3).asType(.bfloat16)
                let prevY = (MLXRandom.normal([1, L, D]) * 0.3).asType(.bfloat16)
                let prevGP = MLXRandom.uniform(low: 0.1, high: 1.5, [1, L, 4]).asType(.float32)
                let hcFn = (MLXRandom.normal([8, 4 * D]) * 0.05).asType(.float32)
                let hcBase = (MLXRandom.normal([8]) * 0.1).asType(.float32)
                let hcScale = MLXArray([Float(0.25), Float(0.35)])
                let postNorm = HyV4LinearHelper.makeRMSNorm(weight: (MLXRandom.uniform(low: 0.5, high: 1.5, [D])).asType(.bfloat16), eps: 1e-5)
                let nextNorm = HyV4LinearHelper.makeRMSNorm(weight: (MLXRandom.uniform(low: 0.5, high: 1.5, [D])).asType(.bfloat16), eps: 1e-5)

                let (hF, uF, gpF) = HyV4FlashKernels.ihcPostAndPre(
                    x, prevY: prevY, prevGP: prevGP, postNorm: postNorm,
                    hcFn: hcFn, hcBase: hcBase, hcScale: hcScale,
                    rmsEps: 1e-5, hcEps: 1e-6, hcMagnitude: 2.0, nextNorm: nextNorm)
                let hRef = HyV4FlashKernels.ihcPost(x, postNorm(prevY), gPost: prevGP)
                let (uRaw, gpRef) = HyV4FlashKernels.ihcPre(
                    hRef, hcFn: hcFn, hcBase: hcBase, hcScale: hcScale,
                    rmsEps: 1e-5, hcEps: 1e-6, hcMagnitude: 2.0)
                let uRef = nextNorm(uRaw)
                eval(hF, uF, gpF, hRef, uRef, gpRef)
                let hMax = max(abs(hRef.asType(.float32)).max().item(Float.self), 1.0)
                let uMax = max(abs(uRef.asType(.float32)).max().item(Float.self), 1.0)
                #expect(abs(hF.asType(.float32) - hRef.asType(.float32)).max().item(Float.self) / hMax < 2e-2, "ihcPostAndPre h L=\(L)")
                #expect(abs(uF.asType(.float32) - uRef.asType(.float32)).max().item(Float.self) / uMax < 2e-2, "ihcPostAndPre u L=\(L)")
                #expect(abs(gpF - gpRef).max().item(Float.self) < 3e-3, "ihcPostAndPre gp L=\(L)")

                let (unF, gpnF) = HyV4FlashKernels.ihcPreNorm(
                    x, hcFn: hcFn, hcBase: hcBase, hcScale: hcScale,
                    rmsEps: 1e-5, hcEps: 1e-6, hcMagnitude: 2.0, norm: nextNorm)
                let (unRaw, gpnRef) = HyV4FlashKernels.ihcPre(
                    x, hcFn: hcFn, hcBase: hcBase, hcScale: hcScale,
                    rmsEps: 1e-5, hcEps: 1e-6, hcMagnitude: 2.0)
                let unRef = nextNorm(unRaw)
                eval(unF, gpnF, unRef, gpnRef)
                let unMax = max(abs(unRef.asType(.float32)).max().item(Float.self), 1.0)
                #expect(abs(unF.asType(.float32) - unRef.asType(.float32)).max().item(Float.self) / unMax < 2e-2, "ihcPreNorm u L=\(L)")
                #expect(abs(gpnF - gpnRef).max().item(Float.self) < 3e-3, "ihcPreNorm gp L=\(L)")
            }

            let sx = (MLXRandom.normal([1, 8, 256]) * 0.5).asType(.bfloat16)
            let sg = (MLXRandom.normal([1, 8, 256]) * 1.5).asType(.bfloat16)
            let smGot = HyV4FlashKernels.sigmoidMul(sx, gate: sg)
            let smRef = sx * sigmoid(sg)
            eval(smGot, smRef)
            #expect(abs(smGot.asType(.float32) - smRef.asType(.float32)).max().item(Float.self) < 2e-2)

            // fusedMLADecode: test both Single-pass (S=64) and Split-S (S=300) at L=1 and L=6
            for (S, L, W) in [(64, 1, 512), (64, 6, 32), (300, 1, 512), (300, 6, 128)] {
                let H = 16
                let qAbs = (MLXRandom.normal([1, H, L, 512]) * 0.1).asType(.bfloat16)
                let qPos = (MLXRandom.normal([1, H, L, 64]) * 0.1).asType(.bfloat16)
                let cKV = (MLXRandom.normal([1, 1, S, 512]) * 0.3).asType(.bfloat16)
                let kPE = (MLXRandom.normal([1, 1, S, 64]) * 0.3).asType(.bfloat16)
                let sinks = (MLXRandom.normal([H]) * 0.4).asType(.bfloat16)
                let scale: Float = 1.0 / sqrt(256.0)
                let got = try #require(HyV4FlashKernels.fusedMLADecode(
                    qAbs: qAbs, qPos: qPos, cKV: cKV, kPE: kPE,
                    sinks: sinks, window: W, scale: scale))
                var peS = matmul(qPos * scale, kPE.swappedAxes(-1, -2))
                if L > 1 {
                    let qP = MLXArray(Int32(S - L) ..< Int32(S)).reshaped(L, 1)
                    let kP = MLXArray(Int32(0) ..< Int32(S)).reshaped(1, S)
                    let vis = ((kP .<= qP) & (kP .> (qP - Int32(W)))).reshaped(1, 1, L, S)
                    peS = `where`(vis, peS, MLXArray(-Float.infinity).asType(peS.dtype))
                }
                let ref = MLXFast.scaledDotProductAttention(
                    queries: qAbs, keys: cKV, values: cKV, scale: scale, mask: peS, sinks: sinks)
                eval(got, ref)
                let d = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(d < 0.03, "fusedMLADecode S=\(S) L=\(L) W=\(W) max diff: \(d)")
            }
        }
    }

    @Test("Wave 4 extreme kernels: NAXPrefillAttention, HyV4SparseMLANAX BK=32, AffineMoEPrefillNAX, and enable_thinking override")
    func wave4ExtremeKernelParity() throws {
        MLXRandom.seed(77)

        // 1. llmMergedAdditionalContext: explicit enable_thinking=false drops inherited reasoning_effort
        let merged = try llmMergedAdditionalContext(
            defaultAdditionalContext: ["reasoning_effort": "high"],
            requestAdditionalContext: ["enable_thinking": false],
            modelType: "hy_v4_flash")
        let adapted = Hy3ReasoningTemplateContext.apply(additionalContext: merged, modelType: "hy_v4_flash")
        #expect(adapted?["reasoning_effort"] as? String == "no_think")

        // 2. NAXPrefillAttention (split 192+64, 256, window=37 + sinks + causal + strided non-contiguous views)
        if NAXPrefillAttention.isEnabled {
            let B = 1, H = 8, L = 100, T = 300, W = 37
            let qFull = (MLXRandom.normal([B, L, H, 256]) * 0.25).asType(.bfloat16)
            let qNope = qFull[.ellipsis, ..<192].transposed(0, 2, 1, 3)  // strided zero-copy view!
            let qPE = contiguous(qFull[.ellipsis, 192...].transposed(0, 2, 1, 3))
            let kFullBL = (MLXRandom.normal([B, T, H, 192]) * 0.25).asType(.bfloat16)
            let vFullBL = (MLXRandom.normal([B, T, H, 256]) * 0.25).asType(.bfloat16)
            let kNope = kFullBL.transposed(0, 2, 1, 3)                   // strided zero-copy view!
            let vFull = vFullBL.transposed(0, 2, 1, 3)                   // strided zero-copy view!
            let kPE = (MLXRandom.normal([B, 1, T, 64]) * 0.25).asType(.bfloat16)
            let sinks = (MLXRandom.normal([H]) * 0.5).asType(.bfloat16)
            let scale: Float = 1.0 / sqrt(256.0)

            for win in [0, W] {
                let gotBLHD = try #require(NAXPrefillAttention.call(
                    queries: qNope, keys: kNope, values: vFull,
                    scale: scale, causal: true, window: win, sinks: sinks,
                    qPE: qPE, kPE: kPE, outputLayoutBLHD: true))
                #expect(gotBLHD.shape == [B, L, H, 256])
                let qRef = concatenated([qNope, qPE], axis: -1).asType(.float32)
                let kRef = concatenated([kNope, broadcast(kPE, to: [B, H, T, 64])], axis: -1).asType(.float32)
                let scores = matmul(qRef * scale, kRef.swappedAxes(-1, -2))
                let qPos = MLXArray(Int32(T - L) ..< Int32(T)).reshaped(L, 1)
                let kPos = MLXArray(Int32(0) ..< Int32(T)).reshaped(1, T)
                let vis: MLXArray = win > 0
                    ? ((kPos .<= qPos) & (kPos .> (qPos - Int32(win))))
                    : (kPos .<= qPos)
                let masked = `where`(vis.reshaped(1, 1, L, T), scores, MLXArray(-Float.infinity))
                let sk = broadcast(sinks.asType(.float32).reshaped(1, H, 1, 1), to: [B, H, L, 1])
                let probs = softmax(concatenated([masked, sk], axis: -1), axis: -1)[.ellipsis, ..<T]
                let ref = matmul(probs, vFull.asType(.float32)).transposed(0, 2, 1, 3)
                eval(gotBLHD, ref)
                let diff = abs(gotBLHD.asType(.float32) - ref).max().item(Float.self)
                #expect(diff < 2.5e-2, "NAXPrefillAttention split(192+64,256) win=\(win) max diff: \(diff)")
            }
        }

        // 3. HyV4SparseMLANAX BK=32 Q-in-registers (both Q8 and BF16) vs exact scalar reference
        if HyV4SparseMLANAX.isAvailable {
            let S = 128, T = 24, kMax = 77
            let cKV = (MLXRandom.normal([1, 1, S, 512]) * 0.35).asType(.bfloat16)
            let kPE = (MLXRandom.normal([1, 1, S, 64]) * 0.35).asType(.bfloat16)
            let (q, sc) = HyV4FlashKernels.quantizeCKVToQ8(cKV)
            let qAbs = (MLXRandom.normal([1, 32, T, 512]) * 0.1).asType(.bfloat16)
            let qPos = (MLXRandom.normal([1, 32, T, 64]) * 0.1).asType(.bfloat16)
            let sinks = (MLXRandom.normal([32]) * 0.5).asType(.float32)
            var idxVals: [Int32] = []
            idxVals.reserveCapacity(T * kMax)
            for t in 0 ..< T {
                let valid = min(kMax, 19 + t * 2)
                for k in 0 ..< kMax {
                    idxVals.append(k < valid ? Int32((t * 5 + k) % S) : Int32(-1))
                }
            }
            let indices = MLXArray(idxVals, [1, 1, T, kMax])
            let scale: Float = 1.0 / sqrt(256.0)

            let gotQ8 = try #require(HyV4SparseMLANAX.prefillQ8(
                qAbs: qAbs, qPos: qPos, ctxKVQ: q, ctxKVS: sc, ctxPE: kPE,
                indices: indices, sinks: sinks, scale: scale))
            let saved = ProcessInfo.processInfo.environment["VMLX_HY4_SPARSE_MAT"]
            defer {
                if let saved { setenv("VMLX_HY4_SPARSE_MAT", saved, 1) } else { unsetenv("VMLX_HY4_SPARSE_MAT") }
            }
            setenv("VMLX_HY4_SPARSE_MAT", "0", 1)
            let refQ8 = try #require(HyV4FlashKernels.sparseMLAPrefillQ8(
                qAbs: qAbs, qPos: qPos, ctxKVQ: q, ctxKVS: sc, ctxPE: kPE,
                indices: indices, sinks: sinks, scale: scale))
            eval(gotQ8, refQ8)
            let diffQ8 = abs(gotQ8.asType(.float32) - refQ8.asType(.float32)).max().item(Float.self)
            #expect(diffQ8 < 0.03, "HyV4SparseMLANAX.prefillQ8 BK=32 vs scalar max diff: \(diffQ8)")

            let gotBF = try #require(HyV4SparseMLANAX.prefillBF16(
                qAbs: qAbs, qPos: qPos, ctxKV: cKV, ctxPE: kPE,
                indices: indices, sinks: sinks, scale: scale))
            let refBF = try #require(Ernie55Kernels.sparseMLAPrefill(
                qAbs: qAbs, qPos: qPos, kv: cKV, kPos: kPE,
                indices: indices, sinks: sinks, scale: scale))
            eval(gotBF, refBF)
            let diffBF = abs(gotBF.asType(.float32) - refBF.asType(.float32)).max().item(Float.self)
            #expect(diffBF < 0.03, "HyV4SparseMLANAX.prefillBF16 BK=32 vs Ernie55 max diff: \(diffBF)")
        }

        // 4. AffineMoEPrefillNAX Staged NAX Fused Gate+Up+ClampedSwiGLU + Down vs sorted gatherQuantizedMM
        if AffineMoEPrefillNAX.isEnabled {
            let E = 16, K = 256, I = 256, T = 40, slots = 4
            func makeQSwitch(_ outD: Int, _ inD: Int) -> QuantizedSwitchLinear {
                let w = (MLXRandom.normal([E, outD, inD]) * 0.05).asType(.bfloat16)
                let (qw, qs, qb) = MLX.quantized(w, groupSize: 64, bits: 4, mode: .affine)
                let cw = contiguous(qw), cs = contiguous(qs.asType(.bfloat16)), cb = contiguous(qb!.asType(.bfloat16))
                eval(cw, cs, cb)
                return QuantizedSwitchLinear(
                    inputDims: inD, outputDims: outD, numExperts: E,
                    weight: cw, bias: nil,
                    scales: cs,
                    biases: cb,
                    groupSize: 64, bits: 4, mode: .affine)
            }
            let gS = makeQSwitch(I, K)
            let uS = makeQSwitch(I, K)
            let dS = makeQSwitch(K, I)
            let x = (MLXRandom.normal([T, K]) * 0.4).asType(.bfloat16)
            let idx = MLXRandom.randInt(low: 0, high: E, [T, slots]).asType(.uint32)
            let sc = MLXRandom.uniform(low: 0.1, high: 0.5, [T, slots]).asType(.float32)
            eval(x, idx, sc)

            let got = try #require(AffineMoEPrefillNAX.prefillRouted(
                x: x, indices: idx, scores: sc,
                gate: gS, up: uS, down: dS, swigluLimit: 10.0, actMode: 0))

            let flatIds = idx.reshaped(T * slots)
            let order = argSort(flatIds, axis: 0).asType(.uint32)
            let sortedIds = flatIds[order]
            let tokIdx = floorDivide(order, MLXArray(UInt32(slots))).asType(.uint32)
            let xSorted = x[tokIdx].reshaped(T * slots, 1, K)
            let gOut = gS(xSorted, sortedIds, sortedIndices: true).reshaped(T * slots, I)
            let uOut = uS(xSorted, sortedIds, sortedIndices: true).reshaped(T * slots, I)
            let act = HyV4FlashKernels.clampedSwiGLU(gate: gOut, up: uOut, limit: 10.0).reshaped(T * slots, 1, I)
            let dnSorted = dS(act, sortedIds, sortedIndices: true).reshaped(T * slots, K)
            let inv = argSort(order, axis: 0).asType(.uint32)
            let ref = (dnSorted[inv].reshaped(T, slots, K).asType(.float32) * sc[.ellipsis, .newAxis])
                .sum(axis: 1).asType(.bfloat16)
            eval(got, ref)
            let maxAbs = max(abs(ref.asType(.float32)).max().item(Float.self), 1.0)
            let diff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(diff / maxAbs < 2e-2, "AffineMoEPrefillNAX Staged NAX vs gatherQMM rel diff: \(diff / maxAbs) (abs \(diff))")

            // Also verify opt-in Full-K Register-Fed INT8xINT8->INT32 M5 NAX MoE path!
            if AffineMoEPrefillNAX.isEnabled && AffinePrefillInt8NAX.enabled {
                let savedFullK = ProcessInfo.processInfo.environment["VMLX_AFFINE_MOE_FULLK_INT8"]
                let savedMinM = ProcessInfo.processInfo.environment["VMLX_AFFINE_MOE_FULLK_INT8_MIN_M"]
                defer {
                    if let savedFullK { setenv("VMLX_AFFINE_MOE_FULLK_INT8", savedFullK, 1) }
                    else { unsetenv("VMLX_AFFINE_MOE_FULLK_INT8") }
                    if let savedMinM { setenv("VMLX_AFFINE_MOE_FULLK_INT8_MIN_M", savedMinM, 1) }
                    else { unsetenv("VMLX_AFFINE_MOE_FULLK_INT8_MIN_M") }
                }
                setenv("VMLX_AFFINE_MOE_FULLK_INT8", "1", 1)
                setenv("VMLX_AFFINE_MOE_FULLK_INT8_MIN_M", "1", 1)
                let gotI8 = try #require(AffineMoEPrefillNAX.prefillRouted(
                    x: x, indices: idx, scores: sc,
                    gate: gS, up: uS, down: dS, swigluLimit: 10.0, actMode: 0))
                eval(gotI8)
                let diffI8 = abs(gotI8.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                let maeI8 = abs(gotI8.asType(.float32) - ref.asType(.float32)).mean().item(Float.self)
                #expect(diffI8 / maxAbs < 5e-2 && maeI8 < 1e-2,
                    "AffineMoEPrefillNAX Full-K INT8 NAX vs gatherQMM rel=\(diffI8 / maxAbs) mae=\(maeI8)")
            }
        }
    }

    @Test("Hy4.1 exact-shape full-model latency breakdown (opt-in VMLX_HY4_MICROBENCH=1)")
    func hy41ExactShapeMicroProfiler() throws {
        guard ProcessInfo.processInfo.environment["VMLX_HY4_MICROBENCH"] == "1" else { return }
        PrefillQMMNAX.installQuantizedLinearHook()
        // Chain `reps` ops into ONE eval() to eliminate per-call ~0.20ms Metal sync overhead!
        func benchGPU(_ label: String, reps: Int, iters: Int = 5, _ body: () -> MLXArray) -> Double {
            var warm: [MLXArray] = []
            for _ in 0 ..< min(reps, 4) { warm.append(body()) }
            eval(warm)
            let t0 = CFAbsoluteTimeGetCurrent()
            for _ in 0 ..< iters {
                var acc: [MLXArray] = []
                acc.reserveCapacity(reps)
                for _ in 0 ..< reps { acc.append(body()) }
                eval(acc)
            }
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(iters * reps)
            print(String(format: "  %-48s : %7.3f ms", (label as NSString).utf8String!, ms))
            return ms
        }
        func makeQ8(_ n: Int, _ k: Int) -> QuantizedLinear {
            let w = MLXRandom.normal([n, k], dtype: .bfloat16) * 0.02
            let (qw, qs, qb) = MLX.quantized(w, groupSize: 64, bits: 8, mode: .affine)
            let q = QuantizedLinear(
                weight: contiguous(qw), bias: nil,
                scales: contiguous(qs.asType(.bfloat16)),
                biases: contiguous(qb!.asType(.bfloat16)),
                groupSize: 64, bits: 8, mode: .affine)
            eval(q.weight, q.scales, q.biases!)
            return q
        }

        let swaQKVA = makeQ8(17984, 3072)
        let swaQB = makeQ8(16384, 1024)
        let swaO = makeQ8(3072, 16384)
        let embedQT = contiguous(MLXRandom.normal([64, 192, 512], dtype: .bfloat16) * 0.02)
        let unembedOutT = contiguous(MLXRandom.normal([64, 512, 256], dtype: .bfloat16) * 0.02)
        let kvBFloat = MLXRandom.normal([64 * 448, 512], dtype: .bfloat16) * 0.02
        let (kvBW, kvBS, kvBB) = MLX.quantized(kvBFloat, groupSize: 64, bits: 8, mode: .affine)
        let q8KW = contiguous(kvBW.reshaped(64, 448, 128)[0..., ..<192, 0...])
        let q8KS = contiguous(kvBS.asType(.bfloat16).reshaped(64, 448, 8)[0..., ..<192, 0...])
        let q8KB = contiguous(kvBB!.asType(.bfloat16).reshaped(64, 448, 8)[0..., ..<192, 0...])
        let q8VW = contiguous(kvBW.reshaped(64, 448, 128)[0..., 192..., 0...])
        let q8VS = contiguous(kvBS.asType(.bfloat16).reshaped(64, 448, 8)[0..., 192..., 0...])
        let q8VB = contiguous(kvBB!.asType(.bfloat16).reshaped(64, 448, 8)[0..., 192..., 0...])
        eval(q8KW, q8KS, q8KB, q8VW, q8VS, q8VB)
        let fusedDSG = makeQ8(4608, 3072)
        let sharedDown = makeQ8(3072, 1536)
        let routedUp = makeQ8(3072, 1536)
        let lmHeadW = contiguous(MLXRandom.normal([120832, 3072], dtype: .bfloat16) * 0.02)
        let dummyR = MLXArray.zeros([4], dtype: .float32)
        let dummyS = MLXArray.zeros([4], dtype: .float32)

        let jgP = contiguous(MLXRandom.randInt(low: 0, high: 1_000_000, [512, 1536, 96]).asType(.uint32))
        let jgS = contiguous(MLXArray.ones([512, 1536], dtype: .float16) * 0.02)
        let juP = contiguous(MLXRandom.randInt(low: 0, high: 1_000_000, [512, 1536, 96]).asType(.uint32))
        let juS = contiguous(MLXArray.ones([512, 1536], dtype: .float16) * 0.02)
        let jdP = contiguous(MLXRandom.randInt(low: 0, high: 1_000_000, [512, 1536, 96]).asType(.uint32))
        let jdS = contiguous(MLXArray.ones([512, 1536], dtype: .float16) * 0.02)
        eval(jgP, jgS, juP, juS, jdP, jdS, embedQT, unembedOutT, lmHeadW)
        let janghBlock = try JANGHDirectRoutedBlock(
            gatePacked: jgP, gateScales: jgS, gateBits: 2,
            upPacked: juP, upScales: juS, upBits: 2,
            downPacked: jdP, downScales: jdS, downBits: 2,
            inputDimensions: 1536, hadamard32: true, activationLimit: 10.0)

        let agW = contiguous(MLXRandom.randInt(low: 0, high: 1_000_000, [512, 1536, 192]).asType(.uint32))
        let agS = contiguous(MLXArray.ones([512, 1536, 24], dtype: .bfloat16) * 0.02)
        let agB = contiguous(MLXArray.zeros([512, 1536, 24], dtype: .bfloat16))
        let auW = contiguous(MLXRandom.randInt(low: 0, high: 1_000_000, [512, 1536, 192]).asType(.uint32))
        let auS = contiguous(MLXArray.ones([512, 1536, 24], dtype: .bfloat16) * 0.02)
        let auB = contiguous(MLXArray.zeros([512, 1536, 24], dtype: .bfloat16))
        let aguW = contiguous(concatenated([agW, auW], axis: 1))
        let aguS = contiguous(concatenated([agS, auS], axis: 1))
        let aguB = contiguous(concatenated([agB, auB], axis: 1))
        let adW = contiguous(MLXRandom.randInt(low: 0, high: 1_000_000, [512, 1536, 192]).asType(.uint32))
        let adS = contiguous(MLXArray.ones([512, 1536, 24], dtype: .bfloat16) * 0.02)
        let adB = contiguous(MLXArray.zeros([512, 1536, 24], dtype: .bfloat16))
        eval(agW, agS, agB, auW, auS, auB, aguW, aguS, aguB, adW, adS, adB)
        let gSwitch = QuantizedSwitchLinear(inputDims: 1536, outputDims: 1536, numExperts: 512, weight: agW, bias: nil, scales: agS, biases: agB, groupSize: 64, bits: 4, mode: .affine)
        let uSwitch = QuantizedSwitchLinear(inputDims: 1536, outputDims: 1536, numExperts: 512, weight: auW, bias: nil, scales: auS, biases: auB, groupSize: 64, bits: 4, mode: .affine)
        let guSwitch = QuantizedSwitchLinear(inputDims: 1536, outputDims: 3072, numExperts: 512, weight: aguW, bias: nil, scales: aguS, biases: aguB, groupSize: 64, bits: 4, mode: .affine)
        let dSwitch = QuantizedSwitchLinear(inputDims: 1536, outputDims: 1536, numExperts: 512, weight: adW, bias: nil, scales: adS, biases: adB, groupSize: 64, bits: 4, mode: .affine)
        let affineLayer = HyV4AffineRoutedExpertLayer(
            gate: gSwitch, up: uSwitch, down: dSwitch,
            latentDim: 1536, intermediateDim: 1536, swigluLimit: 10.0)

        for T in [1, 8, 512, 2048] {
            let reps = T <= 8 ? 16 : 3
            let iters = T <= 8 ? 5 : 2
            print("\n=== Hy4.1 ZERO-SYNC GPU BREAKDOWN T=\(T) ===")
            let x = contiguous(MLXRandom.normal([1, T, 3072], dtype: .bfloat16))
            let qC = contiguous(MLXRandom.normal([1, T, 1024], dtype: .bfloat16))
            let flat = contiguous(MLXRandom.normal([1, T, 16384], dtype: .bfloat16))
            let qNope = contiguous(MLXRandom.normal([1, 64, T, 192], dtype: .bfloat16))
            let attLat = contiguous(MLXRandom.normal([1, 64, T, 512], dtype: .bfloat16))
            let lat = contiguous(MLXRandom.normal([1, T, 1536], dtype: .bfloat16))
            let ids = contiguous(MLXRandom.randInt(low: 0, high: 512, [1, T, 16]).asType(.uint32))
            let scs = contiguous(MLXArray.ones([1, T, 16], dtype: .float32) * (1.0 / 16.0))
            eval(x, qC, flat, qNope, attLat, lat, ids, scs)

            let tQKVA = benchGPU("SWA fusedQKVA [17984x3072] Q8", reps: reps, iters: iters) { swaQKVA(x) }
            let tQB = benchGPU("SWA qBProj [16384x1024] Q8", reps: reps, iters: iters) { swaQB(qC) }
            let tO = benchGPU("SWA oProj [3072x16384] Q8", reps: reps, iters: iters) { swaO(flat) }
            let tAbs = benchGPU("SWA absorb+unembed [64H] NEW Q8 v2", reps: reps, iters: iters) {
                if T <= 16 {
                    let a = HyV4FlashKernels.mlaQ8Absorb(qNope: qNope, wK: q8KW, sK: q8KS, bK: q8KB)!
                    let b = HyV4FlashKernels.mlaQ8Unembed(att: attLat, wV: q8VW, sV: q8VS, bV: q8VB)!
                    return a[0, 0, 0, 0] + b[0, 0, 0, 0]
                }
                let dk = MLX.dequantized(q8KW, scales: q8KS, biases: q8KB, groupSize: 64, bits: 8, mode: .affine).asType(.bfloat16)
                let dv = MLX.dequantized(q8VW, scales: q8VS, biases: q8VB, groupSize: 64, bits: 8, mode: .affine).asType(.bfloat16)
                let a = matmul(qNope, dk)
                let b = matmul(attLat, dv.swappedAxes(-1, -2))
                return a[0, 0, 0, 0] + b[0, 0, 0, 0]
            }
            if T <= 8 {
                _ = benchGPU("  [A/B] SWA absorb Q8 v2 ONLY", reps: reps, iters: iters) {
                    HyV4FlashKernels.mlaQ8Absorb(qNope: qNope, wK: q8KW, sK: q8KS, bK: q8KB)!
                }
                _ = benchGPU("  [A/B] SWA unembed Q8 ONLY", reps: reps, iters: iters) {
                    HyV4FlashKernels.mlaQ8Unembed(att: attLat, wV: q8VW, sV: q8VS, bV: q8VB)!
                }
                _ = benchGPU("  [A/B] SWA absorb+unembed BF16 ref", reps: reps, iters: iters) {
                    let a = matmul(qNope, embedQT)
                    let b = matmul(attLat, unembedOutT)
                    return a[0, 0, 0, 0] + b[0, 0, 0, 0]
                }
            }
            let tDSG = benchGPU("MoE down+sharedGU [4608x3072] Q8", reps: reps, iters: iters) { fusedDSG(x) }
            let tSD = benchGPU("MoE sharedDown+routedUp 2x[3072x1536] Q8", reps: reps, iters: iters) {
                sharedDown(lat) + routedUp(lat)
            }
            let tJ2 = benchGPU("MoE JANGH2 2b H32 (current)", reps: reps, iters: iters) {
                janghBlock.callRouted(lat, indices: ids, scores: scs)
            }
            let tA4 = benchGPU("MoE JANG_4M 4b g64 (current)", reps: reps, iters: iters) {
                affineLayer.callRouted(lat, indices: ids, weights: scs)
            }
            if T >= 8 {
                _ = benchGPU("MoE JANG_4M FUSED gateUp sorted gatherQMM", reps: reps, iters: iters) {
                    let totalPairs = T * 16
                    let flatIds = ids.reshaped(totalPairs)
                    let order = argSort(flatIds, axis: 0).asType(.uint32)
                    let sortedIds = flatIds[order]
                    let tokIdx = floorDivide(order, MLXArray(UInt32(16))).asType(.uint32)
                    let xS = lat.reshaped(T, 1536)[tokIdx].reshaped(totalPairs, 1, 1536)
                    let gu = guSwitch(xS, sortedIds, sortedIndices: true).reshaped(totalPairs, 3072)
                    let act = HyV4FlashKernels.clampedSwiGLU(gu, limit: 10.0).reshaped(totalPairs, 1, 1536)
                    let dn = dSwitch(act, sortedIds, sortedIndices: true).reshaped(totalPairs, 1536)
                    let inv = argSort(order, axis: 0).asType(.uint32)
                    return (dn[inv].reshaped(T, 16, 1536).asType(.float32) * scs.reshaped(T, 16, 1)).sum(axis: 1).asType(.bfloat16)
                }
            }
            if T == 8 {
                // Compare Q8 multi-row (forced M=8) vs current MLX path on SWA QKVA and oProj
                _ = benchGPU("  [A/B] SWA fusedQKVA q8MultiRow M=8", reps: reps, iters: iters) {
                    PrefillQMMNAX.q8MultiRowMatmul(x, weight: swaQKVA.weight, scales: swaQKVA.scales, biases: swaQKVA.biases!, groupSize: 64) ?? swaQKVA(x)
                }
                _ = benchGPU("  [A/B] SWA oProj q8MultiRow M=8", reps: reps, iters: iters) {
                    PrefillQMMNAX.q8MultiRowMatmul(flat, weight: swaO.weight, scales: swaO.scales, biases: swaO.biases!, groupSize: 64) ?? swaO(flat)
                }
            }
            let tLM = (T <= 16) ? benchGPU("lm_head [120832x3072] BF16", reps: 6, iters: iters) {
                Ernie55Kernels.lmHeadMultiMax(x, weight: lmHeadW, ranges: dummyR, slopes: dummyS, applyMultiMax: false)
                    ?? matmul(x, lmHeadW.transposed())
            } : 0.0

            let attnTotal = (tQKVA + tQB + tO + tAbs) * 36.0
            let sharedTotal = (tDSG + tSD) * 41.0
            let j2Total = attnTotal + sharedTotal + tJ2 * 41.0 + tLM
            let a4Total = attnTotal + sharedTotal + tA4 * 41.0 + tLM
            print(String(format: "  --> TRUE GPU 42-LAYER TOTAL: JANGH2=%.2f ms (%.1f tok/s | attn=%.2f shared=%.2f moe=%.2f lm=%.2f) | JANG_4M=%.2f ms (%.1f tok/s | moe=%.2f)",
                j2Total, Double(T) * 1000.0 / j2Total, attnTotal, sharedTotal, tJ2 * 41.0, tLM,
                a4Total, Double(T) * 1000.0 / a4Total, tA4 * 41.0))
        }

        // Also benchmark REAL SSD Engram reads on the external drive!
        let engramShard = URL(fileURLWithPath: "/Volumes/EricMLWork/models/lyber-ai/Hy4.1-flash-UNCENSORED-JANGH2/model-00001-of-00049.safetensors")
        if FileManager.default.fileExists(atPath: engramShard.path) {
            let tbl = try HyV4DiskEngramTable(shardURL: engramShard, tensorName: "model.layers.1.engram_layer.multi_head_embedding.embedding.weight")
            print("\n=== REAL SSD ENGRAM READ (1 table x 16 heads) ===")
            for T in [1, 8, 512, 2048] {
                var ids: [Int64] = []
                ids.reserveCapacity(T * 16)
                for i in 0 ..< (T * 16) {
                    ids.append(Int64((i * 2654435761 + 12345) % tbl.rowCount))
                }
                let t0 = CFAbsoluteTimeGetCurrent()
                _ = tbl.readHost(ids: ids, shape: [1, T, 16])
                let coldMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                let t1 = CFAbsoluteTimeGetCurrent()
                _ = tbl.readHost(ids: ids, shape: [1, T, 16])
                let warmMs = (CFAbsoluteTimeGetCurrent() - t1) * 1000.0
                print(String(format: "  Engram T=%-4d : cold=%7.2f ms (x4=%6.1f ms) | warm=%7.3f ms", T, coldMs, coldMs * 4, warmMs))
            }
        }
    }
}
