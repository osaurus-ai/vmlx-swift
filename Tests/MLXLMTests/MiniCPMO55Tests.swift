// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Unit and config-contract tests for MiniCPM-o 5.5 (`model_type == "minicpmo"`),
// including Whisper-Medium audio mel + tower + projector-before-pooler math,
// delimited visual vs audio `<unk>` M-RoPE canvas isolation, JANGH2 / JANG_4M /
// JANG_6M capability & DSpark resolution, tokenizer class registration, and pure-SSD
// RAM-spike protections (SSMStateCache disk-hydrate budget, QuantizedKVCache
// preallocation, and media-payload release after prefill).

import Foundation
import MLX
@testable import MLXLMCommon
import MLXNN
import MLXHuggingFace
import Testing
import VMLXTokenizers
@testable import MLXVLM

@Suite(.serialized)
struct MiniCPMO55Tests {

    // MARK: - Audio Mel & Tower Contract

    @Test func audioMelExtractionAndLengthFormula() {
        // 1.0 s at 16 kHz = 16,000 samples -> 100 mel frames -> conv2 stride 2 -> 50 -> pool5 -> 10 tokens.
        let oneSec = (0 ..< 16_000).map { i in
            sinf(2.0 * Float.pi * 440.0 * Float(i) / 16_000.0) * 0.5
        }
        let lengths = MiniCPMOAudioMel.segmentLengths(sampleCount16k: oneSec.count, poolStep: 5)
        #expect(lengths.melFrames == 100)
        #expect(lengths.cnnFrames == 50)
        #expect(lengths.outputTokens == 10)
        #expect(MiniCPMOAudioMel.totalOutputTokens(sampleCount16k: 16_000, poolStep: 5) == 10)

        let mel = MiniCPMOAudioMel.extractSegmentMel(oneSec[...], melBins: 80, poolStep: 5)
        MLX.eval(mel)
        #expect(mel.shape == [1, 100, 80])

        // Values should be finite and within Whisper log-mel normalized range (~[-1.5, 1.5]).
        let flat = mel.asArray(Float.self)
        #expect(flat.allSatisfy { $0.isFinite })
        let maxVal = flat.max() ?? -99
        let minVal = flat.min() ?? 99
        #expect(maxVal <= 1.51)
        #expect(minVal >= -1.51)

        // 35 s splits into a 30 s segment + a 5 s segment (300 + 50 = 350 tokens).
        let segs35s = MiniCPMOAudioMel.splitSegments(sampleCount16k: 35 * 16_000)
        #expect(segs35s.count == 2)
        #expect(segs35s[0].count == 30 * 16_000)
        #expect(segs35s[1].count == 5 * 16_000)
        #expect(MiniCPMOAudioMel.totalOutputTokens(sampleCount16k: 35 * 16_000, poolStep: 5) == 350)
    }

    @Test func audioTowerForwardAndSanitizeConvAndNoBiasKProj() throws {
        // Tiny synthetic Whisper audio config (2 layers, dModel=32, llmHidden=64, 4 heads, poolStep=5).
        let cfg = MiniCPMOAudioConfiguration(
            numMelBins: 80,
            dModel: 32,
            encoderLayers: 2,
            encoderAttentionHeads: 4,
            encoderFfnDim: 64,
            maxSourcePositions: 150,
            poolStep: 5,
            poolCeilMode: false,
            chunkLength: 1.0,
            projectorAct: "relu"
        )
        let tower = MiniCPMOAudioTower(cfg, llmHidden: 64)

        // Verify k_proj has no bias while q_proj/v_proj/out_proj and projector do.
        let params = tower.parameters().flattened()
        let keys = Set(params.map(\.0))
        #expect(!keys.contains("apm.layers.0.self_attn.k_proj.bias"))
        #expect(keys.contains("apm.layers.0.self_attn.q_proj.bias"))
        #expect(keys.contains("apm.layers.0.self_attn.v_proj.bias"))
        #expect(keys.contains("apm.layers.0.self_attn.out_proj.bias"))
        #expect(keys.contains("audio_projection_layer.linear1.bias"))
        #expect(keys.contains("audio_projection_layer.linear2.bias"))

        // Verify sanitizeAudio transposes conv1/conv2 from PyTorch [O, I, K] -> MLX [O, K, I].
        let rawWeights: [String: MLXArray] = [
            "audio_tower.apm.conv1.weight": MLXArray.zeros([32, 80, 3]),
            "audio_tower.apm.conv2.weight": MLXArray.zeros([32, 32, 3]),
            "audio_tower.audio_projection_layer.linear1.weight": MLXArray.zeros([64, 32]),
        ]
        let sanitized = tower.sanitizeAudio(weights: rawWeights)
        #expect(sanitized["audio_tower.apm.conv1.weight"]?.shape == [32, 3, 80])
        #expect(sanitized["audio_tower.apm.conv2.weight"]?.shape == [32, 3, 32])
        #expect(sanitized["audio_tower.audio_projection_layer.linear1.weight"]?.shape == [64, 32])

        // Run a real forward pass on 1.0 s of 16 kHz audio.
        let samples = (0 ..< 16_000).map { i in
            sinf(2.0 * Float.pi * 220.0 * Float(i) / 16_000.0) * 0.25
        }
        let audio = LMInput.ProcessedAudio(
            waveform: MLXArray(samples, [1, samples.count]),
            sampleRate: 16_000,
            clipSampleCounts: [16_000])
        let encoded = try tower.encode(audio)
        MLX.eval(encoded)
        #expect(encoded.shape == [10, 64])
        #expect(encoded.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    // MARK: - Delimited Visual vs Audio <unk> Canvas M-RoPE Isolation

    @Test func canvasMRoPEIsolatesVisualUnkFromAudioUnk() {
        let markers = (
            imageStart: 248_078,
            imageEnd: 248_079,
            sliceStart: 248_088,
            sliceEnd: 248_089,
            newline: 198
        )
        let placeholder = 248_077
        let audioStart = 248_070
        let audioEnd = 248_071

        // Prompt: [text, <image>, <unk>*4, </image>, text, <|audio_start|>, <unk>*3, <|audio_end|>, text]
        // Single 2x2 image grid (4 patches -> 4 visual <unk> tokens), plus 3 audio <unk> tokens.
        let ids: [Int] = [
            10,
            markers.imageStart,
            placeholder, placeholder, placeholder, placeholder,
            markers.imageEnd,
            11,
            audioStart,
            placeholder, placeholder, placeholder,
            audioEnd,
            12,
        ]

        let visualIndices = MiniCPMV47Canvas.delimitedPlaceholderPositions(
            in: ids,
            padTokenId: placeholder,
            startIds: [markers.imageStart, markers.sliceStart],
            endIds: [markers.imageEnd, markers.sliceEnd])
        #expect(visualIndices == [2, 3, 4, 5])

        let audioIndices = MiniCPMV47Canvas.delimitedPlaceholderPositions(
            in: ids,
            padTokenId: placeholder,
            startIds: [audioStart],
            endIds: [audioEnd])
        #expect(audioIndices == [9, 10, 11])

        let (positions, _) = MiniCPMV47Canvas.ropeIndex(
            inputIds: ids,
            imageGrids: [THW(1, 2, 2)],
            videoGrids: [],
            imageTokenId: placeholder,
            videoTokenId: placeholder,
            markers: markers,
            mergeFactor: 1,
            useDelimitedVisualMask: true)
        #expect(positions.count == 3)
        #expect(positions[0].count == ids.count)
        let p0 = positions[0]
        let p1 = positions[1]
        let p2 = positions[2]

        // Visual <unk> tokens at indices 2..5 have 2D height/width coordinates (p1 != p2 for off-diagonal patches).
        #expect(p1[3] != p2[3] || p1[4] != p2[4])

        // Audio <unk> tokens at indices 9..11 must be strictly 1D sequential (p0 == p1 == p2 and incrementing by 1).
        for idx in audioIndices {
            #expect(p0[idx] == p1[idx])
            #expect(p1[idx] == p2[idx])
        }
        #expect(p0[10] == p0[9] + 1)
        #expect(p0[11] == p0[10] + 1)
    }

    // MARK: - Config, Parser, Capability & Tokenizer Registration

    @Test func miniCPMOTokenizerAndToolAndCapabilityResolution() throws {
        // Tokenizer class registration for MiniCPM-o 5.5 and Qwen4.
        #expect(JangLoader.knownSupportedTokenizerClasses.contains("MiniCPMOTokenizer"))
        #expect(JangLoader.knownSupportedTokenizerClasses.contains("MiniCPMVTokenizer"))
        #expect(JangLoader.knownSupportedTokenizerClasses.contains("Qwen4Tokenizer"))
        #expect(JangLoader.knownSupportedTokenizerClasses.contains("Qwen3_5Tokenizer"))

        // Tool format inference for minicpmo.
        #expect(ToolCallFormat.infer(from: "minicpmo") == .xmlFunction)
        #expect(ToolCallFormat.fromCapabilityName("qwen", modelType: "minicpmo") == .xmlFunction)

        // ModelRuntimeCapabilitySnapshot recognizes minicpmo text+vision+video+audio even without jang_config.
        let snapshot = ModelRuntimeCapabilitySnapshot(
            configuration: ModelConfiguration(id: "OsaurusAI/MiniCPM-o-5.5-JANGH2"),
            capabilities: nil,
            modelType: "minicpmo")
        #expect(snapshot.supportsText == .supported)
        #expect(snapshot.supportsVision == .supported)
        #expect(snapshot.supportsVideo == .supported)
        #expect(snapshot.supportsAudio == .supported)
    }

    @Test func realMiniCPMO55BundleContractWhenPresent() throws {
        let candidates = [
            URL(fileURLWithPath: "/Volumes/EricMLWork/models/OsaurusAI/MiniCPM-o-5.5-JANGH2"),
            URL(fileURLWithPath: "/Users/eric/models/OsaurusAI/MiniCPM-o-5.5-JANGH2"),
        ]
        guard let dir = candidates.first(where: {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("config.json").path)
        }) else {
            return
        }

        // 1. Decode Qwen35Configuration directly from real MiniCPM-o-5.5-JANGH2 config.json.
        let cfgData = try Data(contentsOf: dir.appendingPathComponent("config.json"))
        let qwenCfg = try JSONDecoder().decode(Qwen35Configuration.self, from: cfgData)
        #expect(qwenCfg.modelType == "minicpmo")
        #expect(qwenCfg.isMiniCPMO)
        #expect(qwenCfg.miniCPMOAudioConfiguration != nil)
        #expect(qwenCfg.miniCPMCanvas != nil)
        #expect(qwenCfg.miniCPMCanvas?.newlineId == nil)
        #expect(qwenCfg.textConfiguration.mtpNumHiddenLayers == 0)

        // 2. Parse jang_config.json and verify capabilities, reasoning default, tools, and DSpark draft strategy.
        let jang = try JangLoader.loadConfig(at: dir)
        #expect(jang.capabilities?.supportsVision == true)
        #expect(jang.capabilities?.supportsVideo == true)
        #expect(jang.capabilities?.supportsAudio == true)
        #expect(jang.chat?.reasoning?.defaultMode == "chat")

        let (strategy, source) = ParserResolution.draftStrategy(
            capabilities: jang.capabilities,
            modelDirectory: dir)
        #expect(source == .jangStamped)
        #expect(strategy?.usesDFlash2 == true)
        #expect(strategy?.dflash2BlockSize == nil)

        // 3. Verify DFlash2Loader recognizes the bundled `dspark/` Qwen3DSparkModel.
        let dsparkDir = dir.appendingPathComponent("dspark", isDirectory: true)
        #expect(DFlash2Loader.looksLikeDFlash2Drafter(at: dsparkDir))
        let dsparkJSON = try #require(
            try JSONSerialization.jsonObject(
                with: Data(contentsOf: dsparkDir.appendingPathComponent("config.json")))
                as? [String: Any])
        let dsparkCfg = try DFlash2Configuration(json: dsparkJSON)
        #expect(dsparkCfg.isDSpark)
        #expect(dsparkCfg.isRunnable)
        #expect(dsparkCfg.blockSize == 16)
        #expect(dsparkCfg.hasConfidenceHead)

        // 4. Verify JANGHConfigurationPartition admits MiniCPM-o-5.5-JANGH2.
        let jangData = try Data(contentsOf: dir.appendingPathComponent("jang_config.json"))
        let janghPart = try JANGHConfigurationPartition(configuration: cfgData, sidecar: jangData)
        #expect(janghPart.modelType == "minicpmo")
    }

    // MARK: - Pure-SSD RAM-Spike Protections (Step 3)

    @Test func ssmStateCacheEnforcesLimitOnDiskHydration() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("vmlx-ssm-hydrate-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let store = try SSMCompanionDiskStore(
            cacheDir: tmp,
            modelKey: "test-minicpmo",
            maxBytes: 64 * 1024 * 1024)
        let cache = SSMStateCache(maxEntries: 2, modelKey: "test-minicpmo")
        cache.diskStore = store

        // Store 4 distinct entries to disk, then drop in-memory resident copies.
        for i in 1 ... 4 {
            let state = [MLXArray.full([1, 4, 8], values: MLXArray(Float(i)))]
            MLX.eval(state)
            cache.store(ssmStates: state, tokens: [i, i + 10, i + 20], boundary: 3)
        }
        cache.clear()
        #expect(cache.residentEntryCount == 0)

        // Hydrate all 4 from disk sequentially; resident entry count must never exceed maxEntries (2).
        for i in 1 ... 4 {
            let fetched = cache.fetch(tokens: [i, i + 10, i + 20], boundary: 3)
            #expect(fetched != nil)
            #expect(cache.residentEntryCount <= 2)
        }
    }

    @Test func quantizedKVCachePreallocatesAndStrippingMediaPreservesMetadata() {
        let qkv = QuantizedKVCache(groupSize: 64, bits: 8)
        #expect(qkv.offset == 0)
        qkv.reserveRows(until: 128)
        let k = MLXArray.zeros([1, 2, 16, 128], dtype: .bfloat16)
        let v = MLXArray.zeros([1, 2, 16, 128], dtype: .bfloat16)
        _ = qkv.update(keys: k, values: v)
        #expect(qkv.offset == 16)

        // Stripping media payloads frees image/video/audio buffers while keeping cache identity intact.
        let audio = LMInput.ProcessedAudio(
            waveform: MLXArray.zeros([1, 16_000]),
            sampleRate: 16_000)
        let input = LMInput(
            text: .init(tokens: MLXArray([Int32(1), 2, 3]).reshaped(1, 3)),
            audio: audio,
            mediaTokenIds: [248_077],
            cacheScopeSalt: "salt-audio",
            cacheStablePrefixTokenCounts: [2])
        #expect(input.hasMediaContent)
        #expect(input.audio != nil)

        let stripped = input.strippingPreparedMediaPayloads()
        #expect(stripped.hasMediaContent)
        #expect(stripped.audio == nil)
        #expect(stripped.cacheScopeSalt == "salt-audio")
        #expect(stripped.cacheStablePrefixTokenCounts == [2])
        #expect(stripped.mediaTokenIds == [248_077])
    }

    // MARK: - Wave 1 Kernel & Adaptive Width Parity Tests (Step 4)

    @Test func dsparkPrunedMarkovMatchesFullVocabBitExact() {
        MLXRandom.seed(42)
        for rank in [64, 256] {
            let vocab = 8192
            let base = (MLXRandom.normal([vocab]) * Float(3.0)).asType(.bfloat16)
            let w1 = (MLXRandom.normal([64, rank]) * Float(0.25)).asType(.bfloat16)
            let w2 = (MLXRandom.normal([vocab, rank]) * Float(0.25)).asType(.bfloat16)
            let w2f = w2.asType(.float32)
            let norms = (sqrt((w2f * w2f).sum(axis: -1)) * Float(1.001) + Float(1e-3)).asType(.float32)
            let seed = argMax(base, axis: -1).reshaped(1).asType(.int32)
            MLX.eval(base, w1, w2, norms, seed)

            for prev in [0, 7, 31, 63] {
                let prevArr = MLXArray([Int32(prev)])
                let refFull = DFlash2Kernels.dsparkFullVocabArgmaxStep(
                    baseRow: base, w1: w1, w2: w2, previousId: prevArr)
                let pruned = DFlash2Kernels.dsparkFullVocabPrunedArgmaxStep(
                    baseRow: base, w1: w1, w2: w2, w2Norms: norms,
                    previousId: prevArr, seedId: seed)
                let exactScores = base.asType(.float32)
                    + matmul(w1[prev].asType(.float32), w2.asType(.float32).transposed())
                let refMath = argMax(exactScores, axis: -1).asType(.int32)
                guard let refFull, let pruned else { continue }
                MLX.eval(refFull, pruned, refMath)
                #expect(pruned.item(Int32.self) == refFull.item(Int32.self))
                #expect(pruned.item(Int32.self) == refMath.item(Int32.self))
            }
        }
    }

    @Test func janghDedupVerifyQ3DownMatchesReferenceDecode() throws {
        MLXRandom.seed(123)
        let experts = 32
        let k = 512
        let n = 512
        let routes = 8
        let gBook = try JANGHFormatContract.canonicalOddCubicCodebook(bits: 2)
        let dBook = try JANGHFormatContract.canonicalOddCubicCodebook(bits: 3)
        let parent = "test.experts"
        let contract = JANGHFormatContract(
            codebooks: [2: gBook, 3: dBook],
            projections: [
                parent + ".gate_proj": .init(mode: "jangtq2", bits: 2, rotation: .hadamard32),
                parent + ".up_proj": .init(mode: "jangtq2", bits: 2, rotation: .hadamard32),
                parent + ".down_proj": .init(mode: "jangtq3", bits: 3, rotation: .hadamard32),
            ])
        let gatePacked = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [experts, n, k * 2 / 32]).asType(.uint32)
        let upPacked = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [experts, n, k * 2 / 32]).asType(.uint32)
        let downPacked = MLXRandom.randInt(low: 0, high: 0x7FFF_FFFF, [experts, k, n * 3 / 32]).asType(.uint32)
        let gateScales = (MLXRandom.uniform(low: 0.01, high: 0.05, [experts, n])).asType(.float16)
        let upScales = (MLXRandom.uniform(low: 0.01, high: 0.05, [experts, n])).asType(.float16)
        let downScales = (MLXRandom.uniform(low: 0.01, high: 0.05, [experts, k])).asType(.float16)
        MLX.eval(gatePacked, upPacked, downPacked, gateScales, upScales, downScales)

        let gateUpKernel = try JANGHFusedGateUpKernel(
            contract: contract, gateModule: parent + ".gate_proj",
            upModule: parent + ".up_proj", outputRotation: .hadamard32, activation: .silu)
        let downKernel = try JANGHWeightedDownKernel(contract: contract, module: parent + ".down_proj")

        for tokens in [2, 4, 5, 8, 15] {
            let x = (MLXRandom.normal([tokens, k]) * Float(0.5)).asType(.bfloat16)
            // Force heavy expert sharing (only 10 distinct experts across up to 120 slots -> cnt = 1, 2, 3, 4+ tiles).
            let rawIdx = (0 ..< tokens * routes).map { UInt32(($0 * 7 + ($0 / routes)) % 10) }
            let indices = MLXArray(rawIdx).reshaped(tokens, routes)
            let scoresRaw = MLXRandom.uniform(low: 0.05, high: 1.0, [tokens, routes]).asType(.float32)
            let scores = scoresRaw / scoresRaw.sum(axis: -1, keepDims: true)
            let prepared = try gateUpKernel.prepareInputForFusedDecode(x)
            let refHidden = try gateUpKernel.activatePreparedInput(
                prepared, gatePacked: gatePacked, gateScales: gateScales,
                upPacked: upPacked, upScales: upScales, indices: indices, limit: nil)
            let refOut = try downKernel.projectPreparedHidden(
                refHidden, preparedBasis: .hadamard32,
                packed: downPacked, scales: downScales,
                indices: indices, scores: scores, outputDType: .bfloat16)
            let dedupOut = JANGHDedupVerify.run(
                preparedInput: prepared,
                gatePacked: gatePacked, gateScales: gateScales, gateBook: gBook,
                upPacked: upPacked, upScales: upScales, upBook: gBook,
                downPacked: downPacked, downScales: downScales, downBook: dBook,
                downBits: 3,
                indices: indices, scores: scores,
                limit: nil, activation: .silu,
                outputDType: .bfloat16,
                ignoreEnvDisable: true)
            if tokens * routes < experts {
                // Density gate intentionally skips sparse small-T blocks where parallelKernel wins.
                #expect(dedupOut == nil)
                continue
            }
            let got = try #require(dedupOut)
            let maxDiff = MLX.abs(got.asType(.float32) - refOut.asType(.float32)).max()
            MLX.eval(maxDiff)
            #expect(maxDiff.item(Float.self) < 0.03, "Q3 JANGHDedupVerify T=\(tokens) maxDiff=\(maxDiff.item(Float.self))")
        }
    }

    @Test func widthCostTableInterpolatesUnmeasuredNarrowRungs() {
        let table = DFlash2WidthCostTable(tracksClock: true)
        table.markWarm([1, 16])
        table.observe(width: 1, seconds: 0.010, bucket: 0)
        table.observe(width: 16, seconds: 0.025, bucket: 0)
        let est5 = table.estimatedCost(of: 5, bucket: 0)
        let est8 = table.estimatedCost(of: 8, bucket: 0)
        #expect(est5 != nil)
        #expect(est8 != nil)
        if let est5, let est8 {
            // Linear interpolation between (1, 10ms) and (16, 25ms): w=5 -> 14ms, w=8 -> 17ms.
            #expect(abs(est5 - 0.014) < 0.001)
            #expect(abs(est8 - 0.017) < 0.001)
            #expect(est5 < est8)
        }
    }

    @Test func miniCPMOQuantizationPrefixAliasesPreserveWhisperAudioTower8BitG64() throws {
        let q8 = BaseConfiguration.Quantization(groupSize: 64, bits: 8, mode: .affine)
        let q6 = BaseConfiguration.Quantization(groupSize: 64, bits: 6, mode: .affine)
        let perLayer = BaseConfiguration.PerLayerQuantization(
            quantization: q8,
            perLayerQuantization: [
                "apm.layers.0.self_attn.k_proj": .quantize(q8),
                "audio_projection_layer.linear1": .quantize(q8),
                "vpm.encoder.layers.0.self_attn.q_proj": .quantize(q6),
                "merger.mlp.0": .quantize(q6),
                "llm.model.layers.0.self_attn.q_proj": .quantize(q8),
            ])
        // Sanitized runtime keys must resolve back to the bundle's raw prefix keys.
        #expect(perLayer.quantization(layer: "audio_tower.apm.layers.0.self_attn.k_proj") == q8)
        #expect(perLayer.quantization(layer: "audio_tower.audio_projection_layer.linear1") == q8)
        #expect(perLayer.quantization(layer: "vision_tower.encoder.layers.0.self_attn.q_proj") == q6)
        #expect(perLayer.quantization(layer: "vision_tower.merger.mlp.0") == q6)
        #expect(perLayer.quantization(layer: "language_model.model.layers.0.self_attn.q_proj") == q8)

        // Ambiguous Whisper [1024, 256] uint32 + [1024, 16] scales packs identically under
        // (8-bit, g64, inDim=1024) and (4-bit, g128, inDim=2048). `hiddenSizeHint = 2048` must
        // NEVER hijack `audio_tower.apm.*.self_attn.k_proj` into 4-bit/g128.
        let jangConfig = try JangLoader.parseConfig(from: [
            "quantization": [
                "method": "jang",
                "block_size": 64,
                "bits": 8,
                "bit_widths_used": [2, 3, 6, 8],
            ]
        ])
        let weights: [String: MLXArray] = [
            "audio_tower.apm.layers.0.self_attn.k_proj.weight": MLXArray.zeros([1024, 256], dtype: .uint32),
            "audio_tower.apm.layers.0.self_attn.k_proj.scales": MLXArray.ones([1024, 16], dtype: .bfloat16),
            "audio_tower.apm.layers.0.self_attn.k_proj.biases": MLXArray.zeros([1024, 16], dtype: .bfloat16),
        ]
        let inferredWithConfig = JangLoader.inferPerLayerQuantization(
            weights: weights,
            jangConfig: jangConfig,
            hiddenSizeHint: 2048,
            validInDims: [1024, 2048, 4096],
            declaredDefaultQuantization: q8,
            declaredPerLayerQuantization: perLayer)
        let resolvedWithConfig = inferredWithConfig.quantization(
            layer: "audio_tower.apm.layers.0.self_attn.k_proj")
        #expect(resolvedWithConfig?.bits == 8)
        #expect(resolvedWithConfig?.groupSize == 64)

        // Even with NO per-layer config entry, `!hasOtherTower` prevents `hiddenSizeHint = 2048`
        // from stamping 4-bit/g128 onto the Whisper audio tower.
        let inferredNoPerLayer = JangLoader.inferPerLayerQuantization(
            weights: weights,
            jangConfig: jangConfig,
            hiddenSizeHint: 2048,
            validInDims: [1024, 2048, 4096],
            declaredDefaultQuantization: q8,
            declaredPerLayerQuantization: nil)
        let resolvedNoPerLayer = inferredNoPerLayer.quantization(
            layer: "audio_tower.apm.layers.0.self_attn.k_proj")
        #expect(resolvedNoPerLayer?.bits == 8)
        #expect(resolvedNoPerLayer?.groupSize == 64)
    }

    #if canImport(CoreImage) && canImport(AVFoundation)
    @Test func miniCPMOProcessorAndAudioTowerMatchOnRealWavLength() async throws {
        let wavURL = URL(fileURLWithPath: "/tmp/minicpmo55-proof-media/code_phrase.wav")
        let modelDir = URL(fileURLWithPath: "/Volumes/EricMLWork/models/OsaurusAI/MiniCPM-o-5.5-JANGH2")
        guard FileManager.default.fileExists(atPath: wavURL.path),
            FileManager.default.fileExists(atPath: modelDir.path)
        else { return }
        let tokenizer = try await #huggingFaceTokenizerLoader().load(from: modelDir)
        let preprocData = try Data(contentsOf: modelDir.appendingPathComponent("preprocessor_config.json"))
        let preprocCfg = try JSONDecoder().decode(MiniCPMOProcessorConfiguration.self, from: preprocData)
        let processor = MiniCPMOProcessor(preprocCfg, tokenizer: tokenizer)
        let chat: [Chat.Message] = [
            .user("Transcribe the audio.", audios: [.url(wavURL)])
        ]
        let userInput = UserInput(chat: chat)
        let lmInput = try await processor.prepare(input: userInput)
        let audio = try #require(lmInput.audio)
        let cfg = MiniCPMOAudioConfiguration(
            numMelBins: 80, dModel: 64, encoderLayers: 1, encoderAttentionHeads: 4,
            encoderFfnDim: 128, maxSourcePositions: 1500, poolStep: 5, poolCeilMode: false)
        let tower = MiniCPMOAudioTower(cfg, llmHidden: 32)
        let feats = try tower.encode(audio)
        MLX.eval(feats)
        let ids = lmInput.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        let audioPositions = MiniCPMV47Canvas.delimitedPlaceholderPositions(
            in: ids, padTokenId: 248_077, startIds: [248_070], endIds: [248_071])
        #expect(audioPositions.count == feats.dim(0))

        // Verify real shard-3 quantized audio tower weights encode cleanly with NAX hook active.
        let cfgData = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        let qwenCfg = try JSONDecoder().decode(Qwen35Configuration.self, from: cfgData)
        let realAudioCfg = try #require(qwenCfg.miniCPMOAudioConfiguration)
        let realTower = MiniCPMOAudioTower(realAudioCfg, llmHidden: qwenCfg.textConfiguration.hiddenSize)
        let shard3 = modelDir.appendingPathComponent("model-00003-of-00004.safetensors")
        let rawShard = try loadArrays(url: shard3)
        let audioRaw = rawShard.filter { $0.key.hasPrefix("apm.") || $0.key.hasPrefix("audio_projection_layer.") }
        let audioSanitized = realTower.sanitizeAudio(weights: audioRaw)
        var localWeights: [String: MLXArray] = [:]
        for (k, v) in audioSanitized {
            localWeights[k.hasPrefix("audio_tower.") ? String(k.dropFirst("audio_tower.".count)) : k] = v
        }
        let rawCfg = try JSONSerialization.jsonObject(with: cfgData) as? [String: Any]
        let quantDict = rawCfg?["quantization"] as? [String: Any] ?? [:]
        quantize(model: realTower) { path, _ in
            guard localWeights[path + ".scales"] != nil else { return nil }
            let entry = quantDict[path] as? [String: Any]
            let bits = (entry?["bits"] as? Int) ?? (quantDict["bits"] as? Int) ?? 8
            let gs = (entry?["group_size"] as? Int) ?? (quantDict["group_size"] as? Int) ?? 64
            return (gs, bits, .affine)
        }
        try realTower.update(parameters: ModuleParameters.unflattened(localWeights), verify: .all)
        PrefillQMMNAX.installQuantizedLinearHook()
        let realFeats = try withError { try realTower.encode(audio) }
        try withError { eval(realFeats) }
        #expect(realFeats.dim(0) == audioPositions.count)
    }
    #endif
}
