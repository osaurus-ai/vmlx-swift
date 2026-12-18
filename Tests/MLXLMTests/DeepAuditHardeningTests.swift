// Copyright © 2026 Osaurus AI. All rights reserved.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

// MARK: - Minimal Test Helpers

private struct AuditMockTokenizer: Tokenizer {
    let vocab: [String: Int]
    let reverse: [Int: String]
    let eosTokenId: Int?
    let unknownTokenId: Int?

    init(tokens: [String], eos: String? = "<eos>", unk: String? = "<unk>") {
        var v: [String: Int] = [:]
        var r: [Int: String] = [:]
        for (i, t) in tokens.enumerated() {
            v[t] = i
            r[i] = t
        }
        self.vocab = v
        self.reverse = r
        self.eosTokenId = eos.flatMap { v[$0] }
        self.unknownTokenId = unk.flatMap { v[$0] }
    }

    var bosToken: String? { nil }
    var bosTokenId: Int? { nil }
    var eosToken: String? { eosTokenId.flatMap { reverse[$0] } }
    var unknownToken: String? { unknownTokenId.flatMap { reverse[$0] } }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        if let exact = vocab[text] { return [exact] }
        // Greedy longest match over vocab keys, falling back to single-char lookup.
        var out: [Int] = []
        var idx = text.startIndex
        let sortedKeys = vocab.keys.sorted { $0.count > $1.count }
        while idx < text.endIndex {
            var matched = false
            for key in sortedKeys where !key.isEmpty && text[idx...].hasPrefix(key) {
                out.append(vocab[key]!)
                idx = text.index(idx, offsetBy: key.count)
                matched = true
                break
            }
            if !matched {
                if let unk = unknownTokenId { out.append(unk) }
                idx = text.index(after: idx)
            }
        }
        return out
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.compactMap { reverse[$0] }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { vocab[token] }
    func convertIdToToken(_ id: Int) -> String? { reverse[id] }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

private final class AuditTinyModel: Module, LLMModel {
    let vocabSize: Int
    let makeCache: () -> [KVCache]
    let bias: MLXArray

    init(vocabSize: Int, makeCache: @escaping () -> [KVCache]) {
        self.vocabSize = vocabSize
        self.makeCache = makeCache
        var vals = [Float](repeating: -2.0, count: vocabSize)
        for i in 0 ..< vocabSize {
            vals[i] = Float((i * 17) % 11) * 0.15 - 1.0
        }
        self.bias = MLXArray(vals)
        super.init()
    }

    var loraLayers: [Module] { [] }

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        makeCache()
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let x = inputs.ndim == 1 ? inputs[.newAxis] : inputs
        let b = x.dim(0)
        let s = x.dim(1)
        if let cache {
            let dummyK = MLXArray.ones([b, 1, s, 64], dtype: .float16)
            let dummyV = MLXArray.ones([b, 1, s, 64], dtype: .float16)
            for layer in cache {
                if let list = layer as? CacheList {
                    for sub in list.caches {
                        _ = sub.update(keys: dummyK, values: dummyV)
                    }
                } else {
                    _ = layer.update(keys: dummyK, values: dummyV)
                }
            }
        }
        let stepBias = (x.asType(.float32).expandedDimensions(axis: -1) * Float(0.03))
            + bias.reshaped(1, 1, vocabSize)
        return stepBias
    }
}

// MARK: - Adversarial Deep-Audit Regression Suite

@Suite("Deep audit kernel, cache, disk, and probe hardening", .serialized)
struct DeepAuditHardeningTests {

    @Test("Metal3LaneQMM prefill union TG SRAM and bfloat16 > 65504 clamp stay finite")
    func metal3LaneQMMPrefillAndClamp() {
        MLXMetalTestLock.withLock {
            let m = 33
            let k = 128
            let n = 64
            let gs = 64
            let bits = 4

            // Include extreme bfloat16 values > 65504.0 that previously overflowed to half ±inf -> NaN.
            var xVals = [Float](repeating: 0.25, count: m * k)
            xVals[0] = 100_000.0
            xVals[1] = -100_000.0
            xVals[32 * k + 7] = 80_000.0
            let x = MLXArray(xVals, [m, k]).asType(.bfloat16)

            let wFloat = MLXArray(
                (0 ..< (n * k)).map { Float(($0 % 13) - 6) * 0.01 }, [n, k]
            ).asType(.bfloat16)
            let q = MLX.quantized(wFloat, groupSize: gs, bits: bits, mode: .affine)

            guard
                let y = Metal3LaneQMM.matmul(
                    x, weight: q.wq, scales: q.scales, biases: q.biases!,
                    bits: bits, groupSize: gs)
            else {
                // Non-Metal fallback environment: nothing to test.
                return
            }
            MLX.eval(y)
            #expect(y.shape == [m, n])
            #expect(isFinite(y).all().item(Bool.self))

            // Verify finite rows (rows 1..<32, all 0.25) match quantizedMM closely.
            let ref = MLX.quantizedMM(
                x, q.wq, scales: q.scales, biases: q.biases,
                transpose: true, groupSize: gs, bits: bits, mode: .affine)
            MLX.eval(ref)
            let diff = abs(y[1 ..< 32].asType(.float32) - ref[1 ..< 32].asType(.float32)).max().item(Float.self)
            #expect(diff < 5e-2)
        }
    }

    @Test("AffinePrefillInt8NAX rejects mismatched preQuantized outlierGuard safely")
    func affinePrefillInt8NAXPreQuantizedValidation() {
        MLXMetalTestLock.withLock {
            let m = 64
            let k = 128
            let n = 64
            let experts = 2
            let x = MLXArray.ones([m, k], dtype: .bfloat16)
            let wFloat = MLXArray.ones([experts, n, k], dtype: .bfloat16)
            let q = MLX.quantized(wFloat, groupSize: 64, bits: 4, mode: .affine)
            let idx = MLXArray([UInt32](repeating: 0, count: m))
            let plan = JANGTPrefillKernel.expertTilePlan(
                sortedIndices: idx, experts: experts, tileRows: 64)
            let badPreQuant = (
                xq: MLXArray.zeros([m, k], dtype: .int8),
                xscale: MLXArray.ones([m], dtype: .float32),
                outCol: Optional<MLXArray>.none,
                outVal: Optional<MLXArray>.none
            )
            // Must return nil instead of fatal MLX input-count mismatch when outlierGuard=true.
            let out = AffinePrefillInt8NAX.routedMatmul(
                x, sortedIndices: idx, plan: plan,
                weight: q.wq, scales: q.scales, biases: q.biases!,
                groupSize: 64, bits: 4, outlierGuard: true, preQuantized: badPreQuant)
            #expect(out == nil)
        }
    }

    @Test("SwitchGLU.callReduced handles GeGLU and 64-index BF16 scale-cast cleanly")
    func switchGLUBF16ScaleCastAt64AndGeGLU() {
        MLXMetalTestLock.withLock {
            let rows = 16
            let routes = 4  // 64 routed token-expert slots (below old 256 threshold)
            let dim = 128
            let hidden = 128
            let experts = 8
            let sg = SwitchGLU(
                inputDims: dim, hiddenDims: hidden, numExperts: experts,
                activation: .geluApproximate, bias: false)
            quantize(model: sg, groupSize: 64, bits: 4, mode: .affine)

            let x = MLXArray(
                (0 ..< (rows * dim)).map { Float(($0 % 17) - 8) * 0.05 }, [rows, dim]
            ).asType(.bfloat16)
            let idx = MLXArray(
                (0 ..< (rows * routes)).map { Int32(($0 * 3) % experts) }, [rows, routes])
            let scores = MLXArray([Float](repeating: 0.25, count: rows * routes), [rows, routes])
                .asType(.bfloat16)

            let fused = sg.callReduced(x, indices: idx, scores: scores)
            let refRaw = sg(x, idx)
            let ref = (refRaw * scores.asType(refRaw.dtype)[.ellipsis, .newAxis]).sum(axis: -2)
            MLX.eval(ref)
            if let fused {
                MLX.eval(fused)
                #expect(fused.shape == ref.shape)
                #expect(isFinite(fused).all().item(Bool.self))
                let maxDiff = abs(fused.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(maxDiff < 5e-2)
            }
        }
    }

    @Test("Disk restore isolates MLXArray wrappers so post-restore mutations never corrupt resident cache")
    func diskRestoreIsolatesSharedMLXArrayWrappers() throws {
        try MLXMetalTestLock.withLock {
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("vmlx-audit-wrapper-\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: dir) }

            let disk = DiskCache(
                cacheDir: dir,
                maxSizeBytes: 128 * 1024 * 1024,
                modelKey: "audit-wrapper-isolation")

            // Build a 1-layer KVCacheSimple with distinctive values and store to disk + resident.
            let src = KVCacheSimple()
            let k0 = MLXArray([Float](repeating: 3.5, count: 1 * 2 * 4 * 64), [1, 2, 4, 64])
                .asType(.bfloat16)
            let v0 = MLXArray([Float](repeating: -2.25, count: 1 * 2 * 4 * 64), [1, 2, 4, 64])
                .asType(.bfloat16)
            _ = src.update(keys: k0, values: v0)
            MLX.eval(src)

            let tokens = [10, 20, 30, 40]
            let serialized = TQDiskSerializer.serialize(cache: [src])
            disk.store(tokens: tokens, arrays: serialized)

            // First fetch hits resident; restore, trim(1), and overwrite last slot with 99.0!
            let arrays1 = try #require(disk.fetch(tokens: tokens))
            var cache1: [KVCache] = [KVCacheSimple()]
            let restored1 = restoreFromDiskArrays(arrays1, into: &cache1)
            #expect(restored1 == 4)
            _ = cache1[0].trim(1)
            let poisonK = MLXArray([Float](repeating: 99.0, count: 1 * 2 * 1 * 64), [1, 2, 1, 64])
                .asType(.bfloat16)
            let poisonV = MLXArray([Float](repeating: -99.0, count: 1 * 2 * 1 * 64), [1, 2, 1, 64])
                .asType(.bfloat16)
            _ = cache1[0].update(keys: poisonK, values: poisonV)
            MLX.eval(cache1)

            // Second fetch of the same hash MUST still contain 3.5 / -2.25, never 99.0!
            let arrays2 = try #require(disk.fetch(tokens: tokens))
            var cache2: [KVCache] = [KVCacheSimple()]
            let restored2 = restoreFromDiskArrays(arrays2, into: &cache2)
            #expect(restored2 == 4)
            let k2 = cache2[0].state[0][0, 0, 3, 0].asType(.float32).item(Float.self)
            let v2 = cache2[0].state[1][0, 0, 3, 0].asType(.float32).item(Float.self)
            #expect(abs(k2 - 3.5) < 1e-2)
            #expect(abs(v2 - (-2.25)) < 1e-2)
        }
    }

    @Test("TQDiskSerializer rejects malformed .qkv records (4-array affine, bad mode, offset mismatch)")
    func qkvDeserializationStrictValidation() {
        MLXMetalTestLock.withLock {
            let q8 = QuantizedKVCache(groupSize: 64, bits: 8, mode: .affine)
            let k0 = MLXArray.ones([1, 2, 4, 64], dtype: .bfloat16)
            let v0 = MLXArray.ones([1, 2, 4, 64], dtype: .bfloat16)
            _ = q8.updateQuantized(keys: k0, values: v0)
            MLX.eval(q8)
            let validDict = TQDiskSerializer.serialize(cache: [q8])

            // Valid 6-array affine deserializes cleanly as .qkv.
            let validLayers = TQDiskSerializer.deserialize(validDict)
            #expect(validLayers.count == 1)
            if case .qkv(let comp) = validLayers[0] {
                #expect(comp.bits == 8 && comp.groupSize == 64 && comp.mode == .affine && comp.offset == 4)
            } else {
                Issue.record("Expected valid .qkv layer, got \(validLayers[0])")
            }

            // Case 1: mode = 0 (.affine) with count = 4 (missing biases) -> MUST refuse atomically (.requiredMiss).
            var badAffine4 = validDict
            badAffine4["__qkv_0_count__"] = MLXArray(Int32(4))
            badAffine4["__qkv_0_mode__"] = MLXArray(Int32(0))
            let layers1 = TQDiskSerializer.deserialize(badAffine4)
            #expect(layers1.count == 1)
            if case .requiredMiss = layers1[0] {
                // expected
            } else {
                Issue.record("Expected .requiredMiss for 4-array .affine .qkv record, got \(layers1[0])")
            }

            // Case 2: invalid mode = 99 -> MUST refuse atomically (.requiredMiss).
            var badMode = validDict
            badMode["__qkv_0_mode__"] = MLXArray(Int32(99))
            let layers2 = TQDiskSerializer.deserialize(badMode)
            #expect(layers2.count == 1)
            if case .requiredMiss = layers2[0] {
                // expected
            } else {
                Issue.record("Expected .requiredMiss for invalid mode=99, got \(layers2[0])")
            }

            // Case 3: offset mismatch (offset=99 vs dim(2)=4) -> MUST refuse atomically (.requiredMiss).
            var badOffset = validDict
            badOffset["__qkv_0_offset__"] = MLXArray(Int32(99))
            let layers3 = TQDiskSerializer.deserialize(badOffset)
            #expect(layers3.count == 1)
            if case .requiredMiss = layers3[0] {
                // expected
            } else {
                Issue.record("Expected .requiredMiss for offset != dim(2), got \(layers3[0])")
            }
        }
    }

    @Test("QuantizedKVCache preserves mode/bits/groupSize across prompt cache save/load and supports O(1) speculative checkpoints")
    func quantizedKVCacheMetaStateAndSpeculativeCheckpoint() throws {
        try MLXMetalTestLock.withLock {
            let q4 = QuantizedKVCache(groupSize: 64, bits: 4, mode: .affine)
            let k1 = MLXArray([Float](repeating: 1.25, count: 1 * 2 * 4 * 64), [1, 2, 4, 64])
                .asType(.bfloat16)
            let v1 = MLXArray([Float](repeating: -0.75, count: 1 * 2 * 4 * 64), [1, 2, 4, 64])
                .asType(.bfloat16)
            _ = q4.updateQuantized(keys: k1, values: v1)
            MLX.eval(q4)

            // Speculative checkpoint O(1) rollback
            let ckpt = try #require(SpeculativeCacheListCheckpoint([q4]))
            let k2 = MLXArray([Float](repeating: 8.0, count: 1 * 2 * 3 * 64), [1, 2, 3, 64])
                .asType(.bfloat16)
            let v2 = MLXArray([Float](repeating: -8.0, count: 1 * 2 * 3 * 64), [1, 2, 3, 64])
                .asType(.bfloat16)
            _ = q4.updateQuantized(keys: k2, values: v2)
            MLX.eval(q4)
            #expect(q4.offset == 7)
            ckpt.restore()
            #expect(q4.offset == 4)

            // Save & load prompt cache preserves bits=4, groupSize=64, mode=.affine
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("vmlx-audit-q4-\(UUID().uuidString).safetensors")
            defer { try? FileManager.default.removeItem(at: url) }
            try savePromptCache(url: url, cache: [q4])
            let (loaded, _) = try loadPromptCache(url: url)
            let loadedQ = try #require(loaded.first as? QuantizedKVCache)
            #expect(loadedQ.bits == 4)
            #expect(loadedQ.groupSize == 64)
            #expect(loadedQ.mode == .affine)
            #expect(loadedQ.offset == 4)
        }
    }

    @Test("QuantizedKVCache trims spare capacity even when trim() lands on an exact step multiple")
    func quantizedKVCacheSpareCapacityTrimOnStepMultiple() {
        MLXMetalTestLock.withLock {
            let q8 = QuantizedKVCache(groupSize: 64, bits: 8, mode: .affine)
            let k = MLXArray.ones([1, 1, 300, 64], dtype: .bfloat16)
            let v = MLXArray.ones([1, 1, 300, 64], dtype: .bfloat16)
            _ = q8.updateQuantized(keys: k, values: v)
            MLX.eval(q8)
            // Backing capacity is 512 (step=256). Trim to 256 (exact multiple of step!).
            let trimmed = q8.trim(44)
            #expect(trimmed == 44)
            #expect(q8.offset == 256)
            // Appending 300 more tokens must grow to exact geometric alignedCap=1024
            // (256 + 768 = 1024, NOT 512 + 768 = 1280 with 256 dead tail rows!).
            _ = q8.updateQuantized(keys: k, values: v)
            MLX.eval(q8)
            #expect(q8.offset == 556)
            let backingCap = q8.keys!.0.dim(2)
            #expect(backingCap == 1024)
        }
    }

    @Test("ProbabilityProbe detects Gemma4/GPT-OSS reasoning tails, avoids marker pollution, resolves common EOS, and guards prefillStepSize=0")
    func probabilityProbeDeepAuditInvariants() throws {
        try MLXMetalTestLock.withLock {
            // 1. Gemma 4 & GPT-OSS reasoning tail detection
            var gemmaCfg = ModelConfiguration(id: "gemma4-test")
            gemmaCfg.reasoningParserName = "gemma4"
            #expect(
                detectActiveReasoningTail(
                    promptTailText: "<|turn>model\n<|channel>thought\n",
                    configuration: gemmaCfg) != nil)
            #expect(
                detectActiveReasoningTail(
                    promptTailText: "<|turn>model\n<|channel>thought\n<channel|>",
                    configuration: gemmaCfg) == nil)
            #expect(
                detectActiveReasoningTail(
                    promptTailText: "<|turn>model\n",
                    configuration: gemmaCfg) == nil)

            var gptOssCfg = ModelConfiguration(id: "gpt-oss-test")
            gptOssCfg.reasoningParserName = "harmony"
            #expect(
                detectActiveReasoningTail(
                    promptTailText: "<|channel|>analysis<|message|>",
                    configuration: gptOssCfg) != nil)

            // 2. Inkling toolCallStart must NOT include `<|message_model|>`
            let inklingMarkers = toolCallStartMarkers(for: .inkling)
            #expect(!inklingMarkers.contains("<|message_model|>"))
            #expect(inklingMarkers.contains("<|content_invoke_tool_json|>"))

            // 3. GLM4 must NOT include `<arg_key>`, K2-Horizon must NOT include Kimi K2 tags
            #expect(!toolCallStartMarkers(for: .glm4).contains("<arg_key>"))
            #expect(!toolCallStartMarkers(for: .k2Horizon).contains("<|tool_calls_section_begin|>"))
            #expect(toolCallStartMarkers(for: .k2Horizon).contains("<ifm|tool_call>"))

            // 4. `.toolCallStart` fallback does NOT pollute with generic `<` when real marker exists
            let tok = AuditMockTokenizer(tokens: [
                "<unk>", "<eos>", "<", "<tool_call>", "<|im_end|>", "hello", "github", "_issues", "\"",
                "{\"name\": \"", "\", \"arguments\": {\"", "\": \"",
            ])
            var qwenCfg = ModelConfiguration(id: "qwen-test")
            qwenCfg.toolCallFormat = .json
            let tcIds = resolveTokenClass(
                .toolCallStart, configuration: qwenCfg, tokenizer: tok, vocabSize: tok.vocab.count)
            #expect(tcIds == [tok.vocab["<tool_call>"]!])
            #expect(!tcIds.contains(tok.vocab["<"]!))

            // 5. `.endOfTurn` includes `<|im_end|>` from commonEndTokenStrings
            let eotIds = resolveTokenClass(
                .endOfTurn, configuration: qwenCfg, tokenizer: tok, vocabSize: tok.vocab.count)
            #expect(eotIds.contains(tok.vocab["<eos>"]!))
            #expect(eotIds.contains(tok.vocab["<|im_end|>"]!))

            // 6. prefillStepSize = 0 must not trap with div-by-zero; empty "" rejected in .toolArgument
            let model = AuditTinyModel(vocabSize: tok.vocab.count) {
                [CacheList([RotatingKVCache(maxSize: 4, keep: 0)])]
            }
            let ctx = ModelContext(
                configuration: qwenCfg,
                model: model,
                processor: NoOpUserInputProcessor(),
                tokenizer: tok)
            let input = LMInput(tokens: MLXArray([Int32(5), Int32(6)]))
            var zeroStepParams = GenerateParameters()
            zeroStepParams.prefillStepSize = 0
            let p1 = try probeNextToken(input: input, context: ctx, parameters: zeroStepParams)
            #expect(!p1.top.isEmpty)

            // 7. ChoiceProbe over CacheList(RotatingKVCache) with rotated offset takes safe copy rollback
            let choiceA = try probeChoice(
                input: input,
                context: ctx,
                parameters: zeroStepParams,
                candidates: ["github", "github_issues"],
                slot: .continuation)
            let choiceB = try probeChoice(
                input: input,
                context: ctx,
                parameters: zeroStepParams,
                candidates: ["github_issues", "github"],
                slot: .continuation)
            #expect(abs(choiceA.logprob["github"]! - choiceB.logprob["github"]!) < 1e-5)
            #expect(abs(choiceA.logprob["github_issues"]! - choiceB.logprob["github_issues"]!) < 1e-5)

            // 8. Empty candidate "" in .toolArgument throws typed error
            #expect(throws: ProbabilityProbeError.emptyCandidateTokenization(candidate: "")) {
                _ = try probeChoice(
                    input: input,
                    context: ctx,
                    candidates: ["", "github"],
                    slot: .toolArgument(tool: "use", argument: "cap"))
            }
        }
    }
}

private struct NoOpUserInputProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(tokens: MLXArray([Int32(0)]))
    }
}
