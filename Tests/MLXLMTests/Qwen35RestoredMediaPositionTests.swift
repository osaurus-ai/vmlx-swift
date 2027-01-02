import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// A prefix restored from the cache and a suffix prefilled after it must reproduce a cold prefill
/// of the whole prompt when the prompt carries media (M-RoPE): text after a restored image, and an
/// image after restored text. `RestoredPrefixPositionModel` supplies the full prompt's positions;
/// without it the suffix is positioned from the suffix alone (the control case below).
@Suite("Qwen3.5 restored prefix M-RoPE positions", .serialized)
struct Qwen35RestoredMediaPositionTests {
    private func model() throws -> Qwen35 {
        let config = try JSONDecoder().decode(
            Qwen35Configuration.self,
            from: Data(
                """
                {
                  "model_type": "qwen3_5", "text_config": {
                    "model_type": "qwen3_5_text", "hidden_size": 32,
                    "num_hidden_layers": 4, "intermediate_size": 64,
                    "num_attention_heads": 4, "num_key_value_heads": 2,
                    "linear_num_value_heads": 4, "linear_num_key_heads": 2,
                    "linear_key_head_dim": 8, "linear_value_head_dim": 8,
                    "linear_conv_kernel_dim": 4, "head_dim": 8,
                    "full_attention_interval": 4, "vocab_size": 100,
                    "tie_word_embeddings": false, "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                      "rope_type": "default", "rope_theta": 10000.0,
                      "partial_rotary_factor": 1.0, "mrope_section": [1, 1, 2]
                    }
                  },
                  "vision_config": {
                    "model_type": "qwen3_vl", "depth": 1,
                    "hidden_size": 16, "intermediate_size": 32,
                    "out_hidden_size": 32, "num_heads": 4, "patch_size": 2,
                    "spatial_merge_size": 2, "temporal_patch_size": 1,
                    "num_position_embeddings": 16
                  },
                  "vocab_size": 100, "image_token_id": 98, "video_token_id": 97,
                  "vision_start_token_id": 96, "vision_end_token_id": 95
                }
                """.utf8))
        let model = Qwen35(config)
        // Explicit parameters make the row repeatable without changing a
        // process-global random seed or relying on random initialization order.
        var values: [String: MLXArray] = [:]
        for (name, parameter) in model.parameters().flattened() {
            let seed = name.utf8.reduce(0) { $0 + Int($1) }
            let data: [Float]
            if name.hasSuffix(".A_log") || name.hasSuffix(".dt_bias") {
                data = Array(repeating: 0, count: parameter.size)
            } else if name.contains("norm"), name.hasSuffix(".weight") {
                // 1, not 0, for every norm: a zero q/k norm weight makes every rotated key zero,
                // and then no position error could show.
                let gamma: Float = 1
                data = Array(repeating: gamma, count: parameter.size)
            } else {
                data = (0 ..< parameter.size).map { Float(($0 * 17 + seed) % 41 - 20) * 0.015 }
            }
            values[name] = MLXArray(data, parameter.shape).asType(parameter.dtype)
        }
        model.update(parameters: ModuleParameters.unflattened(values))
        MLX.eval(model)
        return model
    }

    private let pixels = MLXArray((0 ..< 16 * 12).map { Float($0 % 19) / 19 }, [16, 12])

    private func input(_ tokens: [Int32], image: Bool) -> LMInput {
        LMInput(
            text: .init(tokens: MLXArray(tokens, [1, tokens.count])),
            image: image ? .init(pixels: pixels, frames: [THW(1, 4, 4)]) : nil,
            mediaTokenIds: [98])
    }

    private func logits(_ prepared: PrepareResult) throws -> MLXArray {
        guard case .logits(let result) = prepared else {
            Issue.record("VLM prepare must return logits")
            throw CocoaError(.coderInvalidValue)
        }
        return result.logits[0..., -1, 0...]
    }

    /// Decode steps and every rotated key must match the cold prefill to 1e-4 (keys are where a
    /// position error shows at full size). The first-token logits may come from a 1-row LM head on
    /// the chunked path and a full-prompt head on the cold one: different matmul kernels, so they
    /// get a small absolute tolerance instead.
    private func assertMatchesCold(_ actual: [MLXArray], _ expected: [MLXArray]) {
        #expect(maxError(actual[0], expected[0]) < 5e-3)
        for (a, e) in zip(actual.dropFirst(), expected.dropFirst()) { #expect(maxError(a, e) < 1e-4) }
    }

    private func maxError(_ a: MLXArray, _ b: MLXArray) -> Float {
        MLX.max(abs(a.asType(.float32) - b.asType(.float32))).item(Float.self)
    }

    /// Cold logits for the whole prompt, then two decode steps.
    private func cold(_ full: LMInput) throws -> [MLXArray] {
        let m = try model()
        let cache = m.newCache(parameters: nil)
        var out = [try logits(m.prepare(full, cache: cache, windowSize: 0))]
        for token: Int32 in [31, 32] { out.append(m(MLXArray([token], [1, 1]), cache: cache)[0..., -1, 0...]) }
        out.append(attentionKeys(cache))
        MLX.eval(out)
        return out
    }

    /// Prefix forwarded as an earlier turn, suffix prepared after it (as a cache hit does), then decode.
    private func restored(
        _ full: LMInput, prefix: LMInput, suffix: LMInput, window: Int, hook: Bool
    ) throws -> [MLXArray] {
        let m = try model()
        let cache = m.newCache(parameters: nil)
        MLX.eval(try logits(m.prepare(prefix, cache: cache, windowSize: 0)), cache)
        if hook {
            m.prepareRestoredPrefixPositions(
                fullInput: full, restoredTokenCount: prefix.text.tokens.dim(1))
        }
        var out = [try logits(m.prepare(suffix, cache: cache, windowSize: window))]
        for token: Int32 in [31, 32] { out.append(m(MLXArray([token], [1, 1]), cache: cache)[0..., -1, 0...]) }
        out.append(attentionKeys(cache))
        MLX.eval(out)
        return out
    }

    /// Native MTP after a media prefill (`NativeMTPMediaCapable`): the native AR step and the native
    /// verify window must continue at the media-shifted M-RoPE positions exactly like the normal
    /// decode step. A missing rope delta shifts every later position and shows at full size here.
    @Test("native AR and verify continue at the media-shifted positions after an image prefill")
    func nativeForwardsAfterImagePrefill() throws {
        let prompt = input([1, 2, 96, 98, 98, 98, 98, 95, 5, 6, 7], image: true)
        let tokens: [Int32] = [31, 32, 33]

        let mA = try model()
        let cacheA = mA.newCache(parameters: nil)
        MLX.eval(try logits(mA.prepare(prompt, cache: cacheA, windowSize: 0)), cacheA)
        let normal = tokens.map { mA(MLXArray([$0], [1, 1]), cache: cacheA)[0, -1, 0...] }
        MLX.eval(normal)

        let mB = try model()
        let cacheB = mB.newCache(parameters: nil)
        MLX.eval(try logits(mB.prepare(prompt, cache: cacheB, windowSize: 0)), cacheB)
        let native = tokens.map {
            mB.nativeBackboneForward(MLXArray([$0], [1, 1]), cache: cacheB).logits[0, -1, 0...]
        }
        MLX.eval(native)

        let mC = try model()
        let cacheC = mC.newCache(parameters: nil)
        MLX.eval(try logits(mC.prepare(prompt, cache: cacheC, windowSize: 0)), cacheC)
        let verify = NativeMTPVerifierStatePolicy.withVerifierMode("input_capture_staged") {
            mC.nativeBackboneMTPVerifyForward(MLXArray(tokens, [1, tokens.count]), cache: cacheC)
        }.logits[0]
        MLX.eval(verify)

        // Control: the same native steps WITHOUT the image's M-RoPE state (text-only prefill of the
        // same token ids) must differ, or this test could not see a position error.
        let mD = try model()
        let cacheD = mD.newCache(parameters: nil)
        MLX.eval(try logits(mD.prepare(input([1, 2, 96, 98, 98, 98, 98, 95, 5, 6, 7], image: false),
            cache: cacheD, windowSize: 0)), cacheD)
        let textOnly = mD.nativeBackboneForward(MLXArray([tokens[0]], [1, 1]), cache: cacheD)
            .logits[0, -1, 0...]
        MLX.eval(textOnly)

        for i in 0 ..< tokens.count {
            #expect(maxError(native[i], normal[i]) < 1e-4, "native AR step \(i) vs normal decode")
            // Position errors show at the control's scale (~1.6 here). This f32 toy model's multi-row
            // kernels round differently from the 1-row step (~0.003-0.009); bitwise row-exactness is
            // a BF16 contract covered by Qwen35RowExactVerifyTests.
            #expect(maxError(verify[i], normal[i]) < 0.02,
                "verify row \(i) vs normal decode: \(maxError(verify[i], normal[i])) (text-only control \(maxError(textOnly, normal[0])))")
        }
        #expect(maxError(textOnly, normal[0]) > 1e-3, "control must differ")
    }

    /// Rotated keys of the full-attention layer (layer 4 of 4), every cached row: RoPE makes them a
    /// direct function of each row's position, so a mispositioned suffix shows here at full size.
    private func attentionKeys(_ cache: [any KVCache]) -> MLXArray {
        let layer = cache[3]
        return layer.state[0][0..., 0..., ..<layer.offset, 0...]
    }

    private let imageRun: [Int32] = [96, 98, 98, 98, 98, 95]
    private let tail: [Int32] = (0 ..< 6).map { Int32(4 + $0) }

    @Test("text after a restored image matches a cold prefill", arguments: [0, 3])
    func textAfterRestoredImage(window: Int) throws {
        try MLXMetalTestLock.withLock {
            let head: [Int32] = [1, 2] + imageRun
            let full = input(head + tail, image: true)
            let expected = try cold(full)
            let actual = try restored(
                full, prefix: input(head, image: true), suffix: input(tail, image: false),
                window: window, hook: true)
            assertMatchesCold(actual, expected)
            // Control: without the full-prompt plan the suffix is placed at offset + index, past
            // the image's compressed positions, and the logits move.
            let control = try restored(
                full, prefix: input(head, image: true), suffix: input(tail, image: false),
                window: window, hook: false)
            #expect(maxError(control.last!, expected.last!) > 1e-2)
            #expect(maxError(control[0], expected[0]) > 1e-4)
        }
    }

    @Test("an image after restored text matches a cold prefill", arguments: [0, 3])
    func imageAfterRestoredText(window: Int) throws {
        try MLXMetalTestLock.withLock {
            let head: [Int32] = [1, 2, 3, 4]
            let full = input(head + imageRun + tail, image: true)
            let expected = try cold(full)
            let suffix = mediaCarryingSuffixInput(
                from: full, remainingTokens: (imageRun + tail).map(Int.init), matchedTokens: head.count)
            let actual = try restored(
                full, prefix: input(head, image: false), suffix: suffix, window: window, hook: true)
            assertMatchesCold(actual, expected)
            let control = try restored(
                full, prefix: input(head, image: false), suffix: suffix, window: window, hook: false)
            #expect(maxError(control.last!, expected.last!) > 1e-2)
        }
    }

    @Test("Qwen-VL positions: pre-media boundaries media-independent, exact-prefix restore suffix-independent")
    func declaresPreMediaInvariant() throws {
        let m = try model()
        #expect(m.statesBeforeFirstMediaTokenAreMediaIndependent)
        #expect(m.exactPrefixRestoreIsSuffixIndependent)
    }

    // MARK: - Two images: per-item keys

    private let pixels2 = MLXArray((0 ..< 16 * 12).map { Float(($0 * 7) % 23) / 23 }, [16, 12])

    private func twoImages(_ tokens: [Int32]) -> LMInput {
        LMInput(
            text: .init(tokens: MLXArray(tokens, [1, tokens.count]), tokenIds: tokens.map(Int.init)),
            image: .init(
                pixels: concatenated([pixels, pixels2], axis: 0), frames: [THW(1, 4, 4), THW(1, 4, 4)]),
            mediaTokenIds: [98, 97])
    }

    private var firstTurn: [Int32] { [1, 2] + imageRun + [5, 6, 7] }
    private var secondTurn: [Int32] { firstTurn + [8, 9] + imageRun + tail }

    @Test("the boundary between two images is keyed like the earlier one-image turn")
    func perItemSalt() throws {
        let m = try model()
        let full = twoImages(secondTurn)
        let spans = try #require(m.mediaItemSpans(in: full, tokenIds: secondTurn.map(Int.init)))
        #expect(spans.map(\.tokenRange) == [3 ..< 7, 14 ..< 18])
        #expect(spans.map(\.pixelRows) == [0 ..< 16, 16 ..< 32])
        let params = GenerateParameters()
        let plan = CacheBoundarySaltPlan.make(
            requestSalt: computeCacheSalt(for: full, parameters: params), input: full,
            lookupTokenIds: secondTurn.map(Int.init), model: m, parameters: params)
        let earlier = LMInput(
            text: .init(tokens: MLXArray(firstTurn, [1, firstTurn.count])),
            image: .init(pixels: pixels, frames: [THW(1, 4, 4)]), mediaTokenIds: [98, 97])
        let earlierSalt = computeCacheSalt(for: earlier, parameters: params)
        #expect(plan.salt(forBoundary: firstTurn.count) == earlierSalt)
        #expect(plan.salt(forBoundary: 3) == computeCacheSalt(for: full, parameters: params, includingMedia: false))
        #expect(plan.salt(forBoundary: secondTurn.count) == plan.requestSalt)
        #expect(plan.requestSalt != earlierSalt)
        #expect(plan.resumeBeforeMediaIsSafe(matchedTokens: firstTurn.count))
        #expect(plan.resumeBeforeMediaIsSafe(matchedTokens: 14))
        #expect(!plan.resumeBeforeMediaIsSafe(matchedTokens: 5))
        #expect(!plan.resumeBeforeMediaIsSafe(matchedTokens: 16))
        #expect(!plan.resumeBeforeMediaIsSafe(matchedTokens: 20))
        #expect(plan.mediaIndependentPrefix?.salt(forBoundary: 12) == .some(earlierSalt))
        // The suffix after the first image carries only the second image's pixels.
        let suffix = mediaCarryingSuffixInput(
            from: full, remainingTokens: Array(secondTurn[firstTurn.count...]).map(Int.init),
            matchedTokens: firstTurn.count, itemSpans: plan.itemSpans)
        #expect(suffix.image?.frames?.map(\.product) == [16])
        #expect(suffix.image.map { maxError($0.pixels, pixels2) } == 0)
    }

    @Test("a second image after a restored first image matches a cold prefill", arguments: [0, 3])
    func secondImageAfterRestoredFirst(window: Int) throws {
        try MLXMetalTestLock.withLock {
            let full = twoImages(secondTurn)
            let expected = try cold(full)
            let m = try model()
            let spans = try #require(m.mediaItemSpans(in: full, tokenIds: secondTurn.map(Int.init)))
            let prefix = LMInput(
                text: .init(tokens: MLXArray(firstTurn, [1, firstTurn.count])),
                image: .init(pixels: pixels, frames: [THW(1, 4, 4)]), mediaTokenIds: [98, 97])
            let suffix = mediaCarryingSuffixInput(
                from: full, remainingTokens: Array(secondTurn[firstTurn.count...]).map(Int.init),
                matchedTokens: firstTurn.count, itemSpans: spans)
            let actual = try restored(full, prefix: prefix, suffix: suffix, window: window, hook: true)
            assertMatchesCold(actual, expected)
        }
    }

    /// The cut before the last user message, when both that message and an earlier one carry an image.
    @Test("a cold prompt cut between two images matches a cold prefill")
    func coldCutBetweenTwoImages() throws {
        try MLXMetalTestLock.withLock {
            let full = twoImages(secondTurn)
            let expected = try cold(full)
            let m = try model()
            let spans = try #require(m.mediaItemSpans(in: full, tokenIds: secondTurn.map(Int.init)))
            let head = LMInput(
                text: .init(tokens: MLXArray(firstTurn, [1, firstTurn.count])),
                image: .init(pixels: pixels, frames: [THW(1, 4, 4)]), mediaTokenIds: [98, 97])
            let rest = mediaCarryingSuffixInput(
                from: full, remainingTokens: Array(secondTurn[firstTurn.count...]).map(Int.init),
                matchedTokens: firstTurn.count, itemSpans: spans)
            func run(_ fullPromptPositions: Bool) throws -> [MLXArray] {
                let m = try model()
                let cache = m.newCache(parameters: nil)
                if fullPromptPositions { m.prepareRestoredPrefixPositions(fullInput: full, restoredTokenCount: 0) }
                MLX.eval(try logits(m.prepare(head, cache: cache, windowSize: 0)), cache)
                var out = [try logits(m.prepare(rest, cache: cache, windowSize: 0))]
                for token: Int32 in [31, 32] {
                    out.append(m(MLXArray([token], [1, 1]), cache: cache)[0..., -1, 0...])
                }
                out.append(attentionKeys(cache))
                MLX.eval(out)
                return out
            }
            assertMatchesCold(try run(true), expected)
            // Control: placed from the rest alone, the second image starts over at position 0.
            #expect(maxError(try run(false).last!, expected.last!) > 1e-2)
        }
    }

    @Test("cold media split-prefill (head with image + text tail) preserves M-RoPE delta", arguments: [0, 3])
    func coldSplitMediaThenTextTail(window: Int) throws {
        try MLXMetalTestLock.withLock {
            let headTokens: [Int32] = [1, 2] + imageRun + [5, 6]
            let tailTokens: [Int32] = [7, 8, 9]
            let full = input(headTokens + tailTokens, image: true)
            let expected = try cold(full)

            // Simulate TokenIterator's prefillBoundaryCapture on a cold media prompt:
            // prepareRestoredPrefixPositions(restoredTokenCount: 0), then prepare(head with image),
            // then prepare(tail text-only) on the same live cache.
            let m = try model()
            let cache = m.newCache(parameters: nil)
            m.prepareRestoredPrefixPositions(fullInput: full, restoredTokenCount: 0)
            MLX.eval(try logits(m.prepare(input(headTokens, image: true), cache: cache, windowSize: window)), cache)
            var out = [try logits(m.prepare(input(tailTokens, image: false), cache: cache, windowSize: window))]
            for token: Int32 in [31, 32] {
                out.append(m(MLXArray([token], [1, 1]), cache: cache)[0..., -1, 0...])
            }
            out.append(attentionKeys(cache))
            MLX.eval(out)
            if window == 0 {
                assertMatchesCold(out, expected)
            } else {
                // With window=3, headTokens (10) ends in an L=1 GEMV chunk while cold runs L=13 GEMM
                // (TF32 vs FP32 matmul rounding ~1e-3..4e-3; a wiped M-RoPE delta moves keys by >1e-1).
                for (a, e) in zip(out, expected) { #expect(maxError(a, e) < 5e-3) }
            }
        }
    }

    @Test("cold multi-segment split (stable text -> image segment -> text tail) matches uncut cold", arguments: [0, 3])
    func coldStableTextThenImageThenTextTail(window: Int) throws {
        try MLXMetalTestLock.withLock {
            let stableText: [Int32] = [1, 2, 3, 4]
            let mediaSeg: [Int32] = imageRun + [5, 6]
            let genTail: [Int32] = [7, 8, 9]
            let full = input(stableText + mediaSeg + genTail, image: true)
            let expected = try cold(full)

            let m = try model()
            let cache = m.newCache(parameters: nil)
            m.prepareRestoredPrefixPositions(fullInput: full, restoredTokenCount: 0)
            MLX.eval(try logits(m.prepare(input(stableText, image: false), cache: cache, windowSize: window)), cache)
            MLX.eval(try logits(m.prepare(input(mediaSeg, image: true), cache: cache, windowSize: window)), cache)
            var out = [try logits(m.prepare(input(genTail, image: false), cache: cache, windowSize: window))]
            for token: Int32 in [31, 32] {
                out.append(m(MLXArray([token], [1, 1]), cache: cache)[0..., -1, 0...])
            }
            out.append(attentionKeys(cache))
            MLX.eval(out)
            if window == 0 {
                assertMatchesCold(out, expected)
            } else {
                // stableText (4) splits into L=3 + L=1 GEMV vs cold GEMM TF32 rounding.
                for (a, e) in zip(out, expected) { #expect(maxError(a, e) < 5e-3) }
            }
        }
    }

    @Test("interleaved two-image BatchKVCache decode keeps per-slot M-RoPE deltas isolated")
    func interleavedTwoImageBatchDecode() throws {
        try MLXMetalTestLock.withLock {
            // Slot A: 1 image (16 patches -> 4 image_pad tokens, delta = -2)
            let promptA = input([1, 2] + imageRun + [5, 6], image: true)
            // Slot B: 2 images (32 patches -> 8 image_pad tokens, delta = -4) and longer text
            let promptB = twoImages([1, 2] + imageRun + [5, 6] + imageRun + [7, 8, 9])

            let m = try model()

            // Isolated controls
            let ctrlA = m.newCache(parameters: nil)
            MLX.eval(try logits(m.prepare(promptA, cache: ctrlA, windowSize: 0)), ctrlA)
            let expA1 = m(MLXArray([Int32(31)], [1, 1]), cache: ctrlA)[0, -1, 0...]
            let expA2 = m(MLXArray([Int32(32)], [1, 1]), cache: ctrlA)[0, -1, 0...]
            MLX.eval(expA1, expA2)

            let ctrlB = m.newCache(parameters: nil)
            MLX.eval(try logits(m.prepare(promptB, cache: ctrlB, windowSize: 0)), ctrlB)
            let expB1 = m(MLXArray([Int32(41)], [1, 1]), cache: ctrlB)[0, -1, 0...]
            let expB2 = m(MLXArray([Int32(42)], [1, 1]), cache: ctrlB)[0, -1, 0...]
            MLX.eval(expB1, expB2)

            // Interleaved on the SAME model instance: prefill A, prefill B, then decode both
            // together in BatchKVCache, then drop B and continue A solo (simulating cancellation).
            let cacheA = m.newCache(parameters: nil)
            let cacheB = m.newCache(parameters: nil)
            MLX.eval(try logits(m.prepare(promptA, cache: cacheA, windowSize: 0)), cacheA)
            MLX.eval(try logits(m.prepare(promptB, cache: cacheB, windowSize: 0)), cacheB)

            // Build batched caches per layer: BatchArraysCache for linear, BatchKVCache for full attn.
            var batchArrays: [BatchArraysCache] = []
            let batched: [KVCache] = zip(cacheA, cacheB).map { a, b in
                if let ma = a as? ArraysCache, let mb = b as? ArraysCache {
                    let bac = BatchArraysCache(slotCaches: [ma, mb])
                    batchArrays.append(bac)
                    return bac
                }
                return BatchKVCache(slotCaches: [a, b])
            }
            let step1 = m(MLXArray([Int32(31), Int32(41)], [2, 1]), cache: batched)
            MLX.eval(step1)
            for bac in batchArrays { bac.splitBack() }
            // On Metal, batched B=2 projections use TF32 GEMM while solo B=1 decode uses GEMV
            // (~1.6e-3 diff, matching Qwen3VLRestoredPrefixPositionTests; wrong M-RoPE delta is >1e-1).
            #expect(maxError(step1[0, -1, 0...], expA1) < 5e-3, "batched slot A step 1")
            #expect(maxError(step1[1, -1, 0...], expB1) < 5e-3, "batched slot B step 1")

            // Simulate slot B cancelled: continue slot A solo and verify its delta survived untouched.
            let step2A = m(MLXArray([Int32(32)], [1, 1]), cache: cacheA)
            MLX.eval(step2A)
            #expect(maxError(step2A[0, -1, 0...], expA2) < 5e-3, "surviving slot A solo step 2 after B cancelled")
            // Also verify slot B's own cache retained its delta if continued solo.
            let step2B = m(MLXArray([Int32(42)], [1, 1]), cache: cacheB)
            MLX.eval(step2B)
            #expect(maxError(step2B[0, -1, 0...], expB2) < 5e-3, "slot B solo step 2")
            // Verify the rotated keys stored in each slot match the isolated controls closely.
            #expect(maxError(attentionKeys(cacheA), attentionKeys(ctrlA)) < 5e-3, "slot A keys")
            #expect(maxError(attentionKeys(cacheB), attentionKeys(ctrlB)) < 5e-3, "slot B keys")
        }
    }

    @Test("Qwen35 conforms to ToolCallTurnStopTokenModel for per-tool-call cache persistence")
    func conformsToToolCallTurnStopTokenModel() throws {
        let m: any LanguageModel = try model()
        let stopModel = try #require(m as? any ToolCallTurnStopTokenModel)
        #expect(stopModel.toolCallTurnStopTokenIds.contains(248_046))
        #expect(stopModel.toolCallTurnStopTokenIds.contains(151_645))
    }
}
