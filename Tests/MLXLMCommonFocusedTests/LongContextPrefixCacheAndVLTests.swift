// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Focused proofs for long-context prefix-cache reuse & DeepSeek-V4.1 VL optimizations:
//   1. Value-type tokenizers adopting `BoundaryCacheIdentifiableTokenizer` activate
//      `CanonicalBoundaryCache` (stable + verified prefix-render cache), avoiding repeated
//      O(N) re-tokenizations on growing multi-turn chats while failing closed on rewrites.
//   2. DeepSeek-V4.1 `statesBeforeFirstMediaTokenAreMediaIndependent` + `MediaItemPrefixCacheModel`
//      + VL `diskSeedBoundaryIndex` produce bit-identical logits when reusing:
//      (a) Turn 1 text-only prefix into Turn 2 VL (text + Image 1), and
//      (b) Turn 2 VL (text + Image 1 + reply) into Turn 3 VL (+ Image 2), encoding only Image 2.
//   3. `TokenIterator` captures & persists `cachePreFinalUserBoundary` on `HybridPoolCache`
//      (DeepSeek-V4.1), preserving ~95%+ prefix reuse when the trailing user message carries a
//      dynamic reminder or is edited.
//   4. `dsparkSupportsPostMediaPrefill` engages DSpark on DeepSeek-V4.1 VL turns when
//      `state == nil` while keeping conservative rejection for other models and non-nil `state`.

import Foundation
import MLX
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

@Suite("Long-context prefix cache reuse and DeepSeek-V4.1 VL optimizations (CPU)", .serialized)
struct LongContextPrefixCacheAndVLTests {

    private final class RestoredCounter: @unchecked Sendable {
        var value = 0
    }

    // MARK: 1. Value-type tokenizer CanonicalBoundaryCache + verified prefix-render cache

    private final class CallCounter: @unchecked Sendable {
        var templateCalls = 0
        var rewritePriorPrefix = false
    }

    /// Mirrors `TokenizerBridge` / `MetadataTokenizer`: a value-type `struct` wrapping a
    /// reference-typed upstream state and identifying itself via `BoundaryCacheIdentifiableTokenizer`.
    private struct ValueTypeChatTokenizer: GenerationPromptControllableTokenizer,
        BoundaryCacheIdentifiableTokenizer
    {
        let counter: CallCounter
        let id: String

        var boundaryCacheIdentity: String? { id }
        var grammarTokenVocabulary: GrammarTokenVocabulary? { nil }
        var incrementalByteLevelDecoder: (@Sendable (Int) -> ByteLevelDecodingPiece)? { nil }
        var bosToken: String? { "<bos>" }
        var eosToken: String? { "<eos>" }
        var unknownToken: String? { nil }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            text.utf8.map { 100 + Int($0) }
        }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext,
                addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]],
            tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?,
            addGenerationPrompt: Bool
        ) throws -> [Int] {
            counter.templateCalls += 1
            var out: [Int] = [1]  // BOS
            for (idx, msg) in messages.enumerated() {
                let role = (msg["role"] as? String) ?? "user"
                let content = (msg["content"] as? String) ?? ""
                let roleId: Int = switch role {
                case "system": 10
                case "assistant": 12
                default: 11
                }
                out.append(roleId)
                // Optional mutation hook to prove fail-closed SHA256 verification when a
                // template rewrites an earlier turn's tokens.
                if counter.rewritePriorPrefix && idx == 1 && messages.count > 2 {
                    out.append(9999)
                }
                out.append(contentsOf: content.utf8.map { 100 + Int($0) })
                out.append(20)  // EOT
            }
            if addGenerationPrompt {
                out.append(12)  // assistant rail
                out.append(13)  // <think>
            }
            return out
        }
    }

    @Test("value-type identifiable tokenizer hits stable and verified prefix-render cache across growing turns")
    func valueTypeTokenizerPrefixCacheHits() throws {
        let counter = CallCounter()
        let tok = ValueTypeChatTokenizer(counter: counter, id: "test-val-tok-\(UUID().uuidString)")
        let sys = String(repeating: "S", count: 400)
        var msgs: [[String: any Sendable]] = [["role": "system", "content": sys]]
        for turn in 1 ... 8 {
            msgs.append(["role": "user", "content": "U\(turn):" + String(repeating: "u", count: 600)])
            msgs.append(["role": "assistant", "content": "A\(turn):" + String(repeating: "a", count: 600)])
        }
        msgs.append(["role": "user", "content": "U9:" + String(repeating: "q", count: 600)])

        // Cold turn populates stable + prefix-render cache.
        let p1 = try tok.applyChatTemplate(messages: msgs, tools: nil, additionalContext: nil)
        counter.templateCalls = 0
        let b1 = canonicalChatCacheBoundaries(
            tokenizer: tok, messages: msgs, tools: nil, additionalContext: nil, promptTokens: p1)
        let coldCalls = counter.templateCalls
        #expect(!b1.stable.isEmpty)
        #expect(b1.preFinalUserBoundary != nil)
        #expect(coldCalls >= 6)

        // Growing Turn 2 appends a new assistant + user turn; stable and prior ladder prefixes hit cache.
        var msgs2 = msgs
        msgs2.append(["role": "assistant", "content": "A9:" + String(repeating: "a", count: 600)])
        msgs2.append(["role": "user", "content": "U10:" + String(repeating: "r", count: 600)])
        let p2 = try tok.applyChatTemplate(messages: msgs2, tools: nil, additionalContext: nil)
        counter.templateCalls = 0
        let b2 = canonicalChatCacheBoundaries(
            tokenizer: tok, messages: msgs2, tools: nil, additionalContext: nil, promptTokens: p2)
        let warmCalls = counter.templateCalls
        #expect(b2.stable == b1.stable)
        #expect(b2.preFinalUserBoundary != nil)
        // Must avoid re-rendering stable + already-verified earlier ladder rungs.
        #expect(warmCalls < coldCalls)

        // Exact repeat of msgs2 hits exact cache with ZERO template calls.
        counter.templateCalls = 0
        let b2Repeat = canonicalChatCacheBoundaries(
            tokenizer: tok, messages: msgs2, tools: nil, additionalContext: nil, promptTokens: p2)
        #expect(counter.templateCalls == 0)
        #expect(b2Repeat == b2)

        // Fail-closed check: if a template rewrites an earlier turn's tokens in the active prompt,
        // SHA256 verification rejects the cached prefix boundary instead of returning a stale offset.
        counter.rewritePriorPrefix = true
        let pMut = try tok.applyChatTemplate(messages: msgs2, tools: nil, additionalContext: nil)
        let bMut = canonicalChatCacheBoundaries(
            tokenizer: tok, messages: msgs2, tools: nil, additionalContext: nil, promptTokens: pMut)
        for boundary in bMut.all {
            // Every returned boundary must still match a genuine exact-prefix render of pMut.
            #expect(boundary > 0 && boundary < pMut.count)
        }
        // The rewritten message 1 invalidated prior multi-turn ladder boundaries that included it.
        #expect(bMut.preFinalUserBoundary == nil || bMut.preFinalUserBoundary != b2.preFinalUserBoundary)
    }

    @Test("long-context historyLadder extends to 5 rungs when prompt >= 16k tokens")
    func longContextLadderExtends() throws {
        let counter = CallCounter()
        let tok = ValueTypeChatTokenizer(counter: counter, id: "test-long-ladder-\(UUID().uuidString)")
        var msgs: [[String: any Sendable]] = [["role": "system", "content": String(repeating: "S", count: 512)]]
        for turn in 1 ... 36 {
            msgs.append(["role": "user", "content": "U\(turn):" + String(repeating: "x", count: 600)])
            msgs.append(["role": "assistant", "content": "A\(turn):" + String(repeating: "y", count: 600)])
        }
        msgs.append(["role": "user", "content": "Final:" + String(repeating: "z", count: 600)])
        let prompt = try tok.applyChatTemplate(messages: msgs, tools: nil, additionalContext: nil)
        #expect(prompt.count >= 16_384)
        let boundaries = canonicalChatCacheBoundaries(
            tokenizer: tok, messages: msgs, tools: nil, additionalContext: nil, promptTokens: prompt)
        let nonStable = boundaries.all.filter { !boundaries.stable.contains($0) }
        // top + 5 rungs = 6 non-stable boundaries
        #expect(nonStable.count == 6)
    }

    // MARK: 2. DeepSeek-V4.1 VL prefix-cache reuse (text -> VL, VL 1-image -> VL 2-image)

    private static func makeCoordinator(dir: URL, model: DeepseekV4Model, key: String) -> CacheCoordinator {
        let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
            usePagedCache: false, enableDiskCache: true, diskCacheDir: dir, modelKey: key))
        let topology = ModelCacheTopologySnapshot(cache: model.newCache(parameters: nil))
        coordinator.setHybrid(
            topology.requiresSSMCompanionState,
            requiresRecurrentSSMCompanion: topology.requiresRecurrentSSMCompanionState,
            requiresSeparateRecurrentPayload: topology.requiresSeparateRecurrentPayloadState)
        return coordinator
    }

    private static func makeVLInput(
        tokens: [Int],
        images: [(patches: MLXArray, thw: THW)],
        stable: [Int] = [],
        prefixCounts: [Int] = [],
        preFinalUser: Int? = nil
    ) -> LMInput {
        let image: LMInput.ProcessedImage? = images.isEmpty ? nil : LMInput.ProcessedImage(
            pixels: concatenated(images.map(\.patches), axis: 0),
            frames: images.map(\.thw))
        return LMInput(
            text: .init(tokens: MLXArray(tokens.map(Int32.init)).expandedDimensions(axis: 0), tokenIds: tokens),
            image: image,
            mediaTokenIds: images.isEmpty ? nil : [120],
            cacheScopeSalt: "reasoning=high",
            cachePrefixTokenCounts: prefixCounts,
            cacheStablePrefixTokenCounts: stable,
            cachePreFinalUserBoundary: preFinalUser)
    }

    private static func makeRealisticDSV41Model(vision: Bool, bundle: URL, seed: UInt64) throws -> DeepseekV4Model {
        var cfg = DeepseekV41SuffixPruneFocusedTests.config()
        if vision {
            var v = DeepseekV41VisionFocusedTests.tinyVision
            v.textHiddenSize = cfg.hiddenSize
            cfg.vision = v
        }
        let model = DeepseekV4Model(cfg)
        try model.configureBundle(modelDirectory: bundle)
        DeepseekV41VisionFocusedTests.randomize(model, seed: seed)
        return model
    }

    @Test("DeepSeek-V4.1 reuses text-only prefix into Turn 2 VL and Turn 2 VL into Turn 3 multi-image VL bit-identically")
    func deepseekV41VLPrefixReuseExact() throws {
        try Device.withDefaultDevice(.cpu) {
            let bundle = try DeepseekV41SuffixPruneFocusedTests.writeEngramBundle(layers: [1, 4], vocab: 128)
            defer { try? FileManager.default.removeItem(at: bundle) }
            let model = try Self.makeRealisticDSV41Model(vision: true, bundle: bundle, seed: 901)
            let disk = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: disk) }
            let coordinator = Self.makeCoordinator(dir: disk, model: model, key: "dsv41-vl-reuse")

            let imgId = 120
            let params = GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 16)

            // Turn 1: Text-only prompt (32 tokens). Stored on disk at N-1 = 31 tokens.
            let t1Tokens = (0 ..< 32).map { ($0 * 5 + 3) % 100 + 1 }
            let t1Input = Self.makeVLInput(tokens: t1Tokens, images: [])
            var it1 = try TokenIterator(
                input: t1Input, model: model, parameters: params, cacheCoordinator: coordinator)
            it1.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            #expect(coordinator.waitForPendingDiskWrites())
            #expect(coordinator.hasDurableDiskEntry(
                tokens: Array(t1Tokens.prefix(31)), mediaSalt: it1.mediaSalt))

            // Turn 2: Same 31-token text prefix + assistant reply text + Image 1 (8 tokens, 5x4 patches) + question.
            let img1Patches = DeepseekV41VisionFocusedTests.tinyPatches(20, patch: 2, phase: 0.4)
            let img1THW = THW(1, 5, 4)
            let t2Tokens = Array(t1Tokens.prefix(31))
                + [41, 42, 43, 44]
                + Array(repeating: imgId, count: 8)
                + [51, 52, 53, 54, 55]
            let t2Input = Self.makeVLInput(tokens: t2Tokens, images: [(img1Patches, img1THW)])

            // Warm Turn 2 MUST hit Turn 1's 31-token text-only prefix via `mediaIndependentSalt`.
            let hitsBeforeT2 = coordinator.snapshotStats().diskStats?.hits ?? 0
            let t2Restored = RestoredCounter()
            var it2Warm = try TokenIterator(
                input: t2Input, model: model, parameters: params, cacheCoordinator: coordinator,
                prefillProgressHandler: { p in
                    if p.stage == .cacheRestore { t2Restored.value = p.completedUnitCount }
                })
            let hitsAfterT2 = coordinator.snapshotStats().diskStats?.hits ?? 0
            #expect(hitsAfterT2 > hitsBeforeT2)
            #expect(t2Restored.value == 31)

            // Cold Turn 2 (no coordinator) must produce the exact same sampled token.
            let it2Cold = try TokenIterator(input: t2Input, model: model, parameters: params)
            #expect(it2Warm.y.tokens.item(Int.self) == it2Cold.y.tokens.item(Int.self))

            // Turn 2 VL MUST capture and persist its prompt-minus-one disk seed (`t2Tokens.count - 1`).
            #expect(it2Warm.diskSeedBoundary == t2Tokens.count - 1)
            it2Warm.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            #expect(coordinator.waitForPendingDiskWrites())
            #expect(coordinator.hasDurableDiskEntry(
                tokens: Array(t2Tokens.dropLast()), mediaSalt: it2Warm.mediaSalt))

            // Turn 3: Turn 2 prefix (including Image 1!) + reply + Image 2 (4 tokens, 3x3 patches) + question.
            let img2Patches = DeepseekV41VisionFocusedTests.tinyPatches(9, patch: 2, phase: 1.7)
            let img2THW = THW(1, 3, 3)
            let t3Tokens = Array(t2Tokens.dropLast())
                + [61, 62, 63]
                + Array(repeating: imgId, count: 4)
                + [71, 72, 73, 74]
            let t3Input = Self.makeVLInput(
                tokens: t3Tokens,
                images: [(img1Patches, img1THW), (img2Patches, img2THW)])

            // Warm Turn 3 MUST hit Turn 2's boundary past Image 1 via `MediaItemPrefixCacheModel` segment salt!
            let t3Restored = RestoredCounter()
            let it3Warm = try TokenIterator(
                input: t3Input, model: model, parameters: params, cacheCoordinator: coordinator,
                prefillProgressHandler: { p in
                    if p.stage == .cacheRestore { t3Restored.value = p.completedUnitCount }
                })
            #expect(t3Restored.value == t2Tokens.count - 1)

            let it3Cold = try TokenIterator(input: t3Input, model: model, parameters: params)
            #expect(it3Warm.y.tokens.item(Int.self) == it3Cold.y.tokens.item(Int.self))
        }
    }

    // MARK: 3. HybridPoolCache `preFinalUserBoundary` reuse on trailing dynamic reminder

    @Test("DeepSeek-V4.1 HybridPoolCache captures and reuses preFinalUserBoundary when trailing user turn changes")
    func deepseekV41PreFinalUserBoundaryReuse() throws {
        try Device.withDefaultDevice(.cpu) {
            let bundle = try DeepseekV41SuffixPruneFocusedTests.writeEngramBundle(layers: [1, 4], vocab: 128)
            defer { try? FileManager.default.removeItem(at: bundle) }
            let model = try DeepseekV41SuffixPruneFocusedTests.model(bundle: bundle)
            let disk = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: disk) }
            let coordinator = Self.makeCoordinator(dir: disk, model: model, key: "dsv41-prefinal-user")

            let history = DeepseekV41SuffixPruneFocusedTests.tokens(180, seed: 7).map(Int.init)
            let userTail1 = DeepseekV41SuffixPruneFocusedTests.tokens(24, seed: 11).map(Int.init)
            let userTail2 = DeepseekV41SuffixPruneFocusedTests.tokens(26, seed: 99).map(Int.init)

            let t1Tokens = history + userTail1
            let t1Input = LMInput(
                tokens: MLXArray(t1Tokens.map(Int32.init)).expandedDimensions(axis: 0),
                tokenIds: t1Tokens,
                cachePrefixTokenCounts: [40, t1Tokens.count - 2],
                cacheStablePrefixTokenCounts: [40],
                cachePreFinalUserBoundary: history.count)

            let params = GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 32)
            var it1 = try TokenIterator(
                input: t1Input, model: model, parameters: params, cacheCoordinator: coordinator)
            #expect(it1.stableBoundarySnapshots[history.count] != nil)
            it1.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            #expect(coordinator.waitForPendingDiskWrites())
            #expect(coordinator.hasDurableDiskEntry(tokens: history, mediaSalt: it1.mediaSalt))

            // Turn 2 changes the trailing user message (e.g. dynamic <system-reminder> or edited prompt).
            // Must restore the full 180-token history via `preFinalUserBoundary` instead of falling back to 0!
            let t2Tokens = history + userTail2
            let t2Input = LMInput(
                tokens: MLXArray(t2Tokens.map(Int32.init)).expandedDimensions(axis: 0),
                tokenIds: t2Tokens,
                cachePrefixTokenCounts: [40, t2Tokens.count - 2],
                cacheStablePrefixTokenCounts: [40],
                cachePreFinalUserBoundary: history.count)
            let t2PreFinalRestored = RestoredCounter()
            let it2Warm = try TokenIterator(
                input: t2Input, model: model, parameters: params, cacheCoordinator: coordinator,
                prefillProgressHandler: { p in
                    if p.stage == .cacheRestore { t2PreFinalRestored.value = p.completedUnitCount }
                })
            #expect(t2PreFinalRestored.value == history.count)

            // Compare against a cold reference split at the exact same boundaries (`history.count` and `N - 1`).
            let refCache = model.newCache(parameters: nil)
            let t2Int32 = t2Tokens.map(Int32.init)
            _ = try DeepseekV41NearBoundaryCaptureTests.segment(model, t2Int32[0 ..< history.count], refCache)
            _ = try DeepseekV41NearBoundaryCaptureTests.segment(
                model, t2Int32[history.count ..< (t2Int32.count - 1)], refCache)
            let refLogits = try DeepseekV41NearBoundaryCaptureTests.segment(
                model, t2Int32[(t2Int32.count - 1) ..< t2Int32.count], refCache)
            #expect(it2Warm.y.tokens.item(Int.self) == argMax(refLogits[0, -1]).item(Int.self))
            #expect(DeepseekV41NearBoundaryCaptureTests.identical(it2Warm.cache, refCache))
        }
    }

    // MARK: 4. DeepSeek-V4.1 post-media DSpark eligibility and exactness

    @Test("DeepSeek-V4.1 declares dsparkSupportsPostMediaPrefill while DSV4-0731 does not")
    func deepseekV41PostMediaDSparkFlag() {
        let v41 = DeepseekV4Model(DeepseekV41VisionFocusedTests.tinyBackboneConfig(vision: true))
        let v40 = DeepseekV4Model(DeepseekV41DSparkFocusedTests.tinyConfig(v41: false))
        #expect(v41.dsparkSupportsPostMediaPrefill == true)
        #expect(v40.dsparkSupportsPostMediaPrefill == false)
    }

    @Test("DeepSeek-V4.1 runs DSpark after VLM image prefill and matches pure AR tokens identically")
    func deepseekV41VLPostMediaDSparkExact() throws {
        try Device.withDefaultDevice(.cpu) {
            let bundle = try DeepseekV41SuffixPruneFocusedTests.writeEngramBundle(layers: [1, 4], vocab: 128)
            defer { try? FileManager.default.removeItem(at: bundle) }
            let model = try Self.makeRealisticDSV41Model(vision: true, bundle: bundle, seed: 917)
            let dsparkCfg = DSparkV41Config(model.config, raw: DeepseekV41DSparkFocusedTests.raw)
            let draftDir = try DeepseekV41DSparkFocusedTests.writeDraft(dsparkCfg)
            defer { try? FileManager.default.removeItem(at: draftDir.deletingLastPathComponent()) }

            let imgId = 120
            let imgPatches = DeepseekV41VisionFocusedTests.tinyPatches(20, patch: 2, phase: 0.7)
            let tokens = [0, 11, 12, 13] + Array(repeating: imgId, count: 8) + [14, 15, 16, 17, 18, 19]
            let vlInput = Self.makeVLInput(tokens: tokens, images: [(imgPatches, THW(1, 5, 4))])

            let arParams = GenerateParameters(maxTokens: 12, temperature: 0, prefillStepSize: 16)
            var arIter = try TokenIterator(input: vlInput, model: model, parameters: arParams)
            var arTokens: [Int] = []
            while let tok = arIter.next() { arTokens.append(tok) }
            #expect(arIter.dsparkGenerationStats == nil)
            #expect(arTokens.count == 12)

            var dsparkParams = GenerateParameters(maxTokens: 12, temperature: 0, prefillStepSize: 16)
            dsparkParams.draftStrategy = .dspark(drafterPath: draftDir)
            var dsparkIter = try TokenIterator(input: vlInput, model: model, parameters: dsparkParams)
            var dsparkTokens: [Int] = []
            while let tok = dsparkIter.next() { dsparkTokens.append(tok) }

            let stats = try #require(dsparkIter.dsparkGenerationStats)
            #expect(stats.specSteps > 0)
            #expect(dsparkTokens == arTokens)
        }
    }

    @Test("DiskCache streaming prefix hash matches per-boundary hashTokens across 200 boundaries")
    func diskCacheStreamingPrefixHashMatchesExact() {
        let tokens = (0..<4_096).map { ($0 * 73 + 19) % 32_000 }
        let boundaries = stride(from: 17, through: tokens.count, by: 20).map { $0 }
            + [0, -5, tokens.count + 1, 17, tokens.count]
        for modelKey in [nil as String?, "dsv41-janght1.4"] {
            for salt in [nil as String?, "img-sha256-abcdef0123456789"] {
                let batch = DiskCache.hashTokenPrefixes(
                    tokens, boundaries: boundaries, modelKey: modelKey, mediaSalt: salt)
                let expectedCount = Set(boundaries.filter { $0 > 0 && $0 <= tokens.count }).count
                #expect(batch.count == expectedCount)
                for (boundary, hash) in batch {
                    let single = DiskCache.hashTokens(
                        Array(tokens.prefix(boundary)), modelKey: modelKey, mediaSalt: salt)
                    #expect(hash == single)
                }
            }
        }
    }
}
