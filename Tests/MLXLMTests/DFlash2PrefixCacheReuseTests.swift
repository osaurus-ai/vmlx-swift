// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Does DFlash 2 keep cross-turn prefix caching working?
//
// This is not a performance question, it is a correctness-of-plumbing
// one, and it cannot be answered by looking at output: a turn that
// re-prefills a 3k-token prompt it should have restored produces exactly
// the right answer, just slowly. The only direct evidence is which
// tokens the model was actually asked to forward.
//
// So these tests use the same recording fake as
// `HybridStripBoundaryPrefillTests`: a model that appends every token id
// it forwards to an array. Turn 2 must forward ONLY its new suffix.
//
// The hybrid case is the one that matters. Qwen3.8 — the family DFlash 2
// targets — is 48 GatedDeltaNet layers, and hybrid state is
// path-dependent, so the finished prompt cache cannot be trimmed back to
// a reusable boundary. The only reusable checkpoint is the
// generation-suffix-stripped one, captured DURING prefill. An iterator
// that stores only the full prompt stores a boundary the next turn can
// never match, and cross-turn reuse silently drops to zero.

import Foundation
import Cmlx
import MLX
@testable import MLXLMCommon
import MLXNN
import XCTest

/// Hybrid target that records forwarded tokens and satisfies everything
/// DFlash 2 asks of a target: per-layer capture, a shared embedding and
/// LM head, and per-step recurrent prefix-state recording.
private class RecordingDFlash2Target: Module, LanguageModel, HiddenStateCaptureModel,
    TokenEmbedderModel, @unchecked Sendable
{
    private(set) var forwarded: [Int] = []
    private(set) var forwardedCounts: [Int] = []
    private(set) var lastOffsets: [Int] = []
    private(set) var recurrentSum: Float = 0
    let hidden: Int
    let vocab: Int
    /// Attention only, without the recurrent layer.
    var dense = false

    init(hidden: Int, vocab: Int) {
        self.hidden = hidden
        self.vocab = vocab
        super.init()
    }

    var vocabularySize: Int { vocab }

    func resetRecording() {
        forwarded.removeAll()
        forwardedCounts.removeAll()
    }

    // Hybrid like the real target family (Qwen3.8 = 48 GDN + 16 attention):
    // one recurrent layer plus one attention layer. A pure-Mamba fake is
    // unrepresentative — with no KV layer, a disk hit has nothing to
    // restore and the conservative rollback re-prefills everything, which
    // is TokenIterator's behaviour too, not a DFlash 2 defect.
    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        dense ? [KVCacheSimple()] : [MambaCache(), KVCacheSimple()]
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        .tokens(input.text)
    }

    func embed(_ tokenIds: MLXArray) -> MLXArray {
        let ids = tokenIds.asType(.float32).expandedDimensions(axis: -1)
        return MLX.broadcast(ids / Float(vocab), to: ids.shape.dropLast() + [hidden])
            .asType(.float32)
    }

    func projectToLogits(_ h: MLXArray) -> MLXArray {
        let rows = h.dim(0) * h.dim(1)
        return MLXArray.zeros([h.dim(0), h.dim(1), vocab]) + h.sum(axis: -1, keepDims: true)
            + MLXArray(Float(rows)) * 0
    }

    func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]?, captureLayerIDs: Set<Int>
    ) -> (logits: MLXArray, capturedHiddenStates: [Int: MLXArray]) {
        callAsFunction(
            inputs, cache: cache, captureLayerIDs: captureLayerIDs,
            recordPrefixCommitStates: false)
    }

    func callAsFunction(
        _ inputs: MLXArray, cache: [KVCache]?, captureLayerIDs: Set<Int>,
        recordPrefixCommitStates: Bool
    ) -> (logits: MLXArray, capturedHiddenStates: [Int: MLXArray]) {
        let ids = inputs.reshaped([-1]).asArray(Int32.self).map(Int.init)
        forwarded.append(contentsOf: ids)
        forwardedCounts.append(ids.count)

        if let mamba = cache?.first as? MambaCache {
            let base = mamba.state.first?.asArray(Float.self).first ?? 0
            var running = base
            for (step, id) in ids.enumerated() {
                running += Float(id)
                if recordPrefixCommitStates, ids.count > 1 {
                    // One checkpoint per prefix length, exactly what
                    // `commitRecordedPrefix` looks up on rollback.
                    mamba.recordPrefixCommitState(
                        length: step + 1,
                        arrays: [MLXArray([running]).reshaped([1, 1, 1])],
                        offset: mamba.offset + step + 1)
                }
            }
            mamba.state = [MLXArray([running]).reshaped([1, 1, 1])]
            mamba.offset += ids.count
            recurrentSum = running
        }

        if let kv = cache?.last as? KVCacheSimple {
            let n = ids.count
            _ = kv.update(
                keys: MLXArray.zeros([1, 1, n, 2]),
                values: MLXArray.zeros([1, 1, n, 2]))
        }

        lastOffsets = cache?.map(\.offset) ?? []
        let h = embed(inputs)
        var captured: [Int: MLXArray] = [:]
        for id in captureLayerIDs { captured[id] = h }
        return (projectToLogits(h), captured)
    }

    var supportsCapturingPrefixCommitRecording: Bool { true }
}

private final class RecordingMediaDFlash2Target: RecordingDFlash2Target,
    DFlash2MediaPrefillModel, MediaItemPrefixCacheModel, @unchecked Sendable
{
    /// Keys the cache per image, as Qwen3.5 and MuseGlimmer do.
    var separateImages = false
    func mediaItemSpans(in input: LMInput, tokenIds: [Int]) -> [MediaItemSpan]? {
        separateImages ? TwoImagePrompt.spans(tokenIds) : nil
    }
    var dflash2SupportsRestoredMediaSuffix = true
    var statesBeforeFirstMediaTokenAreMediaIndependent = true
    var exactPrefixRestoreIsSuffixIndependent: Bool { true }
    var dflash2PositionDelta: Int { 0 }
    func dflash2ResetPositionState() {}

    func dflash2MediaPrefill(
        _ input: LMInput, cache: [KVCache], captureLayerIDs: Set<Int>, stepSize: Int,
        restoredPrefix: Int, boundary: Int?, onBoundary: () -> Void,
        onChunk: ([Int: MLXArray]) -> Void
    ) throws -> MLXArray {
        var offset = restoredPrefix
        var logits: MLXArray?
        while offset < input.text.tokens.dim(1) {
            var end = min(offset + stepSize, input.text.tokens.dim(1))
            if let boundary, offset < boundary, boundary < end { end = boundary }
            let output = callAsFunction(input.text.tokens[0..., offset..<end], cache: cache,
                                        captureLayerIDs: captureLayerIDs)
            onChunk(output.capturedHiddenStates)
            MLX.eval(cache)
            if end == boundary { onBoundary() }
            logits = output.logits[0..., (end - offset - 1)..., 0...]
            offset = end
        }
        return try XCTUnwrap(logits)
    }
}

final class DFlash2PrefixCacheReuseTests: XCTestCase {

    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs { try? FileManager.default.removeItem(at: dir) }
        tempDirs.removeAll()
        super.tearDown()
    }

    private let genPromptSuffix = [201, 202, 203]
    private let turn1User = [11, 12, 13, 14, 15, 16, 17]
    private let turn2Extra = [31, 32, 33, 34]
    private let hiddenSize = 8
    private let vocabSize = 256

    private func makeCoordinator(
        modelKey: String = "recording-dflash2|reasoning=off", usePagedCache: Bool = true
    )
        -> CacheCoordinator
    {
        let diskDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("dflash2-cache-\(UUID().uuidString)")
        tempDirs.append(diskDir)
        let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
            usePagedCache: usePagedCache,
            enableDiskCache: true,
            diskCacheDir: diskDir,
            modelKey: modelKey))
        coordinator.setHybrid(true)
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        return coordinator
    }

    /// Tiny drafter with the DFlash 2 shape. Weights are the module's own
    /// initialisation — these tests are about which tokens get forwarded,
    /// not about what the drafter predicts.
    private func makeDrafter() throws -> DFlash2DraftModel {
        let json: [String: Any] = [
            "hidden_size": hiddenSize,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 16,
            "vocab_size": vocabSize,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 4096,
            "num_target_layers": 1,
            "is_causal": false,
            "layer_types": ["full_attention"],
            "rope_parameters": ["rope_theta": 10000, "rope_type": "default"],
            "dflash_config": [
                "block_size": 4,
                "conv_kernel_size": 2,
                "conv_group_size": 2,
                "mask_token_id": 250,
                "selector_rank": 4,
                "selector_top_k": 2,
                "target_layer_ids": [0],
            ],
        ]
        return DFlash2DraftModel(try DFlash2Configuration(json: json))
    }

    private func input(_ tokens: [Int]) -> LMInput {
        LMInput(tokens: MLXArray(tokens.map { Int32($0) }).expandedDimensions(axis: 0))
    }

    private func parameters() -> GenerateParameters {
        var p = GenerateParameters(maxTokens: 2, temperature: 0)
        p.prefillStepSize = 4
        return p
    }

    func testSSDStoresOwnTheChatBeforeAnyCacheHit() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        if let path = ProcessInfo.processInfo.environment["VMLX_DIAGNOSTIC_METALLIB"] {
            _ = path.withCString { mlx_metal_set_metallib_path($0) }
        }
        for canonical in [false, true] {
            let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
            let coordinator = makeCoordinator()
            coordinator.setHybrid(canonical)
            var settings = parameters()
            settings.cacheChainId = "active-chat-owner"
            var iterator = try DFlash2TokenIterator(
                input: input(turn1User + genPromptSuffix), target: target,
                drafter: makeDrafter(), blockSize: nil, parameters: settings,
                cacheCoordinator: coordinator)
            iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())
            let rows = try XCTUnwrap(coordinator.diskCache).quotaEntries()
            XCTAssertFalse(rows.isEmpty)
            XCTAssertTrue(rows.allSatisfy { $0.chainId == "active-chat-owner" },
                          "ownership must be recorded at store, not adopted at the next cache hit")
            // A newer inactive chat must not displace this first-write resume
            // point merely because no cache hit has adopted its owner yet.
            let activeRows = rows.map {
                QuotaRow(id: $0.hash, tokenCount: $0.tokenCount,
                         bytes: $0.bytes + $0.companionBytes, recency: 1,
                         isStableRoot: $0.isStableRoot, isResumeBoundary: $0.isResumeBoundary,
                         isPostAnswer: $0.isPostAnswer, isCanonicalCheckpoint: $0.isCanonicalCheckpoint,
                         chainId: $0.chainId, isLegacyCompanion: false)
            }
            let activeBytes = activeRows.reduce(Int64(0)) { $0 + $1.bytes }
            let newerCold = QuotaRow(id: "newer-inactive-chat", tokenCount: 100,
                                    bytes: activeBytes, recency: 2, isStableRoot: false,
                                    chainId: "inactive-chat", isLegacyCompanion: false)
            let pressure = DiskQuotaPlanner.plan(rows: activeRows + [newerCold],
                                                 capBytes: activeBytes, activeChain: settings.cacheChainId)
            XCTAssertEqual(Set(pressure.evict), ["newer-inactive-chat"])
        }
    }

    /// A marked old resume point must not make the next canonical snapshot
    /// disposable. Exercise the real iterator, writer, quota deletion and
    /// disk-only restore; a correct answer alone would hide the cold prefill.
    func testCanonicalResumeSurvivesQuotaBesideAnOlderMarkedBoundary() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        if let path = ProcessInfo.processInfo.environment["VMLX_DIAGNOSTIC_METALLIB"] {
            _ = path.withCString { mlx_metal_set_metallib_path($0) }
        }
        try Device.withDefaultDevice(.gpu) {
            let coordinator = makeCoordinator(usePagedCache: false)
            let disk = try XCTUnwrap(coordinator.diskCache)
            let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
            var settings = parameters()
            settings.cacheChainId = "connected-tool-chat"
            let firstPrompt = turn1User + genPromptSuffix
            let salt = computeCacheSalt(for: input(firstPrompt), parameters: settings)
            var first = try DFlash2TokenIterator(
                input: input(firstPrompt), target: target, drafter: makeDrafter(),
                blockSize: nil, parameters: settings, cacheCoordinator: coordinator)
            first.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())
            // Seed the existing marked boundary, as produced by AR/native MTP
            // before the user switches to a bundled drafter.
            let oldArrays = try XCTUnwrap(disk.fetch(tokens: turn1User, mediaSalt: salt))
            disk.store(tokens: turn1User, arrays: oldArrays, mediaSalt: salt,
                       enforceQuota: false, chainId: settings.cacheChainId,
                       isResumeBoundary: true)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())

            let secondPrefix = turn1User + turn2Extra
            var second = try DFlash2TokenIterator(
                input: input(secondPrefix + genPromptSuffix), target: target,
                drafter: makeDrafter(), blockSize: nil, parameters: settings,
                cacheCoordinator: coordinator)
            second.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())
            let newRow = try XCTUnwrap(disk.quotaEntries().first {
                $0.tokenCount == secondPrefix.count
            })
            XCTAssertTrue(newRow.isResumeBoundary)
            coordinator.updateDiskCap(bytes: Int(newRow.bytes + newRow.companionBytes))
            coordinator.enforceCombinedDiskQuota(activeChain: settings.cacheChainId)
            XCTAssertTrue(disk.hasDurableEntry(tokens: secondPrefix, mediaSalt: salt))
            XCTAssertFalse(disk.hasDurableEntry(tokens: turn1User, mediaSalt: salt))

            target.resetRecording()
            let newSuffix = [41, 42] + genPromptSuffix
            _ = try DFlash2TokenIterator(
                input: input(secondPrefix + newSuffix), target: target,
                drafter: makeDrafter(), blockSize: nil, parameters: settings,
                cacheCoordinator: coordinator)
            XCTAssertEqual(target.forwarded, newSuffix,
                           "the next tool/chat step must restore disk and forward only its new suffix")
        }
    }

    /// Publish the reusable boundary before decode without retaining either checkpoint.
    func testCanonicalCheckpointIsStoredBeforeDecodeWithoutRetainedCopies() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        let coordinator = makeCoordinator(usePagedCache: false)
        let disk = try XCTUnwrap(coordinator.diskCache)
        disk.writeBehind = true
        var iterator = try DFlash2TokenIterator(
            input: input(turn1User + genPromptSuffix), target: target,
            drafter: makeDrafter(), blockSize: nil, parameters: parameters(),
            cacheCoordinator: coordinator)

        XCTAssertEqual(iterator.retainedCheckpointTokenCounts, [])
        XCTAssertEqual(target.forwarded, turn1User + genPromptSuffix)
        XCTAssertTrue(disk.waitForPendingWrites(timeout: 10))
        let salt = computeCacheSalt(for: input(turn1User + genPromptSuffix), parameters: parameters())
        let arrays = try XCTUnwrap(disk.fetch(tokens: turn1User, mediaSalt: salt))
        var restored = target.newCache(parameters: parameters())
        XCTAssertEqual(restoreFromDiskArrays(arrays, into: &restored), turn1User.count)
        XCTAssertEqual(restored.first?.state.first?.item(Float.self), Float(turn1User.reduce(0, +)))
        let stores = disk.snapshotStats().stores
        iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(disk.snapshotStats().stores, stores, "terminal store must not enqueue the same boundary again")
    }

    func testRejectedEarlyPublicationKeepsOnlyCanonicalCheckpointForRetry() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        let coordinator = makeCoordinator(usePagedCache: false)
        let disk = try XCTUnwrap(coordinator.diskCache)
        disk.publishFaultForTesting = { throw CocoaError(.fileWriteUnknown) }
        var iterator = try DFlash2TokenIterator(
            input: input(turn1User + genPromptSuffix), target: target,
            drafter: makeDrafter(), blockSize: nil, parameters: parameters(),
            cacheCoordinator: coordinator)
        XCTAssertEqual(iterator.retainedCheckpointTokenCounts, [turn1User.count])
        let salt = computeCacheSalt(for: input(turn1User + genPromptSuffix), parameters: parameters())
        XCTAssertFalse(coordinator.hasValidatedDiskEntry(tokens: turn1User, mediaSalt: salt))
        disk.publishFaultForTesting = nil
        iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(iterator.retainedCheckpointTokenCounts, [])
        XCTAssertNotNil(disk.fetch(tokens: turn1User, mediaSalt: salt))
    }

    func testPrefillForwardsEachPromptTokenExactlyOnce() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        let drafter = try makeDrafter()
        let coordinator = makeCoordinator()
        let prompt = turn1User + genPromptSuffix

        var iterator = try DFlash2TokenIterator(
            input: input(prompt),
            target: target,
            drafter: drafter,
            blockSize: nil,
            parameters: parameters(),
            cacheCoordinator: coordinator)

        XCTAssertEqual(
            target.forwarded, prompt,
            "prefill must forward the prompt once, in order, with no replay")

        let afterPrefill = target.forwarded
        iterator.storeCacheAfterGeneration(
            generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(
            target.forwarded, afterPrefill,
            "storing the reusable boundary must not re-derive it through the model")
    }

    /// The one that matters: turn 2 must reuse turn 1's stored prefix and
    /// forward only what is new.
    ///
    /// A hybrid's reusable checkpoint is the generation-suffix-stripped
    /// prefix — turn 2's prompt is `turn1User + <assistant reply> + …`,
    /// which does NOT contain turn 1's full prompt, because the generation
    /// prompt suffix is replaced. Storing only the full prompt therefore
    /// stores something no later turn can ever match.
    func testSecondTurnReusesStoredPrefixInsteadOfReprefilling() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        let drafter = try makeDrafter()
        let coordinator = makeCoordinator()

        // Turn 1.
        let turn1 = turn1User + genPromptSuffix
        var first = try DFlash2TokenIterator(
            input: input(turn1),
            target: target,
            drafter: drafter,
            blockSize: nil,
            parameters: parameters(),
            cacheCoordinator: coordinator)
        _ = first.next()
        first.storeCacheAfterGeneration(
            generatedTokenIds: [], includeGeneratedBoundary: false)

        // Store-side probe first, mirroring HybridStripBoundaryPrefillTests:
        // the stripped boundary must be fetchable before turn 2 can use it.
        let mediaSalt = computeCacheSalt(
            for: input(turn1), parameters: parameters())
        let probe = coordinator.fetch(
            tokens: turn1User + turn2Extra + genPromptSuffix,
            mediaSalt: mediaSalt,
            skipExactDiskBoundary: true)
        guard case .hit(let matched, _, let detail, _, _, _) = probe else {
            return XCTFail("stripped boundary was not stored or is not matchable — fetch missed")
        }
        XCTAssertEqual(matched, turn1User.count, "match must be the stripped prefix (detail \(detail))")

        // Turn 2 continues the conversation: the same user turn, then the
        // assistant's reply, then a new user turn and a fresh generation
        // prompt. Everything up to `turn1User.count` is shared.
        target.resetRecording()
        let turn2 = turn1User + turn2Extra + genPromptSuffix
        _ = try DFlash2TokenIterator(
            input: input(turn2),
            target: target,
            drafter: drafter,
            blockSize: nil,
            parameters: parameters(),
            cacheCoordinator: coordinator)

        XCTAssertLessThan(
            target.forwarded.count, turn2.count,
            """
            Turn 2 re-prefilled all \(turn2.count) tokens — the stored prefix was never \
            matched, so DFlash 2 has disabled cross-turn cache reuse. Forwarded: \
            \(target.forwarded)
            """)
        XCTAssertEqual(
            Array(target.forwarded.suffix(genPromptSuffix.count)), genPromptSuffix,
            "the tail actually forwarded must end at the new generation prompt")
    }

    /// An exact hybrid snapshot cannot be rewound by trimming only KV.
    /// With N-1 available, reuse it; with only N available, safely re-prefill.
    func testExactHybridHitKeepsRecurrentAndKVBoundariesAligned() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        for includePreviousBoundary in [false, true] {
            let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
            let coordinator = makeCoordinator()
            let prompt = turn1User + genPromptSuffix
            let mediaSalt = computeCacheSalt(for: input(prompt), parameters: parameters())
            let lengths =
                includePreviousBoundary ? [prompt.count - 1, prompt.count] : [prompt.count]
            for length in lengths {
                let prefix = Array(prompt.prefix(length))
                let cache = target.newCache(parameters: parameters())
                _ = target(
                    MLXArray(prefix.map(Int32.init)).expandedDimensions(axis: 0),
                    cache: cache, captureLayerIDs: [0])
                MLX.eval(cache)
                coordinator.storeAfterGeneration(
                    promptTokens: prefix, perLayerData: extractLayerData(from: cache),
                    ssmStates: extractSSMStates(from: cache), cache: cache,
                    mediaSalt: mediaSalt)
            }
            // Confirm this test actually seeded the exact N boundary.
            let probe = coordinator.fetch(tokens: prompt, mediaSalt: mediaSalt)
            guard case .hit(let matched, _, _, let blocks, _, _) = probe else {
                return XCTFail("exact hybrid snapshot was not stored")
            }
            coordinator.release(blocks: blocks)
            XCTAssertEqual(matched, prompt.count)
            target.resetRecording()
            _ = try DFlash2TokenIterator(
                input: input(prompt), target: target, drafter: makeDrafter(), blockSize: nil,
                parameters: parameters(), cacheCoordinator: coordinator)
            XCTAssertEqual(target.forwarded, includePreviousBoundary ? [prompt.last!] : prompt)
            XCTAssertEqual(target.lastOffsets, [prompt.count, prompt.count])
            XCTAssertEqual(target.recurrentSum, Float(prompt.reduce(0, +)))
        }
    }

    func testNewMediaRestoresIndependentTextPrefixOnlyWithBothCapabilities() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        if let path = ProcessInfo.processInfo.environment["VMLX_DIAGNOSTIC_METALLIB"] {
            _ = path.withCString { mlx_metal_set_metallib_path($0) }
        }
        for (independent, mediaSuffix) in [(true, true), (false, true), (true, false)] {
            let target = RecordingMediaDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
            target.statesBeforeFirstMediaTokenAreMediaIndependent = independent
            target.dflash2SupportsRestoredMediaSuffix = mediaSuffix
            let coordinator = makeCoordinator(usePagedCache: false)
            var first = try DFlash2TokenIterator(
                input: input(turn1User + genPromptSuffix), target: target,
                drafter: makeDrafter(), blockSize: nil, parameters: parameters(),
                cacheCoordinator: coordinator)
            first.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())
            target.resetRecording()
            let suffix = [99, 31, 32] + genPromptSuffix
            let prompt = turn1User + suffix
            let media = LMInput(text: input(prompt).text,
                image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])), mediaTokenIds: [99])
            var second = try DFlash2TokenIterator(
                input: media, target: target, drafter: makeDrafter(), blockSize: nil,
                parameters: parameters(), cacheCoordinator: coordinator)
            XCTAssertEqual(target.forwarded, independent && mediaSuffix ? suffix : prompt)
            XCTAssertEqual(target.recurrentSum, Float(prompt.reduce(0, +)))
            XCTAssertEqual(target.lastOffsets, [prompt.count, prompt.count])
            second.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())
        }
    }

    func testMediaIsRejectedBeforeTargetForwarding() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        let mediaInputs = [
            LMInput(
                text: input(turn1User).text,
                image: .init(pixels: MLXArray.zeros([1, 3, 2, 2]))),
            LMInput(
                text: input(turn1User).text,
                video: .init(pixels: MLXArray.zeros([1, 3, 2, 2]))),
            LMInput(
                text: input(turn1User).text,
                audio: .init(waveform: MLXArray.zeros([16]))),
        ]
        XCTAssertNil(DFlash2TokenIterator.unservableReason(parameters(), input: input(turn1User)))
        for media in mediaInputs {
            XCTAssertNotNil(DFlash2TokenIterator.unservableReason(parameters(), input: media))
            XCTAssertThrowsError(
                try DFlash2TokenIterator(
                    input: media, target: target, drafter: makeDrafter(), blockSize: nil,
                    parameters: parameters()))
        }
        XCTAssertTrue(target.forwarded.isEmpty)
    }

    /// Reasoning effort is part of the cache key (the host stamps it into
    /// `modelKey`). A different effort must NOT restore the other
    /// effort's state — that would silently answer turn 2 from a prefix
    /// built under different instructions.
    func testDifferentReasoningEffortDoesNotReuseTheOtherKeysPrefix() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        let drafter = try makeDrafter()
        let turn1 = turn1User + genPromptSuffix

        let low = makeCoordinator(modelKey: "recording-dflash2|reasoning=low")
        var first = try DFlash2TokenIterator(
            input: input(turn1), target: target, drafter: drafter, blockSize: nil,
            parameters: parameters(), cacheCoordinator: low)
        _ = first.next()
        first.storeCacheAfterGeneration(
            generatedTokenIds: [], includeGeneratedBoundary: false)

        // Same prompt, different effort ⇒ different coordinator scope.
        target.resetRecording()
        let high = makeCoordinator(modelKey: "recording-dflash2|reasoning=high")
        _ = try DFlash2TokenIterator(
            input: input(turn1), target: target, drafter: drafter, blockSize: nil,
            parameters: parameters(), cacheCoordinator: high)

        XCTAssertEqual(
            target.forwarded, turn1,
            "a different reasoning-effort scope must prefill from scratch, not inherit the other scope's cache"
        )
    }

    /// The osaurus live-gate crash recipe: a SAMPLED (non-greedy) dFlash-2
    /// turn generates, stores its cache, and a follow-on request on the
    /// same coordinator builds a second iterator. The app died inside the
    /// second `DFlash2TokenIterator.init` with an `MLXArray.item`
    /// precondition (2026-08-20). Greedy variants of this flow are covered
    /// above and never crashed — the bundle's real defaults
    /// (temp 1.0, top_p 0.95, top_k 20) are what users actually run.
    func testSampledTurnThenRestoreDoesNotCrash() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        let drafter = try makeDrafter()
        let coordinator = makeCoordinator()

        var sampled = GenerateParameters(maxTokens: 6, temperature: 1.0)
        sampled.topP = 0.95
        sampled.topK = 20
        sampled.prefillStepSize = 4

        // Turn 1: sampled generation, then store.
        let turn1 = turn1User + genPromptSuffix
        var first = try DFlash2TokenIterator(
            input: input(turn1), target: target, drafter: drafter, blockSize: nil,
            parameters: sampled, cacheCoordinator: coordinator)
        var generated: [Int] = []
        while let token = first.next(), generated.count < 6 {
            generated.append(token)
        }
        first.storeCacheAfterGeneration(
            generatedTokenIds: generated, includeGeneratedBoundary: false)

        // Follow-on request (the app's auto-title or next turn): same
        // coordinator, extended prompt, same sampled params. Must build —
        // a poisoned stored entry has to read as a miss, never crash.
        let turn2 = turn1User + generated + turn2Extra + genPromptSuffix
        var second = try DFlash2TokenIterator(
            input: input(turn2), target: target, drafter: drafter, blockSize: nil,
            parameters: sampled, cacheCoordinator: coordinator)
        XCTAssertNotNil(second.next(), "follow-on turn must produce a token")
    }

    // MARK: The prompt is cut where TokenIterator cuts it

    private let system = [1, 2, 3, 4, 5, 6]
    private var history: [Int] { system + [21, 22, 23, 24] }
    private var chat: [Int] { history + turn1User + genPromptSuffix }

    private func chatInput(_ ids: [Int], preFinalUser: Int?) -> LMInput {
        LMInput(
            tokens: MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0), tokenIds: ids,
            cachePrefixTokenCounts: [system.count, history.count, ids.count - genPromptSuffix.count],
            cacheStablePrefixTokenCounts: [system.count], cachePreFinalUserBoundary: preFinalUser)
    }

    /// Where a prompt is cut changes the state it builds, so a greedy answer is the same with and without a drafter
    /// only if both cut it at the same places.
    func testPromptIsCutWhereTokenIteratorCutsIt() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let strip = chat.count - genPromptSuffix.count
        let partition = [system.count - 1, system.count]
        let cases: [(name: String, dense: Bool, stores: Bool, preFinalUser: Int?, cuts: [Int])] = [
            ("hybrid", false, true, history.count, [system.count - 1, history.count, strip]),
            // The newest history boundary is no substitute: TokenIterator does not cut there.
            ("hybrid, last user message not declared", false, true, nil, [system.count - 1, strip]),
            ("hybrid, no prompt cache", false, false, history.count, partition),
            ("dense", true, true, history.count, partition),
            ("dense, no prompt cache", true, false, history.count, partition),
        ]
        for item in cases {
            func run(_ start: (RecordingDFlash2Target, LMInput, GenerateParameters, CacheCoordinator?) throws -> [Int])
                throws -> (cuts: [Int], retained: [Int])
            {
                let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
                target.dense = item.dense
                let coordinator = item.stores ? makeCoordinator(usePagedCache: false) : nil
                coordinator?.setHybrid(!item.dense)
                var settings = parameters()
                settings.prefillStepSize = 512
                let retained = try start(
                    target, chatInput(chat, preFinalUser: item.preFinalUser), settings, coordinator)
                var ends: [Int] = []
                for count in target.forwardedCounts where (ends.last ?? 0) < chat.count {
                    ends.append((ends.last ?? 0) + count)
                }
                XCTAssertEqual(Array(target.forwarded.prefix(chat.count)), chat, item.name)
                return (Array(ends.dropLast()), retained)
            }
            let plain = try run { target, input, settings, coordinator in
                _ = try TokenIterator(
                    input: input, model: target, parameters: settings, cacheCoordinator: coordinator)
                return []
            }
            XCTAssertEqual(plain.cuts, item.cuts, "\(item.name): TokenIterator")
            let drafted = try run { target, input, settings, coordinator in
                try DFlash2TokenIterator(
                    input: input, target: target, drafter: makeDrafter(), blockSize: nil,
                    parameters: settings, cacheCoordinator: coordinator
                ).retainedCheckpointTokenCounts
            }
            XCTAssertEqual(drafted.cuts, item.cuts, "\(item.name): DFlash2")
            XCTAssertEqual(drafted.retained, [], "\(item.name): a cut that is not stored must not keep a copy")
        }
    }

    /// The states kept at those cuts serve an edited last message and a new chat with the same system prompt.
    func testStatesAtTheCutsServeAnEditedMessageAndANewChat() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let edited = history + [41, 42, 43] + genPromptSuffix
        let newChat = system + [51, 52, 53, 54] + genPromptSuffix
        for (name, next, restored) in [
            ("edited message", edited, history.count), ("new chat", newChat, system.count - 1),
        ] {
            let target = RecordingDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
            let coordinator = makeCoordinator(usePagedCache: false)
            var first = try DFlash2TokenIterator(
                input: chatInput(chat, preFinalUser: history.count), target: target, drafter: makeDrafter(),
                blockSize: nil, parameters: parameters(), cacheCoordinator: coordinator)
            first.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())
            let rows = try XCTUnwrap(coordinator.diskCache).quotaEntries()
            XCTAssertEqual(rows.filter(\.isStableRoot).map(\.tokenCount), [system.count - 1], name)

            target.resetRecording()
            _ = try DFlash2TokenIterator(
                input: input(next), target: target, drafter: makeDrafter(), blockSize: nil,
                parameters: parameters(), cacheCoordinator: coordinator)
            XCTAssertEqual(target.forwarded, Array(next.dropFirst(restored)), name)
            XCTAssertEqual(target.recurrentSum, Float(next.reduce(0, +)), name)
        }
    }

    // MARK: The same for prompts with images

    /// `system`, an image and an earlier turn, then a last message with another image.
    private var imageHistory: [Int] { system + [99, 99, 21, 22] }

    private func imageChat(_ last: [Int]) -> [Int] { imageHistory + last + genPromptSuffix }

    private func imageInput(_ ids: [Int]) -> LMInput {
        TwoImagePrompt.input(
            ids, stable: system.count, preFinalUser: imageHistory.count, strip: ids.count - genPromptSuffix.count)
    }

    private func imageTarget() -> RecordingMediaDFlash2Target {
        let target = RecordingMediaDFlash2Target(hidden: hiddenSize, vocab: vocabSize)
        target.separateImages = true
        return target
    }

    func testImagePromptIsCutWhereTokenIteratorCutsIt() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let ids = imageChat([31, 99, 99, 32])
        let strip = ids.count - genPromptSuffix.count
        for (name, separateImages, stores, cuts) in [
            ("an image per piece", true, true, [system.count - 1, imageHistory.count, strip]),
            ("one payload: no cut between the images", false, true, [system.count - 1, strip]),
            ("no prompt cache", true, false, [system.count - 1, system.count]),
        ] {
            func run(_ start: (RecordingMediaDFlash2Target, GenerateParameters, CacheCoordinator?) throws -> Void)
                throws -> [Int]
            {
                let target = imageTarget()
                target.separateImages = separateImages
                var settings = parameters()
                settings.prefillStepSize = 512
                try start(target, settings, stores ? makeCoordinator(usePagedCache: false) : nil)
                XCTAssertEqual(Array(target.forwarded.prefix(ids.count)), ids, name)
                var ends: [Int] = []
                for count in target.forwardedCounts where (ends.last ?? 0) < ids.count {
                    ends.append((ends.last ?? 0) + count)
                }
                return Array(ends.dropLast())
            }
            let plain = try run { target, settings, coordinator in
                _ = try TokenIterator(
                    input: imageInput(ids), model: target, parameters: settings, cacheCoordinator: coordinator)
            }
            XCTAssertEqual(plain, cuts, "\(name): TokenIterator")
            let drafted = try run { target, settings, coordinator in
                let iterator = try DFlash2TokenIterator(
                    input: imageInput(ids), target: target, drafter: makeDrafter(), blockSize: nil,
                    parameters: settings, cacheCoordinator: coordinator)
                XCTAssertEqual(iterator.retainedCheckpointTokenCounts, [], "\(name): copies kept through decode")
            }
            XCTAssertEqual(drafted, cuts, "\(name): DFlash2")
        }
    }

    /// An edited last message keeps the history and its image; a new chat keeps the system prompt.
    func testStatesAtTheCutsOfAnImagePromptAreRestored() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let edited = imageChat([31, 99, 99, 41, 42])
        let newChat = system + [51, 52, 53, 54] + genPromptSuffix
        for (name, next, prompt, restored) in [
            ("edited message", edited, imageInput(edited), imageHistory.count),
            ("new chat", newChat, input(newChat), system.count - 1),
        ] {
            let target = imageTarget()
            let coordinator = makeCoordinator(usePagedCache: false)
            var first = try DFlash2TokenIterator(
                input: imageInput(imageChat([31, 99, 99, 32])), target: target, drafter: makeDrafter(),
                blockSize: nil, parameters: parameters(), cacheCoordinator: coordinator)
            first.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertTrue(coordinator.waitForPendingDiskWrites())

            target.resetRecording()
            _ = try DFlash2TokenIterator(
                input: prompt, target: target, drafter: makeDrafter(), blockSize: nil,
                parameters: parameters(), cacheCoordinator: coordinator)
            XCTAssertEqual(target.forwarded, Array(next.dropFirst(restored)), name)
            XCTAssertEqual(target.recurrentSum, Float(next.reduce(0, +)), name)
        }
    }
}
