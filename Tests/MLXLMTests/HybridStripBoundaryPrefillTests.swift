// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
@testable import MLXLMCommon
import MLXNN
import XCTest

/// Records every token it is asked to forward, so a test can tell the
/// difference between prefilling a prompt once and prefilling it twice.
private class RecordingHybridModel: Module, LanguageModel, @unchecked Sendable {
    private(set) var forwarded: [Int] = []
    private(set) var forwardChunkSizes: [Int] = []
    private(set) var prepareCalls = 0
    private(set) var prepareMediaFlags: [Bool] = []
    private(set) var prepareImages: [[Int]] = []
    private(set) var prepareTokenSegments: [[Int]] = []
    private(set) var prepareMaskSegments: [[Int]] = []

    var vocabularySize: Int { 64 }

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [MambaCache()]
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        prepareCalls += 1
        prepareMediaFlags.append(input.hasMediaContent)
        prepareImages.append(TwoImagePrompt.images(input))
        prepareTokenSegments.append(input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init))
        prepareMaskSegments.append(input.text.mask?.reshaped(-1).asArray(Int32.self).map(Int.init) ?? [])
        let step = max(1, windowSize ?? 512)
        var flatTokens = input.text.tokens.reshaped([-1])
        while flatTokens.size > step {
            _ = callAsFunction(flatTokens[..<step][.newAxis, 0...], cache: cache)
            MLX.eval(cache)
            flatTokens = flatTokens[step...]
        }
        return .tokens(LMInput.Text(tokens: flatTokens))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let ids = inputs.reshaped([-1]).asArray(Int32.self).map(Int.init)
        forwarded.append(contentsOf: ids)
        forwardChunkSizes.append(ids.count)
        if let mamba = cache?.first as? MambaCache {
            let runningSum = (mamba.state.first?.asArray(Float.self).first ?? 0)
                + ids.reduce(Float(0)) { $0 + Float($1) }
            mamba.state = [MLXArray([runningSum, Float(mamba.offset + ids.count)]).reshaped([1, 1, 2])]
            mamba.offset += ids.count
        }
        return MLXArray.zeros([1, max(ids.count, 1), vocabularySize])
    }
}

private final class FinishingHybridModel: RecordingHybridModel, @unchecked Sendable {
    override func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        _ = super.callAsFunction(inputs, cache: cache)
        let last = inputs.reshaped(-1)[-1].item(Int.self)
        let target: Int32 = last == 1 ? 2 : 1
        let vocab = MLXArray(Int32(0)..<Int32(64))
        return broadcast((vocab .== MLXArray(target)).asType(.float32) * 100,
            to: [1, inputs.dim(1), 64])
    }
}

private final class CancelledHybridModel: RecordingHybridModel, @unchecked Sendable {
    override func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        if prepareCalls == 1 { throw CancellationError() }
        return try super.prepare(input, cache: cache, windowSize: windowSize)
    }
}

private final class CanonicalHybridModel: RecordingHybridModel, CanonicalRequiredToolCacheModel,
    @unchecked Sendable {
    var canonicalRequiredToolCacheIdentity: String { "test-owned-cold-schedule" }
    func canonicalRequiredToolChunkSize(parameters: GenerateParameters) -> Int? { 3 }
    func validateCanonicalRequiredToolCache(_ cache: [KVCache], boundary: Int) -> Bool { true }
}

private final class RecordingPromptProcessor: LogitProcessor {
    var prompts: [[Int]] = []
    func prompt(_ prompt: MLXArray) { prompts.append(prompt.reshaped(-1).asArray(Int32.self).map(Int.init)) }
    func process(logits: MLXArray) -> MLXArray { logits }
    func didSample(token: MLXArray) {}
}

/// Same recorder; keys the cache per image, as Qwen3.5 and MuseGlimmer do.
private final class RecordingTwoImageModel: RecordingHybridModel, MediaItemPrefixCacheModel, @unchecked Sendable {
    var statesBeforeFirstMediaTokenAreMediaIndependent: Bool { true }
    var exactPrefixRestoreIsSuffixIndependent: Bool { false }
    func mediaItemSpans(in input: LMInput, tokenIds: [Int]) -> [MediaItemSpan]? { TwoImagePrompt.spans(tokenIds) }
}

/// Same recorder, dense cache topology.
private final class RecordingDenseModel: RecordingHybridModel, @unchecked Sendable {
    override func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [KVCacheSimple()]
    }
}

/// Same recorder with a full-attention layer and a sliding window of 8 tokens (Gemma 4 and similar). Both layers hold the
/// token ids, so that a state stored for the wrong boundary is visible.
private final class RecordingSlidingWindowModel: RecordingHybridModel, @unchecked Sendable {
    override func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [KVCacheSimple(), RotatingKVCache(maxSize: 8, keep: 0, step: 8)]
    }

    override func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let logits = super.callAsFunction(inputs, cache: cache)
        let keys = inputs.asType(.float32).reshaped(1, 1, inputs.size, 1)
        for layer in cache ?? [] { _ = layer.update(keys: keys, values: keys * 2) }
        return logits
    }
}

/// The gen-suffix-stripped boundary is the only prefix a hybrid model's next
/// chat turn can reuse, and hybrid cache state is path-dependent, so it cannot
/// be trimmed out of the finished prompt cache. It used to be reconstructed by
/// replaying the whole stripped prefix through the model after generation —
/// a second full prefill, which ran before the completion event reached the
/// client and held the response stream open for seconds at long context.
///
/// It is now captured from the live prefill as it passes the boundary. These
/// tests pin that: the prompt is forwarded exactly once, and the boundary the
/// store sees is the state a warm pass over the stripped prefix produces.
final class HybridStripBoundaryPrefillTests: XCTestCase {

    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    private func makeCoordinator(hybrid: Bool = true, paged: Bool = true) -> CacheCoordinator {
        let diskDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("hybrid-strip-\(UUID().uuidString)")
        tempDirs.append(diskDir)
        let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
            usePagedCache: paged,
            enableDiskCache: true,
            diskCacheDir: diskDir,
            modelKey: "recording-hybrid|reasoning=off"))
        if hybrid { coordinator.setHybrid(true) }
        return coordinator
    }

    /// `<turn-start> assistant \n` — the generation prompt the next turn replaces.
    private let genPromptSuffix = [201, 202, 203]
    private let userTurn = [11, 12, 13, 14, 15, 16, 17]

    func testDiskOnlyBoundarySpillsBeforeDecodeAndRestoresAfterRestart() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let disk = makeCoordinator(paged: false)
        disk.setGenPromptSuffixTokens(genPromptSuffix)
        let model = RecordingHybridModel()
        let prompt = userTurn + genPromptSuffix
        let parameters = GenerateParameters(maxTokens: 3, temperature: 0, prefillStepSize: 3)
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count))
        var iterator = try TokenIterator(input: input, model: model,
            parameters: parameters, cacheCoordinator: disk)
        XCTAssertTrue(iterator.hybridStripBoundarySpilled)
        XCTAssertNil(iterator.hybridStripSnapshot)
        XCTAssertNil(iterator.promptCacheSnapshot)
        let salt = computeCacheSalt(for: input, parameters: parameters)
        XCTAssertTrue(disk.hasValidatedDiskEntry(tokens: userTurn, mediaSalt: salt))
        let before = model.forwarded
        while iterator.next() != nil {}
        iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(Array(model.forwarded.prefix(before.count)), before)
        let reopened = CacheCoordinator(config: .init(usePagedCache: false, enableDiskCache: true,
            diskCacheDir: tempDirs.last!, modelKey: "recording-hybrid|reasoning=off"))
        let arrays = try XCTUnwrap(reopened.diskCache?.fetch(tokens: userTurn, mediaSalt: salt))
        var restored: [KVCache] = [MambaCache()]
        XCTAssertEqual(restoreFromDiskArrays(arrays, into: &restored), userTurn.count)
        XCTAssertEqual(restored[0].state[0].asArray(Float.self),
            [Float(userTurn.reduce(0, +)), Float(userTurn.count)])
    }

    func testPrefillForwardsEachPromptTokenExactlyOnce() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)

        let prompt = userTurn + genPromptSuffix
        var iterator = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0)),
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 3),
            cacheCoordinator: coordinator)

        let forwardedDuringPrefill = model.forwarded
        XCTAssertEqual(
            forwardedDuringPrefill, prompt,
            "prefill must forward the prompt once, in order, with no replay")

        // The boundary is captured, so storing it must not run the model again.
        let prepareCallsAfterPrefill = model.prepareCalls
        iterator.storeCacheAfterGeneration(
            generatedTokenIds: [], includeGeneratedBoundary: false)

        XCTAssertEqual(
            model.forwarded, forwardedDuringPrefill,
            "storing the stripped boundary must not re-derive it through the model")
        XCTAssertEqual(model.prepareCalls, prepareCallsAfterPrefill)
    }

    func testStableBoundariesBeforeStripAreCapturedWithoutTerminalReplay() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        let prompt = [1, 2, 3, 4, 5] + userTurn + genPromptSuffix
        let input = LMInput(
            tokens: MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0),
            tokenIds: prompt,
            cachePrefixTokenCounts: [5, 9],
            cacheStablePrefixTokenCounts: [5, 9])
        var iterator = try TokenIterator(
            input: input, model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 3),
            cacheCoordinator: coordinator)
        XCTAssertEqual(model.forwarded, prompt)
        let callsBeforeStore = model.prepareCalls
        iterator.storeCacheAfterGeneration(
            generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(model.forwarded, prompt,
            "stable seeds before the later strip must be captured, not replayed after output")
        XCTAssertEqual(model.prepareCalls, callsBeforeStore,
            "terminal cache publication must not prepare the earlier stable prefixes again")
        XCTAssertTrue(coordinator.diskCache!.waitForPendingWrites(timeout: 5))
    }

    func testWarmStableHeadUsesAbsoluteRestoredOffsetWithoutReplay() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        let parameters = GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 3)
        let cold = [1, 2, 3, 4, 5] + userTurn + genPromptSuffix
        var first = try TokenIterator(
            input: LMInput(tokens: MLXArray(cold.map(Int32.init)).expandedDimensions(axis: 0),
                tokenIds: cold, cachePrefixTokenCounts: [5, 12], cacheStablePrefixTokenCounts: [5]),
            model: RecordingHybridModel(), parameters: parameters, cacheCoordinator: coordinator)
        first.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertTrue(coordinator.diskCache!.waitForPendingWrites(timeout: 5))
        let prompt = [1, 2, 3, 4, 5, 21, 22, 23, 24, 25, 26, 27] + genPromptSuffix
        let model = RecordingHybridModel()
        var warm = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0),
                tokenIds: prompt, cachePrefixTokenCounts: [5, 9, 12], cacheStablePrefixTokenCounts: [5, 9]),
            model: model, parameters: parameters, cacheCoordinator: coordinator)
        XCTAssertEqual(model.forwarded, Array(prompt.dropFirst(4)), "warm restore must resume at4")
        XCTAssertNil(warm.stableBoundarySnapshots[4], "already-restored seed must not be duplicated")
        XCTAssertNotNil(warm.stableBoundarySnapshots[8])
        let calls = model.prepareCalls
        warm.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(model.forwarded, Array(prompt.dropFirst(4)))
        XCTAssertEqual(model.prepareCalls, calls)
        XCTAssertTrue(coordinator.diskCache!.waitForPendingWrites(timeout: 5))
    }

    func testStableHeadPreservesTokenMaskSegmentsAndOneProcessorPriming() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        let prompt = [1, 2, 3, 4, 5] + userTurn + genPromptSuffix
        let input = LMInput(text: .init(
                tokens: MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0),
                mask: MLXArray((0..<prompt.count).map(Int32.init)).expandedDimensions(axis: 0),
                tokenIds: prompt),
            cachePrefixTokenCounts: [5, 9, 12], cacheStablePrefixTokenCounts: [5, 9])
        let model = RecordingHybridModel()
        var iterator = try TokenIterator(input: input, model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 3),
            cacheCoordinator: coordinator)
        XCTAssertEqual(model.prepareTokenSegments.flatMap { $0 }, prompt)
        XCTAssertEqual(model.prepareMaskSegments.flatMap { $0 }, Array(0..<prompt.count))
        let spy = RecordingPromptProcessor()
        // Exercise the same internal preparation path with a caller processor,
        // resetting live cache/snapshots so the second pass is cold.
        iterator.cache = model.newCache(parameters: nil)
        iterator.hybridStripSnapshot = nil
        iterator.stableBoundarySnapshots = [:]
        iterator.processor = spy
        try iterator.prepare(input: input, windowSize: 3)
        XCTAssertEqual(spy.prompts, [prompt], "head snapshots must never prime/reset the processor")
    }

    func testStableHeadKeepsOpaqueMediaSpanOnOneSegment() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        let prompt = [1, 99, 3, 4, 5, 99, 12, 13, 14, 15, 16, 17] + genPromptSuffix
        let input = LMInput(text: .init(
                tokens: MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0), tokenIds: prompt),
            image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])), mediaTokenIds: [99],
            cachePrefixTokenCounts: [5, 9, 12], cacheStablePrefixTokenCounts: [5, 9])
        let model = RecordingHybridModel()
        let iterator = try TokenIterator(input: input, model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 3),
            cacheCoordinator: coordinator)
        XCTAssertEqual(model.forwarded, prompt)
        XCTAssertEqual(model.prepareMediaFlags.filter { $0 }.count, 1)
        XCTAssertNil(iterator.stableBoundarySnapshots[4], "cannot split within a media span")
        XCTAssertNotNil(iterator.stableBoundarySnapshots[8], "later complete-media boundary remains eligible")
    }

    func testStableHeadPropagatesCancellationWithoutPublishingPartialSeeds() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        let prompt = [1, 2, 3, 4, 5] + userTurn + genPromptSuffix
        let model = CancelledHybridModel()
        XCTAssertThrowsError(try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0),
                tokenIds: prompt, cachePrefixTokenCounts: [5, 9, 12], cacheStablePrefixTokenCounts: [5, 9]),
            model: model, parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 3),
            cacheCoordinator: coordinator)) { error in
                XCTAssertTrue(error is CancellationError)
            }
        XCTAssertEqual(coordinator.snapshotStats().diskStats?.stores, 0)
    }

    func testCanonicalRequiredToolModelKeepsItsOriginalHeadSchedule() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let coordinator = makeCoordinator()
        let prompt = [1, 2, 3, 4, 5] + userTurn + genPromptSuffix
        let tools: [ToolSpec] = [["type": "function", "function": ["name": "calculate"] as [String: any Sendable]]]
        let scope = try XCTUnwrap(CanonicalRequiredToolContext(
            additionalContext: ["tool_choice": "required"], tools: tools))
        let model = CanonicalHybridModel()
        _ = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0),
                tokenIds: prompt, cachePrefixTokenCounts: [5, 9, 12], cacheStablePrefixTokenCounts: [5, 9],
                cacheRestorePolicy: .freshRequiredToolSelection,
                toolSchemas: tools, canonicalRequiredToolContext: scope),
            model: model, parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 3),
            cacheCoordinator: coordinator)
        XCTAssertEqual(model.prepareTokenSegments, [Array(prompt[..<12]), Array(prompt[12...])],
            "typed canonical contract must keep the cold head layout unchanged")
    }

    func testUnforwardedAnswerPublishesOnlyCanonicalStrippedBoundary() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)

        let prompt = userTurn + genPromptSuffix
        let input = LMInput(
            tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0))
        let parameters = GenerateParameters(maxTokens: 1, temperature: 0)
        let mediaSalt = computeCacheSalt(for: input, parameters: parameters)
        var iterator = try TokenIterator(
            input: input,
            model: model,
            parameters: parameters,
            cacheCoordinator: coordinator)

        iterator.storeCacheAfterGeneration(
            generatedTokenIds: [42], includeGeneratedBoundary: true)

        let stats = coordinator.snapshotStats().diskStats
        XCTAssertEqual(
            stats?.stores, 1,
            "An unforwarded generated token must not create a post-answer snapshot")
        let restored = coordinator.fetch(
            tokens: prompt + [77],
            mediaSalt: mediaSalt,
            skipExactDiskBoundary: true)
        guard case .hit(let matched, let remaining, let detail, _, _, _) = restored else {
            return XCTFail("canonical stripped boundary should be restorable")
        }
        XCTAssertEqual(matched, userTurn.count)
        XCTAssertEqual(remaining, genPromptSuffix + [77])
        XCTAssertEqual(detail, .disk)
    }

    func testTerminalSSMReplayHonorsRequestPrefillStep() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        let prompt = (0..<131).map { $0 % 31 + 1 }
        let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count))
        var iterator = try TokenIterator(input: input, model: model,
            parameters: GenerateParameters(maxTokens: 4, temperature: 0, prefillStepSize: 2),
            cacheCoordinator: coordinator)
        var generated: [Int] = []
        for _ in 0..<3 { generated.append(try XCTUnwrap(iterator.next())) }
        eval(iterator.cache)
        let beforeStore = model.forwardChunkSizes.count
        iterator.storeCacheAfterGeneration(generatedTokenIds: generated, includeGeneratedBoundary: true)
        let replaySizes = Array(model.forwardChunkSizes.dropFirst(beforeStore))
        XCTAssertFalse(replaySizes.isEmpty, "Fixture must exercise terminal replay")
        XCTAssertTrue(replaySizes.allSatisfy { $0 <= 2 }, "Replay ignored request chunk size: \(replaySizes)")
    }

    func testCompletedHybridAnswerResumesWithRecurrentState() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        let prompt = userTurn + genPromptSuffix
        let input = LMInput(tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0))
        let parameters = GenerateParameters(maxTokens: 8, temperature: 0)
        let salt = computeCacheSalt(for: input, parameters: parameters)
        var iterator = try TokenIterator(input: input, model: model,
            parameters: parameters, cacheCoordinator: coordinator)
        // Consume actual predictions, allowing the iterator's forward pipeline
        // to advance the recurrent cache. No synthetic offset repair.
        var generated: [Int] = []
        for _ in 0..<4 { generated.append(try XCTUnwrap(iterator.next())) }
        eval(iterator.cache)
        let offsets = cacheBoundaryLeafOffsets(iterator.cache)
        let boundary = try XCTUnwrap(offsets.max())
        let liveState = try XCTUnwrap((iterator.cache.first as? MambaCache)?.state.first)
            .asArray(Float.self)
        iterator.storeCacheAfterGeneration(generatedTokenIds: generated, includeGeneratedBoundary: true)
        // The recorder predicts zero; the drained token, if forwarded, is also
        // zero. Query with one additional token to require a partial SSD hit.
        let completed = prompt + Array(repeating: 0, count: boundary - prompt.count)
        let nextPrompt = completed + [31]
        let hit = coordinator.fetch(tokens: nextPrompt, mediaSalt: salt, skipExactDiskBoundary: true)
        guard case .hit(let matched, let remaining, let detail, _, _, let arrays) = hit else {
            return XCTFail("completed hybrid answer was not persisted")
        }
        XCTAssertEqual(matched, boundary)
        XCTAssertEqual(remaining, [31])
        XCTAssertEqual(detail, .disk)
        let layers = TQDiskSerializer.deserialize(try XCTUnwrap(arrays))
        guard case .mamba(let recurrent) = layers.first else {
            return XCTFail("SSD restore lost the recurrent companion")
        }
        XCTAssertEqual(recurrent.offset, boundary)
        XCTAssertEqual(recurrent.state0.dtype, .float32)
        XCTAssertEqual(recurrent.state0.asArray(Float.self), liveState,
            "SSD restore must retain the exact recurrent companion")
        let changedHistory = prompt + [9, 0, 0, 0, 31]
        let mismatch = coordinator.fetch(tokens: changedHistory, mediaSalt: salt, skipExactDiskBoundary: true)
        guard case .hit(let fallback, _, _, _, _, _) = mismatch else {
            return XCTFail("canonical fallback must survive a rewritten answer")
        }
        XCTAssertEqual(fallback, userTurn.count)
    }

    func testBatchCompletedHybridAnswerIsStoredWithoutAnswerReplay() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("batch-hybrid-answer-\(UUID().uuidString)")
        tempDirs.append(directory)
        let suffix = genPromptSuffix
        let prompt = userTurn + suffix
        try await MLXMetalTestLock.withLock {
            let model = FinishingHybridModel()
            let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
                usePagedCache: false, enableDiskCache: true, diskCacheDir: directory,
                modelKey: "batch-hybrid-answer"))
            coordinator.setHybrid(true)
            coordinator.setGenPromptSuffixTokens(suffix)
            let processor = TestInputProcessor()
            var configuration = processor.configuration
            configuration.eosTokenIds = [2]
            let context = ModelContext(configuration: configuration, model: model,
                processor: processor, tokenizer: processor.tokenizer)
            let engine = BatchEngine(context: context, maxBatchSize: 1, cacheCoordinator: coordinator)
            let input = LMInput(tokens: MLXArray(prompt.map(Int32.init)))
            let parameters = GenerateParameters(maxTokens: 8, temperature: 0)
            let salt = computeCacheSalt(for: input, parameters: parameters)
            let (_, stream) = await engine.submit(input: input, parameters: parameters)
            var emitted: [Int] = []
            var completion: GenerateCompletionInfo?
            for await event in stream {
                if case .token(let token) = event { emitted.append(token) }
                if case .info(let info) = event { completion = info }
            }
            await engine.shutdown()
            XCTAssertEqual(emitted, [1])
            XCTAssertEqual(completion?.stopReason, .stop)
            XCTAssertNil(completion?.generationFailure)
            // The end-of-reply token was fed back, so the state after the answer includes it.
            let key = prompt + emitted + [2]
            let arrays = try XCTUnwrap(coordinator.diskCache?.fetch(tokens: key,
                mediaSalt: salt))
            var restored = model.newCache(parameters: parameters)
            XCTAssertEqual(restoreFromDiskArrays(arrays, into: &restored), key.count)
            let expected = Float(key.reduce(0, +))
            XCTAssertEqual(restored[0].state[0].asArray(Float.self), [expected, Float(key.count)])
            XCTAssertEqual(model.forwarded, key, "Storing the prompt and the answer must not replay either")
        }
    }

    /// Continuous batching must not change where a hybrid prompt's prefill is cut. Recurrent
    /// state is path-dependent, so another cut is another computation: the batch scheduler
    /// paused one token short of the strip boundary ([0, s-1) | s-1 | [s, L)) where the solo
    /// iterator and native MTP cut once ([0, s) | [s, L)), and on Qwen3.8 Flash-Next greedy
    /// plain decoding then differed from the solo path in 6 of 10 speed-probe prompts, so native
    /// MTP (always solo) and plain decoding parted under the app's defaults.
    func testContinuousBatchingCutsAHybridPromptWhereTheSoloPathDoes() async throws {
        let prompt = userTurn + genPromptSuffix
        // A window wider than the prompt (the app's case) and one that chunks the head.
        for step in [512, 4] {
            let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: step)
                .schedule
            let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: step)
                .schedule
            XCTAssertEqual(batched, solo,
                "window \(step): the batch scheduler must cut the prompt where the solo path does")
        }
    }

    /// The same with a stable system prefix, the app's usual prompt: the solo path also cuts at
    /// the seed its store keeps for that prefix, so continuous batching must cut there too.
    func testContinuousBatchingCutsAtTheStableSeedWhereTheSoloPathDoes() async throws {
        let system = [1, 2, 3, 4, 5]
        let prompt = system + userTurn + genPromptSuffix
        let history = system.count + userTurn.count
        for step in [512, 4] {
            let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: step,
                prefixCounts: [system.count, history], stableCounts: [system.count])
            let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: step,
                prefixCounts: [system.count, history], stableCounts: [system.count])
            XCTAssertEqual(batched.schedule, solo.schedule,
                "window \(step): the batch scheduler must cut at the seed where the solo path does")
            // The state at each cut is captured as prefill crosses it, so storing the seed and the
            // stripped prefix replays nothing (the prompt's tokens differ from the decoded one).
            XCTAssertEqual(batched.forwarded.filter(prompt.contains).count, prompt.count,
                "window \(step): each prompt token is forwarded once; the store must not replay")
        }
    }

    /// A chat with an earlier turn: the solo path also cuts before the last user message and stores that
    /// boundary, so an edited message keeps the history before it. Continuous batching must do both.
    func testContinuousBatchingCutsBeforeTheLastUserMessageWhereTheSoloPathDoes() async throws {
        let system = [1, 2, 3, 4, 5]
        let history = system + [21, 22, 23, 24]
        let prompt = history + userTurn + genPromptSuffix
        let strip = history.count + userTurn.count
        for step in [512, 4] {
            let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: step,
                prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: history.count)
            if step == 512 {
                XCTAssertEqual(solo.cuts, [system.count - 1, history.count, strip], "the solo path's cuts")
            }
            XCTAssertTrue(solo.stored.contains(history.count), "the solo path stores the history")
            let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: step,
                prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: history.count)
            XCTAssertEqual(batched.schedule, solo.schedule, "window \(step): pieces")
            XCTAssertEqual(batched.stored, solo.stored, "window \(step): boundaries stored")
            XCTAssertEqual(batched.forwarded.filter(prompt.contains).count, prompt.count,
                "window \(step): each prompt token is forwarded once; the store must not replay")
        }
    }

    /// The companion cache may hold as few as two recurrent states, or one (Osaurus sizes it by memory mode; two is
    /// its default), and prefill also puts the whole prompt's state there. The states captured at the cuts must reach
    /// the store all the same: otherwise the system prompt is replayed after the answer and the history is not stored.
    func testContinuousBatchingStoresItsCutsWithASmallCompanionCache() async throws {
        let system = [1, 2, 3, 4, 5]
        let history = system + [21, 22, 23, 24]
        for (head, preFinal) in [(system, nil), (history, history.count)] as [([Int], Int?)] {
            let prompt = head + userTurn + genPromptSuffix
            let strip = head.count + userTurn.count
            for limit in [2, 1] {
                let chat = "\(preFinal == nil ? "first turn" : "later turn"), room for \(limit)"
                let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: 512,
                    prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: preFinal,
                    companionLimit: limit)
                XCTAssertTrue(solo.stored.isSuperset(of: [system.count - 1, strip] + [preFinal].compactMap { $0 }),
                    "\(chat): the solo path stores each cut")
                let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: 512,
                    prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: preFinal,
                    companionLimit: limit)
                XCTAssertEqual(batched.stored, solo.stored, "\(chat): boundaries stored")
                XCTAssertEqual(batched.forwarded.filter(prompt.contains).count, prompt.count,
                    "\(chat): each prompt token is forwarded once; the store must not replay")
            }
        }
    }

    /// Without any cache the solo path still cuts at each stable boundary and the token before
    /// it (the final-suffix partition native MTP mirrors), so continuous batching alone must not
    /// drop those cuts.
    func testContinuousBatchingWithoutACacheCutsAStablePrefixWhereTheSoloPathDoes() async throws {
        let system = [1, 2, 3, 4, 5]
        let prompt = system + userTurn + genPromptSuffix
        let history = system.count + userTurn.count
        for step in [512, 4] {
            let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: step,
                prefixCounts: [system.count, history], stableCounts: [system.count], cached: false)
                .schedule
            let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: step,
                prefixCounts: [system.count, history], stableCounts: [system.count], cached: false)
                .schedule
            XCTAssertEqual(batched, solo,
                "window \(step): with no cache the scheduler must cut where the solo path does")
        }
    }

    /// An image after the system prompt: the solo path cuts at the stable seed and at the strip boundary, with the
    /// image's payload on the piece that holds its placeholders. The batch scheduler prefilled a media prompt in one
    /// piece and rebuilt both boundaries after the answer by replaying the prompt (3.4-5.6 s per image request on
    /// Qwen3.8 Flash-Next in Osaurus), and native MTP, which cuts like the solo path, then differed from it.
    func testContinuousBatchingCutsAMediaPromptWhereTheSoloPathDoes() async throws {
        let system = [1, 2, 3, 4, 5]
        let prompt = system + [99, 99] + userTurn + genPromptSuffix
        let history = prompt.count - genPromptSuffix.count
        for step in [512, 4] {
            let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: step,
                prefixCounts: [system.count, history], stableCounts: [system.count], media: [99])
            let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: step,
                prefixCounts: [system.count, history], stableCounts: [system.count], media: [99])
            XCTAssertEqual(solo.cuts, [system.count - 1, history], "window \(step): the solo path's cuts")
            XCTAssertEqual(solo.mediaFlags, [false, true, false], "window \(step): the solo path's payload")
            XCTAssertEqual(batched.schedule, solo.schedule,
                "window \(step): the batch scheduler must cut a media prompt where the solo path does")
            XCTAssertEqual(batched.mediaFlags, solo.mediaFlags,
                "window \(step): the payload rides on the same piece")
            // The strip boundary is rebuilt from the state captured at its cut, so it is not replayed. The seed
            // before the image still is: a trim of the post-image prompt snapshot would carry the image's media
            // positions (Qwen4Exp), so the store replays that prefix instead (`keepsMedia`, b4511a3c).
            XCTAssertEqual(batched.forwarded.filter(prompt.contains).count, prompt.count + system.count - 1,
                "window \(step): the prompt once plus the pre-image seed; the strip boundary must not be replayed")
        }
    }

    /// Placeholders on both sides of the stable boundary: the payload cannot be split, so neither path cuts there.
    func testContinuousBatchingSkipsACutThroughMediaAsTheSoloPathDoes() async throws {
        let system = [1, 99, 3, 4, 5]
        let prompt = system + [11, 99, 13, 14, 15, 16, 17] + genPromptSuffix
        let history = prompt.count - genPromptSuffix.count
        let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: 512,
            prefixCounts: [system.count, history], stableCounts: [system.count], media: [99])
        let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: 512,
            prefixCounts: [system.count, history], stableCounts: [system.count], media: [99])
        XCTAssertEqual(solo.cuts, [history], "the solo path cuts only at the strip boundary")
        XCTAssertEqual(solo.mediaFlags, [true, false])
        XCTAssertEqual(batched.cuts, solo.cuts)
        XCTAssertEqual(batched.mediaFlags, solo.mediaFlags)
    }

    /// An image in an earlier turn and another in the last message: the solo path also cuts between them, before the
    /// last user message, and each image goes with its own piece.
    func testContinuousBatchingCutsBetweenTwoImagesWhereTheSoloPathDoes() async throws {
        let system = [1, 2, 3, 4, 5]
        let history = system + [99, 99, 21, 22]
        let prompt = history + [31, 99, 99, 32] + genPromptSuffix
        let strip = prompt.count - genPromptSuffix.count
        for step in [512, 4] {
            let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: step,
                prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: history.count,
                twoImages: true)
            let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: step,
                prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: history.count,
                twoImages: true)
            XCTAssertEqual(solo.cuts, [system.count - 1, history.count, strip], "window \(step): the solo path's cuts")
            XCTAssertEqual(solo.images, [[], [1], [2], []], "window \(step): the solo path's images")
            XCTAssertEqual(batched.schedule, solo.schedule, "window \(step): the batch scheduler's pieces")
            XCTAssertEqual(batched.cuts, solo.cuts, "window \(step): the batch scheduler's cuts")
            XCTAssertEqual(batched.images, solo.images, "window \(step): the batch scheduler's images")
            // The state between the images is what an edited last message resumes from.
            XCTAssertTrue(solo.stored.contains(history.count), "window \(step): solo stored \(solo.stored.sorted())")
            XCTAssertTrue(batched.stored.contains(history.count), "window \(step): batched stored \(batched.stored.sorted())")
        }
    }

    /// With another slot decoding, the scheduler prefills a long prompt one window per step so that
    /// slot keeps streaming. A cut inside the first window (a short system prompt's seed) must not
    /// turn that off: the step ends its chunk on the cut instead.
    func testInterleavedPrefillStillYieldsWhenACutLiesInsideTheFirstWindow() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("hybrid-batch-interleave-\(UUID().uuidString)")
        tempDirs.append(directory)
        let suffix = genPromptSuffix
        let system = [1, 2, 3, 4, 5]
        let prompt = system + userTurn + genPromptSuffix
        let history = system.count + userTurn.count
        let (chunkedEvents, forwarded) = try await MLXMetalTestLock.withLock {
            () async -> (Int, [Int]) in
            let model = RecordingHybridModel()
            let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
                usePagedCache: false, enableDiskCache: true, diskCacheDir: directory,
                modelKey: "hybrid-batch-interleave"))
            coordinator.setHybrid(true)
            coordinator.setGenPromptSuffixTokens(suffix)
            let processor = TestInputProcessor()
            let context = ModelContext(configuration: processor.configuration, model: model,
                processor: processor, tokenizer: processor.tokenizer)
            let engine = BatchEngine(
                context: context, maxBatchSize: 2, cacheCoordinator: coordinator)
            let (_, decoding) = await engine.submit(
                input: LMInput(tokens: MLXArray([Int32(21), 22, 23])),
                parameters: GenerateParameters(maxTokens: 24, temperature: 0))
            var prefilling: Task<Int, Never>?
            for await event in decoding {
                guard case .token = event, prefilling == nil else { continue }
                let input = LMInput(
                    tokens: MLXArray(prompt.map(Int32.init)), tokenIds: prompt,
                    cachePrefixTokenCounts: [system.count, history],
                    cacheStablePrefixTokenCounts: [system.count])
                let (_, stream) = await engine.submit(
                    input: input,
                    parameters: GenerateParameters(
                        maxTokens: 1, temperature: 0, prefillStepSize: 4))
                prefilling = Task {
                    var chunked = 0
                    for await event in stream {
                        if case .prefillProgress(let progress) = event,
                            progress.detail == "chunked"
                        {
                            chunked += 1
                        }
                    }
                    return chunked
                }
            }
            let chunked = await prefilling?.value ?? 0
            await engine.shutdown()
            return (chunked, model.forwarded)
        }
        XCTAssertGreaterThanOrEqual(chunkedEvents, 2,
            "the second prompt (seed 4, window 4) must still advance a chunk per scheduler step")
        // The prompt's tokens are distinct from the other slot's and from the decoded token, so a
        // replay of any prefix shows up as a repeat: the chunk that ends on a cut must capture it.
        XCTAssertEqual(forwarded.filter(prompt.contains).count, prompt.count,
            "each prompt token is forwarded once; the store must not replay a prefix")
    }

    /// A sliding window that has wrapped can't be trimmed back to an earlier boundary. The batch scheduler cut such a
    /// prompt only before its last token and rebuilt the boundary before the reply marker from token 0 after every
    /// answer: in Osaurus, 6113 to 6501 tokens on each turn of a Gemma 4 chat. It must cut where the solo path cuts and
    /// store the states it has there.
    func testContinuousBatchingCutsASlidingWindowPromptWhereTheSoloPathDoes() async throws {
        let system = [1, 2, 3, 4, 5]
        let history = system + [21, 22, 23, 24]
        for (head, preFinal) in [(system, nil), (history, history.count)] as [([Int], Int?)] {
            let prompt = head + userTurn + genPromptSuffix
            let strip = head.count + userTurn.count
            for step in [512, 4] {
                let chat = "\(preFinal == nil ? "first turn" : "later turn"), window \(step)"
                let solo = try await prefillSchedule(prompt: prompt, maxBatchSize: 1, step: step,
                    prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: preFinal,
                    slidingWindow: true)
                let batched = try await prefillSchedule(prompt: prompt, maxBatchSize: 2, step: step,
                    prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: preFinal,
                    slidingWindow: true)
                XCTAssertTrue(solo.stored.isSuperset(of: [system.count - 1, strip]), "\(chat): the solo path's stores")
                XCTAssertEqual(solo.forwarded.filter(prompt.contains).count, prompt.count, "\(chat): the solo path")
                XCTAssertEqual(batched.cuts, solo.cuts, "\(chat): cuts")
                XCTAssertEqual(batched.schedule, solo.schedule, "\(chat): chunks")
                XCTAssertEqual(batched.stored, solo.stored, "\(chat): boundaries stored")
                XCTAssertEqual(batched.forwarded.filter(prompt.contains).count, prompt.count,
                    "\(chat): each prompt token is forwarded once; the store must not replay")
            }
        }
    }

    /// The next turn starts from the stored state, so its cuts are offsets into the rest of the prompt.
    func testContinuousBatchingDoesNotReplayASlidingWindowChatOnItsNextTurn() async throws {
        let system = [1, 2, 3, 4, 5]
        let first = system + userTurn + genPromptSuffix
        let history = system + userTurn + [31, 32, 33]
        let prompt = history + [41, 42, 43, 44, 45] + genPromptSuffix
        let strip = prompt.count - genPromptSuffix.count
        for batch in [1, 2] {
            let run = try await prefillSchedule(prompt: prompt, maxBatchSize: batch, step: 512,
                prefixCounts: [system.count, strip], stableCounts: [system.count], preFinalUser: history.count,
                slidingWindow: true, earlier: (first, [system.count, system.count + userTurn.count]))
            XCTAssertEqual(run.forwarded.filter(prompt.contains), Array(prompt.dropFirst(system.count + userTurn.count)),
                "\(batch) sequence(s): only the tokens after the restored history, each once")
            XCTAssertTrue(run.stored.isSuperset(of: [history.count, strip]), "\(batch) sequence(s): \(run.stored)")
        }
    }

    /// The chunk sizes `BatchEngine.generate` forwards to cover `prompt` on a fresh hybrid disk
    /// coordinator (or none): the solo fast path at `maxBatchSize` 1, the batch scheduler above
    /// it (the app's continuous batching).
    /// `media`: placeholder token ids; the prompt then carries an image. `cuts` are the prompt offsets at which
    /// one `prepare` call ends and the next begins, and `mediaFlags` says which call carried the payload.
    /// `slidingWindow`: a full-attention and a sliding-window layer instead of a recurrent one. `earlier`: a prompt with
    /// its boundaries that the same engine serves first; the result covers only `prompt`.
    private func prefillSchedule(
        prompt: [Int], maxBatchSize: Int, step: Int,
        prefixCounts: [Int] = [], stableCounts: [Int] = [], preFinalUser: Int? = nil, cached: Bool = true,
        companionLimit: Int = 50, media: [Int]? = nil, twoImages: Bool = false, slidingWindow: Bool = false,
        earlier: (prompt: [Int], prefixCounts: [Int])? = nil
    ) async throws -> (
        schedule: [Int], forwarded: [Int], cuts: [Int], mediaFlags: [Bool], images: [[Int]], stored: Set<Int>
    ) {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("hybrid-batch-cut-\(UUID().uuidString)")
        tempDirs.append(directory)
        let suffix = genPromptSuffix
        return try await MLXMetalTestLock.withLock {
            let model: RecordingHybridModel = twoImages
                ? RecordingTwoImageModel()
                : slidingWindow ? RecordingSlidingWindowModel() : RecordingHybridModel()
            let coordinator: CacheCoordinator? =
                cached
                ? CacheCoordinator(config: CacheCoordinatorConfig(
                    usePagedCache: false, enableDiskCache: true, diskCacheDir: directory,
                    ssmMaxEntries: companionLimit, modelKey: "hybrid-batch-cut"))
                : nil
            coordinator?.setHybrid(!slidingWindow)
            coordinator?.setGenPromptSuffixTokens(suffix)
            let processor = TestInputProcessor()
            let context = ModelContext(configuration: processor.configuration, model: model,
                processor: processor, tokenizer: processor.tokenizer)
            let engine = BatchEngine(
                context: context, maxBatchSize: maxBatchSize, cacheCoordinator: coordinator)
            let parameters = GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: step)
            if let earlier {
                let stream = await engine.generate(input: LMInput(
                    tokens: MLXArray(earlier.prompt.map(Int32.init)), tokenIds: earlier.prompt,
                    cachePrefixTokenCounts: earlier.prefixCounts, cacheStablePrefixTokenCounts: stableCounts),
                    parameters: parameters)
                for await _ in stream {}
                _ = coordinator?.waitForPendingDiskWrites()
            }
            let (served, chunksBefore, callsBefore) =
                (model.forwarded.count, model.forwardChunkSizes.count, model.prepareTokenSegments.count)
            func makeInput() -> LMInput {
                twoImages
                    ? TwoImagePrompt.input(prompt, stable: stableCounts[0], preFinalUser: preFinalUser, strip: prefixCounts[1])
                    : media.map { placeholders in
                    LMInput(
                        text: .init(tokens: MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0),
                            tokenIds: prompt),
                        image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])), mediaTokenIds: placeholders,
                        cachePrefixTokenCounts: prefixCounts, cacheStablePrefixTokenCounts: stableCounts)
                } ?? LMInput(
                    tokens: MLXArray(prompt.map(Int32.init)), tokenIds: prompt,
                    cachePrefixTokenCounts: prefixCounts, cacheStablePrefixTokenCounts: stableCounts,
                    cachePreFinalUserBoundary: preFinalUser)
            }
            let input = makeInput()
            let salt = computeCacheSalt(for: input, parameters: parameters)
            let stream = await engine.generate(
                input: input, parameters: parameters)
            for await _ in stream {}
            await engine.shutdown()
            _ = coordinator?.waitForPendingDiskWrites()
            let salts = CacheBoundarySaltPlan.make(
                requestSalt: salt, input: makeInput(), lookupTokenIds: prompt, model: model, parameters: parameters)
            let stored = Set((1..<prompt.count).filter {
                coordinator?.hasDurableDiskEntry(
                    tokens: Array(prompt.prefix($0)), mediaSalt: salts.salt(forBoundary: $0)) ?? false
            })
            // The chunks that cover the prompt; decode steps and store-time work follow them.
            var total = 0
            let schedule = Array(model.forwardChunkSizes.dropFirst(chunksBefore).prefix { size in
                defer { total += size }
                return total < prompt.count
            })
            // The prepare calls that cover the prompt (a store-time replay would add more).
            var covered = 0
            let segments = Array(model.prepareTokenSegments.dropFirst(callsBefore).prefix { segment in
                defer { covered += segment.count }
                return covered < prompt.count
            })
            let cuts = Array(segments.dropLast().reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1.count) })
            return (schedule, Array(model.forwarded.dropFirst(served)), cuts,
                Array(model.prepareMediaFlags.dropFirst(callsBefore).prefix(segments.count)),
                Array(model.prepareImages.dropFirst(callsBefore).prefix(segments.count)), stored)
        }
    }

    func testHybridStableBoundaryPublishesWarmupSafeSeed() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)

        let stable = [1, 2, 3, 4, 5]
        let prompt = stable + userTurn + genPromptSuffix
        let input = LMInput(
            tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0),
            tokenIds: prompt,
            cachePrefixTokenCounts: [stable.count],
            cacheStablePrefixTokenCounts: [stable.count])
        let parameters = GenerateParameters(maxTokens: 1, temperature: 0)
        let mediaSalt = computeCacheSalt(for: input, parameters: parameters)
        var iterator = try TokenIterator(
            input: input,
            model: model,
            parameters: parameters,
            cacheCoordinator: coordinator)

        iterator.storeCacheAfterGeneration(
            generatedTokenIds: [42], includeGeneratedBoundary: true)

        let restored = coordinator.fetch(
            tokens: stable,
            mediaSalt: mediaSalt,
            skipExactDiskBoundary: true,
            preferredDiskBoundaries: [stable.count])
        guard case .hit(let matched, let remaining, let detail, _, _, _) = restored else {
            return XCTFail("first new-chat warmup should restore the stable N-1 seed")
        }
        XCTAssertEqual(matched, stable.count - 1)
        XCTAssertEqual(remaining, [stable.last!])
        XCTAssertEqual(detail, .disk)
    }

    func testPrefillSplitsAtTheTurnStartToken() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)

        let prompt = userTurn + genPromptSuffix
        _ = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0)),
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512),
            cacheCoordinator: coordinator)

        // Head (stripped prefix) and tail (generation prompt) are prepared
        // separately, so a window large enough to swallow the whole prompt in one
        // go still yields two `prepare` calls.
        XCTAssertEqual(model.prepareCalls, 2)
        XCTAssertEqual(model.forwarded, prompt)
    }

    func testDenseModelPromptIsNotSplit() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        // A plain KV cache carries no path-dependent state, so the coordinator
        // stays dense and the boundary never applies.
        let model = RecordingDenseModel()
        let coordinator = makeCoordinator(hybrid: false)
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)

        let prompt = userTurn + genPromptSuffix
        _ = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0)),
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512),
            cacheCoordinator: coordinator)

        XCTAssertEqual(
            model.prepareCalls, 1,
            "dense models reuse via the post-answer boundary and must not pay for a split")
        XCTAssertEqual(model.forwarded, prompt)
    }

    func testMediaBeforeBoundaryStaysOnHeadAndStillSplits() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)

        let imageToken = 99
        let prompt = [imageToken] + userTurn + genPromptSuffix
        let input = LMInput(
            text: .init(
                tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0),
                tokenIds: prompt),
            image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])),
            mediaTokenIds: [imageToken])

        _ = try TokenIterator(
            input: input,
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512),
            cacheCoordinator: coordinator)

        XCTAssertEqual(model.prepareCalls, 2)
        XCTAssertEqual(model.prepareMediaFlags, [true, false])
        XCTAssertEqual(model.forwarded, prompt)
    }

    func testMediaPlaceholderAfterBoundaryDoesNotSplit() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let model = RecordingHybridModel()
        let coordinator = makeCoordinator()
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)

        let imageToken = 99
        let prompt = userTurn + [genPromptSuffix[0], imageToken]
            + Array(genPromptSuffix.dropFirst())
        let input = LMInput(
            text: .init(
                tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0),
                tokenIds: prompt),
            image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])),
            mediaTokenIds: [imageToken])

        _ = try TokenIterator(
            input: input,
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512),
            cacheCoordinator: coordinator)

        XCTAssertEqual(model.prepareCalls, 1)
        XCTAssertEqual(model.prepareMediaFlags, [true])
        XCTAssertEqual(model.forwarded, prompt)
    }

    func testBoundaryIsNotSoughtWhenNoCacheTierCanHoldIt() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }

        let model = RecordingHybridModel()
        let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
            usePagedCache: false,
            enableDiskCache: false,
            modelKey: "recording-hybrid|reasoning=off"))
        coordinator.setHybrid(true)
        coordinator.setGenPromptSuffixTokens(genPromptSuffix)
        XCTAssertFalse(coordinator.canPersistBoundaries)

        let prompt = userTurn + genPromptSuffix
        _ = try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt.map { Int32($0) }).expandedDimensions(axis: 0)),
            model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512),
            cacheCoordinator: coordinator)

        XCTAssertEqual(model.prepareCalls, 1)
    }
}
