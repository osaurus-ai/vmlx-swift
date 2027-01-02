import Foundation
import MLX
import MLXNN
@testable import MLXLMCommon
import XCTest

/// Target state depends on token order, so an incorrect recurrent restore
/// changes the logits instead of passing through an all-zero-logit fixture.
private final class NativeBoundaryRecordingModel: Module, NativeMTPModel, NativeMTPMediaCapable, @unchecked Sendable {
    var nativeMTPAvailable: Bool { true }
    private(set) var forwarded: [Int] = []
    private(set) var forwardLengths: [Int] = []
    private(set) var prepareMedia: [Bool] = []
    private(set) var prepareImages: [[Int]] = []
    /// Tokens handed to each `prepare` call, in order: the prefill's cut schedule.
    private(set) var prepareTokenCounts: [Int] = []
    private(set) var prepareMaskShapes: [[Int]?] = []
    private(set) var prepareMaskValues: [[Float]?] = []
    /// An attention-only (dense KV) backbone instead of the recurrent one.
    var dense = false
    /// Declares the rows before the first media token media-independent (``PrefixCacheInvariantModel``).
    var mediaIndependentPrefix = false
    /// Keys the cache per image (``MediaItemPrefixCacheModel``).
    var separateImages = false

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [dense ? KVCacheSimple() : MambaCache()] }
    func makeNativeMTPCache() -> [KVCache] { [dense ? KVCacheSimple() : MambaCache()] }

    static func state(after ids: [Int]) -> Int {
        ids.reduce(0) { ($0 * 7 + $1) % 997 }
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        prepareMedia.append(input.hasMediaContent)
        prepareImages.append(TwoImagePrompt.images(input))
        prepareTokenCounts.append(input.text.tokens.size)
        prepareMaskShapes.append(input.text.mask?.shape)
        prepareMaskValues.append(input.text.mask?.reshaped([-1]).asArray(Float.self))
        var tokens = input.text.tokens.reshaped([-1])
        let step = max(1, windowSize ?? 512)
        while tokens.size > step {
            _ = nativeBackboneForward(tokens[..<step].reshaped(1, step), cache: cache)
            MLX.eval(cache)
            tokens = tokens[step...]
            PrefillProgressReporter.reportCompletedUnits(input.text.tokens.size - tokens.size)
        }
        return .tokens(.init(tokens: tokens))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        nativeBackboneForward(inputs, cache: cache).logits
    }

    func nativeBackboneForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
        let ids = inputs.reshaped([-1]).asArray(Int32.self).map(Int.init)
        forwarded += ids
        forwardLengths.append(ids.count)
        let recurrent = cache?.first as? MambaCache
        var value = Int(recurrent?.state.first?.asArray(Float.self).first ?? 0)
        var logits: [Float] = []
        var hidden: [Float] = []
        for token in ids {
            value = (value * 7 + token) % 997
            logits += (0..<32).map { $0 == value % 32 ? Float(10) : Float(-10) }
            hidden += [Float(value), 0, 0, 0]
        }
        if let recurrent {
            recurrent.offset += ids.count
            recurrent.state = [MLXArray([Float(value), Float(recurrent.offset)]).reshaped(1, 1, 2)]
        }
        if let attention = cache?.first as? KVCacheSimple {
            let rows = MLXArray(ids.map(Float.init)).reshaped(1, 1, ids.count, 1)
            _ = attention.update(keys: rows, values: rows)
        }
        return .init(logits: MLXArray(logits).reshaped(1, ids.count, 32),
                     hiddenStates: MLXArray(hidden).reshaped(1, ids.count, 4))
    }

    func nativeMTPForward(hiddenStates: MLXArray, nextTokenIds: MLXArray,
                          cache: [KVCache]?) -> NativeMTPForwardResult {
        // Draft work is deliberately distinct from the backbone recorder.
        let value = Int(hiddenStates.reshaped([-1]).asArray(Float.self).first ?? 0)
        let token = nextTokenIds.reshaped([-1]).item(Int.self)
        let next = (value * 7 + token) % 997
        return .init(
            logits: MLXArray((0..<32).map { $0 == next % 32 ? Float(10) : Float(-10) }).reshaped(1, 1, 32),
            hiddenStates: MLXArray([Float(next), 0, 0, 0]).reshaped(1, 1, 4))
    }
}

extension NativeBoundaryRecordingModel: PrefixCacheInvariantModel {
    var statesBeforeFirstMediaTokenAreMediaIndependent: Bool { mediaIndependentPrefix }
    /// As for a model that does not conform: only a forced tool-selection request reads it.
    var exactPrefixRestoreIsSuffixIndependent: Bool { false }
}

extension NativeBoundaryRecordingModel: MediaItemPrefixCacheModel {
    func mediaItemSpans(in input: LMInput, tokenIds: [Int]) -> [MediaItemSpan]? {
        separateImages ? TwoImagePrompt.spans(tokenIds) : nil
    }
}

final class NativeMTPPrefillBoundaryCaptureTests: XCTestCase {
    private let stable = [1, 2, 3, 4, 5]
    private let user = [11, 12, 13, 14, 15, 16, 17]
    private let suffix = [201, 202, 203]
    private var roots: [URL] = []

    override func tearDown() {
        for root in roots { try? FileManager.default.removeItem(at: root) }
        roots.removeAll()
        super.tearDown()
    }

    private func coordinator(root: URL? = nil, paged: Bool = false) -> CacheCoordinator {
        let directory = root ?? FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        if root == nil { roots.append(directory) }
        let result = CacheCoordinator(config: .init(usePagedCache: paged, enableDiskCache: true,
            diskCacheDir: directory, modelKey: "native-boundary-recorder"))
        result.setHybrid(true)
        result.setGenPromptSuffixTokens(suffix)
        return result
    }

    private func input(_ ids: [Int]) -> LMInput {
        .init(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count), tokenIds: ids,
              cachePrefixTokenCounts: [stable.count, ids.count - suffix.count],
              cacheStablePrefixTokenCounts: [stable.count])
    }

    private func parameters(step: Int = 3) -> GenerateParameters {
        // Four outputs cover initialization plus AR calibration. This suite
        // tests prefill/restore, not verification throughput or acceptance.
        var result = GenerateParameters(maxTokens: 4, temperature: 0, prefillStepSize: step)
        result.draftStrategy = .nativeMTP(depth: 1)
        return result
    }

    private func assertSnapshot(_ cache: [KVCache]?, prefix: [Int], file: StaticString = #filePath, line: UInt = #line) {
        guard let recurrent = cache?.first as? MambaCache else {
            return XCTFail("Missing recurrent boundary snapshot", file: file, line: line)
        }
        XCTAssertEqual(recurrent.offset, prefix.count, file: file, line: line)
        XCTAssertEqual(recurrent.state.first?.asArray(Float.self),
                       [Float(NativeBoundaryRecordingModel.state(after: prefix)), Float(prefix.count)], file: file, line: line)
    }

    private func assertSpilled(_ iterator: NativeMTPTokenIterator, disk: CacheCoordinator,
                               prefix: [Int], input prepared: LMInput,
                               step: Int = 512, file: StaticString = #filePath, line: UInt = #line) throws {
        XCTAssertNil(iterator.promptCacheSnapshot, file: file, line: line)
        XCTAssertNil(iterator.prefillBoundarySnapshots[prefix.count], file: file, line: line)
        XCTAssertEqual(iterator.spilledHybridStripBoundary, prefix.count, file: file, line: line)
        let salt = computeCacheSalt(for: prepared, parameters: parameters(step: step))
        let arrays = try XCTUnwrap(disk.diskCache?.fetch(tokens: prefix, mediaSalt: salt), file: file, line: line)
        var restored: [KVCache] = [MambaCache()]
        XCTAssertEqual(restoreFromDiskArrays(arrays, into: &restored), prefix.count, file: file, line: line)
        assertSnapshot(restored, prefix: prefix, file: file, line: line)
    }

    func testStableSeedAndCanonicalBoundaryAreCapturedInsideThePrefillHeadWithoutReplayAtStore() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        for step in [3, 512] {
            let model = NativeBoundaryRecordingModel()
            let prompt = stable + user + suffix
            let disk = coordinator()
            var iterator = try NativeMTPTokenIterator(input: input(prompt), model: model,
                parameters: parameters(step: step), depth: 1, cacheCoordinator: disk)
            XCTAssertEqual(Array(model.forwarded.prefix(prompt.count)), prompt)
            XCTAssertEqual(model.forwarded.count, prompt.count + 1)
            // Same segmentation as the AR iterator's stable-head capture: the
            // head splits once at the stable N-1 seed (4) and once at the
            // canonical boundary (12). No single-row forward is introduced —
            // N itself (5) is not captured — and every token is still
            // forwarded exactly once, in order.
            XCTAssertEqual(model.forwardLengths, step == 3 ? [3, 1, 3, 3, 2, 3, 1] : [4, 8, 3, 1])
            XCTAssertEqual(Set(iterator.prefillBoundarySnapshots.keys), Set([stable.count - 1]))
            assertSnapshot(iterator.prefillBoundarySnapshots[stable.count - 1], prefix: Array(stable.dropLast()))
            try assertSpilled(iterator, disk: disk, prefix: stable + user, input: input(prompt), step: step)
            let before = model.forwarded.count
            iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            // The terminal store consumes both captured snapshots; nothing is
            // replayed through the model after generation.
            XCTAssertEqual(Array(model.forwarded.dropFirst(before)), [])
            let salt = computeCacheSalt(for: input(prompt), parameters: parameters(step: step))
            XCTAssertTrue(disk.hasDurableDiskEntry(tokens: Array(stable.dropLast()), mediaSalt: salt),
                          "the stable N-1 seed must reach disk from the captured snapshot")
            XCTAssertTrue(disk.hasDurableDiskEntry(tokens: stable + user, mediaSalt: salt),
                          "the canonical boundary must reach disk from the captured snapshot")
            // Exactly one disk store per boundary: the seed from the history
            // loop and the canonical boundary from the stripped store. The
            // history loop must not store the canonical boundary as well.
            XCTAssertEqual(disk.snapshotStats().diskStats?.stores, 2)
            XCTAssertEqual(disk.snapshotStats().diskStats?.storeSkips, 0)
        }
    }

    func testAlreadyDurableStableSeedIsNotCapturedAndNotReplayed() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let prompt = stable + user + suffix
        let disk = coordinator()
        disk.setHybrid(true, requiresRecurrentSSMCompanion: true, requiresSeparateRecurrentPayload: false)
        let salt = computeCacheSalt(for: input(prompt), parameters: parameters(step: 512))
        let seedTokens = Array(stable.dropLast())
        let seedModel = NativeBoundaryRecordingModel()
        let seedCache = seedModel.newCache(parameters: parameters())
        _ = seedModel.nativeBackboneForward(
            MLXArray(seedTokens.map(Int32.init)).reshaped(1, seedTokens.count), cache: seedCache)
        MLX.eval(seedCache)
        disk.storeAfterGeneration(promptTokens: seedTokens, perLayerData: [nil],
            ssmStates: extractSSMStates(from: seedCache), cache: seedCache, mediaSalt: salt, isStableRoot: true)
        XCTAssertTrue(disk.hasDurableDiskEntry(tokens: seedTokens, mediaSalt: salt))

        // The forced-fresh policy keeps the durable seed from being restored,
        // so the cold head still crosses it and the capture decision is the
        // only thing under test.
        let fresh = LMInput(tokens: MLXArray(prompt.map(Int32.init)).reshaped(1, prompt.count),
            tokenIds: prompt, cachePrefixTokenCounts: [stable.count, prompt.count - suffix.count],
            cacheStablePrefixTokenCounts: [stable.count], cacheRestorePolicy: .freshRequiredToolSelection)
        let model = NativeBoundaryRecordingModel()
        var iterator = try NativeMTPTokenIterator(input: fresh, model: model,
            parameters: parameters(step: 512), depth: 1, cacheCoordinator: disk)
        // A durable seed is not worth a retained copy: the head stays one
        // segment up to the canonical boundary, exactly as before.
        XCTAssertEqual(model.forwardLengths, [12, 3, 1])
        XCTAssertNil(iterator.prefillBoundarySnapshots[stable.count - 1])
        try assertSpilled(iterator, disk: disk, prefix: stable + user, input: fresh)
        let before = model.forwarded.count
        iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(Array(model.forwarded.dropFirst(before)), [],
                       "a validated durable seed is skipped by the store loop, never replayed")
    }

    /// The one rule for where a prompt is cut (`TokenIterator.prefillCutBoundaries`), as native MTP and the
    /// batch engine use it.
    func testPrefillCutRule() {
        func cuts(
            _ stable: [Int], history: Int? = nil, restored: Int = 0, strip: Int?, oneShort: Bool = true,
            headSeeds: Bool = true, durable: Set<Int> = []
        ) -> [Int] {
            TokenIterator.prefillCutBoundaries(
                promptTokenCount: 5770, restored: restored, stablePrefixTokenCounts: stable, preFinalUser: history,
                strip: strip, seedsOneShort: oneShort, headSeeds: headSeeds, isDurable: durable.contains)
        }
        // Recurrent topology: the seed is N-1, and 5000's seed is still inside the head that ends at 5000.
        XCTAssertEqual(cuts([1, 5, 2229, 4316, 5000, 5770], strip: 5000), [1, 4, 2228, 4315, 4999, 5000])
        // Durable seeds are left out one by one, and a warm turn restored past the seeds cuts at none of them.
        XCTAssertEqual(cuts([2229, 4316], strip: 5769, durable: [2228]), [4315, 5769])
        XCTAssertEqual(cuts([2229, 4316], restored: 4792, strip: 5769), [5769])
        // Other topologies store the exact boundary N.
        XCTAssertEqual(cuts([2229, 4316], strip: 5769, oneShort: false), [2229, 4316, 5769])
        // The start of the last user message, never one token short.
        XCTAssertEqual(cuts([2229], history: 4800, strip: 5769), [2228, 4800, 5769])
        XCTAssertEqual(cuts([2229], history: 4800, strip: 5769, durable: [4800]), [2228, 5769])
        XCTAssertEqual(cuts([2229], history: 4800, restored: 4800, strip: 5769), [5769])
        XCTAssertEqual(cuts([2229], history: 4800, strip: 5769, headSeeds: false), [5769])
        // Without a captured strip boundary there is no such cut.
        XCTAssertEqual(cuts([2229], history: 4800, strip: nil), [2228, 2229])
    }

    func testLaterStableBoundariesCaptureNMinusOneAndNRegardlessOfValidatedDiskEntry() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        // With no processor canonical prefix, the suffix heuristic marks 6.
        // A later stable boundary at 10 exercises AR's [N-1, N] tail ordering.
        let ids = [1, 2, 3, 4, 5, 6, 201, 7, 8, 9, 10, 11, 12]
        let prepared = LMInput(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count),
            tokenIds: ids, cacheStablePrefixTokenCounts: [10],
            cacheRestorePolicy: .freshRequiredToolSelection)
        for prevalidated in [false, true] {
            let disk = coordinator()
            if prevalidated {
                let seedModel = NativeBoundaryRecordingModel()
                let seedCache = seedModel.newCache(parameters: parameters())
                _ = seedModel.nativeBackboneForward(
                    MLXArray(ids.prefix(9).map(Int32.init)).reshaped(1, 9), cache: seedCache)
                MLX.eval(seedCache)
                let salt = computeCacheSalt(for: prepared, parameters: parameters(step: 512))
                disk.storeAfterGeneration(promptTokens: Array(ids.prefix(9)),
                    perLayerData: [nil], ssmStates: extractSSMStates(from: seedCache), cache: seedCache,
                    mediaSalt: salt, isStableRoot: true)
                XCTAssertTrue(disk.hasValidatedDiskEntry(tokens: Array(ids.prefix(9)), mediaSalt: salt))
            }
            let model = NativeBoundaryRecordingModel()
            let iterator = try NativeMTPTokenIterator(input: prepared, model: model,
                parameters: parameters(step: 512), depth: 1, cacheCoordinator: disk)
            // The forced-fresh policy deliberately prevents a restore from
            // hiding whether validation changes cold-prefill segmentation.
            XCTAssertEqual(model.forwardLengths, [6, 3, 1, 3, 1])
            XCTAssertEqual(Array(model.forwarded.prefix(ids.count)), ids)
            XCTAssertEqual(Set(iterator.prefillBoundarySnapshots.keys), Set([9, 10]))
            try assertSpilled(iterator, disk: disk, prefix: Array(ids.prefix(6)), input: prepared)
            for count in [9, 10] {
                assertSnapshot(iterator.prefillBoundarySnapshots[count], prefix: Array(ids.prefix(count)))
            }
        }
    }

    func testCapturedRecurrentSnapshotsRemainIndependentOfDecode() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let disk = coordinator()
        var iterator = try NativeMTPTokenIterator(input: input(stable + user + suffix),
            model: NativeBoundaryRecordingModel(), parameters: parameters(), depth: 1,
            cacheCoordinator: disk)
        while iterator.next() != nil {}
        assertSnapshot(iterator.prefillBoundarySnapshots[stable.count - 1], prefix: Array(stable.dropLast()))
        try assertSpilled(iterator, disk: disk, prefix: stable + user, input: input(stable + user + suffix))
    }

    func testFreshDiskCoordinatorContinuationMatchesColdStateAndTokens() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let firstCoordinator = coordinator()
        let root = try XCTUnwrap(roots.last)
        let first = stable + user + suffix
        let firstModel = NativeBoundaryRecordingModel()
        var initial = try NativeMTPTokenIterator(input: input(first), model: firstModel,
            parameters: parameters(), depth: 1, cacheCoordinator: firstCoordinator)
        initial.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        let restoredCoordinator = coordinator(root: root)
        let next = stable + user + [23, 24, 25] + suffix
        let salt = computeCacheSalt(for: input(next), parameters: parameters())
        guard case .hit(let matched, _, let detail, _, _, _) = restoredCoordinator.fetch(
            tokens: next, mediaSalt: salt, skipExactDiskBoundary: true)
        else { return XCTFail("Fresh coordinator must restore the persisted stripped boundary") }
        XCTAssertEqual(detail, .disk)
        XCTAssertEqual(matched, stable.count + user.count)
        let warmModel = NativeBoundaryRecordingModel()
        let progressRows = ProgressRows()
        var warm = try NativeMTPTokenIterator(input: input(next), model: warmModel,
            parameters: parameters(), depth: 1, cacheCoordinator: restoredCoordinator,
            prefillProgressHandler: { progressRows.append($0) })
        let progress = progressRows.snapshot
        XCTAssertEqual(progress.first { $0.stage == .cacheRestore }?.completedUnitCount, matched)
        let prefill = progress.filter { $0.stage == .prefill }
        XCTAssertEqual(prefill.first?.completedUnitCount, matched)
        XCTAssertEqual(prefill.last?.completedUnitCount, next.count)
        XCTAssertEqual(prefill.map(\.completedUnitCount), prefill.map(\.completedUnitCount).sorted())
        var cold = try NativeMTPTokenIterator(input: input(next), model: NativeBoundaryRecordingModel(),
            parameters: parameters(), depth: 1)
        XCTAssertEqual(Array(warmModel.forwarded.prefix(next.count - matched)), Array(next.dropFirst(matched)))
        XCTAssertEqual(warmModel.forwarded.count, next.count - matched + 1)
        var warmIDs: [Int] = []; var coldIDs: [Int] = []
        while let token = warm.next() { warmIDs.append(token) }
        while let token = cold.next() { coldIDs.append(token) }
        XCTAssertEqual(warmIDs, coldIDs)
        XCTAssertEqual(warmIDs.count, 4)
        XCTAssertEqual(warm.cache[0].offset, cold.cache[0].offset)
        XCTAssertEqual(warm.cache[0].state[0].asArray(Float.self), cold.cache[0].state[0].asArray(Float.self))
    }

    func testReloadValidatesExactStableCheckpointWithoutBackboneReplay() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        for scenario in 0..<3 {
            let rejected = scenario != 0
            let writer = coordinator()
            writer.setHybrid(true, requiresRecurrentSSMCompanion: true,
                requiresSeparateRecurrentPayload: false)
            let root = try XCTUnwrap(roots.last)
            var first = try NativeMTPTokenIterator(input: input(stable + user + suffix),
                model: NativeBoundaryRecordingModel(), parameters: parameters(), depth: 1,
                cacheCoordinator: writer)
            first.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)

            let reader = coordinator(root: root)
            reader.setHybrid(true, requiresRecurrentSSMCompanion: true,
                requiresSeparateRecurrentPayload: false)
            let next = stable + user + [23, 24, 25] + suffix
            let salt = computeCacheSalt(for: input(next), parameters: parameters())
            let stableTokens = Array(stable.dropLast())
            XCTAssertFalse(reader.hasValidatedDiskEntry(tokens: stableTokens, mediaSalt: salt))
            let model = NativeBoundaryRecordingModel()
            let priorRecency = try XCTUnwrap(reader.diskCache!.quotaEntries()
                .first { $0.tokenCount == stableTokens.count }?.createdAt)
            var warm = try NativeMTPTokenIterator(input: input(next), model: model,
                parameters: parameters(), depth: 1, cacheCoordinator: reader)
            let retainedRecency = try XCTUnwrap(reader.diskCache!.quotaEntries()
                .first { $0.tokenCount == stableTokens.count }?.createdAt)
            XCTAssertGreaterThan(retainedRecency, priorRecency,
                "retaining the longer checkpoint must touch the stable N-1 seed")
            if scenario == 1 {
                guard case .arrays = reader.diskCache!.fetchCandidate(tokens: stableTokens, mediaSalt: salt)
                else { return XCTFail("stable checkpoint missing") }
                _ = reader.diskCache!.markRestoreRejected(tokens: stableTokens, mediaSalt: salt,
                    countedHit: false)
            } else if scenario == 2 {
                let row = try XCTUnwrap(reader.diskCache!.quotaEntries()
                    .first { $0.tokenCount == stableTokens.count })
                let badModel = NativeBoundaryRecordingModel()
                let badCache = badModel.newCache(parameters: parameters())
                _ = badModel.nativeBackboneForward(
                    MLXArray(stableTokens.map(Int32.init)).reshaped(1, stableTokens.count), cache: badCache)
                let badRecurrent = try XCTUnwrap(badCache.first as? MambaCache)
                badRecurrent.offset = stableTokens.count - 1
                MLX.eval(badCache)
                try MLX.save(arrays: TQDiskSerializer.serialize(cache: badCache),
                    url: reader.diskCache!.cacheDir.appendingPathComponent(row.hash + ".safetensors"))
            }
            let before = model.forwarded.count
            let hitsBefore = reader.diskCache!.snapshotStats().hits
            let offsetBefore = warm.cache[0].offset
            let stateBefore = warm.cache[0].state[0].asArray(Float.self)
            warm.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertEqual(Array(model.forwarded.dropFirst(before)), rejected ? stableTokens : [])
            XCTAssertEqual(warm.cache[0].offset, offsetBefore)
            XCTAssertEqual(warm.cache[0].state[0].asArray(Float.self), stateBefore)
            XCTAssertEqual(reader.diskCache!.snapshotStats().hits, hitsBefore,
                "validation-only fetch/rejection must not change accepted-hit telemetry")
            XCTAssertTrue(reader.hasValidatedDiskEntry(tokens: stableTokens, mediaSalt: salt))
        }
    }

    func testSingleTokenStableCheckpointRecencyMatchesStorageOffset() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let disk = coordinator()
        disk.setHybrid(true, requiresRecurrentSSMCompanion: true,
            requiresSeparateRecurrentPayload: false)
        let model = NativeBoundaryRecordingModel()
        let cache = model.newCache(parameters: parameters())
        _ = model.nativeBackboneForward(MLXArray([Int32(1)]).reshaped(1, 1), cache: cache)
        disk.storeAfterGeneration(promptTokens: [1], perLayerData: [nil],
            ssmStates: nil, cache: cache, isStableRoot: true)
        let before = try XCTUnwrap(disk.diskCache!.quotaEntries().first?.createdAt)
        disk.touchStableDiskCheckpointsAfterRetainedRestore(requestTokens: [1, 2],
            matchedTokenCount: 1, preferredDiskBoundaries: [1],
            skipExactDiskBoundary: true, mediaSalt: nil)
        let after = try XCTUnwrap(disk.diskCache!.quotaEntries().first?.createdAt)
        XCTAssertGreaterThan(after, before)
    }

    // MARK: Chats with an earlier turn: the cut before the last user message

    /// A chat with an earlier turn: with a hybrid disk cache `TokenIterator` also cuts before the last user
    /// message and stores that boundary, so editing or regenerating the message keeps the history before it.
    /// Native MTP must cut there too, or its greedy text differs from plain decoding in every multi-turn chat.
    func testMultiTurnPromptIsCutAndStoredBeforeTheLastUserMessageAsTokenIteratorDoes() throws {
        let ids = multiTurn(user)
        let ar = try multiTurnRun(ids, native: false, disk: coordinator())
        XCTAssertEqual(ar.cuts, [stable.count - 1, history.count, ids.count - suffix.count], "TokenIterator's cuts")
        XCTAssertTrue(ar.stored.contains(history.count), "TokenIterator stores the history")
        let native = try multiTurnRun(ids, native: true, disk: coordinator())
        XCTAssertEqual(native.cuts, ar.cuts, "native MTP's cuts")
        XCTAssertEqual(native.stored, ar.stored, "boundaries stored")
        XCTAssertEqual(native.replayed, ar.replayed, "tokens replayed after generation")
    }

    /// Without a hybrid disk cache there is no such cut, in either engine.
    func testMultiTurnPromptWithoutAHybridCacheHasNoCutBeforeTheLastUserMessage() throws {
        let ids = multiTurn(user)
        let ar = try multiTurnRun(ids, native: false, disk: nil)
        XCTAssertEqual(ar.cuts, [stable.count - 1, stable.count], "TokenIterator's cuts")
        XCTAssertEqual(try multiTurnRun(ids, native: true, disk: nil).cuts, ar.cuts, "native MTP's cuts")
    }

    /// The next request carries another last message: only that message is prefilled again, not the history.
    func testEditedLastMessageRestoresTheHistoryAsTokenIteratorDoes() throws {
        let edited = multiTurn([31, 32, 33, 34])
        for native in [false, true] {
            let disk = coordinator()
            _ = try multiTurnRun(multiTurn(user), native: native, disk: disk)
            let second = try multiTurnRun(edited, native: native, disk: disk)
            XCTAssertEqual(second.prefilled, Array(edited.dropFirst(history.count)), native ? "native MTP" : "TokenIterator")
        }
    }

    /// The system prompt and one earlier turn.
    private var history: [Int] { stable + [21, 22, 23, 24] }

    private func multiTurn(_ last: [Int]) -> [Int] { history + last + suffix }

    private func multiTurnRun(_ ids: [Int], native: Bool, disk: CacheCoordinator?) throws
        -> (cuts: [Int], prefilled: [Int], replayed: Int, stored: Set<Int>)
    {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let prompt = LMInput(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count), tokenIds: ids,
            cachePrefixTokenCounts: [stable.count, ids.count - suffix.count],
            cacheStablePrefixTokenCounts: [stable.count], cachePreFinalUserBoundary: history.count)
        let model = NativeBoundaryRecordingModel()
        var parameters = parameters(step: 512)
        if !native { parameters.draftStrategy = nil }
        func finish(_ store: () -> Void) -> (cuts: [Int], prefilled: [Int], replayed: Int, stored: Set<Int>) {
            let prefilled = model.prepareTokenCounts.reduce(0, +)
            let cuts = model.prepareTokenCounts.reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1) }.dropLast()
            let before = model.forwarded.count
            store()
            let salt = computeCacheSalt(for: prompt, parameters: parameters)
            let stored = (1..<ids.count).filter {
                disk?.hasDurableDiskEntry(tokens: Array(ids.prefix($0)), mediaSalt: salt) ?? false
            }
            return (Array(cuts), Array(model.forwarded.prefix(prefilled)), model.forwarded.count - before, Set(stored))
        }
        if native {
            var iterator = try NativeMTPTokenIterator(
                input: prompt, model: model, parameters: parameters, depth: 1, cacheCoordinator: disk)
            return finish { iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false) }
        }
        var iterator = try TokenIterator(input: prompt, model: model, parameters: parameters, cacheCoordinator: disk)
        return finish { iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false) }
    }

    // MARK: Media prompts: the same cuts, payload placement and stored boundaries as TokenIterator

    /// The image placeholder token of the media prompts below.
    private let placeholder = 99

    private func mediaInput(_ ids: [Int]) -> LMInput {
        LMInput(text: .init(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count), tokenIds: ids),
                image: .init(pixels: MLXArray.zeros([1, 3, 2, 2])), mediaTokenIds: [placeholder],
                cachePrefixTokenCounts: [stable.count, ids.count - suffix.count],
                cacheStablePrefixTokenCounts: [stable.count])
    }

    /// An image after the system prompt: text head, then the image.
    func testMediaPromptCutsPrefillWhereTokenIteratorDoes() throws {
        let ids = stable + [placeholder, placeholder] + user + suffix
        // The final-suffix partition {4, 5} lies before the image, so the payload rides on the last piece.
        try assertMediaPrefillMatchesTokenIterator(
            ids, expectedCuts: [stable.count - 1, stable.count], expectedMedia: [false, false, true])
    }

    /// With a hybrid disk cache the head is cut at the stable seed (4) and at the end of the user turn (14),
    /// the boundary the next turn and a retry restore. The image sits between them, and that boundary is stored.
    func testMediaPromptWithHybridCacheCutsAndStoresWhereTokenIteratorDoes() throws {
        let ids = stable + [placeholder, placeholder] + user + suffix
        let strip = ids.count - suffix.count
        let stored = try assertMediaPrefillMatchesTokenIterator(
            ids, coordinated: true, expectedCuts: [stable.count - 1, strip], expectedMedia: [false, true, false])
        XCTAssertTrue(stored.contains(strip), "a retry of an image request restores from this boundary")
    }

    /// With an in-memory (paged) tier as well, the boundary is not spilled to disk right after prefill; the
    /// store after generation writes it, from the snapshot prefill took, as TokenIterator's does.
    func testMediaPromptBoundaryIsStoredAfterGenerationWhenNotSpilled() throws {
        let ids = stable + [placeholder, placeholder] + user + suffix
        let strip = ids.count - suffix.count
        let stored = try assertMediaPrefillMatchesTokenIterator(
            ids, coordinated: true, paged: true,
            expectedCuts: [stable.count - 1, strip], expectedMedia: [false, true, false])
        XCTAssertTrue(stored.contains(strip), "a retry of an image request restores from this boundary")
    }

    /// A cut with image tokens on both sides would split the media payload, so neither engine makes it.
    func testCutWithMediaOnBothSidesIsSkippedAsTokenIteratorSkipsIt() throws {
        let ids = [1, placeholder, 3, 4, 5] + [11, placeholder, 13, 14, 15, 16, 17] + suffix
        try assertMediaPrefillMatchesTokenIterator(ids, expectedCuts: [], expectedMedia: [true])
        let strip = ids.count - suffix.count
        try assertMediaPrefillMatchesTokenIterator(
            ids, coordinated: true, expectedCuts: [strip], expectedMedia: [true, false])
    }

    /// An image whose placeholders cannot be found in the prompt: a cut would leave it with neither side, so the model
    /// would answer without it. The prompt stays in one piece.
    func testPromptWithoutLocatablePlaceholdersKeepsItsImage() throws {
        try assertMediaPrefillMatchesTokenIterator(stable + user + suffix, expectedCuts: [], expectedMedia: [true])
    }

    /// An image in an earlier turn and another in the last message: a model that keys the cache per image is also cut
    /// between them, each image going with its own piece, so an edited last message keeps the history and its image.
    func testCutBetweenTwoImagesIsMadeAsTokenIteratorMakesIt() throws {
        let history = stable + [placeholder, placeholder, 21, 22]
        let ids = history + [11, placeholder, placeholder, 12] + suffix
        let strip = ids.count - suffix.count
        let stored = try assertMediaPrefillMatchesTokenIterator(
            ids, prompt: TwoImagePrompt.input(ids, stable: stable.count, preFinalUser: history.count, strip: strip),
            coordinated: true, mediaIndependentPrefix: true,
            expectedCuts: [stable.count - 1, history.count, strip], expectedMedia: [false, true, true, false],
            expectedImages: [[], [1], [2], []])
        XCTAssertTrue(stored.contains(history.count), "the history before the last message is stored")
    }

    /// On a model whose states before the first image do not depend on it, a boundary before the image is keyed
    /// without the media (`CacheBoundarySaltPlan`), so a later request with other media, or none, restores it.
    func testMediaIndependentPrefixIsStoredUnderTheSaltTokenIteratorUses() throws {
        let ids = stable + [placeholder, placeholder] + user + suffix
        let stored = try assertMediaPrefillMatchesTokenIterator(
            ids, coordinated: true, mediaIndependentPrefix: true,
            expectedCuts: [stable.count - 1, ids.count - suffix.count], expectedMedia: [false, true, false])
        XCTAssertTrue(stored.contains(stable.count - 1), "the system-prompt seed is keyed without the image")
    }

    /// An attention-only cache is cut back to a boundary instead of keeping copies. A boundary before the image
    /// is cut back too when its rows do not depend on the image, and stored without the image's salt.
    func testAttentionOnlyCacheTrimsBackToAMediaIndependentBoundaryAsTokenIteratorDoes() throws {
        let ids = stable + [placeholder, placeholder] + user + suffix
        let stored = try assertMediaPrefillMatchesTokenIterator(
            ids, dense: true, coordinated: true, mediaIndependentPrefix: true,
            expectedCuts: [stable.count - 1, stable.count], expectedMedia: [false, false, true])
        XCTAssertTrue(stored.contains(stable.count), "the system prompt is stored without the image's salt")
    }

    /// A warm request: an earlier text-only turn stored the system prompt, the image request restores it (its rows
    /// do not depend on the image) and prefills the rest, image included, cutting that rest where TokenIterator does.
    func testRestoredPrefixBeforeTheImageCutsTheRestAsTokenIteratorDoes() throws {
        let ids = stable + [placeholder, placeholder] + user + suffix
        let strip = ids.count - suffix.count
        let restored = stable.count - 1
        let stored = try assertMediaPrefillMatchesTokenIterator(
            ids, coordinated: true, mediaIndependentPrefix: true,
            warmText: stable + [21, 22, 23] + suffix, expectedRestored: restored,
            expectedCuts: [strip - restored], expectedMedia: [true, false])
        XCTAssertTrue(stored.contains(strip), "the image turn's own boundary is stored")
    }

    /// Runs `TokenIterator` and `NativeMTPTokenIterator` on the same media prompt, each with its own disk
    /// cache when `coordinated`, and checks that native MTP prefills it in the same pieces, puts the media
    /// payload on the same piece, and stores the same boundaries. `expectedCuts`/`expectedMedia` pin what
    /// `TokenIterator` does, so a change on its side cannot make the comparison vacuous. Returns the prompt
    /// lengths both stored, each looked up under the salt `CacheBoundarySaltPlan` gives that boundary.
    @discardableResult
    private func assertMediaPrefillMatchesTokenIterator(
        _ ids: [Int], prompt twoImages: LMInput? = nil, dense: Bool = false, coordinated: Bool = false,
        paged: Bool = false,
        mediaIndependentPrefix: Bool = false,
        warmText: [Int]? = nil, expectedRestored: Int = 0,
        expectedCuts: [Int], expectedMedia: [Bool], expectedImages: [[Int]]? = nil,
        file: StaticString = #filePath, line: UInt = #line
    ) throws -> Set<Int> {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let prompt = twoImages ?? mediaInput(ids)
        func cuts(_ model: NativeBoundaryRecordingModel) -> [Int] {
            Array(model.prepareTokenCounts.reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1) }.dropLast())
        }
        func storedBoundaries(_ disk: CacheCoordinator?, model: NativeBoundaryRecordingModel,
                              parameters: GenerateParameters) -> Set<Int> {
            guard let disk else { return [] }
            let plan = CacheBoundarySaltPlan.make(
                requestSalt: computeCacheSalt(for: prompt, parameters: parameters, model: model),
                input: prompt, lookupTokenIds: ids, model: model, parameters: parameters)
            return Set((1..<ids.count).filter {
                disk.hasDurableDiskEntry(tokens: Array(ids.prefix($0)), mediaSalt: plan.salt(forBoundary: $0))
            })
        }

        func disk() -> CacheCoordinator? {
            guard coordinated else { return nil }
            let result = coordinator(paged: paged)
            result.setHybrid(!dense)
            return result
        }
        let ar = NativeBoundaryRecordingModel()
        ar.dense = dense
        ar.mediaIndependentPrefix = mediaIndependentPrefix
        ar.separateImages = twoImages != nil
        var arParameters = parameters(step: 512)
        arParameters.draftStrategy = nil
        let arDisk = disk()
        if let warmText {
            let warm = NativeBoundaryRecordingModel()
            warm.mediaIndependentPrefix = mediaIndependentPrefix
            var turn = try TokenIterator(input: input(warmText), model: warm, parameters: arParameters,
                                         cacheCoordinator: arDisk)
            turn.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        }
        var arIterator = try TokenIterator(
            input: prompt, model: ar, parameters: arParameters, cacheCoordinator: arDisk)
        XCTAssertEqual(ar.prepareTokenCounts.reduce(0, +), ids.count - expectedRestored,
                       "TokenIterator's prefilled tokens", file: file, line: line)
        XCTAssertEqual(cuts(ar), expectedCuts, "TokenIterator's cuts", file: file, line: line)
        XCTAssertEqual(ar.prepareMedia, expectedMedia, "TokenIterator's payload placement", file: file, line: line)
        if let expectedImages {
            XCTAssertEqual(ar.prepareImages, expectedImages, "TokenIterator's images", file: file, line: line)
        }
        let arBefore = ar.forwarded.count
        arIterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        let arReplayed = ar.forwarded.count - arBefore

        let model = NativeBoundaryRecordingModel()
        model.dense = dense
        model.mediaIndependentPrefix = mediaIndependentPrefix
        model.separateImages = twoImages != nil
        let nativeDisk = disk()
        if let warmText {
            let warm = NativeBoundaryRecordingModel()
            warm.mediaIndependentPrefix = mediaIndependentPrefix
            var turn = try NativeMTPTokenIterator(input: input(warmText), model: warm,
                parameters: parameters(step: 512), depth: 1, cacheCoordinator: nativeDisk)
            turn.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        }
        var iterator = try NativeMTPTokenIterator(input: prompt, model: model,
            parameters: parameters(step: 512), depth: 1, cacheCoordinator: nativeDisk)
        XCTAssertEqual(model.prepareTokenCounts.reduce(0, +), ids.count - expectedRestored,
                       "native MTP's prefilled tokens", file: file, line: line)
        XCTAssertEqual(cuts(model), cuts(ar), "native MTP's cuts", file: file, line: line)
        XCTAssertEqual(model.prepareMedia, ar.prepareMedia, "native MTP's payload placement", file: file, line: line)
        XCTAssertEqual(model.prepareImages, ar.prepareImages, "native MTP's images", file: file, line: line)
        XCTAssertEqual(Array(model.forwarded.prefix(ids.count - expectedRestored)),
                       Array(ids.dropFirst(expectedRestored)), "tokens prefilled, in order", file: file, line: line)
        let before = model.forwarded.count
        iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        // A boundary prefill crossed is stored from the snapshot taken there; only one it could not cut
        // (media on both sides) may be rebuilt by replaying its prefix, and then by both engines alike.
        XCTAssertEqual(model.forwarded.count - before, arReplayed, "tokens replayed after generation",
                       file: file, line: line)

        let arStored = storedBoundaries(arDisk, model: ar, parameters: arParameters)
        let nativeStored = storedBoundaries(nativeDisk, model: model, parameters: parameters(step: 512))
        XCTAssertEqual(nativeStored, arStored, "boundaries stored", file: file, line: line)
        return arStored.intersection(nativeStored)
    }

    private final class ProgressRows: @unchecked Sendable {
        private let lock = NSLock()
        private var rows: [PrefillProgress] = []
        func append(_ row: PrefillProgress) { lock.lock(); defer { lock.unlock() }; rows.append(row) }
        var snapshot: [PrefillProgress] { lock.lock(); defer { lock.unlock() }; return rows }
    }

    func testPrefillProgressPreservesTokensAndSegmentBoundaries() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let ids = stable + user + suffix
        for withCoordinator in [false, true] {
            let reference = NativeBoundaryRecordingModel()
            var plain = try NativeMTPTokenIterator(input: input(ids), model: reference,
                parameters: parameters(), depth: 1,
                cacheCoordinator: withCoordinator ? coordinator() : nil)
            let observed = NativeBoundaryRecordingModel()
            let rows = ProgressRows()
            var reporting = try NativeMTPTokenIterator(input: input(ids), model: observed,
                parameters: parameters(), depth: 1,
                cacheCoordinator: withCoordinator ? coordinator() : nil,
                prefillProgressHandler: { rows.append($0) })
            XCTAssertEqual(observed.forwardLengths, reference.forwardLengths)
            XCTAssertEqual(observed.forwarded, reference.forwarded)
            let progress = rows.snapshot
            XCTAssertTrue(progress.contains { $0.stage == .cacheLookup })
            let prefill = progress.filter { $0.stage == .prefill }
            XCTAssertTrue(prefill.contains { $0.completedUnitCount > 0 && $0.completedUnitCount < ids.count })
            XCTAssertEqual(prefill.last?.completedUnitCount, ids.count)
            XCTAssertTrue(prefill.allSatisfy { $0.totalUnitCount == ids.count })
            XCTAssertEqual(prefill.map(\.completedUnitCount), prefill.map(\.completedUnitCount).sorted())
            for _ in 0..<4 {
                XCTAssertEqual(reporting.next(), plain.next())
            }
        }
    }

    /// Where prefill is cut changes the cache it builds, so greedy native MTP matches greedy AR only if it
    /// prefills a prompt in the segments `TokenIterator` uses. That holds with no cache to store into too.
    func testNoCoordinatorCutsPrefillWhereTokenIteratorDoes() throws {
        try assertPrefillCutsMatchTokenIterator(dense: false)
    }

    func testDenseCacheCutsPrefillWhereTokenIteratorDoes() throws {
        try assertPrefillCutsMatchTokenIterator(dense: true)
    }

    /// With a disk cache an attention-only prompt is cut the same way, and no boundary copy is retained:
    /// the store trims the prompt snapshot back to each boundary instead.
    func testDenseCacheWithCoordinatorCutsWhereTokenIteratorDoesAndRetainsNoCopies() throws {
        try assertPrefillCutsMatchTokenIterator(dense: true, coordinated: true)
    }

    private func assertPrefillCutsMatchTokenIterator(
        dense: Bool, coordinated: Bool = false, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let ids = stable + user + suffix
        func cuts(_ model: NativeBoundaryRecordingModel) -> [Int] {
            Array(model.prepareTokenCounts.reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1) }.dropLast())
        }
        func disk() -> CacheCoordinator? {
            guard coordinated else { return nil }
            let result = coordinator()
            result.setHybrid(!dense)
            return result
        }
        let ar = NativeBoundaryRecordingModel()
        ar.dense = dense
        var arParameters = parameters(step: 512)
        arParameters.draftStrategy = nil
        _ = try TokenIterator(input: input(ids), model: ar, parameters: arParameters, cacheCoordinator: disk())
        // TokenIterator's final-suffix partition: the stable boundary and the token before it.
        XCTAssertEqual(cuts(ar), [stable.count - 1, stable.count], file: file, line: line)

        let model = NativeBoundaryRecordingModel()
        model.dense = dense
        let iterator = try NativeMTPTokenIterator(input: input(ids), model: model,
            parameters: parameters(step: 512), depth: 1, cacheCoordinator: disk())
        XCTAssertEqual(cuts(model), cuts(ar), file: file, line: line)
        XCTAssertTrue(iterator.prefillBoundarySnapshots.isEmpty, file: file, line: line)
        XCTAssertEqual(Array(model.forwarded.prefix(ids.count)), ids, file: file, line: line)
    }

    private func assertRows(_ cache: [KVCache]?, _ prefix: [Int], _ what: String,
                            file: StaticString = #filePath, line: UInt = #line) {
        guard let attention = cache?.first as? KVCacheSimple, let keys = attention.state.first else {
            return XCTFail("\(what): no attention rows", file: file, line: line)
        }
        XCTAssertEqual(attention.offset, prefix.count, what, file: file, line: line)
        XCTAssertEqual(keys.reshaped([-1]).asArray(Float.self), prefix.map(Float.init), what, file: file, line: line)
    }

    /// An attention-only cache keeps one copy of the prompt, and the stores after generation cut it back to each
    /// boundary. `prepare` hands the last piece of the prompt back to the iterator, which forwards it itself, so the
    /// copy has to be taken after that forward: before it, the copy lacks those rows, and each boundary is refused
    /// or rebuilt by replaying its prefix. `TokenIterator` replays nothing either.
    func testDensePromptStoresItsBoundariesFromThePrefillWithoutReplay() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let ids = stable + user + suffix
        let prepared = input(ids)
        let strip = ids.count - suffix.count
        for step in [3, 512] {
            func disk() -> CacheCoordinator {
                let result = coordinator()
                result.setHybrid(false)
                return result
            }
            let ar = NativeBoundaryRecordingModel()
            ar.dense = true
            var arParameters = parameters(step: step)
            arParameters.draftStrategy = nil
            var solo = try TokenIterator(input: prepared, model: ar, parameters: arParameters, cacheCoordinator: disk())
            let soloForwarded = ar.forwarded.count
            solo.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertEqual(ar.forwarded.count - soloForwarded, 0, "TokenIterator's replayed tokens, step \(step)")

            let model = NativeBoundaryRecordingModel()
            model.dense = true
            let stored = disk()
            var iterator = try NativeMTPTokenIterator(input: prepared, model: model,
                parameters: parameters(step: step), depth: 1, cacheCoordinator: stored)
            assertRows(iterator.promptCacheSnapshot, ids, "the retained prompt, step \(step)")
            let before = model.forwarded.count
            iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
            XCTAssertEqual(model.forwarded.count - before, 0, "native MTP's replayed tokens, step \(step)")

            let salt = computeCacheSalt(for: prepared, parameters: parameters(step: step))
            for boundary in [stable.count, strip] {
                guard let arrays = stored.diskCache?.fetch(tokens: Array(ids.prefix(boundary)), mediaSalt: salt) else {
                    XCTFail("boundary \(boundary) is not stored, step \(step)")
                    continue
                }
                var restored: [KVCache] = [KVCacheSimple()]
                XCTAssertEqual(restoreFromDiskArrays(arrays, into: &restored), boundary)
                assertRows(restored, Array(ids.prefix(boundary)), "boundary \(boundary), step \(step)")
            }
        }
    }

    /// A recurrent cache keeps a copy of the whole prompt when nothing names an earlier boundary to store instead
    /// (a raw prompt, no generation suffix). Its state cannot be cut back, so a copy taken before the last piece is
    /// forwarded is the state of another, shorter prompt.
    func testRecurrentPromptWithoutAStripBoundaryRetainsTheWholePrompt() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let ids = stable + user + suffix
        let raw = LMInput(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count), tokenIds: ids)
        for step in [3, 512] {
            let disk = coordinator()
            disk.setGenPromptSuffixTokens([])
            let iterator = try NativeMTPTokenIterator(input: raw, model: NativeBoundaryRecordingModel(),
                parameters: parameters(step: step), depth: 1, cacheCoordinator: disk)
            assertSnapshot(iterator.promptCacheSnapshot, prefix: ids)
        }
    }

    /// An auxiliary prompt (title, suggestions) stores nothing, but it is still prefilled in the pieces
    /// `TokenIterator` uses, so its greedy text does not depend on the engine either.
    func testAuxiliaryPromptCutsWhereTokenIteratorDoesButCapturesAndPersistsNothing() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let ids = stable + user + suffix
        let auxiliary = LMInput(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count),
            tokenIds: ids, cachePrefixTokenCounts: [stable.count, ids.count - suffix.count],
            cacheStablePrefixTokenCounts: [stable.count], cachePromptIntent: .auxiliary)
        let ar = NativeBoundaryRecordingModel()
        var arParameters = parameters(step: 512)
        arParameters.draftStrategy = nil
        _ = try TokenIterator(input: auxiliary, model: ar, parameters: arParameters, cacheCoordinator: coordinator())
        XCTAssertEqual(ar.prepareTokenCounts, [stable.count - 1, 1, ids.count - stable.count])

        let model = NativeBoundaryRecordingModel()
        let disk = coordinator()
        var iterator = try NativeMTPTokenIterator(input: auxiliary, model: model,
            parameters: parameters(step: 512), depth: 1, cacheCoordinator: disk)
        XCTAssertEqual(model.prepareTokenCounts, ar.prepareTokenCounts)
        XCTAssertTrue(iterator.prefillBoundarySnapshots.isEmpty)
        let before = model.forwarded
        iterator.storeCacheAfterGeneration(generatedTokenIds: [], includeGeneratedBoundary: false)
        XCTAssertEqual(model.forwarded, before)
        XCTAssertEqual(disk.snapshotStats().diskStats?.stores, 0)
    }

    func testUnsupportedAttentionMaskPassesToPrepareUnchanged() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        let model = NativeBoundaryRecordingModel()
        let ids = stable + user + suffix
        // A full attention mask is not a token-aligned 1D/2D padding mask.
        // The recorder verifies routing, not attention-mask mathematics.
        let values = (0..<(ids.count * ids.count)).map(Float.init)
        let masked = LMInput(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count),
            mask: MLXArray(values).reshaped(1, ids.count, ids.count), tokenIds: ids,
            cachePrefixTokenCounts: [stable.count, ids.count - suffix.count],
            cacheStablePrefixTokenCounts: [stable.count])
        let iterator = try NativeMTPTokenIterator(input: masked, model: model,
            parameters: parameters(step: 512), depth: 1, cacheCoordinator: coordinator())
        XCTAssertEqual(model.prepareMedia, [false])
        XCTAssertEqual(model.prepareMaskShapes, [[1, ids.count, ids.count]])
        XCTAssertEqual(model.prepareMaskValues, [values])
        XCTAssertTrue(iterator.prefillBoundarySnapshots.isEmpty)
        XCTAssertEqual(Array(model.forwarded.prefix(ids.count)), ids)
    }

    func testToolCallTurnStopTokenModelPersistsPostAnswerSSDBoundaryInNativeMTP() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }
        final class ToolStopRecordingModel: Module, NativeMTPModel, ToolCallTurnStopTokenModel, @unchecked Sendable {
            var nativeMTPAvailable: Bool { true }
            let toolCallTurnStopTokenIds: Set<Int>
            let inner = NativeBoundaryRecordingModel()
            init(stopIds: Set<Int>) { self.toolCallTurnStopTokenIds = stopIds }
            func newCache(parameters: GenerateParameters?) -> [KVCache] { inner.newCache(parameters: parameters) }
            func makeNativeMTPCache() -> [KVCache] { inner.makeNativeMTPCache() }
            func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
                try inner.prepare(input, cache: cache, windowSize: windowSize)
            }
            func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inner(inputs, cache: cache) }
            func nativeBackboneForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
                inner.nativeBackboneForward(inputs, cache: cache)
            }
            func nativeMTPForward(hiddenStates: MLXArray, nextTokenIds: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
                inner.nativeMTPForward(hiddenStates: hiddenStates, nextTokenIds: nextTokenIds, cache: cache)
            }
        }

        // Plain NativeMTPModel must NOT opt into tool-call post-answer boundaries.
        let plainModel = NativeBoundaryRecordingModel()
        let ids = stable + user + suffix
        let plainIter = try NativeMTPTokenIterator(input: input(ids), model: plainModel,
            parameters: parameters(step: 512), depth: 1)
        XCTAssertFalse(plainIter.storesToolCallTurnBoundary)

        // Run a ToolCallTurnStopTokenModel to collect two generated tokens plus one stop token,
        // verify the stop token is stored into SSD, and verify the next turn restores past it.
        var probe = try NativeMTPTokenIterator(input: input(ids), model: NativeBoundaryRecordingModel(),
            parameters: parameters(step: 512), depth: 1)
        let t0 = try XCTUnwrap(probe.next())
        let t1 = try XCTUnwrap(probe.next())
        let stopTok = try XCTUnwrap(probe.next())

        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        roots.append(root)
        let disk = coordinator(root: root)
        let toolModel = ToolStopRecordingModel(stopIds: [stopTok])
        var iter = try NativeMTPTokenIterator(input: input(ids), model: toolModel,
            parameters: parameters(step: 512), depth: 1, cacheCoordinator: disk)
        XCTAssertTrue(iter.storesToolCallTurnBoundary)
        XCTAssertEqual(iter.next(), t0)
        XCTAssertEqual(iter.next(), t1)
        XCTAssertEqual(iter.next(), stopTok)
        iter.noteEndedOnToolCall()
        iter.storeCacheAfterGeneration(generatedTokenIds: [t0, t1], includeGeneratedBoundary: true)
        XCTAssertTrue(disk.waitForPendingDiskWrites(timeout: 10))

        // Follow-up turn starts with prompt + generated + stopTok + tool response suffix.
        let followUp = ids + [t0, t1, stopTok, 301, 302] + suffix
        let followUpModel = ToolStopRecordingModel(stopIds: [stopTok])
        _ = try NativeMTPTokenIterator(input: input(followUp), model: followUpModel,
            parameters: parameters(step: 512), depth: 1, cacheCoordinator: disk)
        // Must restore past [ids + t0 + t1 + stopTok] (or [ids + t0 + t1]) instead of re-prefilling ids!
        XCTAssertLessThan(followUpModel.inner.forwarded.count, followUp.count)
        XCTAssertGreaterThanOrEqual(disk.snapshotStats().diskStats?.hits ?? 0, 1)
    }
}
