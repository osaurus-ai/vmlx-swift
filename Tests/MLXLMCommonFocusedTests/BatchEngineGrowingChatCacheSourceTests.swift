// Copyright © 2026 Osaurus AI. All rights reserved.

import Foundation
import MLX
import MLXLLM
@testable import MLXLMCommon
import Testing

@Suite("BatchEngine growing-chat cache source coverage")
struct BatchEngineGrowingChatCacheSourceTests {
    @Test("DFlash and DSpark stores retain the requesting chat owner at both boundaries")
    func draftCacheStoresRetainChatOwner() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/SpecDec/DFlash2TokenIterator.swift"),
            encoding: .utf8)
        let store = try #require(source.components(separatedBy: "mutating func storeCacheAfterGeneration(").last)
        let calls = store.components(separatedBy: "coordinator.storeAfterGeneration(").dropFirst()
        #expect(
            calls.count == 6,
            "hybrid junction (deferred and materialized), canonical stripped, full-prompt, stable-root and post-answer boundaries all need ownership")
        for call in calls {
            #expect(call.contains("chainId: cacheInitParameters.cacheChainId"))
        }
    }

    @Test("reusable-prefix warmup intent survives input copies and forbids hybrid stripping")
    func reusablePrefixWarmupIntentIsPreserved() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/LanguageModel.swift"),
            encoding: .utf8)

        #expect(source.contains("public enum CachePromptIntent: Sendable, Equatable"))
        #expect(source.contains("case reusablePrefixWarmup"))
        #expect(source.contains("cachePromptIntent: CachePromptIntent = .generation"))
        #expect(source.components(
            separatedBy: "cachePromptIntent: cachePromptIntent").count - 1 == 5)
        #expect(source.contains(
            "guard cachePromptIntent != .reusablePrefixWarmup else { return false }"))
    }

    @Test("fresh required-tool restore policy survives input copies")
    func freshRequiredToolRestorePolicyIsPreserved() {
        let tokenArray = MLXArray([Int32(41), Int32(42), Int32(43)])
            .expandedDimensions(axis: 0)
        let input = LMInput(
            text: LMInput.Text(tokens: tokenArray),
            cacheRestorePolicy: .freshRequiredToolSelection)

        #expect(input.cacheRestorePolicy == .freshRequiredToolSelection)
        #expect(
            input.withToolSchemas(nil).cacheRestorePolicy
                == .freshRequiredToolSelection)
        #expect(
            input.withCacheRestorePolicy(.standard).cacheRestorePolicy
                == .standard)
    }

    @Test("all generation paths reject unsafe exact recurrent warmups and throwaway boundaries")
    func cacheWarmupPersistenceContractCoversAllGenerationPaths() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let batch = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        let mtp = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/SpecDec/NativeMTPTokenIterator.swift"),
            encoding: .utf8)

        // The solo N-1 disk-seed boundary is published for reusable-prefix
        // warmups too (same contract as the batched path): a disk-backed
        // topology's warmup that skips the seed publishes nothing, and the
        // visible send re-prefills the identical prefix from scratch.
        #expect(!evaluate.contains(
            "input.cachePromptIntent != .reusablePrefixWarmup"))
        #expect(evaluate.contains(
            "Reusable-prefix warmups MUST publish this seed"))
        #expect(evaluate.contains(
            "originalInput.cachePromptIntent == .reusablePrefixWarmup"))
        #expect(batch.contains(
            "slot.originalInput.cachePromptIntent == .reusablePrefixWarmup"))
        #expect(mtp.contains(
            "originalInput.cachePromptIntent == .reusablePrefixWarmup"))
        // `ec1bc597` (#249) replaced the MTP iterator's inline
        // `originalInput.canCaptureHybridStripBoundary(...)` with the shared
        // `TokenIterator.hybridStripBoundaryIndex(...)`, which performs that same check
        // internally (`Evaluate.swift:1990`) along with the coordinator/hybrid/strip-index
        // guards. Assert the shared helper so all three paths are pinned to ONE
        // implementation instead of three drifting copies.
        #expect(mtp.contains("TokenIterator.hybridStripBoundaryIndex("))
        #expect(evaluate.contains("input.canCaptureHybridStripBoundary("))
        #expect(evaluate.contains("shouldPersistExactPromptBoundary("))
        #expect(batch.contains("shouldPersistExactPromptBoundary("))
        #expect(mtp.contains("shouldPersistExactPromptBoundary("))
        #expect(mtp.contains(
            "coordinator.requiresRecurrentSSMCompanion && boundary > 1"))

        // The batched path additionally excludes warmups when reusing a
        // durable append-only SWA prompt seed. Its seed/generated gates remain.
        #expect(evaluate.components(separatedBy: "!isReusablePrefixWarmup").count - 1 == 3)
        #expect(batch.components(separatedBy: "!isReusablePrefixWarmup").count - 1 == 3)
        #expect(batch.contains("let hasReusableNativeSWAPromptSeed ="))
        #expect(batch.contains("!isReusablePrefixWarmup && slot.appendOnlyPromptCheckpoint != nil"))
        #expect(batch.contains("coordinator.hasDurableDiskEntry("))
        #expect(mtp.components(separatedBy: "!isReusablePrefixWarmup").count - 1 == 1)
    }

    @Test("exact reusable-prefix warmups remain enabled only for non-recurrent cache topologies")
    func exactWarmupBoundaryRequiresRestorableTopology() {
        #expect(shouldPersistExactPromptBoundary(
            cachePromptIntent: .generation,
            requiresRecurrentSSMCompanion: true))
        #expect(shouldPersistExactPromptBoundary(
            cachePromptIntent: .reusablePrefixWarmup,
            requiresRecurrentSSMCompanion: false))
        #expect(!shouldPersistExactPromptBoundary(
            cachePromptIntent: .reusablePrefixWarmup,
            requiresRecurrentSSMCompanion: true))
    }

    @Test("non-recurrent reusable warmups never replay stable cache boundaries")
    func reusableWarmupStableBoundaryRederivePolicy() {
        #expect(!shouldForceStableBoundaryRederive(
            isStableBoundary: false,
            isReusablePrefixWarmup: false,
            requiresRecurrentSSMCompanion: false))
        #expect(shouldForceStableBoundaryRederive(
            isStableBoundary: true,
            isReusablePrefixWarmup: false,
            requiresRecurrentSSMCompanion: false))
        #expect(!shouldForceStableBoundaryRederive(
            isStableBoundary: true,
            isReusablePrefixWarmup: true,
            requiresRecurrentSSMCompanion: false))
        #expect(shouldForceStableBoundaryRederive(
            isStableBoundary: true,
            isReusablePrefixWarmup: true,
            requiresRecurrentSSMCompanion: true))
    }

    @Test(
        "append-only checkpoints preserve exact KV and sealed rotating state after growth",
        arguments: [5, 7])
    func appendOnlyCheckpointPreservesNonalignedBoundary(tokenCount: Int) throws {
        try FocusedMLXTestSupport.withLock {
            let full = KVCacheSimple()
            let rotating = RotatingKVCache(maxSize: 4)
            let keys = MLXArray((0 ..< tokenCount * 2).map { Float($0) })
                .reshaped(1, 1, tokenCount, 2)
            let values = keys + 1000
            _ = full.update(keys: keys, values: values)
            _ = rotating.update(keys: keys, values: values)
            MLX.eval(full.state + rotating.state)
            let sealedRotating = rotating.state.map { $0.asType(.float32).asArray(Float.self) }
            #expect(!sealedRotating.isEmpty)
            let checkpoint = try #require(
                AppendOnlyPromptCheckpoint.capture(cache: [full, rotating], tokenCount: tokenCount))

            // Advance the real caches across another ring wrap before
            // materialization. Distinct nonzero values expose stale/live aliasing.
            let nextKeys = MLXArray((100 ..< 106).map { Float($0) }).reshaped(1, 1, 3, 2)
            _ = full.update(keys: nextKeys, values: nextKeys + 1000)
            _ = rotating.update(keys: nextKeys, values: nextKeys + 1000)
            MLX.eval(full.state + rotating.state)
            #expect(full.offset == tokenCount + 3)
            #expect(rotating.offset == tokenCount + 3)
            let restored = try #require(checkpoint.materialize(from: [full, rotating]))
            #expect(restored.map(\.offset) == [tokenCount, tokenCount])
            let fullState = restored[0].state
            #expect(fullState.count == 2)
            #expect(fullState[0].shape == [1, 1, tokenCount, 2])
            #expect(fullState[0].asArray(Float.self) == keys.asArray(Float.self))
            #expect(fullState[1].asArray(Float.self) == values.asArray(Float.self))
            let rotatingState = restored[1].state
            #expect(rotatingState.count == sealedRotating.count)
            for (actual, expected) in zip(rotatingState, sealedRotating) {
                #expect(actual.asType(.float32).asArray(Float.self) == expected)
            }

            // Capturing at the old count, missing a layer, or substituting a
            // reset append-only cache must fail closed instead of fabricating KV.
            #expect(
                AppendOnlyPromptCheckpoint.capture(
                    cache: [full, rotating], tokenCount: tokenCount) == nil)
            #expect(checkpoint.materialize(from: [full]) == nil)
            #expect(checkpoint.materialize(from: [KVCacheSimple(), rotating]) == nil)
        }
    }

    @Test("coordinator miss resets only populated caller-owned caches")
    func coordinatorMissResetRequiresPopulatedCache() {
        let empty = KVCacheSimple()
        #expect(!populatedCacheRequiresResetAfterCoordinatorMiss([empty]))

        let populated = KVCacheSimple()
        populated.offset = 37
        #expect(populatedCacheRequiresResetAfterCoordinatorMiss([empty, populated]))
    }

    @Test("batch engine stores post-answer cache boundaries and keeps hybrid full-hit guard")
    func batchEngineStoresPostAnswerBoundaryForGrowingChat() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        let scheduler = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchScheduler.swift"),
            encoding: .utf8)

        #expect(scheduler.contains("var generatedTokenIds: [Int] = []"))
        #expect(scheduler.contains("var cachePromptTokenIds: [Int]"))
        #expect(scheduler.contains("var cachePromptUsesPostPrepareKey: Bool"))
        #expect(source.contains("slot.generatedTokenIds.append(tokenID)"))
        #expect(source.contains("slot.cachePromptTokenIds = effectivePromptTokens"))
        #expect(source.contains("let promptTokens = slot.cachePromptTokenIds"))
        #expect(source.contains(#"label: "post-answer""#))
        #expect(source.contains("promptTokens + slot.generatedTokenIds"))
        #expect(scheduler.contains("let disablesGeneratedCacheBoundary: Bool"))
        #expect(scheduler.contains("request.input.toolSchemas?.isEmpty == false"))
        #expect(source.contains("!slot.disablesGeneratedCacheBoundary"))
        #expect(source.contains("slot.originalInput.cacheHitSuffixContainsMediaPlaceholder(remaining)"))
        #expect(source.contains("let requiresDiskBackedRestore ="))
        #expect(source.contains("cacheRequiresDiskBackedCoordinatorRestore(slot.cache)"))
        #expect(!source.contains("!requiresDiskBackedRestore &&\n                        !slot.originalInput.hasMediaContent"))
        let exactSnapshot = try #require(source.range(of: "exactBoundarySSMStatesFromSnapshotIfSufficient("))
        let rederive = try #require(source.range(of: "return reDeriveAndStoreSSMStatesForPromptBoundaries("))
        #expect(exactSnapshot.lowerBound < rederive.lowerBound)
        #expect(source.contains("var sharedPromptRederivedStates"))
        #expect(source.contains("reDeriveAndStoreSSMStatesAtPromptBoundaries("))
        #expect(source.contains("persistCapturedStatesToDisk: false"))
        #expect(source.contains("let unsafeFullHit ="))
        #expect(source.contains("remaining.isEmpty && requiresDiskBackedRestore"))
        #expect(source.contains("let seedBoundary = promptLen - 1"))
        #expect(source.contains("seedSSM, into: slot.cache, boundary: seedBoundary"))
        #expect(source.contains("boundary: seedBoundary"))
        #expect(!source.contains("disk-backed full cache hit: re-feeding last token can corrupt path-dependent or rotating state"))
        #expect(source.contains("!slot.originalInput.requiresPostPrepareCacheKey"))
        #expect(!source.contains("let hasPathDependentLayer = slot.cache.contains"))
        #expect(source.contains("shouldSkipHistoryBoundaryRederiveAfterTrimMiss(storageTopologySnapshot)"))
        #expect(source.contains("Skipped history-boundary cache rederive after trim miss for slot"))
        #expect(source.contains("cacheStablePrefixTokenCounts.contains(boundary)"))
        #expect(source.contains("forceRederive: shouldForceStableBoundaryRederive("))
        #expect(source.contains(#""stable-system-tool-boundary""#))
        #expect(source.contains("let storeBoundary = isStableBoundary"))
        #expect(source.contains(#""stable-system-tool-safe-seed""#))
        #expect(source.contains("coordinator.hasValidatedDiskEntry("))
        #expect(!source.contains("let unsafePartial = !remaining.isEmpty &&\n                        (hasMediaContent || hasSSMLayer)"))
    }

    @Test("token iterator mirrors post-answer cache boundary policy")
    func tokenIteratorStoresPostAnswerBoundaryForGrowingChat() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)

        #expect(source.contains("mutating func storeCacheAfterGeneration"))
        #expect(source.contains("generatedTokenIds.append(token)"))
        #expect(source.contains("promptTokenIds = effectivePromptTokens"))
        #expect(source.contains("!input.requiresPostPrepareCacheKey"))
        #expect(source.contains("!originalInput.requiresPostPrepareCacheKey"))
        // The post-answer boundary key is aligned with what the cache
        // actually contains: the async decode pipeline forwards the consumed
        // stop token, so the aligned key may extend by that one drained
        // token instead of desynchronizing and losing the store to the
        // boundary-offset guard.
        #expect(source.contains("Self.generatedBoundaryTokensAligned("))
        #expect(source.contains("pendingDrainedTokenId:"))
        // A tool-call turn stores a post-answer boundary only for a model that re-renders it to the generated tokens,
        // or, on an all-trimmable cache with the paged RAM tier, as a paged-only entry that never writes to SSD.
        #expect(source.contains("&& (!handler.emittedToolCall"))
        #expect(source.contains("|| iterator.storesToolCallTurnBoundary"))
        #expect(source.contains("|| iterator.storesPagedToolCallTurnBoundary))"))
        #expect(source.contains("public var storesToolCallTurnBoundary: Bool { false }"))
        #expect(source.contains("public var storesToolCallTurnBoundary: Bool { model is ToolCallTurnBoundaryModel }"))
        #expect(source.contains("cacheCoordinator?.usesPagedTier == true && canTrimPromptCache(cache)"))
        #expect(source.contains(
            "endedOnToolCall && !storesToolCallTurnBoundary && storesPagedToolCallTurnBoundary"))
        #expect(source.contains("isPostAnswer: true, ownsSnapshot: ownsCache, pagedOnly: pagedOnlyToolCallBoundary)"))
        #expect(source.contains("input.cacheHitSuffixContainsMediaPlaceholder(remainingTokens)"))
        #expect(source.contains("let requiresDiskBackedRestore ="))
        #expect(source.contains("cacheRequiresDiskBackedCoordinatorRestore(self.cache)"))
        #expect(source.contains("let unsafeFullHit ="))
        #expect(source.contains("remainingTokens.isEmpty && requiresDiskBackedRestore"))
        #expect(!source.contains("!requiresDiskBackedRestore,\n                    !originalInput.hasMediaContent"))
        let exactSnapshot = try #require(source.range(of: "exactBoundarySSMStatesFromSnapshotIfSufficient("))
        let rederive = try #require(source.range(of: "return reDeriveAndStoreSSMStatesForPromptBoundaries("))
        #expect(exactSnapshot.lowerBound < rederive.lowerBound)
        #expect(source.contains("var sharedPromptRederivedStates"))
        #expect(source.contains("reDeriveAndStoreSSMStatesAtPromptBoundaries("))
        #expect(source.contains("persistCapturedStatesToDisk: false"))
        #expect(source.contains("let seedBoundary = promptLen - 1"))
        #expect(source.contains("seedSSM, into: self.cache, boundary: seedBoundary"))
        #expect(source.contains("boundary: seedBoundary"))
        #expect(!source.contains("disk-backed full cache hit: re-feeding last token can corrupt path-dependent or rotating state"))
        #expect(source.contains("cacheContainsPathDependentState(self.cache)"))
        #expect(source.contains(
            "Populated-cache coordinator miss: reset unverified cache for full prefill"))
        #expect(!source.contains("Populated-cache miss: full prefix matches cache"))
        #expect(!source.contains("Populated-cache miss: trimmed"))
        #expect(!source.contains("let hasPathDependentLayer = self.cache.contains"))
        #expect(source.contains("shouldSkipHistoryBoundaryRederiveAfterTrimMiss(storageSnapshot)"))
        #expect(source.contains("TokenIterator: skipped history-boundary cache rederive after trim miss"))
        #expect(source.contains("cacheStablePrefixTokenCounts.contains(boundary)"))
        // The gate is now bound to a local before use rather than passed as an
        // `allowDiskBackedRederive:` argument; the predicate itself is unchanged.
        #expect(source.contains("shouldForceStableBoundaryRederive("))
        #expect(source.contains("let storeBoundary = isStableBoundary"))
        // `hasValidatedDiskEntry` → `hasDurableDiskEntry` was a deliberate fix, not a rename.
        // `hasValidated…` trusts only entries this process wrote, so after a restart — or on any
        // turn that restored from cache, where prefill never crosses the earlier boundaries — an
        // entry already on disk was rebuilt anyway. That rebuild replays the prefix through the
        // model and is cancellable, so a Stop mid-turn killed it as `rederive-failed …
        // CancellationError()`. Pin the durable form so the process-local check cannot return.
        #expect(source.contains("coordinator.hasDurableDiskEntry("))
        #expect(!source.contains("coordinator.hasValidatedDiskEntry("))
        #expect(!source.contains("let unsafePartial = !remainingTokens.isEmpty &&\n                        (hasMediaContent || hasSSMLayer)"))
    }

    @Test("native MTP iterator skips disk-backed history boundary rederive")
    func nativeMTPIteratorSkipsDiskBackedHistoryBoundaryReDerive() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/SpecDec/NativeMTPTokenIterator.swift"),
            encoding: .utf8)

        #expect(source.contains("shouldSkipHistoryBoundaryRederiveAfterTrimMiss(promptSnapshot)"))
        #expect(source.contains("a coordinator"))
        #expect(source.contains("miss means this request's token/scope identity did not match"))
        #expect(source.contains("self.cache = model.newCache(parameters: effectiveParameters)"))
        #expect(source.contains("inputForPrepare = input"))
        #expect(source.contains("return nil"))
        #expect(!source.contains("!requiresDiskBackedRestore,\n                        !originalInput.hasMediaContent"))
        let exactSnapshot = try #require(source.range(of: "exactBoundarySSMStatesFromSnapshotIfSufficient("))
        let rederive = try #require(source.range(of: "return reDeriveAndStoreSSMStatesForPromptBoundaries("))
        #expect(exactSnapshot.lowerBound < rederive.lowerBound)
        #expect(source.contains("var sharedPromptRederivedStates"))
        #expect(source.contains("reDeriveAndStoreSSMStatesAtPromptBoundaries("))
        #expect(source.contains("persistCapturedStatesToDisk: false"))
        #expect(source.contains("cacheStablePrefixTokenCounts.contains(boundary)"))
        #expect(source.contains(
            "allowDiskBackedRederive: shouldForceStableBoundaryRederive("))
        #expect(source.contains("coordinator.hasValidatedDiskEntry("))
    }

    /// Anchored FORWARD from the info yield, and deliberately not from `onGenerationEnd`.
    ///
    /// `handler.onGenerationEnd(emit: continuation.yield)` occurs THREE times in this task and
    /// `continuation.finish()` FOUR — twice each on early-exit branches that precede the main path.
    /// An unranged `range(of:)` returns the FIRST match, so anchoring there lands in a branch, and
    /// `onEnd < info` then holds for a reason that has nothing to do with the terminal sequence: it
    /// is two positions in unrelated code, ordered by accident of layout. The assertion cannot fail,
    /// which is the same as not making it.
    ///
    /// `_ = continuation.yield(handler.infoEvent(info))` occurs exactly once, so every step below is
    /// anchored to a unique site and each `<` says something about the order the runtime actually
    /// runs in: info is published first, then the GPU drain, the cache store, the second drain, the
    /// advisor drain, and only then the stream finishes. Safety is preserved by the STREAM END, not
    /// by `.info` ordering — which is precisely why `.info` may come first and why the rest may not.
    @Test("token iterator publishes info early but finishes only after cache store drain")
    func tokenIteratorFinishesOnlyAfterCacheStoreDrain() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let taskRange = try #require(source.range(of: "private func generateLoopTask"))
        let task = String(source[taskRange.lowerBound...])

        let info = try #require(task.range(of: "_ = continuation.yield(handler.infoEvent(info))"))
        let preStoreSync = try #require(task.range(
            of: "StreamOrDevice.default.stream.synchronize()", range: info.upperBound..<task.endIndex))
        let store = try #require(task.range(
            of: "iterator.storeCacheAfterGeneration(",
            range: preStoreSync.upperBound..<task.endIndex))
        let postStoreSync = try #require(task.range(
            of: "StreamOrDevice.default.stream.synchronize()", range: store.upperBound..<task.endIndex))
        let finish = try #require(task.range(
            of: "continuation.finish()",
            range: postStoreSync.upperBound..<task.endIndex))

        #expect(info.lowerBound < preStoreSync.lowerBound)
        #expect(preStoreSync.lowerBound < store.lowerBound)
        #expect(store.lowerBound < postStoreSync.lowerBound)
        #expect(postStoreSync.lowerBound < finish.lowerBound)
    }

    @Test("token iterator materializes disk cache restores before prefill")
    func tokenIteratorMaterializesDiskRestoreBeforePrefill() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)

        let serializedRestore = try #require(source.range(
            of: "let diskRestored = MLXCacheIOLock.withSerializedMLXCacheIO"))
        let restore = try #require(source.range(
            of: "diskArrays, into: &self.cache, requirePromptBoundary: true)",
            range: serializedRestore.lowerBound..<source.endIndex))
        #expect(serializedRestore.lowerBound < restore.lowerBound)
        #expect(source.contains("MLX.eval(self.cache)"))
        #expect(source.contains("Cache \\(detail.rawValue) hit: restored \\(diskRestored) tokens from disk"))
    }

    @Test("solo and batched DSV4 paths capture prompt-minus-one disk seeds during prefill")
    func generationPathsCaptureTypedDiskSeedDuringPrefill() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let batch = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        let scheduler = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchScheduler.swift"),
            encoding: .utf8)

        #expect(source.contains("static func diskSeedBoundaryIndex("))
        #expect(source.contains("cacheHasStandaloneRotatingWindowState(cache)"))
        #expect(source.contains("cacheRequiresPrefillCapturedDiskSeed(cache)"))
        #expect(source.contains("case diskSeed"))
        #expect(source.contains("diskSeedSnapshot = snapshot"))
        #expect(source.contains("split.head != nil"))
        #expect(source.contains("if diskSeedBoundary == seedTokens.count"))
        #expect(source.contains("seedSnapshot = capturedDiskSeed"))
        #expect(batch.contains("splitPrefillInputBeforeFinalToken("))
        #expect(batch.contains("cacheRequiresPrefillCapturedDiskSeed(slot.cache)"))
        // The DSV4 N-1 seed store must not exclude warmups (the rotating-chunk capture added in #509 legitimately
        // does, so scope the check to the seed path).
        let seedStart = try #require(batch.range(of: "func storePrefillCapturedDiskSeed("))
        let seedBody = String(batch[seedStart.lowerBound...].prefix(4000))
        #expect(!seedBody.contains(".reusablePrefixWarmup"))
        #expect(batch.contains(
            "excluding warmups here causes the"))
        #expect(batch.contains("remainingPromptUnits > 1"))
        #expect(batch.contains("let diskSeedSnapshot = makePromptBoundaryCacheSnapshot("))
        #expect(batch.contains(
            "storePrefillCapturedDiskSeed(diskSeedSnapshot, for: slot)"))
        #expect(batch.contains("slot.diskSeedSnapshot = nil"))
        // Full attention materializes its append-only prefix at finalization;
        // path-dependent topologies retain the typed snapshot fallback.
        #expect(
            batch.contains(
                "let capturedDiskSeed = slot.appendOnlyDiskSeed?.materialize(from: slot.cache)"))
        #expect(batch.contains("?? slot.diskSeedSnapshot"))
        #expect(batch.contains("capturedDiskSeed ?? boundarySnapshot("))
        #expect(batch.contains("slot.promptCacheSnapshot = makeRetainedExactPromptSnapshot("))
        #expect(batch.contains("let storageSnapshotTokenCount = promptCacheSnapshot == nil"))
        #expect(batch.contains("tokens.count <= storageSnapshotTokenCount"))
        #expect(batch.contains("shouldSkipHistoryBoundaryRederiveAfterTrimMiss(storageTopologySnapshot)"))
        #expect(batch.contains("liveSlot.diskSeedSnapshot = nil"))
        #expect(batch.contains("liveSlot.promptCacheSnapshot = nil"))
        #expect(source.contains("self.promptCacheSnapshot = makeRetainedExactPromptSnapshot("))
        #expect(source.contains("diskSeedSnapshot = nil"))
        #expect(scheduler.contains("var diskSeedSnapshot: [KVCache]?"))

        let prepare = try #require(source.range(of: "if let capture = prefillBoundaryCapture(of: input)"))
        let capture = try #require(source.range(of: "diskSeedSnapshot = snapshot"))
        let store = try #require(source.range(of: "seedSnapshot = capturedDiskSeed"))
        #expect(prepare.lowerBound < capture.lowerBound)
        #expect(capture.lowerBound < store.lowerBound)

        // Scope the one-snapshot assertion to the real coordinator initializer:
        // seed selection must precede the retained exact-snapshot decision.
        let seedSelection = try #require(source.range(
            of: "self.diskSeedBoundary = Self.diskSeedBoundaryIndex("))
        let retainedSnapshot = try #require(source.range(
            of: "self.promptCacheSnapshot = makeRetainedExactPromptSnapshot(",
            range: seedSelection.lowerBound..<source.endIndex))
        let compiledDecode = try #require(source.range(
            of: "if effectiveParameters.enableCompiledDecode",
            range: retainedSnapshot.lowerBound..<source.endIndex))
        #expect(seedSelection.lowerBound < retainedSnapshot.lowerBound)
        #expect(retainedSnapshot.lowerBound < compiledDecode.lowerBound)

        // A seed-only DSV4 store must still reach stable system/tool prefix
        // handling. The stable loop is a sibling of, not nested inside, the
        // optional exact-prompt store and consumes the topology snapshot.
        let topology = try #require(source.range(
            of: "let storageTopologySnapshot = promptCacheSnapshot ?? capturedDiskSeed"))
        let stableLoop = try #require(source.range(
            of: "for boundary in Set(cachePrefixTokenCounts).sorted()",
            range: topology.lowerBound..<source.endIndex))
        // Completed answers are allowed for canonical hybrid templates too;
        // warmups still cannot publish a generated-answer boundary.
        let generatedBoundary = try #require(
            source.range(
                of: "guard !isReusablePrefixWarmup,",
                range: stableLoop.lowerBound ..< source.endIndex))
        let storageBody = source[topology.lowerBound ..< generatedBoundary.lowerBound]
        #expect(storageBody.contains("if let storageTopologySnapshot,"))
        #expect(storageBody.contains("storageSnapshot: storageTopologySnapshot"))
        #expect(topology.lowerBound < stableLoop.lowerBound)
    }

    @Test("batch warm DSV4 replay skips storage without bypassing terminal drain")
    func batchWarmDSV4ReplayPreservesTerminalDrain() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        let finishStart = try #require(source.range(of: "private func finishSlot("))
        let finishEnd = try #require(source.range(
            of: "\n}\n\n// BatchEngine uses the shared",
            range: finishStart.lowerBound..<source.endIndex))
        let finishBody = String(source[finishStart.lowerBound..<finishEnd.lowerBound])

        #expect(finishBody.contains(
            "if let storageTopologySnapshot = promptCacheSnapshot ?? capturedDiskSeed"))
        #expect(!finishBody.contains(
            "guard let storageTopologySnapshot = promptCacheSnapshot ?? capturedDiskSeed"))
        #expect(finishBody.contains(
            "skipped cache store because no new prompt-boundary snapshot was retained"))
        #expect(finishBody.components(separatedBy: "slot.continuation.finish()").count - 1 == 1)

        let skip = try #require(finishBody.range(of:
            "skipped cache store because no new prompt-boundary snapshot was retained"))
        let drain = try #require(finishBody.range(of: "StreamOrDevice.default.stream.synchronize()"))
        let finish = try #require(finishBody.range(of: "slot.continuation.finish()"))
        #expect(skip.lowerBound < drain.lowerBound)
        #expect(drain.lowerBound < finish.lowerBound)
    }

    @Test("only non-recurrent typed hybrid pools require prefill-captured disk seeds")
    func dsv4DiskSeedCapturePolicyIsTopologySpecific() {
        let dsv4 = DeepseekV4Cache(slidingWindow: 16, compressRatio: 4)
        #expect(cacheRequiresPrefillCapturedDiskSeed([dsv4]))
        #expect(!cacheRequiresPrefillCapturedDiskSeed([KVCacheSimple()]))
        #expect(!cacheRequiresPrefillCapturedDiskSeed([MambaCache()]))

        #expect(makeRetainedExactPromptSnapshot(from: [dsv4]) == nil)
        #expect(makeRetainedExactPromptSnapshot(from: [KVCacheSimple()]) != nil)
    }

    @Test("batch DSV4 persists its N-1 seed before decode and releases the duplicate")
    func dsv4DiskSeedDoesNotRemainResidentThroughDecode() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)

        #expect(source.contains("private func storePrefillCapturedDiskSeed("))
        #expect(source.contains(
            "storePrefillCapturedDiskSeed(diskSeedSnapshot, for: slot)"))
        #expect(source.contains(
            "label=disk-backed-safe-prompt-boundary-prefill"))
        let immediateStore = try #require(source.range(of:
            "storePrefillCapturedDiskSeed(diskSeedSnapshot, for: slot)"))
        let release = try #require(source.range(
            of: "slot.diskSeedSnapshot = nil",
            range: immediateStore.lowerBound..<source.endIndex))
        let tailPrefill = try #require(source.range(
            of: "return try context.model.prepare(\n                            split.tail",
            range: release.lowerBound..<source.endIndex))
        #expect(immediateStore.lowerBound < release.lowerBound)
        #expect(release.lowerBound < tailPrefill.lowerBound)
    }

    @Test("history-boundary rederive skips disk-backed cache topologies after trim miss")
    func historyBoundaryRederiveSkipsDiskBackedTopologiesAfterTrimMiss() throws {
        let helpers = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/Cache/CacheHelpers.swift"),
            encoding: .utf8)
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let batch = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        let nativeMTP = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/SpecDec/NativeMTPTokenIterator.swift"),
            encoding: .utf8)

        #expect(helpers.contains("func shouldSkipHistoryBoundaryRederiveAfterTrimMiss"))
        #expect(helpers.contains("cacheRequiresDiskBackedCoordinatorRestore(cache)"))
        #expect(evaluate.contains("cacheRequiresDiskBackedCoordinatorRestore(self.cache)"))
        #expect(evaluate.contains("cacheHasStandaloneRotatingWindowState(self.cache)"))
        #expect(batch.contains("cacheHasStandaloneRotatingWindowState(slot.cache)"))
        #expect(evaluate.contains("path-dependent full cache hit missing seed-boundary SSM state"))
        #expect(batch.contains("path-dependent full cache hit missing seed-boundary SSM state"))
        #expect(batch.contains("cacheRequiresDiskBackedCoordinatorRestore(slot.cache)"))
        #expect(nativeMTP.contains("cacheRequiresDiskBackedCoordinatorRestore(self.cache)"))
        #expect(helpers.contains("func cacheHasStandaloneRotatingWindowState"))
        #expect(!evaluate.contains("skipped disk-backed fetch for active tool request"))
        #expect(!batch.contains("skipped disk-backed fetch for active tool request"))
        #expect(evaluate.contains("skipExactDiskBoundary: requiresDiskBackedRestore"))
        #expect(batch.contains("skipExactDiskBoundary: requiresDiskBackedRestore"))
        #expect(evaluate.contains("let seedTokens = Array(promptTokenIds.dropLast())"))
        #expect(evaluate.contains("tokens: seedTokens"))
        #expect(batch.contains(#"tokens: Array(promptTokens.dropLast())"#))
        #expect(batch.contains(#"label: "disk-backed-safe-prompt-boundary""#))

        for source in [evaluate, batch, nativeMTP] {
            #expect(source.contains("shouldSkipHistoryBoundaryRederiveAfterTrimMiss("))
        }
        #expect(evaluate.contains("history-boundary cache rederive after trim miss"))
        #expect(batch.contains("history-boundary cache rederive after trim miss"))
        #expect(nativeMTP.contains("cacheContainsPathDependentState(self.cache)"))
        #expect(evaluate.contains("cacheCannotUsePagedCoordinatorRestore(self.cache)"))
        #expect(batch.contains("cacheCannotUsePagedCoordinatorRestore(cache)"))
        #expect(nativeMTP.contains("cacheCannotUsePagedCoordinatorRestore(self.cache)"))
        #expect(nativeMTP.contains("cacheHasArraysState"))
        #expect(nativeMTP.contains("boundary: matchedTokens"))
    }

    @Test("standalone rotating/SWA caches share the generation-suffix-stripped boundary policy")
    func standaloneRotatingSharesStrippedBoundaryPolicy() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let batch = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        let mtp = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/SpecDec/NativeMTPTokenIterator.swift"),
            encoding: .utf8)
        let dflash2 = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/SpecDec/DFlash2TokenIterator.swift"),
            encoding: .utf8)

        // The shared helper admits the proven standalone rotating/SWA
        // predicate in addition to the coordinator hybrid flag, so rotating
        // chat prompts get the same generation-suffix-stripped cross-turn
        // boundary instead of only the never-matching full-prompt key.
        #expect(evaluate.contains(
            "coordinator.isHybrid || cacheHasStandaloneRotatingWindowState(cache))"))
        // Every call site hands the helper the live cache topology so the
        // standalone-rotating admission cannot silently miss an engine.
        #expect(evaluate.contains(
            "input: input,\n            cache: self.cache)"))
        #expect(batch.contains(
            "input: slot.originalInput,\n                cache: slot.cache)"))
        #expect(mtp.contains(
            "input: originalInput,\n                cache: cache)"))
        // The call is now nested under the persistence/non-auxiliary gate.
        // Match every argument without making indentation part of the policy.
        let compactDFlash = dflash2.filter { !$0.isWhitespace }
        #expect(
            compactDFlash.contains(
                "TokenIterator.hybridStripBoundaryIndex(coordinator:cacheCoordinator,"
                    + "promptTokenIds:self.promptTokenIds,input:input,cache:self.cache)"))
        #expect(
            dflash2.contains(
                "cacheCoordinator?.canPersistBoundaries == true && input.cachePromptIntent != .auxiliary"
            ))
        // The gen-suffix-stripped store itself admits the same topology
        // predicate on the batched and MTP paths; the solo store is driven by
        // `hybridStripBoundary` alone and follows via the helper.
        #expect(batch.contains(
            "cacheHasStandaloneRotatingWindowState(slot.cache)),\n"
                + "                   let stripAt = sharedPromptStripBoundary"))
        #expect(mtp.contains(
            "cacheHasStandaloneRotatingWindowState(cache)),\n"
                + "                   let stripAt = sharedPromptStripBoundary"))
        // DFlash2's store is boundary-driven with no local gate of its own; the
        // widened helper is what admits standalone rotating there.
        #expect(dflash2.contains("TokenIterator.hybridStripBoundaryIndex("))
        #expect(!dflash2.contains(
            "coordinator.isHybrid,\n                   let stripAt"))
        // The exact/N-1 disk-seed and post-answer policy for standalone
        // rotating/SWA caches is deliberately preserved: the canonical-boundary
        // flag stays hybrid-only on every path (`diskSeedBoundaryIndex` owns
        // the rotating N-1 seed contract).
        #expect(evaluate.contains(
            "let usesCanonicalHybridBoundary =\n"
                + "            coordinator.isHybrid && hybridStripBoundary != nil"))
        #expect(batch.contains(
            "let usesCanonicalHybridBoundary =\n"
                + "                coordinator.isHybrid && sharedPromptStripBoundary != nil"))
        #expect(mtp.contains(
            "let usesCanonicalHybridBoundary =\n"
                + "                coordinator.isHybrid && sharedPromptStripBoundary != nil"))
        #expect(!batch.contains(
            "usesCanonicalHybridBoundary =\n"
                + "                (coordinator.isHybrid"))
        #expect(!mtp.contains(
            "usesCanonicalHybridBoundary =\n"
                + "                (coordinator.isHybrid"))
        #expect(!evaluate.contains(
            "usesCanonicalHybridBoundary =\n"
                + "            (coordinator.isHybrid"))
        // Dense/paged, media-unsafe, path-dependent-hybrid, and unsupported
        // topologies keep their existing gates: rotating admission must not
        // widen the recurrent/SSM companion paths or the media-unsafe store.
        #expect(evaluate.contains(
            "guard coordinator.isHybrid else { return nil }"))
        #expect(batch.contains(
            "let cutCaptureCoordinator = cacheCoordinator.flatMap {\n"
                + "            $0.isHybrid && $0.canPersistBoundaries"))
        #expect(batch.contains(
            "guard let strip = hybridStripBoundary, cacheCoordinator?.isHybrid == false,"))
        #expect(batch.contains(
            "guard coordinator.isHybrid else { return nil }"))
        #expect(evaluate.contains("input.canCaptureHybridStripBoundary("))
        #expect(mtp.contains("!originalInput.hasMediaContent"))
    }

    @Test("token iterator does not blanket-eval disk-backed cache snapshots before store")
    func tokenIteratorDoesNotBlanketEvalDiskBackedSnapshotsBeforeStore() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let storeRange = try #require(source.range(of: "func store(\n            tokens: [Int],"))
        let store = String(source[storeRange.lowerBound...])
        let requiresRange = try #require(store.range(
            of: "let requiresDiskBackedRestore =\n                cacheRequiresDiskBackedCoordinatorRestore(snapshot)"))
        let evalRange = try #require(store.range(of: "if !requiresDiskBackedRestore {\n                MLX.eval(snapshot)\n            }"))
        let perLayerRange = try #require(store.range(of: "let perLayerData = requiresDiskBackedRestore"))

        #expect(requiresRange.lowerBound < evalRange.lowerBound)
        #expect(evalRange.upperBound < perLayerRange.lowerBound)
        #expect(!store.contains("let snapshot = cacheToStore.map { $0.copy() }\n            MLX.eval(snapshot)"))
    }

    @Test("disk cache serializes MLX safetensors IO across model cache instances")
    func diskCacheSerializesMLXSafetensorsIOAcrossInstances() throws {
        let disk = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/Cache/DiskCache.swift"),
            encoding: .utf8)
        let ssm = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/Cache/SSMCompanionDiskStore.swift"),
            encoding: .utf8)

        #expect(disk.contains("enum MLXDiskCacheIOLock"))
        #expect(disk.contains("public enum MLXCacheIOLock"))
        #expect(disk.contains("withSerializedMLXCacheIO"))
        #expect(disk.contains("MLXDiskCacheIOLock.shared.lock()"))
        #expect(disk.contains("synchronizeComputeStream()"))
        #expect(disk.contains("try loadArraysAndMetadata(url: url)"))
        #expect(disk.contains("try save(arrays: arrays, metadata: [\"format\": \"mlx\"], url: url)"))
        #expect(ssm.contains("MLXDiskCacheIOLock.shared.lock()"))
        #expect(ssm.contains("synchronizeComputeStream()"))
        #expect(ssm.contains("loadArraysAndMetadata(url: safetensorsURL)"))
        // The companion tensor is written under an unpublished name and then
        // renamed into place. The contract is unchanged: the MLX safetensors
        // write happens while `MLXDiskCacheIOLock` is held — and so does the
        // rename that publishes it, so no reader in another cache instance
        // can map the final name between the two.
        let writeEntry = try #require(ssm.range(of: "private func writeEntry("))
        let write = String(ssm[writeEntry.lowerBound...])
        let ioLock = try #require(write.range(
            of: "MLXDiskCacheIOLock.shared.lock()\n        defer { MLXDiskCacheIOLock.shared.unlock() }"))
        let save = try #require(write.range(
            of: "try save(arrays: arrays, metadata: [\"format\": \"mlx\"], url: partialURL)"))
        let publish = try #require(write.range(of: "try Self.publish(partialURL, as: safetensorsURL)"))
        let endOfWriteEntry = try #require(write.range(of: "\n    public func fetch("))
        #expect(ioLock.upperBound < save.lowerBound)
        #expect(save.upperBound < publish.lowerBound)
        #expect(publish.upperBound < endOfWriteEntry.lowerBound)
        #expect(ssm.contains("let code = DiskCache.renameFile(from: partialURL, to: finalURL)"))
        #expect(!ssm.contains("try save(arrays: arrays, metadata: [\"format\": \"mlx\"], url: safetensorsURL)"))
    }

    @Test("load-time stack materialization serializes with cache IO")
    func loadTimeStackMaterializationSerializesWithCacheIO() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/LoadTimeStacking.swift"),
            encoding: .utf8)
        let helper = try #require(source.range(of: "public func loadTimeMaterializedStacked"))
        let helperSource = String(source[helper.lowerBound...])

        #expect(helperSource.contains("MLXCacheIOLock.withSerializedMLXCacheIO"))
        #expect(helperSource.contains("MLX.eval(result)"))
        #expect(helperSource.contains("synchronizeComputeStream()"))
        #expect(helperSource.contains("MLX.Memory.clearCache()"))
    }

    @Test("SSM companion cache serializes in-memory MLX materialization")
    func ssmCompanionCacheSerializesInMemoryMLXMaterialization() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/Cache/SSMStateCache.swift"),
            encoding: .utf8)
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let store = try #require(source.range(of: "public func store("))
        let storeSource = String(source[store.lowerBound...])
        let promptTail = try #require(evaluate.range(of: "internal func _decodePromptTail("))
        let promptTailSource = String(evaluate[promptTail.lowerBound...])

        #expect(storeSource.contains("MLXCacheIOLock.withSerializedMLXCacheIO"))
        #expect(storeSource.contains("MLX.eval(materialized)"))
        #expect(storeSource.contains("synchronizeComputeStream()"))
        #expect(storeSource.contains("let disk: SSMCompanionDiskStore?"))
        #expect(promptTailSource.contains("input.text.tokenIds"))
        #expect(!promptTailSource.contains("tailArray.asArray"))

        let materialize = try #require(storeSource.range(of: "MLX.eval(materialized)"))
        let lruLock = try #require(storeSource.range(of: "lock.lock()"))
        let diskWrite = try #require(storeSource.range(of: "try? disk.store("))

        #expect(materialize.lowerBound < lruLock.lowerBound)
        #expect(lruLock.lowerBound < diskWrite.lowerBound)
    }

    @Test("token iterator trims full cache hits before one-token seed prefill")
    func tokenIteratorTrimsFullCacheHitBeforeSeedPrefill() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)

        #expect(source.contains("let trimNeeded = cacheOffset - (promptLen - 1)"))
        #expect(source.contains("for layer in self.cache where layer.isTrimmable"))
        #expect(source.contains("_ = layer.trim(trimNeeded)"))
        #expect(source.contains("let lastToken = MLXArray([Int32(last)])"))
    }

    @Test("reasoning close-token forcing is not a decode feature")
    func reasoningCloseTokenForcingIsAbsent() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)

        #expect(!evaluate.contains("ReasoningCloseBiasConfig"))
        #expect(!evaluate.contains("ReasoningCloseBiasProcessor"))
        #expect(!evaluate.contains("reasoningCloseBias"))
        #expect(!evaluate.contains("forceAfterTokens"))
        #expect(!evaluate.contains("token.item(Int.self) == config.tokenID"))
        #expect(!engine.contains("parametersWithAutomaticReasoningCloseBias"))
        #expect(!evaluate.contains("parametersWithAutomaticReasoningCloseBias"))
        #expect(!engine.contains("_parametersWithAutomaticReasoningCloseBias"))
        #expect(!evaluate.contains("_parametersWithAutomaticReasoningCloseBias"))
        #expect(!evaluate.contains("_specialTokenID(\"</think>\", tokenizer: tokenizer)"))
        #expect(!evaluate.contains("name.contains(\"minimax\") || modelTypeName.contains(\"minimax\")"))
        #expect(!evaluate.contains("reasoningCloseBias active"))
    }

    @Test("batch engine has env-gated reasoning prompt-tail diagnostics")
    func batchEngineHasReasoningPromptTailDiagnostics() throws {
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)

        // The legacy `VMLINUX_` spelling is no longer a literal at the call site: it is derived
        // centrally by `RuntimeEnvironment.legacyName(of:)`, so the variable still resolves while
        // each call site names only the current spelling. Asserting the old literal here pinned the
        // duplication rather than the guarantee. `RuntimeEnvironmentSourceCoverageTests` enforces that no site
        // reads a legacy name as its ONLY spelling.
        #expect(engine.contains("VMLX_REASONING_PROMPT_TAIL_LOG"))
        #expect(engine.contains("debugLogReasoningPromptTail"))
        #expect(engine.contains("path: \"BatchEngine.generate\""))
        #expect(engine.contains("path: \"BatchEngine.submit\""))
    }

    @Test("batch text forwarding does not inherit cache-store actor isolation")
    func batchTextForwardingRunsOutsideEngineActor() throws {
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)

        // Detached at any priority: an inherited task would wait behind the actor's cache store.
        let code = engine.filter { !$0.isWhitespace }
        #expect(
            code.range(
                of: #"Task\.detached(\([^)]*\))?\{vardetokenizer"#, options: .regularExpression)
                != nil)
        #expect(engine.contains("continuation.yield(.info(finalInfo))"))
        #expect(engine.contains("await engineRef.recordTurboQuantDiagnostics("))
        let terminalYield = try #require(
            engine.range(of: "continuation.yield(.info(finalInfo))"))
        let actorHop = try #require(
            engine.range(of: "await engineRef.recordTurboQuantDiagnostics("))
        #expect(
            terminalYield.lowerBound < actorHop.lowerBound,
            "terminal info must be externally visible before diagnostics queue behind cache-store actor work"
        )
    }

    @Test("MiniMax stays off compiled decode until parity is proven")
    func minimaxCompiledDecodeIsDenied() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)

        #expect(evaluate.contains("typeName.contains(\"minimax\")"))
        #expect(engine.contains("modelName.contains(\"minimax\")"))
        #expect(engine.contains("modelTypeName.contains(\"minimax\")"))
    }

    @Test("MiMo V2 cache topology keeps TurboQuant limited to full-attention KV layers")
    func mimoV2CacheTopologyLimitsTurboQuantToFullAttentionKVLayers() throws {
        let model = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLLM/Models/MiMoV2Flash.swift"),
            encoding: .utf8)
        let kvCache = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/KVCache.swift"),
            encoding: .utf8)

        #expect(model.contains("modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? \"mimo_v2_flash\""))
        #expect(model.contains("public func newCache(parameters: GenerateParameters?) -> [KVCache]"))
        #expect(model.contains("configuration.hybridLayerPattern.indices.map"))
        #expect(model.contains("configuration.isSlidingLayer(layerIndex)"))
        #expect(model.contains("RotatingKVCache(maxSize: configuration.slidingWindowSize)"))
        #expect(model.contains("KVCacheSimple()"))
        #expect(model.contains("if let quantizedKVCache = cache as? QuantizedKVCacheProtocol"))
        #expect(model.contains("precondition(sinks == nil, \"Quantized SDPA does not support attention sinks.\")"))
        #expect(kvCache.contains("Only converts `KVCacheSimple` layers. `RotatingKVCache`, `DeepseekV4Cache`,"))
        #expect(kvCache.contains("if let simpleCache = cache[i] as? KVCacheSimple"))
        #expect(kvCache.contains("TurboQuantKVCache.fromSimpleCache("))
        #expect(kvCache.contains("// RotatingKVCache, DeepseekV4Cache, MambaCache, CacheList,"))
    }

    @Test("Laguna stays off compiled decode until parity is proven")
    func lagunaCompiledDecodeIsDenied() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)

        #expect(evaluate.contains("typeName.contains(\"laguna\")"))
        #expect(engine.contains("modelName.contains(\"laguna\")"))
        #expect(engine.contains("modelTypeName.contains(\"laguna\")"))
    }
}
