// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("16GB wired-limit, INT8 append-only checkpoint, and non-blocking SSD eviction", .serialized)
struct WiredLimitAndNonBlockingEvictionTests {
    private static let gib = 1024 * 1024 * 1024
    private static let mib = 1024 * 1024

    @Test("MLXAllocatorPolicy preserves full defaults on 128 GB and tightens for 9.5 GB model on 16 GB")
    func allocatorPolicyScalesByHeadroom() {
        let ws128 = 96 * Self.gib
        let active128 = 30 * Self.gib
        #expect(MLXAllocatorPolicy.prefillPoolClearThresholdBytes(activeBytes: active128, workingSetBytes: ws128) == 2 * Self.gib)
        #expect(MLXAllocatorPolicy.kvGrowthTargetCapacity(currentCap: 8192, step: 256, activeBytes: active128, workingSetBytes: ws128) == 16_384)
        #expect(MLXAllocatorPolicy.inflightDiskWriteBudgetBytes(physicalMemory: UInt64(128 * Self.gib), activeBytes: active128, workingSetBytes: ws128) == 16 * Self.gib)

        // 16 GB Mac (~10.67 GiB working set) with 9.7 GiB active weights (~0.97 GiB headroom).
        let ws16 = Int(10.67 * Double(Self.gib))
        let active16 = Int(9.7 * Double(Self.gib))
        let pool16 = MLXAllocatorPolicy.prefillPoolClearThresholdBytes(activeBytes: active16, workingSetBytes: ws16)
        #expect(pool16 >= 256 * Self.mib && pool16 <= 600 * Self.mib)

        let kvCap16 = MLXAllocatorPolicy.kvGrowthTargetCapacity(currentCap: 8192, step: 256, activeBytes: active16, workingSetBytes: ws16)
        #expect(kvCap16 == 8192 + 512)

        let inflight16 = MLXAllocatorPolicy.inflightDiskWriteBudgetBytes(
            physicalMemory: UInt64(16 * Self.gib), activeBytes: active16, workingSetBytes: ws16)
        #expect(inflight16 >= 256 * Self.mib && inflight16 <= Self.gib)

        let residentCeil16 = MLXAllocatorPolicy.residentCacheProcessCeilingBytes(
            physicalMemory: UInt64(16 * Self.gib), workingSetBytes: ws16)
        #expect(residentCeil16 == UInt64(ws16))
    }

    @Test("WiredMemory scales small-model headroom proportionally on 16 GB Macs")
    func smallModelWiredTargetIsProportionalOn16GB() {
        let physical16 = 16 * Self.gib
        let ws16 = Int(10.67 * Double(Self.gib))
        let target = modelResidencyWiredTarget(
            modelBytes: 512 * Self.mib, workingSet: ws16, physicalMemory: physical16)
        #expect(target != nil)
        if let target {
            // Previously 512 MiB + 16 GiB clamped to 8 GiB; now proportional (~1 GiB).
            #expect(target == 1024 * Self.mib)
        }
    }

    @Test("QuantizedKVCache supports zero-copy AppendOnlyPromptCheckpoint and reserveRows")
    func quantizedKVCacheAppendOnlyCheckpointAndReserveRows() throws {
        try Device.withDefaultDevice(.cpu) {
            let cache = QuantizedKVCache(groupSize: 64, bits: 8, mode: .affine)
            cache.reserveRows(until: 1024)
            let k1 = MLXArray.ones([1, 2, 16, 64], dtype: .float16)
            let v1 = MLXArray.ones([1, 2, 16, 64], dtype: .float16) * 2
            _ = cache.updateQuantized(keys: k1, values: v1)
            #expect(cache.offset == 16)
            #expect(cache.keys?.0.dim(2) == 1024)
            #expect(cache.supportsPrefixViews)

            let checkpoint = try #require(
                AppendOnlyPromptCheckpoint.capture(cache: [cache], tokenCount: 16))

            // Simulate 4 decode steps appended past the prompt boundary.
            for _ in 0 ..< 4 {
                let dk = MLXArray.zeros([1, 2, 1, 64], dtype: .float16)
                let dv = MLXArray.zeros([1, 2, 1, 64], dtype: .float16)
                _ = cache.updateQuantized(keys: dk, values: dv)
            }
            #expect(cache.offset == 20)

            let materialized = try #require(checkpoint.materialize(from: [cache]))
            let qView = try #require(materialized.first as? QuantizedKVCache)
            #expect(qView.offset == 16)
            #expect(qView.keys?.0.dim(2) == 16)
            #expect(qView.groupSize == 64 && qView.bits == 8)
            #expect(cacheIsPrefixViews([cache.prefixView(rows: 16)]))
        }
    }

    @Test("DiskQuotaPlanner uses true marginal 4K-block refcount reclamation and respects pinned rows")
    func quotaPlannerBlockRefcountAndPinnedRows() {
        let rows = [
            QuotaRow(id: "t1", tokenCount: 4_200, bytes: 20, recency: 1, isStableRoot: false, isResumeBoundary: true, chainId: "active", modelKey: "m1", isLegacyCompanion: false),
            QuotaRow(id: "t2", tokenCount: 8_200, bytes: 20, recency: 2, isStableRoot: false, isResumeBoundary: true, chainId: "active", modelKey: "m1", isLegacyCompanion: false),
            QuotaRow(id: "idle", tokenCount: 4_200, bytes: 20, recency: 0, isStableRoot: false, isResumeBoundary: true, chainId: "old", modelKey: "m1", isLegacyCompanion: false),
            QuotaRow(id: "stale-other-model", tokenCount: 4_200, bytes: 100, recency: 5, isStableRoot: false, isResumeBoundary: true, chainId: "main-tab", modelKey: "unloaded-m2", isLegacyCompanion: false),
        ]
        let blockSizes: [String: Int64] = [
            "b-shared": 500,
            "b-t2": 500,
            "b-idle": 400,
        ]
        let blockRefs: [String: [String]] = [
            "t1": ["b-shared"],
            "t2": ["b-shared", "b-t2"],
            "idle": ["b-idle"],
        ]
        // Total = own(160) + blocks(1400) = 1560. Cap = 1100.
        // Soft phase reclaims superseded Turn 1 tail `t1` (20 B, leaving shared `b-shared`
        // refcounted by `t2`!) -> 1540. Hard phase evicts `idle` (20 + 400 = 420 -> 1120)
        // and `stale-other-model` (unloaded model, NOT protected -> 100 -> 1020 <= 1100),
        // keeping active `t2` and both of its 4K blocks (`b-shared`, `b-t2`) intact!
        let plan = DiskQuotaPlanner.plan(
            rows: rows,
            capBytes: 1_100,
            activeChain: "active",
            activeModelKey: "m1",
            protectedChains: ["main-tab"],
            blockRefs: blockRefs,
            blockSizes: blockSizes,
            pinnedRowIds: ["t2"])
        #expect(Set(plan.evict) == ["t1", "idle", "stale-other-model"])
        #expect(plan.totalAfter == 1_020)
        #expect(!plan.evict.contains("t2"))

        // Verify pinned row survives soft/hard eviction ahead of unpinned rows.
        let pinRows = [
            QuotaRow(id: "restoring", tokenCount: 100, bytes: 400, recency: 1, isStableRoot: false, isResumeBoundary: false, chainId: nil, modelKey: "m1", isLegacyCompanion: false),
            QuotaRow(id: "other-cold", tokenCount: 100, bytes: 400, recency: 10, isStableRoot: false, isResumeBoundary: false, chainId: nil, modelKey: "m1", isLegacyCompanion: false),
        ]
        let pinPlan = DiskQuotaPlanner.plan(
            rows: pinRows, capBytes: 500, activeChain: "active", activeModelKey: "m1",
            pinnedRowIds: ["restoring"])
        #expect(pinPlan.evict == ["other-cold"])
    }

    @Test("DiskCache sweeps orphaned .evict.rm files in root and blocks directory on open")
    func diskCacheSweepsEvictRmFilesOnOpen() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("vmlx-evict-rm-\(UUID().uuidString)")
        let blocks = root.appendingPathComponent(DiskCacheBlockStore.blocksDirectoryName, isDirectory: true)
        try FileManager.default.createDirectory(at: blocks, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let staleRootFile = root.appendingPathComponent("dead.safetensors.1234.evict.rm")
        let staleBlockFile = blocks.appendingPathComponent("deadblk.safetensors.5678.evict.rm")
        try Data("x".utf8).write(to: staleRootFile)
        try Data("y".utf8).write(to: staleBlockFile)

        DiskCache.sweepUnpublishedAndIncompleteFiles(in: root)
        #expect(!FileManager.default.fileExists(atPath: staleRootFile.path))
        #expect(!FileManager.default.fileExists(atPath: staleBlockFile.path))
    }

    @Test("MLXAllocatorPolicy gates optional proposalHead and tightens MTP head-row budget on 16 GB")
    func proposalHeadAndMTPHeadRowBudgetsScaleByHeadroom() {
        let ws128 = 96 * Self.gib
        let active128 = 10 * Self.gib
        #expect(MLXAllocatorPolicy.allowsOptionalProposalHead(activeBytes: active128, workingSetBytes: ws128))
        #expect(MLXAllocatorPolicy.nativeMTPHeadRowByteBudget(activeBytes: active128, workingSetBytes: ws128) == 512 * Self.mib)

        // 16 GB Mac with ~9.75 GiB Raptor model (~0.92 GiB working-set headroom):
        // skip duplicate 273 MiB proposalHead (keep Native MTP on target lm_head),
        // offload standalone vision_tower back to SSD until media arrives,
        // and bound NativeMTPHeadRowStore to 64 MiB.
        let ws16 = Int(10.67 * Double(Self.gib))
        let active16Large = Int(9.75 * Double(Self.gib))
        #expect(!MLXAllocatorPolicy.allowsOptionalProposalHead(activeBytes: active16Large, workingSetBytes: ws16))
        #expect(MLXAllocatorPolicy.allowsLazyVisionTowerOffload(activeBytes: active16Large, workingSetBytes: ws16))
        #expect(!MLXAllocatorPolicy.allowsLazyVisionTowerOffload(activeBytes: active128, workingSetBytes: ws128))
        let mtpCap16 = MLXAllocatorPolicy.nativeMTPHeadRowByteBudget(activeBytes: active16Large, workingSetBytes: ws16)
        #expect(mtpCap16 >= 32 * Self.mib && mtpCap16 <= 64 * Self.mib)
        // Below 1 GiB headroom during a long prefill (e.g. 200 MiB left): pool clear floor drops to 64 MiB.
        let tightLongPrefillPool = MLXAllocatorPolicy.prefillPoolClearThresholdBytes(
            activeBytes: ws16 - 200 * Self.mib, workingSetBytes: ws16)
        #expect(tightLongPrefillPool >= 64 * Self.mib && tightLongPrefillPool <= 70 * Self.mib)

        // 16 GB Mac with smaller 4 GiB model (~6.67 GiB headroom): keeps full proposalHead & budget.
        let active16Small = 4 * Self.gib
        #expect(MLXAllocatorPolicy.allowsOptionalProposalHead(activeBytes: active16Small, workingSetBytes: ws16))
        #expect(MLXAllocatorPolicy.nativeMTPHeadRowByteBudget(activeBytes: active16Small, workingSetBytes: ws16) == 512 * Self.mib)
    }

    @Test("QSAKVCache prefixView and HybridAppendOnlyBoundaryCheckpoint round-trip without duplicating KV")
    func qsaPrefixViewAndHybridCheckpointRoundTrip() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        try Device.withDefaultDevice(.cpu) {
            let qsa = QSAKVCache(requiringMediaPositionOffset: true)
            qsa.mediaPositionOffset = 7
            let mamba = MambaCache()
            let k1 = MLXArray((0 ..< (2 * 8 * 4)).map(Float.init)).reshaped(1, 2, 8, 4).asType(.bfloat16)
            let v1 = k1 + 1
            let idx1 = MLXArray((0 ..< (8 * 6)).map(Float.init)).reshaped(1, 8, 6).asType(.bfloat16)
            _ = qsa.updateIndexerKeys(idx1)
            _ = qsa.update(keys: k1, values: v1)
            mamba.offset = 8
            mamba.state = [MLXArray([Float(42), Float(8)]).reshaped(1, 1, 2)]
            let cache: [KVCache] = [mamba, qsa]
            MLX.eval(cache)

            #expect(qsa.supportsPrefixViews)
            let expectedAt8 = cache.map { $0.state.map { $0.asType(.float32).asArray(Float.self) } }
            let checkpoint = try #require(HybridAppendOnlyBoundaryCheckpoint.capture(cache: cache, tokenCount: 8))

            // Mutate live cache past boundary 8 (simulating tail prefill + decode + media offset advance).
            qsa.mediaPositionOffset = 19
            let k2 = MLXArray.full([1, 2, 4, 4], values: MLXArray(Float(99))).asType(.bfloat16)
            let idx2 = MLXArray.full([1, 4, 6], values: MLXArray(Float(99))).asType(.bfloat16)
            _ = qsa.updateIndexerKeys(idx2)
            _ = qsa.update(keys: k2, values: k2)
            mamba.offset = 12
            mamba.state = [MLXArray([Float(999), Float(12)]).reshaped(1, 1, 2)]
            MLX.eval(cache)

            let materialized = try #require(checkpoint.materialize(from: cache, owned: false))
            let qsaView = try #require(materialized[1] as? QSAKVCache)
            #expect(qsaView.isPrefixView)
            #expect(qsaView.offset == 8)
            #expect(qsaView.mediaPositionOffset == 7)
            #expect(qsaView.indexerKeys?.dim(1) == 8)
            #expect(materialized.map { $0.state.map { $0.asType(.float32).asArray(Float.self) } } == expectedAt8)

            // Verify strided DiskCache write-behind round-trip with zero-copy QSA prefixView.
            let dir = FileManager.default.temporaryDirectory
                .appendingPathComponent("vmlx-qsa-hybrid-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let disk = DiskCache(cacheDir: dir, maxSizeBytes: 50 * Self.mib, modelKey: "qsa-hybrid")
            disk.writeBehind = true
            let serialized = TQDiskSerializer.serialize(
                cache: materialized, ssmStates: nil, preserveStandardKVStorageDType: true)
            disk.store(tokens: Array(1 ... 8), arrays: serialized)
            #expect(disk.waitForPendingWrites(timeout: 10))

            let reopened = DiskCache(cacheDir: dir, maxSizeBytes: 50 * Self.mib, modelKey: "qsa-hybrid")
            let restoredArrays = try #require(reopened.fetch(tokens: Array(1 ... 8)))
            var restored: [KVCache] = [MambaCache(), QSAKVCache(requiringMediaPositionOffset: true)]
            #expect(restoreFromDiskArrays(restoredArrays, into: &restored) == 8)
            #expect((restored[1] as? QSAKVCache)?.mediaPositionOffset == 7)
            #expect(restored.map { $0.state.map { $0.asType(.float32).asArray(Float.self) } } == expectedAt8)
        }
    }

    @Test("AdaptivePrefillChunker preserves 512-token chunks up to 64K for hybrid sparse-global models on 16 GB")
    func adaptiveChunkerHybridSparseGlobalOn16GB() {
        let active16 = Int(9.75 * Double(Self.gib))
        let ws16 = Int(10.67 * Double(Self.gib))
        // Emulate 16 GB tight headroom via working-set delta using a hybrid 40-layer (10 global) topology.
        var hybridCache: [any KVCache] = (0 ..< 30).map { _ in MambaCache() }
        hybridCache.append(contentsOf: (0 ..< 10).map { _ in QSAKVCache() })
        let savedActive = active16
        // Construct chunker directly with tightWorkingSetHeadroom active when headroom < 2 GiB
        // (test both dense and hybrid by passing activeBytes near the real working set).
        let nearWS = max(0, MLXAllocatorPolicy.recommendedWorkingSetBytes - 800 * Self.mib)
        let hybrid16 = AdaptivePrefillChunker(
            requestedStep: 2048, cache: hybridCache, isMetal3: false, activeBytes: nearWS, enabled: true)
        #expect(hybrid16.contextBoundedStep(pastTokens: 0) == 512)
        #expect(hybrid16.contextBoundedStep(pastTokens: 16_384) == 512)
        #expect(hybrid16.contextBoundedStep(pastTokens: 32_768) == 512)
        #expect(hybrid16.contextBoundedStep(pastTokens: 65_536) == 256)

        let dense16 = AdaptivePrefillChunker(
            requestedStep: 2048, layerCount: 40, fullAttentionLayerCount: 40,
            isMetal3: false, activeBytes: nearWS, enabled: true)
        #expect(dense16.contextBoundedStep(pastTokens: 4_096) == 256)
        #expect(dense16.contextBoundedStep(pastTokens: 8_192) == 128)

        // Spacious host (plenty of headroom): full 2048 untouched below 32K.
        let hybridSpacious = AdaptivePrefillChunker(
            requestedStep: 2048, cache: hybridCache, isMetal3: false, activeBytes: 0, enabled: true)
        if MLXAllocatorPolicy.recommendedWorkingSetBytes >= 2 * Self.gib {
            #expect(hybridSpacious.contextBoundedStep(pastTokens: 16_384) == 2048)
        }
        _ = (savedActive, ws16)
    }

    @Test("Tight-quota multi-turn SSD cache eviction preserves active conversation tip and cleans staged files off-lock")
    func tightQuotaEvictionPreservesActiveChainTip() throws {
        let lock = lockSerializedMLXTest()
        defer { lock.unlock() }
        try Device.withDefaultDevice(.cpu) {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("vmlx-tight-quota-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }

            // Measure one 128-token hybrid QSA+Mamba checkpoint size, then set the
            // combined SSD cap to ~2.5x one entry so every turn past turn 2 triggers
            // real quota eviction while the active chain grows across tool calls.
            func makeHybridCache(tokens: Int, seed: Float) -> [KVCache] {
                let mamba = MambaCache()
                mamba.offset = tokens
                mamba.state = [MLXArray.full([1, 4, 64], values: MLXArray(seed)).asType(.float32)]
                let qsa = QSAKVCache(requiringMediaPositionOffset: true)
                qsa.mediaPositionOffset = 0
                let k = MLXArray.full([1, 2, tokens, 64], values: MLXArray(seed)).asType(.bfloat16)
                let v = k + 1
                let idx = MLXArray.full([1, tokens, 32], values: MLXArray(seed)).asType(.bfloat16)
                _ = qsa.updateIndexerKeys(idx)
                _ = qsa.update(keys: k, values: v)
                MLX.eval(mamba, qsa)
                return [mamba, qsa]
            }

            let probe = TQDiskSerializer.serialize(
                cache: makeHybridCache(tokens: 128, seed: 1), ssmStates: nil,
                preserveStandardKVStorageDType: true)
            let oneEntryBytes = probe.values.reduce(0) { $0 + $1.nbytes }
            let tightCap = max(128 * 1024, oneEntryBytes * 3)

            var cfg = CacheCoordinatorConfig(
                usePagedCache: false,
                enableDiskCache: true,
                diskCacheMaxGB: Float(tightCap) / Float(1_073_741_824),
                diskCacheDir: root,
                modelKey: "raptor-tight-quota")
            cfg.diskWriteBehind = true
            let coord = CacheCoordinator(config: cfg)
            coord.setHybrid(true, requiresRecurrentSSMCompanion: true, requiresSeparateRecurrentPayload: false)

            // Store an older idle chat first, then grow an active 5-turn agentic chain.
            let oldChatTokens = Array(1_000 ..< 1_128)
            coord.storeAfterGeneration(
                promptTokens: oldChatTokens, perLayerData: [], ssmStates: nil,
                cache: makeHybridCache(tokens: 128, seed: 0.5),
                chainId: "old-chat", isResumeBoundary: true)
            #expect(coord.waitForPendingDiskWrites(timeout: 10))

            var latestTokens: [Int] = []
            for turn in 1 ... 5 {
                let len = 64 * turn
                let tokens = Array(1 ... len)
                latestTokens = tokens
                coord.storeAfterGeneration(
                    promptTokens: tokens, perLayerData: [], ssmStates: nil,
                    cache: makeHybridCache(tokens: len, seed: Float(turn)),
                    chainId: "active-tool-loop", isResumeBoundary: true)
                #expect(coord.waitForPendingDiskWrites(timeout: 10))
                // Active chain tip MUST remain immediately restorable on every turn despite eviction!
                let restored = coord.diskCache?.fetch(tokens: tokens)
                #expect(restored != nil, "active tip at turn \(turn) (\(len) tokens) must survive tight quota eviction")
            }

            let stats = try #require(coord.snapshotStats().diskStats)
            #expect(stats.evictions > 0, "tight quota must have exercised eviction")
            #expect(coord.diskCache?.fetch(tokens: latestTokens) != nil)
            // No leftover `.evict.rm` files after off-lock unlinks complete.
            let files = (try? FileManager.default.contentsOfDirectory(atPath: root.path)) ?? []
            #expect(!files.contains { $0.hasSuffix(".evict.rm") })
        }
    }

    @Test("Module.update(modules:) clears optional @ModuleInfo vision tower without fatalError")
    func moduleUpdateClearsOptionalVisionTower() throws {
        final class HostModel: Module {
            @ModuleInfo(key: "visual") var visionModel: Linear?
            override init() {
                self._visionModel.wrappedValue = Linear(4, 4, bias: false)
                super.init()
            }
        }
        let model = HostModel()
        #expect(model.visionModel != nil)
        try model.update(modules: ModuleChildren(values: ["visual": .none]))
        #expect(model.visionModel == nil)
    }
}
