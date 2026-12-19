// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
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
}
