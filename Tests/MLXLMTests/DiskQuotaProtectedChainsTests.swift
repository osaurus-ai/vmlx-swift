import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Disk quota planner & eviction: protected interactive chains", .serialized)
struct DiskQuotaProtectedChainsTests {

    @Test
    func subagentEvictsOlderSubagentNotOlderProtectedMainChat() {
        // Main chat is older than Subagent B (because main chat spawned subagents
        // and waited), yet subagent C filling the cap must evict Subagent B,
        // NOT the user's active main chat.
        let rows = [
            row("main-tip", tokens: 40_000, bytes: 400, recency: 100, chain: "main-A", resume: true),
            row("sub-b-tip", tokens: 12_000, bytes: 350, recency: 105, chain: "sub-B", resume: true),
            row("sub-c-tip", tokens: 10_000, bytes: 300, recency: 110, chain: "sub-C", resume: true),
        ]
        let plan = DiskQuotaPlanner.plan(
            rows: rows, capBytes: 1_000, activeChain: "sub-C", protectedChains: ["main-A"])
        #expect(plan.evict == ["sub-b-tip"])
        #expect(plan.totalAfter == 700)
        #expect(plan.event == nil)
    }

    @Test
    func subagentYieldsOwnTipBeforeProtectedMainChatTipAndFallback() {
        // Even if no other cold rows remain, a non-protected subagent write must
        // yield its own snapshot before displacing the protected main chat's
        // post-answer tip or history-boundary fallback.
        let rows = [
            row("main-fallback", tokens: 38_000, bytes: 380, recency: 100, chain: "main-A", resume: true),
            row("main-post", tokens: 40_000, bytes: 400, recency: 101, chain: "main-A", resume: true, post: true),
            row("sub-tip", tokens: 15_000, bytes: 350, recency: 120, chain: "sub-B", resume: true),
        ]
        let plan = DiskQuotaPlanner.plan(
            rows: rows, capBytes: 1_000, activeChain: "sub-B", protectedChains: ["main-A"])
        #expect(plan.evict == ["sub-tip"])
        #expect(plan.totalAfter == 780)
        #expect(plan.event?.kind == .activeChainTrimmed)
    }

    @Test
    func unownedAPIWriteNeverDisplacesProtectedMainChatTip() {
        // HTTP/API traffic without a session chainId (nil) must evict its own
        // solo rows rather than forcing a cold prefill in the active main chat.
        let rows = [
            row("main-tip", tokens: 32_000, bytes: 600, recency: 10, chain: "main-A", resume: true),
            row("http-1", tokens: 8_000, bytes: 300, recency: 20, chain: nil, resume: false),
            row("http-2", tokens: 9_000, bytes: 300, recency: 30, chain: nil, resume: false),
        ]
        let plan = DiskQuotaPlanner.plan(
            rows: rows, capBytes: 1_000, activeChain: nil, protectedChains: ["main-A"])
        #expect(plan.evict == ["http-1"])
        #expect(plan.totalAfter == 900)
        #expect(!plan.evict.contains("main-tip"))

        // Even tighter cap where both HTTP rows must go to keep main-tip:
        let tight = DiskQuotaPlanner.plan(
            rows: rows, capBytes: 650, activeChain: nil, protectedChains: ["main-A"])
        #expect(tight.evict == ["http-1", "http-2"])
        #expect(tight.totalAfter == 600)
        #expect(!tight.evict.contains("main-tip"))
    }

    @Test
    func protectedMainChatNeverPaysForLowWatermarkHysteresis() {
        // Cap = 1000, low watermark = 900. Total = 1020.
        // Evicting only the 100-byte unprotected cold row drops total to 920
        // (<= cap, > low). The protected main chat's superseded row must NOT be
        // spent just to chase the 900-byte low watermark.
        let rows = [
            row("main-old", tokens: 10_000, bytes: 200, recency: 10, chain: "main-A", resume: true),
            row("main-tip", tokens: 20_000, bytes: 420, recency: 11, chain: "main-A", resume: true),
            row("cold-old", tokens: 5_000, bytes: 100, recency: 5, chain: "closed-Z", resume: true),
            row("cold-tip", tokens: 8_000, bytes: 100, recency: 6, chain: "closed-Z", resume: true),
            row("sub-tip", tokens: 6_000, bytes: 200, recency: 20, chain: "sub-B", resume: true),
        ]
        let plan = DiskQuotaPlanner.plan(
            rows: rows, capBytes: 1_000, activeChain: "sub-B", protectedChains: ["main-A"])
        #expect(plan.evict == ["cold-old"])
        #expect(plan.totalAfter == 920)
        #expect(!plan.evict.contains("main-old"))
        #expect(!plan.evict.contains("main-tip"))
    }

    @Test
    func activeProtectedChatPreservesPriorOrderAndProtectsSecondOpenChatOverCold() {
        let rows = [
            row("closed-tip", tokens: 10_000, bytes: 300, recency: 50, chain: "closed-C", resume: true),
            row("tab2-tip", tokens: 12_000, bytes: 300, recency: 10, chain: "main-B", resume: true),
            row("tab1-tip", tokens: 20_000, bytes: 500, recency: 100, chain: "main-A", resume: true),
        ]
        let plan = DiskQuotaPlanner.plan(
            rows: rows, capBytes: 900, activeChain: "main-A",
            protectedChains: ["main-A", "main-B"])
        // Closed chat is more recent than tab2, yet tab2 is protected so closed-C goes first.
        #expect(plan.evict == ["closed-tip"])
        #expect(plan.totalAfter == 800)
    }

    @Test
    func coordinatorEndToEndProtectsMainChatUnderSubagentFlood() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("vmlx-protected-chain-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer {
            CacheCoordinator.setProtectedChains([])
            try? FileManager.default.removeItem(at: root)
        }

        // First measure one payload's on-disk size, then configure cap to hold
        // ~2 payloads so flooding 3 subagent chains triggers quota eviction.
        let payloadA: [String: MLXArray] = [
            "k0": MLXArray.zeros([1, 2, 128, 64], dtype: .float16),
            "v0": MLXArray.zeros([1, 2, 128, 64], dtype: .float16),
        ]
        MLX.eval(Array(payloadA.values))

        let probeCoord = CacheCoordinator(
            config: CacheCoordinatorConfig(
                usePagedCache: false,
                enableDiskCache: true,
                diskCacheMaxGB: 1.0,
                diskCacheDir: root,
                modelKey: "test-model"))
        let mainTokens = Array(1...32)
        probeCoord.storePersistentBoundary(
            tokens: mainTokens,
            diskArrays: payloadA,
            ssmStates: nil,
            chainId: "main-chat-1",
            isResumeBoundary: true)
        probeCoord.diskCache?.waitForPendingWrites()

        let singleSize = try #require(probeCoord.diskCache?.usageBytes())
        try #require(singleSize > 0)
        // Tight cap: fits ~2.2 snapshots (main chat + 1 subagent, NOT main + 2 subagents).
        let capBytes = Int(singleSize * 2 + singleSize / 5)
        probeCoord.updateDiskCap(bytes: capBytes)

        CacheCoordinator.setProtectedChains(["main-chat-1"])

        // Flood 4 distinct subagent chains with newer timestamps than main-chat-1.
        for idx in 1...4 {
            let subTokens = Array((1000 * idx)...(1000 * idx + 31))
            probeCoord.storePersistentBoundary(
                tokens: subTokens,
                diskArrays: payloadA,
                ssmStates: nil,
                chainId: "subagent-\(idx)",
                isResumeBoundary: true)
            probeCoord.diskCache?.waitForPendingWrites()
        }

        // Main chat MUST still have a 100% hit on disk!
        let mainHit = probeCoord.diskCache?.fetch(tokens: mainTokens)
        #expect(mainHit != nil, "Protected main chat snapshot was evicted by subagent flood")
        let usageAfter = try #require(probeCoord.diskCache?.usageBytes())
        #expect(usageAfter <= Int64(capBytes))
    }

    @Test
    func batchedRemoveQuotaEntriesDeletesAcrossMultipleChunksCleanly() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("vmlx-batched-evict-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let cache = DiskCache(cacheDir: root, maxSizeGB: 1.0, modelKey: "batch-test")
        let tiny: [String: MLXArray] = ["k0": MLXArray([Float16(1), Float16(2), Float16(3), Float16(4)])]
        MLX.eval(Array(tiny.values))

        // Write 80 entries (> 2 batches of 32) synchronously so all land on disk.
        let count = 80
        for i in 0..<count {
            cache.store(
                tokens: [100 + i, 200 + i],
                arrays: tiny,
                enforceQuota: false,
                chainId: "chain-\(i)",
                allowWriteBehind: false)
        }
        let allEntries = cache.quotaEntries()
        #expect(allEntries.count == count)

        // Evict 70 of them (> 2 chunks of 32) in one removeQuotaEntries call.
        let victimHashes = Set(allEntries.prefix(70).map(\.hash))
        let removed = cache.removeQuotaEntries(hashes: victimHashes)
        #expect(removed == victimHashes)
        #expect(cache.quotaEntries().count == count - 70)

        // Confirm every victim file is physically unlinked from disk.
        for hash in victimHashes {
            let url = root.appendingPathComponent("\(hash).safetensors")
            #expect(!FileManager.default.fileExists(atPath: url.path))
        }
    }

    private func row(
        _ id: String,
        tokens: Int,
        bytes: Int64,
        recency: Double,
        chain: String?,
        resume: Bool = false,
        post: Bool = false,
        stable: Bool = false,
        checkpoint: Bool = false
    ) -> QuotaRow {
        QuotaRow(
            id: id,
            tokenCount: tokens,
            bytes: bytes,
            recency: recency,
            isStableRoot: stable,
            isResumeBoundary: resume,
            isPostAnswer: post,
            isCanonicalCheckpoint: checkpoint,
            chainId: chain,
            isLegacyCompanion: false)
    }
}
