// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Wave 10B SSD 4K-Block Eviction, Fast Batch Resident Loader & Bonsai 1.75b Expansion", .serialized)
struct Wave10BSSDEvictionAndFastLoadTests {

    @Test("4K-block SSD cache bytes are accounted in usageBytes, DiskCacheVolumeSnapshot, quotaEntries, and oldest eviction")
    func testBlockStoreQuotaAccountingAndOldestEviction() throws {
        try MLXMetalTestLock.withLock {
            let tmpRoot = FileManager.default.temporaryDirectory
                .appendingPathComponent("wave10b-block-quota-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: tmpRoot, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tmpRoot) }

            let cache = DiskCache(cacheDir: tmpRoot, maxSizeGB: 1.0, modelKey: "test-model")
            cache.blockDeduplicationTokens = 256

            func makeKV(seqLen: Int, seed: UInt64) -> [String: MLXArray] {
                MLXRandom.seed(seed)
                return [
                    "kv_0_keys": (MLXRandom.normal([1, 4, seqLen, 64]) * 0.5).asType(.float16),
                    "kv_0_values": (MLXRandom.normal([1, 4, seqLen, 64]) * 0.5).asType(.float16),
                ]
            }

            // Entry 1 (oldest, chain A): 530 tokens -> 2 blocks (0..255, 256..511) + 18-tok tail
            let tokA1 = Array(1 ... 530)
            let kvA1 = makeKV(seqLen: 530, seed: 1001)
            cache.store(tokens: tokA1, arrays: kvA1, enforceQuota: false, allowWriteBehind: false)

            // Entry 2 (chain A turn 2, shares blocks 0 & 1 with Entry 1!): 790 tokens -> 3 blocks + 22-tok tail
            let tokA2 = Array(1 ... 790)
            let kvA2 = [
                "kv_0_keys": concatenated([kvA1["kv_0_keys"]!, MLXArray.zeros([1, 4, 260, 64], dtype: .float16)], axis: 2),
                "kv_0_values": concatenated([kvA1["kv_0_values"]!, MLXArray.zeros([1, 4, 260, 64], dtype: .float16)], axis: 2),
            ]
            cache.store(tokens: tokA2, arrays: kvA2, enforceQuota: false, allowWriteBehind: false)

            // Entry 3 (independent chain B): 530 tokens -> 2 distinct blocks + 18-tok tail
            let tokB1 = Array(10_001 ... 10_530)
            let kvB1 = makeKV(seqLen: 530, seed: 2002)
            cache.store(tokens: tokB1, arrays: kvB1, enforceQuota: false, allowWriteBehind: false)

            #expect(cache.blockStoreHits >= 2, "Turn 2 should reuse first two 64-token blocks")
            let blocksDir = tmpRoot.appendingPathComponent(DiskCacheBlockStore.blocksDirectoryName, isDirectory: true)
            let blockFilesBefore = (try? FileManager.default.contentsOfDirectory(atPath: blocksDir.path)) ?? []
            #expect(blockFilesBefore.count == 5, "Expected 3 blocks for chain A + 2 blocks for chain B")

            let blockDiskBytes = blockFilesBefore.reduce(Int64(0)) { acc, name in
                let sz = (try? FileManager.default.attributesOfItem(
                    atPath: blocksDir.appendingPathComponent(name).path)[.size] as? NSNumber)?.int64Value ?? 0
                return acc + sz
            }
            #expect(blockDiskBytes > 0)

            // 1) usageBytes() and DiskCacheVolumeSnapshot.read MUST include kv_blocks bytes!
            let usage = cache.usageBytes()
            #expect(usage >= blockDiskBytes, "usageBytes (\(usage)) must include block bytes (\(blockDiskBytes))")
            let snap = DiskCacheVolumeSnapshot.read(directory: tmpRoot)
            let snapOwnBytes = try #require(snap.ownBytes)
            #expect(snapOwnBytes >= blockDiskBytes, "Volume snapshot ownBytes (\(snapOwnBytes)) must include blocks")

            // 2) quotaEntries() proportional block accounting MUST conserve total usageBytes()!
            let qEntries = cache.quotaEntries()
            #expect(qEntries.count == 3)
            let sumQuotaBytes = qEntries.reduce(Int64(0)) { $0 + $1.bytes }
            #expect(sumQuotaBytes == usage, "sum(quotaEntries.bytes)=\(sumQuotaBytes) must equal usageBytes=\(usage)")

            // 3) Evicting oldest entry (A1) MUST preserve shared blocks 0 & 1 so A2 still restores cleanly!
            let sortedOldest = qEntries.sorted { $0.createdAt < $1.createdAt }
            let oldestHash = sortedOldest[0].hash
            let removed = cache.removeQuotaEntries(hashes: [oldestHash])
            #expect(removed.contains(oldestHash))

            // A2 MUST still fetch cleanly from disk (shared blocks 0 & 1 preserved!).
            let fetchedA2 = cache.fetch(tokens: tokA2)
            #expect(fetchedA2 != nil, "Active chain A2 must still restore after older A1 is evicted")

            // Evicting independent chain B1 MUST delete its 2 unreferenced blocks from blocks/.
            let b1Hash = sortedOldest[2].hash
            _ = cache.removeQuotaEntries(hashes: [b1Hash])
            let blockFilesAfterB1 = (try? FileManager.default.contentsOfDirectory(atPath: blocksDir.path)) ?? []
            #expect(blockFilesAfterB1.count == 3, "B1's 2 unreferenced blocks should be removed; A2's 3 kept")

            // 4) sweepUnpublishedAndIncompleteFiles MUST clean dead .partial-* and truncated files in blocks/.
            let deadPartial = blocksDir.appendingPathComponent(
                String(repeating: "b", count: 64) + ".partial-1a2b3c4d.safetensors")
            let truncatedBlock = blocksDir.appendingPathComponent(
                String(repeating: "a", count: 64) + ".safetensors")
            try Data("partial".utf8).write(to: deadPartial)
            try Data([0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7B]).write(to: truncatedBlock)
            let pastDate = Date().addingTimeInterval(-3600)
            try FileManager.default.setAttributes([.modificationDate: pastDate], ofItemAtPath: deadPartial.path)
            DiskCache.sweepUnpublishedAndIncompleteFiles(in: tmpRoot, unpublishedGuardAge: 60)
            #expect(!FileManager.default.fileExists(atPath: deadPartial.path))
            #expect(!FileManager.default.fileExists(atPath: truncatedBlock.path))
        }
    }

    @Test("Batch streaming ResidentSafetensorsReader matches MLX.loadArrays bit-for-bit across tiny, strided, and >4MiB tensors")
    func testBatchResidentSafetensorsReaderParity() throws {
        #if canImport(Darwin)
            try MLXMetalTestLock.withLock {
                let tmpDir = FileManager.default.temporaryDirectory
                    .appendingPathComponent("wave10b-resident-batch-\(UUID().uuidString)", isDirectory: true)
                try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: tmpDir) }

                let shardURL = tmpDir.appendingPathComponent("model-00001-of-00001.safetensors")
                MLXRandom.seed(10200)
                var expected: [String: MLXArray] = [:]
                // 600 small unaligned tensors (simulating multi-thousand-tensor JANGHT/MoE shard)
                for i in 0 ..< 600 {
                    let dim = 3 + (i % 19)
                    expected[String(format: "small_%04d.scale", i)] =
                        (MLXRandom.normal([dim]) * 0.5).asType(.float16)
                    expected[String(format: "small_%04d.weight", i)] =
                        MLXRandom.randInt(low: 0, high: 1_000_000, [4, 7]).asType(.uint32)
                }
                // One large tensor > 4 MiB streaming window (~5.5 MiB) to test aligned interior zero-copy pread!
                expected["large.weight"] = MLXRandom.randInt(low: 0, high: 1_000_000, [1400, 1024]).asType(.uint32)
                // Trailing small tensors after the large tensor
                for i in 0 ..< 50 {
                    expected[String(format: "tail_%03d.bias", i)] =
                        (MLXRandom.normal([13]) * 0.25).asType(.bfloat16)
                }

                eval(Array(expected.values))
                try save(arrays: expected, metadata: ["format": "mlx"], url: shardURL)

                let (loaded, meta) = try ResidentSafetensorsReader.load(
                    url: shardURL, excludingKeys: ["small_0007.scale"])
                #expect(meta["format"] == "mlx")
                #expect(loaded["small_0007.scale"] == nil)
                #expect(loaded.count == expected.count - 1)

                for (name, got) in loaded {
                    let want = try #require(expected[name])
                    #expect(got.shape == want.shape && got.dtype == want.dtype)
                    let eq = MLX.all(got .== want).item(Bool.self)
                    #expect(eq, "Tensor \(name) diverged in batch resident reader")
                }
            }
        #endif
    }

    @Test("Bonsai 2.5 ternary_packed_26b v2 Metal expansion matches CPU reference and rejects noncanonical bytes")
    func testJangTernaryPackedV2ExpansionAndValidation() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                // Non-256-multiple word count (37 rows * 3 groups * 8 words = 888 words -> partial 4th TG!)
                let rows = 37, groups = 3
                var rawBytes = [UInt8](repeating: 0, count: rows * groups * 26)
                for r in 0 ..< rows {
                    for g in 0 ..< groups {
                        let base = (r * groups + g) * 26
                        for b in 0 ..< 25 {
                            rawBytes[base + b] = UInt8((r * 31 + g * 17 + b * 13) % 243)
                        }
                        rawBytes[base + 25] = UInt8((r * 7 + g * 5) % 27)
                    }
                }
                let packed = MLXArray(rawBytes, [rows, groups * 26])
                let scales = MLXArray.ones([rows, groups], dtype: .float16) * MLXArray(Float16(0.25))

                let (words, outScales, biases) = try expandJangTernaryPacked(packed, scales: scales)
                eval(words, outScales, biases)
                #expect(words.shape == [rows, groups * 8])
                #expect(MLX.all(biases .== -scales).item(Bool.self))

                // Verify first and last row bit-for-bit against CPU base-3 decode.
                let hostWords = words.asArray(UInt32.self)
                let powers: [Int] = [1, 3, 9, 27, 81]
                for r in [0, rows - 1] {
                    for g in 0 ..< groups {
                        let base = (r * groups + g) * 26
                        for w in 0 ..< 8 {
                            var expectedWord: UInt32 = 0
                            for lane in 0 ..< 16 {
                                let code = w * 16 + lane
                                let bVal = Int(rawBytes[base + code / 5])
                                let trit = UInt32((bVal / powers[code % 5]) % 3)
                                expectedWord |= trit << UInt32(2 * lane)
                            }
                            let gotWord = hostWords[(r * groups + g) * 8 + w]
                            #expect(gotWord == expectedWord, "r=\(r) g=\(g) w=\(w)")
                        }
                    }
                }

                // Inject one noncanonical byte in the partial last TG -> MUST throw!
                var badBytes = rawBytes
                badBytes[badBytes.count - 1] = 27 // tail byte > 26
                let badPacked = MLXArray(badBytes, [rows, groups * 26])
                #expect(throws: Error.self) {
                    _ = try expandJangTernaryPacked(badPacked, scales: scales)
                }
            }
        #endif
    }

    @Test("JANGHHeaderAdapter fast JSON key validation catches plain and escaped duplicate keys")
    func testJANGHHeaderAdapterFastValidateJSON() throws {
        let validJSON = Data(#"{"dtype":"U32","shape":[16,32],"data_offsets":[0,2048]}"#.utf8)
        _ = try JANGHHeaderAdapter.validateJSON(validJSON)

        let dupPlain = Data(#"{"a":1,"b":2,"a":3}"#.utf8)
        #expect(throws: Error.self) {
            _ = try JANGHHeaderAdapter.validateJSON(dupPlain)
        }

        let dupEscaped = Data(#"{"a":1,"\u0061":2}"#.utf8)
        #expect(throws: Error.self) {
            _ = try JANGHHeaderAdapter.validateJSON(dupEscaped)
        }
    }
}
