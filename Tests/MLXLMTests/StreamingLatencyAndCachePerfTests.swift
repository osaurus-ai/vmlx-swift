// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXHuggingFace
import Testing
import VMLXHub
@testable import VMLXTokenizers
@testable import MLXLMCommon

@Suite("Streaming latency, hybrid RAM cache, and tokenization cache parity")
struct StreamingLatencyAndCachePerfTests {

    private static func makeByteLevelFixture() throws -> PreTrainedTokenizer {
        var bytes = Array(33...126) + Array(161...172) + Array(174...255)
        var scalars = bytes
        var extra = 0
        for byte in 0...255 where !bytes.contains(byte) {
            bytes.append(byte)
            scalars.append(256 + extra)
            extra += 1
        }
        var vocab: [String: Int] = [:]
        for (byte, scalar) in zip(bytes, scalars) {
            vocab[String(Unicode.Scalar(scalar)!)] = byte
        }
        let words = [
            "Paris", "Ġis", "Ġthe", "Ġcapital", "Ġof", "ĠFrance", ".",
            "ĠIt", "Ġsits", "Ġalong", "Ġthe", "ĠSeine", "ĠRiver", "Ġin",
            "Ġnorthern", "ĠEurope", "Ġand", "Ġhosts", "Ġmany", "Ġmuseums",
        ]
        var nextId = 260
        for w in words where vocab[w] == nil {
            vocab[w] = nextId
            nextId += 1
        }
        let config: [NSString: Any] = [
            "tokenizer_class": "GPT2Tokenizer",
            "clean_up_tokenization_spaces": false,
        ]
        let data: [NSString: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": []] as [String: Any],
            "pre_tokenizer": [
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true,
            ] as [String: Any],
            "decoder": ["type": "ByteLevel"] as [String: Any],
            "added_tokens": [
                ["id": 256, "content": "<|im_start|>", "special": true] as [String: Any],
                ["id": 257, "content": "<|im_end|>", "special": true] as [String: Any],
                ["id": 258, "content": "<think>", "special": true] as [String: Any],
                ["id": 259, "content": "</think>", "special": true] as [String: Any],
            ],
        ]
        return try PreTrainedTokenizer(tokenizerConfig: Config(config), tokenizerData: Config(data))
    }

    @Test("Thinking-off ByteLevel stream emits first delta on token 1 and ~1:1 deltas across 16 tokens")
    func thinkingOffStreamsFirstDeltaImmediatelyAndOneToOne() throws {
        let upstream = try Self.makeByteLevelFixture()
        let tokenizer = #adaptHuggingFaceTokenizer(upstream)
        #expect(tokenizer.incrementalByteLevelDecoder != nil)

        let tokenStrings = [
            "Paris", "Ġis", "Ġthe", "Ġcapital", "Ġof", "ĠFrance", ".",
            "ĠIt", "Ġsits", "Ġalong", "Ġthe", "ĠSeine", "ĠRiver", "Ġin",
            "Ġnorthern", "ĠEurope",
        ]
        let tokenIds = try tokenStrings.map { try #require(upstream.convertTokenToId($0)) }

        var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        var parser = ReasoningParser(
            startTag: "<think>",
            endTag: "</think>",
            startInReasoning: false,
            preservesQwenToolCallPayloads: true)
        var stopMatcher = StopStringMatcher(stopStrings: [
            "<｜end▁of▁sentence｜>",
            "<｜end▁of▁sentence>",
            "<｜end▁of▁sent",
        ])

        var deltas: [String] = []
        var firstDeltaAtToken: Int? = nil

        func feedContent(_ text: String, atToken step: Int?) {
            switch stopMatcher.feed(text) {
            case .streaming(let out) where !out.isEmpty:
                if firstDeltaAtToken == nil { firstDeltaAtToken = step }
                deltas.append(out)
            case .stopped(let out) where !out.isEmpty:
                if firstDeltaAtToken == nil { firstDeltaAtToken = step }
                deltas.append(out)
            default:
                break
            }
        }

        for (index, id) in tokenIds.enumerated() {
            detokenizer.append(token: id)
            if let chunk = detokenizer.next() {
                for seg in parser.feed(chunk) {
                    if case .content(let c) = seg { feedContent(c, atToken: index + 1) }
                }
            }
        }
        if let tail = detokenizer.flush() {
            for seg in parser.feed(tail) {
                if case .content(let c) = seg { feedContent(c, atToken: nil) }
            }
        }
        for seg in parser.flush() {
            if case .content(let c) = seg { feedContent(c, atToken: nil) }
        }
        let stopTail = stopMatcher.flush()
        if !stopTail.isEmpty { deltas.append(stopTail) }

        #expect(firstDeltaAtToken == 1, "First content delta must arrive on token 1, not after 53 held chars")
        #expect(deltas.count >= tokenIds.count, "Expected ~1:1 content deltas (\(deltas.count) vs \(tokenIds.count))")
        #expect(deltas.joined() == "Paris is the capital of France. It sits along the Seine River in northern Europe")
    }

    @Test("ReasoningParser exact-prefix holdback streams ordinary prose immediately while catching split tags")
    func reasoningParserExactPrefixHoldback() {
        var parser = ReasoningParser(
            startTag: "<think>",
            endTag: "</think>",
            startInReasoning: false,
            preservesQwenToolCallPayloads: true,
            stripsTemplateSeparators: true)

        // Ordinary prose with no '<' or '\n' emits 100% immediately on the first feed.
        let segs1 = parser.feed("Hello world")
        #expect(segs1 == [.content("Hello world")])

        // Split `<think>` across chunks is held without leaking `<th`.
        let segs2 = parser.feed(" before <th")
        #expect(segs2 == [.content(" before ")])

        let segs3 = parser.feed("ink>inner thought\n</thi")
        #expect(segs3 == [.reasoning("inner thought")])

        let segs4 = parser.feed("nk>\nafter")
        #expect(segs4 == [.content("after")])

        // Split `<tool_call>` stays protected verbatim for downstream ToolCallProcessor.
        let segs5 = parser.feed(" done <tool_")
        #expect(segs5 == [.content(" done ")])

        let segs6 = parser.feed("call>{\"name\":\"t\"}")
        #expect(segs6.allSatisfy { if case .content = $0 { return true }; return false })
        #expect(segs6.map { if case .content(let s) = $0 { return s }; return "" }.joined() == "<tool_call>{\"name\":\"t\"}")
        #expect(parser.flush().isEmpty)
    }

    @Test("Hybrid CacheCoordinator with residentEntryBytes serves non-block-aligned boundaries from RAM")
    func hybridCoordinatorResidentRAMTierHitsNonBlockAlignedBoundary() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("vmlx-hybrid-ram-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        var config = CacheCoordinatorConfig(
            usePagedCache: true,
            enableDiskCache: true,
            pagedBlockSize: 16,
            maxCacheBlocks: 64,
            diskCacheMaxGB: 1,
            diskCacheDir: dir,
            ssmMaxEntries: 8,
            modelKey: "hybrid-ram-fixture"
        )
        config.residentEntryBytes = 64 * 1024 * 1024
        config.diskWriteBehind = false

        let coordinator = CacheCoordinator(config: config)
        // Before hybrid flip, pure-attention uses pagedCache and keeps disk resident budget at 0.
        #expect(coordinator.diskCache?.residentByteBudget == 0)

        // After hybrid flip (MambaCache native v2), exact-boundary resident RAM tier activates.
        coordinator.setHybrid(
            true,
            requiresRecurrentSSMCompanion: true,
            requiresSeparateRecurrentPayload: false)
        #expect(coordinator.usesExactBoundaryResidentRAMTier)
        #expect(coordinator.diskCache?.residentByteBudget == 64 * 1024 * 1024)

        // Non-block-aligned prompt length (17 tokens, NOT a multiple of 16).
        let tokens = Array(100..<117)
        let kv = KVCacheSimple()
        _ = kv.update(
            keys: MLXArray.ones([1, 2, 17, 4], dtype: .float16),
            values: MLXArray.ones([1, 2, 17, 4], dtype: .float16))
        let mamba = MambaCache()
        mamba[0] = MLXArray.ones([1, 4, 8], dtype: .float16)
        mamba[1] = MLXArray.ones([1, 2, 4, 4], dtype: .float16)
        mamba.offset = 17
        MLX.eval(kv.state + mamba.state)

        // Exact-boundary resident RAM tier must extract SSM state directly
        // without triggering full-prompt SSM re-derivation (even when > pagedBlockSize).
        let directSSM = exactBoundarySSMStatesFromSnapshotIfSufficient(
            coordinator: coordinator,
            snapshot: [kv, mamba],
            tokenCount: tokens.count)
        #expect(directSSM != nil)
        #expect((directSSM?.count ?? 0) >= 2)

        coordinator.storeAfterGeneration(
            promptTokens: tokens,
            perLayerData: [],
            ssmStates: nil,
            cache: [kv, mamba])

        let fetched = coordinator.fetch(tokens: tokens + [999, 1000])
        switch fetched {
        case .hit(let matched, let remaining, let detail, _, _, let diskArrays):
            #expect(matched == 17)
            #expect(remaining == [999, 1000])
            #expect(detail == .memory)
            #expect(diskArrays != nil)
        case .miss:
            Issue.record("Expected exact-boundary in-RAM .memory hit for 17-token hybrid prefix")
        }
        #expect((coordinator.diskCache?.residentStats.hits ?? 0) >= 1)
    }

    @Test("PreTrainedTokenizer section cache preserves exact token parity across unicode edge cases")
    func sectionCachePreservesExactParity() throws {
        let tok = try Self.makeByteLevelFixture()
        let samples = [
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nParis is the capital of France.<|im_end|>\n",
            "<|im_start|>user\nEmoji 🇺🇸 👩🏽‍💻 e\u{0301} é <|im_end|>\u{0301}tail<|im_end|>",
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nParis is the capital of France.<|im_end|>\n<|im_start|>assistant\nIt sits along the Seine River.<|im_end|>\n",
        ]
        for text in samples {
            let first = tok.encode(text: text, addSpecialTokens: false)
            let second = tok.encode(text: text, addSpecialTokens: false)
            #expect(first == second)
            let tokenStrings = tok.tokenize(text: text)
            let expectedIds = tokenStrings.map { tok.convertTokenToId($0)! }
            #expect(first == expectedIds)
        }
    }
}
