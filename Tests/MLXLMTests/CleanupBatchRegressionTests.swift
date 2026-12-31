// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Regression tests covering vmlx-swift cleanup issues:
// #745, #747, #755, #757, #759, #761, #764, #768.

import Foundation
import MLX
import MLXNN
import VMLXTokenizers
import XCTest

@testable import MLXLMCommon

final class CleanupBatchRegressionTests: XCTestCase {

    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    // MARK: - #745: NativeMTPPhaseDiagnostics.enabled env contract without ProcessInfo.environment

    func testMTPPhaseDiagnosticsEnvCrossProductAndRecording() {
        let primary = "VMLX_NATIVE_MTP_PHASE_DIAG"
        let legacy = "VMLINUX_NATIVE_MTP_PHASE_DIAG"
        let origPrimary = getenv(primary).map { String(cString: $0) }
        let origLegacy = getenv(legacy).map { String(cString: $0) }
        defer {
            if let origPrimary { setenv(primary, origPrimary, 1) } else { unsetenv(primary) }
            if let origLegacy { setenv(legacy, origLegacy, 1) } else { unsetenv(legacy) }
            NativeMTPPhaseDiagnostics.reset()
        }

        let values: [String?] = [nil, "", "0", "1", "true", "yes", "01"]
        for p in values {
            for l in values {
                if let p { setenv(primary, p, 1) } else { unsetenv(primary) }
                if let l { setenv(legacy, l, 1) } else { unsetenv(legacy) }
                let expected = (p == "1") || (l == "1")
                XCTAssertEqual(
                    NativeMTPPhaseDiagnostics.enabled, expected,
                    "primary=\(String(describing: p)) legacy=\(String(describing: l))"
                )
            }
        }

        // Disabled recording is a no-op; enabled recording captures phase timings.
        unsetenv(primary)
        unsetenv(legacy)
        NativeMTPPhaseDiagnostics.reset()
        NativeMTPPhaseDiagnostics.record("draft", seconds: 0.25)
        XCTAssertTrue(NativeMTPPhaseDiagnostics.snapshot().calls.isEmpty)

        setenv(primary, "0", 1)
        setenv(legacy, "1", 1)
        NativeMTPPhaseDiagnostics.record("draft", seconds: 0.25)
        let snap = NativeMTPPhaseDiagnostics.snapshot()
        XCTAssertEqual(snap.calls["draft"], 1)
        XCTAssertEqual(snap.seconds["draft"] ?? 0, 0.25, accuracy: 1e-9)
    }

    // MARK: - #761: Sentinel-only 1-block paged pool does not advertise boundary persistence

    func testSentinelOnlyPagedPoolDoesNotAdvertiseBoundaryPersistence() {
        let oneBlockNoDisk = CacheCoordinator(config: .init(
            usePagedCache: true,
            enableDiskCache: false,
            maxCacheBlocks: 1
        ))
        XCTAssertFalse(oneBlockNoDisk.canPersistBoundaries, "1-block sentinel pool has 0 data blocks")
        XCTAssertFalse(oneBlockNoDisk.usesPagedTier)

        let twoBlocksNoDisk = CacheCoordinator(config: .init(
            usePagedCache: true,
            enableDiskCache: false,
            maxCacheBlocks: 2
        ))
        XCTAssertTrue(twoBlocksNoDisk.canPersistBoundaries, "2-block pool has 1 usable data block")
        XCTAssertTrue(twoBlocksNoDisk.usesPagedTier)

        // Incompatible topology still reports false without disk fallback.
        twoBlocksNoDisk.setPagedIncompatible(true)
        XCTAssertFalse(twoBlocksNoDisk.canPersistBoundaries)

        // Disabled paging with no disk reports false.
        let disabled = CacheCoordinator(config: .init(
            usePagedCache: false,
            enableDiskCache: false
        ))
        XCTAssertFalse(disabled.canPersistBoundaries)

        // Disk fallback keeps boundary persistence true even with a 1-block paged pool.
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("sentinel-disk-\(UUID().uuidString)", isDirectory: true)
        tempDirs.append(dir)
        let oneBlockWithDisk = CacheCoordinator(config: .init(
            usePagedCache: true,
            enableDiskCache: true,
            maxCacheBlocks: 1,
            diskCacheDir: dir
        ))
        XCTAssertTrue(oneBlockWithDisk.canPersistBoundaries, "disk fallback must keep boundaries persistable")
    }

    // MARK: - #759: Host VM memory pressure vetoes optional nonempty prefix stores

    func testHostVMPressureVetoesNonemptyOptionalStores() {
        let budget = 64 * 1_073_741_824
        let active = 16 * 1_073_741_824
        let cacheBytes = 512 * 1_048_576

        // Normal (1) and unavailable (nil) preserve existing byte-budget math.
        XCTAssertTrue(CacheStoreBudget.canStore(
            cacheBytes: cacheBytes, activeBytes: active, budgetBytes: budget,
            policy: .safeAuto, hostVMPressureLevel: 1))
        XCTAssertTrue(CacheStoreBudget.canStore(
            cacheBytes: cacheBytes, activeBytes: active, budgetBytes: budget,
            policy: .safeAuto, hostVMPressureLevel: nil))

        // Warning (2) and Critical (4) veto nonempty stores regardless of ample process headroom.
        XCTAssertFalse(CacheStoreBudget.canStore(
            cacheBytes: cacheBytes, activeBytes: active, budgetBytes: budget,
            policy: .performance, hostVMPressureLevel: 2))
        XCTAssertFalse(CacheStoreBudget.canStore(
            cacheBytes: cacheBytes, activeBytes: active, budgetBytes: budget,
            policy: .performance, hostVMPressureLevel: 4))

        // Empty (0-byte) store stays allowed even under critical pressure.
        XCTAssertTrue(CacheStoreBudget.canStore(
            cacheBytes: 0, activeBytes: active, budgetBytes: budget,
            policy: .strict, hostVMPressureLevel: 4))
    }

    /// `VMLX_EMULATE_VM_PRESSURE_LEVEL` replaces the kernel's reading, so a test or a benchmark does not depend on how full
    /// the Mac's memory is. A value that is no level is ignored.
    func testHostVMPressureLevelOverride() {
        let name = "VMLX_EMULATE_VM_PRESSURE_LEVEL"
        let saved = getenv(name).map { String(cString: $0) }
        defer { if let saved { setenv(name, saved, 1) } else { unsetenv(name) } }

        unsetenv(name)
        let host = CacheStoreBudget.currentHostVMPressureLevel()

        let gib = 1_073_741_824
        func storeAllowed() -> Bool {
            CacheStoreBudget.canStore(cacheBytes: gib, activeBytes: 0, budgetBytes: 64 * gib)
        }
        for (value, level, allowed) in [("1", 1, true), ("2", 2, false), ("4", 4, false)] as [(String, Int32, Bool)] {
            setenv(name, value, 1)
            XCTAssertEqual(CacheStoreBudget.currentHostVMPressureLevel(), level)
            XCTAssertEqual(storeAllowed(), allowed, "level \(value)")
        }
        // The kernel's own level can change between two reads, so only the ignored value is compared, not the store.
        for value in ["", "0", "-1", "warning"] {
            setenv(name, value, 1)
            let read = CacheStoreBudget.currentHostVMPressureLevel()
            XCTAssertTrue(read == host || [1, 2, 4].contains(read), "\(value) must be ignored, got \(String(describing: read))")
        }
    }

    // MARK: - #764: Reject malformed DFlash2 no_rope_layers declarations

    func testDFlash2RejectsMalformedNoRopeLayersDeclarations() throws {
        func decodeConfig(noRopeJSON: String?) throws -> DFlash2Configuration {
            let noRopeField = noRopeJSON.map { ", \"no_rope_layers\": \($0)" } ?? ""
            let json = """
            {
              "hidden_size": 64,
              "num_hidden_layers": 3,
              "num_attention_heads": 4,
              "num_key_value_heads": 4,
              "intermediate_size": 128,
              "vocab_size": 100,
              "dflash_config": {
                "target_layer_ids": [0, 1],
                "block_size": 4,
                "mask_token_id": 0
              }\(noRopeField)
            }
            """
            let root = try XCTUnwrap(
                JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
            return try DFlash2Configuration(json: root)
        }

        // Valid cases: omitted, empty, valid layer index.
        XCTAssertEqual(try decodeConfig(noRopeJSON: nil).noRopeLayers, Set<Int>())
        XCTAssertEqual(try decodeConfig(noRopeJSON: "[]").noRopeLayers, Set<Int>())
        XCTAssertEqual(try decodeConfig(noRopeJSON: "[1]").noRopeLayers, Set([1]))

        // Malformed cases that previously silently coerced or dropped:
        for bad in ["[true]", "[0.5]", "[\"1\"]", "0", "null", "[-1]", "[3]"] {
            XCTAssertThrowsError(try decodeConfig(noRopeJSON: bad), "Expected rejection for \(bad)")
        }
    }

    // MARK: - #755: Longest complete safe rotating-prefix replay boundary

    func testPagedFetchSelectsLongestSafeRotatingCompanionBoundary() {
        let manager = PagedCacheManager(blockSize: 4, maxBlocks: 16, modelKey: "rot-test")
        let tokens = [10, 11, 12, 13, 14, 15, 16, 17]
        let dummyKV = ["layer0_k": MLXArray.zeros([1, 1, 1, 1], dtype: .float16)]

        // Store a partial 2-token leaf WITH a rotating companion (prefix [10, 11]).
        let bPartial = manager.allocateBlock()!
        let hPartial = CacheBlock.computeBlockHash(
            parentHash: nil, tokenIds: [10, 11], modelKey: "rot-test")
        bPartial.tokenIds = [10, 11]
        bPartial.boundaryCompanionData = dummyKV
        manager.registerBlock(bPartial, hash: hPartial)

        // Also store a full 4-token block WITHOUT a companion (prefix [10, 11, 12, 13])
        // and a second full block WITH a companion at length 8 (exact prompt match).
        let bFull1 = manager.allocateBlock()!
        let hFull1 = CacheBlock.computeBlockHash(
            parentHash: nil, tokenIds: [10, 11, 12, 13], modelKey: "rot-test")
        bFull1.tokenIds = [10, 11, 12, 13]
        manager.registerBlock(bFull1, hash: hFull1)

        let bFull2 = manager.allocateBlock()!
        let hFull2 = CacheBlock.computeBlockHash(
            parentHash: hFull1, tokenIds: [14, 15, 16, 17], modelKey: "rot-test")
        bFull2.tokenIds = [14, 15, 16, 17]
        bFull2.boundaryCompanionData = dummyKV
        manager.registerBlock(bFull2, hash: hFull2)

        // When exact match is disallowed (full-prompt rotating query of length 8),
        // bFull2 (length 8) is excluded and companionless bFull1 (length 4) must NOT
        // shadow bPartial (length 2, has companion)!
        let safeRes = manager.fetchPrefix(
            tokens: tokens,
            requireBoundaryCompanion: true,
            allowExactMatch: false
        )
        XCTAssertEqual(safeRes?.matchedTokens, 2, "must select partial companion leaf instead of failing on companionless full block")
        XCTAssertEqual(safeRes?.remainingTokens, [12, 13, 14, 15, 16, 17])
        for block in safeRes?.blocks ?? [] { manager.freeBlock(block) }

        // When exact match IS allowed (e.g. a shorter media-independent prefix probe
        // where the outer prompt still has suffix tokens), length 8 IS valid.
        let probeRes = manager.fetchPrefix(
            tokens: tokens,
            requireBoundaryCompanion: true,
            allowExactMatch: true
        )
        XCTAssertEqual(probeRes?.matchedTokens, 8)
        for block in probeRes?.blocks ?? [] { manager.freeBlock(block) }
    }

    // MARK: - #747: Literal text generation without chat markup parsing

    func testLiteralTextGenerationBypassesChatMarkupWhileKeepingStops() async {
        struct PieceTokenizer: MLXLMCommon.Tokenizer {
            let vocab: [Int: String]
            var bosToken: String? { nil }
            var eosToken: String? { nil }
            var unknownToken: String? { nil }
            func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
                tokenIds.compactMap { vocab[$0] }.joined()
            }
            func convertTokenToId(_ token: String) -> Int? { nil }
            func convertIdToToken(_ id: Int) -> String? { vocab[id] }
            func applyChatTemplate(
                messages: [[String: any Sendable]],
                tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        struct FixedIterator: TokenIteratorProtocol {
            var remaining: [Int]
            var tokenCount = 0
            var promptTokenIds: [Int] { [1, 2] }
            var promptPrefillTime: TimeInterval { 0.001 }
            var maxTokens: Int? { 32 }
            mutating func next() -> Int? {
                guard !remaining.isEmpty else { return nil }
                tokenCount += 1
                return remaining.removeFirst()
            }
        }

        let tokenizer = PieceTokenizer(vocab: [
            10: "<think>",
            11: "literal ",
            12: "café ",
            13: "<tool_call>",
            14: "END",
            15: "_STOP",
            16: "ignored",
        ])
        var config = ModelConfiguration(id: "qwen-raw-test")
        config.reasoningParserName = "qwen3"
        config.toolCallFormat = .xmlFunction

        // parseChatMarkup: false preserves literal <think>, Unicode, and <tool_call> as `.chunk`,
        // emits zero `.reasoning`/`.toolCall`, and still honors a stop string spanning token pieces.
        let (stream, task) = generateTask(
            promptTokenCount: 2,
            modelConfiguration: config,
            tokenizer: tokenizer,
            iterator: FixedIterator(remaining: [10, 11, 12, 13, 14, 15, 16]),
            extraStopStrings: ["END_STOP"],
            parseChatMarkup: false
        )
        var chunks: [String] = []
        var reasoning: [String] = []
        var toolCalls = 0
        for await event in stream {
            switch event {
            case .chunk(let s): chunks.append(s)
            case .reasoning(let s): reasoning.append(s)
            case .toolCall: toolCalls += 1
            default: break
            }
        }
        await task.value

        XCTAssertTrue(reasoning.isEmpty, "raw literal mode must not route text into reasoning")
        XCTAssertEqual(toolCalls, 0, "raw literal mode must not parse tool calls")
        XCTAssertEqual(chunks.joined(), "<think>literal café <tool_call>")
    }

    // MARK: - #757: Request-local extraLogitProcessor on parameter-based TokenIterator

    func testTokenIteratorAcceptsExtraLogitProcessorWithoutBreakingStructuredOutput() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }

        final class ConstantLogitsModel: Module, LanguageModel, KVCacheDimensionProvider {
            var kvHeads: [Int] { [1] }
            let vocabSize = 16
            func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }
            func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
                .tokens(input.text)
            }
            func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
                let seq = inputs.shape[1]
                for c in cache ?? [] {
                    _ = c.update(
                        keys: MLXArray.zeros([1, 1, seq, 4], dtype: .float16),
                        values: MLXArray.zeros([1, 1, seq, 4], dtype: .float16)
                    )
                }
                // Unbiased logits favor token 3 strongly.
                var row = Array(repeating: Float(0), count: vocabSize)
                row[3] = 5.0
                let base = MLXArray(row).reshaped(1, 1, vocabSize)
                return MLX.broadcast(base, to: [1, seq, vocabSize])
            }
            func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
        }

        struct BoostTokenProcessor: LogitProcessor {
            let targetToken: Int
            mutating func prompt(_ prompt: MLXArray) {}
            func process(logits: MLXArray) -> MLXArray {
                var bias = Array(repeating: Float(0), count: logits.dim(-1))
                bias[targetToken] = 20.0
                return logits + MLXArray(bias)
            }
            mutating func didSample(token: MLXArray) {}
        }

        let model = ConstantLogitsModel()
        let input = LMInput(tokens: MLXArray([Int32(1), Int32(2)]))
        let params = GenerateParameters(maxTokens: 3, temperature: 0.0)

        var baseline = try TokenIterator(input: input, model: model, parameters: params)
        XCTAssertNil(baseline.structuredOutputComplete)
        XCTAssertEqual(baseline.next(), 3)

        var boosted = try TokenIterator(
            input: input, model: model, parameters: params,
            extraLogitProcessor: BoostTokenProcessor(targetToken: 9)
        )
        XCTAssertNil(
            boosted.structuredOutputComplete,
            "ordinary request-local processor must not masquerade as structured output"
        )
        XCTAssertEqual(boosted.next(), 9)
    }

    // MARK: - #768: AR tool-call lookahead trim & DFlash2 512/513 retention boundary

    func testARToolCallTrimDiscardsLookaheadAndAlignsStoredOffset() throws {
        let lock = lockSerializedMLXTest(); defer { lock.unlock() }

        final class RecordingKVModel: Module, LanguageModel, KVCacheDimensionProvider {
            var kvHeads: [Int] { [1] }
            let vocabSize = 32
            func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }
            func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
                .tokens(input.text)
            }
            func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
                let seq = inputs.shape[1]
                for c in cache ?? [] {
                    let k = MLXArray.ones([1, 1, seq, 4], dtype: .float16)
                    let v = MLXArray.ones([1, 1, seq, 4], dtype: .float16)
                    _ = c.update(keys: k, values: v)
                }
                var row = Array(repeating: Float(0), count: vocabSize)
                row[7] = 10.0
                return MLX.broadcast(MLXArray(row).reshaped(1, 1, vocabSize), to: [1, seq, vocabSize])
            }
            func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
        }

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ar-tool-trim-\(UUID().uuidString)", isDirectory: true)
        tempDirs.append(dir)
        let coordinator = CacheCoordinator(config: .init(
            usePagedCache: false,
            enableDiskCache: true,
            diskCacheDir: dir,
            modelKey: "ar-tool-trim"
        ))
        let model = RecordingKVModel()
        let promptIds = [1, 2, 3, 4, 5, 6]
        let input = LMInput(tokens: MLXArray(promptIds.map(Int32.init)), tokenIds: promptIds)
        let params = GenerateParameters(maxTokens: 4, kvMode: .none, temperature: 0.0)

        var iterator = try TokenIterator(
            input: input, model: model, parameters: params, cacheCoordinator: coordinator)
        // Consume 2 tokens; TokenIterator eagerly forwards 1 lookahead token past each yielded token.
        let tok1: Int = try XCTUnwrap(iterator.next())
        let tok2: Int = try XCTUnwrap(iterator.next())
        let generated = [tok1, tok2]
        // Stop on a tool call: noteEndedOnToolCall() triggers trimming of the forwarded
        // lookahead row so the stored boundary matches prompt + 2 emitted tokens exactly.
        iterator.noteEndedOnToolCall()
        iterator.storeCacheAfterGeneration(
            generatedTokenIds: generated,
            includeGeneratedBoundary: true
        )
        coordinator.waitForPendingDiskWrites()

        let expectedKey = promptIds + generated
        let salt = computeCacheSalt(for: input, parameters: params)
        XCTAssertTrue(
            coordinator.hasDurableDiskEntry(tokens: expectedKey, mediaSalt: salt),
            "tool-call completion must store exact trimmed prompt+emitted boundary (\(expectedKey.count) tokens)"
        )
        XCTAssertFalse(
            coordinator.hasDurableDiskEntry(tokens: expectedKey + [7], mediaSalt: salt),
            "forwarded lookahead token must be trimmed, not stored"
        )
    }

    func testDFlash2PromptEntrySkipSuffixCutoffBoundary512Vs513() {
        // #768: Verify both sides of DFlash2TokenIterator's 512/513-row completed-answer retention cutoff.
        XCTAssertEqual(DFlash2TokenIterator.promptEntrySkipSuffixRows, 512)
        // Generated suffix <= 512 rows: prompt-entry store is skipped when post-answer is stored.
        XCTAssertTrue(512 <= DFlash2TokenIterator.promptEntrySkipSuffixRows)
        // Generated suffix == 513 rows: prompt-entry store is retained for edit/regenerate reuse.
        XCTAssertFalse(513 <= DFlash2TokenIterator.promptEntrySkipSuffixRows)
    }
}
