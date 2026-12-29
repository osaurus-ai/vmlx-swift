import Foundation
import MLXHuggingFace
import VMLXHub
import XCTest

@testable import MLXLMCommon
@testable import VMLXTokenizers

final class DecodingBoundaryTests: XCTestCase {
    private final class Derived: PreTrainedTokenizer, @unchecked Sendable {}

    // Exercise the same tokenizer and the generic streaming path as an oracle.
    private struct Replay: MLXLMCommon.Tokenizer {
        let base: any MLXLMCommon.Tokenizer
        var bosToken: String? { base.bosToken }
        var eosToken: String? { base.eosToken }
        var unknownToken: String? { base.unknownToken }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
        }
        func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
        func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            base.encode(text: text, addSpecialTokens: addSpecialTokens)
        }
        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    private func fixture(
        cleanup: Bool = true, regex: Bool = false,
        derived: Bool = false, extra: Bool = false
    ) throws -> PreTrainedTokenizer {
        let pieces = [
            "book", "▁", "n", "'", "t", "<0xC3>", "<0xA9>", "!", "42", "\n",
            "👩", "\u{200D}", "💻", "e", "\u{301}", "🇳", "🇱", "▁x", "s", ".",
        ]
        let vocab = Dictionary(uniqueKeysWithValues: zip(pieces, pieces.indices))
        let config = Config(
            [
                "tokenizer_class": "GPT2Tokenizer",
                "clean_up_tokenization_spaces": cleanup,
                "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output": cleanup,
            ] as [NSString: Any])
        var steps: [[String: Any]] = [
            ["type": "Replace", "pattern": [regex ? "Regex" : "String": "▁"], "content": " "],
            ["type": "ByteFallback"], ["type": "Fuse"],
        ]
        if extra { steps.append(["type": "Fuse"]) }
        let data = Config(
            [
                "model": ["type": "BPE", "vocab": vocab, "merges": []] as [String: Any],
                "decoder": ["type": "Sequence", "decoders": steps] as [String: Any],
            ] as [NSString: Any])
        if derived { return try Derived(tokenizerConfig: config, tokenizerData: data) }
        return try PreTrainedTokenizer(tokenizerConfig: config, tokenizerData: data)
    }

    func testOnlySupportedPipelinesAdvertiseBoundaries() throws {
        for other in [
            try fixture(regex: true), try fixture(derived: true), try fixture(extra: true),
        ] {
            XCTAssertNil(other.isDecodingBoundary)
        }
        let tokenizer = try fixture()
        let bridge = #adaptHuggingFaceTokenizer(tokenizer)
        XCTAssertNil(bridge.incrementalByteLevelDecoder)
        let boundary = try XCTUnwrap(bridge.isDecodingBoundary)
        for id in [0, 8, 9, 17] { XCTAssertTrue(boundary(id)) }
        for id in [1, 2, 3, 4, 5, 6, 7, 11, 18, 19, 500] { XCTAssertFalse(boundary(id)) }
    }

    private func stream(_ ids: [Int], _ tokenizer: any MLXLMCommon.Tokenizer) -> [[UInt8]?] {
        var decoder = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        var output = [[UInt8]?]()
        for id in ids {
            decoder.append(token: id)
            output.append(decoder.next().map { Array($0.utf8) })
        }
        output.append(decoder.flush().map { Array($0.utf8) })
        output.append(decoder.flush().map { Array($0.utf8) })
        return output
    }

    func testEveryEmissionAndFlushMatchesReplay() throws {
        for cleanup in [true, false] {
            let tokenizer = try fixture(cleanup: cleanup)
            let bridge = #adaptHuggingFaceTokenizer(tokenizer)
            let pattern = [
                0, 1, 2, 3, 4, 1, 7, 8, 5, 6, 0, 1, 3, 18, 9, 10, 11, 12,
                15, 16, 13, 14, 17, 1, 19, 500,
            ]
            let ids = Array(Array(repeating: pattern, count: 8).joined())
            for tail in [[], [5], [5, 6], [5, 6, 0], [9], [10, 11]] {
                XCTAssertEqual(stream(ids + tail, bridge), stream(ids + tail, Replay(base: bridge)))
            }
            var decoder = NaiveStreamingDetokenizer(tokenizer: bridge)
            for _ in 0 ..< 100 {
                decoder.append(token: 0)
                _ = decoder.next()
            }
            XCTAssertTrue(decoder.segmentTokens.isEmpty)
        }
    }

    func testCompactedPrefixPreservesEmptyChunksAndPendingBytes() throws {
        let tokenizer = try fixture()
        let bridge = #adaptHuggingFaceTokenizer(tokenizer)
        var fast = NaiveStreamingDetokenizer(tokenizer: bridge)
        var control = NaiveStreamingDetokenizer(tokenizer: Replay(base: bridge))
        // Cross the holdback in a single batch, then append a byte run.
        for id in Array(repeating: 0, count: 10) {
            fast.append(token: id)
            control.append(token: id)
        }
        XCTAssertEqual(fast.next(), control.next())
        XCTAssertTrue(fast.segmentTokens.isEmpty)
        XCTAssertEqual(fast.next(), "")
        XCTAssertEqual(control.next(), "")
        for id in [5, 6, 8, 1, 19, 0] {
            fast.append(token: id)
            control.append(token: id)
            XCTAssertEqual(
                fast.next().map { Array($0.utf8) }, control.next().map { Array($0.utf8) })
        }
        XCTAssertEqual(fast.flush(), control.flush())
    }

    func testRealTokenizerReplay() async throws {
        guard let path = ProcessInfo.processInfo.environment["GEMMA_HISTORY_MODEL_DIR"] else {
            throw XCTSkip("Set GEMMA_HISTORY_MODEL_DIR to exercise a local tokenizer")
        }
        let base = try await #huggingFaceTokenizerLoader().load(from: URL(fileURLWithPath: path))
        XCTAssertNotNil(base.isDecodingBoundary)
        let text = "A book . You 're here ! 👩🏽‍💻 a\u{301} 🇳🇱 你好\n<|tool_call>call:lookup{}<tool_call|>"
        let bytes = try (0 ... 255).map {
            try XCTUnwrap(base.convertTokenToId(String(format: "<0x%02X>", $0)))
        }
        let ids =
            base.encode(text: text, addSpecialTokens: false) + bytes + [bytes[0xc3], bytes[0xa9]]
            + base.encode(text: text, addSpecialTokens: false)
        XCTAssertEqual(stream(ids, base), stream(ids, Replay(base: base)))
        guard ProcessInfo.processInfo.environment["TOKENIZER_REPLAY_BENCH"] == "1" else { return }
        let english = String(
            repeating: "A book . This is a sentence about the weather and the sky.\n", count: 512)
        let sample = base.encode(text: english, addSpecialTokens: false)
        for length in [1024, 2427, 4096] {
            let input = Array(sample.prefix(length))
            XCTAssertEqual(input.count, length)
            let start = ContinuousClock.now
            let expected = stream(input, Replay(base: base))
            let middle = ContinuousClock.now
            let actual = stream(input, base)
            let end = ContinuousClock.now
            XCTAssertEqual(expected, actual)
            print("Replay \(length) generic \(middle - start) incremental \(end - middle)")
        }
    }
}
