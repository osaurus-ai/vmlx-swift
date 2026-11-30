import AIguardPII
import Foundation
import MLX
import MLXNN
import RampartPII
import XCTest

final class AIguardPIITests: XCTestCase {

    // MARK: - Config decoding

    func testConfigDecodesHuggingFaceAndQuantizedSchemas() throws {
        let json = """
        {
          "architectures": ["Qwen3ForTokenClassification"],
          "hidden_size": 1024,
          "intermediate_size": 3072,
          "num_hidden_layers": 28,
          "num_attention_heads": 16,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000,
          "vocab_size": 151936,
          "max_position_embeddings": 40960,
          "attention_bias": false,
          "id2label": {
            "0": "O",
            "1": "B-name",
            "22": "I-name",
            "43": "E-name"
          },
          "quantization": {
            "group_size": 64,
            "bits": 8
          }
        }
        """
        let cfg = try JSONDecoder().decode(AIguardConfig.self, from: Data(json.utf8))
        XCTAssertEqual(cfg.hiddenSize, 1024)
        XCTAssertEqual(cfg.headDim, 128)
        XCTAssertEqual(cfg.numLabels, 4)
        XCTAssertEqual(cfg.label(1), "B-name")
        XCTAssertEqual(cfg.label(999), "O")
        XCTAssertEqual(cfg.quantization?.groupSize, 64)
        XCTAssertEqual(cfg.quantization?.bits, 8)
    }

    // MARK: - Tokenizer & UTF-8 / CJK / NFC offset mapping

    private func makeByteVocabTokenizer(
        extraVocab: [String: Int] = [:],
        merges: [(String, String)] = [],
        specialTokens: [String: Int] = [:],
        maxLength: Int = 512
    ) throws -> AIguardTokenizer {
        // Build complete 256-entry GPT-2 byte alphabet so any UTF-8 string encodes.
        var direct = Set<Int>()
        for b in 33 ... 126 { direct.insert(b) }
        for b in 161 ... 172 { direct.insert(b) }
        for b in 174 ... 255 { direct.insert(b) }
        var vocab: [String: Int] = [:]
        var extra = 256
        for b in 0 ..< 256 {
            let cp: Int
            if direct.contains(b) {
                cp = b
            } else {
                cp = extra
                extra += 1
            }
            vocab[String(UnicodeScalar(cp)!)] = b
        }
        for (k, v) in extraVocab { vocab[k] = v }
        return try AIguardTokenizer(
            vocab: vocab,
            merges: merges,
            specialTokens: specialTokens,
            maxLength: maxLength
        )
    }

    func testTokenizerMapsSplitMultiByteCJKBytesToWholeCharacterRange() throws {
        // With byte-only vocab (no merges), every 3-byte Chinese character splits
        // into 3 byte-level tokens; all 3 tokens MUST map to that character's exact
        // `Character` index range (never mid-UTF-8 or shifted).
        let tok = try makeByteVocabTokenizer()
        let text = "我叫张三"
        let tokens = tok.encode(text)
        XCTAssertEqual(tokens.count, 12)  // 4 CJK chars * 3 UTF-8 bytes
        for charIdx in 0 ..< 4 {
            for byteOffset in 0 ..< 3 {
                XCTAssertEqual(tokens[charIdx * 3 + byteOffset].range, charIdx ..< (charIdx + 1))
            }
        }
    }

    func testTokenizerMergesAndPreservesExactOffsetsAcrossMixedCJKAndASCII() throws {
        let tok = try makeByteVocabTokenizer(
            extraVocab: ["ab": 300, "Ġc": 301],
            merges: [("a", "b"), ("Ġ", "c")]
        )
        let text = "ab c张"
        let tokens = tok.encode(text)
        // "ab" -> [0..<2], " c" -> [2..<4], "张" -> 3 byte tokens all [4..<5]
        XCTAssertEqual(tokens.count, 5)
        XCTAssertEqual(tokens[0].id, 300)
        XCTAssertEqual(tokens[0].range, 0 ..< 2)
        XCTAssertEqual(tokens[1].id, 301)
        XCTAssertEqual(tokens[1].range, 2 ..< 4)
        XCTAssertEqual(tokens[2].range, 4 ..< 5)
        XCTAssertEqual(tokens[3].range, 4 ..< 5)
        XCTAssertEqual(tokens[4].range, 4 ..< 5)
    }

    func testTokenizerPreservesCharacterIndicesUnderNFCNormalization() throws {
        // "e\u{0301}" (NFD) is 1 Swift Character (index 1) that normalizes to U+00E9 (NFC, 2 bytes).
        let tok = try makeByteVocabTokenizer()
        let text = "a" + "e\u{0301}" + "张"
        XCTAssertEqual(Array(text).count, 3)
        let tokens = tok.encode(text)
        XCTAssertEqual(tokens.first?.range, 0 ..< 1)
        XCTAssertEqual(tokens.last?.range, 2 ..< 3)
        for t in tokens where t.range.lowerBound == 1 {
            XCTAssertEqual(t.range, 1 ..< 2)
        }
    }

    func testTokenizerRespectsMaxLength() throws {
        let tok = try makeByteVocabTokenizer(maxLength: 5)
        let tokens = tok.encode("abcdefghij")
        XCTAssertEqual(tokens.count, 5)
    }

    // MARK: - BIOE decoder

    func testBIOEDecoderTrimsLeadingWhitespaceAndHandlesConsecutiveEndTags() {
        let text = "邮箱 liming@example.com，单号 YT530178350300。"
        // Tokenize coarsely with synthetic ranges to exercise BIOE state machine.
        let chars = Array(text)
        let emailStart = text.distance(from: text.startIndex, to: text.range(of: " liming")!.lowerBound)
        let emailMid = emailStart + 7
        let emailEnd = emailStart + 19  // " liming@example.com"
        let ytoStart = text.distance(from: text.startIndex, to: text.range(of: " YT")!.lowerBound)
        let ytoEnd = ytoStart + 15  // " YT530178350300"

        let tokens = [
            AIguardTokenizer.Token(id: 1, range: 0 ..< 2),
            AIguardTokenizer.Token(id: 2, range: emailStart ..< emailMid),
            AIguardTokenizer.Token(id: 3, range: emailMid ..< emailEnd),
            AIguardTokenizer.Token(id: 4, range: emailEnd ..< ytoStart),
            AIguardTokenizer.Token(id: 5, range: ytoStart ..< (ytoEnd - 2)),
            AIguardTokenizer.Token(id: 6, range: (ytoEnd - 2) ..< (ytoEnd - 1)),
            AIguardTokenizer.Token(id: 7, range: (ytoEnd - 1) ..< ytoEnd),
        ]
        let labels = [
            0: "O",
            1: "B-email",
            2: "E-email",
            3: "B-yto_tracking",
            4: "E-yto_tracking",
        ]
        let spans = AIguardPII.decodeBIOE(
            text: text,
            tokens: tokens,
            labelIds: [0, 1, 2, 0, 3, 4, 4],
            scores: [1.0, 0.9, 1.0, 1.0, 1.0, 0.6, 1.0],
            labelForId: { labels[$0] ?? "O" }
        )

        XCTAssertEqual(spans.count, 2)
        XCTAssertEqual(spans[0].type, "email")
        XCTAssertEqual(spans[0].text, "liming@example.com")
        XCTAssertEqual(String(chars[spans[0].range]), "liming@example.com")

        XCTAssertEqual(spans[1].type, "yto_tracking")
        XCTAssertEqual(spans[1].text, "YT530178350300")
        XCTAssertEqual(String(chars[spans[1].range]), "YT530178350300")
    }

    func testYTOTrackingWeakTypeValidationRejectsProseFalsePositives() {
        XCTAssertTrue(AIguardPII.isPlausibleYTOTracking("YT530178350300"))
        XCTAssertTrue(AIguardPII.isPlausibleYTOTracking("YT1234567890123"))
        XCTAssertTrue(AIguardPII.isPlausibleYTOTracking("801234567890"))
        XCTAssertFalse(AIguardPII.isPlausibleYTOTracking("YT123"))
        XCTAssertFalse(AIguardPII.isPlausibleYTOTracking("人工智能大模型"))
        XCTAssertFalse(AIguardPII.isPlausibleYTOTracking("2026年11月30日"))
        XCTAssertFalse(AIguardPII.isPlausibleYTOTracking("YTABCDEFGHIJK"))
    }

    // MARK: - Tiny Qwen3ForTokenClassification forward pass (float + quantized)

    func testTinyAIguardModelForwardShapeAndQuantizedParity() throws {
        let cfg = AIguardConfig(
            hiddenSize: 64,
            intermediateSize: 128,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 16,
            vocabSize: 128,
            id2label: ["0": "O", "1": "B-name", "2": "I-name", "3": "E-name"]
        )
        let model = AIguardModel(cfg)
        let ids = MLXArray([Int32(1), 5, 9, 12]).reshaped(1, 4)
        let logits = model(ids)
        eval(logits)
        XCTAssertEqual(logits.shape, [1, 4, 4])

        // Quantize to 8-bit group_size=64 and verify forward succeeds with identical shape.
        quantize(model: model, groupSize: 64, bits: 8)
        let qLogits = model(ids)
        eval(qLogits)
        XCTAssertEqual(qLogits.shape, [1, 4, 4])

        // Verify causality: changing token 3 must NOT change logits at positions 0, 1, 2.
        let idsModified = MLXArray([Int32(1), 5, 9, 99]).reshaped(1, 4)
        let qLogitsModified = model(idsModified)
        eval(qLogitsModified)
        let prefixDiff = abs(qLogits[0, 0 ..< 3] - qLogitsModified[0, 0 ..< 3]).max().item(Float.self)
        XCTAssertLessThan(prefixDiff, 1e-4)
    }

    // MARK: - RampartTokenizer unknown-token tracking

    func testRampartTokenizerMarksUnknownCJKTokens() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("rampart-unk-\(UUID().uuidString).txt")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n".write(to: tmp, atomically: true, encoding: .utf8)

        let tok = try RampartTokenizer(vocabURL: tmp, maxLength: 32)
        let tokens = tok.encode("hello 张三")
        // [CLS], hello, [UNK](张), [UNK](三), [SEP]
        let body = tokens.filter { $0.range != nil }
        XCTAssertEqual(body.count, 3)
        XCTAssertFalse(body[0].isUnknown)
        XCTAssertTrue(body[1].isUnknown)
        XCTAssertTrue(body[2].isUnknown)
    }
}
