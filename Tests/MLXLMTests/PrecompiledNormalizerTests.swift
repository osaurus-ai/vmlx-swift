import Foundation
import Testing
import VMLXHub

@testable import VMLXTokenizers

/// A SentencePiece tokenizer brings its own table of character replacements, `precompiled_charsmap`. The expected
/// texts are printed by Hugging Face tokenizers 0.23.2.
@Suite("Precompiled, StripAccents and Strip normalizers")
struct PrecompiledNormalizerTests {
    struct Row: CustomTestStringConvertible, Sendable {
        let text: String
        let expected: String
        let testDescription: String
    }

    static func rows(_ table: String) -> [Row] {
        table.split(separator: "\n").map { line in
            var values = try! JSONDecoder().decode([String].self, from: Data(line.utf8))
            values[0].makeContiguousUTF8()  // a native string, as an app has it
            return Row(text: values[0], expected: values[1], testDescription: String(line))
        }
    }

    /// Compared as code points, because Swift's `String ==` is canonical.
    static func codePoints(_ text: String) -> [UInt32] { text.unicodeScalars.map(\.value) }

    @Test("Characters are replaced as the model's table says", arguments: rows(precompiled))
    func charsmap(_ row: Row) throws {
        let config = Config(["type": "Precompiled", "precompiled_charsmap": Self.table] as [NSString: Any])
        let normalizer = try #require(try NormalizerFactory.fromConfig(config: config))
        let text = normalizer(text: row.text)
        #expect(Self.codePoints(text) == Self.codePoints(row.expected), "\(text)")
    }

    @Test("Without a table, the usual replacements are made")
    func withoutCharsmap() throws {
        let normalizer = try #require(try NormalizerFactory.fromConfig(config: Config(["type": "Precompiled"] as [NSString: Any])))
        #expect(normalizer(text: "\u{FB01}ne\t\u{FF21}\u{0001}") == "fine A")
    }

    /// Not a table, too short, an empty tree, a tree longer than the data, and replacements that are not UTF-8.
    @Test("A damaged table is an error", arguments: ["not base64!", "AQI=", "CAAAAA==", "BAAAAAAAAAD/"])
    func damaged(_ table: String) {
        #expect(throws: TokenizerError.self) {
            try NormalizerFactory.fromConfig(config: Config(["type": "Precompiled", "precompiled_charsmap": table] as [NSString: Any]))
        }
    }

    @Test("StripAccents removes combining marks and nothing else", arguments: rows(accents))
    func stripAccents(_ row: Row) throws {
        let normalizer = try #require(try NormalizerFactory.fromConfig(config: Config(["type": "StripAccents"] as [NSString: Any])))
        let text = normalizer(text: row.text)
        #expect(Self.codePoints(text) == Self.codePoints(row.expected), "\(text)")
    }

    @Test("Strip removes whitespace, but no combining mark after it", arguments: rows(ends))
    func strip(_ row: Row) throws {
        let config = Config(["type": "Strip", "strip_left": true, "strip_right": true] as [NSString: Any])
        let normalizer = try #require(try NormalizerFactory.fromConfig(config: config))
        let text = normalizer(text: row.text)
        #expect(Self.codePoints(text) == Self.codePoints(row.expected), "\(text)")
    }

    @Test("Strip leaves the other side alone")
    func stripOneSide() throws {
        func strip(_ text: String, left: Bool, right: Bool) throws -> String {
            let config = Config(["type": "Strip", "strip_left": left, "strip_right": right] as [NSString: Any])
            return try #require(try NormalizerFactory.fromConfig(config: config)).normalize(text: text)
        }
        #expect(try strip(" a ", left: true, right: false) == "a ")
        #expect(try strip(" a ", left: false, right: true) == " a")
        #expect(try strip("  ", left: true, right: false) == "")
        #expect(try strip("  ", left: false, right: true) == "")
    }

    /// Text, result.
    static let precompiled = #"""
        ["\u2581a\tb\u0001c\u3000d"," a bc d"]
        ["\u2581\u0301x"," x"]
        ["caf\u2581\u0301","caf "]
        ["cafe\u0301","caf\u00e9"]
        ["cafe\u0301\u0323","caf\u00e9"]
        ["e\u0323\u0301","e\u0323\u0301"]
        ["caf\u00e9","caf\u00e9"]
        ["\ufb01ne \uff21\uff5e\uff22","fine A~\uff22"]
        ["\u00bd \u2460\u2461","1\u20442 1\u2461"]
        ["\u1109\u1165\u110b\u116e\u11af","\u1109\u1165\u110b\u116e\u11af"]
        ["\u1109\u1165","\u1109\u1165"]
        ["\ud83e\udff0 \ua7f2 \u2122","\ud83e\udff0 \ua7f2 \u2122"]
        ["\u200b\u200d"," \u200d"]
        ["a\r\nb","a\r\nb"]
        ["\ud83c\udde9\ud83c\uddea","\ud83c\udde9\ud83c\uddea"]
        ["",""]
        ["e","e"]
        ["\ufb01\u0301\u0302\u0303","fi\u0301\u0302\u0303"]
        ["\ufb01\u0301","fi"]
        """#

    /// Text, result.
    static let accents = #"""
        ["caf\u00e9","caf\u00e9"]
        ["cafe\u0301","cafe"]
        ["Franc\u0327ois","Francois"]
        ["\u0915\u093f\u0938\u093e\u0928","\u0915\u0938\u0928"]
        ["1\ufe0f\u20e3","1"]
        ["\u0301",""]
        ["\u2460 \u00bd \ufb01","\u2460 \u00bd \ufb01"]
        ["\u4f60\u597d!","\u4f60\u597d!"]
        """#

    /// Text, result.
    static let ends = #"""
        [" a ","a"]
        [" \u0301a \u0301","\u0301a \u0301"]
        ["a \u20e3","a \u20e3"]
        ["\u0301 a","\u0301 a"]
        ["\r\n a\r\n","a"]
        ["\u00a0a\u3000","a"]
        ["\u200ba\u200b","\u200ba\u200b"]
        ["\u001fa\u001c","\u001fa\u001c"]
        [" \u0301","\u0301"]
        ["  ",""]
        """#

    /// U+2581 to U+0020, U+0009 to U+0020, U+0001 to nothing, U+3000 to U+0020, U+0065 U+0301 to U+00E9, U+FB01 to U+0066 U+0069, and so on.
    static let table =
        "vAcAAAAIAAAAAACAFwAAgAEVAAAdAACAAgAAgAQAAIAFAACABwAAgAoAAIANAACACTkAAA8AAIARAACAGQAAgAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABlvAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgQUCAIAUAgAA" +
        "AAAAAAAAAAAAAAAAAAAAiSACAIA8AgCAPQIAgQUCAIQUAgCBCQIAAAAAAAAAAAAAAAAAiy0CAJFIAgAAAAAAnnkCAAAAAAAAAAAA" +
        "hWgCAAAAAACWWAIAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAKCBAgAAAAAAAAAAAKy8AgAAAAAAAAAA" +
        "AAAAAAAAAAAApZECAKGFAgAAAAAAAAAAAAAAAAAAAAAAvfUCAAAAAAAAAAAAAAAAAL3gAgC8/AIAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAMI0AwAAAAAAAAAAAAAAAADMMAMAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "4oQDAOOYAwAAAAAA4bQDAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAO+QAwAAAAAA4fwDAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAIAAAIADDqQBmaQBBAH4AMeKBhDIAMQDshJwAIAA="
}
