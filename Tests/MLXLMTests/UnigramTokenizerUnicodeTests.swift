import Foundation
import Testing
import VMLXHub

@testable import VMLXTokenizers

/// The Unigram model works on code points, as Hugging Face tokenizers does, not on grapheme clusters.
///
/// It looked its tokens up in a trie of `Character`s, which match when they are canonically equivalent, and then in
/// a dictionary that compares literally. Text spelled another way than the vocabulary passed the first and not the
/// second, and the program ended: an ordinary pointed Hebrew word did that with potion-multilingual-128M.
///
/// The expected ids and tokens are what tokenizers 0.23.2 gives for the same small models.
@Suite("Unigram tokenizer on code points")
struct UnigramTokenizerUnicodeTests {
    struct Case: CustomTestStringConvertible, Sendable {
        let name: String
        let text: String
        /// Tokens and scores from id 1. Id 0 is `<unk>`.
        let vocab: [(String, Double)]
        var byteFallback = false
        let ids: [Int]
        /// Compared as code points, because Swift's `String ==` is canonical.
        let tokens: [String]

        var testDescription: String { name }
    }

    static let spelledAnotherWay: [Case] = [
        Case(
            name: "composed letter in the vocabulary, decomposed in the text", text: "e\u{301}b",
            vocab: [("\u{E9}", -1), ("b", -1)], ids: [0, 2], tokens: ["e\u{301}", "b"]),
        // U+FB2A is canonically equivalent to U+05E9 U+05C1.
        Case(
            name: "hebrew points", text: "\u{5E9}\u{5C1}\u{5DC}",
            vocab: [("\u{5E9}", -2), ("\u{5DC}", -2), ("\u{FB2A}", -1), ("\u{5C1}", -2)],
            ids: [1, 4, 2], tokens: ["\u{5E9}", "\u{5C1}", "\u{5DC}"]),
    ]

    static let cases: [Case] = [
        Case(
            name: "both spellings in the vocabulary", text: "\u{E9}e\u{301}",
            vocab: [("\u{E9}", -1), ("e\u{301}", -1), ("e", -5), ("\u{301}", -5)],
            ids: [1, 2], tokens: ["\u{E9}", "e\u{301}"]),
        Case(
            name: "mark after a letter", text: "ae\u{301}b",
            vocab: [("a", -1), ("e", -1), ("\u{301}", -1.5), ("b", -1)],
            ids: [1, 2, 3, 4], tokens: ["a", "e", "\u{301}", "b"]),
        // The second token starts with a vowel sign, inside the cluster सा.
        Case(
            name: "devanagari", text: "किसानों",
            vocab: [
                ("क", -3), ("ि", -3), ("स", -3), ("किस", -2), ("ानों", -2), ("ा", -4), ("न", -4), ("ों", -4),
            ],
            ids: [4, 5], tokens: ["किस", "ानों"]),
        // "\r\n" is one Character.
        Case(
            name: "CR LF", text: "a\r\na", vocab: [("\r", -1), ("\n", -1), ("a", -1)],
            ids: [3, 1, 2, 3], tokens: ["a", "\r", "\n", "a"]),
        Case(
            name: "the best score wins", text: "abc",
            vocab: [("a", -1), ("b", -1), ("c", -1), ("ab", -1.5), ("bc", -1.2), ("abc", -3)],
            ids: [1, 5], tokens: ["a", "bc"]),
        Case(
            name: "byte fallback", text: "a\u{20AC}b",
            vocab: [("a", -1), ("b", -1), ("<0xE2>", -9), ("<0x82>", -9), ("<0xAC>", -9)], byteFallback: true,
            ids: [1, 3, 4, 5, 2], tokens: ["a", "<0xE2>", "<0x82>", "<0xAC>", "b"]),
        Case(
            name: "byte fallback off", text: "a\u{20AC}b",
            vocab: [("a", -1), ("b", -1), ("<0xE2>", -9), ("<0x82>", -9), ("<0xAC>", -9)],
            ids: [1, 0, 2], tokens: ["a", "\u{20AC}", "b"]),
        Case(
            name: "byte fallback without a token for every byte", text: "a\u{20AC}b",
            vocab: [("a", -1), ("b", -1), ("<0xE2>", -9), ("<0x82>", -9)], byteFallback: true,
            ids: [1, 0, 2], tokens: ["a", "\u{20AC}", "b"]),
    ]

    static func check(_ item: Case) throws {
        let vocab = [["<unk>", 0.0] as [Any]] + item.vocab.map { [$0.0, $0.1] as [Any] }
        let data: [String: Any] = [
            "model": ["type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": item.byteFallback] as [String: Any]
        ]
        let config: [String: Any] = ["tokenizer_class": "T5Tokenizer"]
        let tokenizer = try PreTrainedTokenizer(
            tokenizerConfig: Config(config as [NSString: Any]), tokenizerData: Config(data as [NSString: Any]))
        #expect(tokenizer.encode(text: item.text, addSpecialTokens: false) == item.ids)
        // tokenize(text:) reports a run of unknown pieces by its first piece, so only known pieces are compared.
        if !item.ids.contains(0) {
            let codePoints = { (tokens: [String]) in tokens.map { $0.unicodeScalars.map(\.value) } }
            #expect(codePoints(tokenizer.tokenize(text: item.text)) == codePoints(item.tokens))
        }
    }

    @Test("Text spelled another way than the vocabulary does not end the program", arguments: spelledAnotherWay)
    func otherSpelling(_ item: Case) throws { try Self.check(item) }

    @Test("Ids and tokens are those of Hugging Face tokenizers", arguments: cases)
    func matchesReference(_ item: Case) throws { try Self.check(item) }
}
