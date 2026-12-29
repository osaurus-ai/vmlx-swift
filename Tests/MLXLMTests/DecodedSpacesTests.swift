import Foundation
import Testing
import VMLXHub

@testable import VMLXTokenizers

/// `clean_up_tokenization_spaces` deletes the space before `.`, `,`, `!` and `?`. That suits WordPiece, whose
/// decoder puts a space before every word. A BPE model writes its spaces itself, so transformers ignores the
/// setting there, and it is off when the file does not name it.
@Suite("Decoded text keeps its spaces")
struct DecodedSpacesTests {
    static let text = "git add . && ls .. ; if a != b , print ( 'x ?' ) ! It 's"

    enum Kind: String, CaseIterable, Sendable { case byteLevel, sentencePiece }

    /// One token per character of `text`.
    static func bpe(_ kind: Kind, _ settings: [String: Bool]) throws -> PreTrainedTokenizer {
        let space = kind == .byteLevel ? "Ġ" : "▁"
        let pieces = Set(text.map { $0 == " " ? space : String($0) }).sorted()
        var config: [String: Any] = ["tokenizer_class": "PreTrainedTokenizerFast"]
        for (name, value) in settings { config[name] = value }
        var data: [String: Any] = [
            "model": [
                "type": "BPE", "merges": [],
                "vocab": Dictionary(uniqueKeysWithValues: zip(pieces, pieces.indices)),
            ] as [String: Any]
        ]
        let replace = { (from: String, to: String) -> [String: Any] in
            ["type": "Replace", "pattern": ["String": from], "content": to]
        }
        switch kind {
        case .byteLevel:
            data["pre_tokenizer"] = ["type": "ByteLevel", "add_prefix_space": false, "use_regex": false] as [String: Any]
            data["decoder"] = ["type": "ByteLevel"]
        case .sentencePiece:
            data["normalizer"] = replace(" ", space)
            data["decoder"] = [
                "type": "Sequence",
                "decoders": [replace(space, " "), ["type": "ByteFallback"], ["type": "Fuse"]],
            ] as [String: Any]
        }
        return try PreTrainedTokenizer(
            tokenizerConfig: Config(config as [NSString: Any]), tokenizerData: Config(data as [NSString: Any]))
    }

    @Test("A BPE model's text comes back unchanged", arguments: Kind.allCases, [nil, true, false])
    func bpeKeepsSpaces(_ kind: Kind, _ setting: Bool?) throws {
        let tokenizer = try Self.bpe(kind, setting.map { ["clean_up_tokenization_spaces": $0] } ?? [:])
        let ids = tokenizer.encode(text: Self.text, addSpecialTokens: false)
        #expect(ids.count == Self.text.count)
        #expect(tokenizer.decode(tokens: ids) == Self.text)
    }

    @Test("transformers' own switch still turns the clean-up on for a BPE model", arguments: Kind.allCases)
    func bpeCleanUpCanBeForced(_ kind: Kind) throws {
        let tokenizer = try Self.bpe(kind, [
            "clean_up_tokenization_spaces": true,
            "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output": true,
        ])
        let ids = tokenizer.encode(text: Self.text, addSpecialTokens: false)
        #expect(tokenizer.decode(tokens: ids) == "git add. && ls.. ; if a!= b, print ( 'x?' )! It's")
    }

    @Test("A WordPiece model follows its setting, off by default", arguments: [nil, true, false])
    func wordPieceFollowsTheSetting(_ setting: Bool?) throws {
        var config: [String: Any] = ["tokenizer_class": "BertTokenizer"]
        config["clean_up_tokenization_spaces"] = setting
        // Without the decoder's own clean-up, which is a separate setting.
        let data: [String: Any] = [
            "model": ["type": "WordPiece", "vocab": ["hello": 0, ",": 1, "world": 2, ".": 3]] as [String: Any],
            "decoder": ["type": "WordPiece", "prefix": "##", "cleanup": false] as [String: Any],
        ]
        let tokenizer = try PreTrainedTokenizer(
            tokenizerConfig: Config(config as [NSString: Any]), tokenizerData: Config(data as [NSString: Any]))
        #expect(tokenizer.decode(tokens: [0, 1, 2, 3]) == (setting == true ? "hello, world." : "hello , world ."))
    }
}
