import Foundation
import Testing
import VMLXHub

@testable import VMLXTokenizers

/// Spaces before a combining mark, characters written as byte tokens, and text the vocabulary does not have, as
/// Hugging Face tokenizers handles them. The values in the tables are printed by tokenizers 0.23.2.
@Suite("Tokenizers: spaces, bytes and unknown text")
struct TokenizerSpacesAndBytesTests {
    struct Row: CustomTestStringConvertible, @unchecked Sendable {
        let values: [Any]
        let testDescription: String
    }

    static func rows(_ table: String) -> [Row] {
        table.split(separator: "\n").map { line in
            Row(values: try! JSONSerialization.jsonObject(with: Data(line.utf8)) as! [Any], testDescription: String(line))
        }
    }

    /// A native string, as an app has it: Foundation searches a bridged one by code point and hides the difference.
    static func native(_ value: Any) -> String {
        var text = value as! String
        text.makeContiguousUTF8()
        return text
    }

    /// Compared as code points, because Swift's `String ==` is canonical.
    static func codePoints(_ text: String) -> [UInt32] { text.unicodeScalars.map(\.value) }

    @Test("A normalizer replaces code points, and its content is no template", arguments: rows(normalizers))
    func normalizer(_ row: Row) throws {
        let normalizer = try #require(try NormalizerFactory.fromConfig(config: Config(row.values[0] as! [NSString: Any])))
        let text = normalizer(text: Self.native(row.values[1]))
        #expect(Self.codePoints(text) == Self.codePoints(row.values[2] as! String), "\(text)")
    }

    @Test("Decoded text is complete", arguments: rows(decoders))
    func decoder(_ row: Row) throws {
        let decoder = try #require(DecoderFactory.fromConfig(config: Config(row.values[0] as! [NSString: Any])))
        let text = decoder(tokens: (row.values[1] as! [Any]).map(Self.native)).joined()
        #expect(Self.codePoints(text) == Self.codePoints(row.values[2] as! String), "\(text)")
    }

    /// `U+FFFD` at the end tells the streaming detokenizer to wait for the other bytes.
    @Test("An unfinished character at the end is a replacement character")
    func unfinishedCharacter() {
        let decoder = ByteFallbackDecoder(config: Config(["type": "ByteFallback"] as [NSString: Any]))
        #expect(decoder(tokens: ["a", "<0xF0>", "<0x9F>"]).joined() == "a\u{FFFD}")
        #expect(decoder(tokens: ["a", "<0xF0>", "<0x9F>", "<0x91>", "<0x8D>"]).joined() == "a\u{1F44D}")
    }

    @Test("Text the vocabulary does not have", arguments: rows(unknownText))
    func unknown(_ row: Row) throws {
        let settings = row.values[1] as! [String: Any]
        var model = settings.filter { $0.key != "pre" }
        model["type"] = "BPE"
        model["merges"] = [Any]()
        model["vocab"] = Dictionary(uniqueKeysWithValues: (row.values[0] as! [String]).enumerated().map { ($1, $0) })
        var data: [String: Any] = ["model": model]
        data["pre_tokenizer"] = settings["pre"]
        var config: [String: Any] = ["tokenizer_class": "PreTrainedTokenizerFast"]
        config["unk_token"] = settings["unk_token"]
        let tokenizer = try PreTrainedTokenizer(
            tokenizerConfig: Config(config as [NSString: Any]), tokenizerData: Config(data as [NSString: Any]))
        #expect(try tokenizer.encodeThrowing(text: Self.native(row.values[2]), addSpecialTokens: false) == row.values[3] as! [Int])
    }

    /// Hugging Face drops such text without a word. Here the caller learns of it.
    @Test("Without an unknown token or byte fallback, text the vocabulary does not have is an error")
    func unencodable() throws {
        let vocab = ["a": 0, "<0xE2>": 1, "<0x82>": 2, "<0xAC>": 3]
        let data: [String: Any] = ["model": ["type": "BPE", "merges": [Any](), "vocab": vocab] as [String: Any]]
        let tokenizer = try PreTrainedTokenizer(
            tokenizerConfig: Config(["tokenizer_class": "PreTrainedTokenizerFast"] as [NSString: Any]),
            tokenizerData: Config(data as [NSString: Any]))
        #expect(throws: TokenizerError.self) { try tokenizer.encodeThrowing(text: "a\u{20AC}", addSpecialTokens: false) }
    }

    /// Normalizer, text, result.
    static let normalizers = #"""
        [{"type":"Replace","pattern":{"String":" "},"content":"\u2581"},"a \u0301b","a\u2581\u0301b"]
        [{"type":"Replace","pattern":{"String":" "},"content":"\u2581"},"a b ","a\u2581b\u2581"]
        [{"type":"Replace","pattern":{"String":"e"},"content":"x"},"e\u0301e","x\u0301x"]
        [{"type":"Replace","pattern":{"String":"\u00e9"},"content":"x"},"e\u0301\u00e9","e\u0301x"]
        [{"type":"Replace","pattern":{"String":"\r"},"content":""},"a\r\nb","a\nb"]
        [{"type":"Replace","pattern":{"String":" "},"content":"$1"},"a b","a$1b"]
        [{"type":"Replace","pattern":{"Regex":" +"},"content":"$1\\"},"a  b","a$1\\b"]
        [{"type":"Replace","pattern":{"String":"aa"},"content":"b"},"aaa","ba"]
        """#

    /// Decoder, tokens, text.
    static let decoders = #"""
        [{"type":"ByteFallback"},["a","<0xE2>","<0x82>","<0xAC>"],"a\u20ac"]
        [{"type":"ByteFallback"},["<0x0A>"],"\n"]
        [{"type":"ByteFallback"},["x","<0x41>"],"xA"]
        [{"type":"ByteFallback"},["<0xZZ>","<0x4>"],"<0xZZ><0x4>"]
        [{"type":"ByteFallback"},[],""]
        [{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},["\u2581Hello","\u2581world","<0x0A>"],"Hello world\n"]
        [{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},["\u2581","\u2581a"]," a"]
        [{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},["\u2581\u0301x"],"\u0301x"]
        [{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},["\u2581a","\u2581\u0301b"],"a \u0301b"]
        [{"type":"Sequence","decoders":[{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},[],""]
        [{"type":"Metaspace","replacement":"\u2581","split":true,"prepend_scheme":"always"},["\u2581Hello","\u2581world"],"Hello world"]
        [{"type":"Metaspace","replacement":"\u2581","split":true,"prepend_scheme":"always"},["\u2581\u0301x","\u2581a"],"\u0301x a"]
        [{"type":"Metaspace","replacement":"\u2581","split":true,"prepend_scheme":"always"},["\u2581a\u2581b","\u2581c\u2581d"],"ab c d"]
        [{"type":"Metaspace","replacement":"\u2581","split":true,"prepend_scheme":"always"},[],""]
        [{"type":"Metaspace","replacement":"\u2581","split":true,"prepend_scheme":"first"},["\u2581Hello","\u2581world"],"Hello world"]
        [{"type":"Metaspace","replacement":"\u2581","split":true,"prepend_scheme":"never"},["\u2581Hello","\u2581world"]," Hello world"]
        [{"type":"Metaspace","replacement":"\u2581","split":true,"prepend_scheme":"never"},["\u2581\u0301x"]," \u0301x"]
        [{"type":"Replace","pattern":{"String":"\u2581"},"content":" "},["\u2581\u0301x","a\u2581b"]," \u0301xa b"]
        [{"type":"Strip","content":"_","start":1,"stop":1},["_a_","__b__"," c "],"a_b_ c "]
        [{"type":"Strip","content":" ","start":0,"stop":1},["a "," \u0301","b  "],"a \u0301b "]
        [{"type":"WordPiece","prefix":"##","cleanup":true},["a","##b",".","c"],"ab. c"]
        [{"type":"WordPiece","prefix":"##","cleanup":true},[],""]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},["a","\u0120b"],"a b"]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},["\u0120b","\u2581c d","\u00c3\u00a9"]," b\u2581c d\u00e9"]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},["\u00c3","\u00a9"],"\u00e9"]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},[],""]
        """#

    /// Vocabulary in id order, settings, text, ids.
    static let unknownText = #"""
        [["<unk>","a","<0xE2>","<0x82>","<0xAC>"],{"unk_token":"<unk>","byte_fallback":true},"a\u20aca",[1,2,3,4,1]]
        [["<unk>","a","<0xE2>","<0x82>","<0xAC>"],{"unk_token":"<unk>","byte_fallback":false},"a\u20aca",[1,0,1]]
        [["<unk>","a","<0xE2>","<0x82>"],{"unk_token":"<unk>","byte_fallback":true},"a\u20aca",[1,0,1]]
        [["<unk>","a"],{"unk_token":"<unk>"},"a\u20ac\u20aca",[1,0,0,1]]
        [["<unk>","a"],{"unk_token":"<unk>","fuse_unk":true},"a\u20ac\u20aca",[1,0,1]]
        [["<unk>","a"],{"unk_token":"<unk>","fuse_unk":true,"pre":{"type":"WhitespaceSplit"}},"a\u20ac \u20aca",[1,0,0,1]]
        """#
}
