import Foundation
import Testing
import VMLXHub

@testable import VMLXTokenizers

/// Every pre-tokenizer cuts the text where Hugging Face tokenizers does.
///
/// They work on code points. `String.range(of:options: .regularExpression)` works on grapheme clusters, and there `\d`
/// also takes a character with a numeric value, such as the Chinese 一, so a model saw pieces it was never trained on.
@Suite("Pre-tokenizers against Hugging Face tokenizers")
struct PreTokenizerReferenceTests {
    struct Row: CustomTestStringConvertible, Sendable {
        let config: String
        let text: String
        let pieces: [String]
        var testDescription: String { "\(config) \(text.debugDescription)" }
    }

    static let rows: [Row] = reference.split(separator: "\n").map { line in
        let row = try! JSONSerialization.jsonObject(with: Data(line.utf8)) as! [Any]
        let config = try! JSONSerialization.data(withJSONObject: row[0], options: .sortedKeys)
        // A native string, as an app has it. Foundation searches a bridged one by code point and hides the difference.
        var text = row[1] as! String
        text.makeContiguousUTF8()
        return Row(config: String(decoding: config, as: UTF8.self), text: text, pieces: row[2] as! [String])
    }

    @Test("The pieces are the same", arguments: rows)
    func samePieces(_ row: Row) throws {
        let config = try JSONSerialization.jsonObject(with: Data(row.config.utf8)) as! [NSString: Any]
        let preTokenizer = try #require(PreTokenizerFactory.fromConfig(config: Config(config)))
        // As code points, because Swift's `String ==` is canonical.
        let codePoints = { (pieces: [String]) in pieces.map { $0.unicodeScalars.map(\.value) } }
        let pieces = preTokenizer(text: row.text)
        #expect(codePoints(pieces) == codePoints(row.pieces), "\(pieces)")
    }

    /// Pre-tokenizer, text and pieces, printed by tokenizers 0.23.2.
    static let reference = #"""
        [{"type":"Digits","individual_digits":true},"a1\u00bdb\u2461x\u0661\u0662",["a","1","\u00bd","b","\u2461","x","\u0661","\u0662"]]
        [{"type":"Digits","individual_digits":true},"\u5c31\u6709\u4e00\u73ed, \u4e09\u4e00 3",["\u5c31\u6709\u4e00\u73ed, \u4e09\u4e00 ","3"]]
        [{"type":"Digits","individual_digits":true},"0\ufe0f\u20e3",["0","\ufe0f\u20e3"]]
        [{"type":"Digits","individual_digits":false},"a1\u00bdb\u2461x\u0661\u0662",["a","1\u00bd","b","\u2461","x","\u0661\u0662"]]
        [{"type":"Digits","individual_digits":false},"\u5c31\u6709\u4e00\u73ed, \u4e09\u4e00 3",["\u5c31\u6709\u4e00\u73ed, \u4e09\u4e00 ","3"]]
        [{"type":"Digits","individual_digits":false},"0\ufe0f\u20e3",["0","\ufe0f\u20e3"]]
        [{"type":"Punctuation"},"Hi!!  a-b\u2026\u00abx\u00bb$+",["Hi","!","!","  a","-","b","\u2026","\u00ab","x","\u00bb","$","+"]]
        [{"type":"Punctuation","behavior":"Isolated"},"Hi!!  a-b\u2026\u00abx\u00bb$+",["Hi","!","!","  a","-","b","\u2026","\u00ab","x","\u00bb","$","+"]]
        [{"type":"Punctuation","behavior":"Contiguous"},"Hi!!  a-b\u2026\u00abx\u00bb$+",["Hi","!!","  a","-","b","\u2026\u00ab","x","\u00bb$+"]]
        [{"type":"Punctuation","behavior":"Removed"},"Hi!!  a-b\u2026\u00abx\u00bb$+",["Hi","  a","b","x"]]
        [{"type":"Punctuation","behavior":"Removed"},"e\u0301! \u0301?",["e\u0301"," \u0301"]]
        [{"type":"Punctuation","behavior":"MergedWithPrevious"},"Hi!!  a-b\u2026\u00abx\u00bb$+",["Hi!","!","  a-","b\u2026","\u00ab","x\u00bb","$","+"]]
        [{"type":"Punctuation","behavior":"MergedWithNext"},"Hi!!  a-b\u2026\u00abx\u00bb$+",["Hi","!","!  a","-b","\u2026","\u00abx","\u00bb","$","+"]]
        [{"type":"Punctuation","behavior":"MergedWithNext"},"e\u0301! \u0301?",["e\u0301","! \u0301","?"]]
        [{"type":"Whitespace"},"hello,world it's",["hello",",","world","it","'","s"]]
        [{"type":"Whitespace"},"x\u000by\u0085z\u00a0w\u3000v\u200bq  ",["x","y","z","w","v","\u200b","q"]]
        [{"type":"Whitespace"},"\u0915\u093f\u0938\u093e\u0928\u094b\u0902 12",["\u0915\u093f\u0938\u093e\u0928\u094b\u0902","12"]]
        [{"type":"WhitespaceSplit"},"hello,world it's",["hello,world","it's"]]
        [{"type":"WhitespaceSplit"},"x\u000by\u0085z\u00a0w\u3000v\u200bq  ",["x","y","z","w","v\u200bq"]]
        [{"type":"WhitespaceSplit"},"a \u0301b",["a","\u0301b"]]
        [{"type":"BertPreTokenizer"},"hello,world!! it's",["hello",",","world","!","!","it","'","s"]]
        [{"type":"BertPreTokenizer"},"x\u000by\u0085z\u00a0w\u3000v\u200bq  ",["x","y","z","w","v\u200bq"]]
        [{"type":"BertPreTokenizer"},"a \u0301b",["a","\u0301b"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"hello,world it's",["\u0120hello",",","world","\u0120it","'s"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"\u0915\u093f\u0938\u093e\u0928\u094b\u0902 12",["\u0120\u00e0\u00a4\u0137","\u00e0\u00a4\u00bf","\u00e0\u00a4\u00b8","\u00e0\u00a4\u00be","\u00e0\u00a4\u00a8","\u00e0\u00a5\u012d\u00e0\u00a4\u0124","\u012012"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"a \u0301b",["\u0120a","\u0120\u00cc\u0123","b"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"x.\r\n\ny",["\u0120x",".","\u010d\u010a","\u010a","y"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"",[]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"hello,world it's",["hello",",","world","\u0120it","'s"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"\u0915\u093f\u0938\u093e\u0928\u094b\u0902 12",["\u00e0\u00a4\u0137","\u00e0\u00a4\u00bf","\u00e0\u00a4\u00b8","\u00e0\u00a4\u00be","\u00e0\u00a4\u00a8","\u00e0\u00a5\u012d\u00e0\u00a4\u0124","\u012012"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"a \u0301b",["a","\u0120\u00cc\u0123","b"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"x.\r\n\ny",["x",".","\u010d\u010a","\u010a","y"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"",[]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false},"hello,world it's",["\u0120hello,world\u0120it's"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false},"\u0915\u093f\u0938\u093e\u0928\u094b\u0902 12",["\u0120\u00e0\u00a4\u0137\u00e0\u00a4\u00bf\u00e0\u00a4\u00b8\u00e0\u00a4\u00be\u00e0\u00a4\u00a8\u00e0\u00a5\u012d\u00e0\u00a4\u0124\u012012"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false},"a \u0301b",["\u0120a\u0120\u00cc\u0123b"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false},"x.\r\n\ny",["\u0120x.\u010d\u010a\u010ay"]]
        [{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":false},"",[]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"hello,world it's",["hello,world\u0120it's"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"\u0915\u093f\u0938\u093e\u0928\u094b\u0902 12",["\u00e0\u00a4\u0137\u00e0\u00a4\u00bf\u00e0\u00a4\u00b8\u00e0\u00a4\u00be\u00e0\u00a4\u00a8\u00e0\u00a5\u012d\u00e0\u00a4\u0124\u012012"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"a \u0301b",["a\u0120\u00cc\u0123b"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"x.\r\n\ny",["x.\u010d\u010a\u010ay"]]
        [{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"",[]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":true},"a b",["\u2581a","\u2581b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":true},"a \u0301b",["\u2581a","\u2581\u0301b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":true}," \u0301",["\u2581\u0301"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":true},"\u2581\u0301x",["\u2581\u0301x"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":true},"",[]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":false},"a b",["\u2581a\u2581b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":false},"a \u0301b",["\u2581a\u2581\u0301b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":false}," \u0301",["\u2581\u0301"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":false},"\u2581\u0301x",["\u2581\u0301x"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":false},"",[]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":true},"a b",["a","\u2581b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":true},"a \u0301b",["a","\u2581\u0301b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":true}," \u0301",["\u2581\u0301"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":true},"\u2581\u0301x",["\u2581\u0301x"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":true},"",[]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":false},"a b",["a\u2581b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":false},"a \u0301b",["a\u2581\u0301b"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":false}," \u0301",["\u2581\u0301"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":false},"\u2581\u0301x",["\u2581\u0301x"]]
        [{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"never","split":false},"",[]]
        [{"type":"Split","pattern":{"String":" "},"behavior":"Isolated","invert":false},"a  \u0301b ",["a"," "," ","\u0301b"," "]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"Isolated","invert":false},"12ab3c",["1","2","ab","3","c"]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"Isolated","invert":true},"12ab3c",["1","2","ab","3","c"]]
        [{"type":"Split","pattern":{"String":" "},"behavior":"Contiguous","invert":false},"a  \u0301b ",["a","  ","\u0301b"," "]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"Contiguous","invert":false},"12ab3c",["12","ab","3","c"]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"Contiguous","invert":true},"12ab3c",["12","ab","3","c"]]
        [{"type":"Split","pattern":{"String":" "},"behavior":"Removed","invert":false},"a  \u0301b ",["a","\u0301b"]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"Removed","invert":false},"12ab3c",["ab","c"]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"Removed","invert":true},"12ab3c",["1","2","3"]]
        [{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithPrevious","invert":false},"a  \u0301b ",["a "," ","\u0301b "]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"MergedWithPrevious","invert":false},"12ab3c",["1","2","ab3","c"]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"MergedWithPrevious","invert":true},"12ab3c",["1","2ab","3c"]]
        [{"type":"Split","pattern":{"String":" "},"behavior":"MergedWithNext","invert":false},"a  \u0301b ",["a"," "," \u0301b"," "]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"MergedWithNext","invert":false},"12ab3c",["1","2ab","3c"]]
        [{"type":"Split","pattern":{"Regex":"\\d"},"behavior":"MergedWithNext","invert":true},"12ab3c",["1","2","ab3","c"]]
        """#
}
