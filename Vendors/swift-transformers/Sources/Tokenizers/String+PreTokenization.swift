import Foundation

import struct VMLXHub.Config

/// Foundation's ICU-backed regular-expression entry points do not treat a
/// literal JSON-decoded CR/LF inside a character class the same way as the
/// Rust `regex` engine used by Hugging Face tokenizers. Tokenizer JSON stores
/// patterns such as `[\r\n]*`; JSON decoding turns those escapes into actual
/// control scalars. With the scalars passed through unchanged Foundation
/// matches `.` and the following newlines as separate pre-tokens, while the
/// canonical tokenizer keeps `.\n\n` together and permits its learned BPE
/// merge (for DSV4, token `.ĊĊ`).
///
/// Re-escape literal control scalars before compiling/matching a tokenizer
/// regex. This preserves the regex's meaning and matches the representation
/// Foundation handles canonically. Existing textual escapes (`\\n`, `\\r`,
/// and so on) are left untouched.
func foundationCompatibleTokenizerRegex(_ pattern: String) -> String {
    var result = ""
    result.reserveCapacity(pattern.utf8.count)
    for scalar in pattern.unicodeScalars {
        switch scalar.value {
        case 0x08: result += #"\x08"#
        case 0x09: result += #"\t"#
        case 0x0A: result += #"\n"#
        case 0x0C: result += #"\f"#
        case 0x0D: result += #"\r"#
        default: result.unicodeScalars.append(scalar)
        }
    }
    return result
}

/// The `pattern` of a pre-tokenizer: a regex, or a string to find as it is. `nil` when there is none or it is invalid.
func tokenizerSplitRegex(_ config: Config) -> NSRegularExpression? {
    let pattern: String
    if let literal = config.pattern.String.string() {
        pattern = NSRegularExpression.escapedPattern(for: literal)
    } else if let regex = config.pattern.Regex.string() {
        pattern = foundationCompatibleTokenizerRegex(regex)
    } else {
        return nil
    }
    // ICU rejects an empty pattern; an empty noncapturing group has
    // the same zero-width split semantics as the serialized regex.
    return try? NSRegularExpression(pattern: pattern.isEmpty ? "(?:)" : pattern)
}

/// What happens to the matches when a text is split at them. The names are those of tokenizer.json.
enum SplitDelimiterBehavior: String {
    case removed = "Removed"
    case isolated = "Isolated"
    case mergedWithPrevious = "MergedWithPrevious"
    case mergedWithNext = "MergedWithNext"
    /// Neighbouring matches stay in one piece.
    case contiguous = "Contiguous"
}

extension String {
    /// The text cut at the matches of `regex`, as `NormalizedString::split` of Hugging Face tokenizers does it. With
    /// `invert`, the text between the matches is what the behavior applies to. There are no empty pieces.
    ///
    /// The matches are made of code points. `String.range(of:options: .regularExpression)` matches whole grapheme
    /// clusters in a native string, which moves the cuts at CR LF, combining marks and Indic vowel signs, and its `\d`
    /// takes characters such as 一. Compile the regex once per pre-tokenizer. Capture groups do not count.
    func split(
        at regex: NSRegularExpression, _ behavior: SplitDelimiterBehavior = .isolated, invert: Bool = false
    ) -> [String] {
        guard !isEmpty else { return [] }
        let utf16View = self.utf16
        let scalars = self.unicodeScalars
        let totalUTF16 = utf16View.count
        var pieces: [Range<Index>] = []
        pieces.reserveCapacity(max(8, totalUTF16 / 4))
        // Of the last span. No span counts as one that is no match, as in the reference.
        var previousIsMatch = false

        func add(_ span: Range<Index>, isMatch: Bool) {
            defer { previousIsMatch = isMatch }
            let joins: Bool
            switch behavior {
            case .removed:
                if !isMatch { pieces.append(span) }
                return
            case .isolated: joins = false
            case .contiguous: joins = isMatch == previousIsMatch
            case .mergedWithPrevious: joins = isMatch && !previousIsMatch
            // Seen from the other end: a match joins the span after it unless that is a match as well.
            case .mergedWithNext: joins = !isMatch && previousIsMatch
            }
            if joins, let last = pieces.last {
                pieces[pieces.count - 1] = last.lowerBound..<span.upperBound
            } else {
                pieces.append(span)
            }
        }

        var utf16Cursor = utf16View.startIndex
        var utf16Offset = 0
        var lastEnd = scalars.startIndex
        regex.enumerateMatches(in: self, options: [], range: NSRange(location: 0, length: totalUTF16)) { match, _, _ in
            guard let nsRange = match?.range, nsRange.location != NSNotFound else { return }
            let loc = nsRange.location
            let len = nsRange.length
            guard loc >= utf16Offset else { return }
            let matchStartUTF16 = utf16View.index(utf16Cursor, offsetBy: loc - utf16Offset)
            let matchEndUTF16 = utf16View.index(matchStartUTF16, offsetBy: len)
            utf16Cursor = matchEndUTF16
            utf16Offset = loc + len
            guard let lower = matchStartUTF16.samePosition(in: scalars),
                  let upper = matchEndUTF16.samePosition(in: scalars)
            else { return }
            if lastEnd < lower {
                add(lastEnd..<lower, isMatch: invert)
            }
            add(lower..<upper, isMatch: !invert)
            lastEnd = upper
        }
        if lastEnd < scalars.endIndex {
            add(lastEnd..<scalars.endIndex, isMatch: invert)
        }
        return pieces.compactMap { $0.isEmpty ? nil : String(scalars[$0]) }
    }

    func ranges(of string: String, options: CompareOptions = .regularExpression) -> [Range<Index>] {
        var result: [Range<Index>] = []
        var start = startIndex
        while let range = range(of: string, options: options, range: start..<endIndex) {
            result.append(range)
            start = range.lowerBound < range.upperBound ? range.upperBound : index(range.lowerBound, offsetBy: 1, limitedBy: endIndex) ?? endIndex
        }
        return result
    }

    func split(by string: String, options: CompareOptions = .regularExpression, includeSeparators: Bool = false, omittingEmptySubsequences: Bool = true) -> [String] {
        var result: [String] = []
        var start = startIndex
        while let range = range(of: string, options: options, range: start..<endIndex) {
            // Prevent empty strings
            if omittingEmptySubsequences, start < range.lowerBound {
                result.append(String(self[start..<range.lowerBound]))
            }
            if includeSeparators {
                result.append(String(self[range]))
            }
            start = range.upperBound
        }

        if omittingEmptySubsequences, start < endIndex {
            result.append(String(self[start...]))
        }
        return result
    }

    /// This version supports capture groups, wheres the one above doesn't
    func split(by captureRegex: NSRegularExpression) -> [String] {
        // Find the matching capture groups
        let selfRange = NSRange(startIndex..<endIndex, in: self)
        let matches = captureRegex.matches(in: self, options: [], range: selfRange)

        if matches.isEmpty { return [self] }

        var result: [String] = []
        var start = startIndex

        for match in matches {
            // IMPORTANT: convert from NSRange to Range<String.Index>
            // https://stackoverflow.com/questions/75543272/convert-a-given-utf8-nsrange-in-a-string-to-a-utf16-nsrange
            guard let matchRange = Range(match.range, in: self) else { continue }

            // Add text before the match
            if start < matchRange.lowerBound {
                result.append(String(self[start..<matchRange.lowerBound]))
            }

            // Move start to after the match
            start = matchRange.upperBound

            // Append separator, supporting capture groups
            for r in (0..<match.numberOfRanges).reversed() {
                let nsRange = match.range(at: r)
                if let sepRange = Range(nsRange, in: self) {
                    result.append(String(self[sepRange]))
                    break
                }
            }
        }

        // Append remaining suffix
        if start < endIndex {
            result.append(String(self[start...]))
        }

        return result
    }
}
