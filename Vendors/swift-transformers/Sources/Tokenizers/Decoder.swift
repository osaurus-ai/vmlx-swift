//
//  Decoder.swift
//
//
//  Created by Pedro Cuenca on 17/7/23.
//

import Foundation
import VMLXHub

/// A protocol for decoding operations that convert tokens back to readable text.
///
/// Decoders handle the reverse transformation of tokens into human-readable text,
/// performing operations like removing special prefixes, converting byte representations
/// back to characters, and joining token pieces into words.
public protocol Decoder {
    /// Decodes tokens back into text components.
    ///
    /// - Parameter tokens: The token strings to decode
    /// - Returns: An array of decoded text components
    func decode(tokens: [String]) -> [String]

    /// Function call syntax for token decoding.
    ///
    /// - Parameter tokens: The token strings to decode
    /// - Returns: An array of decoded text components
    func callAsFunction(tokens: [String]) -> [String]

    /// Initializes the decoder from configuration.
    ///
    /// - Parameter config: The configuration for this decoder
    init(config: Config)
}

extension Decoder {
    func callAsFunction(tokens: [String]) -> [String] {
        decode(tokens: tokens)
    }
}

enum DecoderType: String {
    case Sequence
    case WordPiece
    case ByteLevel
    case Replace
    case ByteFallback
    case Fuse
    case Strip
    case Metaspace
    case Unknown = ""
}

struct DecoderFactory {
    static func fromConfig(config: Config?, addedTokens: Set<String>? = nil) -> Decoder? {
        // TODO: not sure if we need to include `addedTokens` in all the decoder initializers (and the protocol)
        guard let config else { return nil }
        guard let typeName = config.type.string() else { return nil }
        let type = DecoderType(rawValue: typeName)
        switch type {
        case .Sequence: return DecoderSequence(config: config)
        case .ByteLevel: return ByteLevelDecoder(config: config, addedTokens: addedTokens)
        case .Replace: return ReplaceDecoder(config: config)
        case .ByteFallback: return ByteFallbackDecoder(config: config)
        case .Fuse: return FuseDecoder(config: config)
        case .Strip: return StripDecoder(config: config)
        case .Metaspace: return MetaspaceDecoder(config: config)
        case .WordPiece: return WordPieceDecoder(config: config)
        default: fatalError("Unsupported Decoder type: \(typeName)")
        }
    }
}

class WordPieceDecoder: Decoder {
    let prefix: String
    let cleanup: Bool

    /// https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/decoders/wordpiece.rs#L31
    private let re = try! NSRegularExpression(pattern: "\\s(\\.|\\?|\\!|\\,|'\\s|n't|'m|'s|'ve|'re)", options: [])

    required init(config: Config) {
        guard let prefix = config.prefix.string() else { fatalError("Missing `prefix` configuration for WordPieceDecoder.") }
        self.prefix = prefix
        cleanup = config.cleanup.boolean(or: false)
    }

    func decode(tokens: [String]) -> [String] {
        guard let first = tokens.first else { return [] }
        return [cleanup ? cleanUpTokenization(first) : first]
            + tokens.dropFirst().map { token in
                let token = token.hasPrefix(prefix) ? token.replacingCharacters(in: token.range(of: prefix)!, with: "") : " \(token)"
                return cleanup ? cleanUpTokenization(token) : token
            }
    }

    /// https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/decoders/wordpiece.rs#L40
    private func cleanUpTokenization(_ token: String) -> String {
        let range = NSRange(location: 0, length: token.utf16.count)
        return re.stringByReplacingMatches(in: token, options: [], range: range, withTemplate: "$1")
            .replacingOccurrences(of: " do not", with: " don't")
    }
}

class DecoderSequence: Decoder {
    let decoders: [Decoder]

    required init(config: Config) {
        guard let configs = config.decoders.array() else { fatalError("No decoders in Sequence") }
        decoders = configs.compactMap { DecoderFactory.fromConfig(config: $0) }
    }

    func decode(tokens: [String]) -> [String] {
        decoders.reduce(tokens) { current, decoder in
            decoder(tokens: current)
        }
    }
}

class ByteLevelDecoder: Decoder {
    let addedTokens: Set<String>

    required init(config: Config) {
        addedTokens = []
    }

    init(config: Config, addedTokens: Set<String>?) {
        self.addedTokens = addedTokens ?? []
    }

    func decode(tokens: [String]) -> [String] {
        var subTexts: [String] = []
        var bytes: [UInt8] = []

        func flush() {
            guard !bytes.isEmpty else { return }
            subTexts.append(String(decoding: bytes, as: UTF8.self))
            bytes.removeAll()
        }

        for token in tokens {
            if addedTokens.contains(token) {
                flush()
                subTexts.append(token)
            } else {
                bytes += byteLevelDecode(token)
            }
        }
        flush()
        return subTexts
    }
}

class ReplaceDecoder: Decoder {
    let pattern: StringReplacePattern?

    required init(config: Config) {
        pattern = StringReplacePattern.from(config: config)
    }

    func decode(tokens: [String]) -> [String] {
        guard let pattern else { return tokens }
        return tokens.map { pattern.replace($0) }
    }
}

class ByteFallbackDecoder: Decoder {
    required init(config: Config) {}

    func decode(tokens: [String]) -> [String] {
        var newTokens: [String] = []
        var bytes: [UInt8] = []

        func parseByte(_ token: String) -> UInt8? {
            guard token.utf8.count == 6, token.hasPrefix("<0x"), token.hasSuffix(">") else { return nil }
            return UInt8(token.dropFirst(3).prefix(2), radix: 16)
        }

        func flush() {
            guard !bytes.isEmpty else { return }
            newTokens.append(String(decoding: bytes, as: UTF8.self))
            bytes.removeAll()
        }

        for token in tokens {
            if let byte = parseByte(token) {
                bytes.append(byte)
            } else {
                flush()
                newTokens.append(token)
            }
        }
        flush()
        return newTokens
    }
}

class FuseDecoder: Decoder {
    required init(config: Config) {}

    func decode(tokens: [String]) -> [String] {
        [tokens.joined(separator: "")]
    }
}

class StripDecoder: Decoder {
    let content: Unicode.Scalar
    let start: Int
    let stop: Int

    required init(config: Config) {
        guard let content = config.content.string()?.unicodeScalars.first else { fatalError("Incorrect StripDecoder configuration: can't parse `content`.") }
        guard let start = config.start.integer() else { fatalError("Incorrect StripDecoder configuration: can't parse `start`.") }
        guard let stop = config.stop.integer() else { fatalError("Incorrect StripDecoder configuration: can't parse `stop`.") }
        self.content = content
        self.start = start
        self.stop = stop
    }

    func decode(tokens: [String]) -> [String] {
        tokens.map { token in
            var scalars = Substring(token).unicodeScalars
            for _ in 0..<start where scalars.first == content { scalars.removeFirst() }
            for _ in 0..<stop where scalars.last == content { scalars.removeLast() }
            return String(scalars)
        }
    }
}

class MetaspaceDecoder: Decoder {
    /// Whether the pre-tokenizer put a space before the text, which decoding then takes away.
    let addPrefixSpace: Bool
    let replacement: String

    required init(config: Config) {
        addPrefixSpace = MetaspacePreTokenizer(config: config).prependScheme != .never
        replacement = config.replacement.string(or: "▁")
    }

    func decode(tokens: [String]) -> [String] {
        tokens.enumerated().map { index, token in
            let space = index == 0 && addPrefixSpace ? "" : " "
            return token.replacingOccurrences(of: replacement, with: space, options: .literal)
        }
    }
}
