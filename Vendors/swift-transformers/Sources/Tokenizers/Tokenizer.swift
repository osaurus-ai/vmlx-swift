//
//  Tokenizer.swift
//
//
//  Created by Pedro Cuenca on 6/5/23.
//

import Foundation
import VMLXHub
import VMLXJinja

/// A type alias for chat messages, represented as key-value pairs.
public typealias Message = [String: any Sendable]

/// A type alias for tool specifications used in chat templating.
public typealias ToolSpec = [String: any Sendable]

/// Preserve an explicitly recorded tool argument order at the Jinja boundary.
/// The sidecar is internal history metadata, never a field in a rendered call.
/// Missing, duplicate or stale key lists leave the existing canonical order alone.
func chatTemplateMessageValue(_ message: Message) throws -> Value {
    let key = "_vmlx_tool_argument_orders"
    let orders = message[key] as? [[String]]
    var visibleMessage = message
    visibleMessage.removeValue(forKey: key)
    let value = try Value(any: visibleMessage)
    guard let orders, case .object(var object) = value,
        case .array(var calls) = object["tool_calls"], orders.count == calls.count
    else { return value }

    func reordered(_ value: Value?, using order: [String]) -> Value? {
        guard case .object(let arguments) = value,
            order.count == arguments.count, Set(order).count == order.count,
            Set(order) == Set(arguments.keys)
        else { return value }
        var result = OrderedDictionary<String, Value>()
        for key in order { result[key] = arguments[key] }
        return .object(result)
    }

    for index in calls.indices {
        guard case .object(var call) = calls[index] else { continue }
        if let arguments = call["arguments"] {
            call["arguments"] = reordered(arguments, using: orders[index])
        }
        if case .object(var function) = call["function"] {
            if let arguments = function["arguments"] {
                function["arguments"] = reordered(arguments, using: orders[index])
            }
            call["function"] = .object(function)
        }
        calls[index] = .object(call)
    }
    object["tool_calls"] = .array(calls)
    return .object(object)
}

/// Errors that can occur during tokenizer operations.
public enum TokenizerError: LocalizedError {
    case missingConfig
    case missingTokenizerClassInConfig
    case unsupportedTokenizer(String)
    case missingVocab
    case malformedVocab
    case chatTemplate(String)
    case missingChatTemplate
    case tooLong(String)
    /// A piece the vocabulary cannot represent, in a tokenizer that declares no unknown
    /// token to stand in for it. Usually a chat-template control marker the bundle never
    /// shipped.
    case unencodableToken(String)
    case mismatchedConfig(String)

    public var errorDescription: String? {
        switch self {
        case .missingConfig:
            String(localized: "Tokenizer configuration is missing.", comment: "Error when tokenizer config cannot be found")
        case .missingTokenizerClassInConfig:
            String(localized: "The tokenizer class is not specified in the configuration.", comment: "Error when tokenizer_class is missing in config")
        case let .unsupportedTokenizer(name):
            String(localized: "The tokenizer type '\(name)' is not supported.", comment: "Error when tokenizer type is not supported")
        case .missingVocab:
            String(localized: "Vocabulary file is missing from the tokenizer configuration.", comment: "Error when vocab file is missing")
        case .malformedVocab:
            String(localized: "The vocabulary file is malformed or corrupted.", comment: "Error when vocab file is malformed")
        case let .chatTemplate(message):
            String(localized: "Chat template error: \(message)", comment: "Error with chat template")
        case .missingChatTemplate:
            String(localized: "This tokenizer does not have a chat template, and no template was passed.")
        case let .unencodableToken(token):
            String(
                localized:
                    "The tokenizer cannot encode '\(token)': it is not in the vocabulary and this model declares no unknown token.",
                comment: "Error when a token has no id and there is no unknown token to fall back on")
        case let .tooLong(message):
            String(localized: "Input is too long: \(message)", comment: "Error when input exceeds maximum length")
        case let .mismatchedConfig(message):
            String(localized: "Tokenizer configuration mismatch: \(message)", comment: "Error when tokenizer configuration is inconsistent")
        }
    }
}

/// A protocol defining the core tokenization functionality.
///
/// This protocol defines the fundamental operations that any tokenization model must support,
/// including converting between text and tokens, and between tokens and their numeric IDs.
public protocol TokenizingModel {
    /// Tokenizes the input text into a sequence of tokens.
    ///
    /// - Parameter text: The input text to tokenize
    /// - Returns: An array of tokens as strings
    func tokenize(text: String) -> [String]

    /// Alias for `tokenize` that allows the instance to be called as a function.
    ///
    /// - Parameter text: The input text to tokenize
    /// - Returns: An array of tokens as strings
    func callAsFunction(_ text: String) -> [String]

    /// Converts a token string to its corresponding numeric ID.
    ///
    /// - Parameter token: The token string to convert
    /// - Returns: The numeric ID of the token, or nil if the token is not in the vocabulary
    func convertTokenToId(_ token: String) -> Int?

    /// Converts multiple token strings to their corresponding numeric IDs.
    ///
    /// - Parameter tokens: An array of token strings to convert
    /// - Returns: An array of numeric IDs, with nil values for tokens not in the vocabulary
    func convertTokensToIds(_ tokens: [String]) -> [Int?]

    /// Converts a numeric token ID back to its string representation.
    ///
    /// - Parameter id: The numeric token ID to convert
    /// - Returns: The token string, or nil if the ID is not valid
    func convertIdToToken(_ id: Int) -> String?

    /// Converts multiple numeric token IDs back to their string representations.
    ///
    /// - Parameter ids: An array of numeric token IDs to convert
    /// - Returns: An array of token strings, with nil values for invalid IDs
    func convertIdsToTokens(_ ids: [Int]) -> [String?]

    /// The beginning-of-sequence token string, if defined.
    var bosToken: String? { get }

    /// The numeric ID of the beginning-of-sequence token, if defined.
    var bosTokenId: Int? { get }

    /// The end-of-sequence token string, if defined.
    var eosToken: String? { get }

    /// The numeric ID of the end-of-sequence token, if defined.
    var eosTokenId: Int? { get }

    /// The unknown token string used for out-of-vocabulary words.
    var unknownToken: String? { get }

    /// The numeric ID of the unknown token.
    var unknownTokenId: Int? { get }

    /// Whether consecutive unknown tokens should be fused together.
    var fuseUnknownTokens: Bool { get }
}

/// Helper - possibly to be moved somewhere else
func addedTokenAsString(_ addedToken: Config?) -> String? {
    guard let addedToken else { return nil }
    if let stringValue = addedToken.string() {
        return stringValue
    }
    // This is possibly a serialization of the AddedToken class
    // TODO: support lstrip, rstrip, normalized, etc.
    return addedToken.content.string()
}

public extension TokenizingModel {
    func callAsFunction(_ text: String) -> [String] {
        tokenize(text: text)
    }

    func convertTokensToIds(_ tokens: [String]) -> [Int?] {
        tokens.map { convertTokenToId($0) }
    }

    func convertIdsToTokens(_ ids: [Int]) -> [String?] {
        ids.map { convertIdToToken($0) }
    }
}

/// A tokenizer model that can be initialized from Hugging Face Hub configuration data.
///
/// This protocol extends `TokenizingModel` with the ability to be created from configuration
/// files typically found in tokenizer repositories on the Hugging Face Hub.
public protocol PreTrainedTokenizerModel: TokenizingModel {
    /// Initializes a tokenizer model from configuration data.
    ///
    /// - Parameters:
    ///   - tokenizerConfig: The tokenizer configuration (typically from tokenizer_config.json)
    ///   - tokenizerData: The tokenizer data (typically from tokenizer.json)
    ///   - addedTokens: A dictionary mapping added token strings to their IDs
    /// - Throws: `TokenizerError` if the configuration is invalid or missing required data
    init(tokenizerConfig: Config, tokenizerData: Config, addedTokens: [String: Int]) throws
}

enum TokenizerModel {
    static let knownTokenizers: [String: PreTrainedTokenizerModel.Type] = [
        "BertTokenizer": BertTokenizer.self,
        "CodeGenTokenizer": BPETokenizer.self,
        "CodeLlamaTokenizer": BPETokenizer.self,
        "CohereTokenizer": BPETokenizer.self,
        "DistilbertTokenizer": BertTokenizer.self,
        "DistilBertTokenizer": BertTokenizer.self,
        "FalconTokenizer": BPETokenizer.self,
        "GemmaTokenizer": BPETokenizer.self,
        "GPT2Tokenizer": BPETokenizer.self,
        "LlamaTokenizer": BPETokenizer.self,
        "RobertaTokenizer": BPETokenizer.self,
        "T5Tokenizer": T5Tokenizer.self,
        "TokenizersBackend": BPETokenizer.self,
        "PreTrainedTokenizer": BPETokenizer.self,
        "Qwen2Tokenizer": BPETokenizer.self,
        "Qwen3Tokenizer": BPETokenizer.self,
        "Qwen3_5Tokenizer": BPETokenizer.self,
        "Qwen4Tokenizer": BPETokenizer.self,
        "MiniCPMOTokenizer": BPETokenizer.self,
        "MiniCPMVTokenizer": BPETokenizer.self,
        "WhisperTokenizer": BPETokenizer.self,
        "XLMRobertaTokenizer": UnigramTokenizer.self,
        "Xlm-RobertaTokenizer": UnigramTokenizer.self,
    ]

    static func unknownToken(from tokenizerConfig: Config) -> String? {
        tokenizerConfig.unkToken.content.string() ?? tokenizerConfig.unkToken.string()
    }

    static func from(tokenizerConfig: Config, tokenizerData: Config, addedTokens: [String: Int], strict: Bool = true) throws -> TokenizingModel {
        guard let tokenizerClassName = tokenizerConfig.tokenizerClass.string() else {
            throw TokenizerError.missingTokenizerClassInConfig
        }

        // Some tokenizer_class entries use a Fast suffix
        let tokenizerName = tokenizerClassName.replacingOccurrences(of: "Fast", with: "")
        // Fallback to BPETokenizer if class is not explicitly registered
        let tokenizerClass = TokenizerModel.knownTokenizers[tokenizerName] ?? BPETokenizer.self
        if TokenizerModel.knownTokenizers[tokenizerName] == nil {
            if strict {
                throw TokenizerError.unsupportedTokenizer(tokenizerName)
            } else {
                print("Warning: Tokenizer model class \(tokenizerName) is not registered, falling back to a standard BPE implementation.")
            }
        }
        return try tokenizerClass.init(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, addedTokens: addedTokens)
    }
}

/// Arguments for specifying chat templates when applying chat formatting.
public enum ChatTemplateArgument {
    /// A Jinja template to use for the conversation.
    ///
    /// Normally it is not necessary to provide a template, since it will be read from the tokenizer config.
    case literal(String)

    /// For models whose tokenizer config includes multiple chat templates, the template can be specified by name.
    ///
    /// Normally this is not necessary.
    case name(String)
}

/// A complete tokenizer interface supporting encoding, decoding, and chat template functionality.
///
/// This is the main protocol that defines all tokenizer operations, including text processing,
/// chat template application, and special token handling.
/// A lossless piece from a plain ByteLevel decoder. Added tokens terminate
/// the preceding byte run and are emitted literally, including non-special ones.
public enum ByteLevelDecodingPiece: Sendable {
    case bytes([UInt8])
    case literal(String)
    case ignored
}

public protocol Tokenizer: Sendable {
    /// Available only when incremental byte decoding is equivalent to decode.
    /// Generation retains special tokens, matching skipSpecialTokens=false.
    var incrementalByteLevelDecoder: (@Sendable (Int) -> ByteLevelDecodingPiece)? { get }

    /// A true result guarantees that decoding through this ID and decoding
    /// subsequent IDs separately yields exactly the same UTF-8 as decoding
    /// them together, with special tokens kept. Nil requires full replay.
    var isDecodingBoundary: (@Sendable (Int) -> Bool)? { get }

    /// Tokenizes the input text into a sequence of tokens.
    ///
    /// - Parameter text: The input text to tokenize
    /// - Returns: An array of tokens as strings
    func tokenize(text: String) -> [String]

    /// Encodes text into token IDs with special tokens included by default.
    ///
    /// This is the main entry point for most tokenization tasks.
    ///
    /// - Parameter text: The input text to encode
    /// - Returns: An array of token IDs
    func encode(text: String) -> [Int]

    /// Encodes text into token IDs with optional special token handling.
    ///
    /// - Parameters:
    ///   - text: The input text to encode
    ///   - addSpecialTokens: Whether to add special tokens (e.g., BOS, EOS)
    /// - Returns: An array of token IDs
    func encode(text: String, addSpecialTokens: Bool) -> [Int]

    /// `encode`, but a token the vocabulary cannot represent is reported rather than fatal.
    ///
    /// `encode` force-unwraps the token→id lookup, so a piece that is absent from the vocab
    /// in a tokenizer that declares no unknown token takes the process down. Callers that
    /// feed the tokenizer text they did not author — a chat template's control markers, say —
    /// need to be able to survive a bundle that never shipped one of those markers.
    ///
    /// - Throws: `TokenizerError.unencodableToken` naming the offending piece.
    func encodeThrowing(text: String, addSpecialTokens: Bool) throws -> [Int]

    /// Function call syntax for encoding text.
    ///
    /// - Parameters:
    ///   - text: The input text to encode
    ///   - addSpecialTokens: Whether to add special tokens
    /// - Returns: An array of token IDs
    func callAsFunction(_ text: String, addSpecialTokens: Bool) -> [Int]

    /// Decodes token IDs back into text with special tokens included.
    ///
    /// - Parameter tokens: The token IDs to decode
    /// - Returns: The decoded text string
    func decode(tokens: [Int]) -> String

    /// Decodes token IDs back into text with optional special token handling.
    ///
    /// - Parameters:
    ///   - tokens: The token IDs to decode
    ///   - skipSpecialTokens: Whether to skip special tokens in the output
    /// - Returns: The decoded text string
    func decode(tokens: [Int], skipSpecialTokens: Bool) -> String

    /// Converts a token string to its corresponding numeric ID.
    ///
    /// - Parameter token: The token string to convert
    /// - Returns: The numeric ID of the token, or nil if not found
    func convertTokenToId(_ token: String) -> Int?

    /// Converts multiple token strings to their corresponding numeric IDs.
    ///
    /// - Parameter tokens: An array of token strings to convert
    /// - Returns: An array of numeric IDs, with nil values for unknown tokens
    func convertTokensToIds(_ tokens: [String]) -> [Int?]

    /// Converts a numeric token ID back to its string representation.
    ///
    /// - Parameter id: The numeric token ID to convert
    /// - Returns: The token string, or nil if the ID is invalid
    func convertIdToToken(_ id: Int) -> String?

    /// Converts multiple numeric token IDs back to their string representations.
    ///
    /// - Parameter ids: An array of numeric token IDs to convert
    /// - Returns: An array of token strings, with nil values for invalid IDs
    func convertIdsToTokens(_ ids: [Int]) -> [String?]

    /// The beginning-of-sequence token string, if defined.
    var bosToken: String? { get }

    /// The numeric ID of the beginning-of-sequence token, if defined.
    var bosTokenId: Int? { get }

    /// The end-of-sequence token string, if defined.
    var eosToken: String? { get }

    /// The numeric ID of the end-of-sequence token, if defined.
    var eosTokenId: Int? { get }

    /// The unknown token string used for out-of-vocabulary words.
    var unknownToken: String? { get }

    /// The numeric ID of the unknown token.
    var unknownTokenId: Int? { get }

    /// Whether this tokenizer has a chat template configured.
    var hasChatTemplate: Bool { get }

    /// Configured source selected by the ordinary default/tool-use contract.
    /// Allows adapters to recognize native grammars without guessing from BOS tokens.
    func configuredChatTemplate(forTools: Bool) -> String?

    /// Applies the configured chat template to format messages for model input.
    ///
    /// - Parameter messages: Array of message dictionaries representing the conversation
    /// - Returns: Token IDs for the formatted conversation
    /// - Throws: `TokenizerError` if template application fails or no template is available
    func applyChatTemplate(messages: [Message]) throws -> [Int]

    /// Applies the configured chat template with optional tool specifications.
    ///
    /// - Parameters:
    ///   - messages: Array of message dictionaries representing the conversation
    ///   - tools: Optional array of tool specifications for function calling
    /// - Returns: Token IDs for the formatted conversation
    /// - Throws: `TokenizerError` if template application fails or no template is available
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int]

    /// Applies the configured chat template with tools and additional context.
    ///
    /// - Parameters:
    ///   - messages: Array of message dictionaries representing the conversation
    ///   - tools: Optional array of tool specifications for function calling
    ///   - additionalContext: Additional context variables for template rendering
    /// - Returns: Token IDs for the formatted conversation
    /// - Throws: `TokenizerError` if template application fails or no template is available
    func applyChatTemplate(messages: [Message], tools: [ToolSpec]?, additionalContext: [String: any Sendable]?) throws -> [Int]

    /// Applies a specific chat template to format messages.
    ///
    /// - Parameters:
    ///   - messages: Array of message dictionaries representing the conversation
    ///   - chatTemplate: The chat template to use (literal template or template name)
    /// - Returns: Token IDs for the formatted conversation
    /// - Throws: `TokenizerError` if template application fails
    func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int]

    /// Applies a chat template provided as a literal string.
    ///
    /// - Parameters:
    ///   - messages: Array of message dictionaries representing the conversation
    ///   - chatTemplate: The Jinja template string to use for formatting
    /// - Returns: Token IDs for the formatted conversation
    /// - Throws: `TokenizerError` if template application fails
    func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int]

    /// Applies a chat template with full control over all parameters.
    ///
    /// - Parameters:
    ///   - messages: Array of message dictionaries representing the conversation
    ///   - chatTemplate: Optional chat template specification
    ///   - addGenerationPrompt: Whether to add a generation prompt for the assistant
    ///   - truncation: Whether to truncate if the result exceeds maximum length
    ///   - maxLength: Maximum allowed token length
    ///   - tools: Optional array of tool specifications for function calling
    /// - Returns: Token IDs for the formatted conversation
    /// - Throws: `TokenizerError` if template application fails
    func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument?,
        addGenerationPrompt: Bool,
        truncation: Bool,
        maxLength: Int?,
        tools: [ToolSpec]?
    ) throws -> [Int]

    /// Applies a chat template with full control over all parameters including additional context.
    ///
    /// - Parameters:
    ///   - messages: Array of message dictionaries representing the conversation
    ///   - chatTemplate: Optional chat template specification
    ///   - addGenerationPrompt: Whether to add a generation prompt for the assistant
    ///   - truncation: Whether to truncate if the result exceeds maximum length
    ///   - maxLength: Maximum allowed token length
    ///   - tools: Optional array of tool specifications for function calling
    ///   - additionalContext: Additional context variables for template rendering
    /// - Returns: Token IDs for the formatted conversation
    /// - Throws: `TokenizerError` if template application fails
    func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument?,
        addGenerationPrompt: Bool,
        truncation: Bool,
        maxLength: Int?,
        tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int]
}

extension Tokenizer {
    public var incrementalByteLevelDecoder: (@Sendable (Int) -> ByteLevelDecodingPiece)? { nil }

    public var isDecodingBoundary: (@Sendable (Int) -> Bool)? { nil }
    public var hasChatTemplate: Bool { false }
    public func configuredChatTemplate(forTools: Bool) -> String? { nil }

    /// Default: defer to `encode`.
    ///
    /// `PreTrainedTokenizer` overrides this with a real implementation, and it is the type
    /// that force-unwraps the token→id lookup — so it is the one that could take the process
    /// down, and the one that now reports instead. A conformer that cannot fail that way loses
    /// nothing by inheriting this; a conformer that CAN must override it, or it keeps the trap.
    public func encodeThrowing(text: String, addSpecialTokens: Bool = true) throws -> [Int] {
        encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    /// Call previous signature for backwards compatibility
    func applyChatTemplate(
        messages: [Message],
        // A chat template can optionally be provided or specified by name when several templates are included in the tokenizer config. Normally this is not necessary.
        chatTemplate: ChatTemplateArgument?,
        addGenerationPrompt: Bool,
        truncation: Bool,
        maxLength: Int?,
        tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        if additionalContext == nil {
            try applyChatTemplate(
                messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt, truncation: truncation, maxLength: maxLength,
                tools: tools
            )
        } else {
            throw TokenizerError.chatTemplate("Not implemented")
        }
    }
}

public extension Tokenizer {
    func callAsFunction(_ text: String, addSpecialTokens: Bool = true) -> [Int] {
        encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokens: [Int]) -> String {
        decode(tokens: tokens, skipSpecialTokens: false)
    }

    func convertTokensToIds(_ tokens: [String]) -> [Int?] {
        tokens.map { convertTokenToId($0) }
    }

    func convertIdsToTokens(_ ids: [Int]) -> [String?] {
        ids.map { convertIdToToken($0) }
    }
}

let specialTokenAttributes: [String] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "additional_special_tokens",
]

/// A comprehensive tokenizer implementation supporting pre-trained models from Hugging Face.
///
/// This class provides a complete tokenizer implementation that can be initialized from
/// Hugging Face Hub configuration files and supports all standard tokenization operations
/// including chat template application, normalization, pre-tokenization, and post-processing.
public class PreTrainedTokenizer: @unchecked Sendable, Tokenizer {
    let model: TokenizingModel

    public var bosToken: String? { model.bosToken }
    public var bosTokenId: Int? { model.bosTokenId }
    public var eosToken: String? { model.eosToken }
    public var eosTokenId: Int? { model.eosTokenId }
    public var unknownToken: String? { model.unknownToken }
    public var unknownTokenId: Int? { model.unknownTokenId }
    public var fuseUnknownTokens: Bool { model.fuseUnknownTokens }

    let addedTokens: Set<String>
    let specialTokens: [String: Int]
    let addedTokensRegex: NSRegularExpression?
    /// Fast path for the regex above. Non-nil only when no added token uses lstrip/rstrip, so the
    /// match is purely literal. See AddedTokenTrie for why this exists.
    let addedTokensTrie: AddedTokenTrie?

    private let preTokenizer: PreTokenizer?
    private let normalizer: Normalizer?
    private let postProcessor: PostProcessor?
    private let decoder: Decoder?
    private let tokenizerConfig: Config

    private let cleanUpTokenizationSpaces: Bool

    public var isDecodingBoundary: (@Sendable (Int) -> Bool)? {
        // Only a token-local replacement followed by byte fallback and
        // concatenation. Additional filters (e.g. Strip) can span a cut.
        guard type(of: self) == PreTrainedTokenizer.self,
              let pipeline = decoder as? DecoderSequence,
              pipeline.decoders.count == 3,
              let replace = pipeline.decoders[0] as? ReplaceDecoder,
              case .string("▁", " ")? = replace.pattern,
              pipeline.decoders[1] is ByteFallbackDecoder,
              pipeline.decoders[2] is FuseDecoder else { return nil }

        return { [self] id in
            // A terminal <0xHH> run is invisible until a literal closes it.
            // These ASCII endings are literals unaffected by replacement,
            // and cannot participate in any cleanUp(text:) substitution.
            guard let byte = model.convertIdToToken(id)?.utf8.last else { return false }
            switch byte {
            case 10, 48...57, 65...90: return true
            case 97...122: return !"emnrstv".utf8.contains(byte)
            default: return false
            }
        }
    }

    public var incrementalByteLevelDecoder: (@Sendable (Int) -> ByteLevelDecodingPiece)? {
        // Do not bypass subclass overrides, decoder sequences, or cleanup rules.
        guard type(of: self) == PreTrainedTokenizer.self,
              decoder is ByteLevelDecoder, !cleanUpTokenizationSpaces else { return nil }
        return { [self] id in
            guard let token = model.convertIdToToken(id) else { return .ignored }
            if addedTokens.contains(token) { return .literal(token) }
            // Same mapping and invalid-vocabulary contract as ByteLevelDecoder.
            return .bytes(token.map { byteDecoder[String($0)]! })
        }
    }

    /// Cache for compiled Jinja templates keyed by their literal template string
    private var compiledChatTemplateCache: [String: Template] = [:]

    /// Precomputed special-token Jinja context entries from `tokenizer_config.json`.
    private let specialTokenContextValues: [String: VMLXJinja.Value]

    /// True when `postProcess(tokens, addSpecialTokens: false)` is guaranteed
    /// to return `tokens` unchanged, allowing `encode(..., addSpecialTokens: false)`
    /// to consume cached section token IDs directly without re-running `postProcess`
    /// or `convertTokenToId`.
    private let postProcessorIsIdentityWithoutSpecialTokens: Bool

    /// Byte-exact cache key for an added-token-delimited section.
    private struct SectionCacheKey: Hashable, Sendable {
        let text: UTF8TokenKey
        let isFirstSection: Bool
    }

    private struct SectionCacheEntry: Sendable {
        let tokens: [String]
        let ids: [Int]?
        let byteWeight: Int
    }

    /// Bounded per-tokenizer section cache so repeated prompts, growing multi-turn
    /// conversations, and cache-boundary probes only tokenize newly added sections.
    private var sectionTokenCache: [SectionCacheKey: SectionCacheEntry] = [:]
    private var sectionTokenCacheBytes: Int = 0
    private let sectionCacheEnabled: Bool
    private static let maxSectionCacheEntries = 2_048
    private static let maxSectionCacheBytes = 16 * 1024 * 1024

    /// Lock to protect the compiled chat template and section caches from concurrent access
    private let cacheLock = NSLock()

    /// Initializes a tokenizer from Hugging Face configuration files.
    ///
    /// - Parameters:
    ///   - tokenizerConfig: Configuration from tokenizer_config.json
    ///   - tokenizerData: Configuration from tokenizer.json
    ///   - strict: Whether to enforce strict validation of tokenizer types
    /// - Throws: `TokenizerError` if configuration is invalid or tokenizer type is unsupported
    public required init(tokenizerConfig: Config, tokenizerData: Config, strict: Bool = true) throws {
        var addedTokens: [String: Int] = [:]
        var specialTokens: [String: Int] = [:]
        for addedToken in tokenizerData["addedTokens"].array(or: []) {
            guard let id = addedToken["id"].integer() else { continue } // malformed: token with no id
            guard let content = addedToken.content.string() else { continue } // malformed: token with no content
            addedTokens[content] = id

            if addedToken["special"].boolean(or: false) {
                specialTokens[content] = id
            }
        }

        // Convert to tuples for easier access, then sort by length (descending) to avoid early partial matches
        // (https://github.com/xenova/transformers.js/commit/c305c3824f628f1f02806a6310bd3b18b0f7f8f5)
        let unwrappedAddedTokens: [(content: String, prefix: Bool, suffix: Bool)] = (tokenizerData["addedTokens"].array(or: [])).compactMap { addedToken -> (String, Bool, Bool)? in
            guard let content = addedToken.content.string() else { return nil }
            if Self.isUnusedPlaceholderAddedToken(content) {
                return nil
            }
            let prefix = addedToken["lstrip"].boolean(or: false)
            let suffix = addedToken["rstrip"].boolean(or: false)
            return (content: content, prefix: prefix, suffix: suffix)
        }.sorted {
            $0.content.count > $1.content.count
        }

        // then concatenate into regular expression
        let addedTokensRegexString = unwrappedAddedTokens.map {
            let token = NSRegularExpression.escapedPattern(for: $0.content)
            let prefix = $0.prefix ? #"\s*"# : ""
            let suffix = $0.suffix ? #"\s*"# : ""
            return "\(prefix)(\(token))\(suffix)"
        }.joined(separator: "|")
        addedTokensRegex = try? NSRegularExpression(pattern: addedTokensRegexString, options: [])
        // Literal-only bundles get the trie; lstrip/rstrip mean the pattern is not a literal set,
        // so those keep the regex. Built once, like the regex — the per-request cost is the SCAN.
        // `SWIFT_TRANSFORMERS_NO_ADDED_TOKEN_TRIE=1` forces the old regex path. This is the CONTROL
        // ARM: "the trie is N times faster" is only a measurement if the same binary can also run
        // the other way, and it lets a suspected tokenization difference be bisected in one run.
        let trieDisabled = ["1", "true", "yes"].contains(
            (ProcessInfo.processInfo.environment["SWIFT_TRANSFORMERS_NO_ADDED_TOKEN_TRIE"] ?? "")
                .lowercased())
        addedTokensTrie = (!trieDisabled && unwrappedAddedTokens.allSatisfy { !$0.prefix && !$0.suffix })
            ? AddedTokenTrie(tokens: unwrappedAddedTokens.map(\.content))
            : nil

        self.specialTokens = specialTokens
        self.addedTokens = Set(addedTokens.keys)

        preTokenizer = PreTokenizerFactory.fromConfig(config: tokenizerData["preTokenizer"])
        normalizer = NormalizerFactory.fromConfig(config: tokenizerData["normalizer"])
        postProcessor = PostProcessorFactory.fromConfig(config: tokenizerData["postProcessor"])
        decoder = DecoderFactory.fromConfig(config: tokenizerData["decoder"], addedTokens: self.addedTokens)
        self.tokenizerConfig = tokenizerConfig
        self.postProcessorIsIdentityWithoutSpecialTokens = Self.isIdentityPostProcessorWithoutSpecialTokens(postProcessor)
        self.sectionCacheEnabled = !["1", "true", "yes"].contains(
            (ProcessInfo.processInfo.environment["SWIFT_TRANSFORMERS_NO_TOKEN_CACHE"] ?? "")
                .lowercased())

        var precomputedSpecials: [String: VMLXJinja.Value] = [:]
        for (key, value) in tokenizerConfig.dictionary(or: [:]) {
            if specialTokenAttributes.contains(key.string), !value.isNull() {
                if let stringValue = value.string() {
                    precomputedSpecials[key.string] = .string(stringValue)
                } else if let dictionary = value.dictionary() {
                    if let addedTokenString = addedTokenAsString(Config(dictionary)) {
                        precomputedSpecials[key.string] = .string(addedTokenString)
                    }
                } else if let array: [String] = value.get() {
                    precomputedSpecials[key.string] = .array(array.map { .string($0) })
                } else if let converted = try? Value(any: value) {
                    precomputedSpecials[key.string] = converted
                }
            }
        }
        self.specialTokenContextValues = precomputedSpecials

        model = try TokenizerModel.from(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, addedTokens: addedTokens, strict: strict)

        // As transformers does: off unless the file asks for it, and never for a BPE model, whose text it would
        // damage (`git add .` became `git add.`), unless the file insists.
        cleanUpTokenizationSpaces =
            tokenizerConfig.cleanUpTokenizationSpaces.boolean(or: false)
            && (!(model is BPETokenizer)
                || tokenizerConfig.cleanUpTokenizationSpacesForBpeEvenThoughItWillCorruptOutput.boolean(or: false))
    }

    private static func isIdentityPostProcessorWithoutSpecialTokens(_ processor: PostProcessor?) -> Bool {
        guard let processor else { return true }
        if processor is ByteLevelPostProcessor || processor is BertProcessing {
            return true
        }
        if let template = processor as? TemplateProcessing {
            var sequenceACount = 0
            for item in template.single {
                if item.SpecialToken.id.string() != nil {
                    continue
                } else if item.Sequence.id.string() == "A" {
                    sequenceACount += 1
                } else {
                    return false
                }
            }
            return sequenceACount == 1
        }
        return false
    }

    private static func isUnusedPlaceholderAddedToken(_ content: String) -> Bool {
        let prefix: String
        if content.hasPrefix("<unused") {
            prefix = "<unused"
        } else if content.hasPrefix("<SPECIAL_") {
            // NVIDIA's large Tekken vocabulary serializes tens of thousands
            // of reserved `<SPECIAL_N>` slots as added tokens. Compiling all
            // of them into one ICU alternation makes every encode call spend
            // minutes in NSRegularExpression. They are placeholders, just
            // like `<unusedN>`; real named specials remain in the regex.
            prefix = "<SPECIAL_"
        } else if content.hasPrefix("<speechcodec_") {
            // Audex exposes its 65,536 speech-decoder codebook entries as
            // added tokens. They must stay addressable by ID for decoding,
            // but must not become a 65k-branch input-isolation regex.
            prefix = "<speechcodec_"
        } else if content.hasPrefix("<audiocodec_") {
            // Same contract for the 8,192 XCodec text-to-audio entries.
            prefix = "<audiocodec_"
        } else {
            return false
        }
        guard content.hasSuffix(">") else { return false }

        let numberStart = content.index(content.startIndex, offsetBy: prefix.count)
        let numberEnd = content.index(before: content.endIndex)
        guard numberStart < numberEnd else { return false }

        return content[numberStart..<numberEnd].allSatisfy { $0.isNumber }
    }

    private func compiledTemplate(for templateString: String) throws -> Template {
        // Fast path: check cache under lock
        cacheLock.lock()
        if let cached = compiledChatTemplateCache[templateString] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()

        // Compile template outside of lock to avoid holding lock during expensive operation
        let compiled = try Template(templateString, with: .init(lstripBlocks: true, trimBlocks: true))

        // Insert into cache under lock (using double-checked locking pattern)
        cacheLock.lock()
        defer { cacheLock.unlock() }

        // Check again in case another thread compiled the same template
        if let cached = compiledChatTemplateCache[templateString] {
            return cached
        }

        compiledChatTemplateCache[templateString] = compiled
        return compiled
    }

    func preTokenize(_ text: String, options: PreTokenizerOptions) -> [String] {
        guard let preTokenizer else { return [text] }
        return preTokenizer(text: text, options: options)
    }

    func normalize(_ text: String) -> String {
        guard let normalizer else { return text }
        return normalizer(text: text)
    }

    func postProcess(_ tokens: [String], addSpecialTokens: Bool = true) -> [String] {
        guard let postProcessor else { return tokens }
        return postProcessor(tokens: tokens, addSpecialTokens: addSpecialTokens)
    }

    func decodeTokens(_ tokens: [String]) -> [String] {
        guard let tokenDecoder = decoder else { return tokens }
        return tokenDecoder(tokens: tokens)
    }

    /// Clean up a list of simple English tokenization artifacts like spaces before punctuations and abbreviated forms
    func cleanUp(text: String) -> String {
        guard cleanUpTokenizationSpaces else { return text }

        return
            text
            .replacingOccurrences(of: " .", with: ".")
            .replacingOccurrences(of: " ?", with: "?")
            .replacingOccurrences(of: " !", with: "!")
            .replacingOccurrences(of: " ,", with: ",")
            .replacingOccurrences(of: " ' ", with: "'")
            .replacingOccurrences(of: " n't", with: "n't")
            .replacingOccurrences(of: " 'm", with: "'m")
            .replacingOccurrences(of: " 's", with: "'s")
            .replacingOccurrences(of: " 've", with: "'ve")
            .replacingOccurrences(of: " 're", with: "'re")
    }

    func fuseUnknown(_ tokens: [String]) -> [String] {
        guard fuseUnknownTokens else { return tokens }
        let (fused, _) = tokens.reduce((fused: [String](), previousIsUnknown: false)) { result, token in
            var (fused, previousIsUnknown) = result
            let isUnknown = model.convertTokenToId(token) == model.unknownTokenId
            if isUnknown {
                if !previousIsUnknown { fused.append(token) }
            } else {
                fused.append(token)
            }
            return (fused, isUnknown)
        }
        return fused
    }

    private func splitAddedTokenSections(_ text: String) -> [String] {
        if let trie = addedTokensTrie {
            return trie.split(text)
        } else if let regex = addedTokensRegex {
            return text.split(by: regex)
        } else {
            return [text]
        }
    }

    private func tokenizedSectionEntry(_ sectionText: String, isFirstSection: Bool) -> SectionCacheEntry {
        if addedTokens.contains(sectionText) {
            let id = model.convertTokenToId(sectionText)
            return SectionCacheEntry(
                tokens: [sectionText],
                ids: id.map { [$0] },
                byteWeight: sectionText.utf8.count
            )
        }

        let cacheKey: SectionCacheKey? = sectionCacheEnabled
            ? SectionCacheKey(text: UTF8TokenKey(sectionText), isFirstSection: isFirstSection)
            : nil
        if let cacheKey {
            cacheLock.lock()
            let cached = sectionTokenCache[cacheKey]
            cacheLock.unlock()
            if let cached { return cached }
        }

        let rawTokens = preTokenize(
            normalize(sectionText),
            options: isFirstSection ? [.firstSection] : []
        ).flatMap { model($0) }
        let tokens = fuseUnknown(rawTokens)
        var resolvedIDs: [Int]? = []
        resolvedIDs?.reserveCapacity(tokens.count)
        for token in tokens {
            if let id = model.convertTokenToId(token) {
                resolvedIDs?.append(id)
            } else {
                resolvedIDs = nil
                break
            }
        }
        let weight = sectionText.utf8.count + tokens.count * 24
        let entry = SectionCacheEntry(tokens: tokens, ids: resolvedIDs, byteWeight: weight)

        if let cacheKey, weight <= Self.maxSectionCacheBytes / 4 {
            cacheLock.lock()
            if sectionTokenCache.count >= Self.maxSectionCacheEntries
                || sectionTokenCacheBytes + weight > Self.maxSectionCacheBytes
            {
                sectionTokenCache.removeAll(keepingCapacity: true)
                sectionTokenCacheBytes = 0
            }
            sectionTokenCache[cacheKey] = entry
            sectionTokenCacheBytes += weight
            cacheLock.unlock()
        }
        return entry
    }

    /// Tokenizes input text using the configured normalization and pre-tokenization steps.
    ///
    /// - Parameter text: The input text to tokenize
    /// - Returns: An array of token strings
    public func tokenize(text: String) -> [String] {
        // Take care of special tokens first
        let sections = splitAddedTokenSections(text)
        var result: [String] = []
        result.reserveCapacity(max(sections.count, text.utf8.count / 4))
        for (index, sectionText) in sections.enumerated() {
            let entry = tokenizedSectionEntry(sectionText, isFirstSection: index == 0)
            result.append(contentsOf: entry.tokens)
        }
        return result
    }

    /// Encodes input text into token IDs with optional special token handling.
    ///
    /// This is the main entry point for text encoding operations.
    ///
    /// - Parameters:
    ///   - text: The input text to encode
    ///   - addSpecialTokens: Whether to add special tokens during post-processing
    /// - Returns: An array of token IDs
    public func encode(text: String, addSpecialTokens: Bool = true) -> [Int] {
        if !addSpecialTokens && postProcessorIsIdentityWithoutSpecialTokens {
            let sections = splitAddedTokenSections(text)
            var result: [Int] = []
            result.reserveCapacity(max(sections.count, text.utf8.count / 4))
            for (index, sectionText) in sections.enumerated() {
                let entry = tokenizedSectionEntry(sectionText, isFirstSection: index == 0)
                if let ids = entry.ids {
                    result.append(contentsOf: ids)
                } else {
                    result.append(contentsOf: entry.tokens.map { model.convertTokenToId($0)! })
                }
            }
            return result
        }
        return postProcess(tokenize(text: text), addSpecialTokens: addSpecialTokens).map { model.convertTokenToId($0)! }
    }

    /// Encode literal text without recognizing tokenizer-added control tokens.
    public func encodeOrdinaryText(_ text: String) throws -> [Int] {
        let pieces = fuseUnknown(preTokenize(normalize(text), options: [.firstSection]).flatMap { model($0) })
        return try pieces.map { token in
            guard !addedTokens.contains(token), let id = model.convertTokenToId(token) else {
                throw TokenizerError.unencodableToken(token)
            }
            return id
        }
    }

    /// `encode`, but a token the vocabulary cannot represent is an error rather than a
    /// process kill.
    ///
    /// `convertTokenToId` already falls back to the unknown token, so it returns nil only
    /// when the piece is absent from the vocab AND the tokenizer declares no unknown token
    /// — normal for DeepSeek's byte-level BPE. Force-unwrapping that in `encode` turned a
    /// bad chat-template marker into a fatal trap, which is how the app died inside the
    /// DeepSeek-V4 template while merely *measuring* the generation-prompt suffix (Sentry
    /// APPLE-MACOS-10S, 9 events in 0.22.0).
    ///
    /// There is nothing honest to substitute for such a token — dropping it would shorten
    /// the prompt and shift every position after it, which reads like a working model — so
    /// this reports failure and lets the caller decide. Callers that treat the encode as
    /// an optimization (a cache-boundary probe, say) can then simply do without it.
    public func encodeThrowing(text: String, addSpecialTokens: Bool = true) throws -> [Int] {
        if !addSpecialTokens && postProcessorIsIdentityWithoutSpecialTokens {
            let sections = splitAddedTokenSections(text)
            var result: [Int] = []
            result.reserveCapacity(max(sections.count, text.utf8.count / 4))
            for (index, sectionText) in sections.enumerated() {
                let entry = tokenizedSectionEntry(sectionText, isFirstSection: index == 0)
                if let ids = entry.ids {
                    result.append(contentsOf: ids)
                } else {
                    for token in entry.tokens {
                        guard let id = model.convertTokenToId(token) else {
                            throw TokenizerError.unencodableToken(token)
                        }
                        result.append(id)
                    }
                }
            }
            return result
        }
        return try postProcess(tokenize(text: text), addSpecialTokens: addSpecialTokens).map { token in
            guard let id = model.convertTokenToId(token) else {
                throw TokenizerError.unencodableToken(token)
            }
            return id
        }
    }

    /// Encodes input text into token IDs with special tokens included by default.
    ///
    /// - Parameter text: The input text to encode
    /// - Returns: An array of token IDs
    public func encode(text: String) -> [Int] {
        encode(text: text, addSpecialTokens: true)
    }

    /// Decodes token IDs back into human-readable text.
    ///
    /// - Parameters:
    ///   - tokens: The token IDs to decode
    ///   - skipSpecialTokens: Whether to exclude special tokens from the output text
    /// - Returns: The decoded text string
    public func decode(tokens: [Int], skipSpecialTokens: Bool = false) -> String {
        // IDs to tokens
        let tokenStrings: [String]
        if skipSpecialTokens {
            let specialTokenIDs = Set(specialTokens.values)
            tokenStrings =
                tokens
                .filter { !specialTokenIDs.contains($0) }
                .compactMap { model.convertIdToToken($0) }
        } else {
            tokenStrings = tokens.compactMap { model.convertIdToToken($0) }
        }
        let decoded = decodeTokens(tokenStrings)
        // At this point we should have a single String
        return cleanUp(text: decoded.joined(separator: ""))
    }

    /// Converts a token string to its corresponding numeric ID.
    ///
    /// - Parameter token: The token string to convert
    /// - Returns: The numeric ID of the token, or nil if not found in the vocabulary
    public func convertTokenToId(_ token: String) -> Int? {
        model.convertTokenToId(token)
    }

    /// Converts a numeric token ID back to its string representation.
    ///
    /// - Parameter id: The numeric token ID to convert
    /// - Returns: The token string, or nil if the ID is invalid
    public func convertIdToToken(_ id: Int) -> String? {
        model.convertIdToToken(id)
    }

    /// Whether this tokenizer has a chat template configured.
    public var hasChatTemplate: Bool {
        !tokenizerConfig.chatTemplate.isNull()
    }

    public func configuredChatTemplate(forTools: Bool) -> String? {
        let value: Config = tokenizerConfig.chatTemplate
        if let source = value.string() { return source }
        guard let entries = value.array() else { return nil }
        if forTools, let entry = entries.first(where: { $0["name"].string() == "tool_use" }) {
            return entry["template"].string()
        }
        return entries.first(where: { $0["name"].string() == "default" })?["template"].string()
    }

    public func applyChatTemplate(messages: [Message]) throws -> [Int] {
        try applyChatTemplate(messages: messages, addGenerationPrompt: true)
    }

    public func applyChatTemplate(messages: [Message], tools: [ToolSpec]? = nil) throws -> [Int] {
        try applyChatTemplate(messages: messages, addGenerationPrompt: true, tools: tools)
    }

    public func applyChatTemplate(messages: [Message], tools: [ToolSpec]? = nil, additionalContext: [String: any Sendable]? = nil) throws
        -> [Int]
    {
        try applyChatTemplate(
            messages: messages,
            addGenerationPrompt: true,
            tools: tools,
            additionalContext: additionalContext
        )
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] {
        try applyChatTemplate(messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: true)
    }

    public func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] {
        try applyChatTemplate(messages: messages, chatTemplate: .literal(chatTemplate), addGenerationPrompt: true)
    }

    public func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument? = nil,
        addGenerationPrompt: Bool = false,
        truncation: Bool = false,
        maxLength: Int? = nil,
        tools: [ToolSpec]? = nil
    ) throws -> [Int] {
        try applyChatTemplate(
            messages: messages, chatTemplate: chatTemplate, addGenerationPrompt: addGenerationPrompt, truncation: truncation, maxLength: maxLength,
            tools: tools, additionalContext: nil
        )
    }

    public func applyChatTemplate(
        messages: [Message],
        chatTemplate: ChatTemplateArgument? = nil,
        addGenerationPrompt: Bool = false,
        truncation: Bool = false,
        maxLength: Int? = nil,
        // A list of tools (callable functions) that will be accessible to the model. If the template does not
        // support function calling, this argument will have no effect. Each tool should be passed as a JSON Schema,
        // giving the name, description and argument types for the tool. See the
        // [chat templating guide](https://huggingface.co/docs/transformers/main/en/chat_templating#automated-function-conversion-for-tool-use)
        // for more information.
        tools: [ToolSpec]? = nil,
        additionalContext: [String: any Sendable]? = nil
    ) throws -> [Int] {
        var selectedChatTemplate: String?
        if let chatTemplate, case let .literal(template) = chatTemplate {
            // Use chat template from argument
            selectedChatTemplate = template
        } else if !tokenizerConfig.chatTemplate.isNull() {
            let valueFromConfig: Config = tokenizerConfig.chatTemplate
            if let arrayValue = valueFromConfig.array() {
                // If the config specifies a list of chat templates, convert them to a dictionary
                let templateDict = [String: String](
                    uniqueKeysWithValues: arrayValue.compactMap { item in
                        guard let name = item["name"].string(), let template = item["template"].string() else {
                            return nil
                        }
                        return (name, template)
                    })
                if let chatTemplate, case let .name(name) = chatTemplate {
                    // Select chat template from config by name
                    if let matchingDictEntry = templateDict[name] {
                        selectedChatTemplate = matchingDictEntry
                    } else {
                        throw TokenizerError.chatTemplate("No chat template named \"\(name)\" was found in the tokenizer config")
                    }
                } else if let tools, !tools.isEmpty, let toolUseTemplate = templateDict["tool_use"] {
                    // Use tool use chat template from config
                    selectedChatTemplate = toolUseTemplate
                } else if let defaultChatTemplate = templateDict["default"] {
                    // Use default chat template from config
                    selectedChatTemplate = defaultChatTemplate
                }
            } else if let stringValue = valueFromConfig.string() {
                // Use chat template from config
                selectedChatTemplate = stringValue
            }
        }

        guard let selectedChatTemplate else {
            throw TokenizerError.missingChatTemplate
        }

        // INVARIANT: the selected bundle/explicit override owns turn boundaries.
        // A substring rewrite cannot infer the next role and previously erased
        // Gemma's turn close before a new user. Fix stale templates at export.
        let template = try compiledTemplate(for: selectedChatTemplate)
        var context: [String: VMLXJinja.Value] = try [
            "messages": .array(messages.map { try chatTemplateMessageValue($0) }),
            "add_generation_prompt": .boolean(addGenerationPrompt),
        ]
        if let tools {
            context["tools"] = try .array(tools.map { try Value.chatTemplateToolValue($0) })
        }
        var effectiveAdditionalContext = additionalContext ?? [:]
        if effectiveAdditionalContext["thinking"] == nil,
           let enableThinking = effectiveAdditionalContext["enable_thinking"]
        {
            effectiveAdditionalContext["thinking"] = enableThinking
        }
        if !effectiveAdditionalContext.isEmpty {
            // Additional keys and values to be added to the context provided to the prompt templating engine.
            // For example, the app could set "tools_in_user_message" to false for Llama 3.1 and 3.2 if a system message is provided.
            // The default value is true in the Llama 3.1 and 3.2 chat templates, but these models will perform better if the tools are included in a system message.
            for (key, value) in effectiveAdditionalContext {
                context[key] = try Value(any: value)
            }
        }

        for (key, value) in specialTokenContextValues {
            context[key] = value
        }

        let rendered = try template.render(context)
        var encodedTokens = encode(text: rendered, addSpecialTokens: false)
        var maxLength = maxLength ?? encodedTokens.count
        maxLength = min(maxLength, tokenizerConfig.modelMaxLength.integer() ?? maxLength)
        if encodedTokens.count > maxLength {
            if truncation {
                encodedTokens = Array(encodedTokens.prefix(maxLength))
            }
        }

        return encodedTokens
    }
}

// MARK: - Building

/// A namespace for automatically creating appropriate tokenizer instances.
///
/// `AutoTokenizer` provides static methods for loading pre-trained tokenizers
/// from the Hugging Face Hub or local directories. It automatically selects
/// the appropriate tokenizer class based on the configuration.
public enum AutoTokenizer {}

enum PreTrainedTokenizerClasses {
    /// Class overrides for custom behaviour
    /// Not to be confused with the TokenizerModel classes defined in TokenizerModel
    static let tokenizerClasses: [String: PreTrainedTokenizer.Type] = [
        "LlamaTokenizer": LlamaPreTrainedTokenizer.self
    ]
}

public extension AutoTokenizer {
    /// Determines the appropriate tokenizer class for the given configuration.
    ///
    /// - Parameter tokenizerConfig: The tokenizer configuration
    /// - Returns: The appropriate `PreTrainedTokenizer` subclass
    internal static func tokenizerClass(for tokenizerConfig: Config) -> PreTrainedTokenizer.Type {
        guard let tokenizerClassName = tokenizerConfig.tokenizerClass.string() else {
            return PreTrainedTokenizer.self
        }

        // Some tokenizer_class entries use a Fast suffix
        let tokenizerName = tokenizerClassName.replacingOccurrences(of: "Fast", with: "")
        if let tokenizerClass = PreTrainedTokenizerClasses.tokenizerClasses[tokenizerName] {
            return tokenizerClass
        }

        return PreTrainedTokenizer.self
    }

    /// Creates a tokenizer from configuration objects.
    ///
    /// - Parameters:
    ///   - tokenizerConfig: The tokenizer configuration (from tokenizer_config.json)
    ///   - tokenizerData: The tokenizer data (from tokenizer.json)
    ///   - strict: Whether to enforce strict validation
    /// - Returns: A configured `Tokenizer` instance
    /// - Throws: `TokenizerError` if configuration is invalid
    static func from(tokenizerConfig: Config, tokenizerData: Config, strict: Bool = true) throws -> Tokenizer {
        let tokenizerClass = tokenizerClass(for: tokenizerConfig)
        return try tokenizerClass.init(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, strict: strict)
    }

    /// Loads a tokenizer from a pre-trained model on the Hugging Face Hub.
    ///
    /// - Parameters:
    ///   - model: The model identifier (e.g., "bert-base-uncased")
    ///   - hubApi: The Hub API instance to use for downloading
    ///   - strict: Whether to enforce strict validation
    /// - Returns: A configured `Tokenizer` instance
    /// - Throws: `TokenizerError` if the model cannot be loaded or configured
    static func from(
        pretrained model: String,
        hubApi: HubApi = .shared,
        strict: Bool = true
    ) async throws -> Tokenizer {
        let config = LanguageModelConfigurationFromHub(modelName: model, hubApi: hubApi)
        guard let tokenizerConfig = try await config.tokenizerConfig else { throw TokenizerError.missingConfig }
        let tokenizerData = try await config.tokenizerData

        return try VMLXTokenizers.AutoTokenizer.from(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, strict: strict)
    }

    /// Loads a tokenizer from a local model folder.
    ///
    /// - Parameters:
    ///   - modelFolder: The URL path to the local model folder
    ///   - hubApi: The Hub API instance to use (unused for local loading)
    ///   - strict: Whether to enforce strict validation
    /// - Returns: A configured `Tokenizer` instance
    /// - Throws: `TokenizerError` if the model folder is invalid or missing files
    static func from(
        modelFolder: URL,
        hubApi: HubApi = .shared,
        strict: Bool = true
    ) async throws -> Tokenizer {
        let config = LanguageModelConfigurationFromHub(modelFolder: modelFolder, hubApi: hubApi)
        guard let tokenizerConfig = try await config.tokenizerConfig else { throw TokenizerError.missingConfig }
        let tokenizerData = try await config.tokenizerData

        return try PreTrainedTokenizer(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, strict: strict)
    }
}

// MARK: - Tokenizer model classes

class T5Tokenizer: UnigramTokenizer, @unchecked Sendable {}

// MARK: - PreTrainedTokenizer classes

let sentencePieceUnderline = "▁"

/// Hack for Llama tokenizers, see https://github.com/huggingface/transformers/blob/bcb841f0073fcd7a4fb88ea8064313c17dcab04a/src/transformers/models/llama/tokenization_llama_fast.py#L181
/// Return updated config, or nil
func maybeUpdatePostProcessor(tokenizerConfig: Config, processorConfig: Config?) throws -> Config? {
    // If it's already a Template processor (instead of a ByteLevel one), assume it's correct
    let postProcessor = PostProcessorFactory.fromConfig(config: processorConfig)
    guard !(postProcessor is TemplateProcessing) else { return nil }

    let addBosToken = tokenizerConfig.addBosToken.boolean(or: false)
    let bosToken = addedTokenAsString(tokenizerConfig.bosToken)
    if addBosToken, bosToken == nil {
        throw TokenizerError.mismatchedConfig("add_bos_token is True but bos_token is nil")
    }

    let addEosToken = tokenizerConfig.addEosToken.boolean(or: false)
    let eosToken = addedTokenAsString(tokenizerConfig.eosToken)
    if addEosToken, eosToken == nil {
        throw TokenizerError.mismatchedConfig("add_eos_token is True but eos_token is nil")
    }

    // alt implementation
    var single: [[String: Any]] = []
    if addBosToken {
        single = single + [["SpecialToken": ["id": bosToken!, "type_id": 0]]]
    }
    single = single + [["Sequence": ["id": "A", "type_id": 0]]]
    if addEosToken {
        single = single + [["SpecialToken": ["id": eosToken!, "type_id": 0]]]
    }

    var pair: [[String: Any]] = single
    if addBosToken {
        pair = pair + [["SpecialToken": ["id": bosToken!, "type_id": 1]]]
    }
    pair = pair + [["Sequence": ["id": "B", "type_id": 1]]]
    if addEosToken {
        pair = pair + [["SpecialToken": ["id": eosToken!, "type_id": 1]]]
    }

    let postProcessorConfig = Config(["type": PostProcessorType.TemplateProcessing.rawValue, "single": single, "pair": pair])
    return postProcessorConfig
}

/// See https://github.com/xenova/transformers.js/blob/1a9964fb09b8f54fcbeac46dc6aae8d76795809d/src/tokenizers.js#L3203 for these exceptions
class LlamaPreTrainedTokenizer: PreTrainedTokenizer, @unchecked Sendable {
    let isLegacy: Bool

    required init(tokenizerConfig: Config, tokenizerData: Config, strict: Bool = true) throws {
        isLegacy = tokenizerConfig.legacy.boolean(or: true)
        var configDictionary = tokenizerData.dictionary(or: [:])
        if !isLegacy {
            _ = configDictionary.removeValue(forKey: "normalizer")
            configDictionary["pre_tokenizer"] = [
                "type": "Metaspace", "replacement": .init(sentencePieceUnderline), "add_prefix_space": true, "prepend_scheme": "first",
            ]
        }

        if let postProcessorConfig = try maybeUpdatePostProcessor(tokenizerConfig: tokenizerConfig, processorConfig: tokenizerData["postProcessor"]) {
            configDictionary["post_processor"] = .init(postProcessorConfig.dictionary(or: [:]))
        }

        let updatedData = Config(configDictionary)
        try super.init(tokenizerConfig: tokenizerConfig, tokenizerData: updatedData, strict: strict)
    }

    /// If `isLegacy` is `False`, a prefix token is added unless the first token is special.
    /// https://github.com/huggingface/transformers/blob/e6dcf8abd6f65bb4b6dfc1831b20d9ba49ce00e2/src/transformers/models/t5/tokenization_t5.py#L374-L387
    override func tokenize(text: String) -> [String] {
        if isLegacy || text.isEmpty {
            return super.tokenize(text: text)
        }

        let tokens = super.tokenize(text: sentencePieceUnderline + text.replacingOccurrences(of: sentencePieceUnderline, with: " "))
        if tokens.first == sentencePieceUnderline, let second = tokens.dropFirst().first, specialTokens[second] != nil {
            return Array(tokens[1...])
        }
        return tokens
    }
}

#if !canImport(Darwin)
// Linux Foundation may not provide String(localized:comment:), so keep call sites portable.
private extension String {
    init(localized key: String, comment: String? = nil) {
        self = key
    }
}
#endif
