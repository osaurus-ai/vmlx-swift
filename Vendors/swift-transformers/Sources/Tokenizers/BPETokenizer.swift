//
//  BPETokenizer.swift
//  CoreMLBert
//
//  Created by Julien Chaumond on 18/07/2019.
//  Copyright © 2019 Hugging Face. All rights reserved.
//

import Foundation
import VMLXHub

/// A pair of byte/token strings used in Byte-Pair Encoding (BPE) merge operations.
///
/// Compared and hashed literally, by UTF-8 bytes, as Hugging Face tokenizers does. Swift's
/// `String ==` is canonical instead, so canonically equivalent merges (577 groups in Gemma's table)
/// collapsed onto one key carrying the rank of the group's last member.
struct BytePair: Hashable, Sendable {
    let a: String
    let b: String

    /// Stores both halves as native UTF-8, which the byte comparisons read fastest. Merge-table
    /// strings arrive bridged from `NSString`, mostly as UTF-16; a native string costs a flag test.
    init(_ a: String, _ b: String) {
        var a = a
        var b = b
        a.makeContiguousUTF8()
        b.makeContiguousUTF8()
        self.a = a
        self.b = b
    }

    init(tuple: [String]) {
        self.init(tuple[0], tuple[1])
    }

    static func == (lhs: BytePair, rhs: BytePair) -> Bool {
        lhs.a.utf8.elementsEqual(rhs.a.utf8) && lhs.b.utf8.elementsEqual(rhs.b.utf8)
    }

    func hash(into hasher: inout Hasher) {
        Self.hashBytes(of: a, into: &hasher)
        Self.hashBytes(of: b, into: &hasher)
    }

    /// The string's UTF-8 bytes, after their count so that ("ab", "c") and ("a", "bc") differ.
    private static func hashBytes(of string: String, into hasher: inout Hasher) {
        var string = string
        string.withUTF8 { bytes in
            hasher.combine(bytes.count)
            hasher.combine(bytes: UnsafeRawBufferPointer(bytes))
        }
    }
}

/// Native UTF-8 byte-exact dictionary key for vocabulary and BPE word caches.
/// Matches `BytePair` semantics (no Swift canonical Unicode equivalence) while
/// avoiding Objective-C `NSString` bridging on every token lookup.
struct UTF8TokenKey: Hashable, Sendable {
    let value: String

    init(_ value: String) {
        var copy = value
        copy.makeContiguousUTF8()
        self.value = copy
    }

    static func == (lhs: UTF8TokenKey, rhs: UTF8TokenKey) -> Bool {
        lhs.value.utf8.elementsEqual(rhs.value.utf8)
    }

    func hash(into hasher: inout Hasher) {
        var copy = value
        copy.withUTF8 { bytes in
            hasher.combine(bytes.count)
            hasher.combine(bytes: UnsafeRawBufferPointer(bytes))
        }
    }
}

/// A Byte-Pair Encoding (BPE) tokenizer implementation.
///
/// BPE tokenizers learn to merge the most frequently occurring pairs of characters
/// or character sequences. This implementation supports various BPE-based models
/// including GPT-2, RoBERTa, and other transformer models.
class BPETokenizer: PreTrainedTokenizerModel, @unchecked Sendable {
    let bpeRanks: [BytePair: Int]
    private let tokensToIds: [UTF8TokenKey: Int]
    private let idsToTokens: [Int: String]
    private let cacheLock = NSLock()
    private var bpeWordCache: [UTF8TokenKey: [String]] = [:]
    private let bpeCacheEnabled: Bool
    private static let maxBPEWordCacheEntries = 16_384
    private static let maxBPECacheKeyUTF8Bytes = 256

    /// The total number of tokens in the vocabulary.
    var vocabCount: Int { tokensToIds.count }

    /// The beginning-of-sequence token string, if defined.
    let bosToken: String?

    /// The numeric ID of the beginning-of-sequence token, if defined.
    let bosTokenId: Int?

    /// The end-of-sequence token string, if defined.
    let eosToken: String?

    /// The numeric ID of the end-of-sequence token, if defined.
    let eosTokenId: Int?

    /// The unknown token string used for out-of-vocabulary words.
    let unknownToken: String?

    /// The numeric ID of the unknown token.
    let unknownTokenId: Int?

    /// Whether consecutive unknown tokens should be fused together, also across pre-tokens.
    let fuseUnknownTokens: Bool
    /// `fuse_unk` of the model: consecutive unknown characters of one pre-token are one unknown token.
    let fuseUnknownCharacters: Bool
    /// `byte_fallback` of the model: an unknown character is written as its bytes if the vocabulary has all of them.
    let byteFallback: Bool
    /// A serialized BPE contract: an existing whole-piece vocabulary token wins
    /// without consulting merge ranks when `ignore_merges` is enabled.
    let ignoreMerges: Bool

    static func mergesFromConfig(_ config: Config?) -> [[String]]? {
        guard let config else { return nil }

        if let merges = config.array() {
            return merges.reduce(into: [[String]]()) { result, element in
                if let val: [String] = element.get() { // New format (pushed with tokenizers >= 0.20.0): each merge is a list of 2 items
                    result.append(val)
                }
                if let val: String = element.get() { // legacy
                    result.append(val.unicodeScalars.split(separator: " ", omittingEmptySubsequences: false).map { String($0) })
                }
            }
        }

        return nil
    }

    /// Initializes a BPE tokenizer from configuration data.
    ///
    /// - Parameters:
    ///   - tokenizerConfig: The tokenizer configuration
    ///   - tokenizerData: The tokenizer data containing vocabulary and merges
    ///   - addedTokens: Additional tokens to include in the vocabulary
    /// - Throws: `TokenizerError` if required configuration is missing
    required init(tokenizerConfig: Config, tokenizerData: Config, addedTokens: [String: Int]) throws {
        guard let merges = Self.mergesFromConfig(tokenizerData.model.merges) else { fatalError("BPETokenizer requires merges") }
        guard let vocab = tokenizerData.model.vocab.dictionary() else {
            throw TokenizerError.missingVocab
        }
        var bpeRanks: [BytePair: Int] = [:]
        for (i, merge) in merges.enumerated() {
            let bp = BytePair(tuple: merge)
            bpeRanks[bp] = i
        }
        self.bpeRanks = bpeRanks
        ignoreMerges = tokenizerData.model.ignoreMerges.boolean(or: false)

        let addedTokens = addedTokens.reduce(into: [BinaryDistinctString: Config]()) { result, element in
            result[BinaryDistinctString(element.key)] = .init(element.value)
        }
        let mergedVocab = vocab.merging(addedTokens) { $1 }
        var tokenMap: [UTF8TokenKey: Int] = [:]
        tokenMap.reserveCapacity(mergedVocab.count)
        var idMap: [Int: String] = [:]
        idMap.reserveCapacity(mergedVocab.count)
        for (key, value) in mergedVocab {
            guard let id = value.integer() else { continue }
            let tokenKey = UTF8TokenKey(key.string)
            tokenMap[tokenKey] = id
            idMap[id] = tokenKey.value
        }
        tokensToIds = tokenMap
        idsToTokens = idMap
        bpeCacheEnabled = !["1", "true", "yes"].contains(
            (ProcessInfo.processInfo.environment["SWIFT_TRANSFORMERS_NO_TOKEN_CACHE"] ?? "")
                .lowercased())

        // Populate tokens
        if let unknownToken = TokenizerModel.unknownToken(from: tokenizerConfig) {
            self.unknownToken = unknownToken
            unknownTokenId = tokensToIds[UTF8TokenKey(unknownToken)]
        } else {
            unknownToken = nil
            unknownTokenId = nil
        }

        eosToken = addedTokenAsString(tokenizerConfig.eosToken)
        eosTokenId = eosToken == nil ? nil : tokensToIds[UTF8TokenKey(eosToken!)]

        bosToken = addedTokenAsString(tokenizerConfig.bosToken)
        bosTokenId = bosToken == nil ? nil : tokensToIds[UTF8TokenKey(bosToken!)]

        fuseUnknownTokens = tokenizerConfig.fuseUnk.boolean(or: false)
        fuseUnknownCharacters = tokenizerData.model.fuseUnk.boolean(or: false)
        byteFallback = tokenizerData.model.byteFallback.boolean(or: false)
    }

    /// Converts a token string to its corresponding numeric ID.
    ///
    /// - Parameter token: The token string to convert
    /// - Returns: The numeric ID, or the unknown token ID if not found
    func convertTokenToId(_ token: String) -> Int? {
        tokensToIds[UTF8TokenKey(token)] ?? unknownTokenId
    }

    /// Converts a numeric token ID back to its string representation.
    ///
    /// - Parameter id: The numeric token ID to convert
    /// - Returns: The token string, or nil if the ID is invalid
    func convertIdToToken(_ id: Int) -> String? {
        idsToTokens[id]
    }

    func byteEncode(text: String) -> [String] {
        let RE = #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#
        return text.ranges(of: RE).map { byteLevelEncode(String(text[$0])) }
    }

    private static let bytePieces = (0..<256).map { String(format: "<0x%02X>", $0) }

    /// The bytes of the text as tokens, or nil if the vocabulary lacks one of them.
    private func bytePieces(of text: String) -> [String]? {
        let pieces = text.utf8.map { Self.bytePieces[Int($0)] }
        return pieces.allSatisfy { tokensToIds[UTF8TokenKey($0)] != nil } ? pieces : nil
    }

    private func getPairs(word: [String]) -> Set<BytePair> {
        var s = Set<BytePair>()
        for i in 0..<word.count - 1 {
            let bp = BytePair(
                word[i],
                word[i + 1]
            )
            s.insert(bp)
        }
        return s
    }

    /// Byte-Pair Encoding of a single pre-token.
    ///
    /// Linear-ish merge: a doubly-linked list of symbols plus a min-heap of
    /// candidate adjacent merges keyed by `(rank, leftIndex)`. Each merge is
    /// O(log n) and there are O(n) merges, so an N-symbol token is O(n log n)
    /// rather than O(n²) — this matters for long whitespace-free pre-tokens
    /// (e.g. compact tool JSON), which a naive per-round rescan tokenizes in
    /// seconds.
    ///
    /// Merges happen in Hugging Face tokenizers' order (`Word::merge_all`):
    /// the adjacent pair with the lowest rank merges first, the leftmost of
    /// equals, and the pairs a merge forms with its neighbours join the heap
    /// at once. A pair that outranks the one that formed it therefore merges
    /// before that one's other occurrences, as in SentencePiece whitespace
    /// runs (rank(\t\t,\t) < rank(\t,\t)). Because the heap is keyed
    /// `(rank, leftIndex)`, equal ranks pop in left-to-right order for free.
    /// Stale heap entries (a node consumed by an earlier merge, or whose pair
    /// no longer carries the entry's rank) are skipped on pop.
    ///
    /// Returns the pieces in order, and `[]` for an empty token. They stay an
    /// array, as in upstream swift-transformers #355, because joining them on
    /// " " and splitting again loses boundaries: a piece that starts with a
    /// combining mark or an emoji modifier forms one grapheme cluster with the
    /// space before it, and a piece containing U+0020 is split at it, or lost
    /// if it holds nothing else.
    func bpe(token: String) -> [String] {
        let cacheable = bpeCacheEnabled && token.utf8.count <= Self.maxBPECacheKeyUTF8Bytes
        let cacheKey: UTF8TokenKey? = cacheable ? UTF8TokenKey(token) : nil
        if let cacheKey {
            cacheLock.lock()
            let hit = bpeWordCache[cacheKey]
            cacheLock.unlock()
            if let hit { return hit }
        }
        let result = computeBPE(token: token)
        if let cacheKey {
            cacheLock.lock()
            if bpeWordCache.count >= Self.maxBPEWordCacheEntries {
                bpeWordCache.removeAll(keepingCapacity: true)
            }
            bpeWordCache[cacheKey] = result
            cacheLock.unlock()
        }
        return result
    }

    private func computeBPE(token: String) -> [String] {
        if ignoreMerges, tokensToIds[UTF8TokenKey(token)] != nil { return [token] }
        // Seed from Unicode scalars, as Hugging Face tokenizers does. `Array(token)` yields grapheme
        // clusters, and no merge can then produce a token that starts or ends inside one. Upstream
        // swift-transformers #355 made the same fix; AddedTokenTrie.split(_:) notes the same trap.
        let parts0 = token.unicodeScalars.map { String($0) }
        let n = parts0.count
        if n <= 1 { return parts0 }
        if n == 2 {
            return bpeRanks[BytePair(parts0[0], parts0[1])] != nil ? [token] : parts0
        }

        var parts = parts0
        var prev = [Int](repeating: 0, count: n)
        var next = [Int](repeating: 0, count: n)
        var alive = [Bool](repeating: true, count: n)
        for i in 0..<n {
            prev[i] = i - 1
            next[i] = (i + 1 == n) ? -1 : (i + 1)
        }

        // Binary min-heap of (rank, left), ordered by rank then left index.
        var heap: [(rank: Int, left: Int)] = []
        heap.reserveCapacity(n)
        func before(_ a: (rank: Int, left: Int), _ b: (rank: Int, left: Int)) -> Bool {
            a.rank != b.rank ? a.rank < b.rank : a.left < b.left
        }
        func push(_ left: Int) {
            guard left >= 0 else { return }
            let r = next[left]
            guard r >= 0, let rank = bpeRanks[BytePair(parts[left], parts[r])] else { return }
            heap.append((rank, left))
            var i = heap.count - 1
            while i > 0 {
                let parent = (i - 1) / 2
                if before(heap[i], heap[parent]) {
                    heap.swapAt(i, parent)
                    i = parent
                } else {
                    break
                }
            }
        }
        func pop() -> (rank: Int, left: Int)? {
            guard let top = heap.first else { return nil }
            let last = heap.removeLast()
            if !heap.isEmpty {
                heap[0] = last
                var i = 0
                let count = heap.count
                while true {
                    let l = 2 * i + 1
                    let r = 2 * i + 2
                    var m = i
                    if l < count, before(heap[l], heap[m]) { m = l }
                    if r < count, before(heap[r], heap[m]) { m = r }
                    if m == i { break }
                    heap.swapAt(i, m)
                    i = m
                }
            }
            return top
        }

        for i in 0..<n where next[i] >= 0 { push(i) }

        while let top = pop() {
            let l = top.left
            let r = next[l]
            // Skip stale entries: the node was consumed by an earlier merge, or
            // the live pair at it no longer carries this entry's rank.
            guard alive[l], r >= 0, alive[r], bpeRanks[BytePair(parts[l], parts[r])] == top.rank
            else { continue }

            // Merge r into l; r leaves the list.
            parts[l] = parts[l] + parts[r]
            alive[r] = false
            let rn = next[r]
            next[l] = rn
            if rn >= 0 { prev[rn] = l }

            // Admit the pairs this merge formed with its neighbours at once.
            push(prev[l])
            push(l)
        }

        // Walk the surviving list from the head (node 0 is never consumed —
        // it is never the right element of any merge).
        var result: [String] = []
        result.reserveCapacity(n)
        var i = 0
        while i >= 0 {
            result.append(parts[i])
            i = next[i]
        }
        return result
    }

    /// Tokenizes input text using the BPE algorithm.
    ///
    /// - Parameter text: The input text to tokenize
    /// - Returns: An array of BPE token strings
    func tokenize(text: String) -> [String] {
        var tokens: [String] = []
        var previousIsUnknown = false
        for token in bpe(token: text) {
            var isUnknown = false
            if convertTokenToId(token) != unknownTokenId {
                tokens.append(token)
            } else if byteFallback, let pieces = bytePieces(of: token) {
                tokens += pieces
            } else {
                isUnknown = true
                // Without an unknown token the text itself stays, for the error that names it.
                if !(fuseUnknownCharacters && previousIsUnknown) { tokens.append(unknownToken ?? token) }
            }
            previousIsUnknown = isUnknown
        }
        return tokens
    }
}
