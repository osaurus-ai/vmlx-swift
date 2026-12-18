import Foundation
import MLX
import MLXNN
@testable import MLXLMCommon
import Testing

/// The native-MTP iterator's contract with a chained-head drafter (`NativeMTPChainedDraftModel`): each cycle
/// one call commits the confirmed (hidden, next token) pairs, every one exactly once and in order, and
/// drafts; the iterator never trims the drafter's caches; greedy output stays exact through full, partial
/// and rejected drafts. The target predicts token + 1 and its hidden rows carry their positions, so every
/// committed pair can be checked against the stream.
@Suite("Native MTP with a chained-head drafter", .serialized)
struct NativeMTPChainedDraftTests {
    /// (depth asked, drafts the drafter can give): a chain gives fewer than asked while its heads have seen
    /// fewer positions than it is long.
    @Test("Each head-cache lifetime gets consecutive confirmed pairs once; output is exact; no iterator trims",
          arguments: [(1, 3), (2, 3), (3, 3), (3, 1), (3, 2)])
    func confirmedPairs(depth: Int, available: Int) throws {
        try Device.withDefaultDevice(.cpu) {
            let model = ChainedTarget(available: available)
            var parameters = GenerateParameters(maxTokens: 120, temperature: 0)
            parameters.draftStrategy = .nativeMTP(depth: depth)
            var iterator = try NativeMTPTokenIterator(
                input: LMInput(tokens: MLXArray([Int32(1), 1, 1])), model: model,
                parameters: parameters, depth: depth)
            var tokens: [Int] = []
            while tokens.count < 120, let token = iterator.next() { tokens.append(token) }

            #expect(tokens == (0 ..< 120).map { (2 + $0) % 32 })
            #expect(model.trims == 0, "the iterator must leave a chained drafter's caches alone")
            #expect(model.draftCalls > 0)
            #expect(iterator.bonusCount > 0, "some cycles accept every draft")
            #expect(iterator.rejectedCount > 0, "some cycles reject a draft")
            // A cycle may run past the token budget; its pairs are still the target's own continuation.
            for segment in model.segments {
                guard let first = segment.first else { continue }
                for (offset, pair) in segment.enumerated() {
                    #expect(pair.position == first.position + offset, "pairs are consecutive")
                    #expect(pair.next == ChainedTarget.token(at: pair.position + 1), "position \(pair.position)")
                }
            }
            // One head cache saw the whole stream from the prompt's start: the plain-decoding steps (the seed
            // calibration, paused stretches) are committed when speculation resumes, never reset. A stretch the
            // reply ends in is never resumed, so its pairs stay uncommitted; the history has no gap before it.
            #expect(iterator.autoregressiveFallbackTokenCount > 0, "the governor's seed steps decode plainly")
            #expect(model.segments.count == 1, "one head history, kept through plain-decoding stretches")
            #expect(model.segments.first?.first?.position == 0, "primed from the first prompt position")
            #expect(iterator.promptPrimedRows == 3)
        }
    }

    @Test("Through the governor's demotions, pauses and resumes a chained drafter keeps one head history")
    func pausesKeepHistory() throws {
        try Device.withDefaultDevice(.cpu) {
            // A slow verifier: every cycle loses to plain decoding, so the governor demotes and pauses.
            let model = ChainedTarget(available: 3, verifyDelay: 0.03)
            var parameters = GenerateParameters(maxTokens: 160, temperature: 0)
            parameters.draftStrategy = .nativeMTP(depth: 3)
            var iterator = try NativeMTPTokenIterator(
                input: LMInput(tokens: MLXArray([Int32(1), 1, 1])), model: model,
                parameters: parameters, depth: 3)
            var tokens: [Int] = []
            while tokens.count < 160, let token = iterator.next() { tokens.append(token) }

            #expect(tokens == (0 ..< 160).map { (2 + $0) % 32 })
            #expect(iterator.arSafetyTrips > 0, "the governor paused speculation")
            #expect(model.trims == 0)
            #expect(model.segments.count == 1, "one head history through every pause and resume")
            for (offset, pair) in (model.segments.first ?? []).enumerated() {
                #expect(pair.position == offset && pair.next == ChainedTarget.token(at: pair.position + 1),
                        "position \(offset): \(pair)")
            }
        }
    }
}

/// A head cache that only counts the iterator's trims.
private final class TrimCountingCache: KVCache {
    private(set) var trims = 0
    var offset: Int { 0 }
    var maxSize: Int? { nil }
    var isTrimmable: Bool { true }
    var state: [MLXArray] {
        get { [] }
        set {}
    }
    var metaState: [String] {
        get { [] }
        set {}
    }
    func innerState() -> [MLXArray] { [] }
    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) { (keys, values) }
    @discardableResult
    func trim(_ n: Int) -> Int {
        trims += 1
        return 0
    }
    func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }
    func copy() -> any KVCache { TrimCountingCache() }
}

private final class ChainedTarget: Module, LanguageModel, NativeMTPChainedDraftModel,
    NativeMTPPromptPrimingModel, KVCacheDimensionProvider, @unchecked Sendable
{
    struct Pair {
        let position: Int
        let next: Int
    }

    /// The token at a stream position for the prompt [1, 1, 1]: the target predicts token + 1.
    static func token(at position: Int) -> Int { position < 3 ? 1 : (position - 1) % 32 }

    var kvHeads: [Int] { [1] }
    var nativeMTPAvailable: Bool { true }
    var nativeMTPUsesChainedDrafts: Bool { true }
    var nativeMTPChainDepthLimit: Int { 3 }
    /// Committed pairs, one list per head-cache lifetime.
    private(set) var segments: [[Pair]] = []
    private(set) var draftCalls = 0
    /// The most drafts one call gives.
    let available: Int
    /// Seconds each verify forward waits: a slow verifier makes the governor demote and pause.
    let verifyDelay: TimeInterval
    private var caches: [TrimCountingCache] = []
    private var current: ObjectIdentifier?
    var trims: Int { caches.reduce(0) { $0 + $1.trims } }

    init(available: Int, verifyDelay: TimeInterval = 0) {
        self.available = available
        self.verifyDelay = verifyDelay
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }

    func makeNativeMTPCache() -> [KVCache] {
        let cache = TrimCountingCache()
        caches.append(cache)
        return [cache]
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        nativeBackboneForward(inputs, cache: cache).logits
    }

    /// Logits put the next token at (token + 1) % 32; hidden rows are the positions.
    func nativeBackboneForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
        let ids = inputs.reshaped(-1).asArray(Int32.self)
        let n = ids.count
        var start = 0
        if let kv = cache?.first {
            start = kv.offset
            let rows = MLXArray((start ..< (start + n)).map(Float.init)).reshaped(1, 1, n, 1)
            let (keys, values) = kv.update(keys: rows, values: rows)
            MLX.eval(keys, values)
        }
        let logits = ids.flatMap { token in (0 ..< 32).map { $0 == (Int(token) + 1) % 32 ? Float(100) : -100 } }
        return .init(
            logits: MLXArray(logits).reshaped(1, n, 32),
            hiddenStates: MLXArray((start ..< (start + n)).map(Float.init)).reshaped(1, n, 1))
    }

    func nativeBackboneMTPVerifyForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
        if verifyDelay > 0 { Thread.sleep(forTimeInterval: verifyDelay) }
        return nativeBackboneForward(inputs, cache: cache)
    }

    func nativeMTPForward(hiddenStates: MLXArray, nextTokenIds: MLXArray, cache: [KVCache]?)
        -> NativeMTPForwardResult
    {
        Issue.record("a chained drafter is never stepped through nativeMTPForward")
        return .init(logits: MLXArray.zeros([1, 1, 32]), hiddenStates: MLXArray.zeros([1, 1, 1]))
    }

    func nativeMTPPrime(hiddenStates: MLXArray, nextTokenIds: MLXArray, cache: [KVCache]) {
        record(hiddenStates, nextTokenIds, cache)
    }

    /// Drafts up to `available` tokens: the right continuation, except for one level in three cycles of four.
    func nativeMTPChainDraft(
        hiddenStates: MLXArray, nextTokenIds: MLXArray, depth: Int, cache: [KVCache],
        sample: (MLXArray) -> MLXArray
    ) -> Int {
        record(hiddenStates, nextTokenIds, cache)
        draftCalls += 1
        let last = Int(nextTokenIds.reshaped(-1).asArray(Int32.self).last!)
        let drafts = Swift.min(depth, available)
        let wrongLevel: Int? = [nil, 1, 0, drafts - 1][draftCalls % 4]
        for level in 0 ..< drafts {
            let right = (last + level + 1) % 32
            let token = level == wrongLevel ? (right + 5) % 32 : right
            _ = sample(MLXArray((0 ..< 32).map { $0 == token ? Float(100) : -100 }).reshaped(1, 1, 32))
        }
        return drafts
    }

    private func record(_ hidden: MLXArray, _ tokens: MLXArray, _ cache: [KVCache]) {
        let id = ObjectIdentifier(cache[0] as AnyObject)
        if id != current {
            current = id
            segments.append([])
        }
        let positions = hidden.reshaped(-1).asArray(Float.self).map { Int($0) }
        let next = tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        segments[segments.count - 1] += zip(positions, next).map { Pair(position: $0, next: $1) }
    }
}
