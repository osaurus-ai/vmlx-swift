import Foundation
import MLX
import MLXNN
import Testing
@testable import MLXLMCommon

/// An exact token recorder: both cache layers contain the token IDs, making
/// a stale or mutated prefix observable after disk restore and continuation.
private final class BoundaryRecordingModel: Module, LanguageModel, @unchecked Sendable {
    var vocabularySize: Int { 128 }
    private(set) var forwardedCount = 0

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [KVCacheSimple(), RotatingKVCache(maxSize: 16, keep: 0, step: 16)]
    }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        let step = max(1, windowSize ?? 512)
        var tokens = input.text.tokens.reshaped(-1)
        while tokens.size > step {
            _ = callAsFunction(tokens[..<step][.newAxis], cache: cache)
            MLX.eval(cache)
            tokens = tokens[step...]
        }
        return .tokens(LMInput.Text(tokens: tokens))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let count = inputs.size
        forwardedCount += count
        let keys = inputs.asType(.float32).reshaped(1, 1, count, 1)
        for layer in cache ?? [] {
            _ = layer.update(keys: keys, values: keys * 2)
        }
        return MLXArray.zeros([1, count, vocabularySize])
    }
}

@Suite("Rotating boundary replay", .serialized)
struct RotatingBoundaryReplayTests {
    @Test(arguments: [39, 35, 34, 67, 15, 17, 33, 65])
    func persistedBoundariesMatchIndependentPrefill(length: Int) async throws {
        try await verify(length: length, masked: false)
    }

    @Test
    func maskedInputIsNotReplayed() async throws {
        try await verify(length: 39, masked: true)
    }

    @Test
    func distantStablePrefixIsNotReplayed() async throws {
        try await verify(length: 99, masked: false, stableBoundaries: [35])
    }

    @Test
    func severalStablePrefixesAreNotReplayed() async throws {
        try await verify(length: 99, masked: false, stableBoundaries: [35, 36, 37, 38, 39])
    }

    @Test
    func replaySeedReleasesAcrossSlotAliases() {
        var owner: BatchPrefillReplaySeed!
        weak var retainedCache: KVCacheSimple?
        do {
            let cache = KVCacheSimple()
            retainedCache = cache
            owner = BatchPrefillReplaySeed(tokens: [1], cache: [cache])
        }
        let schedulerAlias = owner!
        var transferred = owner!.takeSnapshot()
        #expect(transferred?.tokens == [1])
        #expect(schedulerAlias.takeSnapshot() == nil)
        #expect(retainedCache != nil)
        transferred = nil
        #expect(retainedCache == nil)
        schedulerAlias.discard()

        do {
            let cache = KVCacheSimple()
            retainedCache = cache
            owner = BatchPrefillReplaySeed(tokens: [2], cache: [cache])
        }
        let cancelledAlias = owner!
        owner!.discard()
        #expect(retainedCache == nil)
        #expect(cancelledAlias.takeSnapshot() == nil)
    }

    @Test
    func freshEngineForwardsOnlyTheTokensAfterTheStoredState() async throws {
        try await MLXMetalTestLock.withLock {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("canonical-restart-test-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            var parameters = GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 16)
            parameters.cacheChainId = "canonical-chat"
            for length in [99, 166] {
                let model = BoundaryRecordingModel()
                var configuration = ModelConfiguration(id: "canonical-restart-test")
                configuration.eosTokenIds = Set(0..<128)
                let processor = TestInputProcessor(
                    tokenizer: TestTokenizer(vocabularySize: 128), configuration: configuration,
                    messageGenerator: DefaultMessageGenerator())
                nonisolated(unsafe) let context = ModelContext(
                    configuration: configuration, model: model, processor: processor,
                    tokenizer: processor.tokenizer)
                let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
                    usePagedCache: false, enableDiskCache: true, diskCacheMaxGB: 0.01,
                    diskCacheDir: root, modelKey: "canonical-restart-test"))
                let input = LMInput(tokens: MLXArray(Array(1...length).map(Int32.init)))
                let salt = computeCacheSalt(for: input, parameters: parameters)
                let engine = BatchEngine(context: context, maxBatchSize: 1, cacheCoordinator: coordinator)
                let (_, stream) = await engine.submit(input: input, parameters: parameters)
                var stop: GenerateStopReason?
                for await event in stream {
                    if case .info(let info) = event { stop = info.stopReason }
                }
                await engine.shutdown()
                #expect(stop == .stop)
                // The first engine reads its prompt once and stores the state before its last token. The second
                // engine continues from there, and neither replays anything after the answer.
                #expect(model.forwardedCount == (length == 99 ? 99 : 166 - 98))
                if length == 166 {
                    let boundary = Array(1..<length)
                    let arrays = try #require(coordinator.diskCache?.fetch(tokens: boundary, mediaSalt: salt))
                    var restored = model.newCache(parameters: parameters)
                    #expect(restoreFromDiskArrays(arrays, into: &restored) == boundary.count)
                    let reference = model.newCache(parameters: parameters)
                    let preparation = try model.prepare(LMInput(tokens: MLXArray(boundary.map(Int32.init))),
                                                        cache: reference, windowSize: 16)
                    if case .tokens(let remaining) = preparation {
                        _ = model(remaining[text: .newAxis], cache: reference, state: nil)
                    }
                    MLX.eval(reference, restored)
                    #expect(cachedTokens(restored[0], count: boundary.count) == boundary)
                    #expect(cachedTokens(restored[1], count: boundary.count) == Array(boundary.suffix(16)))
                    let suffix = MLXArray([Int32(7), Int32(9)])[.newAxis]
                    _ = model(suffix, cache: reference)
                    _ = model(suffix, cache: restored)
                    MLX.eval(reference, restored)
                    for (a, b) in zip(reference, restored) {
                        #expect(a.metaState == b.metaState)
                        for (x, y) in zip(a.state, b.state) {
                            #expect(x.shape == y.shape)
                            #expect(x.asArray(Float.self) == y.asArray(Float.self))
                        }
                    }
                }
            }
        }
    }

    /// The tokens a cache holds, oldest first, read from its keys and checked against its values (twice the key).
    /// A sliding window is unrolled at its write position, the last entry of `metaState`, and cut to its 16 rows.
    private func cachedTokens(_ cache: KVCache, count: Int) -> [Int] {
        let keys = cache.state[0].asType(.float32).asArray(Float.self)
        let values = cache.state[1].asType(.float32).asArray(Float.self)
        #expect(values == keys.map { $0 * 2 })
        let rows = keys.map { Int($0) }
        guard cache is RotatingKVCache else { return rows }
        let next = cache.metaState.last.flatMap { Int($0) } ?? rows.count
        return Array((rows[next...] + rows[..<next]).suffix(min(count, 16)))
    }

    private func verify(length: Int, masked: Bool, stableBoundaries: [Int]? = nil) async throws {
        try await MLXMetalTestLock.withLock {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("rotating-replay-test-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let model = BoundaryRecordingModel()
            var configuration = ModelConfiguration(id: "rotating-replay-test")
            // Synthetic fixture only: finish after prefill so recorded work is
            // exactly the prompt plus boundary reconstruction, never sampling.
            configuration.eosTokenIds = Set(0..<128)
            let processor = TestInputProcessor(
                tokenizer: TestTokenizer(vocabularySize: 128),
                configuration: configuration,
                messageGenerator: DefaultMessageGenerator())
            nonisolated(unsafe) let context = ModelContext(
                configuration: configuration, model: model,
                processor: processor, tokenizer: processor.tokenizer)
            let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
                usePagedCache: false, enableDiskCache: true,
                diskCacheMaxGB: 0.1, diskCacheDir: root,
                modelKey: "rotating-replay-test"))
            let engine = BatchEngine(context: context, maxBatchSize: 1, cacheCoordinator: coordinator)
            let ids = Array(1...length)
            let boundary = length - 3
            let stable = stableBoundaries ?? [boundary]
            let input = LMInput(
                text: LMInput.Text(
                    tokens: MLXArray(ids.map(Int32.init)),
                    mask: masked ? MLXArray.ones([length], dtype: .bool) : nil),
                cachePrefixTokenCounts: Array(Set(stable + [boundary])).sorted(),
                cacheStablePrefixTokenCounts: stable)
            let parameters = GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 16)
            let salt = computeCacheSalt(for: input, parameters: parameters)
            let (_, stream) = await engine.submit(input: input, parameters: parameters)
            var stop: GenerateStopReason?
            for await event in stream {
                if case .info(let info) = event { stop = info.stopReason }
            }
            await engine.shutdown()
            #expect(stop == .stop)
            // Prefill keeps the state at each boundary it crosses, so nothing is replayed after the answer.
            #expect(model.forwardedCount == length)

            for count in stable.map({ $0 - 1 }) + [boundary] {
                let prefix = Array(ids.prefix(count))
                let arrays = try #require(coordinator.diskCache?.fetch(tokens: prefix, mediaSalt: salt))
                var restored = model.newCache(parameters: parameters)
                #expect(restoreFromDiskArrays(arrays, into: &restored) == count)
                let reference = model.newCache(parameters: parameters)
                let result = try model.prepare(
                    LMInput(tokens: MLXArray(prefix.map(Int32.init))),
                    cache: reference, windowSize: 16)
                if case .tokens(let remaining) = result {
                    _ = model(remaining[text: .newAxis], cache: reference, state: nil)
                }
                MLX.eval(reference, restored)
                // Where the window's rows sit in its buffer depends on the last piece's length, so compare the tokens it
                // holds. The continuation below compares the whole state.
                for (expected, actual) in zip(reference, restored) {
                    #expect(actual.offset == expected.offset)
                    #expect(actual.state.count == expected.state.count)
                }
                #expect(cachedTokens(restored[0], count: count) == prefix)
                #expect(cachedTokens(restored[1], count: count) == Array(prefix.suffix(16)))
                // Advancing one restored boundary must not mutate another seed
                // or change the next cache state compared with a cold prefix.
                let suffix = MLXArray([Int32(7), Int32(9)])[.newAxis]
                _ = model(suffix, cache: reference)
                _ = model(suffix, cache: restored)
                MLX.eval(reference, restored)
                for (a, b) in zip(reference, restored) {
                    #expect(a.metaState == b.metaState)
                    for (x, y) in zip(a.state, b.state) {
                        #expect(x.asType(.float32).asArray(Float.self) == y.asType(.float32).asArray(Float.self))
                    }
                }
            }
        }
    }
}
