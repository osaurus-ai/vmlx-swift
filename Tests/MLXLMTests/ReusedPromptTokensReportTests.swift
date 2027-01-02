import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// Records at which position each of its reads starts. It says whether a stored state before a picture may be continued with
/// the picture.
private final class ReadRecordingModel: Module, LanguageModel, PrefixCacheInvariantModel, @unchecked Sendable {
    let statesBeforeFirstMediaTokenAreMediaIndependent: Bool
    var exactPrefixRestoreIsSuffixIndependent: Bool { true }
    private(set) var readStarts: [Int] = []

    init(reusesBeforePicture: Bool) {
        statesBeforeFirstMediaTokenAreMediaIndependent = reusesBeforePicture
        super.init()
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        .tokens(LMInput.Text(tokens: input.text.tokens.reshaped([-1])))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        readStarts.append(cache?.first?.offset ?? 0)
        let rows = inputs.asType(.float32).reshaped([1, 1, inputs.size, 1])
        for layer in cache ?? [] { _ = layer.update(keys: rows, values: rows) }
        return MLXArray.zeros([1, inputs.size, 128])
    }
}

/// What an engine reports as reused must be what it does not read again. A loaded state can still be thrown away: if a
/// picture follows it, and the model does not allow that.
@Suite("Reused prompt tokens in the progress report", .serialized)
struct ReusedPromptTokensReportTests {
    enum Tier: String, CaseIterable { case memory, disk }

    private static let picture = 99

    /// 40 tokens of system prompt, a question of its own, a picture if wanted, and the end of the prompt.
    private func prompt(question: Int, picture: Bool) -> LMInput {
        let ids = Array(1 ... 40) + Array(repeating: question, count: 10)
            + (picture ? Array(repeating: Self.picture, count: 4) : []) + [41, 42, 43]
        return LMInput(
            text: .init(tokens: MLXArray(ids.map(Int32.init))[.newAxis], tokenIds: ids),
            image: picture ? .init(pixels: MLXArray.ones([1, 3, 4, 4])) : nil,
            mediaTokenIds: picture ? [Self.picture] : nil,
            cachePrefixTokenCounts: [40], cacheStablePrefixTokenCounts: [40])
    }

    /// Two chats with the same system prompt. Returns what the second one reports as reused, and the position where the model
    /// starts to read its prompt. Each chat has its own engine, which is shut down after it, so that no read that the first
    /// chat still does (to store its states) counts for the second.
    private func secondChat(
        batchSize: Int, tier: Tier, picture: Bool, reusesBeforePicture: Bool
    ) async throws -> (reused: [Int], start: Int) {
        try await MLXMetalTestLock.withLock {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("reuse-report-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: directory) }
            let model = ReadRecordingModel(reusesBeforePicture: reusesBeforePicture)
            let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
                usePagedCache: tier == .memory, enableDiskCache: tier == .disk, pagedBlockSize: 8,
                diskCacheDir: directory, modelKey: "reuse-report"))
            let processor = TestInputProcessor()
            let context = ModelContext(
                configuration: processor.configuration, model: model, processor: processor,
                tokenizer: processor.tokenizer)
            func serve(question: Int) async -> [Int] {
                let engine = BatchEngine(context: context, maxBatchSize: batchSize, cacheCoordinator: coordinator)
                var reused: [Int] = []
                let stream = await engine.generate(
                    input: prompt(question: question, picture: picture),
                    parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512))
                for await event in stream {
                    if case .prefillProgress(let progress) = event, progress.stage == .cacheRestore {
                        reused.append(progress.completedUnitCount)
                    }
                }
                await engine.shutdown()
                return reused
            }
            _ = await serve(question: 50)
            let readsBefore = model.readStarts.count
            let reused = await serve(question: 60)
            let start = try #require(model.readStarts.dropFirst(readsBefore).first)
            return (reused, start)
        }
    }

    @Test("A text chat reports the reused system prompt", arguments: [1, 2], Tier.allCases)
    func textChat(batchSize: Int, tier: Tier) async throws {
        let (reused, start) = try await secondChat(
            batchSize: batchSize, tier: tier, picture: false, reusesBeforePicture: false)
        #expect(start > 0)
        #expect(reused == [start])
    }

    @Test("A state before a picture that may be continued is reported", arguments: [1, 2], Tier.allCases)
    func pictureAfterAStateThatMayBeContinued(batchSize: Int, tier: Tier) async throws {
        let (reused, start) = try await secondChat(
            batchSize: batchSize, tier: tier, picture: true, reusesBeforePicture: true)
        #expect(start > 0)
        #expect(reused == [start])
    }

    @Test("A state before a picture that is thrown away is not reported", arguments: [1, 2], Tier.allCases)
    func pictureAfterAStateThatIsThrownAway(batchSize: Int, tier: Tier) async throws {
        let (reused, start) = try await secondChat(
            batchSize: batchSize, tier: tier, picture: true, reusesBeforePicture: false)
        #expect(start == 0)
        #expect(reused == [])
    }
}
