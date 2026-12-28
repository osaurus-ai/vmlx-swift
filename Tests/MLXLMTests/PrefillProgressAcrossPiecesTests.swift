import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

/// Recurrent cache, so that the engine cuts the prompt at its stable boundaries. Reports each chunk within the piece it is
/// given, as the real models do.
private final class ChunkReportingModel: Module, LanguageModel, @unchecked Sendable {
    private(set) var pieces: [Int] = []

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [MambaCache()] }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        let step = max(1, windowSize ?? 512)
        let tokens = input.text.tokens.reshaped([-1])
        pieces.append(tokens.size)
        var done = 0
        while tokens.size - done > step {
            _ = callAsFunction(tokens[done ..< done + step][.newAxis, 0...], cache: cache)
            done += step
            PrefillProgressReporter.reportCompletedUnits(done)
        }
        return .tokens(LMInput.Text(tokens: tokens[done...]))
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        if let state = cache?.first as? MambaCache {
            state.offset += inputs.size
            state.state = [MLXArray([Float(state.offset)]).reshaped([1, 1, 1])]
        }
        return MLXArray.zeros([1, inputs.size, 64])
    }
}

private let step = 4

final class PrefillProgressAcrossPiecesTests: XCTestCase {
    /// 21 tokens of system prompt, then the history, then a generation prompt of 3 tokens.
    private func progress(maxBatchSize: Int) async throws -> (reported: [Int], pieces: [Int]) {
        let prompt = Array(1 ... 60)
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("prefill-progress-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        return try await MLXMetalTestLock.withLock {
            let model = ChunkReportingModel()
            let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
                usePagedCache: false, enableDiskCache: true, diskCacheDir: directory, modelKey: "prefill-progress"))
            coordinator.setHybrid(true)
            coordinator.setGenPromptSuffixTokens(Array(prompt.suffix(3)))
            let processor = TestInputProcessor()
            let context = ModelContext(
                configuration: processor.configuration, model: model, processor: processor,
                tokenizer: processor.tokenizer)
            let engine = BatchEngine(context: context, maxBatchSize: maxBatchSize, cacheCoordinator: coordinator)
            let stream = await engine.generate(
                input: LMInput(
                    tokens: MLXArray(prompt.map(Int32.init)), tokenIds: prompt,
                    cachePrefixTokenCounts: [21], cacheStablePrefixTokenCounts: [21]),
                parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: step))
            var reported: [Int] = []
            for await event in stream {
                if case .prefillProgress(let value) = event { reported.append(value.completedUnitCount) }
            }
            await engine.shutdown()
            return (reported, model.pieces)
        }
    }

    private func check(maxBatchSize: Int) async throws {
        let (reported, pieces) = try await progress(maxBatchSize: maxBatchSize)
        XCTAssertGreaterThan(pieces.count, 1, "The prompt must be cut for this test to say anything")
        XCTAssertEqual(reported.first, 0)
        XCTAssertEqual(reported.last, 60)
        for (before, after) in zip(reported, reported.dropFirst()) {
            XCTAssertTrue((0 ... step).contains(after - before), "from \(before) to \(after) in \(reported), pieces \(pieces)")
        }
    }

    func testSoloProgressContinuesThroughEveryPiece() async throws { try await check(maxBatchSize: 1) }

    func testBatchedProgressContinuesThroughEveryPiece() async throws { try await check(maxBatchSize: 2) }
}
