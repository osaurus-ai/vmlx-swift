import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// Ignores its cache, so that the tests can place it at any context length.
private final class ScopeTestModel: Module, LLMModel {
    var loraLayers: [Module] { [] }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        MLXArray.zeros([1, inputs.size, 4])
    }
}

@Suite("Prefill logits of every position", .serialized)
struct PrefillEveryRowLogitsScopeTests {
    private let promptLength = 300

    /// At this context length the adaptive step is 256 tokens or fewer on every GPU, so a prompt of 300 is cut.
    private func longContextCache() -> [KVCache] {
        let cache = KVCacheSimple()
        cache.offset = 131_072
        return [cache]
    }

    private func everyRow<R>(_ body: () throws -> R) rethrows -> R {
        try PrefillEveryRowLogitsScope.$isActive.withValue(true, operation: body)
    }

    @Test
    func theCapForLargeModelsYieldsToTheScope() {
        // 40 layers and 26 GiB on Metal 3: 256 tokens a piece, although the caller asked for the whole prompt.
        func firstStep() -> Int {
            AdaptivePrefillChunker(
                requestedStep: promptLength + 1, layerCount: 40, isMetal3: true,
                activeBytes: 26 * 1024 * 1024 * 1024
            ).nextChunkSize(pastTokens: 0)
        }
        #expect(firstStep() == 256)
        let insideTheScope = everyRow(firstStep)
        #expect(insideTheScope == promptLength + 1)
        #expect(firstStep() == 256)
    }

    @Test
    func anExplicitWindowStillCutsInsideTheScope() {
        let step = everyRow {
            AdaptivePrefillChunker(
                requestedStep: 128, layerCount: 40, isMetal3: true, activeBytes: 26 * 1024 * 1024 * 1024
            ).nextChunkSize(pastTokens: 0)
        }
        #expect(step == 128)
    }

    @Test
    func aTextModelLeavesTheWholePrompt() async throws {
        try await MLXMetalTestLock.withLock {
            let model = ScopeTestModel()
            let input = LMInput(tokens: MLXArray((0 ..< promptLength).map(Int32.init)))
            func remainder() throws -> Int {
                let result = try model.prepare(input, cache: longContextCache(), windowSize: promptLength + 1)
                guard case .tokens(let rest) = result else { return -1 }
                return rest.tokens.size
            }
            let outside = try remainder()
            let inside = try everyRow(remainder)
            #expect(outside < promptLength)
            #expect(inside == promptLength)
        }
    }

    @Test
    func aVisionModelsEmbeddingGoesThroughInOnePiece() async throws {
        try await MLXMetalTestLock.withLock {
            func rowsOfTheResult() throws -> Int {
                try chunkedPrefillEmbedding(
                    inputEmbedding: MLXArray.zeros([1, promptLength, 2]), cache: longContextCache(),
                    prefillStepSize: promptLength + 1
                ) { $0.dim(1) }
            }
            let outside = try rowsOfTheResult()
            let inside = try everyRow(rowsOfTheResult)
            #expect(outside < promptLength)
            #expect(inside == promptLength)
        }
    }
}
