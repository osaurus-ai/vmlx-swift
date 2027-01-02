import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// A model of any claimed size that needs no memory. It records the pieces it reads.
private final class ClaimedSizeModel: Module, LLMModel, SupplementalModelWeights {
    let layers: Int
    let supplementalWeightBytes: Int
    var supplementalParameterCount: Int { 0 }
    var loraLayers: [Module] { [] }
    private(set) var pieces: [Int] = []

    init(layers: Int, gibibytes: Int) {
        self.layers = layers
        self.supplementalWeightBytes = gibibytes << 30
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { (0 ..< layers).map { _ in KVCacheSimple() } }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        pieces.append(inputs.size)
        return MLXArray.zeros([1, inputs.size, 4])
    }
}

/// Macs with M1 to M4 read the prompt of a large model with many layers in small pieces.
@Suite("Prefill piece size", .serialized, .enabled(if: !LaneQMM.available()))
struct PrefillPieceSizeTests {
    @Test("a large model gets small pieces, however little memory is in use",
          arguments: [(48, 128), (40, 256), (39, 512)])
    func aLargeModel(layers: Int, piece: Int) async throws {
        try await MLXMetalTestLock.withLock {
            let model = ClaimedSizeModel(layers: layers, gibibytes: 20)
            let prompt = LMInput(tokens: MLXArray.zeros([600], dtype: .int32))
            _ = try model.prepare(prompt, cache: model.newCache(parameters: nil), windowSize: 512)
            #expect(model.pieces == Array(repeating: piece, count: 599 / piece))
        }
    }

    @Test("a small model keeps large pieces, however much memory is in use", arguments: [40, 48])
    func aSmallModel(layers: Int) {
        let model = ClaimedSizeModel(layers: layers, gibibytes: 13)
        func piece(model: Module?) -> Int {
            AdaptivePrefillChunker(
                requestedStep: 512, cache: (0 ..< layers).map { _ in KVCacheSimple() }, model: model,
                activeBytes: 32 << 30
            ).nextChunkSize(pastTokens: 0)
        }
        #expect(piece(model: model) == 512)
        // Without a model the memory in use is all there is to go by.
        #expect(piece(model: nil) < 512)
    }

    @Test("a vision model's embedding is cut by the same rule")
    func anEmbedding() async throws {
        try await MLXMetalTestLock.withLock {
            let model = ClaimedSizeModel(layers: 48, gibibytes: 20)
            var pieces: [Int] = []
            try chunkedPrefillEmbedding(
                inputEmbedding: MLXArray.zeros([1, 600, 2]), cache: model.newCache(parameters: nil), model: model,
                prefillStepSize: 512
            ) { pieces.append($0.dim(1)) }
            #expect(pieces == [128, 128, 128, 128, 88])
        }
    }
}
