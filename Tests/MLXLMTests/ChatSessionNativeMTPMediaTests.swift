import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// ChatSession speculates with native MTP on a request that carries an image when the model can
/// (`NativeMTPMediaCapable`), as `generate(...)` and BatchEngine do. It used to check eligibility
/// without the model, so every image request through ChatSession decoded token by token.
@Suite("ChatSession native MTP with media", .serialized)
struct ChatSessionNativeMTPMediaTests {
    @Test("An image request through ChatSession drafts with the model's MTP head")
    func imageRequestSpeculates() async throws {
        let model = MediaMTPModel()
        let processor = ImageInputProcessor()
        let context = ModelContext(
            configuration: processor.base.configuration, model: model, processor: processor,
            tokenizer: processor.base.tokenizer)
        var parameters = GenerateParameters(maxTokens: 8, temperature: 0)
        parameters.draftStrategy = .nativeMTP(depth: 1)
        let session = ChatSession(context, generateParameters: parameters)

        _ = try await session.respond(to: "describe", image: .array(MLXArray.zeros([4, 4, 3])))

        #expect(model.sawMedia, "the request carried the image to the model")
        #expect(model.mtpForwards > 0, "native MTP must run for an image request")
    }
}

/// The test processor's prompt, plus a small image when the request has one.
private struct ImageInputProcessor: UserInputProcessor {
    let base = TestInputProcessor()

    func prepare(input: UserInput) throws -> LMInput {
        let text = try base.prepare(input: input).text
        guard !input.images.isEmpty else { return LMInput(text: text) }
        return LMInput(text: text, image: .init(pixels: MLXArray.zeros([1, 4, 4, 3])))
    }
}

/// A media-capable native-MTP model whose target and head both predict token + 1.
private final class MediaMTPModel: Module, LanguageModel, NativeMTPModel, NativeMTPMediaCapable,
    KVCacheDimensionProvider, @unchecked Sendable
{
    var kvHeads: [Int] { [1] }
    var nativeMTPAvailable: Bool { true }
    private(set) var mtpForwards = 0
    private(set) var sawMedia = false

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }
    func makeNativeMTPCache() -> [KVCache] { [KVCacheSimple()] }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        sawMedia = sawMedia || input.image != nil
        return .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        nativeBackboneForward(inputs, cache: cache).logits
    }

    func nativeBackboneForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
        if let kv = cache?.first {
            let n = inputs.size
            let rows = MLXArray((kv.offset ..< (kv.offset + n)).map(Float.init)).reshaped(1, 1, n, 1)
            let (keys, values) = kv.update(keys: rows, values: rows)
            MLX.eval(keys, values)
        }
        return next(inputs)
    }

    func nativeMTPForward(hiddenStates: MLXArray, nextTokenIds: MLXArray, cache: [KVCache]?)
        -> NativeMTPForwardResult
    {
        mtpForwards += 1
        return next(nextTokenIds)
    }

    private func next(_ inputs: MLXArray) -> NativeMTPForwardResult {
        let ids = inputs.reshaped(-1).asArray(Int32.self)
        let logits = ids.flatMap { token in (0 ..< 100).map { $0 == (Int(token) + 1) % 100 ? Float(100) : -100 } }
        return .init(
            logits: MLXArray(logits).reshaped(1, ids.count, 100),
            hiddenStates: MLXArray.zeros([1, ids.count, 4]))
    }
}
