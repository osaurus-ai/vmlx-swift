import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon

/// gpt-oss adds a learned sink to every attention layer. Metal's attention takes a sink only with floats, so these layers
/// keep their keys and values as floats, whatever cache quantization the server chooses.
@Suite("gpt-oss: attention sinks and quantized caches", .serialized)
struct GPTOSSSinkCacheTests {
    private static let promptLength = 24

    /// Two layers, one sliding and one full, with heads of 64 so that 8-bit quantization applies to them.
    private static func model(sinks: [Float] = [2, 1.5]) throws -> GPTOSSModel {
        let config = try JSONDecoder().decode(
            GPTOSSConfiguration.self,
            from: Data(
                """
                {"model_type":"gpt_oss","num_hidden_layers":2,"num_local_experts":4,"num_experts_per_tok":2,
                "vocab_size":64,"rms_norm_eps":0.00001,"hidden_size":64,"intermediate_size":64,"head_dim":64,
                "num_attention_heads":2,"num_key_value_heads":1,"sliding_window":8,"rope_theta":10000,
                "layer_types":["sliding_attention","full_attention"]}
                """.utf8))
        let model = GPTOSSModel(config)
        MLXRandom.seed(474)
        let weights = model.parameters().flattened().map { name, array in
            let values =
                if name.hasSuffix("sinks") {
                    MLXArray(sinks)
                } else if name.contains("norm") {
                    MLXArray.ones(array.shape)
                } else {
                    MLXRandom.normal(array.shape) * 0.1
                }
            return (name, values.asType(.bfloat16))
        }
        model.update(parameters: .unflattened(weights))
        return model
    }

    private static func tokens(_ range: Range<Int>) -> MLXArray {
        MLXArray(range.map { Int32($0 * 7 % 64) }).reshaped(1, range.count)
    }

    /// The prompt, then the cache quantization of `mode`, as before the first decode step.
    private static func prefilled(_ model: GPTOSSModel, _ mode: KVQuantizationMode) -> [KVCache] {
        var cache = model.newCache(parameters: GenerateParameters(kvMode: mode))
        eval(model(tokens(0 ..< promptLength), cache: cache), cache)
        maybeQuantizeKVCache(cache: &cache, kvBits: nil, kvMode: mode)
        return cache
    }

    /// The logits of the first decode step without cache quantization.
    private static func exactStep(_ model: GPTOSSModel) -> MLXArray {
        model(tokens(promptLength ..< promptLength + 1), cache: prefilled(model, .none))
    }

    /// The control for the tests below: they would notice a decode step without the sinks.
    @Test("A decode step of the toy model depends on the sinks")
    func sinksMatter() throws {
        try MLXMetalTestLock.withLock {
            let difference = try Self.exactStep(Self.model()) - Self.exactStep(Self.model(sinks: [0, 0]))
            #expect(abs(difference).max().item(Float.self) > 0.2)
        }
    }

    @Test("The server's default cache mode leaves layers with sinks as floats")
    func defaultModeKeepsFloats() throws {
        try MLXMetalTestLock.withLock {
            let mode = VMLXServerCacheSettings().defaultKVMode
            #expect(mode == .affine(bits: 8, groupSize: 64))
            let model = try Self.model()
            for mode in [mode, .affine(bits: 4, groupSize: 64), .fp8, .turboQuant(keyBits: 4, valueBits: 4)] {
                let cache = Self.prefilled(model, mode)
                #expect(!cache.contains { $0 is QuantizedKVCacheProtocol || $0 is TurboQuantKVCache }, "\(mode)")
            }
        }
    }

    @Test("Prompt boundaries keep the cache type, in memory and on disk")
    func boundariesKeepTheType() throws {
        try MLXMetalTestLock.withLock {
            let model = try Self.model()
            let mode = VMLXServerCacheSettings().defaultKVMode
            let live = Self.prefilled(model, mode)
            try #require(!live.contains { $0 is QuantizedKVCacheProtocol })
            let checkpoint = try #require(
                AppendOnlyPromptCheckpoint.capture(cache: live, tokenCount: Self.promptLength))
            let next = Self.tokens(Self.promptLength ..< Self.promptLength + 1)
            let expected = model(next, cache: live)
            eval(expected, live)

            var kept = try #require(checkpoint.materialize(from: live))
            let record = TQDiskSerializer.serialize(cache: kept, preserveStandardKVStorageDType: true)
            maybeQuantizeKVCache(cache: &kept, kvBits: nil, kvMode: mode)
            #expect(!kept.contains { $0 is QuantizedKVCacheProtocol })

            var restored = model.newCache(parameters: nil)
            #expect(
                restoreFromDiskArrays(record, into: &restored, requirePromptBoundary: true) == Self.promptLength)
            maybeQuantizeKVCache(cache: &restored, kvBits: nil, kvMode: mode)
            guard !restored.contains(where: { $0 is QuantizedKVCacheProtocol }) else {
                Issue.record("the restored cache was quantized")
                return
            }
            #expect(arrayEqual(model(next, cache: restored), expected).item(Bool.self))
        }
    }

    @Test("A decode step gives the same logits with the server's default cache mode as without quantization")
    func decodeAfterTheDefaultMode() throws {
        try MLXMetalTestLock.withLock {
            let model = try Self.model()
            let next = Self.tokens(Self.promptLength ..< Self.promptLength + 1)
            let usual = model(next, cache: Self.prefilled(model, VMLXServerCacheSettings().defaultKVMode))
            #expect(arrayEqual(usual, Self.exactStep(model)).item(Bool.self))
        }
    }

    /// Otherwise a choice probe copies the whole cache for every branch.
    @Test("A choice probe can still roll the cache back")
    func probesRollBack() throws {
        try MLXMetalTestLock.withLock {
            let cache = try Self.model().newCache(parameters: nil)
            #expect(cacheCanSafelyTrim(cache, extraTokens: 2))
            // MiMo V2 Flash and Inkling 2 use this one.
            #expect(cacheCanSafelyTrim([NonQuantizableKVCacheSimple()], extraTokens: 2))
        }
    }

    @Test("A quantized cache from a caller gets the sinks, too")
    func quantizedCacheFromACaller() throws {
        try MLXMetalTestLock.withLock {
            let model = try Self.model()
            let next = Self.tokens(Self.promptLength ..< Self.promptLength + 1)
            let exact = Self.exactStep(model)
            let cache: [KVCache] = [
                RotatingKVCache(maxSize: 8, keep: 0), QuantizedKVCache(groupSize: 64, bits: 8),
            ]
            eval(model(Self.tokens(0 ..< Self.promptLength), cache: cache), cache)
            let quantized = model(next, cache: cache)
            #expect(quantized.shape == exact.shape)
            // 8 bits cost a little precision; missing sinks cost more than 0.2 (`sinksMatter`).
            #expect(abs(quantized - exact).max().item(Float.self) < 0.1)
        }
    }

    @Test("MiMo's shared attention applies the sinks to a quantized cache")
    func sharedAttentionWithSinks() {
        MLXMetalTestLock.withLock {
            let wave = { (phase: Float, length: Int) in
                sin(MLXArray(0 ..< 2 * length * 64).asType(.float32) * 0.37 + phase).reshaped(1, 2, length, 64)
            }
            let sinks = MLXArray([Float(0.5), -0.25])
            let q = wave(1, 5)
            let k = wave(2, 5)
            let v = wave(3, 5)
            let attend = { (cache: KVCache?, sinks: MLXArray?) in
                attentionWithCacheUpdateAndSinks(
                    queries: q, keys: k, values: v, cache: cache, scale: 0.125, mask: .causal, sinks: sinks)
            }
            let exact = attend(nil, sinks)
            let quantized = attend(QuantizedKVCache(groupSize: 64, bits: 8), sinks)
            let withoutSinks = attend(nil, nil)
            #expect(abs(quantized - exact).max().item(Float.self) < 0.02)
            #expect(abs(withoutSinks - exact).max().item(Float.self) > 0.1)
        }
    }
}
