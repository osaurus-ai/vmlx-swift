// Copyright © 2025 Osaurus & JANG. All rights reserved.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 9A: Qwen4 PLE/MTP/Batch & Quantized KV Causal Mask")
struct Wave9AQwen4MTPBatchAndMaskTests {

    @Test("QuantizedKVCache.makeMask returns symbolic .causal at nonzero offset")
    func quantizedKVCacheSymbolicCausalMask() throws {
        let cache = QuantizedKVCache(groupSize: 64, bits: 4)
        _ = cache.updateQuantized(
            keys: MLXRandom.normal([1, 2, 32, 64]).asType(.bfloat16),
            values: MLXRandom.normal([1, 2, 32, 64]).asType(.bfloat16)
        )
        #expect(cache.offset == 32)

        if case .none = cache.makeMask(n: 1, windowSize: nil, returnArray: false) {
        } else {
            Issue.record("expected .none for n == 1")
        }

        if case .causal = cache.makeMask(n: 8, windowSize: nil, returnArray: false) {
        } else {
            Issue.record("expected .causal for n > 1 at nonzero offset with windowSize == nil")
        }

        if case .array(let explicit) = cache.makeMask(n: 8, windowSize: nil, returnArray: true) {
            #expect(explicit.shape == [8, 40])
        } else {
            Issue.record("expected .array when returnArray == true")
        }

        if case .array(let windowed) = cache.makeMask(n: 8, windowSize: 16, returnArray: false) {
            #expect(windowed.shape == [8, 40])
        } else {
            Issue.record("expected .array when offset + n exceeds windowSize")
        }
    }

    @Test("TurboQuantKVCache.makeMask returns symbolic .causal at nonzero offset")
    func turboQuantKVCacheSymbolicCausalMask() throws {
        let cache = TurboQuantKVCache(keyBits: 4, valueBits: 4)
        _ = cache.update(
            keys: MLXRandom.normal([1, 2, 32, 64]).asType(.float16),
            values: MLXRandom.normal([1, 2, 32, 64]).asType(.float16)
        )
        #expect(cache.offset == 32)

        if case .causal = cache.makeMask(n: 16, windowSize: nil, returnArray: false) {
        } else {
            Issue.record("expected .causal for TurboQuantKVCache at nonzero offset")
        }
        if case .none = cache.makeMask(n: 1, windowSize: nil, returnArray: false) {
        } else {
            Issue.record("expected .none for n == 1")
        }
    }

    #if canImport(Metal)
    @Test("QuantizedFlashDecodeAttention matches explicit masked attention on L=4 verify at offset > 0")
    func quantizedFlashDecodeVerifyAtNonzeroOffset() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        for bits in [4, 8] {
            MLXRandom.seed(UInt64(900 + bits))
            let cache = QuantizedKVCache(groupSize: 64, bits: bits)
            let prefillK = MLXRandom.normal([1, 2, 96, 128]).asType(.bfloat16)
            let prefillV = MLXRandom.normal([1, 2, 96, 128]).asType(.bfloat16)
            _ = cache.updateQuantized(keys: prefillK, values: prefillV)

            let q = MLXRandom.normal([1, 4, 4, 128]).asType(.bfloat16)
            let stepK = MLXRandom.normal([1, 2, 4, 128]).asType(.bfloat16)
            let stepV = MLXRandom.normal([1, 2, 4, 128]).asType(.bfloat16)
            let maskCausal = cache.makeMask(n: 4, windowSize: nil, returnArray: false)
            let maskExplicit = cache.makeMask(n: 4, windowSize: nil, returnArray: true)
            let (qK, qV) = cache.updateQuantized(keys: stepK, values: stepV)

            #expect(QuantizedFlashDecodeAttention.isEligible(
                queries: q, quantizedKeys: qK, quantizedValues: qV,
                mask: maskCausal, groupSize: 64, bits: bits, mode: .affine
            ))

            let scale = Float(1.0 / sqrt(128.0))
            let fast = quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qK, quantizedValues: qV,
                scale: scale, mask: maskCausal, groupSize: 64, bits: bits, mode: .affine
            )
            let ref = quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qK, quantizedValues: qV,
                scale: scale, mask: maskExplicit, groupSize: 64, bits: bits, mode: .affine
            )
            MLX.eval(fast, ref)
            let maxDiff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(maxDiff < 0.02, "bits=\(bits) maxDiff=\(maxDiff)")
        }
    }
    #endif
}
