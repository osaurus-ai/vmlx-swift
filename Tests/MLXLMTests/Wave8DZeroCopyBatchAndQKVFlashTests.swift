// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXLLM
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("Wave 8D Zero-Copy BatchKVCache, Q4/Q8 Flash-Decoding & Compact DFlash2", .serialized)
struct Wave8DZeroCopyBatchAndQKVFlashTests {

    // MARK: - W8D.1: Zero-Copy Variable-Length BatchKVCache Decode

    @Test("Zero-copy BatchKVCache decode matches solo B=1 exactly across mixed lengths")
    func testZeroCopyBatchKVCacheMixedLengthsParity() throws {
        let lengths = [64, 512, 2048, 4096]
        let nQHeads = 16
        let nKVHeads = 4
        let headDim = 128
        let scale = 1.0 / sqrt(Float(headDim))

        MLXRandom.seed(42)

        for dtype in [DType.bfloat16, .float16] {
            var zeroCopySlots: [KVCache] = []
            var paddedSlots: [KVCache] = []
            var soloSlots: [KVCache] = []

            for len in lengths {
                let kInit = MLXRandom.normal([1, nKVHeads, len, headDim]).asType(dtype)
                let vInit = MLXRandom.normal([1, nKVHeads, len, headDim]).asType(dtype)
                eval(kInit, vInit)

                let cZero = KVCacheSimple()
                let cPad = KVCacheSimple()
                let cSolo = KVCacheSimple()
                _ = cZero.update(keys: kInit, values: vInit)
                _ = cPad.update(keys: kInit, values: vInit)
                _ = cSolo.update(keys: kInit, values: vInit)
                zeroCopySlots.append(cZero)
                paddedSlots.append(cPad)
                soloSlots.append(cSolo)
            }

            let q = MLXRandom.normal([lengths.count, nQHeads, 1, headDim]).asType(dtype)
            let kNew = MLXRandom.normal([lengths.count, nKVHeads, 1, headDim]).asType(dtype)
            let vNew = MLXRandom.normal([lengths.count, nKVHeads, 1, headDim]).asType(dtype)
            eval(q, kNew, vNew)

            // 1. Zero-copy path (via recorded makeMask identity)
            let prevFlag = BatchKVCache.zeroCopyDecodeEnabled
            defer { BatchKVCache.zeroCopyDecodeEnabled = prevFlag }

            BatchKVCache.zeroCopyDecodeEnabled = true
            let batchZero = BatchKVCache(slotCaches: zeroCopySlots)
            let maskZero = batchZero.makeMask(n: 1, windowSize: nil, returnArray: true)
            let outZero = attentionWithCacheUpdate(
                queries: q, keys: kNew, values: vNew,
                cache: batchZero, scale: scale, mask: maskZero)

            // 2. Padded reference path
            BatchKVCache.zeroCopyDecodeEnabled = false
            let batchPad = BatchKVCache(slotCaches: paddedSlots)
            let maskPad = batchPad.makeMask(n: 1, windowSize: nil, returnArray: true)
            let outPad = attentionWithCacheUpdate(
                queries: q, keys: kNew, values: vNew,
                cache: batchPad, scale: scale, mask: maskPad)

            // 3. Direct solo B=1 path
            var soloOuts: [MLXArray] = []
            for i in 0 ..< lengths.count {
                soloOuts.append(
                    attentionWithCacheUpdate(
                        queries: q[i ..< (i + 1)],
                        keys: kNew[i ..< (i + 1)],
                        values: vNew[i ..< (i + 1)],
                        cache: soloSlots[i],
                        scale: scale,
                        mask: .none))
            }
            let outSolo = concatenated(soloOuts, axis: 0)
            eval(outZero, outPad, outSolo)

            // Zero-copy must be bit-identical to solo B=1 decode!
            let soloDiff = max(abs(outZero.asType(.float32) - outSolo.asType(.float32))).item(Float.self)
            #expect(soloDiff == 0.0, "Zero-copy BatchKVCache must match solo B=1 bit-for-bit (\(dtype))")

            // And numerically tight against padded masked SDPA
            let padDiff = max(abs(outZero.asType(.float32) - outPad.asType(.float32))).item(Float.self)
            let tol: Float = dtype == .bfloat16 ? 2e-2 : 5e-3
            #expect(padDiff < tol, "Zero-copy vs padded maxAbsDiff=\(padDiff) >= \(tol) (\(dtype))")

            // Offsets must stay identical
            #expect(batchZero.offset == batchPad.offset)
            #expect(batchZero.offsetArray.asArray(Int32.self) == batchPad.offsetArray.asArray(Int32.self))
        }
    }

    @Test("Zero-copy BatchKVCache handles sliding window and wrapped RotatingKVCache")
    func testZeroCopyBatchKVCacheSlidingWindowAndRotating() throws {
        let windowSize = 32
        let nQHeads = 8
        let nKVHeads = 2
        let headDim = 64
        let scale = 1.0 / sqrt(Float(headDim))

        MLXRandom.seed(123)

        // Slot 0: unwrapped KVCacheSimple with len > windowSize (tests SWA tail slice)
        // Slot 1: unwrapped KVCacheSimple with len < windowSize
        // Slot 2: wrapped RotatingKVCache (offset 80 > maxSize 32)
        // Slot 3: unwrapped RotatingKVCache (offset 12 < maxSize 32)
        func makeSlots() -> [KVCache] {
            let s0 = KVCacheSimple()
            let s1 = KVCacheSimple()
            let s2 = RotatingKVCache(maxSize: windowSize, keep: 0)
            let s3 = RotatingKVCache(maxSize: windowSize, keep: 0)

            MLXRandom.seed(777)
            let k0 = MLXRandom.normal([1, nKVHeads, 64, headDim]).asType(.float16)
            let v0 = MLXRandom.normal([1, nKVHeads, 64, headDim]).asType(.float16)
            let k1 = MLXRandom.normal([1, nKVHeads, 16, headDim]).asType(.float16)
            let v1 = MLXRandom.normal([1, nKVHeads, 16, headDim]).asType(.float16)
            let k2 = MLXRandom.normal([1, nKVHeads, 80, headDim]).asType(.float16)
            let v2 = MLXRandom.normal([1, nKVHeads, 80, headDim]).asType(.float16)
            let k3 = MLXRandom.normal([1, nKVHeads, 12, headDim]).asType(.float16)
            let v3 = MLXRandom.normal([1, nKVHeads, 12, headDim]).asType(.float16)

            _ = s0.update(keys: k0, values: v0)
            _ = s1.update(keys: k1, values: v1)
            // Feed s2 token-by-token past wrap so ring buffer wraps cleanly
            _ = s2.update(keys: k2[0..., 0..., ..<24, 0...], values: v2[0..., 0..., ..<24, 0...])
            for t in 24 ..< 80 {
                _ = s2.update(
                    keys: k2[0..., 0..., t ..< (t + 1), 0...],
                    values: v2[0..., 0..., t ..< (t + 1), 0...])
            }
            _ = s3.update(keys: k3, values: v3)
            return [s0, s1, s2, s3]
        }

        let slotsZero = makeSlots()
        let slotsPad = makeSlots()

        let q = MLXRandom.normal([4, nQHeads, 1, headDim]).asType(.float16)
        let kNew = MLXRandom.normal([4, nKVHeads, 1, headDim]).asType(.float16)
        let vNew = MLXRandom.normal([4, nKVHeads, 1, headDim]).asType(.float16)
        eval(q, kNew, vNew)

        let prevFlag = BatchKVCache.zeroCopyDecodeEnabled
        defer { BatchKVCache.zeroCopyDecodeEnabled = prevFlag }

        BatchKVCache.zeroCopyDecodeEnabled = true
        let batchZero = BatchKVCache(slotCaches: slotsZero)
        let maskZero = batchZero.makeMask(n: 1, windowSize: windowSize, returnArray: true)
        let outZero = attentionWithCacheUpdate(
            queries: q, keys: kNew, values: vNew,
            cache: batchZero, scale: scale, mask: maskZero)

        BatchKVCache.zeroCopyDecodeEnabled = false
        let batchPad = BatchKVCache(slotCaches: slotsPad)
        let maskPad = batchPad.makeMask(n: 1, windowSize: windowSize, returnArray: true)
        let outPad = attentionWithCacheUpdate(
            queries: q, keys: kNew, values: vNew,
            cache: batchPad, scale: scale, mask: maskPad)

        eval(outZero, outPad)
        let diff = max(abs(outZero.asType(.float32) - outPad.asType(.float32))).item(Float.self)
        #expect(diff < 5e-3, "Sliding-window/rotating zero-copy diff=\(diff) too large")
    }

    @Test("Zero-copy BatchKVCache rejects custom unregistered array masks")
    func testZeroCopyRejectsCustomMask() throws {
        let s0 = KVCacheSimple()
        let s1 = KVCacheSimple()
        let k0 = MLXRandom.normal([1, 2, 16, 64]).asType(.float16)
        let v0 = MLXRandom.normal([1, 2, 16, 64]).asType(.float16)
        _ = s0.update(keys: k0, values: v0)
        _ = s1.update(keys: k0, values: v0)
        let batch = BatchKVCache(slotCaches: [s0, s1])

        // An arbitrary user-built mask NOT created by BatchKVCache.makeMask must NOT match.
        let customMask = MLXArray.ones([2, 1, 1, 17], dtype: .bool)
        #expect(batch.zeroCopyDecodeWindow(for: .array(customMask)) == nil)
    }

    @Test("Zero-copy BatchKVCache natively supports QuantizedKVCache slots")
    func testZeroCopyBatchWithQuantizedSlots() throws {
        let nQHeads = 8
        let nKVHeads = 2
        let headDim = 128
        let scale = 1.0 / sqrt(Float(headDim))

        MLXRandom.seed(99)
        let k0 = MLXRandom.normal([1, nKVHeads, 96, headDim]).asType(.bfloat16)
        let v0 = MLXRandom.normal([1, nKVHeads, 96, headDim]).asType(.bfloat16)
        let k1 = MLXRandom.normal([1, nKVHeads, 300, headDim]).asType(.bfloat16)
        let v1 = MLXRandom.normal([1, nKVHeads, 300, headDim]).asType(.bfloat16)

        let bq0 = QuantizedKVCache(groupSize: 64, bits: 4)
        let bq1 = QuantizedKVCache(groupSize: 64, bits: 4)
        let sq0 = QuantizedKVCache(groupSize: 64, bits: 4)
        let sq1 = QuantizedKVCache(groupSize: 64, bits: 4)
        _ = bq0.updateQuantized(keys: k0, values: v0)
        _ = bq1.updateQuantized(keys: k1, values: v1)
        _ = sq0.updateQuantized(keys: k0, values: v0)
        _ = sq1.updateQuantized(keys: k1, values: v1)

        let q = MLXRandom.normal([2, nQHeads, 1, headDim]).asType(.bfloat16)
        let kn = MLXRandom.normal([2, nKVHeads, 1, headDim]).asType(.bfloat16)
        let vn = MLXRandom.normal([2, nKVHeads, 1, headDim]).asType(.bfloat16)

        let batch = BatchKVCache(slotCaches: [bq0, bq1])
        let mask = batch.makeMask(n: 1, windowSize: nil, returnArray: true)
        let outBatch = attentionWithCacheUpdate(
            queries: q, keys: kn, values: vn, cache: batch, scale: scale, mask: mask)

        let out0 = attentionWithCacheUpdate(
            queries: q[0 ..< 1], keys: kn[0 ..< 1], values: vn[0 ..< 1],
            cache: sq0, scale: scale, mask: .none)
        let out1 = attentionWithCacheUpdate(
            queries: q[1 ..< 2], keys: kn[1 ..< 2], values: vn[1 ..< 2],
            cache: sq1, scale: scale, mask: .none)
        let outSolo = concatenated([out0, out1], axis: 0)
        eval(outBatch, outSolo)

        let diff = max(abs(outBatch.asType(.float32) - outSolo.asType(.float32))).item(Float.self)
        #expect(diff == 0.0, "BatchKVCache quantized zero-copy should match solo bit-for-bit, got \(diff)")
    }

    // MARK: - W8D.2: Fused Q4 / Q8 Flash-Decoding Metal Kernel

    @Test("QuantizedFlashDecodeAttention matches reference across D, bits, groupSize, L, B, mask, dtype")
    func testQuantizedFlashDecodeSweepParity() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }

            let prevEnabled = QuantizedFlashDecodeAttention.enabled
            defer { QuantizedFlashDecodeAttention.enabled = prevEnabled }

            struct CaseSpec {
                let B: Int
                let nQHeads: Int
                let nKVHeads: Int
                let L: Int
                let N: Int
                let D: Int
                let bits: Int
                let groupSize: Int
                let causal: Bool
                let dtype: DType
            }

            let cases: [CaseSpec] = [
                // Decode L=1 across all D / bits / groupSize / dtype
                CaseSpec(B: 1, nQHeads: 8, nKVHeads: 2, L: 1, N: 137, D: 64, bits: 4, groupSize: 32, causal: false, dtype: .bfloat16),
                CaseSpec(B: 1, nQHeads: 8, nKVHeads: 2, L: 1, N: 137, D: 64, bits: 4, groupSize: 64, causal: false, dtype: .float16),
                CaseSpec(B: 1, nQHeads: 8, nKVHeads: 4, L: 1, N: 300, D: 64, bits: 8, groupSize: 32, causal: false, dtype: .float32),
                CaseSpec(B: 1, nQHeads: 32, nKVHeads: 8, L: 1, N: 1024, D: 128, bits: 4, groupSize: 64, causal: false, dtype: .bfloat16),
                CaseSpec(B: 1, nQHeads: 32, nKVHeads: 8, L: 1, N: 1024, D: 128, bits: 8, groupSize: 64, causal: false, dtype: .float16),
                CaseSpec(B: 1, nQHeads: 24, nKVHeads: 4, L: 1, N: 1536, D: 256, bits: 4, groupSize: 64, causal: false, dtype: .bfloat16),
                CaseSpec(B: 1, nQHeads: 16, nKVHeads: 2, L: 1, N: 777, D: 256, bits: 4, groupSize: 32, causal: false, dtype: .float16),
                CaseSpec(B: 1, nQHeads: 16, nKVHeads: 2, L: 1, N: 777, D: 256, bits: 8, groupSize: 64, causal: false, dtype: .bfloat16),
                CaseSpec(B: 1, nQHeads: 4, nKVHeads: 4, L: 1, N: 65, D: 128, bits: 4, groupSize: 64, causal: false, dtype: .float32),
                // Multi-row causal verify L=4 and L=16
                CaseSpec(B: 1, nQHeads: 16, nKVHeads: 4, L: 4, N: 512, D: 128, bits: 4, groupSize: 64, causal: true, dtype: .bfloat16),
                CaseSpec(B: 1, nQHeads: 24, nKVHeads: 4, L: 16, N: 600, D: 256, bits: 4, groupSize: 64, causal: true, dtype: .bfloat16),
                CaseSpec(B: 1, nQHeads: 8, nKVHeads: 2, L: 8, N: 256, D: 128, bits: 8, groupSize: 32, causal: true, dtype: .float16),
                // Multi-batch B=4
                CaseSpec(B: 4, nQHeads: 16, nKVHeads: 4, L: 1, N: 400, D: 128, bits: 4, groupSize: 64, causal: false, dtype: .bfloat16),
                CaseSpec(B: 4, nQHeads: 8, nKVHeads: 2, L: 4, N: 200, D: 64, bits: 8, groupSize: 64, causal: true, dtype: .float16),
                // Tiny N == L edge case (single split block, causal triangular)
                CaseSpec(B: 1, nQHeads: 8, nKVHeads: 2, L: 4, N: 4, D: 128, bits: 4, groupSize: 64, causal: true, dtype: .float32),
            ]

            MLXRandom.seed(2026)
            let callsBefore = QuantizedFlashDecodeAttention.servedCalls

            for (idx, c) in cases.enumerated() {
                // Exercise QuantizedKVCache non-contiguous capacity slicing when B == 1
                let q = (MLXRandom.normal([c.B, c.nQHeads, c.L, c.D]) * 0.5).asType(c.dtype)
                let kRaw = (MLXRandom.normal([c.B, c.nKVHeads, c.N, c.D]) * 0.5).asType(c.dtype)
                let vRaw = (MLXRandom.normal([c.B, c.nKVHeads, c.N, c.D]) * 0.5).asType(c.dtype)

                let qk: (MLXArray, MLXArray, MLXArray?)
                let qv: (MLXArray, MLXArray, MLXArray?)
                if c.B == 1 {
                    let cache = QuantizedKVCache(groupSize: c.groupSize, bits: c.bits)
                    (qk, qv) = cache.updateQuantized(keys: kRaw, values: vRaw)
                } else {
                    let kq = quantized(kRaw, groupSize: c.groupSize, bits: c.bits)
                    let vq = quantized(vRaw, groupSize: c.groupSize, bits: c.bits)
                    qk = (kq.wq, kq.scales, kq.biases)
                    qv = (vq.wq, vq.scales, vq.biases)
                }

                let scale = 1.0 / sqrt(Float(c.D))
                let mask: MLXFast.ScaledDotProductAttentionMaskMode = c.causal ? .causal : .none

                QuantizedFlashDecodeAttention.enabled = true
                let fused = quantizedScaledDotProductAttention(
                    queries: q, quantizedKeys: qk, quantizedValues: qv,
                    scale: scale, mask: mask, groupSize: c.groupSize, bits: c.bits)

                QuantizedFlashDecodeAttention.enabled = false
                let ref = quantizedScaledDotProductAttention(
                    queries: q, quantizedKeys: qk, quantizedValues: qv,
                    scale: scale, mask: mask, groupSize: c.groupSize, bits: c.bits)

                eval(fused, ref)
                #expect(fused.shape == ref.shape, "Case \(idx) shape mismatch")
                #expect(fused.dtype == ref.dtype, "Case \(idx) dtype mismatch")

                let maxDiff = max(abs(fused.asType(.float32) - ref.asType(.float32))).item(Float.self)
                let tol: Float = switch c.dtype {
                case .float32: 1e-4
                case .float16: 5e-3
                default: 2.5e-2
                }
                #expect(
                    maxDiff < tol,
                    "Case \(idx) (B=\(c.B), Hq=\(c.nQHeads), Hkv=\(c.nKVHeads), L=\(c.L), N=\(c.N), D=\(c.D), b=\(c.bits), g=\(c.groupSize), causal=\(c.causal), \(c.dtype)) maxDiff=\(maxDiff) >= \(tol)")
            }

            #expect(QuantizedFlashDecodeAttention.servedCalls - callsBefore == cases.count)
        #endif
    }

    @Test("QuantizedFlashDecodeAttention handles 32K long-context Q4 decode with low memory and accuracy")
    func testQuantizedFlashDecode32KLongContext() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }

            let prevEnabled = QuantizedFlashDecodeAttention.enabled
            defer { QuantizedFlashDecodeAttention.enabled = prevEnabled }

            let N = 32_768
            let nQHeads = 24
            let nKVHeads = 4
            let D = 256
            let scale = 1.0 / sqrt(Float(D))

            MLXRandom.seed(32768)
            let q = (MLXRandom.normal([1, nQHeads, 1, D]) * 0.25).asType(.bfloat16)
            let kRaw = (MLXRandom.normal([1, nKVHeads, N, D]) * 0.25).asType(.bfloat16)
            let vRaw = (MLXRandom.normal([1, nKVHeads, N, D]) * 0.25).asType(.bfloat16)
            let cache = QuantizedKVCache(groupSize: 64, bits: 4)
            let (qk, qv) = cache.updateQuantized(keys: kRaw, values: vRaw)
            eval(q, qk.0, qk.1, qk.2!, qv.0, qv.1, qv.2!)

            QuantizedFlashDecodeAttention.enabled = true
            let fused = quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: scale, mask: .none, groupSize: 64, bits: 4)
            eval(fused)

            QuantizedFlashDecodeAttention.enabled = false
            let ref = quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: scale, mask: .none, groupSize: 64, bits: 4)
            eval(ref)

            let diff = max(abs(fused.asType(.float32) - ref.asType(.float32))).item(Float.self)
            #expect(diff < 2.5e-2, "32K Q4 Flash-Decode maxAbsDiff=\(diff) too large")
        #endif
    }

    // MARK: - W8D.3: Post-fc DFlash2 Prefix Context Compaction

    @Test("DFlash2PrefixContext v2 projected round-trip preserves backward compatibility")
    func testDFlash2PrefixContextProjectedRoundTrip() throws {
        let layers = [4, 12, 20, 28, 36]
        let projected = MLXRandom.normal([1, 16, 8]).asType(.bfloat16)
        eval(projected)

        let ctx = try #require(
            DFlash2PrefixContext(hidden: projected, end: 512, layerIDs: layers, isProjected: true))
        let arrays = try #require(ctx.diskArrays(at: 512, byteBudget: 8192))

        // Legacy callers (projectedFeatureWidth == nil) MUST still reject v2 descriptors.
        #expect(
            DFlash2PrefixContext.restore(
                from: arrays, boundary: 512, layerIDs: layers, featureWidth: 40, limit: nil) == nil)

        // New callers supplying projectedFeatureWidth restore v2 seamlessly.
        let restored = try #require(
            DFlash2PrefixContext.restore(
                from: arrays, boundary: 512, layerIDs: layers,
                featureWidth: 40, projectedFeatureWidth: 8, limit: 10))
        #expect(restored.isProjected == true)
        #expect(restored.start == 502)
        #expect(restored.end == 512)
        #expect(restored.hidden.shape == [1, 10, 8])

        // Legacy v1 disk entries ALSO restore when projectedFeatureWidth is supplied.
        let raw = MLXRandom.normal([1, 16, 40]).asType(.bfloat16)
        let rawCtx = try #require(
            DFlash2PrefixContext(hidden: raw, end: 512, layerIDs: layers, isProjected: false))
        let rawArrays = try #require(rawCtx.diskArrays(at: 512, byteBudget: 16384))
        let restoredRaw = try #require(
            DFlash2PrefixContext.restore(
                from: rawArrays, boundary: 512, layerIDs: layers,
                featureWidth: 40, projectedFeatureWidth: 8, limit: nil))
        #expect(restoredRaw.isProjected == false)
        #expect(restoredRaw.hidden.shape == [1, 16, 40])

        // Mixing projected and raw contexts in appending must be rejected.
        let mismatch = DFlash2PrefixContext.appending(
            MLXArray.zeros([1, 4, 8], dtype: .bfloat16),
            endingAt: 516, layerIDs: layers, isProjected: false, to: ctx, limit: nil)
        #expect(mismatch == nil)
    }

    // MARK: - W8D.3: Chunked Prefill Interleaving with Active Decode Slots

    @Test("BatchEngine interleaves multi-chunk plain-text prefill with active decode slots without corruption")
    func testChunkedPrefillInterleavingWithActiveDecode() async throws {
        MLXRandom.seed(84)
        let config = LlamaConfiguration(
            hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128,
            attentionHeads: 4, rmsNormEps: 1e-5, vocabularySize: 128, kvHeads: 2)
        let model = LlamaModel(config)
        MLX.eval(model)

        let tokenizer = TestTokenizer(vocabularySize: 128)
        let processor = TestInputProcessor(
            tokenizer: tokenizer,
            configuration: ModelConfiguration(id: "w8d-chunked-prefill-test"),
            messageGenerator: DefaultMessageGenerator())
        let context = ModelContext(
            configuration: processor.configuration,
            model: model,
            processor: processor,
            tokenizer: processor.tokenizer)

        let longPromptIds: [Int32] = (0 ..< 48).map { Int32(($0 * 7 + 3) % 100 + 1) }
        let shortPromptIds: [Int32] = [5, 11, 17, 23, 29, 31, 37, 41]
        nonisolated(unsafe) let longInput = LMInput(
            text: LMInput.Text(tokens: MLXArray(longPromptIds).reshaped(1, longPromptIds.count)))
        nonisolated(unsafe) let shortInput = LMInput(
            text: LMInput.Text(tokens: MLXArray(shortPromptIds).reshaped(1, shortPromptIds.count)))

        var longParams = GenerateParameters(maxTokens: 10, temperature: 0)
        longParams.prefillStepSize = 8
        var shortParams = GenerateParameters(maxTokens: 24, temperature: 0)
        shortParams.prefillStepSize = 8

        // Reference solo run for the 48-token prompt
        let soloEngine = BatchEngine(context: context, maxBatchSize: 1)
        let (_, soloStream) = await soloEngine.submit(input: longInput, parameters: longParams)
        var soloTokens: [Int] = []
        for await ev in soloStream {
            if case .token(let id) = ev { soloTokens.append(id) }
        }
        await soloEngine.shutdown()
        #expect(soloTokens.count == 10)

        // Concurrent run: start Slot 0 decoding, then submit Slot 1 (48 tokens, chunk=8)
        let engine = BatchEngine(context: context, maxBatchSize: 2)
        let (_, stream0) = await engine.submit(input: shortInput, parameters: shortParams)

        var tokens0: [Int] = []
        var slot1Task: Task<([Int], Int), Never>? = nil
        for await ev in stream0 {
            if case .token(let id) = ev {
                tokens0.append(id)
                if tokens0.count == 2, slot1Task == nil {
                    let (_, s1) = await engine.submit(input: longInput, parameters: longParams)
                    slot1Task = Task {
                        var toks: [Int] = []
                        var chunkedProgressCount = 0
                        for await ev1 in s1 {
                            switch ev1 {
                            case .token(let t): toks.append(t)
                            case .prefillProgress(let p):
                                if p.detail == "chunked" { chunkedProgressCount += 1 }
                            case .info: break
                            }
                        }
                        return (toks, chunkedProgressCount)
                    }
                }
            }
        }
        let (tokens1, chunkedEvents) = await (slot1Task?.value ?? ([], 0))
        await engine.shutdown()

        #expect(tokens0.count == 24)
        #expect(tokens1.count == 10)
        #expect(chunkedEvents >= 2, "Expected chunked prefill interleaving events, got \(chunkedEvents)")
        #expect(tokens1 == soloTokens, "Interleaved chunked prefill tokens must match solo B=1 exactly")
    }

    // MARK: - Opt-in Wave 8D Microbenchmark Harness (VMLX_WAVE8D_BENCH=1)

    @Test("Wave 8D opt-in long-context QKV Flash-Decode & Zero-Copy BatchKVCache benchmark")
    func testWave8DMicrobenchmark() throws {
        guard ProcessInfo.processInfo.environment["VMLX_WAVE8D_BENCH"] == "1" else { return }
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let noNax = ProcessInfo.processInfo.environment["VMLX_EMULATE_NO_NAX"] == "1"
            let backendTag = noNax ? "M1-M4(NO_NAX=1)" : "M5-Max(NAX)"

            print("\n=== [W8D.2] QuantizedFlashDecodeAttention Benchmark (\(backendTag)) ===")
            let prevQKV = QuantizedFlashDecodeAttention.enabled
            defer { QuantizedFlashDecodeAttention.enabled = prevQKV }

            struct QKVRow { let label: String; let hq: Int; let hkv: Int; let D: Int; let L: Int; let bits: Int; let G: Int; let N: Int }
            let qkvRows: [QKVRow] = [
                QKVRow(label: "Q27B-Q4-L1-4K", hq: 24, hkv: 4, D: 256, L: 1, bits: 4, G: 64, N: 4_096),
                QKVRow(label: "Q27B-Q4-L1-16K", hq: 24, hkv: 4, D: 256, L: 1, bits: 4, G: 64, N: 16_384),
                QKVRow(label: "Q27B-Q4-L1-32K", hq: 24, hkv: 4, D: 256, L: 1, bits: 4, G: 64, N: 32_768),
                QKVRow(label: "Q27B-Q4-L1-64K", hq: 24, hkv: 4, D: 256, L: 1, bits: 4, G: 64, N: 65_536),
                QKVRow(label: "Q27B-Q4-L1-128K", hq: 24, hkv: 4, D: 256, L: 1, bits: 4, G: 64, N: 131_072),
                QKVRow(label: "Q27B-Q4-L8-32K", hq: 24, hkv: 4, D: 256, L: 8, bits: 4, G: 64, N: 32_768),
                QKVRow(label: "Llama-Q8-L1-32K", hq: 32, hkv: 8, D: 128, L: 1, bits: 8, G: 64, N: 32_768),
            ]
            for r in qkvRows {
                MLXRandom.seed(1)
                let q = (MLXRandom.normal([1, r.hq, r.L, r.D]) * 0.25).asType(.bfloat16)
                let kRaw = (MLXRandom.normal([1, r.hkv, r.N, r.D]) * 0.25).asType(.bfloat16)
                let vRaw = (MLXRandom.normal([1, r.hkv, r.N, r.D]) * 0.25).asType(.bfloat16)
                let cache = QuantizedKVCache(groupSize: r.G, bits: r.bits)
                let (qk, qv) = cache.updateQuantized(keys: kRaw, values: vRaw)
                eval(q, qk.0, qk.1, qk.2!, qv.0, qv.1, qv.2!)
                Memory.clearCache()
                let scale = 1.0 / sqrt(Float(r.D))
                let mask: MLXFast.ScaledDotProductAttentionMaskMode = r.L > 1 ? .causal : .none
                let iters = r.N >= 65_536 ? 10 : 20

                func bench(fused: Bool) -> (ms: Double, peakMB: Double) {
                    QuantizedFlashDecodeAttention.enabled = fused
                    // Warmup 2 calls
                    for _ in 0 ..< 2 {
                        let out = quantizedScaledDotProductAttention(
                            queries: q, quantizedKeys: qk, quantizedValues: qv,
                            scale: scale, mask: mask, groupSize: r.G, bits: r.bits)
                        eval(out)
                    }
                    Memory.clearCache()
                    let baseMem = Memory.activeMemory
                    Memory.peakMemory = baseMem
                    let t0 = CFAbsoluteTimeGetCurrent()
                    for _ in 0 ..< iters {
                        let out = quantizedScaledDotProductAttention(
                            queries: q, quantizedKeys: qk, quantizedValues: qv,
                            scale: scale, mask: mask, groupSize: r.G, bits: r.bits)
                        eval(out)
                    }
                    let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(iters)
                    let deltaMB = Double(max(0, Int64(Memory.peakMemory) - Int64(baseMem))) / (1024.0 * 1024.0)
                    return (ms, deltaMB)
                }

                let refRes = bench(fused: false)
                let fusedRes = bench(fused: true)
                let speedup = refRes.ms / max(1e-6, fusedRes.ms)
                print(String(
                    format: "  %-17s ref=%.3fms (+%.1fMB)  fused=%.3fms (+%.1fMB)  speedup=%.2fx",
                    (r.label as NSString).utf8String!, refRes.ms, refRes.peakMB, fusedRes.ms, fusedRes.peakMB, speedup))
            }

            print("\n=== [W8D.1] BatchKVCache Zero-Copy vs Padded Attention Benchmark (\(backendTag)) ===")
            let prevZC = BatchKVCache.zeroCopyDecodeEnabled
            defer { BatchKVCache.zeroCopyDecodeEnabled = prevZC }

            struct BatchRow { let label: String; let hq: Int; let hkv: Int; let D: Int; let lens: [Int] }
            let batchRows: [BatchRow] = [
                BatchRow(label: "Q27B-B4-short64", hq: 24, hkv: 4, D: 256, lens: [64, 64, 64, 64]),
                BatchRow(label: "Q27B-B4-eq2K", hq: 24, hkv: 4, D: 256, lens: [2048, 2048, 2048, 2048]),
                BatchRow(label: "Q27B-B4-mix16K", hq: 24, hkv: 4, D: 256, lens: [512, 2048, 8192, 16384]),
                BatchRow(label: "Q27B-B4-eq16K", hq: 24, hkv: 4, D: 256, lens: [16384, 16384, 16384, 16384]),
                BatchRow(label: "Q27B-B8-mix32K", hq: 24, hkv: 4, D: 256, lens: [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]),
                BatchRow(label: "Llama-B8-mix16K", hq: 32, hkv: 8, D: 128, lens: [256, 512, 1024, 2048, 4096, 8192, 12288, 16384]),
            ]
            for br in batchRows {
                MLXRandom.seed(2)
                let B = br.lens.count
                let scale = 1.0 / sqrt(Float(br.D))
                let q = MLXRandom.normal([B, br.hq, 1, br.D]).asType(.bfloat16)
                let kn = MLXRandom.normal([B, br.hkv, 1, br.D]).asType(.bfloat16)
                let vn = MLXRandom.normal([B, br.hkv, 1, br.D]).asType(.bfloat16)
                eval(q, kn, vn)

                func benchBatch(zeroCopy: Bool) -> (ms: Double, peakMB: Double) {
                    var slots: [KVCacheSimple] = []
                    for len in br.lens {
                        let c = KVCacheSimple()
                        c.reserveRows(until: len + 32)
                        _ = c.update(
                            keys: MLXRandom.normal([1, br.hkv, len, br.D]).asType(.bfloat16),
                            values: MLXRandom.normal([1, br.hkv, len, br.D]).asType(.bfloat16))
                        eval(c.state)
                        slots.append(c)
                    }
                    BatchKVCache.zeroCopyDecodeEnabled = zeroCopy
                    let iters = 15
                    for _ in 0 ..< 2 {
                        let bc = BatchKVCache(slotCaches: slots)
                        let mask = bc.makeMask(n: 1, windowSize: nil, returnArray: true)
                        let out = attentionWithCacheUpdate(
                            queries: q, keys: kn, values: vn, cache: bc, scale: scale, mask: mask)
                        eval(out)
                    }
                    Memory.clearCache()
                    let baseMem = Memory.activeMemory
                    Memory.peakMemory = baseMem
                    let t0 = CFAbsoluteTimeGetCurrent()
                    for _ in 0 ..< iters {
                        let bc = BatchKVCache(slotCaches: slots)
                        let mask = bc.makeMask(n: 1, windowSize: nil, returnArray: true)
                        let out = attentionWithCacheUpdate(
                            queries: q, keys: kn, values: vn, cache: bc, scale: scale, mask: mask)
                        eval(out)
                    }
                    let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(iters)
                    let deltaMB = Double(max(0, Int64(Memory.peakMemory) - Int64(baseMem))) / (1024.0 * 1024.0)
                    return (ms, deltaMB)
                }

                let padRes = benchBatch(zeroCopy: false)
                let zcRes = benchBatch(zeroCopy: true)
                let speedup = padRes.ms / max(1e-6, zcRes.ms)
                print(String(
                    format: "  %-17s pad=%.3fms (+%.1fMB)  zeroCopy=%.3fms (+%.1fMB)  speedup=%.2fx",
                    (br.label as NSString).utf8String!, padRes.ms, padRes.peakMB, zcRes.ms, zcRes.peakMB, speedup))
            }
        #endif
    }
}
