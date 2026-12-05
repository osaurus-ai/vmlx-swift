// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("Wave 9B: DFlash2 Ring Attention, JANGT M16 & Persistent BatchArraysCache", .serialized)
struct Wave9BJANGTDFlash2RingAndSSMPoolTests {

    @Test("JANGTFastDecode.downCombinedInlinePSG selects valid simdgroup divisor for all route counts")
    func downCombinedInlinePSGDivisors() {
        for (slots, expectedPSG) in [(1, 1), (2, 2), (3, 3), (4, 4), (6, 3), (8, 4), (12, 4), (16, 4)] {
            let psg = JANGTFastDecode.downCombinedInlinePSG(slots: slots)
            #expect(psg == expectedPSG, "slots=\(slots)")
            #expect(slots.isMultiple(of: psg))
        }
    }

    @Test("BatchArraysCache persistent syncStepOffsets matches per-step splitBack + merge")
    func batchArraysCachePersistentOffsetParity() {
        let slotA0 = MambaCache(slots: 3, persistentSlotCount: 3)
        let slotB0 = MambaCache(slots: 3, persistentSlotCount: 3)
        let slotA1 = MambaCache(slots: 3, persistentSlotCount: 3)
        let slotB1 = MambaCache(slots: 3, persistentSlotCount: 3)

        slotA0.offset = 10
        slotB0.offset = 25
        slotA1.offset = 10
        slotB1.offset = 25

        let convA = MLXArray([Float(1), 2, 3, 4]).reshaped(1, 2, 2)
        let convB = MLXArray([Float(5), 6, 7, 8]).reshaped(1, 2, 2)
        let stA = MLXArray([Float(0.5), 1.5]).reshaped(1, 1, 2)
        let stB = MLXArray([Float(2.5), 3.5]).reshaped(1, 1, 2)
        let pleA: [Int32] = [11, 12, 13]
        let pleB: [Int32] = [21, 22, 23]

        slotA0[0] = convA; slotA0[1] = stA; slotA0.setPLEHistory(MLXArray(pleA).reshaped(1, 3), hostValues: pleA)
        slotB0[0] = convB; slotB0[1] = stB; slotB0.setPLEHistory(MLXArray(pleB).reshaped(1, 3), hostValues: pleB)
        slotA1[0] = convA; slotA1[1] = stA; slotA1.setPLEHistory(MLXArray(pleA).reshaped(1, 3), hostValues: pleA)
        slotB1[0] = convB; slotB1[1] = stB; slotB1.setPLEHistory(MLXArray(pleB).reshaped(1, 3), hostValues: pleB)

        // Persistent wrapper across 4 steps
        let persistent = BatchArraysCache(slotCaches: [slotA0, slotB0])
        for step in 1 ... 4 {
            persistent[0] = persistent[0]! + Float(step)
            persistent[1] = persistent[1]! * Float(1.5)
            let newPLE: [Int32] = [Int32(10 + step), Int32(11 + step), Int32(12 + step),
                                   Int32(20 + step), Int32(21 + step), Int32(22 + step)]
            persistent.setPLEHistory(MLXArray(newPLE).reshaped(2, 3), hostValues: newPLE)
            persistent.offset += 1
            persistent.syncStepOffsets()

            // Reference per-step rebuild + splitBack
            let ref = BatchArraysCache(slotCaches: [slotA1, slotB1])
            ref[0] = ref[0]! + Float(step)
            ref[1] = ref[1]! * Float(1.5)
            ref.setPLEHistory(MLXArray(newPLE).reshaped(2, 3), hostValues: newPLE)
            ref.offset += 1
            ref.splitBack()

            // Verify offsetArray matches step-by-step
            let pOff = persistent.offsetArray.asArray(Int32.self)
            let rOff = ref.offsetArray.asArray(Int32.self)
            #expect(pOff == rOff)
            #expect(persistent.offset == ref.offset)
        }

        // Flush persistent back to slots and compare exact final state
        persistent.splitBack()
        #expect(slotA0.offset == slotA1.offset && slotA0.offset == 14)
        #expect(slotB0.offset == slotB1.offset && slotB0.offset == 29)
        #expect(slotA0.pleHostHistory == slotA1.pleHostHistory)
        #expect(slotB0.pleHostHistory == slotB1.pleHostHistory)
        MLX.eval(slotA0[0]!, slotA1[0]!, slotB0[1]!, slotB1[1]!)
        #expect(abs(slotA0[0]! - slotA1[0]!).max().item(Float.self) == 0)
        #expect(abs(slotB0[1]! - slotB1[1]!).max().item(Float.self) == 0)
    }

    #if canImport(Metal)
    private func verifyRingAttentionCase(
        seed: UInt64,
        maxSize: Int,
        keep: Int,
        prefillLen: Int,
        singleSteps: Int,
        hq: Int,
        hkv: Int,
        l: Int,
        headDim: Int,
        dtype: DType,
        isCausal: Bool,
        slidingWindow: Int?
    ) {
        MLXRandom.seed(seed)
        let cache = RotatingKVCache(maxSize: maxSize, keep: keep, step: 64)
        if prefillLen > 0 {
            let k0 = MLXRandom.normal([1, hkv, prefillLen, headDim]).asType(dtype)
            let v0 = MLXRandom.normal([1, hkv, prefillLen, headDim]).asType(dtype)
            _ = cache.update(keys: k0, values: v0)
        }
        for _ in 0 ..< singleSteps {
            let ks = MLXRandom.normal([1, hkv, 1, headDim]).asType(dtype)
            let vs = MLXRandom.normal([1, hkv, 1, headDim]).asType(dtype)
            _ = cache.update(keys: ks, values: vs)
        }

        let q = MLXRandom.normal([1, hq, l, headDim]).asType(dtype)
        let propK = MLXRandom.normal([1, hkv, l, headDim]).asType(dtype)
        let propV = MLXRandom.normal([1, hkv, l, headDim]).asType(dtype)
        let scale = Float(1.0 / sqrt(Double(headDim)))

        guard let view = cache.rawRingView() else {
            Issue.record("expected non-nil rawRingView for seed=\(seed)")
            return
        }
        guard let fast = DFlash2Kernels.ringBlockAttention(
            queries: q,
            contextKeys: view.keys,
            contextValues: view.values,
            proposalKeys: propK,
            proposalValues: propV,
            keepCount: view.keepCount,
            ringStart: view.ringStart,
            ringCapacity: view.ringCapacity,
            contextLength: view.contextLength,
            scale: scale,
            isCausal: isCausal,
            slidingWindow: slidingWindow
        ) else {
            Issue.record("expected ringBlockAttention GPU dispatch for seed=\(seed)")
            return
        }

        let ordered = cache.temporallyOrderedKV()!
        let ctxLen = ordered.keys.dim(2)
        #expect(ctxLen == view.contextLength)
        let allK = concatenated([ordered.keys, propK], axis: 2)
        let allV = concatenated([ordered.values, propV], axis: 2)
        let mask = DFlash2Attention.mask(
            queryLength: l, contextLength: ctxLen, isCausal: isCausal, slidingWindow: slidingWindow)
        let ref = MLXFast.scaledDotProductAttention(
            queries: q, keys: allK, values: allV, scale: scale, mask: mask)

        MLX.eval(fast, ref)
        let maxDiff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        // On M5 NAX, MLX's reference FP32 SDPA truncates matmul inputs to TF32 (~1.5e-3),
        // whereas our kernel accumulates in full IEEE-754 FP32 (~3e-8 vs CPU FP64).
        let tol: Float = dtype == .float32 ? 5e-3 : (dtype == .float16 ? 1e-2 : 3e-2)
        #expect(
            maxDiff < tol,
            "seed=\(seed) maxSize=\(maxSize) keep=\(keep) ctx=\(ctxLen) D=\(headDim) causal=\(isCausal) win=\(String(describing: slidingWindow)) maxDiff=\(maxDiff)")
        if dtype == .float32 {
            // Also assert exact IEEE-754 FP32 accuracy (< 1e-5) against CPU FP64 ground truth on a probe row.
            let probeH = hq - 1
            let probeQ = Swift.min(5, l - 1)
            let probeKV = probeH / (hq / hkv)
            let qv = q[0, probeH, probeQ, 0...].asArray(Float.self)
            let kv = allK[0, probeKV, 0..., 0...].asArray(Float.self)
            let vv = allV[0, probeKV, 0..., 0...].asArray(Float.self)
            let totalK = ctxLen + l
            let minJ = slidingWindow.map { Swift.max(0, ctxLen + probeQ - $0 + 1) } ?? 0
            var sc = [Double](repeating: -Double.infinity, count: totalK)
            for j in 0 ..< totalK {
                let ok = (j < ctxLen) ? (j >= minJ) : (!isCausal || (j - ctxLen) <= probeQ)
                if !ok { continue }
                var dot = 0.0
                for dd in 0 ..< headDim { dot += Double(qv[dd]) * Double(kv[j * headDim + dd]) }
                sc[j] = dot * Double(scale)
            }
            let mx = sc.max() ?? 0.0
            let ws = sc.map { $0.isFinite ? Foundation.exp($0 - mx) : 0.0 }
            let sumW = ws.reduce(0.0, +)
            let fastRow = fast[0, probeH, probeQ, 0...].asArray(Float.self)
            var fp64MaxErr = 0.0
            for dd in 0 ..< headDim {
                var acc = 0.0
                for j in 0 ..< totalK { acc += (ws[j] / sumW) * Double(vv[j * headDim + dd]) }
                fp64MaxErr = Swift.max(fp64MaxErr, abs(Double(fastRow[dd]) - acc))
            }
            #expect(fp64MaxErr < 1e-5, "seed=\(seed) FP64 exactness err=\(fp64MaxErr)")
        }
    }

    @Test("DFlash2Kernels.ringBlockAttention matches reference SDPA across single-pass, wrapped ring, keep>0, and Split-KV")
    func dflash2RingBlockAttentionParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }

        // 1. Unwrapped small cache (single-pass, bidirectional)
        verifyRingAttentionCase(
            seed: 9101, maxSize: 128, keep: 0, prefillLen: 30, singleSteps: 7,
            hq: 16, hkv: 2, l: 16, headDim: 128, dtype: .bfloat16,
            isCausal: false, slidingWindow: 128)

        // 2. Wrapped ring, keep=0, causal + sliding (single-pass)
        verifyRingAttentionCase(
            seed: 9102, maxSize: 64, keep: 0, prefillLen: 50, singleSteps: 35,
            hq: 16, hkv: 2, l: 8, headDim: 128, dtype: .bfloat16,
            isCausal: true, slidingWindow: 64)

        // 3. Wrapped ring, keep=4, bidirectional + sliding (single-pass)
        verifyRingAttentionCase(
            seed: 9103, maxSize: 64, keep: 4, prefillLen: 50, singleSteps: 35,
            hq: 8, hkv: 2, l: 12, headDim: 64, dtype: .float16,
            isCausal: false, slidingWindow: 48)

        // 4. Long wrapped ring triggering 2-stage Split-KV (ctxLen=512, keep=0, Qwen4 DFlash2 shape)
        verifyRingAttentionCase(
            seed: 9104, maxSize: 512, keep: 0, prefillLen: 480, singleSteps: 120,
            hq: 16, hkv: 2, l: 16, headDim: 128, dtype: .bfloat16,
            isCausal: false, slidingWindow: 512)

        // 5. Long wrapped ring triggering 2-stage Split-KV with keep=4 and tighter sliding window + causal
        verifyRingAttentionCase(
            seed: 9105, maxSize: 512, keep: 4, prefillLen: 490, singleSteps: 95,
            hq: 16, hkv: 2, l: 16, headDim: 128, dtype: .float32,
            isCausal: true, slidingWindow: 300)

        // 6. HeadDim=256 Split-KV (TILE_K=8, FP16)
        verifyRingAttentionCase(
            seed: 9106, maxSize: 384, keep: 0, prefillLen: 350, singleSteps: 70,
            hq: 8, hkv: 2, l: 8, headDim: 256, dtype: .float16,
            isCausal: false, slidingWindow: 384)
    }

    @Test("DFlash2Kernels.ringBlockAttention matches reference SDPA for contiguous KVCacheSimple")
    func dflash2ContiguousSplitKVParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(9107)
        let cache = KVCacheSimple()
        let k0 = MLXRandom.normal([1, 4, 410, 128]).asType(.bfloat16)
        let v0 = MLXRandom.normal([1, 4, 410, 128]).asType(.bfloat16)
        let (keys, values) = cache.update(keys: k0, values: v0)
        let q = MLXRandom.normal([1, 32, 16, 128]).asType(.bfloat16)
        let propK = MLXRandom.normal([1, 4, 16, 128]).asType(.bfloat16)
        let propV = MLXRandom.normal([1, 4, 16, 128]).asType(.bfloat16)
        let scale = Float(1.0 / sqrt(128.0))

        let fast = DFlash2Kernels.ringBlockAttention(
            queries: q, contextKeys: keys, contextValues: values,
            proposalKeys: propK, proposalValues: propV,
            keepCount: 0, ringStart: 0, ringCapacity: keys.dim(2), contextLength: keys.dim(2),
            scale: scale, isCausal: false, slidingWindow: nil)!
        let allK = concatenated([keys, propK], axis: 2)
        let allV = concatenated([values, propV], axis: 2)
        let ref = MLXFast.scaledDotProductAttention(
            queries: q, keys: allK, values: allV, scale: scale, mask: .none)
        MLX.eval(fast, ref)
        let maxDiff = abs(fast.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(maxDiff < 0.03, "contiguous Split-KV maxDiff=\(maxDiff)")
    }
    #endif
}
