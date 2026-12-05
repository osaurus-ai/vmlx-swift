// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Wave 10A Fused TQEncoder, BatchKVCache Direct TQ & DFlash2 Tree Direct TQ", .serialized)
struct Wave10AFusedTQEncoderAndBatchTreeTests {

    @Test("Fused Metal 3 TQEncoder matches reference MLX encoder across D, bits, sink/tail, dtype, and B")
    func testFusedMetalTQEncoderMatchesReference() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prev = TQEncoder.fusedMetalEnabled
                defer { TQEncoder.fusedMetalEnabled = prev }

                struct Case {
                    let B: Int
                    let H: Int
                    let T: Int
                    let D: Int
                    let kBits: Int
                    let vBits: Int
                    let sink: Int
                    let tail: Int
                    let dtype: DType
                }

                // Cover all word-aligned bits (1, 2, 4) and 3-bit cross-row packing (10 per uint32),
                // non-multiple-of-10 element counts, strided slices (sink+tail > 0), and all dtypes.
                let cases: [Case] = [
                    .init(B: 1, H: 4, T: 257, D: 256, kBits: 3, vBits: 3, sink: 4, tail: 32, dtype: .float16),
                    .init(B: 1, H: 2, T: 193, D: 128, kBits: 3, vBits: 3, sink: 4, tail: 16, dtype: .bfloat16),
                    .init(B: 2, H: 3, T: 131, D: 64, kBits: 4, vBits: 4, sink: 4, tail: 11, dtype: .float32),
                    .init(B: 1, H: 4, T: 97, D: 64, kBits: 2, vBits: 2, sink: 0, tail: 0, dtype: .float16),
                    .init(B: 1, H: 2, T: 145, D: 256, kBits: 4, vBits: 3, sink: 4, tail: 0, dtype: .float16),
                    .init(B: 1, H: 4, T: 129, D: 128, kBits: 2, vBits: 4, sink: 0, tail: 8, dtype: .float32),
                ]

                let callsBefore = TQEncoder.fusedEncodeCalls

                for (idx, c) in cases.enumerated() {
                    MLXRandom.seed(UInt64(10100 + idx))
                    let keys = (MLXRandom.normal([c.B, c.H, c.T, c.D]) * 0.5).asType(c.dtype)
                    let vals = (MLXRandom.normal([c.B, c.H, c.T, c.D]) * 0.5).asType(c.dtype)
                    let state = TQEncoder.EncoderState.shared(
                        dim: c.D, keyBits: c.kBits, valueBits: c.vBits, seed: 42 + idx)

                    TQEncoder.fusedMetalEnabled = true
                    let fusedK = TQEncoder.encodeKeys(keys, state: state, sinkTokens: c.sink, tailTokens: c.tail)
                    let fusedV = TQEncoder.encodeValues(vals, state: state, sinkTokens: c.sink, tailTokens: c.tail)

                    TQEncoder.fusedMetalEnabled = false
                    let refK = TQEncoder.encodeKeys(keys, state: state, sinkTokens: c.sink, tailTokens: c.tail)
                    let refV = TQEncoder.encodeValues(vals, state: state, sinkTokens: c.sink, tailTokens: c.tail)

                    eval(
                        fusedK.indicesPacked, fusedK.qjlPacked, fusedK.vectorNorms, fusedK.residualNorms,
                        fusedV.indicesPacked, fusedV.vectorNorms,
                        refK.indicesPacked, refK.qjlPacked, refK.vectorNorms, refK.residualNorms,
                        refV.indicesPacked, refV.vectorNorms)

                    // Exact shapes & metadata
                    #expect(fusedK.shape == refK.shape)
                    #expect(fusedK.indicesPacked.shape == refK.indicesPacked.shape)
                    #expect(fusedK.qjlPacked.shape == refK.qjlPacked.shape)
                    #expect(fusedK.vectorNorms.shape == refK.vectorNorms.shape)
                    #expect(fusedK.residualNorms.shape == refK.residualNorms.shape)
                    #expect(fusedV.shape == refV.shape)
                    #expect(fusedV.indicesPacked.shape == refV.indicesPacked.shape)
                    #expect(fusedV.vectorNorms.shape == refV.vectorNorms.shape)

                    // Norm accuracy
                    let kVNormDiff = max(abs(fusedK.vectorNorms.asType(.float32) - refK.vectorNorms.asType(.float32))).item(Float.self)
                    let kRNormDiff = max(abs(fusedK.residualNorms.asType(.float32) - refK.residualNorms.asType(.float32))).item(Float.self)
                    let vVNormDiff = max(abs(fusedV.vectorNorms.asType(.float32) - refV.vectorNorms.asType(.float32))).item(Float.self)
                    let normTol: Float = c.dtype == .bfloat16 ? 5e-2 : 1e-2
                    #expect(kVNormDiff <= normTol, "case \(idx) kVNormDiff=\(kVNormDiff)")
                    #expect(kRNormDiff <= normTol, "case \(idx) kRNormDiff=\(kRNormDiff)")
                    #expect(vVNormDiff <= normTol, "case \(idx) vVNormDiff=\(vVNormDiff)")

                    // Unpacked index agreement (for float32 input, norms & Hadamard are FP32-exact so indices
                    // match >= 99.99%; for bf16/fp16 input, fused FP32 norm avoids low-precision rounding drift).
                    let nElems = fusedK.shape.reduce(1, *)
                    let fKIdx = TQBitPack.unpackBits(fusedK.indicesPacked, bits: fusedK.indexBits, nElements: nElems)
                    let rKIdx = TQBitPack.unpackBits(refK.indicesPacked, bits: refK.indexBits, nElements: nElems)
                    let fVIdx = TQBitPack.unpackBits(fusedV.indicesPacked, bits: fusedV.indexBits, nElements: nElems)
                    let rVIdx = TQBitPack.unpackBits(refV.indicesPacked, bits: refV.indexBits, nElements: nElems)
                    let fQJL = TQBitPack.unpackSigns(fusedK.qjlPacked, nElements: nElems)
                    let rQJL = TQBitPack.unpackSigns(refK.qjlPacked, nElements: nElems)
                    let kIdxMatch = (fKIdx .== rKIdx).asType(.float32).mean().item(Float.self)
                    let vIdxMatch = (fVIdx .== rVIdx).asType(.float32).mean().item(Float.self)
                    let qjlMatch = (fQJL .== rQJL).asType(.float32).mean().item(Float.self)

                    let minIdxMatch: Float = c.dtype == .bfloat16 ? 0.995 : (c.dtype == .float32 ? 0.99999 : 0.999)
                    let minQJLMatch: Float = c.dtype == .bfloat16 ? 0.98 : (c.dtype == .float32 ? 0.999 : 0.99)
                    #expect(kIdxMatch >= minIdxMatch, "case \(idx) kIdxMatch=\(kIdxMatch)")
                    #expect(vIdxMatch >= minIdxMatch, "case \(idx) vIdxMatch=\(vIdxMatch)")
                    #expect(qjlMatch >= minQJLMatch, "case \(idx) qjlMatch=\(qjlMatch)")

                    // End-to-end decoded reconstruction cosine similarity vs reference.
                    // Note: fused Metal computes L2 norms in FP32 (more accurate than reference BF16/FP16
                    // sum-of-squares); float32 input verifies exact 1.00000 index parity.
                    let decFusedK = TQEncoder.decodeKeys(fusedK, state: state).asType(.float32)
                    let decRefK = TQEncoder.decodeKeys(refK, state: state).asType(.float32)
                    let decFusedV = TQEncoder.decodeValues(fusedV, state: state).asType(.float32)
                    let decRefV = TQEncoder.decodeValues(refV, state: state).asType(.float32)
                    let cosK = ((decFusedK * decRefK).sum() / (sqrt((decFusedK * decFusedK).sum()) * sqrt((decRefK * decRefK).sum()) + 1e-8)).item(Float.self)
                    let cosV = ((decFusedV * decRefV).sum() / (sqrt((decFusedV * decFusedV).sum()) * sqrt((decRefV * decRefV).sum()) + 1e-8)).item(Float.self)
                    let minCosK: Float = c.dtype == .bfloat16 ? 0.994 : (c.dtype == .float32 ? 0.9998 : 0.999)
                    let minCosV: Float = c.dtype == .bfloat16 ? 0.999 : (c.dtype == .float32 ? 0.99999 : 0.9995)
                    #expect(cosK >= minCosK, "case \(idx) cosK=\(cosK)")
                    #expect(cosV >= minCosV, "case \(idx) cosV=\(cosV)")
                }

                #expect(TQEncoder.fusedEncodeCalls - callsBefore == cases.count * 2)
            }
        #endif
    }

    @Test("BatchKVCache.attendZeroCopyDecode keeps B=4 TurboQuant slots directly compressed with zero FP16 unifiedKeys")
    func testBatchKVCacheZeroCopyDirectTurboQuant() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prevAttn = TurboQuantFlashAttention.enabled
                let prevEnc = TQEncoder.fusedMetalEnabled
                defer {
                    TurboQuantFlashAttention.enabled = prevAttn
                    TQEncoder.fusedMetalEnabled = prevEnc
                }
                TQEncoder.fusedMetalEnabled = true

                let B = 4, nQ = 16, nKV = 4, D = 128
                let scale = 1.0 / sqrt(Float(D))
                let slotLens = [240, 175, 310, 128]

                var directSlots = [TurboQuantKVCache]()
                var legacySlots = [TurboQuantKVCache]()

                for (i, len) in slotLens.enumerated() {
                    MLXRandom.seed(UInt64(10200 + i))
                    let k = (MLXRandom.normal([1, nKV, len, D]) * 0.4).asType(.float16)
                    let v = (MLXRandom.normal([1, nKV, len, D]) * 0.4).asType(.float16)
                    let s1 = KVCacheSimple()
                    _ = s1.update(keys: k, values: v)
                    let s2 = KVCacheSimple()
                    _ = s2.update(keys: k, values: v)

                    TurboQuantFlashAttention.enabled = true
                    let dSlot = TurboQuantKVCache.fromSimpleCache(
                        s1, keyBits: 3, valueBits: 3, sinkTokens: 4, residualTokens: 32)
                    #expect(dSlot.usesDirectCompressedStorage)
                    #expect(dSlot.unifiedKeys == nil)
                    directSlots.append(dSlot)

                    TurboQuantFlashAttention.enabled = false
                    let lSlot = TurboQuantKVCache.fromSimpleCache(
                        s2, keyBits: 3, valueBits: 3, sinkTokens: 4, residualTokens: 32)
                    #expect(!lSlot.usesDirectCompressedStorage)
                    #expect(lSlot.unifiedKeys != nil)
                    legacySlots.append(lSlot)
                }

                TurboQuantFlashAttention.enabled = true
                let directBatch = BatchKVCache(slotCaches: directSlots.map { $0 as KVCache })
                let legacyBatch = BatchKVCache(slotCaches: legacySlots.map { $0 as KVCache })
                #expect(directBatch.supportsZeroCopyDecode)

                let callsBefore = TurboQuantFlashAttention.servedCalls
                for step in 0 ..< 3 {
                    MLXRandom.seed(UInt64(10300 + step))
                    let q = (MLXRandom.normal([B, nQ, 1, D]) * 0.4).asType(.float16)
                    let nk = (MLXRandom.normal([B, nKV, 1, D]) * 0.4).asType(.float16)
                    let nv = (MLXRandom.normal([B, nKV, 1, D]) * 0.4).asType(.float16)

                    let got = directBatch.attendZeroCopyDecode(
                        queries: q, keys: nk, values: nv, scale: scale, windowSize: nil)
                    let want = legacyBatch.attendZeroCopyDecode(
                        queries: q, keys: nk, values: nv, scale: scale, windowSize: nil)
                    eval(got, want)

                    for s in directSlots {
                        #expect(s.usesDirectCompressedStorage)
                        #expect(s.unifiedKeys == nil && s.unifiedValues == nil)
                    }
                    #expect(got.shape == want.shape)
                    let maxDiff = max(abs(got.asType(.float32) - want.asType(.float32))).item(Float.self)
                    #expect(maxDiff <= 6e-3, "step=\(step) B=4 direct TQ maxDiff=\(maxDiff)")
                }
                #expect(TurboQuantFlashAttention.servedCalls - callsBefore == B * 3)
            }
        #endif
    }

    @Test("DFlash2 branching tree verify stays directly compressed on TurboQuantKVCache with exact mask parity")
    func testDFlash2TreeVerifyDirectTurboQuant() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prevAttn = TurboQuantFlashAttention.enabled
                let prevEnc = TQEncoder.fusedMetalEnabled
                defer {
                    TurboQuantFlashAttention.enabled = prevAttn
                    TQEncoder.fusedMetalEnabled = prevEnc
                }
                TQEncoder.fusedMetalEnabled = true

                // Non-linear branching tree of width 10:
                //   0 (root) -> 1 -> 2 -> 3
                //           \-> 4 -> 5
                //                \-> 6
                //           \-> 7 -> 8 -> 9
                let parents = [-1, 0, 1, 2, 0, 4, 4, 0, 7, 8]
                let tokens = Array(100 ..< (100 + parents.count))
                let plan = DFlash2TreePlan(tokens: tokens, parents: parents)
                let scope = DFlash2TreeScope(plan: plan)

                let nQ = 16, nKV = 4, D = 256, prefixLen = 220
                let scale = 1.0 / sqrt(Float(D))

                MLXRandom.seed(10400)
                let pk = (MLXRandom.normal([1, nKV, prefixLen, D]) * 0.4).asType(.float16)
                let pv = (MLXRandom.normal([1, nKV, prefixLen, D]) * 0.4).asType(.float16)
                let s1 = KVCacheSimple()
                _ = s1.update(keys: pk, values: pv)
                let s2 = KVCacheSimple()
                _ = s2.update(keys: pk, values: pv)

                TurboQuantFlashAttention.enabled = true
                let directTQ = TurboQuantKVCache.fromSimpleCache(
                    s1, keyBits: 3, valueBits: 3, sinkTokens: 4, residualTokens: 32)
                TurboQuantFlashAttention.enabled = false
                let legacyTQ = TurboQuantKVCache.fromSimpleCache(
                    s2, keyBits: 3, valueBits: 3, sinkTokens: 4, residualTokens: 32)

                TurboQuantFlashAttention.enabled = true

                // Seed 3 prior decode tokens in the exact float window so both pre-tree window
                // tokens [0..<3) AND branching tree tokens [3..<13) are exercised!
                let qSeed = (MLXRandom.normal([1, nQ, 3, D]) * 0.4).asType(.float16)
                let kSeed = (MLXRandom.normal([1, nKV, 3, D]) * 0.4).asType(.float16)
                let vSeed = (MLXRandom.normal([1, nKV, 3, D]) * 0.4).asType(.float16)
                let sOut1 = attentionWithCacheUpdate(
                    queries: qSeed, keys: kSeed, values: vSeed, cache: directTQ, scale: scale, mask: .causal)
                let sOut2 = attentionWithCacheUpdate(
                    queries: qSeed, keys: kSeed, values: vSeed, cache: legacyTQ, scale: scale, mask: .causal)
                eval(sOut1, sOut2)

                let L = parents.count
                let qTree = (MLXRandom.normal([1, nQ, L, D]) * 0.4).asType(.float16)
                let kTree = (MLXRandom.normal([1, nKV, L, D]) * 0.4).asType(.float16)
                let vTree = (MLXRandom.normal([1, nKV, L, D]) * 0.4).asType(.float16)

                let callsBefore = TurboQuantFlashAttention.servedCalls
                let (got, want): (MLXArray, MLXArray) = DFlash2TreeScope.$current.withValue(scope) {
                    let mask = scope.attentionMask(prefix: directTQ.offset, dtype: .float16)
                    #expect(directTQ.canAttendDirectly(
                        queries: qTree, keys: kTree, values: vTree, mask: .array(mask)))
                    let g = attentionWithCacheUpdate(
                        queries: qTree, keys: kTree, values: vTree,
                        cache: directTQ, scale: scale, mask: .array(mask))
                    let w = attentionWithCacheUpdate(
                        queries: qTree, keys: kTree, values: vTree,
                        cache: legacyTQ, scale: scale, mask: .array(mask))
                    return (g, w)
                }
                eval(got, want)

                #expect(TurboQuantFlashAttention.servedCalls - callsBefore == 1)
                #expect(directTQ.usesDirectCompressedStorage)
                #expect(directTQ.unifiedKeys == nil && directTQ.unifiedValues == nil)
                #expect(directTQ.offset == prefixLen + 3 + L)
                let maxDiff = max(abs(got.asType(.float32) - want.asType(.float32))).item(Float.self)
                #expect(maxDiff <= 6e-3, "DFlash2 tree direct TQ maxDiff=\(maxDiff)")
            }
        #endif
    }

    @Test("Benchmark: Fused Metal 3 TQEncoder vs Reference MLX Encoder at 10.4K & 64K (Qwen3.8-27B D=256 tq33)")
    func testBenchmarkFusedTQEncoderSpeedup() throws {
        #if canImport(Metal)
            guard ProcessInfo.processInfo.environment["VMLX_BENCH_WAVE10A_TQ_ENC"] == "1" else {
                return
            }
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prev = TQEncoder.fusedMetalEnabled
                defer { TQEncoder.fusedMetalEnabled = prev }

                let H = 4, D = 256
                let state = TQEncoder.EncoderState.shared(dim: D, keyBits: 3, valueBits: 3, seed: 42)
                for T in [10_400, 65_536] {
                    MLXRandom.seed(10500)
                    let k = (MLXRandom.normal([1, H, T, D]) * 0.4).asType(.float16)
                    let v = (MLXRandom.normal([1, H, T, D]) * 0.4).asType(.float16)
                    eval(k, v)

                    // Warmup
                    TQEncoder.fusedMetalEnabled = true
                    let wk = TQEncoder.encodeKeys(k, state: state, sinkTokens: 4, tailTokens: 64)
                    let wv = TQEncoder.encodeValues(v, state: state, sinkTokens: 4, tailTokens: 64)
                    eval(wk.indicesPacked, wk.qjlPacked, wk.vectorNorms, wk.residualNorms, wv.indicesPacked, wv.vectorNorms)

                    TQEncoder.fusedMetalEnabled = false
                    let rwk = TQEncoder.encodeKeys(k, state: state, sinkTokens: 4, tailTokens: 64)
                    let rwv = TQEncoder.encodeValues(v, state: state, sinkTokens: 4, tailTokens: 64)
                    eval(rwk.indicesPacked, rwk.qjlPacked, rwk.vectorNorms, rwk.residualNorms, rwv.indicesPacked, rwv.vectorNorms)

                    let iters = T >= 65_536 ? 2 : 4

                    TQEncoder.fusedMetalEnabled = true
                    let t0 = CFAbsoluteTimeGetCurrent()
                    for _ in 0 ..< iters {
                        let ek = TQEncoder.encodeKeys(k, state: state, sinkTokens: 4, tailTokens: 64)
                        let ev = TQEncoder.encodeValues(v, state: state, sinkTokens: 4, tailTokens: 64)
                        eval(ek.indicesPacked, ek.qjlPacked, ek.vectorNorms, ek.residualNorms, ev.indicesPacked, ev.vectorNorms)
                    }
                    let fusedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(iters)

                    TQEncoder.fusedMetalEnabled = false
                    let t1 = CFAbsoluteTimeGetCurrent()
                    for _ in 0 ..< iters {
                        let ek = TQEncoder.encodeKeys(k, state: state, sinkTokens: 4, tailTokens: 64)
                        let ev = TQEncoder.encodeValues(v, state: state, sinkTokens: 4, tailTokens: 64)
                        eval(ek.indicesPacked, ek.qjlPacked, ek.vectorNorms, ek.residualNorms, ev.indicesPacked, ev.vectorNorms)
                    }
                    let refMs = (CFAbsoluteTimeGetCurrent() - t1) * 1000.0 / Double(iters)

                    let speedup = refMs / max(fusedMs, 1e-6)
                    print(String(
                        format: "[WAVE10A_TQ_ENC] T=%d (1 layer H=%d D=%d tq33): fused=%.2f ms (16L=%.1f ms) vs ref=%.2f ms (16L=%.1f ms) -> %.2fx faster",
                        T, H, D, fusedMs, fusedMs * 16.0, refMs, refMs * 16.0, speedup))
                    #expect(fusedMs < refMs, "T=\(T) expected fused (\(fusedMs)ms) < ref (\(refMs)ms)")
                }
            }
        #endif
    }
}
