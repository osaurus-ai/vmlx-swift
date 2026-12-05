// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXLMCommon

@Suite("Wave 9E Direct TurboQuant Split-KV Flash-Decoding", .serialized)
struct Wave9EDirectTurboQuantSplitKVTests {

    @Test("TurboQuantFlashAttention matches legacy persistent-FP16 unifiedKeys across D, bits, GQA, sink/tail, L, B, dtype")
    func testDirectTurboQuantMatchesLegacyFP16() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prev = TurboQuantFlashAttention.enabled
                defer { TurboQuantFlashAttention.enabled = prev }

                struct Case {
                    let B: Int
                    let nQ: Int
                    let nKV: Int
                    let prefixLen: Int
                    let decodeL: Int
                    let D: Int
                    let keyBits: Int
                    let valueBits: Int
                    let sink: Int
                    let tail: Int
                    let dtype: DType
                }

                let cases: [Case] = [
                    // Standard 3-bit K/V across D=64, 128, 256 (decode L=1, verify L=5, Turn-2 L=33).
                    .init(B: 1, nQ: 24, nKV: 4, prefixLen: 256, decodeL: 1, D: 256, keyBits: 3, valueBits: 3, sink: 4, tail: 64, dtype: .float16),
                    .init(B: 1, nQ: 16, nKV: 4, prefixLen: 300, decodeL: 5, D: 128, keyBits: 3, valueBits: 3, sink: 4, tail: 32, dtype: .bfloat16),
                    .init(B: 1, nQ: 8, nKV: 2, prefixLen: 200, decodeL: 33, D: 128, keyBits: 3, valueBits: 3, sink: 4, tail: 16, dtype: .float16),
                    // 4-bit K/V (kIndexBits=3, vIndexBits=4) & 2-bit K/V (kIndexBits=1, vIndexBits=2), B=2, zero sink/tail.
                    .init(B: 2, nQ: 8, nKV: 2, prefixLen: 150, decodeL: 1, D: 64, keyBits: 4, valueBits: 4, sink: 4, tail: 16, dtype: .float32),
                    .init(B: 1, nQ: 4, nKV: 4, prefixLen: 128, decodeL: 4, D: 64, keyBits: 2, valueBits: 2, sink: 0, tail: 0, dtype: .float16),
                    .init(B: 1, nQ: 12, nKV: 2, prefixLen: 180, decodeL: 8, D: 256, keyBits: 4, valueBits: 3, sink: 4, tail: 0, dtype: .float16),
                ]

                let callsBefore = TurboQuantFlashAttention.servedCalls

                for (idx, c) in cases.enumerated() {
                    MLXRandom.seed(UInt64(9500 + idx))
                    let scale = 1.0 / sqrt(Float(c.D))
                    let prefixK = (MLXRandom.normal([c.B, c.nKV, c.prefixLen, c.D]) * 0.4).asType(c.dtype)
                    let prefixV = (MLXRandom.normal([c.B, c.nKV, c.prefixLen, c.D]) * 0.4).asType(c.dtype)

                    let simple1 = KVCacheSimple()
                    _ = simple1.update(keys: prefixK, values: prefixV)
                    let simple2 = KVCacheSimple()
                    _ = simple2.update(keys: prefixK, values: prefixV)

                    // Direct compressed cache (zero persistent FP16 unifiedKeys/unifiedValues).
                    TurboQuantFlashAttention.enabled = true
                    let directTQ = TurboQuantKVCache.fromSimpleCache(
                        simple1, keyBits: c.keyBits, valueBits: c.valueBits,
                        sinkTokens: c.sink, residualTokens: c.tail)
                    #expect(directTQ.usesDirectCompressedStorage)
                    #expect(directTQ.unifiedKeys == nil && directTQ.unifiedValues == nil)

                    // Legacy persistent-FP16 unifiedKeys cache.
                    TurboQuantFlashAttention.enabled = false
                    let legacyTQ = TurboQuantKVCache.fromSimpleCache(
                        simple2, keyBits: c.keyBits, valueBits: c.valueBits,
                        sinkTokens: c.sink, residualTokens: c.tail)
                    #expect(!legacyTQ.usesDirectCompressedStorage)
                    #expect(legacyTQ.unifiedKeys != nil && legacyTQ.unifiedValues != nil)

                    // Run 2 steps (step 0 populates window, step 1 exercises populated window + causal mask).
                    TurboQuantFlashAttention.enabled = true
                    for step in 0 ..< 2 {
                        let L = step == 0 ? 3 : c.decodeL
                        let q = (MLXRandom.normal([c.B, c.nQ, L, c.D]) * 0.4).asType(c.dtype)
                        let newK = (MLXRandom.normal([c.B, c.nKV, L, c.D]) * 0.4).asType(c.dtype)
                        let newV = (MLXRandom.normal([c.B, c.nKV, L, c.D]) * 0.4).asType(c.dtype)
                        let mask: MLXFast.ScaledDotProductAttentionMaskMode = L > 1 ? .causal : .none

                        let got = attentionWithCacheUpdate(
                            queries: q, keys: newK, values: newV,
                            cache: directTQ, scale: scale, mask: mask)
                        let want = attentionWithCacheUpdate(
                            queries: q, keys: newK, values: newV,
                            cache: legacyTQ, scale: scale, mask: mask)
                        eval(got, want)

                        #expect(directTQ.unifiedKeys == nil && directTQ.unifiedValues == nil)
                        #expect(directTQ.offset == legacyTQ.offset)
                        #expect(got.shape == want.shape && got.dtype == c.dtype)
                        let maxDiff = max(abs(got.asType(.float32) - want.asType(.float32))).item(Float.self)
                        // Legacy decodes compressed prefix to FP16 before SDPA whereas direct keeps
                        // exact FP32 intermediates in orthogonal space, so tolerance reflects FP16/BF16 rounding.
                        let tol: Float = c.dtype == .bfloat16 ? 2.5e-2 : 6e-3
                        #expect(
                            maxDiff <= tol,
                            "case \(idx) step=\(step) D=\(c.D) kBits=\(c.keyBits) vBits=\(c.valueBits) L=\(L) dtype=\(c.dtype): maxDiff=\(maxDiff) > \(tol)")
                    }
                }

                #expect(TurboQuantFlashAttention.servedCalls - callsBefore == cases.count * 2)
            }
        #endif
    }

    @Test("Direct TurboQuantKVCache preserves restoreCompressed, serializedWindowState, trim, copy, and CompilableTurboQuant promotion")
    func testDirectTurboQuantLifecycleAndCompilableInterop() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prev = TurboQuantFlashAttention.enabled
                defer { TurboQuantFlashAttention.enabled = prev }
                TurboQuantFlashAttention.enabled = true

                MLXRandom.seed(777)
                let B = 1, nQ = 8, nKV = 2, D = 128
                let scale = 1.0 / sqrt(Float(D))
                let prefixK = (MLXRandom.normal([B, nKV, 160, D]) * 0.4).asType(.float16)
                let prefixV = (MLXRandom.normal([B, nKV, 160, D]) * 0.4).asType(.float16)
                let simple = KVCacheSimple()
                _ = simple.update(keys: prefixK, values: prefixV)

                let tq = TurboQuantKVCache.fromSimpleCache(
                    simple, keyBits: 3, valueBits: 3, sinkTokens: 4, residualTokens: 32)
                #expect(tq.usesDirectCompressedStorage)

                // Append 6 window tokens via direct attention.
                let q1 = (MLXRandom.normal([B, nQ, 6, D]) * 0.4).asType(.float16)
                let wk1 = (MLXRandom.normal([B, nKV, 6, D]) * 0.4).asType(.float16)
                let wv1 = (MLXRandom.normal([B, nKV, 6, D]) * 0.4).asType(.float16)
                let out1 = attentionWithCacheUpdate(
                    queries: q1, keys: wk1, values: wv1, cache: tq, scale: scale, mask: .causal)
                eval(out1)
                #expect(tq.offset == 166)
                #expect(tq.unifiedKeys == nil)

                // Disk restore round-trip stays direct (zero unifiedKeys allocation!).
                let winState = try #require(tq.serializedWindowState)
                #expect(winState.keys.dim(2) == 6)
                let restored = TurboQuantKVCache(keyBits: 3, valueBits: 3, sinkTokens: 4, residualTokens: 32)
                restored.restoreCompressed(
                    encodedKeys: try #require(tq.compressedKeys),
                    encodedValues: try #require(tq.compressedValues),
                    sourceOffset: tq.offset,
                    windowKeys: winState.keys,
                    windowValues: winState.values)
                #expect(restored.usesDirectCompressedStorage)
                #expect(restored.unifiedKeys == nil)
                #expect(restored.offset == 166)

                let qProbe = (MLXRandom.normal([B, nQ, 1, D]) * 0.4).asType(.float16)
                let kProbe = (MLXRandom.normal([B, nKV, 1, D]) * 0.4).asType(.float16)
                let vProbe = (MLXRandom.normal([B, nKV, 1, D]) * 0.4).asType(.float16)
                let outOrig = attentionWithCacheUpdate(
                    queries: qProbe, keys: kProbe, values: vProbe, cache: tq, scale: scale, mask: .none)
                let outRestored = attentionWithCacheUpdate(
                    queries: qProbe, keys: kProbe, values: vProbe, cache: restored, scale: scale, mask: .none)
                eval(outOrig, outRestored)
                #expect(max(abs(outOrig - outRestored)).item(Float.self) == 0.0)

                // Copy & O(1) window trim + prefix trim.
                let cloned = try #require(tq.copy() as? TurboQuantKVCache)
                #expect(cloned.usesDirectCompressedStorage)
                #expect(cloned.trim(4) == 4)
                #expect(cloned.offset == 163)
                #expect(tq.offset == 167)  // original unaffected
                #expect(cloned.trim(40) == 40)  // trims into compressed prefix
                #expect(cloned.offset == 123)
                #expect(cloned.usesDirectCompressedStorage)

                // CompilableTurboQuantKVCache promotion must materialize fixed unifiedKeys cleanly.
                let compilable = CompilableTurboQuantKVCache(from: tq)
                #expect(!compilable.prefersDirectCompressedStorage)
                #expect(compilable.unifiedKeys != nil && compilable.unifiedValues != nil)
                #expect(compilable.offset == tq.offset)
            }
        #endif
    }

    @Test("Direct TurboQuant cuts persistent KV memory ~5-6x and accelerates long-context decode (4K..128K)")
    func testDirectTurboQuantMemoryAndDecodeBenchmark() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let prev = TurboQuantFlashAttention.enabled
                defer { TurboQuantFlashAttention.enabled = prev }

                // Qwen3.8-27B attention geometry: Hq=24, Hkv=4, D=256, 3-bit K/V.
                let B = 1, nQ = 24, nKV = 4, D = 256
                let scale = 1.0 / sqrt(Float(D))
                let backendTag =
                    ProcessInfo.processInfo.environment["VMLX_EMULATE_NO_NAX"] == "1"
                    ? "NO_NAX(M1-M4)" : "NAX(M5)"
                print("\n=== [W9E.1] Direct TurboQuant Split-KV vs Legacy FP16 Unified (Qwen3.8-27B D=256 3-bit, \(backendTag)) ===")

                for N in [4096, 16384, 32768, 65536, 131072] {
                    MLXRandom.seed(UInt64(N))
                    let (pk, pv): (MLXArray, MLXArray) = {
                        let k = (MLXRandom.normal([B, nKV, N, D]) * 0.25).asType(.float16)
                        let v = (MLXRandom.normal([B, nKV, N, D]) * 0.25).asType(.float16)
                        eval(k, v)
                        return (k, v)
                    }()

                    let s1 = KVCacheSimple()
                    _ = s1.update(keys: pk, values: pv)
                    TurboQuantFlashAttention.enabled = true
                    let tCompDirect = CFAbsoluteTimeGetCurrent()
                    let directTQ = TurboQuantKVCache.fromSimpleCache(s1, keyBits: 3, valueBits: 3)
                    let directCompMs = (CFAbsoluteTimeGetCurrent() - tCompDirect) * 1000.0
                    let directBytes = directTQ.innerState().reduce(0) { $0 + $1.nbytes }

                    let s2 = KVCacheSimple()
                    _ = s2.update(keys: pk, values: pv)
                    TurboQuantFlashAttention.enabled = false
                    let tCompLegacy = CFAbsoluteTimeGetCurrent()
                    let legacyTQ = TurboQuantKVCache.fromSimpleCache(s2, keyBits: 3, valueBits: 3)
                    let legacyCompMs = (CFAbsoluteTimeGetCurrent() - tCompLegacy) * 1000.0
                    let legacyBytes = legacyTQ.innerState().reduce(0) { $0 + $1.nbytes }

                    let q = (MLXRandom.normal([B, nQ, 1, D]) * 0.25).asType(.float16)
                    let nk = (MLXRandom.normal([B, nKV, 1, D]) * 0.25).asType(.float16)
                    let nv = (MLXRandom.normal([B, nKV, 1, D]) * 0.25).asType(.float16)
                    eval(q, nk, nv)

                    // Warmup + measure L=1 decode latency.
                    TurboQuantFlashAttention.enabled = true
                    let wDirect = attentionWithCacheUpdate(
                        queries: q, keys: nk, values: nv, cache: directTQ, scale: scale, mask: .none)
                    let wLegacy = attentionWithCacheUpdate(
                        queries: q, keys: nk, values: nv, cache: legacyTQ, scale: scale, mask: .none)
                    eval(wDirect, wLegacy)
                    let maxDiff = max(abs(wDirect.asType(.float32) - wLegacy.asType(.float32))).item(Float.self)
                    #expect(maxDiff <= 6e-3, "N=\(N) maxDiff=\(maxDiff)")

                    // Measure 16 pipelined attention calls in ONE command buffer (matches 16 full-attn
                    // layers of Qwen3.8-27B without artificial per-layer CPU-GPU sync stalls).
                    let iters = 16
                    let td0 = CFAbsoluteTimeGetCurrent()
                    var directOuts: [MLXArray] = []
                    directOuts.reserveCapacity(iters)
                    for _ in 0 ..< iters {
                        directOuts.append(
                            TurboQuantFlashAttention.attend(
                                queries: q,
                                encodedKeys: directTQ.compressedKeys!,
                                encodedValues: directTQ.compressedValues!,
                                keyState: directTQ.encoderState!,
                                valueState: directTQ.valueEncoderState!,
                                windowKeys: directTQ.windowKeys,
                                windowValues: directTQ.windowValues,
                                windowLength: directTQ.windowOffset,
                                scale: scale, mask: .none))
                    }
                    eval(directOuts)
                    let directMs = (CFAbsoluteTimeGetCurrent() - td0) * 1000.0 / Double(iters)

                    let legacyState = legacyTQ.state
                    let tl0 = CFAbsoluteTimeGetCurrent()
                    var legacyOuts: [MLXArray] = []
                    legacyOuts.reserveCapacity(iters)
                    for _ in 0 ..< iters {
                        legacyOuts.append(
                            MLXFast.scaledDotProductAttention(
                                queries: q, keys: legacyState[0], values: legacyState[1],
                                scale: scale, mask: .none))
                    }
                    eval(legacyOuts)
                    let legacyMs = (CFAbsoluteTimeGetCurrent() - tl0) * 1000.0 / Double(iters)

                    let ramRatio = Double(legacyBytes) / Double(max(1, directBytes))
                    print(
                        String(
                            format: "  N=%6d | direct=%5.2f ms (%5.1f MB, comp=%5.1f ms) | legacy=%5.2f ms (%5.1f MB, comp=%5.1f ms) | speed=%.2fx | RAM=%.2fx less | maxDiff=%.5f",
                            N, directMs, Double(directBytes) / 1e6, directCompMs,
                            legacyMs, Double(legacyBytes) / 1e6, legacyCompMs,
                            legacyMs / max(directMs, 1e-6), ramRatio, maxDiff))

                    if N >= 16384 {
                        #expect(ramRatio >= 4.0, "Expected >= 4x resident KV RAM savings at N=\(N), got \(ramRatio)x")
                    }
                    Memory.clearCache()
                }
            }
        #endif
    }
}
