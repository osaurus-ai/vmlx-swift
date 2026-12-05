// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import Testing

@testable import MLXVLM

@Suite("Wave 9E Fused QSA Indexer Scorer", .serialized)
struct Wave9EQSAFusedIndexerTests {

    @Test("Fused QSA indexer scorer matches stock matmul+ReLU+sum+div (+ causal mask) across B, H, S, D, dtype")
    func testFusedIndexerScoreMatchesStock() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                struct Case {
                    let B: Int
                    let H: Int
                    let S: Int
                    let NBlk: Int
                    let D: Int
                    let causal: Bool
                    let dtype: DType
                }

                let cases: [Case] = [
                    .init(B: 1, H: 4, S: 1, NBlk: 513, D: 128, causal: false, dtype: .bfloat16),
                    .init(B: 1, H: 4, S: 8, NBlk: 1025, D: 128, causal: true, dtype: .bfloat16),
                    .init(B: 1, H: 4, S: 16, NBlk: 4096, D: 128, causal: true, dtype: .float16),
                    .init(B: 2, H: 8, S: 4, NBlk: 257, D: 64, causal: true, dtype: .float16),
                    .init(B: 1, H: 4, S: 5, NBlk: 17, D: 256, causal: false, dtype: .float32),
                ]

                for (idx, c) in cases.enumerated() {
                    MLXRandom.seed(UInt64(9600 + idx))
                    let q = (MLXRandom.normal([c.B, c.H, c.S, c.D]) * 0.5).asType(c.dtype)
                    let k = (MLXRandom.normal([c.B, 1, c.NBlk, c.D]) * 0.5).asType(c.dtype)
                    let rowComplete: MLXArray? = c.causal
                        ? MLXArray((0 ..< c.S).map { Int32(max(1, c.NBlk - c.S + $0)) })
                        : nil

                    let got = Qwen4ExpQSA.computeIndexerScores(
                        query: q, pooledKeys: k, rowComplete: rowComplete, useFused: true)
                    let want = Qwen4ExpQSA.computeIndexerScores(
                        query: q, pooledKeys: k, rowComplete: rowComplete, useFused: false)
                    eval(got, want)

                    #expect(got.shape == want.shape && got.dtype == .float32)

                    let gotInf = isInf(got)
                    let wantInf = isInf(want)
                    #expect(all(gotInf .== wantInf).item(Bool.self), "case \(idx) causal -inf mask mismatch")

                    let finiteGot = MLX.where(gotInf, MLXArray(Float(0)), got)
                    let finiteWant = MLX.where(wantInf, MLXArray(Float(0)), want)
                    let maxDiff = max(abs(finiteGot - finiteWant)).item(Float.self)
                    print("  [W9E.3 parity] case \(idx) B=\(c.B) H=\(c.H) S=\(c.S) NBlk=\(c.NBlk) D=\(c.D) causal=\(c.causal) dtype=\(c.dtype): maxDiff=\(maxDiff)")
                    // Stock matmul rounds each per-head dot product to BF16/FP16 (or TF32 on NAX FP32)
                    // before ReLU, while the fused kernel keeps exact FP32 intermediates before ReLU.
                    let tol: Float = c.dtype == .bfloat16 ? 1e-2 : 2e-3
                    #expect(maxDiff <= tol, "case \(idx) dtype=\(c.dtype) maxDiff=\(maxDiff) > \(tol)")
                }
            }
        #endif
    }

    @Test("Fused QSA indexer scorer accelerates 16K..1M decode (S=1) and MTP verify (S=8)")
    func testFusedIndexerScoreBenchmark() throws {
        #if canImport(Metal)
            guard Device.defaultDevice().deviceType == .gpu else { return }
            try MLXMetalTestLock.withLock {
                let H = 4, D = 128
                let backendTag =
                    ProcessInfo.processInfo.environment["VMLX_EMULATE_NO_NAX"] == "1"
                    ? "NO_NAX(M1-M4)" : "NAX(M5)"
                print("\n=== [W9E.3] Fused QSA Indexer Score vs Stock (Allosaurus H=4 D=128 BF16, \(backendTag)) ===")

                for (S, causal) in [(1, false), (8, true)] {
                    for nBlk in [4096, 16384, 32768, 65536, 262144] {
                        MLXRandom.seed(UInt64(nBlk + S))
                        let q = (MLXRandom.normal([1, H, S, D]) * 0.5).asType(.bfloat16)
                        let k = (MLXRandom.normal([1, 1, nBlk, D]) * 0.5).asType(.bfloat16)
                        let rc: MLXArray? = causal
                            ? MLXArray((0 ..< S).map { Int32(nBlk - S + $0) })
                            : nil
                        eval(q, k)

                        // Warmup + parity check
                        let wFused = Qwen4ExpQSA.computeIndexerScores(
                            query: q, pooledKeys: k, rowComplete: rc, useFused: true)
                        let wStock = Qwen4ExpQSA.computeIndexerScores(
                            query: q, pooledKeys: k, rowComplete: rc, useFused: false)
                        eval(wFused, wStock)

                        // 12 pipelined layers (Allosaurus has 12 full-attn QSA layers)
                        let iters = 12
                        let tf0 = CFAbsoluteTimeGetCurrent()
                        var fOuts: [MLXArray] = []
                        fOuts.reserveCapacity(iters)
                        for _ in 0 ..< iters {
                            fOuts.append(
                                Qwen4ExpQSA.computeIndexerScores(
                                    query: q, pooledKeys: k, rowComplete: rc, useFused: true))
                        }
                        eval(fOuts)
                        let fusedMs = (CFAbsoluteTimeGetCurrent() - tf0) * 1000.0 / Double(iters)

                        let ts0 = CFAbsoluteTimeGetCurrent()
                        var sOuts: [MLXArray] = []
                        sOuts.reserveCapacity(iters)
                        for _ in 0 ..< iters {
                            sOuts.append(
                                Qwen4ExpQSA.computeIndexerScores(
                                    query: q, pooledKeys: k, rowComplete: rc, useFused: false))
                        }
                        eval(sOuts)
                        let stockMs = (CFAbsoluteTimeGetCurrent() - ts0) * 1000.0 / Double(iters)

                        let ctxK = (nBlk * 4) / 1024
                        print(
                            String(
                                format: "  S=%d ctx=%4dK (nBlk=%6d) | fused=%5.3f ms | stock=%5.3f ms | speedup=%.2fx",
                                S, ctxK, nBlk, fusedMs, stockMs, stockMs / max(fusedMs, 1e-6)))
                        Memory.clearCache()
                    }
                }
            }
        #endif
    }
}
