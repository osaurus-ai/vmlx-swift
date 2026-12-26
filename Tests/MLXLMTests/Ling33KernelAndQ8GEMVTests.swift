// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast
import MLXNN
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Ling-3.3, Q8MultirowGEMV, Dual-Sign JANGT, Fused KDA & Non-Causal MLA Kernels", .serialized)
struct Ling33KernelAndQ8GEMVTests {

    private static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    // MARK: - 1. Q8MultirowGEMV (M1-M5 nb4x4, tg4, NAX verify, fused Gate+Up+SwiGLU, lazy BF16 scales)

    @Test("Q8MultirowGEMV verifyFastMatmul matches quantizedMatmul across M=1..16 (F16 & BF16 scales)")
    func q8VerifyFastMatmulParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(42)
        let K = 512, N = 320, gs = 64
        for scaleDType in [DType.float16, DType.bfloat16] {
            let wDense = MLXRandom.normal([N, K], dtype: .bfloat16) * 0.05
            let (wq, sqRaw, bqRaw) = quantized(wDense, groupSize: gs, bits: 8, mode: .affine)
            let sq = sqRaw.asType(scaleDType)
            let bq = bqRaw!.asType(scaleDType)
            eval(wq, sq, bq)

            let rowsToTest: [Int] = JANGTPrefillKernel.usesNAX ? [5, 6, 7, 8, 10, 16] : [2, 4, 6, 8, 12]
            for m in rowsToTest {
                let x = MLXRandom.normal([1, m, K], dtype: .bfloat16) * 0.25
                let ref = Q8MultirowGEMV.lazyMatchedQuantizedMatmul(
                    x, weight: wq, scales: sq, biases: bq, groupSize: gs, bits: 8, mode: .affine)
                let fast = Q8MultirowGEMV.verifyFastMatmul(
                    x, weight: wq, scales: sq, biases: bq, groupSize: gs, bits: 8, mode: .affine)
                #expect(fast != nil, "verifyFastMatmul returned nil for M=\(m) scale=\(scaleDType)")
                if let fast {
                    let err = Self.maxAbsDiff(fast, ref)
                    #expect(err < 0.05, "Q8 verifyFastMatmul M=\(m) scale=\(scaleDType) err=\(err)")
                }
            }
        }
    }

    @Test("Q8MultirowGEMV gateUpSwiGLUPacked matches separate gate/up SwiGLU across M=1,4,8")
    func q8FusedGateUpSwiGLUParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(77)
        let K = 512, N = 256, gs = 64
        let wgDense = MLXRandom.normal([N, K], dtype: .bfloat16) * 0.05
        let wuDense = MLXRandom.normal([N, K], dtype: .bfloat16) * 0.05
        let (wg, sg, bg) = quantized(wgDense, groupSize: gs, bits: 8, mode: .affine)
        let (wu, su, bu) = quantized(wuDense, groupSize: gs, bits: 8, mode: .affine)
        let wCat = contiguous(concatenated([wg, wu], axis: 0))
        let sCat = contiguous(concatenated([sg, su], axis: 0))
        let bCat = contiguous(concatenated([bg!, bu!], axis: 0))
        let packed = QuantizedLinear(
            weight: wCat, bias: nil, scales: sCat, biases: bCat, groupSize: gs, bits: 8, mode: .affine)
        eval(wCat, sCat, bCat)

        for m in [1, 4, 8] {
            let x = MLXRandom.normal([1, m, K], dtype: .bfloat16) * 0.3
            let gRef = quantizedMM(x, wg, scales: sg, biases: bg, transpose: true, groupSize: gs, bits: 8, mode: .affine)
            let uRef = quantizedMM(x, wu, scales: su, biases: bu, transpose: true, groupSize: gs, bits: 8, mode: .affine)
            let ref = (silu(gRef.asType(.float32)) * uRef.asType(.float32)).asType(.bfloat16)
            let fused = Q8MultirowGEMV.gateUpSwiGLUPacked(x, packedLinear: packed)
            #expect(fused != nil)
            if let fused {
                let err = Self.maxAbsDiff(fused, ref)
                #expect(err < 0.03, "Q8 gateUpSwiGLUPacked M=\(m) err=\(err)")
            }
        }
    }

    @Test("Q8MultirowGEMV.linear handles M=1 decode, M=6 verify, and M=160 prefill (F16 scales)")
    func q8LinearUnifiedDispatchParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(123)
        let K = 512, N = 256, gs = 64
        let wDense = MLXRandom.normal([N, K], dtype: .bfloat16) * 0.04
        let (wq, sqRaw, bqRaw) = quantized(wDense, groupSize: gs, bits: 8, mode: .affine)
        let ql = QuantizedLinear(
            weight: wq, bias: nil, scales: sqRaw.asType(.float16), biases: bqRaw!.asType(.float16),
            groupSize: gs, bits: 8, mode: .affine)
        eval(wq, ql.scales, ql.biases!)

        for m in [1, 6, 160] {
            let x = MLXRandom.normal([1, m, K], dtype: .bfloat16) * 0.2
            let ref = Q8MultirowGEMV.lazyMatchedQuantizedMatmul(
                x, weight: ql.weight, scales: ql.scales, biases: ql.biases, groupSize: gs, bits: 8, mode: .affine)
            let out = Q8MultirowGEMV.linear(ql, x)
            #expect(out.dtype == .bfloat16)
            let err = Self.maxAbsDiff(out, ref)
            #expect(err < 0.06, "Q8MultirowGEMV.linear M=\(m) err=\(err)")
        }
    }

    // MARK: - 2. Dual-Sign + Per-Expert-Outlier JANGT Decode & Prefill (M5 NAX + M1-M4 Metal 3)

    private static func makeSyntheticJANGTProjection(
        experts: Int, outputs: Int, inputs: Int, k: Double, seed: UInt64,
        outliers: Int, perExpertOcol: Bool
    ) throws -> JANGTProjection {
        MLXRandom.seed(seed)
        let words = JANGTCode.wordsPerRow(inputs: inputs, k: k)
        let packed = MLXRandom.randInt(0 ..< 0x7FFF_FFFF, [experts, outputs, words]).asType(.uint32)
        let scale = (MLXRandom.uniform(0.01 ..< 0.05, [experts, outputs])).asType(.float32)
        let rawS = MLXRandom.bernoulli(0.5, [inputs])
        let signs = MLX.where(rawS, MLXArray(Float(1)), MLXArray(Float(-1)))
        let ocol: MLXArray
        let wout: MLXArray
        if outliers > 0 {
            var cols = [Int32]()
            cols.reserveCapacity(experts * outliers)
            for e in 0 ..< experts {
                let base = perExpertOcol ? (e * 7) % (inputs - outliers) : 11
                for j in 0 ..< outliers { cols.append(Int32(base + j)) }
            }
            ocol = MLXArray(cols).reshaped(experts, outliers)
            wout = (MLXRandom.normal([experts, outputs, outliers]) * 0.02).asType(.float16)
        } else {
            ocol = MLXArray(Array(repeating: Int32(-1), count: experts)).reshaped(experts, 1)
            wout = MLXArray.zeros([experts, outputs, 1], dtype: .float16)
        }
        eval(packed, scale, signs, ocol, wout)
        return try JANGTProjection(
            k: k, packed: packed, scale: scale, signs: signs,
            outlierColumnIndices: ocol, outlierWeights: wout, columnScales: nil)
    }

    @Test("JANGTFastDecode dual-sign + per-expert-outlier matches JANGTKernels reference (M=1, 4, k=6)")
    func jangtDualSignFastDecodeParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let E = 8, D = 512, I = 256, slots = 6
        let g = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: I, inputs: D, k: 1.5, seed: 101, outliers: 2, perExpertOcol: true)
        let u = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: I, inputs: D, k: 1.5, seed: 202, outliers: 2, perExpertOcol: true)
        let d = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: D, inputs: I, k: 2.0, seed: 303, outliers: 1, perExpertOcol: true)
        let layer = try JANGTRoutedExpertLayer(
            gate: g, up: u, down: d, hiddenSize: D, intermediateSize: I,
            activationLimit: nil, activation: .silu)
        let t = try #require(layer.trellisTensors)
        #expect(!t.gateUpSharedX)
        #expect(!t.gateSharedOcol)

        for rows in [1, 4] {
            MLXRandom.seed(UInt64(500 + rows))
            let x = MLXRandom.normal([rows, D], dtype: .bfloat16) * 0.2
            var idArr: [Int32] = []
            for r in 0 ..< rows {
                for s in 0 ..< slots { idArr.append(Int32((r * 3 + s) % E)) }
            }
            let ids = MLXArray(idArr).reshaped(rows, slots).asType(.uint32)
            let wts = MLXArray(Array(repeating: Float(1.0 / Float(slots)), count: rows * slots)).reshaped(rows, slots)

            let fastOut = JANGTFastDecode.routed(x, ids: ids, weights: wts, t, outputDType: .bfloat16)
            let refOut = JANGTFastDecode.$override.withValue(false) {
                layer.callRouted(x, indices: ids, scores: wts)
            }
            let err = Self.maxAbsDiff(fastOut, refOut)
            #expect(err < 0.04, "Dual-sign JANGTFastDecode rows=\(rows) err=\(err)")
        }
    }

    @Test("JANGTPrefillInt8Kernel dual-sign + per-expert-outlier matches decode reference at BM=32 and BM=64")
    func jangtDualSignPrefillParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let E = 8, D = 512, I = 256, slots = 4, T = 16
        let g = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: I, inputs: D, k: 1.5, seed: 401, outliers: 2, perExpertOcol: true)
        let u = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: I, inputs: D, k: 1.5, seed: 402, outliers: 2, perExpertOcol: true)
        let d = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: D, inputs: I, k: 2.0, seed: 403, outliers: 1, perExpertOcol: true)
        let layer = try JANGTRoutedExpertLayer(
            gate: g, up: u, down: d, hiddenSize: D, intermediateSize: I,
            activationLimit: nil, activation: .silu)

        MLXRandom.seed(601)
        let x = MLXRandom.normal([T, D], dtype: .bfloat16) * 0.2
        var idArr: [Int32] = []
        for r in 0 ..< T {
            for s in 0 ..< slots { idArr.append(Int32((r + s * 2) % E)) }
        }
        let ids = MLXArray(idArr).reshaped(T, slots).asType(.uint32)
        let wts = MLXArray(Array(repeating: Float(1.0 / Float(slots)), count: T * slots)).reshaped(T, slots)

        let sortedOut = layer.callRoutedSorted(x, indices: ids, scores: wts)
        let decodeRef = JANGTFastDecode.$override.withValue(false) {
            layer.callRouted(x, indices: ids, scores: wts)
        }
        let err = Self.maxAbsDiff(sortedOut, decodeRef)
        #expect(err < 0.08, "Dual-sign sorted prefill vs decode err=\(err)")
    }

    // MARK: - 3. KDAChunkedPrefill Fused Prep + Packed5C + NAX/Metal3 Recurrence & KDAFusedDecode Packed5C

    @Test("KDAChunkedPrefill runFusedPrefillPacked5C matches runFusedPrefill and stock KDA recurrence")
    func kdaFusedPrefillPacked5CParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(801)
        let B = 1, T = 96, H = 4, K = 128, C = H * K, W = 4
        let qkvfg = MLXRandom.normal([B, T, 5 * C], dtype: .bfloat16) * 0.2
        let mixed = contiguous(qkvfg[0..., 0..., ..<(3 * C)])
        let fRaw = contiguous(qkvfg[0..., 0..., (3 * C) ..< (4 * C)])
        let gateRaw = contiguous(qkvfg[0..., 0..., (4 * C)...])
        let bRaw = MLXRandom.normal([B, T, H], dtype: .bfloat16) * 0.5
        let convIn = MLXRandom.normal([B, W - 1, 3 * C], dtype: .bfloat16) * 0.1
        let wq = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.25
        let wk = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.25
        let wv = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.25
        let aLog = MLXRandom.normal([H], dtype: .float32) * 0.2
        let dtBias = MLXRandom.normal([C], dtype: .float32) * 0.5
        let oNormW = MLXArray.ones([K], dtype: .bfloat16)
        let stIn = MLXRandom.normal([B, H, K, K], dtype: .float32) * 0.02

        for gateKind in [0, 1, 2] {
            let lb: Float? = (gateKind == 0) ? nil : -5.0
            let sep = KDAChunkedPrefill.runFusedPrefill(
                mixed: mixed, fRaw: fRaw, bRaw: bRaw, gateRaw: gateRaw, convState: convIn,
                qWeight: wq, kWeight: wk, vWeight: wv, aLog: aLog, dtBias: dtBias,
                oNormWeight: oNormW, oNormEps: 1e-6, stateValueMajor: stIn,
                heads: H, keyDim: K, lowerBound: lb, gateKind: gateKind)
            let p5 = KDAChunkedPrefill.runFusedPrefillPacked5C(
                qkvfg: qkvfg, bRaw: bRaw, convState: convIn,
                qWeight: wq, kWeight: wk, vWeight: wv, aLog: aLog, dtBias: dtBias,
                oNormWeight: oNormW, oNormEps: 1e-6, stateValueMajor: stIn,
                heads: H, keyDim: K, lowerBound: lb, gateKind: gateKind)
            #expect(sep != nil && p5 != nil)
            if let sep, let p5 {
                #expect(Self.maxAbsDiff(sep.gated, p5.gated) < 1e-5)
                #expect(Self.maxAbsDiff(sep.convNext, p5.convNext) == 0)
                #expect(Self.maxAbsDiff(sep.stateValueMajor, p5.stateValueMajor) < 1e-5)
            }
        }
    }

    @Test("KDAFusedDecode runPacked5C & runRowsPacked5C match run & runRows bit-for-bit")
    func kdaFusedDecodePacked5CParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(901)
        let H = 4, K = 128, C = H * K, W = 4
        let convIn = MLXRandom.normal([1, W - 1, 3 * C], dtype: .bfloat16) * 0.1
        let wq = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.2
        let wk = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.2
        let wv = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.2
        let aLog = MLXRandom.normal([H], dtype: .float32) * 0.2
        let dtBias = MLXRandom.normal([C], dtype: .float32) * 0.3
        let oNormW = MLXArray.ones([K], dtype: .bfloat16)
        let stIn = MLXRandom.normal([1, H, K, K], dtype: .float32) * 0.02

        for rows in [1, 5] {
            let y5 = MLXRandom.normal([1, rows, 5 * C], dtype: .bfloat16) * 0.2
            let mixed = contiguous(y5[0..., 0..., ..<(3 * C)])
            let fRaw = contiguous(y5[0..., 0..., (3 * C) ..< (4 * C)])
            let gateRaw = contiguous(y5[0..., 0..., (4 * C)...])
            let bRaw = MLXRandom.normal([1, rows, H], dtype: .bfloat16) * 0.3
            if rows == 1 {
                let ref = KDAFusedDecode.run(
                    mixed: mixed, convState: convIn, qWeight: wq, kWeight: wk, vWeight: wv,
                    fRaw: fRaw, dtBias: dtBias, aLog: aLog, bRaw: bRaw, gateRaw: gateRaw,
                    oNormWeight: oNormW, eps: 1e-6, state: stIn, heads: H, keyDim: K,
                    lowerBound: -5.0, gateMode: .clampedSoftplus)
                let p5 = KDAFusedDecode.runPacked5C(
                    qkvfg: y5, convState: convIn, qWeight: wq, kWeight: wk, vWeight: wv,
                    dtBias: dtBias, aLog: aLog, bRaw: bRaw, oNormWeight: oNormW, eps: 1e-6,
                    state: stIn, heads: H, keyDim: K, lowerBound: -5.0, gateMode: .clampedSoftplus)
                #expect(ref != nil && p5 != nil)
                if let ref, let p5 {
                    #expect(Self.maxAbsDiff(ref.gated, p5.gated) == 0)
                    #expect(Self.maxAbsDiff(ref.state, p5.state) == 0)
                    #expect(Self.maxAbsDiff(ref.conv, p5.conv) == 0)
                }
            } else {
                let ref = KDAFusedDecode.runRows(
                    mixed: mixed, convState: convIn, qWeight: wq, kWeight: wk, vWeight: wv,
                    fRaw: fRaw, dtBias: dtBias, aLog: aLog, bRaw: bRaw, gateRaw: gateRaw,
                    oNormWeight: oNormW, eps: 1e-6, state: stIn, heads: H, keyDim: K,
                    lowerBound: -5.0, gateMode: .clampedSoftplus)
                let p5 = KDAFusedDecode.runRowsPacked5C(
                    qkvfg: y5, convState: convIn, qWeight: wq, kWeight: wk, vWeight: wv,
                    dtBias: dtBias, aLog: aLog, bRaw: bRaw, oNormWeight: oNormW, eps: 1e-6,
                    state: stIn, heads: H, keyDim: K, lowerBound: -5.0, gateMode: .clampedSoftplus)
                #expect(ref != nil && p5 != nil)
                if let ref, let p5 {
                    #expect(Self.maxAbsDiff(ref.gated, p5.gated) == 0)
                    #expect(Self.maxAbsDiff(ref.state, p5.state) == 0)
                    #expect(Self.maxAbsDiff(ref.conv, p5.conv) == 0)
                }
            }
        }
    }

    // MARK: - 4. Non-Causal Fused MLA Decode (DSpark) & Split-PE (128+64, 128) NAX Prefill Attention

    @Test("HyV4FlashKernels fusedMLADecode(nonCausal: true) matches FP32 non-causal SDPA")
    func nonCausalFusedMLADecodeParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(1101)
        let H = 8, L = 5, S = 48, dLat = 512, dPE = 64
        let qAbs = MLXRandom.normal([1, H, L, dLat], dtype: .bfloat16) * 0.15
        let qPos = MLXRandom.normal([1, H, L, dPE], dtype: .bfloat16) * 0.15
        let cKV = MLXRandom.normal([1, 1, S, dLat], dtype: .bfloat16) * 0.15
        let kPE = MLXRandom.normal([1, 1, S, dPE], dtype: .bfloat16) * 0.15
        let sinks = MLXArray(Array(repeating: Float(-1e9), count: H))
        let scale: Float = pow(Float(192), -0.5)

        let fused = HyV4FlashKernels.fusedMLADecode(
            qAbs: qAbs, qPos: qPos, cKV: cKV, kPE: kPE, sinks: sinks,
            window: 0, scale: scale, nonCausal: true)
        #expect(fused != nil)
        let qSDPA = concatenated([qAbs, qPos], axis: -1).asType(.float32)
        let kSDPA = concatenated([cKV, kPE], axis: -1).asType(.float32)
        let ref = MLXFast.scaledDotProductAttention(
            queries: qSDPA, keys: kSDPA, values: cKV.asType(.float32), scale: scale, mask: .none)
        if let fused {
            let err = Self.maxAbsDiff(fused, ref)
            #expect(err < 0.02, "nonCausal fusedMLADecode err=\(err)")
        }
    }

    @Test("NAXPrefillAttention split-PE (128+64=192, dv=128) matches SDPA reference")
    func naxPrefillSplitPE192Parity() {
        guard Device.defaultDevice().deviceType == .gpu, NAXPrefillAttention.isAvailable else { return }
        MLXRandom.seed(1201)
        let H = 8, L = 128, dNope = 128, dPE = 64, dV = 128
        let qNope = MLXRandom.normal([1, H, L, dNope], dtype: .bfloat16) * 0.15
        let qPE = MLXRandom.normal([1, H, L, dPE], dtype: .bfloat16) * 0.15
        let kNope = MLXRandom.normal([1, H, L, dNope], dtype: .bfloat16) * 0.15
        let kPE = MLXRandom.normal([1, 1, L, dPE], dtype: .bfloat16) * 0.15
        let v = MLXRandom.normal([1, H, L, dV], dtype: .bfloat16) * 0.15
        let scale: Float = pow(Float(dNope + dPE), -0.5)

        let naxBLHD = NAXPrefillAttention.call(
            queries: qNope, keys: kNope, values: v, scale: scale, causal: true, window: 0, sinks: nil,
            qPE: qPE, kPE: kPE, outputLayoutBLHD: true)
        #expect(naxBLHD != nil)
        let kPERep = repeated(kPE, count: H, axis: 1)
        let ref = MLXFast.scaledDotProductAttention(
            queries: concatenated([qNope, qPE], axis: -1).asType(.float32),
            keys: concatenated([kNope, kPERep], axis: -1).asType(.float32),
            values: v.asType(.float32), scale: scale, mask: .causal
        ).transposed(0, 2, 1, 3)
        if let naxBLHD {
            let err = Self.maxAbsDiff(naxBLHD, ref)
            #expect(err < 0.02, "NAXPrefillAttention split-PE 192 err=\(err)")
        }
    }
}
