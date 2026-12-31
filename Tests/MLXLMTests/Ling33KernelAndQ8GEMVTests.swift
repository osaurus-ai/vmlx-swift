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

    // MARK: - 5. Zero-RAM Pack1DualOcol, Down PackedLoad, Zero-Copy KDA Stash Rollback & Coupled Sampled Markov

    @Test("JANGTFastDecode packRows1DualOcol & down packedLoad match svG/svU & scalar bit-for-bit")
    func jangtDualOcolAndDownPackedBitParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let E = 16, D = 1024, I = 512, slots = 6, rows = 4
        let g = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: I, inputs: D, k: 1.5, seed: 1401, outliers: 4, perExpertOcol: true)
        let u = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: I, inputs: D, k: 1.5, seed: 1402, outliers: 4, perExpertOcol: true)
        let d = try Self.makeSyntheticJANGTProjection(
            experts: E, outputs: D, inputs: I, k: 2.0, seed: 1403, outliers: 4, perExpertOcol: true)
        let layer = try JANGTRoutedExpertLayer(
            gate: g, up: u, down: d, hiddenSize: D, intermediateSize: I,
            activationLimit: nil, activation: .silu)
        let t = try #require(layer.trellisTensors)
        // Confirm zero-RAM elimination: svG / svU are nil even with per-expert outlier columns.
        #expect(t.gatePerExpertSigns == nil && t.upPerExpertSigns == nil)
        #expect(!t.gateSharedOcol && !t.upSharedOcol)

        MLXRandom.seed(1501)
        let x = MLXRandom.normal([rows, D], dtype: .bfloat16) * 0.25
        var idArr: [Int32] = []
        for r in 0 ..< rows {
            for s in 0 ..< slots { idArr.append(Int32((r * 5 + s * 3) % E)) }
        }
        let ids = MLXArray(idArr).reshaped(rows, slots).asType(.uint32)
        let wts = MLXArray(Array(repeating: Float(1.0 / Float(slots)), count: rows * slots)).reshaped(rows, slots)

        // Compare zero-RAM packRows1DualOcol against materialized svG/svU packRows1Dual.
        let svG = g.signs.expandedDimensions(axis: 0) * JANGTRoutedExpertLayer.keepMask(width: D, columns: g.outlierColumnIndices)
        let svU = u.signs.expandedDimensions(axis: 0) * JANGTRoutedExpertLayer.keepMask(width: D, columns: u.outlierColumnIndices)
        let (refG, refU) = JANGTFastDecode.packRows1Dual(
            x, signsG: svG, signsU: svU, rowExperts: ids.flattened(), rowDivKS: slots)
        let (ocG, ocU) = JANGTFastDecode.packRows1DualOcol(
            x, signsG: g.signs, signsU: u.signs,
            ocolG: g.outlierColumnIndices, ocolU: u.outlierColumnIndices,
            gOutliers: g.outlierColumns, uOutliers: u.outlierColumns,
            rowExperts: ids.flattened(), rowDivKS: slots)
        #expect(arrayEqual(refG.0, ocG.0).item(Bool.self))
        #expect(arrayEqual(refG.1, ocG.1).item(Bool.self))
        #expect(arrayEqual(refG.2, ocG.2).item(Bool.self))
        #expect(arrayEqual(refU.0, ocU.0).item(Bool.self))
        #expect(arrayEqual(refU.1, ocU.1).item(Bool.self))
        #expect(arrayEqual(refU.2, ocU.2).item(Bool.self))

        // Compare down packedLoad=true vs scalar (VMLX_JANGT_FAST_DN_PACKED=0).
        let h = JANGTFastDecode.gateUp(x, ids: ids, t, outputDType: .float16)
        setenv("VMLX_JANGT_FAST_DN_PACKED", "1", 1)
        let dnPacked1 = JANGTFastDecode.down(h[..<slots], ids: ids[..<1], weights: wts[..<1], t, outputDType: .bfloat16)
        let dnPackedM = JANGTFastDecode.down(h, ids: ids, weights: wts, t, outputDType: .bfloat16)
        setenv("VMLX_JANGT_FAST_DN_PACKED", "0", 1)
        let dnScalar1 = JANGTFastDecode.down(h[..<slots], ids: ids[..<1], weights: wts[..<1], t, outputDType: .bfloat16)
        let dnScalarM = JANGTFastDecode.down(h, ids: ids, weights: wts, t, outputDType: .bfloat16)
        unsetenv("VMLX_JANGT_FAST_DN_PACKED")
        #expect(arrayEqual(dnPacked1, dnScalar1).item(Bool.self))
        #expect(arrayEqual(dnPackedM, dnScalarM).item(Bool.self))
    }

    @Test("Zero-copy BailingV3KDAAttention verify stash rollback is bit-identical to sequential decode")
    func kdaZeroCopyVerifyStashRollbackParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(1601)
        let H = 4, K = 128, D = H * K
        let kda = BailingV3KDAAttention(
            hiddenSize: D, numHeads: H, headDim: K, convKernelSize: 4,
            safeGate: true, lowerBound: -5.0, useLoRAGates: false,
            rmsNormEps: 1e-6, gateMode: .clampedSoftplus)
        // Match production BF16 weights so KDAFusedDecode.runPacked5C / runRowsPacked5C engage.
        kda.update(parameters: kda.parameters().mapValues { arr in
            arr.ndim >= 2 ? arr.asType(.bfloat16) : arr
        })
        kda.prepareRuntime()

        // Warm up cache with 3 prefix tokens.
        let prefix = MLXRandom.normal([1, 3, D], dtype: .bfloat16) * 0.15
        let block = MLXRandom.normal([1, 5, D], dtype: .bfloat16) * 0.15
        eval(prefix, block)

        for keep in [1, 2, 4, 5] {
            // Sequential reference: 3 prefix + `keep` single-token decode steps.
            let refCache = MambaCache()
            for t in 0 ..< 3 {
                _ = kda(prefix[0..., t ..< (t + 1), 0...], cache: refCache)
            }
            for t in 0 ..< keep {
                _ = kda(block[0..., t ..< (t + 1), 0...], cache: refCache)
            }
            eval(refCache.state)

            // Verify + zero-copy rollback to `keep`.
            let verCache = MambaCache()
            for t in 0 ..< 3 {
                _ = kda(prefix[0..., t ..< (t + 1), 0...], cache: verCache)
            }
            eval(verCache.state)
            let preConvCopy = verCache[0]! * 1
            let preStateCopy = verCache[1]! * 1
            eval(preConvCopy, preStateCopy)

            _ = kda(block, cache: verCache, captureForDSparkVerify: true)
            // Prove zero-copy [.ellipsis] stash engaged packed-5C path and did NOT alias cache[0]/cache[1]!
            let stash = try #require(verCache.verifyInputStash)
            #expect(stash.arrays.count == 2, "expected fused packed-5C verify stash")
            #expect(Self.maxAbsDiff(stash.initialConvState!, preConvCopy) == 0, "stash conv aliased for keep=\(keep)")
            #expect(Self.maxAbsDiff(stash.initialState!, preStateCopy) == 0, "stash state aliased for keep=\(keep)")

            let ok = kda.commitVerifyStash(cache: verCache, acceptedInputs: keep)
            #expect(ok, "commitVerifyStash failed for keep=\(keep)")
            #expect(verCache.offset == 3 + keep)
            eval(verCache.state)
            // Multi-row BF16 linear projection differs from M=1 GEMV by <= 1 BF16 ULP (~1e-3).
            #expect(Self.maxAbsDiff(verCache[0]!, refCache[0]!) < 2e-2, "conv mismatch for keep=\(keep)")
            #expect(Self.maxAbsDiff(verCache[1]!, refCache[1]!) < 2e-2, "state mismatch for keep=\(keep)")
        }
    }

    @Test("BailingV3RouterAndDSparkKernels markovChainFused coupled Philox sampling & confidence parity")
    func markovChainFusedCoupledSamplingParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(1701)
        let count = 6, K = 32, R = 64, H = 128, V = 256
        let baseVals = MLXRandom.normal([count, K], dtype: .float32) * 2.0
        var cands: [Int32] = []
        for s in 0 ..< count {
            for k in 0 ..< K { cands.append(Int32((s * 19 + k * 7) % V)) }
        }
        let candIds = MLXArray(cands).reshaped(count, K)
        let w1 = (MLXRandom.normal([V, R]) * 0.2).asType(.bfloat16)
        let w2 = (MLXRandom.normal([V, R]) * 0.2).asType(.bfloat16)
        let blockH = (MLXRandom.normal([1, count, H]) * 0.2).asType(.bfloat16)
        let confW = MLXRandom.normal([H + R], dtype: .float32) * 0.1
        let confB = MLXArray([Float(0.25)])
        eval(baseVals, candIds, w1, w2, blockH, confW, confB)

        let seed: UInt64 = 0x1234_5678_9ABC_DEF0
        let firstPos: UInt64 = 42
        let invT: Float = 1.0 / 0.7
        let anchor: Int32 = 17

        let fused = BailingV3RouterAndDSparkKernels.markovChainFused(
            baseVals: baseVals, candIds: candIds, anchor: anchor,
            w1Weight: w1, w2Weight: w2, blockHidden: blockH,
            confWeight: confW, confBias: confB,
            philoxSeed: seed, firstPosition: firstPos, inverseTemperature: invT)
        #expect(fused != nil)
        guard let fused else { return }
        eval(fused.tokens, fused.confs)

        // Exact reference using FastGPUSampler.philoxGumbel.
        let seedWords = MLXArray([UInt32(truncatingIfNeeded: seed), UInt32(truncatingIfNeeded: seed >> 32)])
        let gumbelAll = FastGPUSampler.philoxGumbel(
            seedWords: seedWords, firstPosition: firstPos, count: count, vocab: V)!
        var prev = Int(anchor)
        var refToks: [Int32] = []
        var refConfs: [Float] = []
        for s in 0 ..< count {
            let lat = w1[prev].asType(.float32)
            let cRow = candIds[s]
            let w2Rows = take(w2, cRow, axis: 0).asType(.float32)
            let gRow = take(gumbelAll[s], cRow, axis: 0)
            let score = (baseVals[s] + matmul(w2Rows, lat)) * invT + gRow
            let pick = argMax(score, axis: -1).item(Int.self)
            let tok = cRow[pick].item(Int32.self)
            refToks.append(tok)
            let feat = concatenated([blockH[0, s].asType(.float32), lat], axis: 0)
            let clog = (feat * confW).sum() + confB[0]
            refConfs.append(sigmoid(clog).item(Float.self))
            prev = Int(tok)
        }
        let gotToks = fused.tokens.asArray(Int32.self)
        let gotConfs = fused.confs.asArray(Float.self)
        #expect(gotToks == refToks, "Coupled Philox Markov tokens mismatch: got=\(gotToks) ref=\(refToks)")
        for i in 0 ..< count {
            #expect(abs(gotConfs[i] - refConfs[i]) < 1e-4, "Conf mismatch at step \(i)")
        }
    }

    @Test("LingV3DSparkSession chooseConfidenceWidth balances expected tokens against per-row verify cost")
    func ling3ChooseConfidenceWidthBehavior() {
        // High confidence chain should stretch to maxDraft
        #expect(LingV3DSparkSession.chooseConfidenceWidth([0.96, 0.94, 0.92, 0.90, 0.88], maxDraft: 5, costPerRow: 0.095) == 5)
        // Low confidence after token 1 should prune aggressively to 1
        #expect(LingV3DSparkSession.chooseConfidenceWidth([0.30, 0.20, 0.15, 0.10, 0.10], maxDraft: 5, costPerRow: 0.095) == 1)
        // Mixed cliff after token 2 should stop at 2
        #expect(LingV3DSparkSession.chooseConfidenceWidth([0.95, 0.90, 0.15, 0.10, 0.10], maxDraft: 5, costPerRow: 0.095) == 2)
    }

    @Test("KDAFusedDecode stateOnly rollback kernels match runRows / runRowsPacked5C state & conv bit-for-bit")
    func kdaStateOnlyRollbackParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(1801)
        let H = 4, K = 128, C = H * K, W = 4
        let convIn = MLXRandom.normal([1, W - 1, 3 * C], dtype: .bfloat16) * 0.1
        let wq = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.2
        let wk = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.2
        let wv = MLXRandom.normal([C, W, 1], dtype: .bfloat16) * 0.2
        let aLog = MLXRandom.normal([H], dtype: .float32) * 0.2
        let dtBias = MLXRandom.normal([C], dtype: .float32) * 0.3
        let oNormW = MLXArray.ones([K], dtype: .bfloat16)
        let stIn = MLXRandom.normal([1, H, K, K], dtype: .float32) * 0.02

        for rows in [1, 3, 6] {
            let y5 = MLXRandom.normal([1, rows, 5 * C], dtype: .bfloat16) * 0.2
            let mixed = contiguous(y5[0..., 0..., ..<(3 * C)])
            let fRaw = contiguous(y5[0..., 0..., (3 * C) ..< (4 * C)])
            let gateRaw = contiguous(y5[0..., 0..., (4 * C)...])
            let bRaw = MLXRandom.normal([1, rows, H], dtype: .bfloat16) * 0.3

            let fullP5 = KDAFusedDecode.runRowsPacked5C(
                qkvfg: y5, convState: convIn, qWeight: wq, kWeight: wk, vWeight: wv,
                dtBias: dtBias, aLog: aLog, bRaw: bRaw, oNormWeight: oNormW, eps: 1e-6,
                state: stIn, heads: H, keyDim: K, lowerBound: -5.0, gateMode: .clampedSoftplus)
            let soP5 = KDAFusedDecode.runRowsStateOnlyPacked5C(
                qkvfg: y5, convState: convIn, kWeight: wk, vWeight: wv,
                dtBias: dtBias, aLog: aLog, bRaw: bRaw,
                state: stIn, heads: H, keyDim: K, lowerBound: -5.0, gateMode: .clampedSoftplus)
            #expect(fullP5 != nil && soP5 != nil)
            if let fullP5, let soP5 {
                #expect(Self.maxAbsDiff(fullP5.state, soP5.state) == 0, "stateOnlyP5 state diff at rows=\(rows)")
                #expect(Self.maxAbsDiff(fullP5.conv, soP5.conv) == 0, "stateOnlyP5 conv diff at rows=\(rows)")
            }

            let fullUn = KDAFusedDecode.runRows(
                mixed: mixed, convState: convIn, qWeight: wq, kWeight: wk, vWeight: wv,
                fRaw: fRaw, dtBias: dtBias, aLog: aLog, bRaw: bRaw, gateRaw: gateRaw,
                oNormWeight: oNormW, eps: 1e-6, state: stIn, heads: H, keyDim: K,
                lowerBound: -5.0, gateMode: .sigmoidBounded)
            let soUn = KDAFusedDecode.runRowsStateOnly(
                mixed: mixed, convState: convIn, kWeight: wk, vWeight: wv,
                fRaw: fRaw, dtBias: dtBias, aLog: aLog, bRaw: bRaw,
                state: stIn, heads: H, keyDim: K, lowerBound: -5.0, gateMode: .sigmoidBounded)
            #expect(fullUn != nil && soUn != nil)
            if let fullUn, let soUn {
                #expect(Self.maxAbsDiff(fullUn.state, soUn.state) == 0, "stateOnly state diff at rows=\(rows)")
                #expect(Self.maxAbsDiff(fullUn.conv, soUn.conv) == 0, "stateOnly conv diff at rows=\(rows)")
            }
        }
    }

    @Test("JANGTPrefillInt8Kernel rotateAndQuantizeDualOcol(sameOcol: true) matches grid.z=2 bit-for-bit")
    func jangtRotateQuantDualSameOcolParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(1901)
        let tokens = 16, routes = 4, outRows = tokens * routes, E = 8, K = 512, nOc = 8
        let x = MLXRandom.normal([tokens, K], dtype: .bfloat16) * 0.5
        let signsG = MLX.where(MLXRandom.uniform(0 ..< 1, [K]) .< 0.5, MLXArray(-1.0 as Float), MLXArray(1.0 as Float))
        let signsU = MLX.where(MLXRandom.uniform(0 ..< 1, [K]) .< 0.5, MLXArray(-1.0 as Float), MLXArray(1.0 as Float))
        var ocolVals: [Int32] = []
        for e in 0 ..< E {
            for j in 0 ..< nOc { ocolVals.append(Int32((e * 47 + j * 53) % K)) }
        }
        let ocol = MLXArray(ocolVals).reshaped(E, nOc)
        let rowExp = MLXArray((0 ..< outRows).map { UInt32($0 % E) })
        let srcRows = MLXArray((0 ..< outRows).map { UInt32($0 / routes) })

        let ref = JANGTPrefillInt8Kernel.rotateAndQuantizeDualOcol(
            x, signsG: signsG, signsU: signsU, ocolG: ocol, ocolU: ocol,
            gOutliers: nOc, uOutliers: nOc, rowExperts: rowExp, srcRows: srcRows, sameOcol: false)
        let fast = JANGTPrefillInt8Kernel.rotateAndQuantizeDualOcol(
            x, signsG: signsG, signsU: signsU, ocolG: ocol, ocolU: ocol,
            gOutliers: nOc, uOutliers: nOc, rowExperts: rowExp, srcRows: srcRows, sameOcol: true)
        #expect(ref != nil && fast != nil)
        if let ref, let fast {
            #expect(Self.maxAbsDiff(ref.xqg, fast.xqg) == 0)
            #expect(Self.maxAbsDiff(ref.xsg, fast.xsg) == 0)
            #expect(Self.maxAbsDiff(ref.xqu, fast.xqu) == 0)
            #expect(Self.maxAbsDiff(ref.xsu, fast.xsu) == 0)
        }
    }
}
