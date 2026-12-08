// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import MLXRandom
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 12 Decode Roofline Kernel Parity Tests", .serialized)
struct Wave12DecodeRooflineKernelTests {
    private static func makeQuantizedSwitchLinear(
        experts: Int,
        inputDims: Int,
        outputDims: Int,
        bits: Int,
        groupSize: Int,
        scaleDType: DType,
        seed: UInt64
    ) -> QuantizedSwitchLinear {
        let key = MLXRandom.key(seed)
        let w = (MLXRandom.normal([experts, outputDims, inputDims], key: key) * 0.04)
            .asType(.bfloat16)
        let base = SwitchLinear(
            inputDims: inputDims,
            outputDims: outputDims,
            numExperts: experts,
            weight: w,
            bias: nil)
        let q = QuantizedSwitchLinear(base, groupSize: groupSize, bits: bits, mode: .affine)
        var params: [String: MLXArray] = ["scales": q.scales.asType(scaleDType)]
        if let b = q.biases {
            params["biases"] = b.asType(scaleDType)
        }
        q.update(parameters: ModuleParameters.unflattened(params))
        MLX.eval(q.weight, q.scales, q.biases ?? q.scales)
        return q
    }

    @Test("directMoEDedupVerify matches eager SwitchGLU across cnt=1..5+, E=256/300, f16/bf16 scales, and clamp")
    func testDirectMoEDedupVerifyParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
            struct Case {
            let experts: Int
            let rows: Int
            let routes: Int
            let inputDim: Int
            let expertDim: Int
            let groupSize: Int
            let scaleDType: DType
            let clamp: Float?
            let forceDuplicateExpert: Bool
        }
        let cases: [Case] = [
            Case(experts: 256, rows: 4, routes: 8, inputDim: 512, expertDim: 512, groupSize: 64, scaleDType: .float16, clamp: nil, forceDuplicateExpert: false),
            Case(experts: 256, rows: 8, routes: 8, inputDim: 512, expertDim: 512, groupSize: 64, scaleDType: .float16, clamp: nil, forceDuplicateExpert: true),
            Case(experts: 300, rows: 12, routes: 8, inputDim: 512, expertDim: 512, groupSize: 128, scaleDType: .bfloat16, clamp: 10.0, forceDuplicateExpert: true),
            Case(experts: 256, rows: 16, routes: 8, inputDim: 512, expertDim: 512, groupSize: 64, scaleDType: .float16, clamp: nil, forceDuplicateExpert: false),
        ]

        for (ci, c) in cases.enumerated() {
            let gate = Self.makeQuantizedSwitchLinear(
                experts: c.experts, inputDims: c.inputDim, outputDims: c.expertDim,
                bits: 4, groupSize: c.groupSize, scaleDType: c.scaleDType, seed: UInt64(100 + ci * 3))
            let up = Self.makeQuantizedSwitchLinear(
                experts: c.experts, inputDims: c.inputDim, outputDims: c.expertDim,
                bits: 4, groupSize: c.groupSize, scaleDType: c.scaleDType, seed: UInt64(101 + ci * 3))
            let down = Self.makeQuantizedSwitchLinear(
                experts: c.experts, inputDims: c.expertDim, outputDims: c.inputDim,
                bits: 4, groupSize: c.groupSize, scaleDType: c.scaleDType, seed: UInt64(102 + ci * 3))

            let x = (MLXRandom.normal([1, c.rows, c.inputDim], key: MLXRandom.key(UInt64(200 + ci))) * 0.5)
                .asType(.bfloat16)
            var rawInds: [UInt32] = []
            rawInds.reserveCapacity(c.rows * c.routes)
            for r in 0 ..< c.rows {
                for k in 0 ..< c.routes {
                    if c.forceDuplicateExpert && k == 0 {
                        // Force 8+ hits on the same expert to test MAX_RUN=4 tile splitting!
                        rawInds.append(UInt32(c.experts - 1))
                    } else if c.forceDuplicateExpert && k == 1 && r < 2 {
                        // Force cnt == 2 specialized path
                        rawInds.append(7)
                    } else if c.forceDuplicateExpert && k == 2 && r < 3 {
                        // Force cnt == 3 path
                        rawInds.append(13)
                    } else {
                        rawInds.append(UInt32((r * 17 + k * 29 + ci * 11) % (c.experts - 1)))
                    }
                }
            }
            let inds = MLXArray(rawInds).reshaped(1, c.rows, c.routes)
            let scores = MLX.softmax(
                MLXRandom.normal([1, c.rows, c.routes], key: MLXRandom.key(UInt64(300 + ci))),
                axis: -1
            ).asType(.bfloat16)

            let directSlots = try #require(
                PrefillQMMNAX.directMoEDedupVerify(
                    x: x, indices: inds, gate: gate, up: up, down: down, swigluLimit: c.clamp))

            // Reference: FP32 dequantized exact SwiGLU + down
            let xExp = MLX.expandedDimensions(x, axes: [-2, -3])
            let gRef = gate(xExp, inds, sortedIndices: false).asType(.float32)
            let uRef = up(xExp, inds, sortedIndices: false).asType(.float32)
            let gClamped = c.clamp.map { MLX.minimum(gRef, MLXArray($0)) } ?? gRef
            let uClamped = c.clamp.map { MLX.clip(uRef, min: MLXArray(-$0), max: MLXArray($0)) } ?? uRef
            let actRef = (MLXNN.silu(gClamped) * uClamped).asType(.bfloat16)
            let downRef = down(actRef, inds, sortedIndices: false).reshaped(c.rows, c.routes, c.inputDim)

            MLX.eval(directSlots, downRef)
            let maxDiff = abs(directSlots.asType(.float32) - downRef.asType(.float32)).max().item(Float.self)
            #expect(maxDiff < 0.08, "case \(ci) directMoEDedupVerify maxDiff=\(maxDiff)")

            // Also verify fusedDirectSlotsSharedGateAdd against separate weighted-sum + sigmoid gate add!
            let shared = (MLXRandom.normal([1, c.rows, c.inputDim], key: MLXRandom.key(UInt64(400 + ci))) * 0.3)
                .asType(.bfloat16)
            let gateW = (MLXRandom.normal([1, c.inputDim], key: MLXRandom.key(UInt64(500 + ci))) * 0.1)
                .asType(.bfloat16)
            let fusedCombined = try #require(
                Qwen35Language.SparseMoeBlock.fusedDirectSlotsSharedGateAdd(
                    downSlots: directSlots,
                    scores: scores,
                    shared: shared,
                    x: x,
                    gateWeight: gateW))
            let refRouted = (directSlots.asType(.float32) * scores.reshaped(c.rows, c.routes, 1).asType(.float32))
                .sum(axis: 1)
                .asType(.bfloat16)
                .reshaped(1, c.rows, c.inputDim)
            let refGate = MLX.matmul(x, gateW.transposed())
            let refCombined = refRouted + (MLX.sigmoid(refGate.asType(.float32)) * shared.asType(.float32)).asType(.bfloat16)
            MLX.eval(fusedCombined, refCombined)
            let combDiff = abs(fusedCombined.asType(.float32) - refCombined.asType(.float32)).max().item(Float.self)
            #expect(combDiff < 0.03, "case \(ci) fusedDirectSlotsSharedGateAdd combDiff=\(combDiff)")
        }
        }
    }

    @Test("Qwen4ExpFusedAffineMoE Q4 fast matches SwitchGLU and preserves bit-exact row independence")
    func testQwen4ExpFusedAffineMoEQ4FastParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
        let experts = 16
        let inputDim = 2048
        let expertDim = 512
        let routes = 8
        let gate = Self.makeQuantizedSwitchLinear(
            experts: experts, inputDims: inputDim, outputDims: expertDim,
            bits: 4, groupSize: 64, scaleDType: .float16, seed: 701)
        let up = Self.makeQuantizedSwitchLinear(
            experts: experts, inputDims: inputDim, outputDims: expertDim,
            bits: 4, groupSize: 64, scaleDType: .float16, seed: 702)
        let down = Self.makeQuantizedSwitchLinear(
            experts: experts, inputDims: expertDim, outputDims: inputDim,
            bits: 4, groupSize: 64, scaleDType: .float16, seed: 703)

        let reducer = try #require(
            Qwen4ExpFusedAffineMoE.makeReducer(gate: gate, up: up, down: down))
        let x2 = (MLXRandom.normal([1, 2, inputDim], key: MLXRandom.key(704)) * 0.3).asType(.bfloat16)
        let inds2 = MLXArray([UInt32(0), 1, 2, 3, 4, 5, 6, 7, 15, 14, 13, 12, 11, 10, 9, 8])
            .reshaped(1, 2, routes)
        let scores2 = MLX.softmax(MLXRandom.normal([1, 2, routes], key: MLXRandom.key(705)), axis: -1)
            .asType(.bfloat16)

        let y2 = try #require(reducer(x2, inds2, scores2))
        let y1Row0 = try #require(reducer(x2[0..., 0..<1, 0...], inds2[0..., 0..<1, 0...], scores2[0..., 0..<1, 0...]))
        let y1Row1 = try #require(reducer(x2[0..., 1..<2, 0...], inds2[0..., 1..<2, 0...], scores2[0..., 1..<2, 0...]))

        // Reference via SwitchGLU
        let xExp = MLX.expandedDimensions(x2, axes: [-2, -3])
        let actRef = (MLXNN.silu(gate(xExp, inds2, sortedIndices: false).asType(.float32))
            * up(xExp, inds2, sortedIndices: false).asType(.float32)).asType(.bfloat16)
        let downRef = down(actRef, inds2, sortedIndices: false).reshaped(1, 2, routes, inputDim)
        let ref = (downRef.asType(.float32) * scores2.asType(.float32)[.ellipsis, .newAxis])
            .sum(axis: -2).asType(.bfloat16)

        MLX.eval(y2, y1Row0, y1Row1, ref)
        // Row-exactness: 2-row verify output must be bit-identical to 1-row AR!
        let row0Exact = abs(y2[0..., 0..<1, 0...].asType(.float32) - y1Row0.asType(.float32)).max().item(Float.self)
        let row1Exact = abs(y2[0..., 1..<2, 0...].asType(.float32) - y1Row1.asType(.float32)).max().item(Float.self)
        #expect(row0Exact == 0, "Row 0 must be bit-identical to R=1 AR, got \(row0Exact)")
        #expect(row1Exact == 0, "Row 1 must be bit-identical to R=1 AR, got \(row1Exact)")

        let maxDiff = abs(y2.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(maxDiff < 0.08, "Q4 fast reducer vs SwitchGLU maxDiff=\(maxDiff)")
        }
    }

    @Test("Q8MultiRowGEMV matmul, dual, and gateUpSwiGLU match FP32 dequantized reference across M=2..4 and f16/bf16 scales")
    func testQ8MultiRowGEMVParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
        for (idx, cfg) in [(512, 130, 126, 64, DType.float16), (512, 256, 128, 128, DType.bfloat16)].enumerated() {
            let (k, n0, n1, gs, sDType) = cfg
            func makeQ8(_ outD: Int, seed: UInt64) -> QuantizedLinear {
                let w = (MLXRandom.normal([outD, k], key: MLXRandom.key(seed)) * 0.05).asType(.bfloat16)
                let (wq, s, b) = MLX.quantized(w, groupSize: gs, bits: 8, mode: .affine)
                return QuantizedLinear(
                    weight: wq, bias: nil,
                    scales: s.asType(sDType), biases: b?.asType(sDType),
                    groupSize: gs, bits: 8, mode: .affine)
            }
            let qA = makeQ8(n0, seed: UInt64(900 + idx * 3))
            let qB = makeQ8(n1, seed: UInt64(901 + idx * 3))
            let qU = makeQ8(n0, seed: UInt64(902 + idx * 3))

            let wA = dequantized(qA.weight, scales: qA.scales, biases: qA.biases, groupSize: gs, bits: 8, mode: .affine).asType(.float32)
            let wB = dequantized(qB.weight, scales: qB.scales, biases: qB.biases, groupSize: gs, bits: 8, mode: .affine).asType(.float32)
            let wU = dequantized(qU.weight, scales: qU.scales, biases: qU.biases, groupSize: gs, bits: 8, mode: .affine).asType(.float32)

            for m in [2, 3, 4] {
                let x = (MLXRandom.normal([1, m, k], key: MLXRandom.key(UInt64(1000 + idx * 20 + m))) * 0.4).asType(.bfloat16)
                let xf = x.asType(.float32)

                let yA = try #require(PrefillQMMNAX.q8MultiRowMatmul(x, weight: qA.weight, scales: qA.scales, biases: qA.biases!, groupSize: gs))
                let refA = matmul(xf, wA.T)

                let (d0, d1) = try #require(PrefillQMMNAX.q8MultiRowDual(x, first: qA, second: qB))
                let refB = matmul(xf, wB.T)

                let yGU = try #require(PrefillQMMNAX.q8MultiRowGateUpSwiGLU(x, gate: qA, up: qU))
                let refGU = MLXNN.silu(refA) * matmul(xf, wU.T)

                MLX.eval(yA, refA, d0, d1, refB, yGU, refGU)
                let diffA = abs(yA.asType(.float32) - refA).max().item(Float.self)
                let diffD0 = abs(d0.asType(.float32) - refA).max().item(Float.self)
                let diffD1 = abs(d1.asType(.float32) - refB).max().item(Float.self)
                let diffGU = abs(yGU.asType(.float32) - refGU).max().item(Float.self)
                #expect(diffA < 0.05, "m=\(m) gs=\(gs) matmul diff=\(diffA)")
                #expect(diffD0 < 0.05, "m=\(m) gs=\(gs) dual0 diff=\(diffD0)")
                #expect(diffD1 < 0.05, "m=\(m) gs=\(gs) dual1 diff=\(diffD1)")
                #expect(diffGU < 0.06, "m=\(m) gs=\(gs) guswiglu diff=\(diffGU)")
            }
        }
        }
    }

    @Test("DFlash2WidthChooser recovers from early low-acceptance w=8 when w=4 saturates")
    func testDFlash2WidthChooserWidensFromNarrowSaturation() {
        let costs = DFlash2WidthCostTable()
        costs.markWarm([1, 4, 8, 12, 16])
        costs.observe(width: 1, seconds: 0.013)
        costs.observe(width: 4, seconds: 0.014)
        costs.observe(width: 8, seconds: 0.016)
        costs.observe(width: 12, seconds: 0.019)
        costs.observe(width: 16, seconds: 0.022)

        var chooser = DFlash2WidthChooser(widths: [1, 4, 8, 12, 16], costs: costs)
        // Early prose at w=8 emits only 2 tokens -> drops to w=4
        for _ in 0 ..< 4 {
            chooser.observe(verifyWidth: 8, tokens: 2, seconds: 0.016, treeKeptRows: [0, 1])
        }
        // Now text switches to easy code: w=4 saturates at 4/4 tokens for 6 cycles!
        for _ in 0 ..< 6 {
            chooser.observe(verifyWidth: 4, tokens: 4, seconds: 0.014, treeKeptRows: [0, 1, 2, 3])
        }
        // Stale w=8 evidence must NOT freeze at 2.0 and starve widening!
        #expect(chooser.expectedTokens(8) > chooser.expectedTokens(4),
                "w=8 expected \(chooser.expectedTokens(8)) must exceed saturated w=4 \(chooser.expectedTokens(4))")
        #expect(chooser.width >= 8, "chooser must widen beyond w=4 when saturated, got \(chooser.width)")
    }

    @Test("DFlash2Kernels.topKWithLSE matches argPartition + logSumExp across bf16/f16/f32 and topK=20/40")
    func testTopKWithLSEParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
        for (idx, cfg) in [(DType.bfloat16, 20, Float(1.0), 4, 248_320), (DType.float16, 40, Float(0.7), 3, 65_536), (DType.float32, 20, Float(1.2), 2, 10_000)].enumerated() {
            let (dtype, k, temp, rows, vocab) = cfg
            let logits = (MLXRandom.normal([1, rows, vocab], key: MLXRandom.key(UInt64(2100 + idx))) * 3.0).asType(dtype)
            let got = try #require(DFlash2Kernels.topKWithLSE(logits: logits, topK: k, inverseTemperature: 1 / temp))

            let x = logits.reshaped(rows, vocab).asType(.float32) * (1 / temp)
            let refIds = argPartition(-x, kth: k - 1, axis: -1)[0..., ..<k]
            let refVals = takeAlong(x, refIds, axis: -1)
            let refLPs = refVals - logSumExp(x, axis: -1, keepDims: true)
            MLX.eval(got.ids, got.logprobs, refIds, refLPs)

            let gotIdArr = got.ids.asArray(Int32.self)
            let gotLPArr = got.logprobs.asArray(Float.self)
            let refIdArr = refIds.asArray(Int32.self)
            let refLPArr = refLPs.asArray(Float.self)
            for r in 0 ..< rows {
                let gotSorted = (0 ..< k).map { (gotLPArr[r * k + $0], gotIdArr[r * k + $0]) }.sorted { $0.0 > $1.0 }
                let refSorted = (0 ..< k).map { (refLPArr[r * k + $0], refIdArr[r * k + $0]) }.sorted { $0.0 > $1.0 }
                // Top-1 ID must match; all K log-probabilities sorted descending must match within 2e-4
                #expect(gotSorted[0].1 == refSorted[0].1, "dtype=\(dtype) k=\(k) row=\(r) top1 id mismatch")
                let maxDiff = zip(gotSorted, refSorted).map { abs($0.0 - $1.0) }.max() ?? 0
                #expect(maxDiff < 2e-4, "dtype=\(dtype) k=\(k) row=\(r) maxLogProbDiff=\(maxDiff)")
            }
        }
        }
    }

    @Test("Wave 13 unsplit 8-SG directMoEDedupVerify matches dequantized reference for cnt=1..11 in bf16 and f16")
    func testWave13UnsplitDirectMoEDedupVerifyParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
            let inputDim = 1024
            let expertDim = 512  // exercises K_STEPS == 1 register-hoisted down kernel when cnt > 4!
            let numExperts = 8
            let rows = 12
            let routes = 2
            for (idx, actDType) in [DType.bfloat16, DType.float16].enumerated() {
                let gDense = (MLXRandom.normal([numExperts, expertDim, inputDim], key: MLXRandom.key(UInt64(3100 + idx))) * 0.08).asType(.float16)
                let uDense = (MLXRandom.normal([numExperts, expertDim, inputDim], key: MLXRandom.key(UInt64(3200 + idx))) * 0.08).asType(.float16)
                let dDense = (MLXRandom.normal([numExperts, inputDim, expertDim], key: MLXRandom.key(UInt64(3300 + idx))) * 0.08).asType(.float16)
                let (gw, gs, gb) = quantized(gDense, groupSize: 64, bits: 4, mode: .affine)
                let (uw, us, ub) = quantized(uDense, groupSize: 64, bits: 4, mode: .affine)
                let (dw, ds, db) = quantized(dDense, groupSize: 64, bits: 4, mode: .affine)
                let gate = QuantizedSwitchLinear(
                    inputDims: inputDim, outputDims: expertDim, numExperts: numExperts,
                    weight: gw, scales: gs, biases: gb, groupSize: 64, bits: 4, mode: .affine)
                let up = QuantizedSwitchLinear(
                    inputDims: inputDim, outputDims: expertDim, numExperts: numExperts,
                    weight: uw, scales: us, biases: ub, groupSize: 64, bits: 4, mode: .affine)
                let down = QuantizedSwitchLinear(
                    inputDims: expertDim, outputDims: inputDim, numExperts: numExperts,
                    weight: dw, scales: ds, biases: db, groupSize: 64, bits: 4, mode: .affine)

                // Concentrate 9 slots on expert 2 (`cnt = 9 > 4`), 2 slots on expert 5 (`cnt = 2`),
                // 1 slot on expert 0 (`cnt = 1`), and 4 slots on expert 7 (`cnt = 4`).
                let rawInds: [UInt32] = [
                    2, 5,  2, 7,  2, 0,  2, 7,  2, 5,  2, 7,
                    2, 3,  2, 7,  2, 4,  6, 3,  6, 4,  6, 1,
                ]
                let inds = MLXArray(rawInds).reshaped(rows, routes)
                let x = (MLXRandom.normal([1, rows, inputDim], key: MLXRandom.key(UInt64(3400 + idx))) * 0.5).asType(actDType)

                let got = try #require(
                    PrefillQMMNAX.directMoEDedupVerify(
                        x: x, indices: inds, gate: gate, up: up, down: down))
                let xExp = MLX.expandedDimensions(x, axes: [-2, -3])
                let inds3D = inds.reshaped(1, rows, routes)
                let gRef = gate(xExp, inds3D, sortedIndices: false).asType(.float32)
                let uRef = up(xExp, inds3D, sortedIndices: false).asType(.float32)
                let actRef = (silu(gRef) * uRef).asType(actDType)
                let ref = down(actRef, inds3D, sortedIndices: false).reshaped(rows, routes, inputDim)
                MLX.eval(got, ref)

                let maxDiff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                let tol: Float = actDType == .bfloat16 ? 0.08 : 0.02
                #expect(got.dtype == actDType)
                #expect(got.shape == [rows, routes, inputDim])
                #expect(maxDiff < tol, "actDType=\(actDType) maxDiff=\(maxDiff)")
            }
        }
    }

    @Test("Wave 13 LaneQuantizedLinear pre-cast BF16 scales/biases matches QuantizedLinear across M=1..32")
    func testWave13LaneQMMPrecastBF16Parity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
            PrefillQMMNAX.installQuantizedLinearHook()
            let k = 512
            let n = 384
            let dense = (MLXRandom.normal([n, k], key: MLXRandom.key(4101)) * 0.05).asType(.float16)
            let q = QuantizedLinear(Linear(weight: dense), groupSize: 64, bits: 8, mode: .affine)
            let lane = LaneQuantizedLinear(
                weight: q.weight, bias: nil, scales: q.scales, biases: q.biases!,
                groupSize: 64, bits: 8, sbt: nil, tiled: false, laneGroup: 64, untiledMinRows: 4,
                scalesBF16: q.scales.asType(.bfloat16),
                biasesBF16: q.biases!.asType(.bfloat16))
            for m in [1, 3, 5, 8, 12, 16, 32] {
                let x = (MLXRandom.normal([1, m, k], key: MLXRandom.key(UInt64(4200 + m))) * 0.5).asType(.bfloat16)
                let got = lane(x)
                let ref = q(x)
                MLX.eval(got, ref)
                let maxDiff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                #expect(got.dtype == .bfloat16)
                if PrefillQMMNAX.isEnabled && m >= 6 {
                    #expect(maxDiff == 0, "m=\(m) pre-cast BF16 must be bit-identical to PrefillQMMNAX, got \(maxDiff)")
                } else {
                    #expect(maxDiff < 0.08, "m=\(m) maxDiff=\(maxDiff)")
                }
            }
        }
    }

    @Test("Wave 15 row-tiled q8MultiRowGateUpSwiGLU matches reference across M=2..16, GS=64/128, and f16/bf16 scales")
    func testWave15Q8MultiRowGateUpSwiGLURowTiledParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
            let k = 2048
            let n = 512
            for (ci, cfg) in [(64, DType.float16), (64, DType.bfloat16), (128, DType.float16)].enumerated() {
                let (gs, scaleDType) = cfg
                let gDense = (MLXRandom.normal([n, k], key: MLXRandom.key(UInt64(5100 + ci))) * 0.04).asType(scaleDType)
                let uDense = (MLXRandom.normal([n, k], key: MLXRandom.key(UInt64(5200 + ci))) * 0.04).asType(scaleDType)
                let qG = QuantizedLinear(Linear(weight: gDense), groupSize: gs, bits: 8, mode: .affine)
                let qU = QuantizedLinear(Linear(weight: uDense), groupSize: gs, bits: 8, mode: .affine)
                let wG = dequantized(qG.weight, scales: qG.scales, biases: qG.biases, groupSize: gs, bits: 8, mode: .affine).asType(.float32)
                let wU = dequantized(qU.weight, scales: qU.scales, biases: qU.biases, groupSize: gs, bits: 8, mode: .affine).asType(.float32)

                for m in [2, 4, 8, 9, 12, 16] {
                    let x = (MLXRandom.normal([1, m, k], key: MLXRandom.key(UInt64(5300 + ci * 32 + m))) * 0.5).asType(.bfloat16)
                    let got = try #require(PrefillQMMNAX.q8MultiRowGateUpSwiGLU(x, gate: qG, up: qU))
                    let xf = x.reshaped(m, k).asType(.float32)
                    let refG = matmul(xf, wG.transposed())
                    let refU = matmul(xf, wU.transposed())
                    let ref = (silu(refG) * refU).asType(.bfloat16).reshaped(1, m, n)
                    MLX.eval(got, ref)
                    let maxDiff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
                    #expect(got.dtype == .bfloat16)
                    #expect(got.shape == [1, m, n])
                    #expect(maxDiff < 0.08, "gs=\(gs) scale=\(scaleDType) m=\(m) maxDiff=\(maxDiff)")
                }
            }
        }
    }

    @Test("Wave 15 directMoEDedupVerify single-pass cnt=5..8 hot-expert reuse matches eager SwitchGLU")
    func testWave15DirectMoESkewedCnt5To8Parity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        try MLXMetalTestLock.withLock {
            let inputDim = 1024
            let expertDim = 512
            let numExperts = 8
            let rows = 13
            let routes = 2  // 26 slots -> expert 0: cnt=5, expert 1: cnt=6, expert 2: cnt=7, expert 3: cnt=8
            let gDense = (MLXRandom.normal([numExperts, expertDim, inputDim], key: MLXRandom.key(6101)) * 0.08).asType(.float16)
            let uDense = (MLXRandom.normal([numExperts, expertDim, inputDim], key: MLXRandom.key(6102)) * 0.08).asType(.float16)
            let dDense = (MLXRandom.normal([numExperts, inputDim, expertDim], key: MLXRandom.key(6103)) * 0.08).asType(.float16)
            let (gw, gs, gb) = quantized(gDense, groupSize: 64, bits: 4, mode: .affine)
            let (uw, us, ub) = quantized(uDense, groupSize: 64, bits: 4, mode: .affine)
            let (dw, ds, db) = quantized(dDense, groupSize: 64, bits: 4, mode: .affine)
            let gate = QuantizedSwitchLinear(
                inputDims: inputDim, outputDims: expertDim, numExperts: numExperts,
                weight: gw, scales: gs, biases: gb, groupSize: 64, bits: 4, mode: .affine)
            let up = QuantizedSwitchLinear(
                inputDims: inputDim, outputDims: expertDim, numExperts: numExperts,
                weight: uw, scales: us, biases: ub, groupSize: 64, bits: 4, mode: .affine)
            let down = QuantizedSwitchLinear(
                inputDims: expertDim, outputDims: inputDim, numExperts: numExperts,
                weight: dw, scales: ds, biases: db, groupSize: 64, bits: 4, mode: .affine)

            let rawInds: [UInt32] = [
                0, 3,  0, 3,  0, 3,  0, 3,  0, 3,
                1, 3,  1, 3,  1, 3,  1, 2,  1, 2,
                1, 2,  2, 2,  2, 2,
            ]
            let inds = MLXArray(rawInds).reshaped(rows, routes)
            let x = (MLXRandom.normal([1, rows, inputDim], key: MLXRandom.key(6104)) * 0.5).asType(.bfloat16)

            let got = try #require(
                PrefillQMMNAX.directMoEDedupVerify(
                    x: x, indices: inds, gate: gate, up: up, down: down))
            let xExp = MLX.expandedDimensions(x, axes: [-2, -3])
            let inds3D = inds.reshaped(1, rows, routes)
            let gRef = gate(xExp, inds3D, sortedIndices: false).asType(.float32)
            let uRef = up(xExp, inds3D, sortedIndices: false).asType(.float32)
            let actRef = (silu(gRef) * uRef).asType(.bfloat16)
            let ref = down(actRef, inds3D, sortedIndices: false).reshaped(rows, routes, inputDim)
            MLX.eval(got, ref)

            let maxDiff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(got.shape == [rows, routes, inputDim])
            #expect(maxDiff < 0.08, "cnt=5..8 maxDiff=\(maxDiff)")
        }
    }
}
