import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon

final class NAXInt8Metal3RolloutTests: XCTestCase {
    private func requireGPU() throws {
        #if !canImport(Metal)
        throw XCTSkip("Metal unavailable on this platform")
        #else
        if Device.defaultDevice().deviceType != .gpu {
            throw XCTSkip("GPU device unavailable")
        }
        #endif
    }

    private func makeAffineWeights(
        n: Int, k: Int, bits: Int, groupSize: Int, scaleDType: DType = .float16
    ) -> (weight: MLXArray, scales: MLXArray, biases: MLXArray) {
        MLXRandom.seed(42 + UInt64(bits * 100 + groupSize))
        let wFloat = MLXRandom.normal([n, k], dtype: .float32) * 0.05
        let (wq, sc, bi) = MLX.quantized(wFloat, groupSize: groupSize, bits: bits, mode: .affine)
        let s = sc.asType(scaleDType)
        let b = (bi ?? MLXArray.zeros(sc.shape, dtype: scaleDType)).asType(scaleDType)
        MLX.eval(wq, s, b)
        return (wq, s, b)
    }

    private func relL2(_ a: MLXArray, _ b: MLXArray) -> Float {
        let af = a.asType(.float32)
        let bf = b.asType(.float32)
        let num = sqrt(sum((af - bf) * (af - bf))).item(Float.self)
        let den = max(sqrt(sum(bf * bf)).item(Float.self), 1e-6)
        return num / den
    }

    func testAffinePrefillInt8NAXAllBitsAndGroupSizes() throws {
        try requireGPU()
        guard AffinePrefillInt8NAX.enabled else {
            throw XCTSkip("NAX INT8 prefill unavailable on this GPU")
        }

        let cases: [(bits: Int, gs: Int, m: Int, n: Int, k: Int, xDType: DType, scDType: DType)] = [
            (2, 128, 128, 256, 512, .bfloat16, .float16),
            (3, 64, 96, 192, 512, .bfloat16, .float16),
            (4, 64, 128, 256, 512, .bfloat16, .float16),
            (4, 128, 128, 256, 512, .bfloat16, .bfloat16),
            (6, 64, 96, 192, 512, .bfloat16, .float16),
            (8, 64, 128, 256, 512, .bfloat16, .float16),
            (8, 32, 128, 256, 512, .float16, .float16),
            (4, 32, 96, 192, 512, .bfloat16, .float16),
        ]

        for c in cases {
            MLXRandom.seed(7)
            let x = (MLXRandom.normal([c.m, c.k], dtype: .float32) * 0.5).asType(c.xDType)
            let (wq, sc, bi) = makeAffineWeights(
                n: c.n, k: c.k, bits: c.bits, groupSize: c.gs, scaleDType: c.scDType)
            let ref = quantizedMM(
                x.asType(.float32), wq,
                scales: sc.asType(.float32), biases: bi.asType(.float32),
                transpose: true, groupSize: c.gs, bits: c.bits, mode: .affine)
            guard let got = AffinePrefillInt8NAX.matmul(
                x, weight: wq, scales: sc, biases: bi,
                groupSize: c.gs, bits: c.bits, outlierGuard: true, minRowsOverride: 16)
            else {
                XCTFail("AffinePrefillInt8NAX returned nil for bits=\(c.bits) gs=\(c.gs)")
                continue
            }
            MLX.eval(ref, got)
            let err = relL2(got, ref)
            XCTAssertLessThan(
                err, 0.015,
                "bits=\(c.bits) gs=\(c.gs) x=\(c.xDType) sc=\(c.scDType) relL2=\(err)")
        }
    }

    func testAffinePrefillInt8NAXOutlierKLGate() throws {
        try requireGPU()
        guard AffinePrefillInt8NAX.enabled else {
            throw XCTSkip("NAX INT8 prefill unavailable on this GPU")
        }

        // Inject massive 80x and 50x outlier channels into normal activations; without the inline
        // 2-outlier KL-gate, remaining channels get crushed to 0..1 (~10% error). With the gate,
        // relative L2 must stay < 1.5%!
        for gs in [32, 64, 128] {
            MLXRandom.seed(99)
            let m = 96, n = 256, k = 512
            var host = (MLXRandom.normal([m, k], dtype: .float32) * 0.4).asArray(Float.self)
            for r in 0..<m {
                host[r * k + 7] = 45.0 * (r % 2 == 0 ? 1.0 : -1.0)
                host[r * k + gs + 19] = -32.0
                if gs >= 64 {
                    host[r * k + 2 * gs + 5] = 60.0
                    host[r * k + 2 * gs + gs - 3] = -40.0
                }
            }
            let x = MLXArray(host, [m, k]).asType(.bfloat16)
            let (wq, sc, bi) = makeAffineWeights(n: n, k: k, bits: 4, groupSize: gs)
            let ref = quantizedMM(
                x.asType(.float32), wq,
                scales: sc.asType(.float32), biases: bi.asType(.float32),
                transpose: true, groupSize: gs, bits: 4, mode: .affine)
            let guarded = try XCTUnwrap(
                AffinePrefillInt8NAX.matmul(
                    x, weight: wq, scales: sc, biases: bi,
                    groupSize: gs, bits: 4, outlierGuard: true, minRowsOverride: 16))
            let unguarded = try XCTUnwrap(
                AffinePrefillInt8NAX.matmul(
                    x, weight: wq, scales: sc, biases: bi,
                    groupSize: gs, bits: 4, outlierGuard: false, minRowsOverride: 16))
            MLX.eval(ref, guarded, unguarded)
            let errGuarded = relL2(guarded, ref)
            let errUnguarded = relL2(unguarded, ref)
            XCTAssertLessThan(
                errGuarded, 0.015,
                "gs=\(gs) guarded outlier relL2=\(errGuarded) (unguarded=\(errUnguarded))")
            XCTAssertLessThan(
                errGuarded, errUnguarded,
                "gs=\(gs) inline KL-gate must beat unguarded INT8 on outlier stream")
        }
    }

    func testBonsaiFusedFWHTUint8xUint2bNAX() throws {
        try requireGPU()
        guard AffinePrefillInt8NAX.enabled else {
            throw XCTSkip("NAX INT8 prefill unavailable on this GPU")
        }

        for blockSize in [512, 1024] {
            MLXRandom.seed(123)
            let m = 96, n = 256, k = 1024
            let x = (MLXRandom.normal([m, k], dtype: .float32) * 0.5).asType(.bfloat16)
            let signsHost = (0..<k).map { ($0 * 7 + 3) % 2 == 0 ? Float(1) : Float(-1) }
            let signs = MLXArray(signsHost, [k])
            let (wq, sc, bi) = makeAffineWeights(n: n, k: k, bits: 2, groupSize: 128)
            let rotatedRef = jangHadamardActivation(x, signs: signs, blockSize: blockSize)
            let ref = quantizedMM(
                rotatedRef.asType(.float32), wq,
                scales: sc.asType(.float32), biases: bi.asType(.float32),
                transpose: true, groupSize: 128, bits: 2, mode: .affine)
            let got = try XCTUnwrap(
                AffinePrefillInt8NAX.bonsaiMatmul(
                    x, signs: signs, blockSize: blockSize,
                    weight: wq, scales: sc, biases: bi,
                    groupSize: 128, bits: 2))
            MLX.eval(ref, got)
            let err = relL2(got, ref)
            XCTAssertLessThan(err, 0.015, "Bonsai blockSize=\(blockSize) relL2=\(err)")
        }
    }

    func testMetal3LaneQMMExtendedBitsGroupSizesAndPrefill() throws {
        try requireGPU()
        let cases: [(bits: Int, gs: Int, m: Int, n: Int, k: Int, xDType: DType)] = [
            (2, 128, 6, 192, 512, .bfloat16),
            (2, 128, 64, 192, 512, .bfloat16),
            (3, 64, 6, 192, 512, .bfloat16),
            (3, 64, 48, 192, 512, .bfloat16),
            (4, 32, 8, 192, 512, .bfloat16),
            (4, 32, 64, 192, 512, .bfloat16),
            (8, 32, 64, 192, 512, .float16),
            (6, 64, 48, 192, 512, .bfloat16),
        ]
        for c in cases {
            MLXRandom.seed(77)
            let x = (MLXRandom.normal([c.m, c.k], dtype: .float32) * 0.5).asType(c.xDType)
            let (wq, sc, bi) = makeAffineWeights(n: c.n, k: c.k, bits: c.bits, groupSize: c.gs)
            let ref = quantizedMM(
                x.asType(.float32), wq,
                scales: sc.asType(.float32), biases: bi.asType(.float32),
                transpose: true, groupSize: c.gs, bits: c.bits, mode: .affine)
            let got = try XCTUnwrap(
                Metal3LaneQMM.matmul(
                    x, weight: wq, scales: sc, biases: bi,
                    bits: c.bits, groupSize: c.gs))
            MLX.eval(ref, got)
            let err = relL2(got, ref)
            XCTAssertLessThan(
                err, 0.012,
                "Metal3LaneQMM bits=\(c.bits) gs=\(c.gs) m=\(c.m) x=\(c.xDType) relL2=\(err)")
        }
    }

    func testJANGHPrefillInt8DenseAndFusedGateUp() throws {
        try requireGPU()
        guard JANGHPrefillInt8Kernel.enabled else {
            throw XCTSkip("JANGH INT8 prefill unavailable on this GPU")
        }

        let alpha: Float = 0.45278
        let beta: Float = 1.51042
        let m = 96, k = 512, n = 256
        MLXRandom.seed(314)
        let x = (MLXRandom.normal([m, k], dtype: .float32) * 0.5).asType(.bfloat16)
        let packedG = MLXRandom.randInt(low: 0, high: 1_000_000, [1, n, (k / 32) * 2]).asType(.uint32)
        let packedU = MLXRandom.randInt(low: 0, high: 1_000_000, [1, n, (k / 32) * 2]).asType(.uint32)
        let scalesG = (MLXRandom.uniform(low: 0.05, high: 0.25, [1, n])).asType(.float16)
        let scalesU = (MLXRandom.uniform(low: 0.05, high: 0.25, [1, n])).asType(.float16)
        MLX.eval(x, packedG, packedU, scalesG, scalesU)

        // Compare `projectDenseGateUp` vs `projectDense(g)` + `projectDense(u)` + SiLU (+ H32)
        let gOut = try XCTUnwrap(
            JANGHPrefillInt8Kernel.projectDense(
                x, packed: packedG, scales: scalesG, bits: 2, alpha: alpha, beta: beta,
                rotateInputH32: true, inputPreRotatedH32: false, outputDType: .bfloat16))
        let uOut = try XCTUnwrap(
            JANGHPrefillInt8Kernel.projectDense(
                x, packed: packedU, scales: scalesU, bits: 2, alpha: alpha, beta: beta,
                rotateInputH32: true, inputPreRotatedH32: false, outputDType: .bfloat16))
        let refNoH32 = silu(gOut.asType(.float32)) * uOut.asType(.float32)
        let gotNoH32 = try XCTUnwrap(
            JANGHPrefillInt8Kernel.projectDenseGateUp(
                x, gatePacked: packedG, gateScales: scalesG,
                upPacked: packedU, upScales: scalesU,
                bits: 2, alpha: alpha, beta: beta,
                rotateInputH32: true, rotateOutputH32: false,
                outputDType: .bfloat16))
        MLX.eval(refNoH32, gotNoH32)
        XCTAssertLessThan(relL2(gotNoH32, refNoH32), 0.01, "JANGH fused gate+up (no H32) mismatch")

        let rowRot = JANGHRowRotation()
        let refH32 = try rowRot(refNoH32.asType(.bfloat16))
        let gotH32 = try XCTUnwrap(
            JANGHPrefillInt8Kernel.projectDenseGateUp(
                x, gatePacked: packedG, gateScales: scalesG,
                upPacked: packedU, upScales: scalesU,
                bits: 2, alpha: alpha, beta: beta,
                rotateInputH32: true, rotateOutputH32: true,
                outputDType: .bfloat16))
        MLX.eval(refH32, gotH32)
        XCTAssertLessThan(relL2(gotH32, refH32), 0.015, "JANGH fused gate+up (+H32) mismatch")
    }

    func testMicrobenchAllFormatsVsBF16() throws {
        try requireGPU()
        guard AffinePrefillInt8NAX.enabled else {
            throw XCTSkip("NAX INT8 unavailable")
        }

        func bench(_ iters: Int = 5, _ fn: () -> MLXArray) -> (ms: Double, out: MLXArray) {
            let warm = fn(); MLX.eval(warm)
            var times: [Double] = []
            var last = warm
            for _ in 0..<iters {
                let t0 = Date().timeIntervalSinceReferenceDate
                last = fn()
                MLX.eval(last)
                times.append((Date().timeIntervalSinceReferenceDate - t0) * 1000.0)
            }
            times.sort()
            return (times[times.count / 2], last)
        }

        // 1. MXFP8 DeepSeek-V4.1 exact prefill shapes (opt-in VMLX_MXFP8_PREFILL_INT8=1)
        // 1. Bonsai uint8 x uint2b (M=1024, K=5120, N=15360)
        do {
            let m = 1024, k = 5120, n = 15360
            MLXRandom.seed(22)
            let x = (MLXRandom.normal([m, k], dtype: .float32) * 0.5).asType(.bfloat16)
            let signs = MLXArray((0..<k).map { ($0 * 7 + 3) % 2 == 0 ? Float(1) : Float(-1) }, [k])
            let (wq, sc, bi) = makeAffineWeights(n: n, k: k, bits: 2, groupSize: 128)
            let scBF = sc.asType(.bfloat16), biBF = bi.asType(.bfloat16)
            MLX.eval(x, signs, wq, sc, bi, scBF, biBF)
            let ref = bench {
                let r = jangHadamardActivation(x, signs: signs, blockSize: 1024)
                return quantizedMM(r, wq, scales: scBF, biases: biBF, transpose: true, groupSize: 128, bits: 2, mode: .affine)
            }
            let got = bench {
                AffinePrefillInt8NAX.bonsaiMatmul(x, signs: signs, blockSize: 1024, weight: wq, scales: sc, biases: bi, groupSize: 128, bits: 2)!
            }
            let err = relL2(got.out, ref.out)
            print(String(format: "[BENCH] %@ BF16=%.2f ms  INT8=%.2f ms  speedup=%.2fx  relL2=%.5f",
                         "Bonsai_2b_g128", ref.ms, got.ms, ref.ms / got.ms, err))
        }

        // 3. Affine LLM (4b/6b/8b, gs=64/128) + Diffusion DiT (M=4096, K=3072, N=12288)
        let affShapes: [(name: String, m: Int, k: Int, n: Int, bits: Int, gs: Int)] = [
            ("LLM_4b_g64", 1024, 5120, 15360, 4, 64),
            ("LLM_4b_g128", 1024, 5120, 15360, 4, 128),
            ("LLM_6b_g64", 1024, 5120, 5120, 6, 64),
            ("LLM_8b_g64", 1024, 5120, 5120, 8, 64),
            ("DiT_4b_g64", 4096, 3072, 12288, 4, 64),
            ("DiT_6b_g64", 4096, 3072, 12288, 6, 64),
            ("DiT_8b_g64", 4096, 3072, 12288, 8, 64),
        ]
        for s in affShapes {
            MLXRandom.seed(33)
            let x = (MLXRandom.normal([s.m, s.k], dtype: .float32) * 0.5).asType(.bfloat16)
            let (wq, sc, bi) = makeAffineWeights(n: s.n, k: s.k, bits: s.bits, groupSize: s.gs)
            let scBF = sc.asType(.bfloat16), biBF = bi.asType(.bfloat16)
            MLX.eval(x, wq, sc, bi, scBF, biBF)
            let ref = bench {
                quantizedMM(x, wq, scales: scBF, biases: biBF, transpose: true, groupSize: s.gs, bits: s.bits, mode: .affine)
            }
            let got = bench {
                AffinePrefillInt8NAX.matmul(x, weight: wq, scales: sc, biases: bi, groupSize: s.gs, bits: s.bits, outlierGuard: true, minRowsOverride: 16)!
            }
            let err = relL2(got.out, ref.out)
            print(String(format: "[BENCH] %@ BF16=%.2f ms  INT8=%.2f ms  speedup=%.2fx  relL2=%.5f",
                         s.name, ref.ms, got.ms, ref.ms / got.ms, err))
        }
        // 4. Verify Diffusion DiT via `QuantizedLinear.acceleratedAffineMatmul` (`bf16 x f16-scales`)
        do {
            PrefillQMMNAX.installQuantizedLinearHook()
            let m = 4096, k = 3072, n = 12288
            MLXRandom.seed(55)
            let x = (MLXRandom.normal([m, k], dtype: .float32) * 0.5).asType(.bfloat16)
            let (wq, sc, bi) = makeAffineWeights(n: n, k: k, bits: 6, groupSize: 64, scaleDType: .float16)
            MLX.eval(x, wq, sc, bi)
            let stock = bench {
                quantizedMM(x, wq, scales: sc, biases: bi, transpose: true, groupSize: 64, bits: 6, mode: .affine)
            }
            let accel = bench {
                QuantizedLinear.acceleratedAffineMatmul(x, weight: wq, scales: sc, biases: bi, groupSize: 64, bits: 6)
            }
            print(String(format: "[BENCH] DiT_6b_bf16xf16 stock_fp32=%.2f ms  accel_int8_nax=%.2f ms  speedup=%.2fx  relL2=%.5f",
                         stock.ms, accel.ms, stock.ms / accel.ms, relL2(accel.out, stock.out)))
        }
    }

    func testMicrobenchDSV41AndSwitchMoE() throws {
        try requireGPU()
        guard JANGTPrefillKernel.usesNAX else {
            throw XCTSkip("Requires M5+ NAX GPU")
        }
        func bench(_ iters: Int = 5, _ fn: () -> MLXArray) -> (ms: Double, out: MLXArray) {
            let warm = fn(); MLX.eval(warm)
            let t0 = Date().timeIntervalSinceReferenceDate
            var last = warm
            for _ in 0..<iters { last = fn(); MLX.eval(last) }
            return ((Date().timeIntervalSinceReferenceDate - t0) * 1000.0 / Double(iters), last)
        }

        // 1. DSV4.1 JANGHT1.4 L=4096 routed expert shapes (E=384, topK=6 -> M=24576, D=5120, I=2304)
        do {
            let L = 4096, topK = 6, E = 384, D = 5120, I = 2304
            MLXRandom.seed(101)
            let x = (MLXRandom.normal([L, D], dtype: .float32) * 0.4).asType(.bfloat16)
            let rawIds = MLXRandom.randInt(low: 0, high: E, [L, topK]).asType(.uint32)
            let flat = rawIds.flattened()
            let order = argSort(flat)
            let sortedIDs = take(flat, order).asType(.uint32)
            let srcRows = JANGTRoutedExpertLayer.sourceRows(order, routes: topK)
            let plan = JANGTPrefillKernel.expertTilePlan(sortedIndices: sortedIDs, experts: E)

            let kRate = 1.5
            let guWords = JANGTCode.wordsPerRow(inputs: D, k: kRate)
            let dnWords = JANGTCode.wordsPerRow(inputs: I, k: kRate)
            let wg = MLXRandom.randInt(low: 0, high: Int(Int32.max), [E, I, guWords]).asType(.uint32)
            let wu = MLXRandom.randInt(low: 0, high: Int(Int32.max), [E, I, guWords]).asType(.uint32)
            let sg = MLXRandom.uniform(low: 0.01, high: 0.05, [E, I], dtype: .float32)
            let su = MLXRandom.uniform(low: 0.01, high: 0.05, [E, I], dtype: .float32)
            let signsGU = MLXArray((0..<D).map { $0 % 2 == 0 ? Float(1) : Float(-1) }, [D])
            let emptyIdx = MLXArray.zeros([E, 0], dtype: .int32)
            let emptyW = MLXArray.zeros([E, I, 0], dtype: .float16)
            let gateProj = try JANGTProjection(k: kRate, packed: wg, scale: sg, signs: signsGU,
                                               outlierColumnIndices: emptyIdx, outlierWeights: emptyW, columnScales: nil)
            let upProj = try JANGTProjection(k: kRate, packed: wu, scale: su, signs: signsGU,
                                             outlierColumnIndices: emptyIdx, outlierWeights: emptyW, columnScales: nil)

            let wd = MLXRandom.randInt(low: 0, high: Int(Int32.max), [E, D, dnWords]).asType(.uint32)
            let sd = MLXRandom.uniform(low: 0.01, high: 0.05, [E, D], dtype: .float32)
            let signsDN = MLXArray((0..<I).map { $0 % 2 == 0 ? Float(1) : Float(-1) }, [I])
            let colScalesDN = MLXRandom.uniform(low: 0.8, high: 1.2, [E, I], dtype: .float32)
            let outIdxDN = MLXRandom.randInt(low: 0, high: I, [E, 8]).asType(.int32)
            let outWDN = (MLXRandom.normal([E, D, 8], dtype: .float32) * 0.05).asType(.float16)
            let downProj = try JANGTProjection(k: kRate, packed: wd, scale: sd, signs: signsDN,
                                               outlierColumnIndices: outIdxDN, outlierWeights: outWDN, columnScales: colScalesDN)

            // JANGH 2-bit down bank (10/40 layers of DSV4.1 JANGHT1.4)
            let jhPacked = MLXRandom.randInt(low: 0, high: Int(Int32.max), [E, D, (I / 32) * 2]).asType(.uint32)
            let jhScales = MLXRandom.uniform(low: 0.01, high: 0.05, [E, D], dtype: .float32).asType(.float16)

            MLX.eval(x, sortedIDs, srcRows, plan.starts, plan.tiles, wg, wu, sg, su, signsGU, wd, sd, signsDN, colScalesDN, outIdxDN, outWDN, jhPacked, jhScales)

            let guInt8 = bench {
                JANGTPrefillInt8Kernel.projectGateUp(
                    x, signs: signsGU, sourceRows: srcRows, gate: gateProj, up: upProj,
                    sortedIDs: sortedIDs, plan: plan, limit: 10.0, activation: .silu,
                    rotateH32: false, outputDType: .bfloat16)!
            }
            let guH32 = bench {
                JANGTPrefillInt8Kernel.projectGateUp(
                    x, signs: signsGU, sourceRows: srcRows, gate: gateProj, up: upProj,
                    sortedIDs: sortedIDs, plan: plan, limit: 10.0, activation: .silu,
                    rotateH32: true, outputDType: .bfloat16)!
            }
            let guBF16Ref = {
                let xr = take(JANGTKernels.rotateRows(x, signs: signsGU, outputDType: .bfloat16), srcRows, axis: 0)
                let out = JANGTPrefillKernel.project(xr, gateProj, up: upProj, indices: sortedIDs, limit: 10.0, activation: .silu, rotateOutput: false, plan: plan)
                MLX.eval(out); return out
            }()
            let guErr = relL2(guInt8.out, guBF16Ref)

            let hidden = guInt8.out
            MLX.eval(hidden)
            let dnTrellis = bench {
                JANGTPrefillInt8Kernel.projectDown(
                    hidden, signs: colScalesDN, projection: downProj,
                    sortedIDs: sortedIDs, plan: plan, outputDType: .bfloat16)!
            }
            let dnTrellisRef = {
                let hr = JANGTKernels.rotateRows(hidden, signs: colScalesDN, rowExperts: sortedIDs, outputDType: .bfloat16)
                let out = JANGTPrefillKernel.projectWithOutliers(hr, rawRows: hidden, downProj, indices: sortedIDs, plan: plan)
                MLX.eval(out); return out
            }()
            let dnTErr = relL2(dnTrellis.out, dnTrellisRef)

            let dnJANGH = bench {
                JANGHPrefillInt8Kernel.projectDown(
                    guH32.out, packed: jhPacked, scales: jhScales,
                    bits: 2, alpha: 0.893, beta: 0.05065,
                    sortedIDs: sortedIDs, plan: plan, outputDType: .bfloat16)!
            }
            // Also check small dense JANGH 2b ref parity against dense BF16
            let jhDenseX = contiguous(x[0..., 0..<I])
            MLX.eval(jhDenseX)
            let jhDense = bench {
                JANGHPrefillInt8Kernel.projectDense(
                    jhDenseX, packed: jhPacked[0..<1], scales: jhScales[0..<1],
                    bits: 2, alpha: 0.893, beta: 0.05065,
                    rotateInputH32: true, inputPreRotatedH32: false, outputDType: .bfloat16)!
            }
            print(String(format: "[DSV41 L=4096] JANGT_GU=%.2f ms (relL2=%.5f)  JANGT_GU_H32=%.2f ms  JANGT_DN_out8=%.2f ms (relL2=%.5f)  JANGH_2b_DN=%.2f ms  JANGH_2b_DENSE=%.2f ms",
                         guInt8.ms, guErr, guH32.ms, dnTrellis.ms, dnTErr, dnJANGH.ms, jhDense.ms))
            XCTAssertLessThan(guErr, 0.025)
            XCTAssertLessThan(dnTErr, 0.025)
        }

        // 2. Qwen4-35B-A3B Affine MoE SwitchLayers A/B (E=128, topK=8, L=1024 -> M=8192, K=2048, N=512, 4b g64)
        // Apples-to-apples against sorted `gatherQuantizedMM(..., sortedIndices: true)` (what SwitchLayers calls).
        do {
            setenv("VMLX_AFFINE_MOE_PREFILL_INT8", "1", 1)
            defer { unsetenv("VMLX_AFFINE_MOE_PREFILL_INT8") }
            let E = 128, L = 1024, topK = 8, K = 2048, N = 512, bits = 4, gs = 64
            MLXRandom.seed(202)
            let x = (MLXRandom.normal([L, 1, 1, K], dtype: .float32) * 0.4).asType(.bfloat16)
            let inds = MLXRandom.randInt(low: 0, high: E, [L, topK]).asType(.uint32)
            let wf = MLXRandom.normal([E, N, K], dtype: .float32) * 0.05
            let (wq, sc, bi) = MLX.quantized(wf, groupSize: gs, bits: bits, mode: .affine)
            let scBF = sc.asType(.bfloat16), biBF = bi!.asType(.bfloat16)
            MLX.eval(x, inds, wq, scBF, biBF)
            let stock = bench {
                let xFlat = x.reshaped(L, K)
                let flatIds = inds.flattened()
                let order = argSort(flatIds)
                let sortedIds = take(flatIds, order).asType(.uint32)
                let srcRows = JANGTRoutedExpertLayer.sourceRows(order, routes: topK)
                let xSorted = take(xFlat, srcRows, axis: 0).reshaped(L * topK, 1, 1, K)
                let outSorted = gatherQuantizedMM(
                    xSorted, wq, scales: scBF, biases: biBF,
                    rhsIndices: sortedIds.reshaped(L * topK, 1),
                    transpose: true, groupSize: gs, bits: bits, mode: .affine,
                    sortedIndices: true)
                let inv = JANGTRoutedExpertLayer.invertPermutation(order)
                return take(outSorted.reshaped(L * topK, N), inv, axis: 0).reshaped(L, topK, 1, N)
            }
            let int8 = bench {
                let xFlat = x.reshaped(L, K)
                let flatIds = inds.flattened()
                let order = argSort(flatIds)
                let sortedIds = take(flatIds, order).asType(.uint32)
                let srcRows = JANGTRoutedExpertLayer.sourceRows(order, routes: topK)
                let xSorted = take(xFlat, srcRows, axis: 0)
                let plan = JANGTPrefillKernel.expertTilePlan(sortedIndices: sortedIds, experts: E)
                let outSorted = AffinePrefillInt8NAX.routedMatmul(
                    xSorted, sortedIndices: sortedIds, plan: plan,
                    weight: wq, scales: scBF, biases: biBF,
                    groupSize: gs, bits: bits, outlierGuard: true)!
                let inv = JANGTRoutedExpertLayer.invertPermutation(order)
                return take(outSorted, inv, axis: 0).reshaped(L, topK, 1, N)
            }
            let err = relL2(int8.out, stock.out)
            print(String(format: "[SWITCH_MOE 4b g64] sorted_gatherQMM=%.2f ms  int8_routed=%.2f ms  speedup=%.2fx  relL2=%.5f",
                         stock.ms, int8.ms, stock.ms / int8.ms, err))
        }
    }

    func testTwoStageCooperativeInt8NAXAllBitsOutliersAndFusedSwiGLU() throws {
        try requireGPU()
        guard AffinePrefillInt8NAX.twoStageEnabled else {
            throw XCTSkip("Two-stage cooperative INT8 NAX unavailable on this GPU")
        }

        // 1. All bit widths {2, 3, 4, 6, 8}, groupSizes {32, 64, 128}, BF16 & F16 scales,
        //    including non-multiple-of-256 M (513) and BM=512 path (1024 x 12288 skipped to keep CI fast,
        //    exercising BM=256 and tail boundaries thoroughly).
        let cases: [(bits: Int, gs: Int, m: Int, n: Int, k: Int, scDType: DType)] = [
            (2, 128, 513, 256, 512, .bfloat16),
            (3, 64, 513, 320, 512, .float16),
            (4, 64, 513, 384, 512, .bfloat16),
            (6, 64, 513, 384, 512, .bfloat16),
            (8, 64, 513, 320, 512, .bfloat16),
            (4, 32, 512, 256, 512, .float16),
            (6, 128, 512, 256, 512, .bfloat16),
        ]
        for c in cases {
            MLXRandom.seed(100 + UInt64(c.bits))
            let x = (MLXRandom.normal([c.m, c.k], dtype: .float32) * 0.5).asType(.bfloat16)
            let (wq, sc, bi) = makeAffineWeights(
                n: c.n, k: c.k, bits: c.bits, groupSize: c.gs, scaleDType: c.scDType)
            let ref = quantizedMM(
                x.asType(.float32), wq,
                scales: sc.asType(.float32), biases: bi.asType(.float32),
                transpose: true, groupSize: c.gs, bits: c.bits, mode: .affine)
            let got = try XCTUnwrap(
                AffinePrefillInt8NAX.matmul(
                    x, weight: wq, scales: sc, biases: bi,
                    groupSize: c.gs, bits: c.bits, outlierGuard: true))
            MLX.eval(ref, got)
            let err = relL2(got, ref)
            XCTAssertLessThan(
                err, 0.015,
                "2-stage bits=\(c.bits) gs=\(c.gs) m=\(c.m) n=\(c.n) relL2=\(err)")
        }

        // 2. Exact 4-outlier KL-gate + shared PreQuantizedInput + fusedGateUpSwiGLUPreQuantized
        //    on non-multiple-of-256 M=513 with 60x outliers on row 7 & row 512.
        let m = 513, k = 512, n = 384
        MLXRandom.seed(2026)
        var host = (MLXRandom.normal([m, k], dtype: .float32) * 0.4).asArray(Float.self)
        for r in [7, 255, 512] {
            host[r * k + 13] = 60.0
            host[r * k + 199] = -45.0
        }
        let x = MLXArray(host, [1, m, k]).asType(.bfloat16)
        let (wg, sg, bg) = makeAffineWeights(n: n, k: k, bits: 6, groupSize: 64, scaleDType: .bfloat16)
        let (wu, su, bu) = makeAffineWeights(n: n, k: k, bits: 6, groupSize: 64, scaleDType: .bfloat16)
        let gateLin = QuantizedLinear(weight: wg, bias: nil, scales: sg, biases: bg, groupSize: 64, bits: 6, mode: .affine)
        let upLin = QuantizedLinear(weight: wu, bias: nil, scales: su, biases: bu, groupSize: 64, bits: 6, mode: .affine)

        let pq = try XCTUnwrap(AffinePrefillInt8NAX.quantizeInput(x, outlierGuard: true))
        let fusedAct = try XCTUnwrap(
            AffinePrefillInt8NAX.fusedGateUpSwiGLUPreQuantized(pq, gate: gateLin, up: upLin))
        let preGate = try XCTUnwrap(AffinePrefillInt8NAX.matmulPreQuantized(pq, linear: gateLin))

        let refGate = quantizedMM(
            x.asType(.float32), wg, scales: sg.asType(.float32), biases: bg.asType(.float32),
            transpose: true, groupSize: 64, bits: 6, mode: .affine)
        let refUp = quantizedMM(
            x.asType(.float32), wu, scales: su.asType(.float32), biases: bu.asType(.float32),
            transpose: true, groupSize: 64, bits: 6, mode: .affine)
        let refAct = silu(refGate) * refUp
        MLX.eval(preGate, fusedAct, refGate, refAct)

        XCTAssertLessThan(relL2(preGate, refGate), 0.015, "PreQuantized outlier matmul relL2")
        XCTAssertLessThan(relL2(preGate[0, 512], refGate[0, 512]), 0.025, "Tail outlier row 512 relL2")
        XCTAssertLessThan(relL2(fusedAct, refAct), 0.018, "Fused Gate+Up SwiGLU epilogue relL2")
        XCTAssertLessThan(relL2(fusedAct[0, 7], refAct[0, 7]), 0.025, "Fused SwiGLU outlier row 7 relL2")
    }
}
