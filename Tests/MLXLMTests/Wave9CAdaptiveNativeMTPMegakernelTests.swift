import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Wave 9C Adaptive Native MTP Megakernels", .serialized)
struct Wave9CAdaptiveNativeMTPMegakernelTests {

    @Test("Qwen4ExpHCMegakernel rowExact multi-row matches M=1 AR bitwise (BF16 & Q8)")
    func qwen4ExpHCMegakernelRowExactParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(90210)
        let hc = 4
        let h = 256
        let r = 64
        let w = hc * h

        // BF16 weights
        let downW = (MLXRandom.normal([r, w]) * 0.04).asType(.bfloat16)
        let upW = (MLXRandom.normal([w, r]) * 0.04).asType(.bfloat16)
        let injW = (MLXRandom.normal([hc, w]) * 0.04).asType(.bfloat16)
        MLX.eval(downW, upW, injW)

        // Q8 affine weights (groupSize = 64, F16 and BF16 scales)
        func makeQ8(_ weight: MLXArray, scalesDType: DType) -> QuantizedLinear {
            let lin = Linear(weight: weight.asType(scalesDType), bias: nil)
            return QuantizedLinear(lin, groupSize: 64, bits: 8, mode: .affine)
        }
        let downQ8F16 = makeQ8(downW, scalesDType: .float16)
        let upQ8F16 = makeQ8(upW, scalesDType: .float16)
        let injQ8F16 = makeQ8(injW, scalesDType: .float16)
        let downQ8BF16 = makeQ8(downW, scalesDType: .bfloat16)
        let upQ8BF16 = makeQ8(upW, scalesDType: .bfloat16)
        let injQ8BF16 = makeQ8(injW, scalesDType: .bfloat16)

        for m in [2, 3, 4, 5, 8] {
            let x = (MLXRandom.normal([1, m, w]) * 0.5).asType(.bfloat16)
            MLX.eval(x)

            for combines in [true, false] {
                // Q8 F16 scales — rowExact must match M=1 bitwise on BOTH NAX & NO_NAX
                let q8Multi = try #require(Qwen4ExpHCMegakernel.callQuantized8(
                    normalized: x, down: downQ8F16, inject: combines ? injQ8F16 : nil,
                    up: upQ8F16, hcCount: hc, hiddenSize: h, rowExact: true))
                var refOuts: [MLXArray] = []
                var refInjs: [MLXArray] = []
                for row in 0 ..< m {
                    let one = try #require(Qwen4ExpHCMegakernel.callQuantized8(
                        normalized: x[0..., row ..< (row + 1), 0...],
                        down: downQ8F16, inject: combines ? injQ8F16 : nil,
                        up: upQ8F16, hcCount: hc, hiddenSize: h, rowExact: true))
                    refOuts.append(one.0)
                    if let inj = one.1 { refInjs.append(inj) }
                }
                let refOut = concatenated(refOuts, axis: 1)
                let diffOut = abs(q8Multi.0.asType(.float32) - refOut.asType(.float32)).max().item(Float.self)
                #expect(diffOut == 0.0, "Q8 F16 m=\(m) combines=\(combines) maxDiff=\(diffOut)")
                if combines {
                    let refInj = concatenated(refInjs, axis: 1)
                    let diffInj = abs(q8Multi.1!.asType(.float32) - refInj.asType(.float32)).max().item(Float.self)
                    #expect(diffInj == 0.0, "Q8 F16 inj m=\(m) maxDiff=\(diffInj)")
                }

                // Q8 BF16 scales
                let q8BF = try #require(Qwen4ExpHCMegakernel.callQuantized8(
                    normalized: x, down: downQ8BF16, inject: combines ? injQ8BF16 : nil,
                    up: upQ8BF16, hcCount: hc, hiddenSize: h, rowExact: true))
                var refBFOuts: [MLXArray] = []
                for row in 0 ..< m {
                    let one = try #require(Qwen4ExpHCMegakernel.callQuantized8(
                        normalized: x[0..., row ..< (row + 1), 0...],
                        down: downQ8BF16, inject: combines ? injQ8BF16 : nil,
                        up: upQ8BF16, hcCount: hc, hiddenSize: h, rowExact: true))
                    refBFOuts.append(one.0)
                }
                let refBF = concatenated(refBFOuts, axis: 1)
                let diffBF = abs(q8BF.0.asType(.float32) - refBF.asType(.float32)).max().item(Float.self)
                #expect(diffBF == 0.0, "Q8 BF16 m=\(m) combines=\(combines) maxDiff=\(diffBF)")

                // BF16 weights
                let bfMulti = try #require(Qwen4ExpHCMegakernel.call(
                    normalized: x, downWeight: downW, injectWeight: combines ? injW : nil,
                    upWeight: upW, hcCount: hc, hiddenSize: h, rowExact: true))
                var refDenseOuts: [MLXArray] = []
                var refDenseInjs: [MLXArray] = []
                for row in 0 ..< m {
                    let one = try #require(Qwen4ExpHCMegakernel.call(
                        normalized: x[0..., row ..< (row + 1), 0...],
                        downWeight: downW, injectWeight: combines ? injW : nil,
                        upWeight: upW, hcCount: hc, hiddenSize: h, rowExact: true))
                    refDenseOuts.append(one.0)
                    if let inj = one.1 { refDenseInjs.append(inj) }
                }
                let refDense = concatenated(refDenseOuts, axis: 1)
                let diffDense = abs(bfMulti.0.asType(.float32) - refDense.asType(.float32)).max().item(Float.self)
                #expect(diffDense == 0.0, "BF16 m=\(m) combines=\(combines) maxDiff=\(diffDense)")
                if combines {
                    let refDenseInj = concatenated(refDenseInjs, axis: 1)
                    let diffDenseInj = abs(bfMulti.1!.asType(.float32) - refDenseInj.asType(.float32)).max().item(Float.self)
                    #expect(diffDenseInj == 0.0, "BF16 inj m=\(m) maxDiff=\(diffDenseInj)")
                }
            }
        }
    }

    @Test("JANGHFusedGateUpKernel vectorized float4 H32 loads match single-row decode bitwise")
    func janghFusedGateUpFloat4Parity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("wave9c-jangh-f4-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let experts = 8
        let k = 640
        let inter = 128
        let parent = "model.layers.0.mlp.experts"

        for (bits, downRot) in [(2, JANGHFormatContract.Rotation.hadamard32), (2, .none), (4, .hadamard32)] {
            let subDir = dir.appendingPathComponent("b\(bits)_\(downRot.rawValue)")
            try FileManager.default.createDirectory(at: subDir, withIntermediateDirectories: true)
            let gWords = (k * bits) / 32
            let dWords = (inter * bits) / 32
            MLXRandom.seed(UInt64(bits * 100 + (downRot == .hadamard32 ? 1 : 0)))
            let gPackedArr = MLXRandom.randInt(0 ..< 0x7FFF_FFFF, [experts, inter, gWords]).asType(.uint32).asArray(UInt32.self)
            let uPackedArr = MLXRandom.randInt(0 ..< 0x7FFF_FFFF, [experts, inter, gWords]).asType(.uint32).asArray(UInt32.self)
            let dPackedArr = MLXRandom.randInt(0 ..< 0x7FFF_FFFF, [experts, k, dWords]).asType(.uint32).asArray(UInt32.self)
            let gScalesArr = MLXRandom.uniform(low: 0.01, high: 0.25, [experts, inter]).asType(.float16).asArray(Float16.self)
            let uScalesArr = MLXRandom.uniform(low: 0.01, high: 0.25, [experts, inter]).asType(.float16).asArray(Float16.self)
            let dScalesArr = MLXRandom.uniform(low: 0.01, high: 0.25, [experts, k]).asType(.float16).asArray(Float16.self)

            var headers: [String: Any] = [:]
            var map: [String: String] = [:]
            var quant: [String: Any] = [:]
            var dimensions: [String: JANGHTensorIndexPlan.Dimensions] = [:]
            var payload = Data()

            func appendBank(role: String, inDim: Int, outDim: Int, rotation: String, words: [UInt32], scales: [Float16]) {
                let module = parent + "." + role
                quant[module] = ["mode": "jangtq2", "bits": bits, "rotation": rotation]
                dimensions[module] = .init(experts: experts, input: inDim, output: outDim)
                let packedBytes = words.flatMap { v -> [UInt8] in
                    (0 ..< 4).map { UInt8(truncatingIfNeeded: v >> ($0 * 8)) }
                }
                let scaleBytes = scales.flatMap { v -> [UInt8] in
                    [UInt8(truncatingIfNeeded: v.bitPattern), UInt8(truncatingIfNeeded: v.bitPattern >> 8)]
                }
                for (suffix, dtype, shape, bytes) in [
                    ("tq2_packed", "U32", [experts, outDim, (inDim * bits) / 32], packedBytes),
                    ("tq2_scales", "F16", [experts, outDim], scaleBytes),
                ] {
                    let name = module + "." + suffix
                    headers[name] = [
                        "dtype": dtype, "shape": shape,
                        "data_offsets": [payload.count, payload.count + bytes.count],
                    ]
                    map[name] = "model.safetensors"
                    payload.append(contentsOf: bytes)
                }
            }
            appendBank(role: "gate_proj", inDim: k, outDim: inter, rotation: "hadamard32", words: gPackedArr, scales: gScalesArr)
            appendBank(role: "up_proj", inDim: k, outDim: inter, rotation: "hadamard32", words: uPackedArr, scales: uScalesArr)
            appendBank(role: "down_proj", inDim: inter, outDim: k, rotation: downRot.rawValue, words: dPackedArr, scales: dScalesArr)

            var headerData = try JSONSerialization.data(withJSONObject: headers, options: .sortedKeys)
            let padded = ((headerData.count + 8 + 4095) / 4096) * 4096 - 8
            headerData.append(Data(repeating: 0x20, count: padded - headerData.count))
            var hdrLen = UInt64(headerData.count).littleEndian
            var stData = withUnsafeBytes(of: &hdrLen) { Data($0) }
            stData.append(headerData)
            stData.append(payload)
            try stData.write(to: subDir.appendingPathComponent("model.safetensors"))
            try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(
                to: subDir.appendingPathComponent("model.safetensors.index.json"))

            let codebook: [String: Any] = [
                "alpha": 0.9,
                "beta": 0.05,
                "levels": (0 ..< (1 << bits)).map { code -> Double in
                    let u = Double(code) - Double((1 << bits) - 1) / 2.0
                    return u * (0.9 + 0.05 * u * u)
                },
            ]
            let config: [String: Any] = [
                "jangtq": [
                    "version": 2,
                    "packing": "lsb-bitstream",
                    "scale_dtype": "float16",
                    "codebook_family": "odd-cubic",
                    "rotation": "none",
                    "codebooks": [String(bits): codebook],
                ],
                "quantization": quant,
            ]
            let contract = try JANGHFormatContract(configuration: JSONSerialization.data(withJSONObject: config))
            let metadata = try JANGHHeaderAdapter.read(directory: subDir, indexName: "model.safetensors.index.json")
            let banks = try JANGHMappedBanks(directory: subDir, metadata: metadata, contract: contract, dimensions: dimensions)
            let block = try JANGHRoutedDecodeBlock(banks: banks, parentModule: parent, activationLimit: 7.0)

            let x = (MLXRandom.normal([4, k]) * 0.5).asType(.bfloat16)
            let indices = MLXArray([UInt32(0), 1, 2, 3, 0, 4, 5, 6, 1, 2, 7, 0, 3, 5, 6, 7]).reshaped(4, 4)
            let scores = MLXArray(Array(repeating: Float(0.25), count: 16)).reshaped(4, 4)
            let multi = try block(x, indices: indices, scores: scores, outputDType: .bfloat16)
            var singleRows: [MLXArray] = []
            for r in 0 ..< 4 {
                singleRows.append(try block(
                    x[r ..< (r + 1)], indices: indices[r ..< (r + 1)],
                    scores: scores[r ..< (r + 1)], outputDType: .bfloat16))
            }
            let expected = concatenated(singleRows, axis: 0)
            let diff = abs(multi.asType(.float32) - expected.asType(.float32)).max().item(Float.self)
            #expect(diff == 0.0, "JANGH float4 H32 multi vs single row bits=\(bits) rot=\(downRot) diff=\(diff)")
        }
    }

    @Test("NativeMTPDepthChooser clock tracking, monotonic bounds, context buckets & hysteresis")
    func nativeMTPDepthChooserUpgrades() {
        let table = NativeMTPDepthCostTable()
        var chooser = NativeMTPDepthChooser(initialDepth: 1, maximumDepth: 3, costs: table)

        // Warm up depths 1..3 (first timing per depth discarded for kernel compile)
        for d in 1 ... 3 {
            chooser.observe(cycleDepth: d, accepted: d - 1, seconds: 0.050, ceiling: 3, contextOffset: 512)
        }
        // Record steady-state costs at 1.5 GHz: d1=20ms, d2=26ms, d3=30ms
        // Give d2 a poisoned outlier first (45ms) — monotonic bound from d3=30ms must bound d2 <= 30ms!
        chooser.observe(cycleDepth: 1, accepted: 1, seconds: 0.020, ceiling: 3, contextOffset: 512)
        chooser.observe(cycleDepth: 2, accepted: 1, seconds: 0.045, ceiling: 3, contextOffset: 512)
        chooser.observe(cycleDepth: 3, accepted: 1, seconds: 0.030, ceiling: 3, contextOffset: 512)
        let boundedD2 = chooser.effectiveCost(of: 2, ceiling: 3)!
        let d3Cost = chooser.effectiveCost(of: 3, ceiling: 3)!
        #expect(boundedD2 <= d3Cost + 1e-9, "Wider rung d3 must bound narrower rung d2")

        // Simulate 2x thermal slowdown while observing d1 -> shared scale rises, keeping d3/d1 ratio stable
        let ratioBefore = chooser.effectiveCost(of: 3, ceiling: 3)! / chooser.effectiveCost(of: 1, ceiling: 3)!
        for _ in 0 ..< 8 {
            chooser.observe(cycleDepth: 1, accepted: 1, seconds: 0.040, ceiling: 3, contextOffset: 512)
        }
        let ratioAfter = chooser.effectiveCost(of: 3, ceiling: 3)! / chooser.effectiveCost(of: 1, ceiling: 3)!
        #expect(abs(ratioAfter - ratioBefore) < 0.15, "Clock slowdown must preserve relative depth cost ratio")

        // Context bucket switch (512 -> 20000) moves to bucket 2 and explores fresh timing
        chooser.observe(cycleDepth: 1, accepted: 1, seconds: 0.080, ceiling: 3, contextOffset: 20000)
        #expect(chooser.costBucket == 2)
    }
}
