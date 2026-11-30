// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXLLM
@testable import MLXLMCommon
import MLXNN
import Testing

@Suite("FP8 & Mixed FP8+MXFP4 / FP8+NVFP4 Quantization Tests")
struct FP8AndMixedQuantizationTests {

    // MARK: - Synthetic Test Model (Dense Attention + Dense MLP + MoE SwitchGLU)

    private final class MixedTestBlock: Module {
        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "o_proj") var oProj: Linear
        @ModuleInfo(key: "odd_proj") var oddProj: Linear
        @ModuleInfo(key: "switch_mlp") var switchMLP: SwitchGLU

        init(hidden: Int, oddIn: Int, experts: Int, expertHidden: Int) {
            self._qProj.wrappedValue = Linear(hidden, hidden, bias: false)
            self._kProj.wrappedValue = Linear(hidden, hidden, bias: false)
            self._vProj.wrappedValue = Linear(hidden, hidden, bias: false)
            self._oProj.wrappedValue = Linear(hidden, hidden, bias: true)
            self._oddProj.wrappedValue = Linear(oddIn, hidden, bias: false)
            self._switchMLP.wrappedValue = SwitchGLU(
                inputDims: hidden, hiddenDims: expertHidden, numExperts: experts)
            super.init()
        }
    }

    private final class MixedTestModel: Module {
        @ModuleInfo(key: "block") var block: MixedTestBlock

        init(hidden: Int, oddIn: Int, experts: Int, expertHidden: Int) {
            self._block.wrappedValue = MixedTestBlock(
                hidden: hidden, oddIn: oddIn, experts: experts, expertHidden: expertHidden)
            super.init()
        }
    }

    // MARK: - Helpers

    /// Quantize a 2D float32 weight into block-128 FP8 E4M3FN (`uint8 [O, K]`) + `[ceil(O/128), ceil(K/128)]` scales.
    private static func makeBlock128FP8(_ w: MLXArray) -> (u8: MLXArray, scales: MLXArray, ref: MLXArray) {
        let (rows, cols) = (w.dim(0), w.dim(1))
        let bR = (rows + 127) / 128
        let bC = (cols + 127) / 128
        let padR = bR * 128 - rows
        let padC = bC * 128 - cols
        let wPad = MLX.padded(w.asType(.float32), widths: [IntOrPair((0, padR)), IntOrPair((0, padC))])
        let blocks = wPad.reshaped(bR, 128, bC, 128)
        let amax = MLX.abs(blocks).max(axes: [1, 3])
        let scales = MLX.maximum(amax / MLXArray(Float(448.0)), MLXArray(Float(1e-6)))
        let scaled = blocks / scales[0..., .newAxis, 0..., .newAxis]
        let u8Full = toFP8(scaled).reshaped(bR * 128, bC * 128)
        let u8 = contiguous(u8Full[..<rows, ..<cols])
        let ref = (fromFP8(u8Full, dtype: .float32) * repeated(repeated(scales, count: 128, axis: 0), count: 128, axis: 1))[..<rows, ..<cols]
        MLX.eval(u8, scales, ref)
        return (u8, scales, ref)
    }

    /// Quantize a 2D float32 weight into per-tensor FP8 (`uint8 [O, K]`) + scalar scale `[]`.
    private static func makePerTensorFP8(_ w: MLXArray) -> (u8: MLXArray, scale: MLXArray, ref: MLXArray) {
        let wf = w.asType(.float32)
        let scale = MLX.maximum(MLX.abs(wf).max() / MLXArray(Float(448.0)), MLXArray(Float(1e-6))).reshaped([])
        let u8 = contiguous(toFP8(wf / scale))
        let ref = fromFP8(u8, dtype: .float32) * scale
        MLX.eval(u8, scale, ref)
        return (u8, scale, ref)
    }

    /// Quantize a 2D float32 weight into per-channel FP8 (`uint8 [O, K]`) + `[O, 1]` scale.
    private static func makePerChannelFP8(_ w: MLXArray) -> (u8: MLXArray, scale: MLXArray, ref: MLXArray) {
        let wf = w.asType(.float32)
        let scale = MLX.maximum(MLX.abs(wf).max(axis: 1, keepDims: true) / MLXArray(Float(448.0)), MLXArray(Float(1e-6)))
        let u8 = contiguous(toFP8(wf / scale))
        let ref = fromFP8(u8, dtype: .float32) * scale
        MLX.eval(u8, scale, ref)
        return (u8, scale, ref)
    }

    /// Quantize a 2D float32 weight into MXFP4 `weight_packed` (`uint8 [O, K/2]`) + `weight_scale` (`uint8 [O, K/32]`).
    private static func makeMXFP4(_ w: MLXArray) -> (packed: MLXArray, scale: MLXArray, ref: MLXArray) {
        let (wq, s, _) = MLX.quantized(w.asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4)
        let packed = contiguous(wq.view(dtype: .uint8))
        let ref = MLX.dequantized(wq, scales: s, biases: nil, groupSize: 32, bits: 4, mode: .mxfp4, dtype: .float32)
        MLX.eval(packed, s, ref)
        return (packed, s, ref)
    }

    /// Quantize a 2D float32 weight into ModelOpt / compressed-tensors NVFP4 (`weight_packed` uint8 [O, K/2],
    /// `weight_scale` uint8 [O, K/16], `weight_global_scale` float32 scalar where w_ref = nvfp4_dequant / global_scale).
    private static func makeNVFP4(_ w: MLXArray, encodingGlobalScale: Float = 2.5)
        -> (packed: MLXArray, scale: MLXArray, globalScale: MLXArray, ref: MLXArray)
    {
        let scaledW = (w.asType(.float32) * MLXArray(encodingGlobalScale)).asType(.bfloat16)
        let (wq, s, _) = MLX.quantized(scaledW, groupSize: 16, bits: 4, mode: .nvfp4)
        let packed = contiguous(wq.view(dtype: .uint8))
        let gs = MLXArray(encodingGlobalScale, dtype: .float32)
        let ref = MLX.dequantized(wq, scales: s, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, dtype: .float32) / gs
        MLX.eval(packed, s, gs, ref)
        return (packed, s, gs, ref)
    }

    private static func maxRelErr(_ actual: MLXArray, _ expected: MLXArray) -> Float {
        let a = actual.asType(.float32)
        let e = expected.asType(.float32)
        let diff = MLX.abs(a - e).max()
        let denom = MLX.maximum(MLX.abs(e).max(), MLXArray(Float(1e-5)))
        let rel = diff / denom
        MLX.eval(rel)
        return rel.item(Float.self)
    }

    // MARK: - 1. Native Swift QuantizationMode.fp8 Kernel Regimes (M = 1, 4, 8, 16, 64, 512)

    @Test("QuantizationMode.fp8 dense quantizedMM and gatherQuantizedMM match reference across M=1..512")
    func nativeFP8DenseAndGatheredAcrossBatchRegimes() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(42)
            let O = 384
            let K = 512
            let wF32 = MLXRandom.normal([O, K]) * 0.2
            let (u8, scales, refW) = Self.makeBlock128FP8(wF32)
            let wU32 = contiguous(u8).view(dtype: .uint32)
            let lin = QuantizedLinear(
                weight: wU32, bias: nil, scales: scales, biases: nil,
                groupSize: 128, bits: 8, mode: .fp8)

            // Covers fp_qmv_fast (M=1), fp_qmv_nax (M=4, 8), fp_qmm_t_nax_splitk / fp_qmm_t_nax (M=16, 64, 512)
            for m in [1, 4, 8, 16, 64, 512] {
                let x = MLXRandom.normal([m, K]).asType(.bfloat16)
                let y = lin(x)
                let yRef = matmul(x.asType(.float32), refW.transposed())
                MLX.eval(y, yRef)
                #expect(y.dtype == .bfloat16, "M=\(m) must stay bfloat16")
                let err = Self.maxRelErr(y, yRef)
                #expect(err < 0.025, "M=\(m) dense FP8 rel err \(err) too high")
            }

            // Gathered MoE FP8 across sorted/unsorted and M=1..32
            let E = 4
            var expertU8: [MLXArray] = []
            var expertScales: [MLXArray] = []
            var expertRefs: [MLXArray] = []
            for _ in 0 ..< E {
                let (eu, es, er) = Self.makeBlock128FP8(MLXRandom.normal([256, K]) * 0.2)
                expertU8.append(eu)
                expertScales.append(es)
                expertRefs.append(er)
            }
            let sw = QuantizedSwitchLinear(
                inputDims: K, outputDims: 256, numExperts: E,
                weight: contiguous(MLX.stacked(expertU8, axis: 0)).view(dtype: .uint32),
                scales: contiguous(MLX.stacked(expertScales, axis: 0)),
                biases: nil,
                groupSize: 128, bits: 8, mode: .fp8)

            for m in [1, 4, 16] {
                let x = MLXRandom.normal([m, 1, K]).asType(.bfloat16)
                let idx = MLXArray((0 ..< m).map { UInt32($0 % E) })
                let y = sw(x, idx, sortedIndices: false)
                let refs = (0 ..< m).map { i in
                    matmul(x[i].asType(.float32), expertRefs[i % E].transposed())
                }
                let yRef = MLX.stacked(refs, axis: 0)
                MLX.eval(y, yRef)
                #expect(y.dtype == .bfloat16)
                let err = Self.maxRelErr(y, yRef)
                #expect(err < 0.025, "M=\(m) MoE FP8 rel err \(err) too high")
            }
        }
    }

    // MARK: - 2. Universal Mixed FP8 (Block-128 + Per-Tensor + Per-Channel + UE8M0 + Odd-K) + MXFP4

    @Test("UpstreamFPQuantization installs mixed FP8 (block/tensor/channel/ue8m0/odd-K) + MXFP4 MoE cleanly")
    func universalMixedFP8AndMXFP4Install() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(101)
            let H = 256
            let oddK = 192 // K % 128 != 0
            let E = 4
            let I = 256
            let model = MixedTestModel(hidden: H, oddIn: oddK, experts: E, expertHidden: I)

            // q_proj: Block-128 FP8 with BF16 weight_scale (Hy4-flash style)
            let q = Self.makeBlock128FP8(MLXRandom.normal([H, H]) * 0.2)
            // k_proj: Per-tensor FP8 with scalar weight_scale_inv (Mistral/Llama FP8 style)
            let k = Self.makePerTensorFP8(MLXRandom.normal([H, H]) * 0.2)
            // v_proj: Per-channel FP8 with [O, 1] weight_scale (fbgemm_fp8 style)
            let v = Self.makePerChannelFP8(MLXRandom.normal([H, H]) * 0.2)
            // o_proj: Block-128 FP8 with UE8M0 uint8 weight_scale_inv + bias
            let oRaw = MLXRandom.normal([H, H]) * 0.2
            let oExp = MLXArray(Array(repeating: UInt8(125), count: (H / 128) * (H / 128)), [H / 128, H / 128]) // 2^-2 = 0.25
            let oScaleF32 = UpstreamFPQuantization.decodeFP8ScaleToFloat32(oExp)
            let oU8 = contiguous(toFP8(oRaw / MLXArray(Float(0.25))))
            let oBias = MLXRandom.normal([H]).asType(.bfloat16)
            let oRef = fromFP8(oU8, dtype: .float32) * repeated(repeated(oScaleF32, count: 128, axis: 0), count: 128, axis: 1)
            // odd_proj: Odd-K (192) Block-128 FP8
            let odd = Self.makeBlock128FP8(MLXRandom.normal([H, oddK]) * 0.2)

            var weights: [String: MLXArray] = [
                "block.q_proj.weight": q.u8,
                "block.q_proj.weight_scale": q.scales.asType(.bfloat16),
                "block.q_proj.input_scale": MLXArray(Float(1.0)),
                "block.k_proj.weight": k.u8,
                "block.k_proj.weight_scale_inv": k.scale,
                "block.v_proj.weight": v.u8,
                "block.v_proj.weight_scale": v.scale,
                "block.o_proj.weight": oU8,
                "block.o_proj.weight_scale_inv": oExp,
                "block.o_proj.bias": oBias,
                "block.odd_proj.weight": odd.u8,
                "block.odd_proj.weight_scale_inv": odd.scales,
            ]

            // Loose per-expert MXFP4 weights (`experts.{0..<E}.{gate,up,down}_proj.{weight_packed,weight_scale}`)
            var gateRefs: [MLXArray] = []
            var upRefs: [MLXArray] = []
            var downRefs: [MLXArray] = []
            for e in 0 ..< E {
                let g = Self.makeMXFP4(MLXRandom.normal([I, H]) * 0.2)
                let u = Self.makeMXFP4(MLXRandom.normal([I, H]) * 0.2)
                let d = Self.makeMXFP4(MLXRandom.normal([H, I]) * 0.2)
                gateRefs.append(g.ref)
                upRefs.append(u.ref)
                downRefs.append(d.ref)
                weights["block.experts.\(e).gate_proj.weight_packed"] = g.packed
                weights["block.experts.\(e).gate_proj.weight_scale"] = g.scale
                weights["block.experts.\(e).up_proj.weight_packed"] = u.packed
                weights["block.experts.\(e).up_proj.weight_scale"] = u.scale
                weights["block.experts.\(e).down_proj.weight_packed"] = d.packed
                weights["block.experts.\(e).down_proj.weight_scale"] = d.scale
            }

            let summary = try UpstreamFPQuantization.install(into: model, weights: &weights)
            #expect(weights.isEmpty, "All upstream FP8/MXFP4/input_scale keys must be consumed, leftover: \(weights.keys)")
            #expect(summary.fp8LinearCount == 5)
            #expect(summary.mxfp4SwitchCount == 3)

            // Verify exact module types and float32 scale protection
            #expect((model.block.qProj as? QuantizedLinear)?.mode == .fp8)
            #expect((model.block.qProj as? QuantizedLinear)?.scales.dtype == .float32)
            #expect((model.block.kProj as? QuantizedLinear)?.mode == .fp8)
            #expect(model.block.vProj is FP8ScaledQuantizedLinear)
            #expect((model.block.oProj as? QuantizedLinear)?.mode == .fp8)
            #expect(model.block.oddProj is FP8ScaledQuantizedLinear)
            #expect((model.block.switchMLP.gateProj as? QuantizedSwitchLinear)?.mode == .mxfp4)

            let protected = UpstreamFPQuantization.protectedFloat32ParameterKeys(in: model)
            #expect(protected.contains("block.q_proj.scales"))
            #expect(protected.contains("block.v_proj.row_scale"))

            // Numerical parity for every single projection
            let x = MLXRandom.normal([6, H]).asType(.bfloat16)
            let xOdd = MLXRandom.normal([6, oddK]).asType(.bfloat16)
            #expect(Self.maxRelErr(model.block.qProj(x), matmul(x.asType(.float32), q.ref.transposed())) < 0.025)
            #expect(Self.maxRelErr(model.block.kProj(x), matmul(x.asType(.float32), k.ref.transposed())) < 0.025)
            #expect(Self.maxRelErr(model.block.vProj(x), matmul(x.asType(.float32), v.ref.transposed())) < 0.025)
            #expect(
                Self.maxRelErr(
                    model.block.oProj(x),
                    matmul(x.asType(.float32), oRef.transposed()) + oBias.asType(.float32)) < 0.025)
            #expect(Self.maxRelErr(model.block.oddProj(xOdd), matmul(xOdd.asType(.float32), odd.ref.transposed())) < 0.025)

            // Numerical parity on MXFP4 MoE SwitchLinear
            let xMoe = MLXRandom.normal([4, 1, H]).asType(.bfloat16)
            let idx = MLXArray([UInt32(0), 2, 1, 3])
            let yGate = model.block.switchMLP.gateProj(xMoe, idx)
            let yGateRef = MLX.stacked([0, 2, 1, 3].enumerated().map { i, e in
                matmul(xMoe[i].asType(.float32), gateRefs[e].transposed())
            }, axis: 0)
            #expect(Self.maxRelErr(yGate, yGateRef) < 0.03)
        }
    }

    // MARK: - 3. Mixed FP8 Attention + NVFP4 Dense & Per-Expert MoE

    @Test("UpstreamFPQuantization installs mixed FP8 + NVFP4 (dense and per-expert global_scale MoE) cleanly")
    func universalMixedFP8AndNVFP4Install() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(202)
            let H = 256
            let oddK = 128
            let E = 4
            let I = 256
            let model = MixedTestModel(hidden: H, oddIn: oddK, experts: E, expertHidden: I)

            // Attention Q/K/V in Block-128 FP8, O in dense NVFP4, MoE experts in per-expert NVFP4
            let q = Self.makeBlock128FP8(MLXRandom.normal([H, H]) * 0.2)
            let k = Self.makeBlock128FP8(MLXRandom.normal([H, H]) * 0.2)
            let v = Self.makeBlock128FP8(MLXRandom.normal([H, H]) * 0.2)
            let oNV = Self.makeNVFP4(MLXRandom.normal([H, H]) * 0.2, encodingGlobalScale: 3.25)
            let odd = Self.makeBlock128FP8(MLXRandom.normal([H, oddK]) * 0.2)

            var weights: [String: MLXArray] = [
                "block.q_proj.weight": q.u8,
                "block.q_proj.weight_scale_inv": q.scales,
                "block.k_proj.weight": k.u8,
                "block.k_proj.weight_scale_inv": k.scales,
                "block.v_proj.weight": v.u8,
                "block.v_proj.weight_scale_inv": v.scales,
                "block.o_proj.weight_packed": oNV.packed,
                "block.o_proj.weight_scale": oNV.scale,
                "block.o_proj.weight_global_scale": oNV.globalScale,
                "block.o_proj.input_global_scale": MLXArray(Float(1.0)),
                "block.odd_proj.weight": odd.u8,
                "block.odd_proj.weight_scale_inv": odd.scales,
            ]

            var gateRefs: [MLXArray] = []
            var upRefs: [MLXArray] = []
            var downRefs: [MLXArray] = []
            let scalesPerExpert: [Float] = [1.5, 2.75, 4.0, 0.8]
            for e in 0 ..< E {
                let g = Self.makeNVFP4(MLXRandom.normal([I, H]) * 0.2, encodingGlobalScale: scalesPerExpert[e])
                let u = Self.makeNVFP4(MLXRandom.normal([I, H]) * 0.2, encodingGlobalScale: scalesPerExpert[e] * 1.2)
                let d = Self.makeNVFP4(MLXRandom.normal([H, I]) * 0.2, encodingGlobalScale: scalesPerExpert[e] * 0.9)
                gateRefs.append(g.ref)
                upRefs.append(u.ref)
                downRefs.append(d.ref)
                weights["block.experts.\(e).w1.weight_packed"] = g.packed
                weights["block.experts.\(e).w1.weight_scale"] = g.scale
                weights["block.experts.\(e).w1.weight_global_scale"] = g.globalScale
                weights["block.experts.\(e).w1.input_global_scale"] = MLXArray(Float(1.0))
                weights["block.experts.\(e).w3.weight_packed"] = u.packed
                weights["block.experts.\(e).w3.weight_scale"] = u.scale
                weights["block.experts.\(e).w3.weight_global_scale"] = u.globalScale
                weights["block.experts.\(e).w2.weight_packed"] = d.packed
                weights["block.experts.\(e).w2.weight_scale"] = d.scale
                weights["block.experts.\(e).w2.weight_global_scale"] = d.globalScale
            }

            let summary = try UpstreamFPQuantization.install(into: model, weights: &weights)
            #expect(weights.isEmpty, "All FP8 + NVFP4 keys must be consumed, leftover: \(weights.keys)")
            #expect(summary.fp8LinearCount == 4)
            #expect(summary.nvfp4LinearCount == 1)
            #expect(summary.nvfp4SwitchCount == 3)
            #expect(model.block.oProj is NVFP4QuantizedLinear)
            #expect(model.block.switchMLP.gateProj is NVFP4QuantizedSwitchLinear)

            let protected = UpstreamFPQuantization.protectedFloat32ParameterKeys(in: model)
            #expect(protected.contains("block.o_proj.inv_global_scale"))
            #expect(protected.contains("block.switch_mlp.gate_proj.inv_global_scale"))

            // Numerical parity for dense NVFP4 and per-expert NVFP4 MoE
            let x = MLXRandom.normal([4, H]).asType(.bfloat16)
            #expect(Self.maxRelErr(model.block.oProj(x), matmul(x.asType(.float32), oNV.ref.transposed())) < 0.03)

            let xMoe = MLXRandom.normal([4, 1, H]).asType(.bfloat16)
            let idx = MLXArray([UInt32(3), 1, 0, 2])
            let yGate = model.block.switchMLP.gateProj(xMoe, idx)
            let yGateRef = MLX.stacked([3, 1, 0, 2].enumerated().map { i, e in
                matmul(xMoe[i].asType(.float32), gateRefs[e].transposed())
            }, axis: 0)
            #expect(Self.maxRelErr(yGate, yGateRef) < 0.03)
        }
    }

    // MARK: - 4. BaseConfiguration & NativeCheckpointFormats Detection

    @Test("BaseConfiguration and NativeCheckpointFormats detect wide FP8 / mixed-precision configs")
    func configDetectionForUpstreamFP8AndMixedPrecision() throws {
        let configs: [String] = [
            // HF block-128 FP8
            """
            {"model_type": "qwen3", "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128], "fmt": "e4m3"}}
            """,
            // compressed-tensors mixed FP8 + MXFP4
            """
            {"model_type": "qwen3_moe", "quantization_config": {"quant_method": "compressed-tensors", "format": "mixed-precision"}}
            """,
            // compressed-tensors mixed FP8 + NVFP4
            """
            {"model_type": "llama", "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized", "bits": 4}}
            """,
            // fbgemm_fp8 per-channel
            """
            {"model_type": "llama", "quantization_config": {"quant_method": "fbgemm_fp8"}}
            """,
            // ModelOpt NVFP4 + FP8
            """
            {"model_type": "deepseek_v3", "quantization_config": {"quant_method": "modelopt", "group_size": 16}}
            """,
        ]

        for json in configs {
            let data = Data(json.utf8)
            #expect(NativeCheckpointFormats.loadsUpstreamCheckpoint(configData: data), "Must admit \(json)")
            let base = try JSONDecoder().decode(BaseConfiguration.self, from: data)
            #expect(base.quantizationContainer == nil, "Must not mis-decode upstream FP config as MLX affine: \(json)")
        }
    }

    // MARK: - 5. End-to-End Real Qwen3 Load Round-Trip (Mixed FP8 Attention + MXFP4/NVFP4 MLP on Disk)

    @Test("End-to-end Qwen3 safetensors load with FP8 attention + MXFP4/NVFP4 MLP runs natively without BF16 bloat")
    func endToEndQwen3MixedFP8AndFP4DiskRoundTrip() throws {
        try MLXMetalTestLock.withLock {
            MLXRandom.seed(303)
            let hidden = 256
            let intermediate = 512
            let vocab = 128
            let configJSON: [String: Any] = [
                "model_type": "qwen3",
                "hidden_size": hidden,
                "num_hidden_layers": 1,
                "intermediate_size": intermediate,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "rms_norm_eps": 1e-6,
                "vocab_size": vocab,
                "rope_theta": 10000.0,
                "tie_word_embeddings": true,
                "quantization_config": [
                    "quant_method": "compressed-tensors",
                    "format": "mixed-precision",
                ],
            ]

            let dir = FileManager.default.temporaryDirectory.appendingPathComponent(
                "vmlx-fp8-mixed-e2e-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }

            let cfgData = try JSONSerialization.data(withJSONObject: configJSON, options: [.sortedKeys])
            try cfgData.write(to: dir.appendingPathComponent("config.json"))

            // Build mixed checkpoint: FP8 block-128 attention (q,k,v,o), MXFP4 gate/up, NVFP4 down!
            let q = Self.makeBlock128FP8(MLXRandom.normal([hidden, hidden]) * 0.1)
            let k = Self.makeBlock128FP8(MLXRandom.normal([hidden, hidden]) * 0.1)
            let v = Self.makeBlock128FP8(MLXRandom.normal([hidden, hidden]) * 0.1)
            let o = Self.makePerTensorFP8(MLXRandom.normal([hidden, hidden]) * 0.1)
            let gate = Self.makeMXFP4(MLXRandom.normal([intermediate, hidden]) * 0.1)
            let up = Self.makeMXFP4(MLXRandom.normal([intermediate, hidden]) * 0.1)
            let down = Self.makeNVFP4(MLXRandom.normal([hidden, intermediate]) * 0.1, encodingGlobalScale: 2.0)

            let embed = (MLXRandom.normal([vocab, hidden]) * 0.1).asType(.bfloat16)
            let onesH = MLXArray.ones([hidden], dtype: .bfloat16)
            let onesHead = MLXArray.ones([128], dtype: .bfloat16)

            let tensors: [String: MLXArray] = [
                "model.embed_tokens.weight": embed,
                "model.norm.weight": onesH,
                "model.layers.0.input_layernorm.weight": onesH,
                "model.layers.0.post_attention_layernorm.weight": onesH,
                "model.layers.0.self_attn.q_norm.weight": onesHead,
                "model.layers.0.self_attn.k_norm.weight": onesHead,
                "model.layers.0.self_attn.q_proj.weight": q.u8,
                "model.layers.0.self_attn.q_proj.weight_scale_inv": q.scales,
                "model.layers.0.self_attn.k_proj.weight": k.u8,
                "model.layers.0.self_attn.k_proj.weight_scale": k.scales.asType(.bfloat16),
                "model.layers.0.self_attn.v_proj.weight": v.u8,
                "model.layers.0.self_attn.v_proj.weight_scale_inv": v.scales,
                "model.layers.0.self_attn.o_proj.weight": o.u8,
                "model.layers.0.self_attn.o_proj.weight_scale": o.scale,
                "model.layers.0.mlp.gate_proj.weight_packed": gate.packed,
                "model.layers.0.mlp.gate_proj.weight_scale": gate.scale,
                "model.layers.0.mlp.up_proj.weight_packed": up.packed,
                "model.layers.0.mlp.up_proj.weight_scale": up.scale,
                "model.layers.0.mlp.down_proj.weight_packed": down.packed,
                "model.layers.0.mlp.down_proj.weight_scale": down.scale,
                "model.layers.0.mlp.down_proj.weight_global_scale": down.globalScale,
                "model.layers.0.mlp.down_proj.input_global_scale": MLXArray(Float(1.0)),
            ]
            try MLX.save(arrays: tensors, url: dir.appendingPathComponent("model.safetensors"))

            let baseConfig = try JSONDecoder().decode(BaseConfiguration.self, from: cfgData)
            let qwenCfg = try JSONDecoder().decode(Qwen3Configuration.self, from: cfgData)
            let model = Qwen3Model(qwenCfg)
            try loadWeights(
                modelDirectory: dir,
                model: model,
                quantization: baseConfig.quantizationContainer?.quantization,
                perLayerQuantization: baseConfig.perLayerQuantization)

            // Confirm every module stayed quantized and FP8 scales stayed float32 after convertToBFloat16!
            let leaves = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
            let qMod = try #require(leaves["model.layers.0.self_attn.q_proj"] as? QuantizedLinear)
            let oMod = try #require(leaves["model.layers.0.self_attn.o_proj"] as? QuantizedLinear)
            let gateMod = try #require(leaves["model.layers.0.mlp.gate_proj"] as? QuantizedLinear)
            let downMod = try #require(leaves["model.layers.0.mlp.down_proj"] as? NVFP4QuantizedLinear)
            #expect(qMod.mode == .fp8 && qMod.scales.dtype == .float32)
            #expect(oMod.mode == .fp8 && oMod.scales.dtype == .float32)
            #expect(gateMod.mode == .mxfp4)
            #expect(downMod.mode == .nvfp4 && downMod.inverseGlobalScale.dtype == .float32)

            // Build reference float Qwen3 with dequantized weights and compare forward logits!
            let refModel = Qwen3Model(qwenCfg)
            let refWeights: [String: MLXArray] = [
                "model.embed_tokens.weight": embed,
                "model.norm.weight": onesH,
                "model.layers.0.input_layernorm.weight": onesH,
                "model.layers.0.post_attention_layernorm.weight": onesH,
                "model.layers.0.self_attn.q_norm.weight": onesHead,
                "model.layers.0.self_attn.k_norm.weight": onesHead,
                "model.layers.0.self_attn.q_proj.weight": q.ref.asType(.bfloat16),
                "model.layers.0.self_attn.k_proj.weight": k.ref.asType(.bfloat16),
                "model.layers.0.self_attn.v_proj.weight": v.ref.asType(.bfloat16),
                "model.layers.0.self_attn.o_proj.weight": o.ref.asType(.bfloat16),
                "model.layers.0.mlp.gate_proj.weight": gate.ref.asType(.bfloat16),
                "model.layers.0.mlp.up_proj.weight": up.ref.asType(.bfloat16),
                "model.layers.0.mlp.down_proj.weight": down.ref.asType(.bfloat16),
            ]
            try refModel.update(parameters: ModuleParameters.unflattened(refWeights), verify: [.noUnusedKeys])

            let tokens = MLXArray([Int32(1), 7, 19, 42]).reshaped(1, 4)
            let logits = model(tokens, cache: nil)
            let refLogits = refModel(tokens, cache: nil)
            MLX.eval(logits, refLogits)
            #expect(logits.dtype == .bfloat16)
            let err = Self.maxRelErr(logits, refLogits)
            #expect(err < 0.03, "End-to-end mixed FP8+MXFP4+NVFP4 Qwen3 logits rel err \(err) too high")
        }
    }
}
