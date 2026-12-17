import Foundation
import MLX
import MLXFast
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM
@testable import VMLX

private struct ProfileDummyTokenizer: MLXLMCommon.Tokenizer {
    var grammarTokenVocabulary: GrammarTokenVocabulary? { nil }
    var incrementalByteLevelDecoder: (@Sendable (Int) -> MLXLMCommon.ByteLevelDecodingPiece)? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [1, 2, 3] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [1, 2, 3] }
}

private struct ProfileDummyTokenizerLoader: TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        ProfileDummyTokenizer()
    }
}

final class Qwen4AndInt8KVProfileTests: XCTestCase {
    private func requireGPU() throws {
        #if !canImport(Metal)
        throw XCTSkip("Metal unavailable")
        #else
        if Device.defaultDevice().deviceType != .gpu {
            throw XCTSkip("GPU unavailable")
        }
        #endif
    }

    func testInt8KVBenchAndSSDSize() throws {
        try requireGPU()
        MLXRandom.seed(1234)
        let geometries: [(name: String, hq: Int, hkv: Int, d: Int)] = [
            ("Qwen27B(24q/4kv/128d)", 24, 4, 128),
            ("Qwen4_35B(16q/2kv/256d)", 16, 2, 256),
        ]
        let fullBench = ProcessInfo.processInfo.environment["VMLX_BENCH_INT8_KV"] == "1"
        let seqLens = fullBench ? [512, 2048, 8192, 32768, 65536] : [128, 1024]
        let qLens = [1, 8]
        let iters = fullBench ? 20 : 2

        print("=== INT8 KV (Q8 affine g64 FlashDecode) vs FP8 (mxfp8 g32) vs BF16 (KVCacheSimple) [NO_NAX=\(ProcessInfo.processInfo.environment["VMLX_EMULATE_NO_NAX"] ?? "0")] ===")
        for g in geometries {
            let scale = 1.0 / sqrt(Float(g.d))
            for n in seqLens {
                let kInit = (MLXRandom.normal([1, g.hkv, n, g.d]) * 0.5).asType(.bfloat16)
                let vInit = (MLXRandom.normal([1, g.hkv, n, g.d]) * 0.5).asType(.bfloat16)
                eval(kInit, vInit)

                let cBF16 = KVCacheSimple()
                _ = cBF16.update(keys: kInit, values: vInit)
                let cQ8 = cBF16.toQuantized(groupSize: 64, bits: 8, mode: .affine)
                let cFP8 = cBF16.toQuantized(groupSize: 32, bits: 8, mode: .mxfp8)
                eval(cBF16.state + cQ8.state + cFP8.state)

                for l in qLens {
                    let q = (MLXRandom.normal([1, g.hq, l, g.d]) * 0.5).asType(.bfloat16)
                    let kn = (MLXRandom.normal([1, g.hkv, l, g.d]) * 0.5).asType(.bfloat16)
                    let vn = (MLXRandom.normal([1, g.hkv, l, g.d]) * 0.5).asType(.bfloat16)
                    eval(q, kn, vn)

                    let mask: MLXFast.ScaledDotProductAttentionMaskMode = l == 1 ? .none : .causal

                    // Parity check once (scoped so trimmed views release before bench donation!)
                    let (errQ8, errFP8): (Float, Float) = {
                        let kFull = concatenated([kInit, kn], axis: 2)
                        let vFull = concatenated([vInit, vn], axis: 2)
                        let ref = MLXFast.scaledDotProductAttention(queries: q, keys: kFull, values: vFull, scale: scale, mask: mask)
                        let (qk8, qv8) = cQ8.updateQuantized(keys: kn, values: vn)
                        let outQ8 = quantizedScaledDotProductAttention(
                            queries: q, quantizedKeys: qk8, quantizedValues: qv8,
                            scale: scale, mask: mask, groupSize: 64, bits: 8, mode: .affine)
                        _ = cQ8.trim(l)
                        let (qkf, qvf) = cFP8.updateQuantized(keys: kn, values: vn)
                        let outFP8 = quantizedScaledDotProductAttention(
                            queries: q, quantizedKeys: qkf, quantizedValues: qvf,
                            scale: scale, mask: mask, groupSize: 32, bits: 8, mode: .mxfp8)
                        _ = cFP8.trim(l)
                        eval(ref, outQ8, outFP8)
                        let refNorm = Swift.max(1e-6 as Float, sqrt(sum(pow(ref.asType(.float32), 2))).item(Float.self))
                        let eQ8 = sqrt(sum(pow(outQ8.asType(.float32) - ref.asType(.float32), 2))).item(Float.self) / refNorm
                        let eFP8 = sqrt(sum(pow(outFP8.asType(.float32) - ref.asType(.float32), 2))).item(Float.self) / refNorm
                        return (eQ8, eFP8)
                    }()
                    XCTAssertLessThan(errQ8, 0.025, "\(g.name) N=\(n) L=\(l) Q8 relL2=\(errQ8)")

                    func bench(_ body: () -> MLXArray) -> Double {
                        for _ in 0..<4 { eval(body()) }
                        let t0 = Date().timeIntervalSinceReferenceDate
                        for _ in 0..<iters { eval(body()) }
                        return (Date().timeIntervalSinceReferenceDate - t0) * 1000.0 / Double(iters)
                    }

                    let msBF16 = bench {
                        let o = attentionWithCacheUpdate(queries: q, keys: kn, values: vn, cache: cBF16, scale: scale, mask: mask)
                        _ = cBF16.trim(l)
                        return o
                    }
                    let msQ8 = bench {
                        let o = attentionWithCacheUpdate(queries: q, keys: kn, values: vn, cache: cQ8, scale: scale, mask: mask)
                        _ = cQ8.trim(l)
                        return o
                    }
                    let (qkStatic, qvStatic) = cQ8.updateQuantized(keys: kn, values: vn)
                    eval(qkStatic.0, qkStatic.1, qkStatic.2!, qvStatic.0, qvStatic.1, qvStatic.2!)
                    _ = cQ8.trim(l)
                    let msQ8AttendOnly = bench {
                        quantizedScaledDotProductAttention(
                            queries: q, quantizedKeys: qkStatic, quantizedValues: qvStatic,
                            scale: scale, mask: mask, groupSize: 64, bits: 8, mode: .affine)
                    }
                    let msFP8 = bench {
                        let o = attentionWithCacheUpdate(queries: q, keys: kn, values: vn, cache: cFP8, scale: scale, mask: mask)
                        _ = cFP8.trim(l)
                        return o
                    }
                    print(String(
                        format: "%@ N=%5d L=%2d | BF16=%.3fms Q8_tot=%.3fms(attnOnly=%.3fms, relL2=%.4f) FP8_mx=%.3fms",
                        g.name, n, l, msBF16, msQ8, msQ8AttendOnly, errQ8, msFP8))
                }
            }
        }

        // SSD L2 disk serialization size & speed
        let layers = fullBench ? 32 : 4
        let nDisk = fullBench ? 8192 : 512
        var bf16Layers: [KVCache] = []
        var q8Layers: [KVCache] = []
        for _ in 0..<layers {
            let k = (MLXRandom.normal([1, 4, nDisk, 128]) * 0.5).asType(.bfloat16)
            let v = (MLXRandom.normal([1, 4, nDisk, 128]) * 0.5).asType(.bfloat16)
            let c = KVCacheSimple()
            _ = c.update(keys: k, values: v)
            let q8 = c.toQuantized(groupSize: 64, bits: 8, mode: .affine)
            bf16Layers.append(c)
            q8Layers.append(q8)
        }
        eval(bf16Layers.flatMap(\.state) + q8Layers.flatMap(\.state))

        let tmpDir = URL(fileURLWithPath: "/tmp/vmlx-kv-bench-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let bf16URL = tmpDir.appendingPathComponent("bf16.safetensors")
        let q8URL = tmpDir.appendingPathComponent("q8.safetensors")

        let bf16Dict = TQDiskSerializer.serialize(cache: bf16Layers)
        let tW0 = Date().timeIntervalSinceReferenceDate
        try MLX.save(arrays: bf16Dict, url: bf16URL)
        let msWriteBF16 = (Date().timeIntervalSinceReferenceDate - tW0) * 1000.0
        let tR0 = Date().timeIntervalSinceReferenceDate
        let loadedBF16 = try MLX.loadArrays(url: bf16URL)
        eval(Array(loadedBF16.values))
        let msReadBF16 = (Date().timeIntervalSinceReferenceDate - tR0) * 1000.0
        let sizeBF16 = (try FileManager.default.attributesOfItem(atPath: bf16URL.path)[.size] as? Int64) ?? 0

        let q8Dict = TQDiskSerializer.serialize(cache: q8Layers)
        let tW1 = Date().timeIntervalSinceReferenceDate
        try MLX.save(arrays: q8Dict, url: q8URL)
        let msWriteQ8 = (Date().timeIntervalSinceReferenceDate - tW1) * 1000.0
        let tR1 = Date().timeIntervalSinceReferenceDate
        let loadedQ8 = try MLX.loadArrays(url: q8URL)
        eval(Array(loadedQ8.values))
        let msReadQ8 = (Date().timeIntervalSinceReferenceDate - tR1) * 1000.0
        let sizeQ8 = (try FileManager.default.attributesOfItem(atPath: q8URL.path)[.size] as? Int64) ?? 0

        print(String(
            format: "SSD L2 (32L x 8192 tok, 4kv x 128d): BF16=%.1fMB (write=%.1fms read=%.1fms) vs Q8=%.1fMB (write=%.1fms read=%.1fms) | size=%.2fx write=%.2fx read=%.2fx",
            Double(sizeBF16) / 1e6, msWriteBF16, msReadBF16,
            Double(sizeQ8) / 1e6, msWriteQ8, msReadQ8,
            Double(sizeBF16) / Double(max(1, sizeQ8)),
            msWriteBF16 / max(0.1, msWriteQ8),
            msReadBF16 / max(0.1, msReadQ8)))
        XCTAssertLessThan(Double(sizeQ8), Double(sizeBF16) * 0.65, "Q8 SSD L2 file should be ~1.88x smaller than BF16")
    }

    func testDirectMoEDedupVerifyAllBitsParity() throws {
        try requireGPU()
        MLXRandom.seed(777)
        let experts = 16
        let inputDim = 512
        let expertDim = 512
        let routes = 8
        let cases: [(gBits: Int, uBits: Int, dBits: Int, gs: Int)] = [
            (6, 6, 6, 64),   // Qwen4-35B-A3B-JANG_6M!
            (2, 2, 2, 64),   // Qwen4-35B-A3B-JANGHT2.3 affine layer!
            (3, 3, 3, 64),
            (5, 5, 5, 64),
            (8, 8, 8, 64),
            (4, 6, 8, 64),   // Mixed bit widths across gate/up/down!
            (4, 4, 4, 32),   // g32!
        ]
        for c in cases {
            func makeQ(_ inD: Int, _ outD: Int, _ bits: Int, _ gs: Int) -> QuantizedSwitchLinear {
                let w = (MLXRandom.normal([experts, outD, inD]) * 0.15).asType(.bfloat16)
                let (qw, s, b) = quantized(w, groupSize: gs, bits: bits, mode: .affine)
                return QuantizedSwitchLinear(
                    inputDims: inD, outputDims: outD, numExperts: experts,
                    weight: qw, bias: nil,
                    scales: s.asType(.float16), biases: b!.asType(.float16),
                    groupSize: gs, bits: bits, mode: .affine)
            }
            let glu = SwitchGLU(
                inputDims: inputDim, hiddenDims: expertDim, numExperts: experts,
                activation: .silu, allowFusedGateUpCache: false)
            glu.update(modules: ModuleChildren(values: [
                "gate_proj": .value(makeQ(inputDim, expertDim, c.gBits, c.gs)),
                "up_proj": .value(makeQ(inputDim, expertDim, c.uBits, c.gs)),
                "down_proj": .value(makeQ(expertDim, inputDim, c.dBits, c.gs)),
            ]))
            for rows in [4, 8] {
                let x = (MLXRandom.normal([1, rows, inputDim]) * 0.4).asType(.bfloat16)
                let logits = MLXRandom.normal([1, rows, experts])
                let probs = softmax(logits, axis: -1, precise: true)
                let kth = experts - routes
                let inds = argPartition(probs, kth: kth, axis: -1)[.ellipsis, kth...].asType(.uint32)
                eval(x, inds)

                let ref = glu(x, inds)
                guard let got = glu.callDirectSlots(x, indices: inds) else {
                    XCTFail("callDirectSlots returned nil for \(c) rows=\(rows)")
                    continue
                }
                eval(ref, got)
                let refF = ref.asType(.float32)
                let gotF = got.asType(.float32)
                let refNorm = Swift.max(1e-6 as Float, sqrt(sum(pow(refF, 2))).item(Float.self))
                let relL2 = sqrt(sum(pow(gotF - refF, 2))).item(Float.self) / refNorm
                XCTAssertLessThan(relL2, 0.02, "directMoEDedupVerify \(c) rows=\(rows) relL2=\(relL2)")
            }
        }
        print("directMoEDedupVerify ALL bits (2/3/4/5/6/8 + mixed + g32) PASSED!")
    }

    func testQ8TreeMaskParity() throws {
        try requireGPU()
        MLXRandom.seed(999)
        let n = 128
        let l = 8
        let hq = 16
        let hkv = 2
        let d = 128
        let scale = 1.0 / sqrt(Float(d))
        let kInit = (MLXRandom.normal([1, hkv, n, d]) * 0.5).asType(.bfloat16)
        let vInit = (MLXRandom.normal([1, hkv, n, d]) * 0.5).asType(.bfloat16)
        let q = (MLXRandom.normal([1, hq, l, d]) * 0.5).asType(.bfloat16)
        let kn = (MLXRandom.normal([1, hkv, l, d]) * 0.5).asType(.bfloat16)
        let vn = (MLXRandom.normal([1, hkv, l, d]) * 0.5).asType(.bfloat16)
        // Non-linear DFlash2 tree: root 0 -> children 1, 2; 1 -> 3, 4; 2 -> 5; 3 -> 6, 7.
        let parents = [-1, 0, 0, 1, 1, 2, 3, 3]
        var bitsHost = [UInt32](repeating: 0, count: l)
        var maskHost = [Bool](repeating: false, count: l * (n + l))
        for r in 0..<l {
            for p in 0..<n { maskHost[r * (n + l) + p] = true }
            var cur = r
            while cur >= 0 {
                bitsHost[r] |= (1 << UInt32(cur))
                maskHost[r * (n + l) + (n + cur)] = true
                cur = parents[cur]
            }
        }
        let wbits = MLXArray(bitsHost)
        let boolMask = MLXArray(maskHost).reshaped(1, 1, l, n + l)

        let cBF16 = KVCacheSimple()
        _ = cBF16.update(keys: kInit, values: vInit)
        let cQ8 = cBF16.toQuantized(groupSize: 64, bits: 8, mode: .affine)
        let (qk, qv) = cQ8.updateQuantized(keys: kn, values: vn)
        let got = QuantizedFlashDecodeAttention.attend(
            queries: q, quantizedKeys: qk, quantizedValues: qv,
            scale: scale, mask: .none, groupSize: 64, bits: 8, windowBits: wbits)

        let dk = dequantized(qk.0, scales: qk.1, biases: qk.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let dv = dequantized(qv.0, scales: qv.1, biases: qv.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
        let ref = MLXFast.scaledDotProductAttention(queries: q, keys: dk, values: dv, scale: scale, mask: .array(boolMask))
        eval(got, ref)
        let refF = ref.asType(.float32)
        let relL2 = sqrt(sum(pow(got.asType(.float32) - refF, 2))).item(Float.self)
            / Swift.max(1e-6 as Float, sqrt(sum(pow(refF, 2))).item(Float.self))
        XCTAssertLessThan(relL2, 0.01, "Q8 tree mask relL2=\(relL2)")
        print(String(format: "Q8 tree mask parity PASSED (relL2=%.5f)", relL2))
    }

    func testGDNFusedPrefillConvSiluQKNormParityAndBench() throws {
        try requireGPU()
        MLXRandom.seed(42)
        let B = 1, hk = 16, hv = 32, hd = 128, kSize = 4, nKeep = 3
        let convDim = (2 * hk + hv) * hd
        let convW = (MLXRandom.normal([convDim, kSize, 1]) * 0.2).asType(.bfloat16)
        let invScale = pow(Float(hd), -0.5)
        let scales = MLXArray([pow(invScale, 2), invScale]).asType(.bfloat16)
        for S in [8, 2048] {
            let convState = (MLXRandom.normal([B, nKeep, convDim]) * 0.3).asType(.bfloat16)
            let mixedQKV = (MLXRandom.normal([B, S, convDim]) * 0.3).asType(.bfloat16)
            eval(convState, mixedQKV, convW, scales)

            // Reference: concat -> depthwise conv1d -> silu -> split -> Q/K rmsNorm*scale
            let built = concatenated([convState, mixedQKV], axis: 1)
            let convRef = conv1d(built, convW, groups: convDim)
            let actRef = silu(convRef)
            let sp = MLX.split(actRef, indices: [hk * hd, 2 * hk * hd], axis: -1)
            let qRaw = sp[0].reshaped(B, S, hk, hd)
            let kRaw = sp[1].reshaped(B, S, hk, hd)
            let vRef = sp[2].reshaped(B, S, hv, hd)
            let qRef = MLXArray(pow(invScale, 2), dtype: .bfloat16) * MLXFast.rmsNorm(qRaw, weight: MLXArray.mlxNone, eps: 1e-6)
            let kRef = MLXArray(invScale, dtype: .bfloat16) * MLXFast.rmsNorm(kRaw, weight: MLXArray.mlxNone, eps: 1e-6)

            guard let fused = Qwen35Language.GatedDeltaNet.fusedPrefillConvSiluQKNorm(
                convState: convState, mixedQKV: mixedQKV, convWeight: convW, scales: scales,
                numKHeads: hk, numVHeads: hv, headDim: hd, headVDim: hd, convKernelSize: kSize)
            else {
                XCTFail("fusedPrefillConvSiluQKNorm returned nil for S=\(S)")
                return
            }
            eval(qRef, kRef, vRef, fused.q, fused.k, fused.v)
            func rel(_ a: MLXArray, _ b: MLXArray) -> Float {
                let af = a.asType(.float32), bf = b.asType(.float32)
                return sqrt(sum(pow(af - bf, 2))).item(Float.self)
                    / Swift.max(1e-6 as Float, sqrt(sum(pow(bf, 2))).item(Float.self))
            }
            let eq = rel(fused.q, qRef), ek = rel(fused.k, kRef), ev = rel(fused.v, vRef)
            XCTAssertLessThan(eq, 0.015, "S=\(S) q relL2=\(eq)")
            XCTAssertLessThan(ek, 0.015, "S=\(S) k relL2=\(ek)")
            XCTAssertLessThan(ev, 0.015, "S=\(S) v relL2=\(ev)")
            if S == 2048 {
                for _ in 0..<3 {
                    let f = Qwen35Language.GatedDeltaNet.fusedPrefillConvSiluQKNorm(
                        convState: convState, mixedQKV: mixedQKV, convWeight: convW, scales: scales,
                        numKHeads: hk, numVHeads: hv, headDim: hd, headVDim: hd, convKernelSize: kSize)!
                    eval(f.q, f.k, f.v)
                }
                let t0 = Date().timeIntervalSinceReferenceDate
                for _ in 0..<10 {
                    let f = Qwen35Language.GatedDeltaNet.fusedPrefillConvSiluQKNorm(
                        convState: convState, mixedQKV: mixedQKV, convWeight: convW, scales: scales,
                        numKHeads: hk, numVHeads: hv, headDim: hd, headVDim: hd, convKernelSize: kSize)!
                    eval(f.q, f.k, f.v)
                }
                let msFused = (Date().timeIntervalSinceReferenceDate - t0) * 100.0
                let t1 = Date().timeIntervalSinceReferenceDate
                for _ in 0..<10 {
                    let b2 = concatenated([convState, mixedQKV], axis: 1)
                    let a2 = silu(conv1d(b2, convW, groups: convDim))
                    let s2 = MLX.split(a2, indices: [hk * hd, 2 * hk * hd], axis: -1)
                    let qr = MLXArray(pow(invScale, 2), dtype: .bfloat16) * MLXFast.rmsNorm(s2[0].reshaped(B, S, hk, hd), weight: MLXArray.mlxNone, eps: 1e-6)
                    let kr = MLXArray(invScale, dtype: .bfloat16) * MLXFast.rmsNorm(s2[1].reshaped(B, S, hk, hd), weight: MLXArray.mlxNone, eps: 1e-6)
                    let vr = contiguous(s2[2].reshaped(B, S, hv, hd))
                    eval(qr, kr, vr)
                }
                let msRef = (Date().timeIntervalSinceReferenceDate - t1) * 100.0
                print(String(format: "GDN Conv+SiLU+QKNorm S=2048: ref=%.3fms -> fused=%.3fms (%.2fx) [relL2 q=%.4f k=%.4f v=%.4f]",
                             msRef, msFused, msRef / max(0.001, msFused), eq, ek, ev))
            }
        }
    }

    func testGDNRMSNormGatedSiLUAndSigmoidParity() throws {
        try requireGPU()
        MLXRandom.seed(123)
        let x = (MLXRandom.normal([1, 256, 32, 128]) * 0.5).asType(.bfloat16)
        let g = (MLXRandom.normal([1, 256, 32, 128]) * 0.5).asType(.bfloat16)
        eval(x, g)
        for isSig in [false, true] {
            let mod = Qwen35Language.RMSNormGated(dimensions: 128, eps: 1e-6, sigmoidGate: isSig)
            let got = mod(x, gate: g)
            let normed = MLXFast.rmsNorm(x, weight: mod.weight, eps: 1e-6)
            let ref = isSig
                ? (normed * sigmoid(g)).asType(.bfloat16)
                : (normed.asType(.float32) * silu(g.asType(.float32))).asType(.bfloat16)
            eval(got, ref)
            let rel = sqrt(sum(pow(got.asType(.float32) - ref.asType(.float32), 2))).item(Float.self)
                / Swift.max(1e-6 as Float, sqrt(sum(pow(ref.asType(.float32), 2))).item(Float.self))
            XCTAssertLessThan(rel, 0.01, "RMSNormGated sigmoid=\(isSig) relL2=\(rel)")
        }
        let llmMod = Qwen3NextRMSNormGated(dimensions: 128, eps: 1e-6)
        let gotLLM = llmMod(x, gate: g)
        let refLLM = (MLXFast.rmsNorm(x, weight: llmMod.weight, eps: 1e-6).asType(.float32) * silu(g.asType(.float32))).asType(.bfloat16)
        eval(gotLLM, refLLM)
        let relLLM = sqrt(sum(pow(gotLLM.asType(.float32) - refLLM.asType(.float32), 2))).item(Float.self)
            / Swift.max(1e-6 as Float, sqrt(sum(pow(refLLM.asType(.float32), 2))).item(Float.self))
        XCTAssertLessThan(relLLM, 0.01, "Qwen3NextRMSNormGated relL2=\(relLLM)")
        print("GDN RMSNormGated (SiLU + Sigmoid + LLM) PASSED!")
    }

    func testBonsaiWideK2PassFWHTInt8Parity() throws {
        try requireGPU()
        guard AffinePrefillInt8NAX.enabled else {
            throw XCTSkip("AffinePrefillInt8NAX disabled on non-NAX")
        }
        MLXRandom.seed(555)
        let m = 128, k = 17408, n = 256, blockSize = 1024
        let x = (MLXRandom.normal([1, m, k]) * 0.25).asType(.bfloat16)
        let signs = MLX.where(MLXRandom.uniform(0..<1, [k]) .> 0.5, MLXArray(Float(1.0)), MLXArray(Float(-1.0)))
        let w = (MLXRandom.normal([n, k]) * 0.2).asType(.bfloat16)
        let (qw, s, b) = quantized(w, groupSize: 128, bits: 2, mode: .affine)
        eval(x, signs, qw, s, b!)

        guard let got = AffinePrefillInt8NAX.bonsaiMatmul(
            x, signs: signs, blockSize: blockSize,
            weight: qw, scales: s.asType(.float16), biases: b!.asType(.float16),
            groupSize: 128, bits: 2)
        else {
            XCTFail("bonsaiMatmul returned nil for K=17408")
            return
        }
        let rot = jangHadamardActivation(x, signs: signs, blockSize: blockSize)
        let ref = quantizedMM(
            rot, qw, scales: s.asType(.bfloat16), biases: b!.asType(.bfloat16),
            transpose: true, groupSize: 128, bits: 2, mode: .affine)
        eval(got, ref)
        let rel = sqrt(sum(pow(got.asType(.float32) - ref.asType(.float32), 2))).item(Float.self)
            / Swift.max(1e-6 as Float, sqrt(sum(pow(ref.asType(.float32), 2))).item(Float.self))
        XCTAssertLessThan(rel, 0.03, "Bonsai wide-K 17408 relL2=\(rel)")
        print(String(format: "Bonsai wide-K (17408) 2-pass FWHT+INT8 parity PASSED (relL2=%.4f)", rel))
    }

    func testQwen4ExpRealProfile() async throws {
        try requireGPU()
        guard ProcessInfo.processInfo.environment["VMLX_PROFILE_QWEN4"] == "1" else {
            throw XCTSkip("Set VMLX_PROFILE_QWEN4=1 to run live Qwen4-35B-A3B profiler")
        }
        let modelPath = ProcessInfo.processInfo.environment["VMLX_PROFILE_MODEL"]
            ?? "/Volumes/EricMLWork/models/OsaurusAI/Qwen4-35B-A3B-JANG_4M"
        let dir = URL(fileURLWithPath: modelPath)
        guard FileManager.default.fileExists(atPath: dir.path) else {
            throw XCTSkip("Model not found at \(modelPath)")
        }

        let tLoad0 = Date().timeIntervalSinceReferenceDate
        let container = try await VLMModelFactory.shared.loadContainer(
            from: dir, using: ProfileDummyTokenizerLoader())
        let loadSec = Date().timeIntervalSinceReferenceDate - tLoad0
        print(String(format: "Loaded %@ in %.2fs [NO_NAX=%@]",
                     dir.lastPathComponent, loadSec,
                     ProcessInfo.processInfo.environment["VMLX_EMULATE_NO_NAX"] ?? "0"))

        await container.perform { context in
            Self.runQwen4Profile(context: context)
        }
    }

    private static func runQwen4Profile(context: ModelContext) {
            let model = context.model
            guard let qwen4 = model as? Qwen4Exp else {
                print("Model type is \(type(of: model)), not Qwen4Exp")
                return
            }
            LaneQMM.installForSpeculativeOrBatchedTarget(qwen4)

            // 1. Prefill S=2048
            do {
                let cache = qwen4.newCache(parameters: nil)
                let tokens = MLXArray((0..<2048).map { Int32(($0 % 1000) + 100) }).reshaped(1, 2048)
                eval(tokens)
                let wOut = qwen4(tokens[0..., 0..<128], cache: qwen4.newCache(parameters: nil))
                eval(wOut)

                let t0 = Date().timeIntervalSinceReferenceDate
                let out = qwen4(tokens, cache: cache)
                eval(out)
                let dt = Date().timeIntervalSinceReferenceDate - t0
                print(String(format: "[PROFILE] Prefill S=2048: %.1f ms (%.1f pp/s)", dt * 1000.0, 2048.0 / dt))
            }

            // 2. Decode & Verify S = 1, 4, 8, 12, 16 at ctx=256
            let baseTokens = MLXArray((0..<256).map { Int32(($0 % 1000) + 100) }).reshaped(1, 256)
            for s in [1, 4, 8, 12, 16] {
                let cache = qwen4.newCache(parameters: nil)
                eval(qwen4(baseTokens, cache: cache))
                let stepToks = MLXArray((0..<s).map { Int32($0 + 500) }).reshaped(1, s)
                eval(stepToks)
                let stepIntToks = (0..<s).map { $0 + 500 }

                // Warmup 3 steps
                for _ in 0..<3 {
                    let cTmp = qwen4.newCache(parameters: nil)
                    eval(qwen4(baseTokens, cache: cTmp))
                    if s == 1 {
                        eval(qwen4(stepToks, cache: cTmp))
                    } else {
                        let parents = Array(-1 ..< (s - 1))
                        let scope = DFlash2TreeScope(plan: DFlash2TreePlan(tokens: stepIntToks, parents: parents))
                        let res = qwen4.dflash2TreeForward(stepToks, cache: cTmp, captureLayerIDs: [19, 23, 27, 31, 35], scope: scope)
                        eval(res.0)
                    }
                }

                // Measure 10 consecutive steps
                let runs = 10
                var timesMs: [Double] = []
                for _ in 0..<runs {
                    if s == 1 {
                        let t0 = Date().timeIntervalSinceReferenceDate
                        let out = qwen4(stepToks, cache: cache)
                        eval(out)
                        timesMs.append((Date().timeIntervalSinceReferenceDate - t0) * 1000.0)
                    } else {
                        let parents = Array(-1 ..< (s - 1))
                        let scope = DFlash2TreeScope(plan: DFlash2TreePlan(tokens: stepIntToks, parents: parents))
                        let t0 = Date().timeIntervalSinceReferenceDate
                        let res = qwen4.dflash2TreeForward(stepToks, cache: cache, captureLayerIDs: [19, 23, 27, 31, 35], scope: scope)
                        eval(res.0)
                        timesMs.append((Date().timeIntervalSinceReferenceDate - t0) * 1000.0)
                        _ = qwen4.dflash2CommitTree(cache: cache, scope: scope, keptRows: [0])
                    }
                }
                timesMs.sort()
                let med = timesMs[runs / 2]
                let minMs = timesMs.first!
                print(String(format: "[PROFILE] Forward S=%2d: median=%.2f ms, min=%.2f ms (%.1f steps/s)", s, med, minMs, 1000.0 / med))
            }
    }
}
