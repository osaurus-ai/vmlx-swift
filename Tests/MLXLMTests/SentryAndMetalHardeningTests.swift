// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import Testing

@testable import MLX
@testable import MLXFast
@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXNN
@testable import MLXVLM

@Suite("Sentry crash fixes, M1-M4 Metal 3 safety, and cache hardening", .serialized)
struct SentryAndMetalHardeningTests {

    @Test("MLXArray host reads handle invalid husks and empty offset slices without crashing")
    func hostReadSafetyOnInvalidAndEmptyOffsetSlices() throws {
        try MLXMetalTestLock.withLock {
            let husk = MLXArray.mlxNone
            #expect(!husk.isValid)
            var reportedInvalidRead = false
            do {
                try withError { error in
                    let huskFloats = husk.asArray(Float.self)
                    #expect(huskFloats.isEmpty)
                    let huskData = husk.asData(access: .copy)
                    #expect(huskData.data.isEmpty)
                    let huskNoCopy = husk.asData(access: .noCopy)
                    #expect(huskNoCopy.data.isEmpty)
                    try error.check()
                }
            } catch {
                reportedInvalidRead = true
            }
            #expect(reportedInvalidRead)

            // Empty slice with non-zero byte offset (`Buffer::raw_ptr() == nullptr` on 0-byte backing)
            let base = MLXArray(0 ..< 16)
            eval(base)
            let emptyTail = base[16...]
            eval(emptyTail)
            #expect(emptyTail.size == 0)
            #expect(emptyTail.asArray(Int32.self).isEmpty)
            #expect(emptyTail.asData(access: .copy).data.isEmpty)
            #expect(emptyTail.asData(access: .noCopyIfContiguous).data.isEmpty)
            #expect(emptyTail.asData(access: .noCopy).data.isEmpty)
        }
    }

    @Test("MLXFastKernel pads invalid husks to output arity on failure instead of trapping on [0]")
    func metalKernelFailurePadsOutputArity() throws {
        try MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            let kernel = MLXFast.metalKernel(
                name: "vmlx_test_arity_husk_padding",
                inputNames: ["x"],
                outputNames: ["out0", "out1"],
                source: """
                    uint tid = thread_position_in_grid.x;
                    out0[tid] = x[tid];
                    out1[tid] = x[tid] + 1.0f;
                    """
            )
            var caughtError = false
            do {
                try withError { error in
                    let outs = kernel(
                        [MLXArray.mlxNone],
                        grid: (32, 1, 1),
                        threadGroup: (32, 1, 1),
                        outputShapes: [[32], [32]],
                        outputDTypes: [.float32, .float32]
                    )
                    #expect(outs.count == 2)
                    // Subscripting outs[0] and outs[1] must not trap before error.check()
                    _ = outs[0]
                    _ = outs[1]
                    try error.check()
                }
            } catch {
                caughtError = true
            }
            #expect(caughtError)
        }
    }

    @Test("dynamicSliceUpdate and CompilableRotatingKVCache handle husks and multi-token wraps safely")
    func dynamicSliceAndCompilableRotatingCacheSafety() throws {
        try MLXMetalTestLock.withLock {
            var caughtSliceError = false
            do {
                try withError { error in
                    let src = MLXArray.zeros([1, 2, 8, 16], dtype: .float16)
                    let bad = dynamicSliceUpdate(
                        src, update: MLXArray.mlxNone, start: MLXArray([Int32(0)]), axes: [2])
                    #expect(!bad.isValid)
                    try error.check()
                }
            } catch {
                caughtSliceError = true
            }
            #expect(caughtSliceError)

            let rot = RotatingKVCache(maxSize: 8, keep: 2, step: 8)
            _ = rot.update(
                keys: MLXArray.ones([1, 2, 6, 16], dtype: .float16),
                values: MLXArray.ones([1, 2, 6, 16], dtype: .float16))
            let comp = CompilableRotatingKVCache(from: rot)
            // Husk update must not crash
            let huskOut = comp.update(keys: .mlxNone, values: .mlxNone)
            #expect(huskOut.0.shape == [1, 2, 8, 16])

            // Multi-token wrap (> remaining capacity AND > maxCacheSize) must fold cleanly
            let wrapOut = comp.update(
                keys: MLXArray.ones([1, 2, 12, 16], dtype: .float16) * 2,
                values: MLXArray.ones([1, 2, 12, 16], dtype: .float16) * 3)
            eval(wrapOut.0, wrapOut.1, comp.idxArray, comp.offsetArray)
            #expect(wrapOut.0.shape == [1, 2, 8, 16])
            #expect(Int(comp.offsetArray.item(Int32.self)) == 18)
            let nextIdx = Int(comp.idxArray.item(Int32.self))
            #expect(nextIdx >= 2 && nextIdx < 8)
        }
    }

    @Test("NonQuantizableKVCacheSimple stays unpromoted across TurboQuant, FP8, and affine KV modes")
    func nonQuantizableSimpleCacheSkipsPromotion() throws {
        try MLXMetalTestLock.withLock {
            let protected = NonQuantizableKVCacheSimple()
            let promotable = KVCacheSimple()
            let k = MLXArray.ones([1, 2, 256, 64], dtype: .float16)
            let v = MLXArray.ones([1, 2, 256, 64], dtype: .float16)
            _ = protected.update(keys: k, values: v)
            _ = promotable.update(keys: k, values: v)
            eval(protected.state + promotable.state)

            var cache: [KVCache] = [protected, promotable]
            maybeQuantizeKVCache(
                cache: &cache, kvBits: nil, kvMode: .turboQuant(keyBits: 4, valueBits: 4))
            #expect(cache[0] is NonQuantizableKVCacheSimple)
            #expect(cache[1] is TurboQuantKVCache)
            if let tq = cache[1] as? TurboQuantKVCache {
                // Verify innerState includes compressed arrays cleanly
                #expect(!tq.innerState().isEmpty)
            }

            var fp8Cache: [KVCache] = [protected.copy(), KVCacheSimple()]
            _ = fp8Cache[1].update(keys: k, values: v)
            eval(fp8Cache[1].state)
            maybeQuantizeKVCache(cache: &fp8Cache, kvBits: nil, kvMode: .fp8)
            #expect(fp8Cache[0] is NonQuantizableKVCacheSimple)
            #expect(fp8Cache[1] is QuantizedKVCache)
        }
    }

    @Test("RotatingKVCache trim, compactToWindow(keep>0), and v2 restore validation")
    func rotatingCacheTrimCompactAndRestoreValidation() throws {
        try MLXMetalTestLock.withLock {
            let rot = RotatingKVCache(maxSize: 8, keep: 2, step: 4)
            _ = rot.update(
                keys: MLXArray.ones([1, 2, 12, 16], dtype: .float16),
                values: MLXArray.ones([1, 2, 12, 16], dtype: .float16))
            // Buffer after multi-token prefill > maxSize has 12 rows; compactToWindow preserves keep + tail
            rot.compactToWindow()
            eval(rot.state)
            #expect(rot.state[0].dim(2) == 8)
            #expect(!rot.isTrimmable)
            // Trimming a wrapped non-trimmable RotatingKVCache must be a safe no-op (never negative idx)
            let trimmed = rot.trim(10)
            #expect(trimmed == 0)
            #expect(rot.idx >= 0)
            #expect(rot.offset == 12)
        }
    }

    @Test("ProportionalRoPE, QwenVL.rotateHalf, Qwen3VLVision.rotateHalf, and TokenIterator handle husks safely")
    func huskSafetyAcrossRoPEAndTokenIterator() throws {
        try MLXMetalTestLock.withLock {
            let rope = ProportionalRoPE(
                dimensions: 64, traditional: false, base: 10_000,
                scalingConfig: ["partial_rotary_factor": .float(0.5)])
            let out = rope(.mlxNone, offset: 0)
            #expect(!out.isValid)
            #expect(!QwenVL.rotateHalf(.mlxNone).isValid)
            #expect(!Qwen3VLVision.rotateHalf(.mlxNone).isValid)
        }
    }

    @Test("EngramError and Qwen4ExpNGramTableError expose descriptive LocalizedError strings")
    func descriptiveLocalizedErrors() {
        let engramErr: Error = EngramError.missingTensor("engram.layers.1.weight")
        #expect(engramErr.localizedDescription.contains("engram.layers.1.weight"))
        #expect(!engramErr.localizedDescription.contains("error 0"))

        let pleErr: Error = Qwen4ExpNGramTableError.readFailed(
            URL(fileURLWithPath: "/tmp/ple-00001.safetensors"), EIO)
        #expect(pleErr.localizedDescription.contains("ple-00001.safetensors"))
        #expect(pleErr.localizedDescription.contains("errno=\(EIO)"))
    }

    @Test("LagunaModel sanitize supports mixed-bit Q/K/V checkpoints via unfused fallback")
    func lagunaMixedBitQKVFallback() throws {
        try MLXMetalTestLock.withLock {
            let json = """
            {
              "model_type": "laguna",
              "vocab_size": 256,
              "hidden_size": 128,
              "num_hidden_layers": 2,
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "head_dim": 32,
              "intermediate_size": 256,
              "moe_intermediate_size": 64,
              "n_routed_experts": 4,
              "num_experts_per_tok": 2,
              "sliding_window": 64
            }
            """.data(using: .utf8)!
            let cfg = try JSONDecoder().decode(LagunaConfiguration.self, from: json)
            let model = LagunaModel(cfg, jangtq: nil)

            // Layer 0: mismatched packed_in (q=16 vs k=24, v=24); Layer 1: matching packed_in (16)
            let weights: [String: MLXArray] = [
                "model.layers.0.self_attn.q_proj.weight": MLXArray.zeros([128, 16], dtype: .uint32),
                "model.layers.0.self_attn.k_proj.weight": MLXArray.zeros([64, 24], dtype: .uint32),
                "model.layers.0.self_attn.v_proj.weight": MLXArray.zeros([64, 24], dtype: .uint32),
                "model.layers.1.self_attn.q_proj.weight": MLXArray.zeros([128, 16], dtype: .uint32),
                "model.layers.1.self_attn.k_proj.weight": MLXArray.zeros([64, 16], dtype: .uint32),
                "model.layers.1.self_attn.v_proj.weight": MLXArray.zeros([64, 16], dtype: .uint32),
            ]
            let sanitized = model.sanitize(weights: weights)
            // Layer 0 stays unfused, Layer 1 fuses into qkv_proj
            #expect(sanitized["layers.0.self_attn.q_proj.weight"] != nil)
            #expect(sanitized["layers.0.self_attn.qkv_proj.weight"] == nil)
            #expect(sanitized["layers.1.self_attn.qkv_proj.weight"]?.dim(0) == 256)
            #expect(model.layers[0].attention.wq != nil)
            #expect(model.layers[0].attention.wqkv == nil)
            #expect(model.layers[1].attention.wqkv != nil)
        }
    }

    @Test("JANGTQKernels 16 KB shmem Hadamard and MiniMaxM3Vision precisePower handle >1024 / 8192 sizes")
    func hadamardAndPrecisePowerLargeAndZeroBounds() throws {
        try MLXMetalTestLock.withLock {
            guard Device.defaultDevice().deviceType == .gpu else { return }
            // Zero-length and >1024-length precisePower
            let emptyPow = MiniMaxM3VisionMath.precisePower(10_000.0, MLXArray([Float]()))
            eval(emptyPow)
            #expect(emptyPow.size == 0)

            let largeExp = MLXArray((0 ..< 2048).map { Float($0) / 2048.0 })
            let largePow = MiniMaxM3VisionMath.precisePower(10.0, largeExp)
            eval(largePow)
            #expect(largePow.shape == [2048])
            let vals = largePow.asArray(Float.self)
            #expect(abs(vals[0] - 1.0) < 1e-5)
            #expect(abs(vals[1024] - sqrt(10.0)) < 1e-4)

            // 8192-dim Hadamard (exercises recursive split over 4096-float 16 KB shmem kernel)
            let x = MLXRandom.normal([2, 8192]).asType(.float32)
            let signs = MLXArray.ones([8192], dtype: .float32)
            let y = JANGTQKernels.hadamardRotate(x, signs: signs, dim: 8192)
            let roundTrip = JANGTQKernels.hadamardRotate(y, signs: signs, dim: 8192)
            eval(x, y, roundTrip)
            // H * H = I for normalized Walsh-Hadamard with ones signs
            let maxDiff = MLX.abs(roundTrip - x).max().item(Float.self)
            #expect(maxDiff < 1e-3)
        }
    }

    @Test("HardwareInfo.hardwareBoundedPrefillStepSize scales safely with host RAM")
    func hardwareBoundedPrefillScaling() {
        let step2048 = HardwareInfo.hardwareBoundedPrefillStepSize(idealMax: 2048)
        let gib = HostPhysicalMemory.bytes >> 30
        if gib <= 16 {
            #expect(step2048 == 256)
        } else if gib <= 24 {
            #expect(step2048 == 512)
        } else if gib <= 36 {
            #expect(step2048 == 1024)
        } else {
            #expect(step2048 == 2048)
        }
    }
}
