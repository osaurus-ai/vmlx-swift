// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

@Suite("Wave 2B NAX & Metal 3 kernel parity", .serialized)
struct Wave2BKernelParityTests {
    /// Reference FP32 sequential GDN recurrence matching `gatedDeltaOps` / `vlmGatedDeltaPrefillTiled`.
    private static func gdnReference(
        q: MLXArray, k: MLXArray, v: MLXArray,
        a: MLXArray, b: MLXArray, aLog: MLXArray, dtBias: MLXArray,
        state: MLXArray
    ) -> (MLXArray, MLXArray) {
        let B = q.dim(0), T = q.dim(1), Hk = q.dim(2), Dk = q.dim(3)
        let Hv = v.dim(2), Dv = v.dim(3)
        let qF = (Hv == Hk ? q : MLX.repeated(q, count: Hv / Hk, axis: 2)).asType(.float32)
        let kF = (Hv == Hk ? k : MLX.repeated(k, count: Hv / Hk, axis: 2)).asType(.float32)
        let vF = v.asType(.float32)
        let aF = a.asType(.float32) + dtBias.asType(.float32)
        let sp = MLX.where(aF .> Float(20.0), aF, MLX.log(1.0 + MLX.exp(aF)))
        let g = MLX.exp(-MLX.exp(aLog.asType(.float32)) * sp) // [B, T, Hv]
        let beta = sigmoid(b.asType(.float32)) // [B, T, Hv]

        var s = state.asType(.float32) // [B, Hv, Dv, Dk]
        var outs: [MLXArray] = []
        outs.reserveCapacity(T)
        for t in 0 ..< T {
            let qt = qF[0..., t, 0..., 0...].reshaped(B, Hv, 1, Dk)
            let kt = kF[0..., t, 0..., 0...].reshaped(B, Hv, 1, Dk)
            let vt = vF[0..., t, 0..., 0...] // [B, Hv, Dv]
            let gt = g[0..., t, 0...].reshaped(B, Hv, 1, 1)
            let bt = beta[0..., t, 0...].reshaped(B, Hv, 1)
            s = s * gt
            let kvMem = (s * kt).sum(axis: -1) // [B, Hv, Dv]
            let delta = (vt - kvMem) * bt // [B, Hv, Dv]
            s = s + delta.reshaped(B, Hv, Dv, 1) * kt
            let yt = (s * qt).sum(axis: -1) // [B, Hv, Dv]
            outs.append(yt)
        }
        return (stacked(outs, axis: 1).asType(q.dtype), s)
    }

    @Test("GatedDeltaWY32NAX matches FP32 reference across T=100 (non-multiple of 32) and T=256 with non-zero state")
    func gdnWY32NAXParity() {
        guard LaneQMM.available(), Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(42)
        for dtype in [DType.bfloat16, DType.float16] {
            for T in [100, 256] {
                let B = 1, Hk = 4, Hv = 8, D = 128
                let qRaw = MLXRandom.normal([B, T, Hk, D]).asType(dtype)
                let kRaw = MLXRandom.normal([B, T, Hk, D]).asType(dtype)
                let inv = Float(1.0 / sqrt(Double(D)))
                let q = (MLXArray(inv * inv, dtype: dtype) * MLXFast.rmsNorm(qRaw, weight: MLXArray.mlxNone, eps: 1e-6))
                let k = (MLXArray(inv, dtype: dtype) * MLXFast.rmsNorm(kRaw, weight: MLXArray.mlxNone, eps: 1e-6))
                let v = (MLXRandom.normal([B, T, Hv, D]) * Float(0.25)).asType(dtype)
                let a = (MLXRandom.normal([B, T, Hv]) * Float(0.5) - Float(1.5)).asType(dtype)
                let b = (MLXRandom.normal([B, T, Hv]) * Float(0.5) - Float(0.5)).asType(dtype)
                let aLog = (MLXRandom.normal([Hv]) * Float(0.2) - Float(1.0)).asType(.float32)
                let dtBias = (MLXRandom.normal([Hv]) * Float(0.2)).asType(dtype)
                let initState = (MLXRandom.normal([B, Hv, D, D]) * Float(0.05)).asType(.float32)

                let (refOut, refState) = Self.gdnReference(
                    q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: initState)
                guard let (wyOut, wyState) = GatedDeltaWY32NAX.run(
                    q: q, k: k, v: v, gOrA: a, b: b, aLog: aLog, dtBias: dtBias,
                    state: initState, fusedG: true, force: true)
                else {
                    Issue.record("GatedDeltaWY32NAX.run returned nil on NAX GPU")
                    return
                }
                eval(refOut, refState, wyOut, wyState)

                let outDiff = abs(wyOut.asType(.float32) - refOut.asType(.float32)).max().item(Float.self)
                let stateDiff = abs(wyState - refState).max().item(Float.self)
                #expect(!outDiff.isNaN && !stateDiff.isNaN)
                let outTol: Float = dtype == .bfloat16 ? 0.03 : 0.015
                let stateTol: Float = dtype == .bfloat16 ? 0.03 : 0.015
                #expect(outDiff < outTol, "T=\(T) dtype=\(dtype) outDiff=\(outDiff)")
                #expect(stateDiff < stateTol, "T=\(T) dtype=\(dtype) stateDiff=\(stateDiff)")
            }
        }
    }

    @Test("JANGHPrefillInt8Kernel BN=128 is bit-exact with BN=64 across bits 2, 3, 4 (routed & dense)")
    func janghBN128ExactParity() {
        guard JANGTPrefillKernel.usesNAX, Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(7)
        let savedBN = getenv("VMLX_JANGH_PREFILL_INT8_BN").map { String(cString: $0) }
        defer {
            if let savedBN { setenv("VMLX_JANGH_PREFILL_INT8_BN", savedBN, 1) }
            else { unsetenv("VMLX_JANGH_PREFILL_INT8_BN") }
        }
        let M = 137, K = 512, N = 512, E = 4
        let x = MLXRandom.normal([M, K]).asType(.bfloat16)
        let sortedIDs = MLXArray((0 ..< M).map { Int32($0 * E / M) })
        let plan = JANGTPrefillKernel.expertTilePlan(sortedIndices: sortedIDs, experts: E)

        for bits in [2, 3, 4] {
            let words = (K / 32) * bits
            let packed = MLXRandom.randInt(low: 0, high: Int(Int32.max), [E, N, words]).asType(.uint32)
            let scales = (abs(MLXRandom.normal([E, N])) * Float(0.05) + Float(0.01)).asType(.float16)
            let alpha: Float = 0.85, beta: Float = 0.06

            setenv("VMLX_JANGH_PREFILL_INT8_BN", "64", 1)
            let out64 = JANGHPrefillInt8Kernel.projectDown(
                x, packed: packed, scales: scales, bits: bits, alpha: alpha, beta: beta,
                sortedIDs: sortedIDs, plan: plan, outputDType: .bfloat16)
            setenv("VMLX_JANGH_PREFILL_INT8_BN", "128", 1)
            let out128 = JANGHPrefillInt8Kernel.projectDown(
                x, packed: packed, scales: scales, bits: bits, alpha: alpha, beta: beta,
                sortedIDs: sortedIDs, plan: plan, outputDType: .bfloat16)
            guard let o64 = out64, let o128 = out128 else {
                Issue.record("JANGHPrefillInt8Kernel.projectDown returned nil for bits=\(bits)")
                return
            }
            eval(o64, o128)
            let diff = abs(o128.asType(.float32) - o64.asType(.float32)).max().item(Float.self)
            #expect(diff == 0.0, "Routed JANGH bits=\(bits) BN=128 vs BN=64 diff=\(diff)")

            // Also test dense BN=128 vs BN=64
            let denseP = packed[0 ..< 1]
            let denseS = scales[0 ..< 1]
            setenv("VMLX_JANGH_PREFILL_INT8_BN", "64", 1)
            let d64 = JANGHPrefillInt8Kernel.projectDense(
                x, packed: denseP, scales: denseS, bits: bits, alpha: alpha, beta: beta,
                rotateInputH32: false, inputPreRotatedH32: true, outputDType: .bfloat16)
            setenv("VMLX_JANGH_PREFILL_INT8_BN", "128", 1)
            let d128 = JANGHPrefillInt8Kernel.projectDense(
                x, packed: denseP, scales: denseS, bits: bits, alpha: alpha, beta: beta,
                rotateInputH32: false, inputPreRotatedH32: true, outputDType: .bfloat16)
            guard let u64 = d64, let u128 = d128 else {
                Issue.record("JANGHPrefillInt8Kernel.projectDense returned nil for bits=\(bits)")
                return
            }
            eval(u64, u128)
            let dDiff = abs(u128.asType(.float32) - u64.asType(.float32)).max().item(Float.self)
            #expect(dDiff == 0.0, "Dense JANGH bits=\(bits) BN=128 vs BN=64 diff=\(dDiff)")
        }
    }

    @Test("Metal3LaneQMM Q6 multi-row matches QuantizedLinear on M=2..4")
    func metal3Q6MultiRowParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(11)
        let K = 512, N = 128
        let linear1 = Linear(weight: (MLXRandom.normal([N, K]) * Float(0.05)).asType(.bfloat16))
        let linear2 = Linear(weight: (MLXRandom.normal([N, K]) * Float(0.05)).asType(.bfloat16))
        let q1 = linear1.toQuantized(groupSize: 64, bits: 6, mode: .affine) as! QuantizedLinear
        let q2 = linear2.toQuantized(groupSize: 64, bits: 6, mode: .affine) as! QuantizedLinear
        eval(q1, q2)

        for m in [2, 3, 4] {
            let x = MLXRandom.normal([1, m, K]).asType(.bfloat16)
            let ref1 = q1(x).asType(.bfloat16)
            let ref2 = q2(x).asType(.bfloat16)
            let refGU = (silu(ref1.asType(.float32)) * ref2.asType(.float32)).asType(.bfloat16)

            guard let dual = Metal3LaneQMM.fusedDual(x, first: q1, second: q2),
                  let gu = Metal3LaneQMM.fusedGateUpSwiGLU(x, gate: q1, up: q2)
            else {
                Issue.record("Metal3LaneQMM Q6 multi-row returned nil for m=\(m)")
                return
            }
            eval(ref1, ref2, refGU, dual.0, dual.1, gu)
            let d1 = abs(dual.0.asType(.float32) - ref1.asType(.float32)).max().item(Float.self)
            let d2 = abs(dual.1.asType(.float32) - ref2.asType(.float32)).max().item(Float.self)
            let dGU = abs(gu.asType(.float32) - refGU.asType(.float32)).max().item(Float.self)
            #expect(d1 < 0.05 && d2 < 0.05 && dGU < 0.1, "m=\(m) d1=\(d1) d2=\(d2) dGU=\(dGU)")
        }
    }

    @Test("ResidentSafetensorsReader.loadMatching loads only matching keys without extra tensors")
    func residentSafetensorsLoadMatching() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("vmlx-load-matching-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let url = dir.appendingPathComponent("shard.safetensors")
        let tensors: [String: MLXArray] = [
            "visual.patch.weight": MLXArray([Float(1), 2, 3, 4]),
            "visual.norm.weight": MLXArray([Float(5), 6]),
            "language_model.layers.0.weight": MLXArray([Float(99), 100, 101, 102]),
        ]
        try MLX.save(arrays: tensors, metadata: ["format": "pt"], url: url)

        let (loaded, meta) = try ResidentSafetensorsReader.loadMatching(url: url) {
            $0.hasPrefix("visual.")
        }
        #expect(meta["format"] == "pt")
        #expect(Set(loaded.keys) == Set(["visual.patch.weight", "visual.norm.weight"]))
        eval(loaded["visual.patch.weight"]!)
        #expect(loaded["visual.patch.weight"]!.asArray(Float.self) == [1, 2, 3, 4])
    }

    @Test("Packed QSA decode rounds the fused gate like separate MLX operations",
          arguments: [DType.bfloat16, .float16])
    func qsaQ8KVGateParity(dtype: DType) {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(394)
        let keys = MLXRandom.normal([1, 2, 128, 256]).asType(dtype)
        let values = MLXRandom.normal([1, 2, 128, 256]).asType(dtype)
        let (k, v) = QSAQ8KV.quantizeKV(keys: keys, values: values)
        let query = MLXRandom.normal([1, 4, 1, 256]).asType(dtype)
        let gate = MLXRandom.normal([1, 1, 1024]).asType(dtype)
        let sparse = MLXArray((0 ..< 40).map { Int32(3 * $0) })
        for indices in [nil, sparse] {
            let plain = QSAQ8KV.attendDecode(
                queries: query, keys: k, values: v, scale: 1.0 / 16, selectedIndices: indices)
            let expected = plain.reshaped(1, 1, 1024) * sigmoid(gate)
            let fused = QSAQ8KV.attendDecode(
                queries: query, keys: k, values: v, scale: 1.0 / 16, selectedIndices: indices, gate: gate)
            #expect(abs(fused - expected).max().item(Float.self) == 0)
        }
    }

    @Test("QSAQ8KV quantize/dequantize, Split-K decode (dense+sparse+gate), multi-row verify, and sparse prefill (NAX+M3+gate) match BF16 reference")
    func qsaQ8KVEndToEndParity() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(23)

        // 1. Quantize + Dequantize accuracy + exact rowBytes across D=64, 128, 256
        for d in [64, 128, 256] {
            let k = (MLXRandom.normal([1, 2, 37, d]) * Float(0.6)).asType(.bfloat16)
            let v = (MLXRandom.normal([1, 2, 37, d]) * Float(0.6)).asType(.bfloat16)
            let (kq, vq) = QSAQ8KV.quantizeKV(keys: k, values: v)
            #expect(kq.dtype == .uint8 && kq.dim(3) == QSAQ8KV.rowBytes(headDim: d))
            let (kd, vd) = QSAQ8KV.dequantizeKV(keys: kq, values: vq, headDim: d, dtype: .bfloat16)
            eval(k, v, kd, vd)
            let kErr = abs(kd.asType(.float32) - k.asType(.float32)).max().item(Float.self)
            let vErr = abs(vd.asType(.float32) - v.asType(.float32)).max().item(Float.self)
            #expect(kErr < 0.03 && vErr < 0.03, "D=\(d) kErr=\(kErr) vErr=\(vErr)")
        }

        // 2. Split-K Decode (dense + sparse + fused gate) & Multi-row verify & Sparse Prefill (NAX + Metal 3)
        let Hq = 16, Hkv = 2, D = 256, N = 320
        let scale = Float(1.0 / sqrt(Double(D)))
        let kBF = (MLXRandom.normal([1, Hkv, N, D]) * Float(0.3)).asType(.bfloat16)
        let vBF = (MLXRandom.normal([1, Hkv, N, D]) * Float(0.3)).asType(.bfloat16)
        let (kQ8, vQ8) = QSAQ8KV.quantizeKV(keys: kBF, values: vBF)
        let (kDq, vDq) = QSAQ8KV.dequantizeKV(keys: kQ8, values: vQ8, headDim: D, dtype: .bfloat16)

        // 2a. S == 1 dense & sparse Split-K decode with and without fused gate
        let q1 = (MLXRandom.normal([1, Hq, 1, D]) * Float(0.3)).asType(.bfloat16)
        let gate1 = (MLXRandom.normal([1, 1, Hq * D]) * Float(0.5)).asType(.bfloat16)
        let refDense1 = MLXFast.scaledDotProductAttention(
            queries: q1, keys: kDq, values: vDq, scale: scale, mask: .none)
        let refDense1Gated = refDense1.transposed(0, 2, 1, 3).reshaped(1, 1, Hq * D) * sigmoid(gate1)
        let gotDense1 = QSAQ8KV.attendDecode(queries: q1, keys: kQ8, values: vQ8, scale: scale)
        let gotDense1Gated = QSAQ8KV.attendDecode(
            queries: q1, keys: kQ8, values: vQ8, scale: scale, gate: gate1)

        let selIdx = MLXArray((0 ..< 96).map { Int32($0 * 3 + 1) })
        let refSparse1 = MLXFast.scaledDotProductAttention(
            queries: q1, keys: kDq[0..., 0..., selIdx, 0...], values: vDq[0..., 0..., selIdx, 0...],
            scale: scale, mask: .none)
        let refSparse1Gated = refSparse1.transposed(0, 2, 1, 3).reshaped(1, 1, Hq * D) * sigmoid(gate1)
        let gotSparse1Gated = QSAQ8KV.attendDecode(
            queries: q1, keys: kQ8, values: vQ8, scale: scale, selectedIndices: selIdx, gate: gate1)

        eval(refDense1, refDense1Gated, gotDense1, gotDense1Gated, refSparse1Gated, gotSparse1Gated)
        let d1Diff = abs(gotDense1.asType(.float32) - refDense1.asType(.float32)).max().item(Float.self)
        let d1GDiff = abs(gotDense1Gated.asType(.float32) - refDense1Gated.asType(.float32)).max().item(Float.self)
        let s1GDiff = abs(gotSparse1Gated.asType(.float32) - refSparse1Gated.asType(.float32)).max().item(Float.self)
        #expect(d1Diff < 0.015 && d1GDiff < 0.015 && s1GDiff < 0.015, "d1=\(d1Diff) d1G=\(d1GDiff) s1G=\(s1GDiff)")

        // 2b. Multi-row dense attend (S == 4) on Q8 KV
        let q4 = (MLXRandom.normal([1, Hq, 4, D]) * Float(0.3)).asType(.bfloat16)
        let refMulti4 = MultiRowDecodeAttention.attend(queries: q4, keys: kDq, values: vDq, scale: scale)
        let gotMulti4 = MultiRowDecodeAttention.attend(queries: q4, keys: kQ8, values: vQ8, scale: scale)
        eval(refMulti4, gotMulti4)
        let m4Diff = abs(gotMulti4.asType(.float32) - refMulti4.asType(.float32)).max().item(Float.self)
        #expect(m4Diff < 0.01, "m4Diff=\(m4Diff)")

        // 2c. Sparse prefill (NAX Split2 & Metal 3) with Q8 KV + fused sigmoid gate
        let M = 16, tileRows = 4, numTiles = M / tileRows, ratio = 4, activeCap = 8, maxTailLen = 8
        let qM = (MLXRandom.normal([1, Hq, M, D]) * Float(0.3)).asType(.bfloat16)
        let gateM = (MLXRandom.normal([1, M, Hq * D]) * Float(0.5)).asType(.bfloat16)
        var ab = [Int32](repeating: 0, count: numTiles * activeCap)
        var av = [UInt32](repeating: 0, count: numTiles * activeCap)
        var tv = [UInt32](repeating: 0, count: numTiles * maxTailLen)
        var tm = [Int32](repeating: 0, count: numTiles * 4)
        for tile in 0 ..< numTiles {
            for i in 0 ..< 6 {
                ab[tile * activeCap + i] = Int32(tile * 4 + i * 3)
                av[tile * activeCap + i] = 0b1111
            }
            let tailStart = N - M + tile * tileRows
            for k in 0 ..< tileRows {
                // causal within tile
                var msk: UInt32 = 0
                for r in k ..< tileRows { msk |= (1 << r) }
                tv[tile * maxTailLen + k] = msk
            }
            tm[tile * 4 + 0] = 6
            tm[tile * 4 + 1] = Int32(tailStart)
            tm[tile * 4 + 2] = Int32(tileRows)
            tm[tile * 4 + 3] = Int32(tileRows)
        }
        let abA = MLXArray(ab).reshaped(numTiles, activeCap)
        let avA = MLXArray(av).reshaped(numTiles, activeCap)
        let tvA = MLXArray(tv).reshaped(numTiles, maxTailLen)
        let tmA = MLXArray(tm).reshaped(numTiles, 4)

        let refPrefill = MultiRowDecodeAttention.attendSparseQSAPrefill(
            queries: qM, keys: kDq, values: vDq, scale: scale,
            activeBlocks: abA, activeVis: avA, tailVis: tvA, tileMeta: tmA,
            activeCap: activeCap, maxTailLen: maxTailLen, compressRatio: ratio,
            numTiles: numTiles, tileRows: tileRows)
        let refPrefillGated = refPrefill.transposed(0, 2, 1, 3).reshaped(1, M, Hq * D) * sigmoid(gateM)

        let gotPrefillQ8NAX = MultiRowDecodeAttention.attendSparseQSAPrefill(
            queries: qM, keys: kQ8, values: vQ8, scale: scale,
            activeBlocks: abA, activeVis: avA, tailVis: tvA, tileMeta: tmA,
            activeCap: activeCap, maxTailLen: maxTailLen, compressRatio: ratio,
            numTiles: numTiles, tileRows: tileRows, gate: gateM)

        let savedNoNAX = getenv("VMLX_QSA_PREFILL_NAX").map { String(cString: $0) }
        defer {
            if let savedNoNAX { setenv("VMLX_QSA_PREFILL_NAX", savedNoNAX, 1) }
            else { unsetenv("VMLX_QSA_PREFILL_NAX") }
        }
        setenv("VMLX_QSA_PREFILL_NAX", "0", 1)
        let gotPrefillQ8M3 = MultiRowDecodeAttention.attendSparseQSAPrefill(
            queries: qM, keys: kQ8, values: vQ8, scale: scale,
            activeBlocks: abA, activeVis: avA, tailVis: tvA, tileMeta: tmA,
            activeCap: activeCap, maxTailLen: maxTailLen, compressRatio: ratio,
            numTiles: numTiles, tileRows: tileRows, gate: gateM)

        eval(refPrefillGated, gotPrefillQ8NAX, gotPrefillQ8M3)
        let naxDiff = abs(gotPrefillQ8NAX.asType(.float32) - refPrefillGated.asType(.float32)).max().item(Float.self)
        let m3Diff = abs(gotPrefillQ8M3.asType(.float32) - refPrefillGated.asType(.float32)).max().item(Float.self)
        #expect(naxDiff < 0.015 && m3Diff < 0.015, "naxDiff=\(naxDiff) m3Diff=\(m3Diff)")
    }

    @Test("QSAKVCache Q8 mode persists through TQDiskSerializer round-trip and auto-preserves Q8 on continuation")
    func qsaQ8KVDiskRoundTripAndContinuation() {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(41)
        let qsa = QSAKVCache(requiringMediaPositionOffset: true, useQ8KV: true)
        qsa.mediaPositionOffset = 5
        let k1 = (MLXRandom.normal([1, 2, 48, 256]) * Float(0.4)).asType(.bfloat16)
        let v1 = (MLXRandom.normal([1, 2, 48, 256]) * Float(0.4)).asType(.bfloat16)
        _ = qsa.updateIndexerKeys(MLXRandom.normal([1, 48, 128]).asType(.bfloat16))
        let (ck1, cv1) = qsa.update(keys: k1, values: v1)
        #expect(qsa.isQ8KV)
        #expect(ck1.dtype == .uint8 && ck1.dim(3) == 272 && cv1.dim(3) == 272)

        // Serialize -> restore into fresh cache (even one initialized with useQ8KV=false!)
        let dict = TQDiskSerializer.serialize(cache: [qsa])
        var restored: [any KVCache] = [QSAKVCache(requiringMediaPositionOffset: true, useQ8KV: false)]
        let nRestored = restoreFromDiskArrays(dict, into: &restored)
        #expect(nRestored == 48)
        let rQSA = restored[0] as! QSAKVCache
        #expect(rQSA.isQ8KV)
        #expect(rQSA.mediaPositionOffset == 5)

        // Appending fresh BF16 tokens onto a restored Q8 cache must auto-quantize to Q8 without corruption
        let k2 = (MLXRandom.normal([1, 2, 8, 256]) * Float(0.4)).asType(.bfloat16)
        let v2 = (MLXRandom.normal([1, 2, 8, 256]) * Float(0.4)).asType(.bfloat16)
        _ = rQSA.updateIndexerKeys(MLXRandom.normal([1, 8, 128]).asType(.bfloat16))
        let (ck2, cv2) = rQSA.update(keys: k2, values: v2)
        eval(ck2, cv2)
        #expect(ck2.dtype == .uint8 && ck2.dim(2) == 56 && ck2.dim(3) == 272)
        let (kd, _) = QSAQ8KV.dequantizeKV(
            keys: ck2[0..., 0..., 48 ..< 56, 0...],
            values: cv2[0..., 0..., 48 ..< 56, 0...], headDim: 256, dtype: .bfloat16)
        eval(kd, k2)
        let err = abs(kd.asType(.float32) - k2.asType(.float32)).max().item(Float.self)
        #expect(err < 0.03, "continuation Q8 err=\(err)")
    }

    @Test("Qwen4MHCUpMixQ8NAX matches QuantizedLinear + sigmoid + norm + mean across F16 & BF16 scales")
    func qwen4MHCUpMixQ8NAXParity() {
        guard LaneQMM.available(), Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(31)
        let HC = 4, H = 256, R = 256, fullW = HC * H

        for scaleDType in [DType.float16, DType.bfloat16] {
            let linear = Linear(weight: (MLXRandom.normal([fullW, R]) * Float(0.08)).asType(scaleDType))
            let mixUp = linear.toQuantized(groupSize: 64, bits: 8, mode: .affine) as! QuantizedLinear
            eval(mixUp)

            for M in [37, 130] {
                let weights = (MLXRandom.normal([1, M, R]) * Float(0.5)).asType(.bfloat16)
                let norm = (MLXRandom.normal([1, M, fullW]) * Float(0.5)).asType(.bfloat16)

                let refProj = mixUp(weights).asType(.float32)
                let refSig = sigmoid(refProj).reshaped(1, M, HC, H)
                let refOut = (refSig * norm.asType(.float32).reshaped(1, M, HC, H))
                    .mean(axis: -2).asType(.bfloat16)

                guard let gotOut = Qwen4MHCUpMixQ8NAX.apply(
                    weights: weights, normalized: norm, mixUp: mixUp,
                    hcCount: HC, hiddenSize: H, outputDType: .bfloat16)
                else {
                    Issue.record("Qwen4MHCUpMixQ8NAX.apply returned nil for scaleDType=\(scaleDType) M=\(M)")
                    return
                }
                eval(refOut, gotOut)
                let diff = abs(gotOut.asType(.float32) - refOut.asType(.float32)).max().item(Float.self)
                #expect(!diff.isNaN && diff < 0.02, "scaleDType=\(scaleDType) M=\(M) diff=\(diff)")
            }
        }
    }
}
