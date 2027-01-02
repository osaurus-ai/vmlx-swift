// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import SQLite3
import Testing

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

/// Regression tests for production Sentry engine and disk-cache crashes:
/// - APPLE-MACOS-388 / APPLE-MACOS-2Z7: SQLite WAL `-shm` mmap SIGBUS (`walIndexTryHdr`)
/// - APPLE-MACOS-4YF: div-by-zero in `Inkling2Kernels.routerTopK` / `HyV4FlashKernels.routerTopK`
/// - APPLE-MACOS-4W0: `precondition` trap in `NaiveN05FlashMath.rotary` on error husks
/// - APPLE-MACOS-36B: `Array._checkSubscript` / slice bounds in `Qwen3VLVision.Attention`
@Suite("Sentry engine and cache crash regressions", .serialized)
struct SentryEngineCacheSafetyTests {

    private static func queryString(_ db: OpaquePointer?, _ sql: String) -> String? {
        guard let db else { return nil }
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
        defer { sqlite3_finalize(stmt) }
        guard sqlite3_step(stmt) == SQLITE_ROW, let cstr = sqlite3_column_text(stmt, 0) else {
            return nil
        }
        return String(cString: cstr)
    }

    @Test("DiskCache uses TRUNCATE journal mode with no -shm mmap file (APPLE-MACOS-388 / 2Z7)")
    func diskCacheAvoidsWALSharedMemoryMmap() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("sentry-388-truncate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let cache = DiskCache(cacheDir: dir, maxSizeBytes: 64 * 1024 * 1024, modelKey: "test-model")
        let key = MLXArray.zeros([1, 2, 4, 8], type: Float16.self)
        let val = MLXArray.zeros([1, 2, 4, 8], type: Float16.self)
        cache.store(tokens: [1, 2, 3, 4], arrays: ["k0": key, "v0": val])

        let dbPath = dir.appendingPathComponent("cache_index.db").path
        #expect(FileManager.default.fileExists(atPath: dbPath))
        #expect(!FileManager.default.fileExists(atPath: dbPath + "-shm"))
        #expect(!FileManager.default.fileExists(atPath: dbPath + "-wal"))

        // SQLite persists only WAL vs rollback-journal in the DB header (a fresh
        // read-only handle reports "delete" for any rollback-journal DB).
        var db: OpaquePointer?
        try #require(sqlite3_open_v2(dbPath, &db, SQLITE_OPEN_READONLY, nil) == SQLITE_OK)
        defer { sqlite3_close(db) }
        let mode = Self.queryString(db, "PRAGMA journal_mode")?.lowercased()
        #expect(mode != "wal")
    }

    @Test("DiskCache cleanly converts legacy WAL index to TRUNCATE preserving rows (APPLE-MACOS-388)")
    func diskCacheMigratesLegacyWALToTruncate() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("sentry-388-migrate-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let dbPath = dir.appendingPathComponent("cache_index.db").path
        do {
            var db: OpaquePointer?
            try #require(sqlite3_open(dbPath, &db) == SQLITE_OK)
            defer { sqlite3_close(db) }
            try #require(
                sqlite3_exec(
                    db,
                    """
                    PRAGMA journal_mode=WAL;
                    CREATE TABLE cache_entries (
                        hash TEXT PRIMARY KEY,
                        token_count INTEGER NOT NULL,
                        file_size INTEGER NOT NULL,
                        created_at REAL DEFAULT (julianday('now')),
                        last_accessed REAL DEFAULT (julianday('now')),
                        access_count INTEGER DEFAULT 1
                    );
                    INSERT INTO cache_entries (hash, token_count, file_size)
                    VALUES ('0123456789abcdef0123456789abcdef', 128, 4096);
                    """,
                    nil, nil, nil) == SQLITE_OK)
        }

        // Opening via DiskCache checkpoints the WAL and transitions out of WAL
        // mode (eliminating `-shm` and `-wal` files while preserving all rows).
        var cache: DiskCache? = DiskCache(
            cacheDir: dir, maxSizeBytes: 64 * 1024 * 1024, modelKey: "test-model")
        #expect(cache != nil)
        cache = nil

        #expect(!FileManager.default.fileExists(atPath: dbPath + "-shm"))
        #expect(!FileManager.default.fileExists(atPath: dbPath + "-wal"))
        var db: OpaquePointer?
        try #require(sqlite3_open_v2(dbPath, &db, SQLITE_OPEN_READONLY, nil) == SQLITE_OK)
        defer { sqlite3_close(db) }
        let mode = Self.queryString(db, "PRAGMA journal_mode")?.lowercased()
        #expect(mode != "wal")
        let count = Self.queryString(db, "SELECT COUNT(*) FROM cache_entries")
        #expect(count == "1")
    }

    @Test("Inkling2Kernels and HyV4FlashKernels routerTopK guard empty/rank-0 arrays (APPLE-MACOS-4YF)")
    func routerTopKGuardsEmptyAndScalarInputs() {
        let scalar = MLXArray(Float(0))
        let zeroLast = MLXArray.zeros([1, 0], type: Float.self)
        let validW = MLXArray.zeros([128, 2304], type: Float.self)
        let validBias = MLXArray.zeros([128], type: Float.self)

        #expect(
            Inkling2Kernels.routerTopK(
                scalar, gateWeight: validW, bias: validBias, topK: 8, routeScale: 1.0) == nil)
        #expect(
            Inkling2Kernels.routerTopK(
                zeroLast, gateWeight: validW, bias: validBias, topK: 8, routeScale: 1.0) == nil)
        #expect(
            Inkling2Kernels.routerTopK(
                MLXArray.zeros([1, 2304], type: Float.self),
                gateWeight: scalar, bias: validBias, topK: 8, routeScale: 1.0) == nil)

        let hyScalar = HyV4FlashKernels.routerTopK(
            scalar, gateWeight: validW, bias: validBias, topK: 8)
        #expect(hyScalar.indices.ndim == 0)
        let hyZero = HyV4FlashKernels.routerTopK(
            zeroLast, gateWeight: validW, bias: validBias, topK: 8)
        #expect(hyZero.indices.shape == [1, 0])
    }

    @Test("NaiveN05FlashMath.rotary returns invalid/short arrays without precondition trap (APPLE-MACOS-4W0)")
    func naiveN05RotaryGuardsShortAndScalarInputs() {
        let positions = MLXArray([Int32(0)])
        let scalar = MLXArray(Float(0))
        let outScalar = NaiveN05FlashMath.rotary(
            scalar, positions: positions, dimensions: 64, theta: 10_000.0)
        #expect(outScalar.ndim == 0)

        let tooShort = MLXArray.zeros([1, 2, 1, 16], type: Float.self)
        let outShort = NaiveN05FlashMath.rotary(
            tooShort, positions: positions, dimensions: 64, theta: 10_000.0)
        #expect(outShort.shape == [1, 2, 1, 16])
    }

    @Test("Qwen3VLVision.Attention guards empty inputs and out-of-bounds cuSeqlens (APPLE-MACOS-36B)")
    func qwen3VLVisionAttentionGuardsEmptyAndBadSeqlens() {
        let attn = Qwen3VLVision.Attention(dim: 16, numHeads: 2)
        let freqs = MLXArray.zeros([4, 4], type: Float.self)

        // Empty / scalar input returns cleanly without subscript trap.
        let scalar = MLXArray(Float(0))
        let outScalar = attn(scalar, cuSeqlens: MLXArray([Int32(0)]), rotaryPosEmb: freqs)
        #expect(outScalar.ndim == 0)

        let emptySeq = MLXArray.zeros([0, 16], type: Float.self)
        let outEmpty = attn(emptySeq, cuSeqlens: MLXArray([Int32(0)]), rotaryPosEmb: freqs)
        #expect(outEmpty.shape == [0, 16])

        // Valid input with reversed / out-of-range cuSeqlens does not trap.
        let x = MLXArray.zeros([4, 16], type: Float.self)
        let badSeqlens = MLXArray([Int32(-2), Int32(3), Int32(1), Int32(99)])
        let outValid = attn(x, cuSeqlens: badSeqlens, rotaryPosEmb: freqs)
        eval(outValid)
        #expect(outValid.shape == [4, 16])
    }

    @Test("Q8KVAppend handles simultaneous non-contiguous keys and values (APPLE-MACOS-514/51C/51D/517)")
    func q8KVAppendHandlesNonContiguousKeysAndValues() throws {
        // Trigger both ensure_contig copies in Q8KVAppendPrimitive::eval_gpu
        // across both group sizes (64, 32) and dtypes (bfloat16, float16).
        // Previously std::vector<array> temps reallocated on the second push_back,
        // leaving `const array& keys` dangling and crashing in `keys.shape(0)`.
        for groupSize in [64, 32] {
            for dtype in [DType.bfloat16, DType.float16] {
                let cache = QuantizedKVCache(groupSize: groupSize, bits: 8, mode: .affine)
                let B = 1
                let H = 4
                let D = 128

                // Step 1: prefill with transposed (non-contiguous) K and V.
                let rawK1 = MLXRandom.normal([B, 6, H, D]).asType(dtype)
                let rawV1 = MLXRandom.normal([B, 6, H, D]).asType(dtype)
                let k1 = rawK1.transposed(0, 2, 1, 3)  // [1, 4, 6, 128], non-contiguous
                let v1 = rawV1.transposed(0, 2, 1, 3)  // [1, 4, 6, 128], non-contiguous
                let (qk1, qv1) = cache.updateQuantized(keys: k1, values: v1)
                eval(qk1.0, qk1.1, qv1.0, qv1.1)
                #expect(cache.offset == 6)

                // Step 2: multi-row append (e.g. DFlash2 verify) with sliced + transposed K and V.
                let rawK2 = MLXRandom.normal([B, 8, H, D]).asType(dtype)
                let rawV2 = MLXRandom.normal([B, 8, H, D]).asType(dtype)
                let k2 = rawK2[0..., 2 ..< 6, 0..., 0...].transposed(0, 2, 1, 3)
                let v2 = rawV2[0..., 1 ..< 5, 0..., 0...].transposed(0, 2, 1, 3)
                let (qk2, qv2) = cache.updateQuantized(keys: k2, values: v2)
                eval(qk2.0, qk2.1, qv2.0, qv2.1)
                #expect(cache.offset == 10)

                // Step 3: single-token decode with transposed K and V.
                let k3 = MLXRandom.normal([B, 1, H, D]).asType(dtype).transposed(0, 2, 1, 3)
                let v3 = MLXRandom.normal([B, 1, H, D]).asType(dtype).transposed(0, 2, 1, 3)
                let (qk3, qv3) = cache.updateQuantized(keys: k3, values: v3)
                eval(qk3.0, qk3.1, qv3.0, qv3.1)
                #expect(cache.offset == 11)

                // Verify dequantized cache contents match the concatenated source K/V.
                let deqK = dequantized(
                    qk3.0, scales: qk3.1, biases: qk3.2,
                    groupSize: groupSize, bits: 8, mode: .affine, dtype: dtype)
                let deqV = dequantized(
                    qv3.0, scales: qv3.1, biases: qv3.2,
                    groupSize: groupSize, bits: 8, mode: .affine, dtype: dtype)
                let refK = concatenated([k1, k2, k3], axis: 2)
                let refV = concatenated([v1, v2, v3], axis: 2)
                let maxErrK = abs(deqK.asType(.float32) - refK.asType(.float32)).max().item(Float.self)
                let maxErrV = abs(deqV.asType(.float32) - refV.asType(.float32)).max().item(Float.self)
                #expect(maxErrK < 0.05)
                #expect(maxErrV < 0.05)
            }
        }
    }

    @Test("GPTOSS multi-turn generation with affine(8, 64) and explicit quantized cache never crashes (APPLE-MACOS-50Q)")
    func gptOSSMultiTurnWithAffine8G64DoesNotCrash() throws {
        let configJSON = #"""
        {
          "model_type": "gpt_oss",
          "num_hidden_layers": 2,
          "num_local_experts": 4,
          "num_experts_per_tok": 2,
          "vocab_size": 128,
          "rms_norm_eps": 1e-5,
          "hidden_size": 64,
          "intermediate_size": 64,
          "head_dim": 64,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "sliding_window": 16,
          "layer_types": ["sliding_attention", "full_attention"]
        }
        """#
        let config = try JSONDecoder().decode(GPTOSSConfiguration.self, from: Data(configJSON.utf8))
        let model = GPTOSSModel(config)
        // Activate learned attention sinks on both layers (matches real GPT-OSS checkpoints).
        let sinkValues = MLXArray([Float(1.25), Float(-0.75)]).asType(.bfloat16)
        model.update(parameters: ModuleParameters.unflattened([
            "model.layers.0.self_attn.sinks": sinkValues,
            "model.layers.1.self_attn.sinks": sinkValues,
        ]))
        eval(model)

        // 1. Default runtime path: newCache + maybeQuantizeKVCache(.affine(8, 64)).
        let params = GenerateParameters(maxTokens: 4, kvMode: .affine(bits: 8, groupSize: 64))
        var cache = model.newCache(parameters: params)
        #expect(cache[0] is RotatingKVCache)
        #expect(cache[1] is AttentionSinkKVCache)
        #expect(cache[1] is NonQuantizableKVCache)

        // Turn 1 prefill + decode + quantization attempt
        let turn1 = MLXArray([Int32(1), 2, 3, 4]).reshaped(1, 4)
        let logits1 = model(turn1, cache: cache)
        eval(logits1)
        maybeQuantizeKVCache(cache: &cache, kvBits: nil, kvGroupSize: 64, quantizedKVStart: 0, kvMode: .affine(bits: 8, groupSize: 64))
        #expect(cache[1] is AttentionSinkKVCache)

        let tok1 = MLXArray([Int32(5)]).reshaped(1, 1)
        let logits1Dec = model(tok1, cache: cache)
        eval(logits1Dec)
        #expect(logits1Dec.shape == [1, 1, 128])
        #expect(logits1Dec.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })

        // Turn 2 continuation + decode
        let turn2 = MLXArray([Int32(6), 7, 8]).reshaped(1, 3)
        let logits2 = model(turn2, cache: cache)
        eval(logits2)
        let tok2 = MLXArray([Int32(9)]).reshaped(1, 1)
        let logits2Dec = model(tok2, cache: cache)
        eval(logits2Dec)
        #expect(cache[1].offset == 9)
        #expect(logits2Dec.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })

        // 2. Forced QuantizedKVCache path: even if a caller injects QuantizedKVCache directly
        // on a layer with active sinks, GPTOSS must never fatalError and must match native output.
        let forcedQuantCache: [KVCache] = [
            RotatingKVCache(maxSize: 16, keep: 0),
            QuantizedKVCache(groupSize: 64, bits: 8, mode: .affine),
        ]
        let qLogits1 = model(turn1, cache: forcedQuantCache)
        let qLogits1Dec = model(tok1, cache: forcedQuantCache)
        let qLogits2 = model(turn2, cache: forcedQuantCache)
        let qLogits2Dec = model(tok2, cache: forcedQuantCache)
        eval(qLogits1, qLogits1Dec, qLogits2, qLogits2Dec)
        #expect(qLogits2Dec.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
        let maxDiff = abs(qLogits2Dec.asType(.float32) - logits2Dec.asType(.float32)).max().item(Float.self)
        #expect(maxDiff < 0.25)
    }

    @Test("quantizedScaledDotProductAttention with sinks matches native SDPA on both dequant and score-fallback paths")
    func quantizedSDPASinksMatchesNativeSDPA() {
        let scale: Float = 1.0 / sqrt(64.0)
        for (nQ, nKV) in [(4, 4), (8, 2)] {
            let q = MLXRandom.normal([1, nQ, 3, 64]).asType(.bfloat16)
            let k = MLXRandom.normal([1, nKV, 12, 64]).asType(.bfloat16)
            let v = MLXRandom.normal([1, nKV, 12, 64]).asType(.bfloat16)
            let sinks = MLXRandom.normal([nQ]).asType(.bfloat16)

            let qk = MLX.quantized(k, groupSize: 64, bits: 8, mode: .affine)
            let qv = MLX.quantized(v, groupSize: 64, bits: 8, mode: .affine)
            let dk = dequantized(qk.0, scales: qk.1, biases: qk.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)
            let dv = dequantized(qv.0, scales: qv.1, biases: qv.2, groupSize: 64, bits: 8, mode: .affine, dtype: .bfloat16)

            let ref = MLXFast.scaledDotProductAttention(
                queries: q, keys: dk, values: dv, scale: scale, mask: .causal, sinks: sinks)

            // Path A: compact dequant + native Metal SDPA with sinks.
            let outDequant = quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: scale, mask: .causal, groupSize: 64, bits: 8, mode: .affine, sinks: sinks)

            // Path B: force quantized-score fallback with FP32 sink column.
            let savedBudget = QuantizedFlashDecodeAttention.prefillMaxDequantBytes
            QuantizedFlashDecodeAttention.prefillMaxDequantBytes = 0
            defer { QuantizedFlashDecodeAttention.prefillMaxDequantBytes = savedBudget }
            let outFallback = quantizedScaledDotProductAttention(
                queries: q, quantizedKeys: qk, quantizedValues: qv,
                scale: scale, mask: .causal, groupSize: 64, bits: 8, mode: .affine, sinks: sinks)

            eval(ref, outDequant, outFallback)
            let errDequant = abs(outDequant.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            let errFallback = abs(outFallback.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(errDequant < 1e-4)
            #expect(errFallback < 0.05)
        }
    }

    @Test("MiMoV2Flash with full-attention sinks stays safe under quantized KV (APPLE-MACOS-50Q sibling)")
    func mimoV2FlashWithFullAttentionSinksStaysSafeUnderQuantizedKV() throws {
        let configJSON = #"""
        {
          "model_type": "mimo_v2",
          "num_experts_per_tok": 2,
          "hybrid_layer_pattern": [0, 1],
          "moe_layer_freq": [0, 0],
          "add_swa_attention_sink_bias": true,
          "add_full_attention_sink_bias": true,
          "sliding_window_size": 16,
          "vocab_size": 128,
          "hidden_size": 64,
          "intermediate_size": 64,
          "moe_intermediate_size": 32,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "n_shared_experts": 1,
          "n_routed_experts": 4,
          "routed_scaling_factor": 1.0,
          "topk_method": "noaux_tc",
          "scoring_func": "sigmoid",
          "norm_topk_prob": true,
          "n_group": 1,
          "topk_group": 1,
          "max_position_embeddings": 256,
          "layernorm_epsilon": 1e-6,
          "rope_theta": 10000000,
          "swa_rope_theta": 10000,
          "swa_num_attention_heads": 2,
          "swa_num_key_value_heads": 1,
          "head_dim": 64,
          "v_head_dim": 64,
          "swa_head_dim": 64,
          "swa_v_head_dim": 64,
          "partial_rotary_factor": 0.5,
          "attention_value_scale": 1.0
        }
        """#
        let config = try JSONDecoder.json5().decode(
            MiMoV2FlashConfiguration.self, from: Data(configJSON.utf8))
        let model = MiMoV2FlashModel(config)
        let cache = model.newCache(parameters: GenerateParameters(kvMode: .affine(bits: 8, groupSize: 64)))
        #expect(cache[0] is AttentionSinkKVCache)
        #expect(cache[1] is RotatingKVCache)

        // Forced QuantizedKVCache directly into attentionWithCacheUpdateAndSinks must not trap.
        let forced: [KVCache] = [
            QuantizedKVCache(groupSize: 64, bits: 8, mode: .affine),
            RotatingKVCache(maxSize: 16),
        ]
        let out = model(MLXArray([Int32(1), 2, 3]).reshaped(1, 3), cache: forced)
        eval(out)
        #expect(out.shape == [1, 3, 128])
        #expect(out.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("Inkling2Kernels.affine8G64MultiGemv guards empty/rank-0 error husks (APPLE-MACOS-4YF sibling)")
    func inklingAffine8MultiGemvGuardsInvalidInputs() {
        let scalar = MLXArray(Float(0))
        let zeroLast = MLXArray.zeros([1, 0], type: Float.self)
        let validW = MLXArray.zeros([8, 64], type: UInt32.self)
        let validS = MLXArray.zeros([8, 4], type: Float.self)
        let validB = MLXArray.zeros([8, 4], type: Float.self)
        #expect(Inkling2Kernels.affine8G64MultiGemv(scalar, weight: validW, scales: validS, biases: validB) == nil)
        #expect(Inkling2Kernels.affine8G64MultiGemv(zeroLast, weight: validW, scales: validS, biases: validB) == nil)
    }
}
