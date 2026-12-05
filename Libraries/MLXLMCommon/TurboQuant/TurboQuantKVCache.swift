// Copyright © 2025 Osaurus & JANG. All rights reserved.
// TurboQuant — arXiv:2504.19874 (Google DeepMind)

import Foundation
import MLX

/// Phase of the TurboQuant KV cache lifecycle.
///
/// ```
/// FILL ──────────────────► COMPRESSED
///   (prefill, float KV)      (encoded prefix + float window)
///   append via update()      new tokens → window via update()
///                            attention reads unified float buffer
/// ```
public enum TQPhase: Sendable {
    /// Accumulating float KV during prefill. Standard KVCacheSimple behavior.
    case fill
    /// Prefix is compressed. New decode tokens go to float window.
    /// Models see float arrays — no special handling needed.
    case compressed
}

/// TurboQuant-backed KV cache for a single attention layer.
///
/// ## Lifecycle
///
/// 1. **Fill phase** (prefill): Behaves identically to `KVCacheSimple`.
///    Float keys/values accumulate via `update()`. Zero overhead.
///
/// 2. **Compress** (triggered by `maybeQuantizeKVCache`): Creates a
///    `TurboQuantKVCache` from the `KVCacheSimple`, encoding all float
///    KV data into packed compressed format. The compressed data is decoded
///    once into a persistent float buffer. Original float cache is freed.
///
/// 3. **Generate phase** (token-by-token): New tokens are scatter-written
///    into pre-allocated window slots in the unified buffer. Attention reads
///    from `[decoded_prefix | window]` — all float. Models see normal
///    MLXArrays from `update()`, identical to `KVCacheSimple`.
///
/// ## Why Models Don't Need Changes
///
/// Unlike `QuantizedKVCache` (which returns quantized tuples and requires
/// `updateQuantized()` + `quantizedScaledDotProductAttention()`), TurboQuant
/// decodes back to float. The unified buffer is float16. So the normal
/// `update()` + `scaledDotProductAttention()` path works unchanged.
///
/// ## Memory Layout (compressed phase)
///
/// ```
/// Compressed storage (GPU, persistent):
///   encodedKeys   — packed uint32 indices + QJL signs + norms
///   encodedValues — packed uint32 indices + norms
///
/// Unified float buffer (GPU, for attention reads):
///   [decoded_prefix (T tokens) | window_slots (256 pre-allocated)]
///   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
///   Single contiguous MLXArray. Attention reads a slice of this.
///   New tokens scatter-write to window_slots[windowOffset].
/// ```
///
/// ## Trim Behavior (speculative decoding compatibility)
///
/// - Window trim (fast): If target offset is within prefix + window,
///   just adjust `windowOffset` — O(1), no re-encode.
/// - Full reset: If trim below prefix boundary, decode → truncate → re-encode.
///   This only happens if speculative decoding rejects ALL generated tokens
///   AND the prefix, which is extremely rare.
public class TurboQuantKVCache: BaseKVCache, @unchecked Sendable {
    /// Full-precision recent-token window retained across the compression
    /// boundary. This is cache-codec state, not a generation guard: the newest
    /// prompt tokens carry the active instruction and stop boundary, so lossy
    /// live KV compression must leave them exact.
    public static let defaultResidualTokens = 64

    /// Minimum number of middle tokens worth compressing after exact sink and
    /// exact tail tokens are removed.
    public static let minimumCompressedTokens = 8

    public private(set) var phase: TQPhase = .fill

    // Fill phase storage
    internal var floatKeys: MLXArray?
    internal var floatValues: MLXArray?

    // Compressed phase storage
    public private(set) var compressedKeys: EncodedKeys?
    public private(set) var compressedValues: EncodedValues?

    // Unified buffer: [decoded_prefix | window_slots]
    //
    // NOTE: Access levels raised from `private` to `internal` (2026-04-18) so
    // `CompilableTurboQuantKVCache` — a same-module subclass that rewrites
    // the compressed-phase append path to be compile-traceable — can read /
    // assign these buffers. External callers still cannot touch them (the
    // type stays `public` but these members remain module-private).
    internal var unifiedKeys: MLXArray?
    internal var unifiedValues: MLXArray?

    /// Number of tokens in the decoded prefix.
    internal var prefixTokenCount: Int = 0

    /// Pre-allocated window step size. Window grows in chunks to avoid per-token allocation.
    internal let windowStep = 256

    /// Number of tokens written into the window region of the unified buffer.
    internal var windowOffset = 0

    /// Encoder state (codebooks, rotation signs, QJL matrix).
    /// Created during compression, reused for any subsequent decode operations.
    internal var encoderState: TQEncoder.EncoderState?
    /// Separate value encoder state for MLA-style caches where key/value head
    /// dimensions differ (e.g. Ling/Bailing MLA K=192, V=128).
    internal var valueEncoderState: TQEncoder.EncoderState?

    // Configuration
    public let keyBits: Int
    public let valueBits: Int
    public let sinkTokens: Int
    public let residualTokens: Int

    // MARK: - Init

    /// Create a TurboQuantKVCache.
    ///
    /// Typically not called directly — created by `maybeQuantizeKVCache`
    /// from an existing `KVCacheSimple`.
    ///
    /// - Parameters:
    ///   - keyBits: Total bits per key element (e.g., 3 = 2-bit codebook + 1-bit QJL)
    ///   - valueBits: Total bits per value element (e.g., 3 = 3-bit codebook)
    ///   - sinkTokens: Tokens to preserve at full precision (default 4)
    ///   - residualTokens: Recent prompt tokens to preserve at full precision.
    public init(
        keyBits: Int = 3,
        valueBits: Int = 3,
        sinkTokens: Int = 4,
        residualTokens: Int = TurboQuantKVCache.defaultResidualTokens
    ) {
        self.keyBits = keyBits
        self.valueBits = valueBits
        self.sinkTokens = sinkTokens
        self.residualTokens = max(0, residualTokens)
        super.init()
    }

    public static func hasCompressibleMiddle(
        tokenCount: Int,
        sinkTokens: Int = 4,
        residualTokens: Int = TurboQuantKVCache.defaultResidualTokens,
        minimumCompressedTokens: Int = TurboQuantKVCache.minimumCompressedTokens
    ) -> Bool {
        let prefixCount = min(max(sinkTokens, 0), max(tokenCount, 0))
        let tailCount = min(max(residualTokens, 0), max(0, tokenCount - prefixCount))
        let middleCount = tokenCount - prefixCount - tailCount
        return middleCount >= minimumCompressedTokens
    }

    // MARK: - Restore from disk

    /// Reload the compressed phase of this cache from already-encoded
    /// `EncodedKeys`/`EncodedValues` payloads (e.g. coming back from a
    /// disk fetch). The encoder state is fully deterministic from
    /// (dim, keyBits, valueBits, seed) so nothing extra needs storing.
    /// After this call the cache is in `.compressed` phase with the
    /// supplied offset.
    public func restoreCompressed(
        encodedKeys: EncodedKeys,
        encodedValues: EncodedValues,
        sourceOffset: Int,
        windowKeys: MLXArray? = nil,
        windowValues: MLXArray? = nil
    ) {
        let keyDim = encodedKeys.shape.last ?? 0
        let valueDim = encodedValues.shape.last ?? 0
        guard keyDim > 0, valueDim > 0 else { return }
        let kBits = encodedKeys.indexBits + 1
        let vBits = encodedValues.indexBits
        let keySeed = encodedKeys.seed
        let valueSeed = encodedValues.seed

        let keyState = TQEncoder.EncoderState(
            dim: keyDim, keyBits: kBits, valueBits: vBits, seed: keySeed)
        let valueState = TQEncoder.EncoderState(
            dim: valueDim, keyBits: kBits, valueBits: vBits, seed: valueSeed)
        self.encoderState = keyState
        self.valueEncoderState = valueState

        let dKeys = TQEncoder.decodeKeys(encodedKeys, state: keyState)
        let dValues = TQEncoder.decodeValues(encodedValues, state: valueState)

        // Force lazy materialization so MLX doesn't graph 30+ layers at once.
        MLX.eval(dKeys, dValues)

        self.compressedKeys = encodedKeys
        self.compressedValues = encodedValues
        self.prefixTokenCount = dKeys.dim(2)

        let B = dKeys.dim(0), H = dKeys.dim(1)
        let kD = dKeys.dim(3), vD = dValues.dim(3)
        let windowK = MLXArray.zeros([B, H, windowStep, kD], dtype: dKeys.dtype)
        let windowV = MLXArray.zeros([B, H, windowStep, vD], dtype: dValues.dtype)
        self.unifiedKeys = concatenated([dKeys, windowK], axis: 2)
        self.unifiedValues = concatenated([dValues, windowV], axis: 2)
        self.windowOffset = 0

        self.phase = .compressed
        self.offset = self.prefixTokenCount

        self.floatKeys = nil
        self.floatValues = nil

        // The encoded payload is an immutable compression snapshot. Tokens
        // generated after that transition live in the full-precision window.
        // Disk restore must carry both pieces: assigning the later logical
        // offset while discarding the window makes attention see fewer KV
        // entries than its causal mask advertises.
        let expectedWindowCount = sourceOffset - self.prefixTokenCount
        guard expectedWindowCount >= 0 else {
            resetToEmpty()
            return
        }
        if expectedWindowCount == 0 {
            guard windowKeys == nil, windowValues == nil else {
                resetToEmpty()
                return
            }
            return
        }
        guard let windowKeys, let windowValues,
              windowKeys.ndim == 4, windowValues.ndim == 4,
              windowKeys.dim(2) == expectedWindowCount,
              windowValues.dim(2) == expectedWindowCount
        else {
            resetToEmpty()
            return
        }
        _ = appendDecodeTokens(keys: windowKeys, values: windowValues)
    }

    /// Exact full-precision tokens appended after the immutable compressed
    /// payload was created. The disk serializer stores this beside the encoded
    /// prefix rather than re-encoding an already lossy decoded prefix.
    internal var serializedWindowState: (keys: MLXArray, values: MLXArray)? {
        guard phase == .compressed,
              windowOffset > 0,
              let unifiedKeys, let unifiedValues
        else { return nil }
        let end = prefixTokenCount + windowOffset
        guard end == offset,
              unifiedKeys.dim(2) >= end,
              unifiedValues.dim(2) >= end
        else { return nil }
        return (
            unifiedKeys[.ellipsis, prefixTokenCount..<end, 0...],
            unifiedValues[.ellipsis, prefixTokenCount..<end, 0...]
        )
    }

    /// Restore from already-decoded float keys/values (paged-cache fast path).
    ///
    /// 2026-05-01: paged-cache layers store the DECODED float KV (the unified
    /// buffer that `state` getter exposes during compressed phase). Restoring
    /// that float through `state =` would transition the cache back to
    /// `.fill` phase and silently re-quantize at the next threshold cross —
    /// compounding the lossy round per turn until output saturates into
    /// garbage. (See Cache/CacheHelpers.swift for the audit trail.)
    ///
    /// This method seats the decoded float DIRECTLY as the compressed-phase
    /// prefix, leaves the encoded payloads `nil` (paged-cache doesn't carry
    /// them; only the disk tier does), and stays in `.compressed` phase so
    /// the maybeQuantizeKVCache gate skips it. Decode-step writes still go
    /// to the float window via the existing path. Numerical equivalence
    /// with `restoreCompressed` for the prefix is exact — both produce the
    /// same decoded float; we just skipped the encode-then-decode round
    /// trip because we already had the decoded form on disk.
    public func restoreFromDecodedKV(
        keys dKeys: MLXArray,
        values dValues: MLXArray,
        sourceOffset: Int
    ) {
        guard dKeys.ndim == 4, dValues.ndim == 4, sourceOffset > 0 else { return }

        let keyDim = dKeys.dim(3)
        let valueDim = dValues.dim(3)
        if encoderState == nil {
            // Default seed (matches compressFloatKV path which doesn't
            // pass an explicit seed either — EncoderState picks one).
            encoderState = TQEncoder.EncoderState(
                dim: keyDim, keyBits: keyBits, valueBits: valueBits)
        }
        if valueEncoderState == nil {
            valueEncoderState = TQEncoder.EncoderState(
                dim: valueDim, keyBits: keyBits, valueBits: valueBits)
        }

        MLX.eval(dKeys, dValues)

        self.compressedKeys = nil
        self.compressedValues = nil
        self.prefixTokenCount = dKeys.dim(2)

        let B = dKeys.dim(0), H = dKeys.dim(1)
        let kD = dKeys.dim(3), vD = dValues.dim(3)
        let windowK = MLXArray.zeros([B, H, windowStep, kD], dtype: dKeys.dtype)
        let windowV = MLXArray.zeros([B, H, windowStep, vD], dtype: dValues.dtype)
        self.unifiedKeys = concatenated([dKeys, windowK], axis: 2)
        self.unifiedValues = concatenated([dValues, windowV], axis: 2)
        self.windowOffset = 0

        self.phase = .compressed
        self.offset = sourceOffset

        self.floatKeys = nil
        self.floatValues = nil
    }

    // MARK: - Create from KVCacheSimple

    /// Convert a KVCacheSimple to TurboQuantKVCache by compressing its contents.
    ///
    /// This is the primary entry point, called by `maybeQuantizeKVCache`.
    /// After this call, the source KVCacheSimple can be discarded.
    public static func fromSimpleCache(
        _ source: KVCacheSimple,
        keyBits: Int,
        valueBits: Int,
        sinkTokens: Int = 4,
        residualTokens: Int = TurboQuantKVCache.defaultResidualTokens
    ) -> TurboQuantKVCache {
        let tqCache = TurboQuantKVCache(
            keyBits: keyBits,
            valueBits: valueBits,
            sinkTokens: sinkTokens,
            residualTokens: residualTokens)

        // Get the current float KV from the source cache
        let state = source.state
        guard state.count == 2 else { return tqCache }

        let keys = state[0]
        let values = state[1]

        guard keys.ndim == 4, values.ndim == 4, source.offset > 0,
              Self.hasCompressibleMiddle(
                tokenCount: source.offset,
                sinkTokens: sinkTokens,
                residualTokens: residualTokens)
        else {
            return tqCache
        }

        // Compress
        tqCache.compressFloatKV(keys: keys, values: values, sourceOffset: source.offset)
        return tqCache
    }

    // MARK: - Compression

    /// Compress float KV data into TurboQuant format and set up unified buffer.
    private func compressFloatKV(keys: MLXArray, values: MLXArray, sourceOffset: Int) {
        let keyDim = keys.dim(keys.ndim - 1)
        let valueDim = values.dim(values.ndim - 1)

        let keyState = TQEncoder.EncoderState(
            dim: keyDim, keyBits: keyBits, valueBits: valueBits)
        let valueState = TQEncoder.EncoderState(
            dim: valueDim, keyBits: keyBits, valueBits: valueBits)
        self.encoderState = keyState
        self.valueEncoderState = valueState

        // Encode
        let encodedKeys = TQEncoder.encodeKeys(
            keys,
            state: keyState,
            sinkTokens: sinkTokens,
            tailTokens: residualTokens)
        let encodedValues = TQEncoder.encodeValues(
            values,
            state: valueState,
            sinkTokens: sinkTokens,
            tailTokens: residualTokens)

        // Evaluate immediately so MLX doesn't graph 30+ layers at once and freeze.
        // MLX.eval() is MLX's lazy tensor materialization — NOT code evaluation.
        MLX.eval(
            encodedKeys.indicesPacked, encodedKeys.qjlPacked,
            encodedKeys.residualNorms, encodedKeys.vectorNorms)
        MLX.eval(encodedValues.indicesPacked, encodedValues.vectorNorms)

        // Decode once into persistent float buffer
        let dKeys = TQEncoder.decodeKeys(encodedKeys, state: keyState)
        let dValues = TQEncoder.decodeValues(encodedValues, state: valueState)

        // Store compressed data
        self.compressedKeys = encodedKeys
        self.compressedValues = encodedValues
        self.prefixTokenCount = dKeys.dim(2)

        // Pre-allocate unified buffer: [decoded_prefix | windowStep slots]
        let B = dKeys.dim(0), H = dKeys.dim(1)
        let kD = dKeys.dim(3), vD = dValues.dim(3)
        let windowK = MLXArray.zeros([B, H, windowStep, kD], dtype: dKeys.dtype)
        let windowV = MLXArray.zeros([B, H, windowStep, vD], dtype: dValues.dtype)
        self.unifiedKeys = concatenated([dKeys, windowK], axis: 2)
        self.unifiedValues = concatenated([dValues, windowV], axis: 2)
        self.windowOffset = 0

        self.phase = .compressed
        self.offset = sourceOffset

        // Free fill-phase storage
        self.floatKeys = nil
        self.floatValues = nil
    }

    // MARK: - KVCache Protocol

    public override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        switch phase {
        case .fill:
            return appendFloat(keys: keys, values: values)
        case .compressed:
            return appendDecodeTokens(keys: keys, values: values)
        }
    }

    /// Fill-phase append (identical to KVCacheSimple behavior).
    private func appendFloat(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        if var existingKeys = floatKeys, var existingValues = floatValues {
            // After trim(), offset may be less than buffer — slice to valid region
            if offset < existingKeys.dim(2) {
                existingKeys = existingKeys[.ellipsis, ..<offset, 0...]
                existingValues = existingValues[.ellipsis, ..<offset, 0...]
            }
            floatKeys = concatenated([existingKeys, keys], axis: 2)
            floatValues = concatenated([existingValues, values], axis: 2)
        } else {
            floatKeys = keys
            floatValues = values
        }
        offset += keys.dim(2)
        return (floatKeys!, floatValues!)
    }

    /// Compressed-phase append: scatter-write new tokens into unified buffer window.
    private func appendDecodeTokens(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let newTokens = keys.dim(2)
        offset += newTokens

        let writePos = prefixTokenCount + windowOffset

        // Check if unified buffer needs to grow
        let needsRealloc: Bool
        if let existing = unifiedKeys {
            needsRealloc = (writePos + newTokens) > existing.dim(2)
        } else {
            needsRealloc = true
        }

        if needsRealloc {
            let B = keys.dim(0), H = keys.dim(1)
            let kD = keys.dim(3), vD = values.dim(3)
            let nSteps = max(1, (windowStep + newTokens - 1) / windowStep)
            let newK = MLXArray.zeros([B, H, nSteps * windowStep, kD], dtype: keys.dtype)
            let newV = MLXArray.zeros([B, H, nSteps * windowStep, vD], dtype: values.dtype)

            if let existingKeys = unifiedKeys, let existingValues = unifiedValues, writePos > 0 {
                unifiedKeys = concatenated(
                    [existingKeys[.ellipsis, ..<writePos, 0...], newK], axis: 2)
                unifiedValues = concatenated(
                    [existingValues[.ellipsis, ..<writePos, 0...], newV], axis: 2)
            } else {
                unifiedKeys = newK
                unifiedValues = newV
            }
        }

        // O(1) scatter write — no new array allocation
        unifiedKeys?[.ellipsis, writePos..<(writePos + newTokens), 0...] = keys
        unifiedValues?[.ellipsis, writePos..<(writePos + newTokens), 0...] = values
        windowOffset += newTokens

        // Return slice of unified buffer up to current position
        let totalTokens = prefixTokenCount + windowOffset
        return (
            unifiedKeys![.ellipsis, ..<totalTokens, 0...],
            unifiedValues![.ellipsis, ..<totalTokens, 0...]
        )
    }

    // MARK: - State

    public override var state: [MLXArray] {
        get {
            switch phase {
            case .fill:
                guard let keys = floatKeys, let values = floatValues else { return [] }
                // Slice to offset — after trim(), offset may be less than buffer size
                if offset < keys.dim(2) {
                    return [
                        keys[.ellipsis, ..<offset, 0...],
                        values[.ellipsis, ..<offset, 0...],
                    ]
                }
                return [keys, values]
            case .compressed:
                let totalTokens = prefixTokenCount + windowOffset
                guard let uk = unifiedKeys, let uv = unifiedValues, totalTokens > 0 else {
                    return []
                }
                return [
                    uk[.ellipsis, ..<totalTokens, 0...],
                    uv[.ellipsis, ..<totalTokens, 0...],
                ]
            }
        }
        set {
            if newValue.count >= 2 {
                resetToEmpty()
                floatKeys = newValue[0]
                floatValues = newValue[1]
                offset = newValue[0].dim(2)
                phase = .fill
            } else {
                resetToEmpty()
            }
        }
    }

    public override var metaState: [String] {
        get { [""] }
        set { }
    }

    public override func innerState() -> [MLXArray] {
        var arrays: [MLXArray] = []
        if let floatKeys { arrays.append(floatKeys) }
        if let floatValues { arrays.append(floatValues) }
        if let ek = compressedKeys {
            arrays.append(ek.indicesPacked)
            arrays.append(ek.qjlPacked)
            arrays.append(ek.residualNorms)
            arrays.append(ek.vectorNorms)
            if let sink = ek.sinkData { arrays.append(sink) }
        }
        if let ev = compressedValues {
            arrays.append(ev.indicesPacked)
            arrays.append(ev.vectorNorms)
            if let sink = ev.sinkData { arrays.append(sink) }
        }
        if let uk = unifiedKeys { arrays.append(uk) }
        if let uv = unifiedValues { arrays.append(uv) }
        return arrays
    }

    // MARK: - Trim

    public override var isTrimmable: Bool { true }

    @discardableResult
    public override func trim(_ n: Int) -> Int {
        let trimmed = min(offset, n)
        guard trimmed > 0 else { return 0 }

        let targetOffset = offset - trimmed
        guard targetOffset > 0 else {
            resetToEmpty()
            return trimmed
        }

        switch phase {
        case .fill:
            // Simple: just reduce offset, data stays in buffer
            offset = targetOffset
            return trimmed

        case .compressed:
            let totalUsedTokens = prefixTokenCount + windowOffset

            if targetOffset >= prefixTokenCount && targetOffset <= totalUsedTokens {
                // Fast path: trim within window only — O(1)
                // When targetOffset == prefixTokenCount, window becomes empty (windowOffset=0)
                windowOffset = targetOffset - prefixTokenCount
                offset = targetOffset
                return trimmed
            }

            // Slow path: trim reaches into compressed prefix.
            // Decode full KV, truncate, re-compress.
            let totalTokens = prefixTokenCount + windowOffset
            guard let uk = unifiedKeys, let uv = unifiedValues, totalTokens > 0 else {
                resetToEmpty()
                return trimmed
            }

            let fullKeys = uk[.ellipsis, ..<totalTokens, 0...]
            let fullValues = uv[.ellipsis, ..<totalTokens, 0...]
            let trimmedKeys = fullKeys[.ellipsis, ..<targetOffset, 0...]
            let trimmedValues = fullValues[.ellipsis, ..<targetOffset, 0...]

            // Reset and re-compress
            resetToEmpty()
            compressFloatKV(
                keys: trimmedKeys, values: trimmedValues, sourceOffset: targetOffset)
            return trimmed
        }
    }

    // MARK: - Copy

    /// `TurboQuantKVCache.update` always returns keys/values trimmed to exact length `prevOffset + n`.
    /// Bottom-right-aligned symbolic `.causal` avoids materializing multi-GB `[chunk, N]` Bool masks
    /// across long-context prefill chunks and speculative verify passes when no window cap applies.
    public override func makeMask(
        n: Int, windowSize: Int?, returnArray: Bool
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        if n == 1 {
            return .none
        }
        if returnArray || (windowSize != nil && (offset + n) > windowSize!) {
            return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize))
        }
        return .causal
    }

    public override func copy() -> any KVCache {
        let new = TurboQuantKVCache(
            keyBits: keyBits,
            valueBits: valueBits,
            sinkTokens: sinkTokens,
            residualTokens: residualTokens)
        new.phase = phase
        new.offset = offset
        new.prefixTokenCount = prefixTokenCount
        new.windowOffset = windowOffset
        new.encoderState = encoderState
        new.valueEncoderState = valueEncoderState

        // Compressed data: struct copy (MLXArray is reference-counted internally).
        // EncodedKeys/EncodedValues are read-only after creation, so sharing is safe.
        new.compressedKeys = compressedKeys
        new.compressedValues = compressedValues

        // Float buffers: [.ellipsis] creates a new graph node sharing data.
        // MLX's lazy evaluation ensures subsequent scatter-writes to the original
        // create new graph nodes without mutating the copy's data.
        // This matches KVCacheSimple.copy() behavior.
        new.floatKeys = floatKeys.map { $0[.ellipsis] }
        new.floatValues = floatValues.map { $0[.ellipsis] }
        new.unifiedKeys = unifiedKeys.map { $0[.ellipsis] }
        new.unifiedValues = unifiedValues.map { $0[.ellipsis] }

        return new
    }

    // MARK: - Helpers

    private func resetToEmpty() {
        phase = .fill
        floatKeys = nil
        floatValues = nil
        compressedKeys = nil
        compressedValues = nil
        unifiedKeys = nil
        unifiedValues = nil
        windowOffset = 0
        prefixTokenCount = 0
        offset = 0
        encoderState = nil
        valueEncoderState = nil
    }
}
