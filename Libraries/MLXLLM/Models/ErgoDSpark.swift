// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXLMCommon

/// DSpark speculative-decoding target adapter & hybrid KVCache/RotatingKVCache rollback for Amazon Ergo.
public enum ErgoDSpark {
    /// Default drafter quantization bits for Ergo (4-bit cuts drafter weight reads in half with zero target quality loss).
    public static var defaultDrafterBits: Int {
        if let raw = ProcessInfo.processInfo.environment["VMLX_DSPARK_DRAFTER_BITS"],
            let parsed = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
            parsed > 0
        {
            return parsed
        }
        return 4
    }

    /// Capture pre-verify temporal snapshots for any `RotatingKVCache` layer that will evict on this verify step.
    public static func snapshotCaches(_ cache: [KVCache], blockLength: Int) -> [RotatingKVCache.TemporalRollbackSnapshot?] {
        cache.map { layer in
            (layer as? RotatingKVCache)?.captureTemporalRollbackSnapshot(blockLength: blockLength)
        }
    }

    /// Roll back Ergo hybrid caches (`KVCacheSimple` + `RotatingKVCache`) to keep `kept` of `total` verify rows.
    public static func rollbackCaches(
        _ cache: [KVCache],
        snapshots: [RotatingKVCache.TemporalRollbackSnapshot?],
        kept: Int,
        total: Int
    ) {
        let drop = total - kept
        guard drop > 0 else { return }
        for (idx, layer) in cache.enumerated() {
            if let rot = layer as? RotatingKVCache {
                let snap = idx < snapshots.count ? snapshots[idx] : nil
                rot.applyTemporalRollback(snapshot: snap, kept: kept, total: total)
            } else {
                _ = layer.trim(drop)
            }
        }
    }

    /// Run a chunked prefill segment with optional sliding-window `keepLast` tap retention (prevents RAM bloat on long prefills).
    public static func prefillSegment(
        model: ErgoModel,
        tokens: MLXArray,
        cache: [KVCache],
        taps: [Int],
        prefillStep: Int = 2048,
        keepLast: Int? = nil
    ) -> MLXArray? {
        let length = tokens.dim(1)
        let step = max(1, prefillStep)
        var chunks: [MLXArray] = []
        var keptRows = 0
        var s0 = 0
        while s0 < length {
            let s1 = min(s0 + step, length)
            let chunk = tokens[0..., s0 ..< s1]
            let (_, feats) = model.model.forward(chunk, cache: cache, captureTaps: taps)
            if let feats {
                MLX.eval(feats)
                chunks.append(feats)
                keptRows += feats.dim(1)
                if let keepLast, keepLast > 0 {
                    while chunks.count > 1, keptRows - chunks[0].dim(1) >= keepLast {
                        keptRows -= chunks[0].dim(1)
                        chunks.removeFirst()
                    }
                }
            } else {
                MLX.eval(cache)
            }
            s0 = s1
        }
        guard !chunks.isEmpty else { return nil }
        var all = chunks.count > 1 ? concatenated(chunks, axis: 1) : chunks[0]
        if let keepLast, keepLast > 0, all.dim(1) > keepLast {
            all = all[0..., (all.dim(1) - keepLast)..., 0...]
        }
        return all
    }
}
