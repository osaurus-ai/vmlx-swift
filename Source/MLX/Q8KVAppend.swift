// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Cmlx
import Foundation

/// Single-launch Metal 3 affine Q8 KV quantize + in-place cache append.
///
/// Replaces `quantized(K) + quantized(V) + 6 SliceUpdate` launches (8 launches/layer)
/// with 1 Metal 3 kernel launch and in-place buffer donation of `(kw, ks, kb, vw, vs, vb)`.
/// Returns `nil` on unsupported layouts/dtypes or non-Metal builds so callers fall back
/// cleanly to the standard path.
public func q8KVAppendInPlace(
    keys: MLXArray,
    values: MLXArray,
    kw: MLXArray,
    ks: MLXArray,
    kb: MLXArray,
    vw: MLXArray,
    vs: MLXArray,
    vb: MLXArray,
    prevOffset: Int,
    groupSize: Int,
    stream: StreamOrDevice = .default
) -> (kw: MLXArray, ks: MLXArray, kb: MLXArray, vw: MLXArray, vs: MLXArray, vb: MLXArray)? {
    var oKW = mlx_array_new()
    var oKS = mlx_array_new()
    var oKB = mlx_array_new()
    var oVW = mlx_array_new()
    var oVS = mlx_array_new()
    var oVB = mlx_array_new()
    let ok = withExtendedLifetime((keys, values, kw, ks, kb, vw, vs, vb, stream)) {
        vmlx_q8_kv_append(
            &oKW, &oKS, &oKB, &oVW, &oVS, &oVB,
            keys.ctx, values.ctx,
            kw.ctx, ks.ctx, kb.ctx,
            vw.ctx, vs.ctx, vb.ctx,
            Int32(prevOffset), Int32(groupSize), stream.ctx)
    }
    if ok {
        return (
            MLXArray(oKW), MLXArray(oKS), MLXArray(oKB),
            MLXArray(oVW), MLXArray(oVS), MLXArray(oVB)
        )
    }
    _ = mlx_array_free(oKW)
    _ = mlx_array_free(oKS)
    _ = mlx_array_free(oKB)
    _ = mlx_array_free(oVW)
    _ = mlx_array_free(oVS)
    _ = mlx_array_free(oVB)
    return nil
}
