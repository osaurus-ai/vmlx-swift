// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
#ifndef VMLX_Q8_KV_APPEND_H
#define VMLX_Q8_KV_APPEND_H

#include <stdbool.h>
#include "mlx/c/array.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Single-launch Metal 3 affine Q8 KV quantize + in-place cache append primitive.
/// Donates the 6 preallocated cache buffers (kw, ks, kb, vw, vs, vb) when refcount == 1
/// and writes quantized K/V directly at [prev_offset ..< prev_offset + S].
/// Returns false on unsupported shapes/dtypes or non-Metal builds.
bool vmlx_q8_kv_append(
    mlx_array* out_kw,
    mlx_array* out_ks,
    mlx_array* out_kb,
    mlx_array* out_vw,
    mlx_array* out_vs,
    mlx_array* out_vb,
    mlx_array keys,
    mlx_array values,
    mlx_array kw_buf,
    mlx_array ks_buf,
    mlx_array kb_buf,
    mlx_array vw_buf,
    mlx_array vs_buf,
    mlx_array vb_buf,
    int prev_offset,
    int group_size,
    mlx_stream stream);

/// Single-launch Metal 3 in-place tree-row compaction for 4D KV buffers `[B, H, Cap, D]`.
/// Donates `buf` when refcount == 1 (ZERO 100K buffer copy) and compacts strictly-ascending
/// `kept_rows[0..<keep]` (window-relative) into `[start ..< start + keep]` in place.
/// Returns false on unsupported shapes/dtypes or non-Metal builds.
bool vmlx_compact_tree_rows(
    mlx_array* out_buf,
    mlx_array buf,
    int start,
    const int* kept_rows,
    int keep,
    mlx_stream stream);

#ifdef __cplusplus
}
#endif
#endif
