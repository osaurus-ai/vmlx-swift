// Copyright © 2026 Apple Inc.

// Qwen 3.8 Next Flash (qwen4_exp) — QSA (Qwen Sparse Attention) block
// selection. Reference: `Qwen4ExpQSAIndexer` in
// `mlx_vlm/models/qwen4_exp/language.py`.
//
// Full-attention layers score mean-pooled key BLOCKS (compress_ratio tokens
// each) with ReLU(q·k̄) summed over indexer heads, keep the top
// `token_budget / compress_ratio` blocks per query position, and attend
// densely only to those blocks plus the incomplete tail. Queries with too
// few complete blocks fall back to plain causal attention.

import Foundation
import MLX
import MLXLMCommon

enum Qwen4ExpQSA {
    private static let decodeMaskEnabled =
        RuntimeEnvironment.value("VMLX_QSA_DECODE_MASK") != "0"
    static let sparseGatherEnabled =
        RuntimeEnvironment.value("VMLX_QSA_SPARSE_GATHER") != "0"
    static let fusedIndexerScoreEnabled =
        RuntimeEnvironment.value("VMLX_QSA_FUSED_SCORE") != "0"
    static let sparsePrefillEnabled =
        RuntimeEnvironment.value("VMLX_QSA_SPARSE_PREFILL") != "0"
    static let sparsePrefillMinCtx: Int = {
        if let raw = RuntimeEnvironment.value("VMLX_QSA_SPARSE_PREFILL_MIN_CTX"),
            let v = Int(raw)
        {
            return v
        }
        return LaneQMM.available() ? 4096 : 16_384
    }()

    /// Packed macro-batch sparse QSA prefill metadata for `MultiRowDecodeAttention.attendSparseQSAPrefill`.
    struct PackedPrefillTiles {
        let activeBlocks: MLXArray
        let activeVis: MLXArray
        let tailVis: MLXArray
        let tileMeta: MLXArray
        let activeCap: Int
        let maxTailLen: Int
        let ratio: Int
        let numTiles: Int
        let tileRows: Int
    }

    /// Result of QSA sparse selection for attention.
    /// - `indices`: compact `[K_sel]` Int32 token indices for `S == 1, B == 1`
    ///   decode (length `<= blockTopK * compressRatio + compressRatio - 1`),
    ///   allowing O(1) K/V gather + unmasked SDPA instead of O(keyLen) masked SDPA.
    /// - `mask`: boolean `[B, 1, T, keyLen]` attention mask for `S > 1` or when
    ///   sparse gather is disabled.
    /// - `packedSparseBlocks`: GPU-compacted active committed block indices (`activeBlocks`),
    ///   per-block row visibility bitmasks (`activeVis`), exact committed-tail + tree-window
    ///   token visibility bitmasks (`tailVis`), and active block count (`activeCount`) for
    ///   `MultiRowDecodeAttention.attendSparseQSA`, keeping attention O(budget) constant time
    ///   from 2K to 128K+ context for any `compressRatio` (including `ratio = 4`) and 100% of
    ///   block-boundary-crossing trees.
    enum Selection {
        case indices(MLXArray)
        case mask(MLXArray)
        case packedSparseBlocks(
            activeBlocks: MLXArray,
            activeVis: MLXArray,
            tailVis: MLXArray,
            activeCount: MLXArray,
            tailStart: Int,
            ratio: Int,
            tailLen: Int)
    }

    #if canImport(Metal)
    // One SIMD group owns a block. Lanes test disjoint selected IDs, then
    // write all tokens in that block. No score, norm, RoPE or top-k arithmetic
    // is changed; the output is exactly the original integer membership/tail
    // predicate. KEY_LENGTH is an input, not a per-context shader variant.
    private static let decodeMaskKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_decode_block_mask",
        inputNames: ["selected", "limits"], outputNames: ["mask"],
        source: """
            const uint block = thread_position_in_grid.x / 32u;
            const uint lane = thread_index_in_simdgroup;
            const uint key_length = uint(limits[0]);
            bool member = block == key_length / RATIO;
            for (uint i = lane; i < uint(limits[1]); i += 32u) {
                member = member || selected[i] == block;
            }
            member = simd_any(member);
            for (uint i = lane; i < RATIO; i += 32u) {
                const uint token = block * RATIO + i;
                if (token < key_length) mask[token] = member;
            }
            """)

    private static let multiRowMaskKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_multi_row_block_mask",
        inputNames: ["selected", "limits"], outputNames: ["mask"],
        source: """
            const uint block = thread_position_in_grid.x / 32u;
            const uint row = thread_position_in_grid.y;
            const uint lane = thread_index_in_simdgroup;
            const uint key_length = uint(limits[0]);
            const uint block_top_k = uint(limits[1]);
            const uint past_len = uint(limits[2]);
            const uint query_end = past_len + row + 1u;
            const uint complete_blocks = query_end / uint(RATIO);
            const uint tail_start = complete_blocks * uint(RATIO);
            const bool use_sparse = complete_blocks > block_top_k;
            bool member = !use_sparse || (block == complete_blocks);
            if (use_sparse && block < complete_blocks) {
                const size_t row_off = size_t(row) * size_t(block_top_k);
                for (uint i = lane; i < block_top_k; i += 32u) {
                    member = member || (uint(selected[row_off + i]) == block);
                }
                member = simd_any(member);
            }
            const size_t mask_row = size_t(row) * size_t(key_length);
            for (uint i = lane; i < uint(RATIO); i += 32u) {
                const uint token = block * uint(RATIO) + i;
                if (token < key_length) {
                    const bool causal = token < query_end;
                    const bool in_tail = token >= tail_start && causal;
                    mask[mask_row + token] = use_sparse ? (causal && (member || in_tail)) : causal;
                }
            }
            """)

    /// Single-threadgroup (256 threads) exact active-block compaction + committed-tail/window
    /// visibility bitmask builder for QSA tree verify. Handles any `compressRatio` (including
    /// `ratio = 4`) and any number of block boundaries crossed inside the speculative tree.
    private static let packActiveKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_tree_pack_active",
        inputNames: ["selected", "row_complete", "win_vis", "win_depths", "limits"],
        outputNames: ["active_blocks", "active_vis", "tail_vis", "active_count", "block_vis"],
        source: """
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = tid / 32u;
            const int committed_blocks = limits[0];
            const int max_complete_blocks = limits[1];
            const uint W = uint(limits[2]);
            const int block_top_k = limits[3];
            const int past_len = limits[4];
            const int ratio = limits[5];
            const int tail_len = limits[6];
            const int compact_only = limits[7];

            uint dense_mask = 0u;
            for (uint r = 0u; r < W; ++r) {
                if (row_complete[r] <= block_top_k) {
                    dense_mask |= (1u << r);
                }
            }

            const int total_sel = int(W) * block_top_k;
            device atomic_uint* atomic_vis = (device atomic_uint*)block_vis;
            threadgroup uint sg_counts[8];
            threadgroup uint sg_offsets[8];
            int out_count = 0;

            if (dense_mask == 0u && compact_only != 0) {
                // O(W * K) fast path for long-context sparse verify (up to 1M+):
                // touch ONLY selected blocks + trailing tail blocks instead of
                // scanning all `committed_blocks` (250K blocks = 2,931 barriers at 1M).
                for (int idx = int(tid); idx < total_sel; idx += 256) {
                    const int b = selected[idx];
                    if (b >= 0 && b < max_complete_blocks) {
                        block_vis[b] = 0u;
                    }
                }
                for (int b = committed_blocks + int(tid); b < max_complete_blocks; b += 256) {
                    block_vis[b] = 0u;
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (int idx = int(tid); idx < total_sel; idx += 256) {
                    const uint r = uint(idx / block_top_k);
                    const int b = selected[idx];
                    if (b >= 0 && b < max_complete_blocks) {
                        atomic_fetch_or_explicit(atomic_vis + b, 1u << r, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);

                // Deduplicate & compact directly over `selected[0 ..< total_sel]`.
                // `block_vis[committed_blocks ..< max_complete_blocks]` is preserved
                // untouched for the `tail_vis` loop below.
                for (int base = 0; base < total_sel; base += 256) {
                    const int idx = base + int(tid);
                    const int b = (idx < total_sel) ? selected[idx] : -1;
                    const uint v = (b >= 0 && b < committed_blocks)
                        ? atomic_exchange_explicit(atomic_vis + b, 0u, memory_order_relaxed)
                        : 0u;
                    const uint nz = (v != 0u) ? 1u : 0u;
                    const uint in_sg = simd_prefix_exclusive_sum(nz);
                    const uint sg_tot = simd_sum(nz);
                    if (lane == 0u) sg_counts[sg] = sg_tot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint acc = 0u;
                        for (uint s = 0u; s < 8u; ++s) {
                            sg_offsets[s] = acc;
                            acc += sg_counts[s];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (nz != 0u) {
                        const int dst = out_count + int(sg_offsets[sg] + in_sg);
                        active_blocks[dst] = b;
                        active_vis[dst] = v;
                    }
                    out_count += int(sg_offsets[7] + sg_counts[7]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (int b = int(tid); b < max_complete_blocks; b += 256) {
                    block_vis[b] = (b < committed_blocks) ? dense_mask : 0u;
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (int idx = int(tid); idx < total_sel; idx += 256) {
                    const uint r = uint(idx / block_top_k);
                    if (((dense_mask >> r) & 1u) != 0u) continue;
                    const int b = selected[idx];
                    if (b >= 0 && b < max_complete_blocks) {
                        atomic_fetch_or_explicit(atomic_vis + b, 1u << r, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (int base = 0; base < committed_blocks; base += 256) {
                    const int b = base + int(tid);
                    const uint v = (b < committed_blocks) ? block_vis[b] : 0u;
                    const uint nz = (v != 0u) ? 1u : 0u;
                    const uint in_sg = simd_prefix_exclusive_sum(nz);
                    const uint sg_tot = simd_sum(nz);
                    if (lane == 0u) sg_counts[sg] = sg_tot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint acc = 0u;
                        for (uint s = 0u; s < 8u; ++s) {
                            sg_offsets[s] = acc;
                            acc += sg_counts[s];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (nz != 0u) {
                        const int dst = out_count + int(sg_offsets[sg] + in_sg);
                        active_blocks[dst] = b;
                        active_vis[dst] = v;
                    }
                    out_count += int(sg_offsets[7] + sg_counts[7]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (tid == 0u) {
                active_count[0] = out_count;
            }

            const int tail_start = committed_blocks * ratio;
            for (int k = int(tid); k < tail_len; k += 256) {
                const int t = tail_start + k;
                uint mask = 0u;
                if (t < past_len) {
                    const int blk = committed_blocks;
                    const uint blk_sel = (blk < max_complete_blocks) ? block_vis[blk] : 0u;
                    for (uint r = 0u; r < W; ++r) {
                        const int cb_r = row_complete[r];
                        if (cb_r <= block_top_k || blk >= cb_r || (((blk_sel >> r) & 1u) != 0u)) {
                            mask |= (1u << r);
                        }
                    }
                } else {
                    const uint a = uint(t - past_len);
                    const int blk = (past_len + win_depths[a]) / ratio;
                    const uint blk_sel = (blk < max_complete_blocks) ? block_vis[blk] : 0u;
                    for (uint r = 0u; r < W; ++r) {
                        if (((win_vis[r] >> a) & 1u) == 0u) continue;
                        const int cb_r = row_complete[r];
                        if (cb_r <= block_top_k || blk >= cb_r || (((blk_sel >> r) & 1u) != 0u)) {
                            mask |= (1u << r);
                        }
                    }
                }
                tail_vis[k] = mask;
            }
            """,
        header: "#include <metal_atomic>\n",
        ensureRowContiguous: true)

    private static let expandPackedMaskKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_expand_packed_mask",
        inputNames: ["block_vis", "tail_vis", "limits"],
        outputNames: ["mask"],
        source: """
            const int t = int(thread_position_in_grid.x);
            const uint r = thread_position_in_grid.y;
            const int total_len = limits[0];
            const int tail_start = limits[1];
            const int ratio = limits[2];
            if (t >= total_len) return;
            const uint bits = (t < tail_start) ? block_vis[t / ratio] : tail_vis[t - tail_start];
            mask[size_t(r) * size_t(total_len) + size_t(t)] = (((bits >> r) & 1u) != 0u);
            """,
        ensureRowContiguous: true)

    /// Multi-tile (256 threads x `numTiles`) exact active-block compaction + tail visibility builder
    /// for macro-batched QSA sparse prefill (`BQ = 16` rows per tile). Eliminates per-16-row host
    /// launch loops while matching `packActiveKernel` / `selectedTokenMask` bit-for-bit.
    private static let packPrefillTilesKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_prefill_pack_tiles",
        inputNames: ["selected", "limits"],
        outputNames: ["active_blocks", "active_vis", "tail_vis", "tile_meta", "block_vis"],
        source: """
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = tid / 32u;
            const uint tile = threadgroup_position_in_grid.y;

            const int macro_past = limits[0];
            const int M = limits[1];
            const int block_top_k = limits[2];
            const int ratio = limits[3];
            const int active_cap = limits[4];
            const int max_tail_len = limits[5];
            const int max_complete_all = limits[6];
            const int tile_rows = limits[7];

            const int r0 = int(tile) * tile_rows;
            const int W_t = min(tile_rows, M - r0);
            const int tile_past = macro_past + r0;
            const int committed_blocks = tile_past / ratio;
            const int max_complete = (tile_past + W_t) / ratio;
            const int tail_start = committed_blocks * ratio;
            const int tail_len = (tile_past + W_t) - tail_start;

            uint dense_mask = 0u;
            for (int r = 0; r < W_t; ++r) {
                const int cb_r = (tile_past + r + 1) / ratio;
                if (cb_r <= block_top_k) {
                    dense_mask |= (1u << uint(r));
                }
            }

            const size_t sel_base = size_t(r0) * size_t(block_top_k);
            const int total_sel = W_t * block_top_k;
            device uint* bvis_row = block_vis + size_t(tile) * size_t(max_complete_all);
            device atomic_uint* atomic_vis = (device atomic_uint*)bvis_row;
            device int* ab_out = active_blocks + size_t(tile) * size_t(active_cap);
            device uint* av_out = active_vis + size_t(tile) * size_t(active_cap);
            device uint* tv_out = tail_vis + size_t(tile) * size_t(max_tail_len);

            threadgroup uint sg_counts[8];
            threadgroup uint sg_offsets[8];
            int out_count = 0;

            if (dense_mask == 0u) {
                for (int idx = int(tid); idx < total_sel; idx += 256) {
                    const int b = selected[sel_base + size_t(idx)];
                    if (b >= 0 && b < max_complete) {
                        bvis_row[b] = 0u;
                    }
                }
                for (int b = committed_blocks + int(tid); b < max_complete; b += 256) {
                    bvis_row[b] = 0u;
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (int idx = int(tid); idx < total_sel; idx += 256) {
                    const uint r = uint(idx / block_top_k);
                    const int b = selected[sel_base + size_t(idx)];
                    if (b >= 0 && b < max_complete) {
                        atomic_fetch_or_explicit(atomic_vis + b, 1u << r, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (int base = 0; base < total_sel; base += 256) {
                    const int idx = base + int(tid);
                    const int b = (idx < total_sel) ? selected[sel_base + size_t(idx)] : -1;
                    const uint v = (b >= 0 && b < committed_blocks)
                        ? atomic_exchange_explicit(atomic_vis + b, 0u, memory_order_relaxed)
                        : 0u;
                    const uint nz = (v != 0u) ? 1u : 0u;
                    const uint in_sg = simd_prefix_exclusive_sum(nz);
                    const uint sg_tot = simd_sum(nz);
                    if (lane == 0u) sg_counts[sg] = sg_tot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint acc = 0u;
                        for (uint s = 0u; s < 8u; ++s) {
                            sg_offsets[s] = acc;
                            acc += sg_counts[s];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (nz != 0u) {
                        const int dst = out_count + int(sg_offsets[sg] + in_sg);
                        ab_out[dst] = b;
                        av_out[dst] = v;
                    }
                    out_count += int(sg_offsets[7] + sg_counts[7]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (int b = int(tid); b < max_complete; b += 256) {
                    bvis_row[b] = (b < committed_blocks) ? dense_mask : 0u;
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (int idx = int(tid); idx < total_sel; idx += 256) {
                    const uint r = uint(idx / block_top_k);
                    if (((dense_mask >> r) & 1u) != 0u) continue;
                    const int b = selected[sel_base + size_t(idx)];
                    if (b >= 0 && b < max_complete) {
                        atomic_fetch_or_explicit(atomic_vis + b, 1u << r, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device);

                for (int base = 0; base < committed_blocks; base += 256) {
                    const int b = base + int(tid);
                    const uint v = (b < committed_blocks) ? bvis_row[b] : 0u;
                    const uint nz = (v != 0u) ? 1u : 0u;
                    const uint in_sg = simd_prefix_exclusive_sum(nz);
                    const uint sg_tot = simd_sum(nz);
                    if (lane == 0u) sg_counts[sg] = sg_tot;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        uint acc = 0u;
                        for (uint s = 0u; s < 8u; ++s) {
                            sg_offsets[s] = acc;
                            acc += sg_counts[s];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (nz != 0u) {
                        const int dst = out_count + int(sg_offsets[sg] + in_sg);
                        ab_out[dst] = b;
                        av_out[dst] = v;
                    }
                    out_count += int(sg_offsets[7] + sg_counts[7]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            if (tid == 0u) {
                tile_meta[size_t(tile) * 4u + 0u] = out_count;
                tile_meta[size_t(tile) * 4u + 1u] = tail_start;
                tile_meta[size_t(tile) * 4u + 2u] = tail_len;
                tile_meta[size_t(tile) * 4u + 3u] = W_t;
            }

            for (int k = int(tid); k < tail_len; k += 256) {
                const int pos = tail_start + k;
                const int blk = pos / ratio;
                const uint blk_sel = (blk < max_complete) ? bvis_row[blk] : 0u;
                uint mask = 0u;
                for (int r = 0; r < W_t; ++r) {
                    if (pos > tile_past + r) continue;
                    const int cb_r = (tile_past + r + 1) / ratio;
                    if (cb_r <= block_top_k || blk >= cb_r || (((blk_sel >> uint(r)) & 1u) != 0u)) {
                        mask |= (1u << uint(r));
                    }
                }
                tv_out[k] = mask;
            }
            """,
        header: "#include <metal_atomic>\n",
        ensureRowContiguous: true)

    /// Pure Metal 3 fused QSA indexer scorer: computes
    /// `scores[b, s, blk] = sum_h max(0, <q[b, h, s], k[b, 0, blk]>) / sqrt(D)`
    /// (with optional inline causal block mask `blk >= row_complete[s] -> -inf`) in ONE dispatch.
    ///
    /// - `S == 1` fast path (`H_idx <= 8`): hoists all `H_idx` query heads into registers ONCE and
    ///   sweeps 16 pooled blocks per simdgroup with contiguous vectorized loads (hits HBM roofline
    ///   all the way to 1M context with zero intermediate `[B, H_idx, 1, N_blk]` tensors).
    /// - `S >= 2` multi-row verify path: loads each pooled block ONCE into registers and sweeps
    ///   all `S` query rows and `H_idx` heads with inline causal `-inf` masking.
    private static let fusedScoreKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_indexer_score_v2",
        inputNames: ["q", "k", "row_complete", "meta"],
        outputNames: ["scores"],
        source: """
            constexpr int E = D / 32;
            const uint tid = thread_position_in_threadgroup.x;
            const int sg = int(tid >> 5);
            const int lane = int(tid & 31u);
            const int b = int(threadgroup_position_in_grid.y);

            const int H_idx = meta[1];
            const int S = meta[2];
            const int N_blk = meta[3];
            const int has_causal = meta[4];
            const float inv_sqrt_d = as_type<float>(meta[5]);

            const size_t q_b_off = (size_t)b * q_strides[0] + (size_t)(lane * E) * q_strides[3];
            const size_t q_hstride = q_strides[1];
            const size_t q_sstride = q_strides[2];
            const size_t q_dstride = q_strides[3];
            const size_t k_b_off = (size_t)b * k_strides[0] + (size_t)(lane * E) * k_strides[3];
            const size_t k_bstride = k_strides[2];
            const size_t k_dstride = k_strides[3];
            const size_t out_b_off = (size_t)b * (size_t)S * (size_t)N_blk;

            if (S == 1 && H_FAST > 0) {
                // Decode fast path: hoist all H_FAST query heads into registers once, sweep 16 blocks/SG.
                constexpr int BLK_PER_SG = 16;
                const int blk0 = (int(threadgroup_position_in_grid.x) * 4 + sg) * BLK_PER_SG;
                if (blk0 >= N_blk) return;
                const int blk1 = min(N_blk, blk0 + BLK_PER_SG);
                const int causal_lim = (has_causal != 0) ? row_complete[0] : N_blk;

                float q_reg[H_FAST > 0 ? H_FAST : 1][E];
                _Pragma("clang loop unroll(full)")
                for (int h = 0; h < H_FAST; h++) {
                    const size_t q_off = q_b_off + (size_t)h * q_hstride;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        q_reg[h][j] = float(q[q_off + (size_t)j * q_dstride]);
                    }
                }

                for (int blk = blk0; blk < blk1; blk++) {
                    if (blk >= causal_lim) {
                        if (lane == 0) scores[out_b_off + (size_t)blk] = -INFINITY;
                        continue;
                    }
                    const size_t k_off = k_b_off + (size_t)blk * k_bstride;
                    float k_reg[E];
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        k_reg[j] = float(k[k_off + (size_t)j * k_dstride]);
                    }
                    float acc = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int h = 0; h < H_FAST; h++) {
                        float dot = 0.0f;
                        _Pragma("clang loop unroll(full)")
                        for (int j = 0; j < E; j++) {
                            dot = fma(q_reg[h][j], k_reg[j], dot);
                        }
                        acc += max(0.0f, simd_sum(dot));
                    }
                    if (lane == 0) {
                        scores[out_b_off + (size_t)blk] = acc * inv_sqrt_d;
                    }
                }
                return;
            }

            const int blk = int(threadgroup_position_in_grid.x) * 4 + sg;
            if (blk >= N_blk) return;

            const size_t k_off = k_b_off + (size_t)blk * k_bstride;
            float k_reg[E];
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < E; j++) {
                k_reg[j] = float(k[k_off + (size_t)j * k_dstride]);
            }

            for (int s = 0; s < S; s++) {
                if (has_causal != 0 && blk >= row_complete[s]) {
                    if (lane == 0) {
                        scores[out_b_off + (size_t)s * (size_t)N_blk + (size_t)blk] = -INFINITY;
                    }
                    continue;
                }
                const size_t q_s_off = q_b_off + (size_t)s * q_sstride;
                float acc = 0.0f;
                for (int h = 0; h < H_idx; h++) {
                    const size_t q_off = q_s_off + (size_t)h * q_hstride;
                    float dot = 0.0f;
                    _Pragma("clang loop unroll(full)")
                    for (int j = 0; j < E; j++) {
                        dot = fma(float(q[q_off + (size_t)j * q_dstride]), k_reg[j], dot);
                    }
                    acc += max(0.0f, simd_sum(dot));
                }
                if (lane == 0) {
                    scores[out_b_off + (size_t)s * (size_t)N_blk + (size_t)blk] = acc * inv_sqrt_d;
                }
            }
            """,
        ensureRowContiguous: false)

    private nonisolated(unsafe) static let dummyRowComplete = MLXArray([Int32(0)])

    private static let reportDecodeMask: Void = {
        RuntimeDiagnostics.write(Data(
            "[Qwen4Exp] qsa_decode_mask=active score_math=unchanged selection=unchanged\n".utf8))
    }()

    /// Metal 4 NAX fused QSA prefill indexer scorer: computes
    /// `scores[m, blk] = half(min(65504, sum_h ReLU(<q[0, h, m], k[0, 0, blk]>) / sqrt(D)))`
    /// with inline causal block masking (`blk >= row_complete[m] -> -inf`) directly into a
    /// compact `[M, N_blk]` `float16` buffer (eliminating `[H_idx, M, N_blk]` FP32 temporaries).
    private static let fusedScorePrefillNAXKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_prefill_score_nax_f16",
        inputNames: ["q", "k", "row_complete", "meta"],
        outputNames: ["scores"],
        source: """
            constexpr int K_PAD = D + 8;
            constexpr int DC8 = D / 8;
            constexpr int D_CHUNKS = D / 64;
            const int H_idx = meta[0];
            const int M = meta[1];
            const int N_blk = meta[2];
            const float inv_sqrt_d = as_type<float>(meta[3]);

            const ushort lane = thread_index_in_simdgroup;
            const ushort sg = simdgroup_index_in_threadgroup;
            const uint tid = uint(sg) * 32u + uint(lane);
            const short qid = lane >> 2;
            const short fm = (qid & 4) | ((lane >> 1) & 3);
            const short fn = ((qid & 2) | (lane & 1)) * 4;

            const int b0 = int(threadgroup_position_in_grid.x) * 64;
            const int m0 = int(threadgroup_position_in_grid.y) * 64;
            const int rb = m0 + int(sg) * 16;
            const int rows_avail = M - rb;

            threadgroup bfloat K_sh[64 * K_PAD];
            const device ushort* kw = (const device ushort*)k;
            threadgroup ushort* k_u16 = (threadgroup ushort*)K_sh;
            for (int w = int(tid); w < 64 * DC8; w += 128) {
                const int kr = w / DC8;
                const int c8 = (w % DC8) * 8;
                const int blk = b0 + kr;
                if (blk < N_blk) {
                    *(threadgroup uint4*)(k_u16 + kr * K_PAD + c8) =
                        *(const device uint4*)(kw + (size_t)blk * D + c8);
                } else {
                    *(threadgroup uint4*)(k_u16 + kr * K_PAD + c8) = uint4(0u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (rows_avail <= 0) return;

            constexpr auto desc = matmul2d_descriptor(
                16, 64, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroup> op;
            tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK(
                K_sh, dextents<int32_t, 2>(K_PAD, 64));

            const int safe_rows = min(16, rows_avail);
            const size_t q_hstride = (size_t)M * (size_t)D;

            float acc[32];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

            for (int h = 0; h < H_idx; ++h) {
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
                    (device bfloat*)q + (size_t)h * q_hstride + (size_t)rb * (size_t)D,
                    dextents<int32_t, 2>(D, safe_rows));
                auto q0 = tQ.slice(0, 0);
                auto k0 = tK.slice(0, 0);
                auto P = op.template get_destination_cooperative_tensor<
                    decltype(q0), decltype(k0), float>();
                #pragma clang loop unroll(full)
                for (int i = 0; i < 32; ++i) P[i] = 0.0f;
                #pragma clang loop unroll(full)
                for (int c = 0; c < D_CHUNKS; ++c) {
                    auto qc = tQ.slice(c * 64, 0);
                    auto kc = tK.slice(c * 64, 0);
                    op.run(qc, kc, P);
                }
                #pragma clang loop unroll(full)
                for (int i = 0; i < 32; ++i) acc[i] += max(0.0f, P[i]);
            }

            #pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                const int m = rb + fm + 8 * r;
                if (m < M) {
                    const int lim = row_complete[m];
                    const size_t srow = (size_t)m * (size_t)N_blk;
                    #pragma clang loop unroll(full)
                    for (int f = 0; f < 4; ++f) {
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            const int blk = b0 + f * 16 + fn + j;
                            if (blk < N_blk) {
                                const float v = (blk < lim)
                                    ? min(65504.0f, acc[f * 8 + r * 4 + j] * inv_sqrt_d)
                                    : -INFINITY;
                                scores[srow + (size_t)blk] = half(v);
                            }
                        }
                    }
                }
            }
            """,
        header: "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n",
        ensureRowContiguous: true)

    /// Exact O(N_blk) 2-pass L1-resident radix histogram top-K selector over non-negative `float16`
    /// QSA indexer scores `[M, N_blk]`. One 256-thread TG per query row, eliminating O(N log N)
    /// `argPartition` sorting at 8K-1M context lengths.
    private static let radixTopKPrefillKernel = MLXFast.metalKernel(
        name: "vmlx_qsa_prefill_radix_topk_f16",
        inputNames: ["scores", "row_complete", "meta"],
        outputNames: ["selected"],
        source: """
            const uint tid = thread_position_in_threadgroup.x;
            const int m = int(threadgroup_position_in_grid.y);
            const int M = meta[0];
            const int N_blk = meta[1];
            const int K = meta[2];
            if (m >= M) return;

            const int lim = min(N_blk, row_complete[m]);
            device int* out_row = selected + (size_t)m * (size_t)K;
            if (lim <= K) {
                for (int i = int(tid); i < K; i += 256) {
                    out_row[i] = (i < lim) ? i : 0;
                }
                return;
            }

            const device half* srow = scores + (size_t)m * (size_t)N_blk;
            threadgroup uint hist_raw[256];
            threadgroup atomic_uint* hist = (threadgroup atomic_uint*)hist_raw;
            threadgroup uint smeta[6];  // 0:T_hi, 1:rem_hi, 2:T_key, 3:ties_needed, 4:out_pos, 5:tie_cnt

            // Pass 1: 128-bin coarse histogram over high byte of non-negative float16 key
            if (tid < 128u) hist_raw[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int b = int(tid); b < lim; b += 256) {
                const ushort raw = as_type<ushort>(srow[b]);
                const ushort key = ((raw & 0x8000u) != 0u || (raw & 0x7C00u) == 0x7C00u) ? 0u : raw;
                atomic_fetch_add_explicit(hist + (key >> 8), 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                uint acc = 0u;
                uint t_hi = 0u;
                uint above_hi = 0u;
                for (int hi = 127; hi >= 0; --hi) {
                    const uint c = hist_raw[hi];
                    if (acc + c >= uint(K)) {
                        t_hi = uint(hi);
                        above_hi = acc;
                        break;
                    }
                    acc += c;
                }
                smeta[0] = t_hi;
                smeta[1] = uint(K) - above_hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 2: 256-bin fine histogram over low byte inside bucket T_hi
            const uint T_hi = smeta[0];
            hist_raw[tid] = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int b = int(tid); b < lim; b += 256) {
                const ushort raw = as_type<ushort>(srow[b]);
                const ushort key = ((raw & 0x8000u) != 0u || (raw & 0x7C00u) == 0x7C00u) ? 0u : raw;
                if (uint(key >> 8) == T_hi) {
                    atomic_fetch_add_explicit(hist + (key & 0xFFu), 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                const uint rem_hi = smeta[1];
                uint acc2 = 0u;
                uint t_lo = 0u;
                uint above_lo = 0u;
                for (int lo = 255; lo >= 0; --lo) {
                    const uint c = hist_raw[lo];
                    if (acc2 + c >= rem_hi) {
                        t_lo = uint(lo);
                        above_lo = acc2;
                        break;
                    }
                    acc2 += c;
                }
                smeta[2] = (T_hi << 8) | t_lo;
                smeta[3] = rem_hi - above_lo;
                smeta[4] = 0u;
                smeta[5] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pass 3: deterministic zero-atomic ascending-index emission via simd_prefix_exclusive_sum.
            // Under ReLU indexers, many trailing blocks tie at exact score 0.0; ascending-index
            // selection guarantees bitwise-identical top-K results across runs without atomic races.
            const uint T_key = smeta[2];
            const uint ties_needed = smeta[3];
            const ushort lane = thread_index_in_simdgroup;
            const ushort sg = simdgroup_index_in_threadgroup;
            threadgroup uint sg_gt[8];
            threadgroup uint sg_eq[8];
            threadgroup uint sg_gt_off[8];
            threadgroup uint sg_eq_off[8];
            uint out_pos = 0u;
            uint tie_used = 0u;

            for (int base = 0; base < lim; base += 256) {
                const int b = base + int(tid);
                uint is_gt = 0u;
                uint is_eq = 0u;
                if (b < lim) {
                    const ushort raw = as_type<ushort>(srow[b]);
                    const ushort key = ((raw & 0x8000u) != 0u || (raw & 0x7C00u) == 0x7C00u) ? 0u : raw;
                    is_gt = (uint(key) > T_key) ? 1u : 0u;
                    is_eq = (uint(key) == T_key) ? 1u : 0u;
                }
                const uint gt_in_sg = simd_prefix_exclusive_sum(is_gt);
                const uint eq_in_sg = simd_prefix_exclusive_sum(is_eq);
                const uint gt_sg_tot = simd_sum(is_gt);
                const uint eq_sg_tot = simd_sum(is_eq);
                if (lane == 0u) {
                    sg_gt[sg] = gt_sg_tot;
                    sg_eq[sg] = eq_sg_tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint ag = 0u;
                    uint ae = 0u;
                    for (uint s = 0u; s < 8u; ++s) {
                        sg_gt_off[s] = ag;
                        ag += sg_gt[s];
                        sg_eq_off[s] = ae;
                        ae += sg_eq[s];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint chunk_gt = sg_gt_off[7] + sg_gt[7];
                const uint chunk_eq = sg_eq_off[7] + sg_eq[7];
                const uint ties_rem = (ties_needed > tie_used) ? (ties_needed - tie_used) : 0u;
                const uint chunk_eq_take = min(chunk_eq, ties_rem);
                if (is_gt != 0u) {
                    const uint p = out_pos + sg_gt_off[sg] + gt_in_sg;
                    if (p < uint(K)) out_row[p] = b;
                } else if (is_eq != 0u) {
                    const uint ti = sg_eq_off[sg] + eq_in_sg;
                    if (ti < chunk_eq_take) {
                        const uint p = out_pos + chunk_gt + ti;
                        if (p < uint(K)) out_row[p] = b;
                    }
                }
                out_pos += chunk_gt + chunk_eq_take;
                tie_used += chunk_eq_take;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            """,
        header: "#include <metal_atomic>\n",
        ensureRowContiguous: true)
    #endif

    /// Fused QSA indexer scoring (`ReLU(q @ k^T).sum(axis: 1) / sqrt(D)` + optional causal mask).
    /// Dispatches the single-pass pure Metal 3 kernel for decode & multi-row verify (`1 <= S <= 32`)
    /// when `pooledKeys` has 1 KV head and `D in {64, 128, 256}`, falling back cleanly otherwise.
    static func computeIndexerScores(
        query: MLXArray,
        pooledKeys: MLXArray,
        rowComplete: MLXArray? = nil,
        useFused: Bool? = nil
    ) -> MLXArray {
        let B = query.dim(0)
        let HIdx = query.dim(1)
        let S = query.dim(2)
        let D = query.dim(3)
        let nBlk = pooledKeys.dim(2)

        #if canImport(Metal)
        let eligibleSize = (S == 1) || ((S * nBlk) <= 131_072)
        if (useFused ?? fusedIndexerScoreEnabled),
            Device.defaultDevice().deviceType == .gpu,
            pooledKeys.dim(1) == 1,
            (1 ... 32).contains(S),
            eligibleSize,
            nBlk > 0,
            (D == 64 || D == 128 || D == 256),
            query.dtype == pooledKeys.dtype,
            [.float16, .bfloat16, .float32].contains(query.dtype)
        {
            let invSqrtD = 1.0 / sqrt(Float(D))
            let hasCausal: Int32 = rowComplete != nil ? 1 : 0
            let meta = MLXArray([
                Int32(B), Int32(HIdx), Int32(S), Int32(nBlk),
                hasCausal, Int32(bitPattern: invSqrtD.bitPattern),
            ])
            let hFast = (S == 1 && HIdx <= 8) ? HIdx : 0
            let blocksPerTG = hFast > 0 ? (4 * 16) : 4
            let tgBlocks = (nBlk + blocksPerTG - 1) / blocksPerTG
            return fusedScoreKernel(
                [query, pooledKeys, rowComplete ?? dummyRowComplete, meta],
                template: [("D", D), ("H_FAST", hFast)],
                grid: (tgBlocks * 128, B, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[B, S, nBlk]],
                outputDTypes: [.float32])[0]
        }
        #endif

        var scores = matmul(query, pooledKeys.transposed(0, 1, 3, 2))
        scores = maximum(scores.asType(.float32), MLXArray(Float(0))).sum(axis: 1)
        scores = scores / sqrt(Float(D))
        if let rowComplete {
            let blockIdx = MLXArray.arange(0, nBlk, dtype: .int32)
            let validBlocks = MLX.less(
                blockIdx.reshaped(1, 1, nBlk),
                rowComplete.reshaped(1, S, 1))
            scores = MLX.where(validBlocks, scores, MLXArray(-Float.infinity))
        }
        return scores
    }

    /// Selects compact sparse token indices (`S == 1, B == 1`) for O(1) K/V gather + unmasked
    /// SDPA, GPU-compacted sparse blocks (`2 <= S <= 16, B == 1` when `allowSparseBlocks` is set)
    /// for O(budget) `MultiRowDecodeAttention.attendSparseQSA`, or a boolean mask otherwise.
    /// Returns `nil` when `maxCompleteBlocks <= blockTopK` (plain causal/unmasked attention).
    static func select(
        query: MLXArray,
        pooledKeys: MLXArray,
        pastLen: Int,
        compressRatio: Int,
        blockTopK: Int,
        keyLen: Int,
        useSparseGather: Bool? = nil,
        useDecodeMask: Bool? = nil,
        allowSparseBlocks: Bool = false
    ) -> Selection? {
        let seqLen = query.dim(2)
        let maxCompleteBlocks = keyLen / compressRatio
        guard maxCompleteBlocks > blockTopK else { return nil }

        if (useSparseGather ?? sparseGatherEnabled),
            query.dim(0) == 1, seqLen == 1, pastLen + 1 <= keyLen
        {
            let subKeyLen = pastLen + 1
            let subComplete = subKeyLen / compressRatio
            guard subComplete > blockTopK else { return nil }
            let subPooled = pooledKeys.dim(2) > subComplete
                ? pooledKeys[0..., 0..., ..<subComplete, 0...] : pooledKeys
            let scores = computeIndexerScores(query: query, pooledKeys: subPooled)
            let selectedBlocks = argPartition(scores, kth: -blockTopK, axis: -1)[
                0, 0, (-blockTopK)...]
            let blockOffsets = MLXArray((0 ..< compressRatio).map(Int32.init))
                .reshaped(1, compressRatio)
            let blockTokens = (
                selectedBlocks.reshaped(blockTopK, 1) * Int32(compressRatio) + blockOffsets
            ).reshaped(-1)
            let tailStart = subComplete * compressRatio
            if tailStart < subKeyLen {
                let tailTokens = MLXArray((tailStart ..< subKeyLen).map(Int32.init))
                return .indices(concatenated([blockTokens, tailTokens], axis: 0))
            }
            return .indices(blockTokens)
        }

        #if canImport(Metal)
        if allowSparseBlocks,
            query.dim(0) == 1, (2 ... 16).contains(seqLen),
            pastLen + seqLen <= keyLen,
            Device.defaultDevice().deviceType == .gpu,
            RuntimeEnvironment.value("VMLX_QSA_LINEAR_PACKED") != "0"
        {
            let subKeyLen = pastLen + seqLen
            let subMaxComplete = subKeyLen / compressRatio
            let subPooled = pooledKeys.dim(2) > subMaxComplete
                ? pooledKeys[0..., 0..., ..<subMaxComplete, 0...] : pooledKeys
            let rowComplete = (0 ..< seqLen).map { Int32((pastLen + $0 + 1) / compressRatio) }
            let completeCounts = MLXArray(rowComplete)
            let scores = computeIndexerScores(
                query: query, pooledKeys: subPooled, rowComplete: completeCounts)
            let selected = argPartition(scores, kth: -blockTopK, axis: -1)[
                .ellipsis, (-blockTopK)...]
            let committedBlocks = pastLen / compressRatio
            let tailStart = committedBlocks * compressRatio
            let tailLen = subKeyLen - tailStart
            let allRowsSparse = rowComplete.allSatisfy { Int($0) > blockTopK }
            let activeCap = allRowsSparse
                ? max(1, min(committedBlocks, seqLen * blockTopK))
                : max(1, committedBlocks)
            let packed = packActiveKernel(
                [
                    selected.reshaped(seqLen, blockTopK).asType(.int32),
                    completeCounts,
                    MultiRowDecodeAttention.causalWindowBits(seqLen),
                    MLXArray((0 ..< seqLen).map(Int32.init)),
                    MLXArray([
                        Int32(committedBlocks), Int32(subMaxComplete), Int32(seqLen),
                        Int32(blockTopK), Int32(pastLen), Int32(compressRatio), Int32(tailLen),
                        Int32(1),
                    ]),
                ],
                grid: (256, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [
                    [activeCap],
                    [activeCap],
                    [max(1, tailLen)],
                    [1],
                    [max(1, subMaxComplete)],
                ],
                outputDTypes: [.int32, .uint32, .uint32, .int32, .uint32])
            return .packedSparseBlocks(
                activeBlocks: packed[0],
                activeVis: packed[1],
                tailVis: packed[2],
                activeCount: packed[3],
                tailStart: tailStart,
                ratio: compressRatio,
                tailLen: tailLen)
        }
        #endif

        return selectedTokenMask(
            query: query, pooledKeys: pooledKeys, pastLen: pastLen,
            compressRatio: compressRatio, blockTopK: blockTopK, keyLen: keyLen,
            useDecodeMask: useDecodeMask
        ).map(Selection.mask)
    }

    /// Batched macro-tile QSA block selection for `M`-row prefill macro-batches (`B == 1`, GPU).
    /// Runs 1 batched indexer score matmul + 1 `argPartition` + 1 `packPrefillTilesKernel` across
    /// all `ceil(M / 16)` 16-row query tiles. Returns `nil` if every row falls below `blockTopK`
    /// (caller runs plain causal SDPA) or if GPU Metal packing is unavailable.
    static func selectPrefillMacroBatch(
        query: MLXArray,
        pooledKeys: MLXArray,
        pastLen: Int,
        compressRatio: Int,
        blockTopK: Int,
        keyLen: Int,
        tileRows: Int = 16
    ) -> PackedPrefillTiles? {
        #if canImport(Metal)
        let M = query.dim(2)
        guard query.dim(0) == 1, M >= 1, pastLen + M <= keyLen,
            (1 ... 16).contains(tileRows),
            Device.defaultDevice().deviceType == .gpu
        else { return nil }
        let maxKeyEnd = pastLen + M
        let maxCompleteAll = maxKeyEnd / compressRatio
        guard maxCompleteAll > blockTopK else { return nil }

        let subPooled = pooledKeys.dim(2) > maxCompleteAll
            ? pooledKeys[0..., 0..., ..<maxCompleteAll, 0...] : pooledKeys
        let rowComplete = MLXArray((0 ..< M).map { Int32((pastLen + $0 + 1) / compressRatio) })
        let selected: MLXArray
        let dIdx = query.dim(3)
        let hIdx = query.dim(1)
        if LaneQMM.available(),
            M >= 16,
            (dIdx == 64 || dIdx == 128),
            hIdx >= 1, hIdx <= 8,
            subPooled.dim(1) == 1,
            query.dtype == .bfloat16, subPooled.dtype == .bfloat16,
            RuntimeEnvironment.value("VMLX_QSA_PREFILL_RADIX_TOPK") != "0"
        {
            let invSqrtD = 1.0 / sqrt(Float(dIdx))
            let scoreMeta = MLXArray([
                Int32(hIdx), Int32(M), Int32(maxCompleteAll),
                Int32(bitPattern: invSqrtD.bitPattern),
            ])
            let scoreTGX = (maxCompleteAll + 63) / 64
            let scoreTGY = (M + 63) / 64
            let scoresF16 = fusedScorePrefillNAXKernel(
                [query, subPooled, rowComplete, scoreMeta],
                template: [("D", dIdx)],
                grid: (scoreTGX * 128, scoreTGY, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[M, maxCompleteAll]],
                outputDTypes: [.float16])[0]
            let topkMeta = MLXArray([Int32(M), Int32(maxCompleteAll), Int32(blockTopK)])
            selected = radixTopKPrefillKernel(
                [scoresF16, rowComplete, topkMeta],
                grid: (256, M, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[M, blockTopK]],
                outputDTypes: [.int32])[0]
        } else {
            let scores = computeIndexerScores(
                query: query, pooledKeys: subPooled, rowComplete: rowComplete)
            selected = argPartition(scores, kth: -blockTopK, axis: -1)[
                .ellipsis, (-blockTopK)...].reshaped(M, blockTopK).asType(.int32)
        }

        let numTiles = (M + tileRows - 1) / tileRows
        let lastTilePast = pastLen + (numTiles - 1) * tileRows
        let maxCommitted = lastTilePast / compressRatio
        let activeCap = max(1, min(maxCommitted, tileRows * blockTopK))
        let maxTailLen = max(1, compressRatio + tileRows)
        let packed = packPrefillTilesKernel(
            [
                selected,
                MLXArray([
                    Int32(pastLen), Int32(M), Int32(blockTopK), Int32(compressRatio),
                    Int32(activeCap), Int32(maxTailLen), Int32(max(1, maxCompleteAll)),
                    Int32(tileRows),
                ]),
            ],
            grid: (256, numTiles, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [
                [numTiles, activeCap],
                [numTiles, activeCap],
                [numTiles, maxTailLen],
                [numTiles, 4],
                [numTiles, max(1, maxCompleteAll)],
            ],
            outputDTypes: [.int32, .uint32, .uint32, .int32, .uint32])
        return PackedPrefillTiles(
            activeBlocks: packed[0],
            activeVis: packed[1],
            tailVis: packed[2],
            tileMeta: packed[3],
            activeCap: activeCap,
            maxTailLen: maxTailLen,
            ratio: compressRatio,
            numTiles: numTiles,
            tileRows: tileRows)
        #else
        return nil
        #endif
    }

    /// Boolean attention mask [B, 1, T, keyLen] from indexer scores.
    ///
    /// - Parameters:
    ///   - query: roped indexer queries [B, H, T, D]
    ///   - pooledKeys: roped, normed mean-pooled blocks [B, 1, numBlocks, D]
    ///   - pastLen: tokens already in the cache before this segment
    ///   - compressRatio: tokens per block
    ///   - blockTopK: blocks kept per query position
    ///   - keyLen: total raw key length (cache + this segment)
    /// - Returns: nil when every query still falls below the sparse
    ///   threshold (dense attention should run unmasked).
    static func selectedTokenMask(
        query: MLXArray,
        pooledKeys: MLXArray,
        pastLen: Int,
        compressRatio: Int,
        blockTopK: Int,
        keyLen: Int,
        useDecodeMask: Bool? = nil
    ) -> MLXArray? {
        let seqLen = query.dim(2)
        let maxCompleteBlocks = keyLen / compressRatio
        guard maxCompleteBlocks > blockTopK else { return nil }

        #if canImport(Metal)
        if useDecodeMask ?? decodeMaskEnabled,
            query.dim(0) == 1, seqLen == 1, pastLen + 1 == keyLen,
            Device.defaultDevice().deviceType == .gpu
        {
            // Every complete block is behind this single query. The generic
            // valid-block where() would retain every score unchanged. Keep the
            // same partition and tie handling, and fuse only boolean mask work.
            let scores = computeIndexerScores(query: query, pooledKeys: pooledKeys)
            let selected = argPartition(scores, kth: -blockTopK, axis: -1)[
                .ellipsis, (-blockTopK)...]
            let blocks = (keyLen + compressRatio - 1) / compressRatio
            let result = decodeMaskKernel(
                [selected, MLXArray([Int32(keyLen), Int32(blockTopK)])],
                template: [("RATIO", compressRatio)],
                grid: (blocks * 32, 1, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, 1, 1, keyLen]], outputDTypes: [.bool])[0]
            _ = reportDecodeMask
            return result
        }
        #endif

        // Only blocks fully behind each query are candidates.
        let queryEnds = MLXArray(
            (0 ..< seqLen).map { Int32(pastLen + $0 + 1) })  // [T]
        let completeCounts = floorDivide(queryEnds, MLXArray(Int32(compressRatio)))  // [T]
        let scores = computeIndexerScores(
            query: query, pooledKeys: pooledKeys, rowComplete: completeCounts)

        let selectedBlocks = argPartition(scores, kth: -blockTopK, axis: -1)[
            .ellipsis, (-blockTopK)...]
        // selectedBlocks: [B, T, blockTopK]

        #if canImport(Metal)
        if useDecodeMask ?? decodeMaskEnabled,
            query.dim(0) == 1, seqLen >= 2, seqLen <= 16,
            Device.defaultDevice().deviceType == .gpu
        {
            let blocks = (keyLen + compressRatio - 1) / compressRatio
            let result = multiRowMaskKernel(
                [selectedBlocks.reshaped(seqLen, blockTopK).asType(.int32),
                 MLXArray([Int32(keyLen), Int32(blockTopK), Int32(pastLen)])],
                template: [("RATIO", compressRatio)],
                grid: (blocks * 32, seqLen, 1), threadGroup: (128, 1, 1),
                outputShapes: [[1, 1, seqLen, keyLen]], outputDTypes: [.bool])[0]
            return result
        }
        #endif

        let tokenIdx = MLXArray((0 ..< keyLen).map(Int32.init))  // [keyLen]
        let selectedTokens = tokenMembership(
            selectedBlocks: selectedBlocks, keyLen: keyLen, compressRatio: compressRatio)
        // selectedTokens: [B, T, keyLen]

        // The incomplete tail block up to each query position always attends.
        let tailStarts = completeCounts * Int32(compressRatio)  // [T]
        let tokenRow = tokenIdx.reshaped(1, 1, keyLen)
        let beforeQueryEnd = MLX.less(tokenRow, queryEnds.reshaped(1, seqLen, 1))
        let tail = MLX.logicalAnd(
            MLX.greaterEqual(tokenRow, tailStarts.reshaped(1, seqLen, 1)),
            beforeQueryEnd)
        let causal = beforeQueryEnd

        // Rows with too few complete blocks stay dense-causal.
        let useSparse = MLX.greater(completeCounts, MLXArray(Int32(blockTopK)))  // [T]
        let mask = MLX.where(
            useSparse.reshaped(1, seqLen, 1),
            MLX.logicalOr(selectedTokens, tail),
            causal)
        return expandedDimensions(mask, axis: 1)  // [B, 1, T, keyLen]
    }

    /// Scatter selected block membership, then expand to tokens. Integer max
    /// makes duplicate IDs order-independent without a [B,T,K,blocks] equality
    /// grid. Invalid IDs contribute zero to a safe index, preserving the old
    /// equality implementation's behavior. Causal/tail policy remains above.
    static func tokenMembership(
        selectedBlocks: MLXArray, keyLen: Int, compressRatio: Int
    ) -> MLXArray {
        let blocks = (keyLen + compressRatio - 1) / compressRatio
        let batch = selectedBlocks.dim(0), queries = selectedBlocks.dim(1)
        guard blocks > 0, selectedBlocks.dim(2) > 0 else {
            return MLXArray.zeros([batch, queries, keyLen], dtype: .bool)
        }
        let valid = logicalAnd(
            greaterEqual(selectedBlocks, MLXArray(Int32(0))),
            less(selectedBlocks, MLXArray(Int32(blocks))))
        let safeIDs = MLX.where(valid, selectedBlocks, MLXArray(Int32(0)))
        let batchIDs = MLXArray((0..<batch).map(Int32.init)).reshaped(batch, 1, 1)
        let queryIDs = MLXArray((0..<queries).map(Int32.init)).reshaped(1, queries, 1)
        let membership = MLXArray.zeros([batch, queries, blocks], dtype: .int32)
            .at[batchIDs, queryIDs, safeIDs].maximum(valid.asType(.int32))
            .asType(.bool)
        return broadcast(
            expandedDimensions(membership, axis: -1),
            to: [batch, queries, blocks, compressRatio])
            .reshaped(batch, queries, blocks * compressRatio)[.ellipsis, ..<keyLen]
    }

    private struct BranchBlockKey: Hashable {
        let blockIndex: Int
        let tokens: [Int32]
    }

    /// Exact sparse QSA selection for a DFlash2 draft tree above the QSA budget.
    /// Deduplicates newly completed branch blocks across all tree rows in one batched pass,
    /// runs a single `argPartition`, and packs active committed blocks + exact tail/window
    /// visibility in a single Metal dispatch so attention runs in O(budget) constant time from
    /// 2K to 128K+ context for any `compressRatio` (including `ratio = 4`).
    static func selectTree(
        query: MLXArray,
        committedPooled: MLXArray,
        allKeys: MLXArray,
        pastLen: Int,
        compressRatio: Int,
        blockTopK: Int,
        plan: DFlash2TreePlan,
        windowBits: MLXArray,
        allowSparseBlocks: Bool,
        processBranchBlocks: (_ rawMeanBlocks: MLXArray, _ blockPositions: MLXArray) -> MLXArray
    ) -> Selection? {
        let W = plan.rows
        let maxDepth = plan.depths.max() ?? 0
        let committedBlocks = pastLen / compressRatio
        let maxCompleteBlocks = (pastLen + maxDepth + 1) / compressRatio
        guard maxCompleteBlocks > blockTopK else { return nil }

        let scale = sqrt(Float(query.dim(3)))
        let totalLen = pastLen + W
        let extraMax = maxCompleteBlocks - committedBlocks
        let rowComplete = (0 ..< W).map { Int32((pastLen + plan.paths[$0].count) / compressRatio) }

        let baseScores = committedBlocks > 0
            ? computeIndexerScores(query: query, pooledKeys: committedPooled)
            : nil

        let fullScores: MLXArray
        if extraMax == 0 {
            fullScores = baseScores!
        } else {
            // Deduplicate every newly completed `compressRatio`-token block across all tree paths
            // so all branch blocks are mean-pooled, normed, rotated, and scored in ONE batched GPU pass.
            var uniqueMap: [BranchBlockKey: Int] = [:]
            var flatTokenIndices: [Int32] = []
            var uniqueBlockPositions: [Int32] = []
            var slotToUnique = [Int32](repeating: -1, count: W * extraMax)

            for r in 0 ..< W {
                let path = plan.paths[r]
                let completeR = Int(rowComplete[r])
                guard completeR > committedBlocks else { continue }
                for b in committedBlocks ..< completeR {
                    var tokens: [Int32] = []
                    tokens.reserveCapacity(compressRatio)
                    let blockStart = b * compressRatio
                    for j in 0 ..< compressRatio {
                        let pos = blockStart + j
                        if pos < pastLen {
                            tokens.append(Int32(pos))
                        } else {
                            tokens.append(Int32(pastLen + path[pos - pastLen]))
                        }
                    }
                    let key = BranchBlockKey(blockIndex: b, tokens: tokens)
                    let uid: Int
                    if let existing = uniqueMap[key] {
                        uid = existing
                    } else {
                        uid = uniqueBlockPositions.count
                        uniqueMap[key] = uid
                        flatTokenIndices.append(contentsOf: tokens)
                        uniqueBlockPositions.append(Int32(blockStart))
                    }
                    slotToUnique[r * extraMax + (b - committedBlocks)] = Int32(uid)
                }
            }

            let U = uniqueBlockPositions.count
            let gathered = take(allKeys, MLXArray(flatTokenIndices), axis: 1)
                .reshaped(1, U, compressRatio, allKeys.dim(2))
            let extraMean = gathered.asType(.float32).mean(axis: 2).asType(allKeys.dtype)
            let extraPooled = expandedDimensions(
                processBranchBlocks(extraMean, MLXArray(uniqueBlockPositions).reshaped(1, U)),
                axis: 1)
            let extraScoresAll = maximum(
                matmul(query, extraPooled.transposed(0, 1, 3, 2)).asType(.float32),
                MLXArray(Float(0))
            ).sum(axis: 1) / scale  // [1, W, U]

            let slotMap = MLXArray(slotToUnique).reshaped(W, extraMax)
            let validSlot = MLX.greaterEqual(slotMap, MLXArray(Int32(0)))
            let safeSlot = MLX.where(validSlot, slotMap, MLXArray(Int32(0)))
            let rowOffsets = MLXArray((0 ..< W).map { Int32($0 * U) }).reshaped(W, 1)
            let gatheredScores = take(
                extraScoresAll.reshaped(W * U),
                (rowOffsets + safeSlot).reshaped(-1),
                axis: 0
            ).reshaped(W, extraMax)
            let extraScores = MLX.where(
                validSlot, gatheredScores, MLXArray(-Float.infinity)
            ).reshaped(1, W, extraMax)
            fullScores = baseScores.map { concatenated([$0, extraScores], axis: 2) } ?? extraScores
        }

        // Valid scores are ReLU(...) >= 0.0, strictly above -inf padding for incomplete extra slots,
        // so argPartition always selects only valid completed blocks for every sparse row.
        let selected = argPartition(fullScores, kth: -blockTopK, axis: -1)[
            .ellipsis, (-blockTopK)...]  // [1, W, blockTopK]

        let tailStart = committedBlocks * compressRatio
        let tailLen = totalLen - tailStart

        #if canImport(Metal)
        if W <= 32, Device.defaultDevice().deviceType == .gpu {
            let allRowsSparse = rowComplete.allSatisfy { Int($0) > blockTopK }
            let activeCap = (allowSparseBlocks && allRowsSparse)
                ? max(1, min(committedBlocks, W * blockTopK))
                : max(1, committedBlocks)
            let packed = packActiveKernel(
                [
                    selected.reshaped(W, blockTopK).asType(.int32),
                    MLXArray(rowComplete),
                    windowBits,
                    MLXArray(plan.depths.map(Int32.init)),
                    MLXArray([
                        Int32(committedBlocks), Int32(maxCompleteBlocks), Int32(W),
                        Int32(blockTopK), Int32(pastLen), Int32(compressRatio), Int32(tailLen),
                        Int32(allowSparseBlocks ? 1 : 0),
                    ]),
                ],
                grid: (256, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [
                    [activeCap],
                    [activeCap],
                    [max(1, tailLen)],
                    [1],
                    [max(1, maxCompleteBlocks)],
                ],
                outputDTypes: [.int32, .uint32, .uint32, .int32, .uint32])
            if allowSparseBlocks {
                return .packedSparseBlocks(
                    activeBlocks: packed[0],
                    activeVis: packed[1],
                    tailVis: packed[2],
                    activeCount: packed[3],
                    tailStart: tailStart,
                    ratio: compressRatio,
                    tailLen: tailLen)
            }
            let gridX = ((totalLen + 127) / 128) * 128
            let boolMask = expandPackedMaskKernel(
                [
                    packed[4],
                    packed[2],
                    MLXArray([Int32(totalLen), Int32(tailStart), Int32(compressRatio)]),
                ],
                grid: (gridX, W, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[1, 1, W, totalLen]],
                outputDTypes: [.bool])[0]
            return .mask(boolMask)
        }
        #endif

        // CPU / W > 32 fallback: build exact per-row boolean mask.
        var rowMasks: [MLXArray] = []
        rowMasks.reserveCapacity(W)
        for r in 0 ..< W {
            let path = plan.paths[r]
            let completeBlocks = Int(rowComplete[r])
            var winBool = [Bool](repeating: false, count: W)
            for a in path { winBool[a] = true }

            if completeBlocks <= blockTopK {
                rowMasks.append(concatenated(
                    [MLXArray.ones([1, 1, 1, pastLen], type: Bool.self),
                     MLXArray(winBool).reshaped(1, 1, 1, W)],
                    axis: 3))
                continue
            }
            let rowSel = selected[0, r, 0...]
            let valid = MLX.logicalAnd(
                MLX.greaterEqual(rowSel, MLXArray(Int32(0))),
                MLX.less(rowSel, MLXArray(Int32(completeBlocks))))
            let safeIDs = MLX.where(valid, rowSel, MLXArray(Int32(0))).reshaped(-1)
            let blockMember = MLXArray.zeros([completeBlocks], dtype: .int32)
                .at[safeIDs].maximum(valid.reshaped(-1).asType(.int32))
                .asType(.bool)
            let rowTailStart = completeBlocks * compressRatio
            let prefixTokenMask: MLXArray
            if pastLen > 0 {
                let totalPrefixBlocks = (pastLen + compressRatio - 1) / compressRatio
                let paddedBlocks: MLXArray
                if totalPrefixBlocks > completeBlocks {
                    paddedBlocks = concatenated(
                        [blockMember, MLXArray.ones([totalPrefixBlocks - completeBlocks], type: Bool.self)],
                        axis: 0)
                } else {
                    paddedBlocks = blockMember[..<totalPrefixBlocks]
                }
                let expanded = broadcast(
                    expandedDimensions(paddedBlocks, axis: -1),
                    to: [totalPrefixBlocks, compressRatio]
                ).reshaped(-1)[..<pastLen]
                if rowTailStart < pastLen {
                    let tailMask = MLX.greaterEqual(
                        MLXArray.arange(0, pastLen, dtype: .int32), MLXArray(Int32(rowTailStart)))
                    prefixTokenMask = MLX.logicalOr(expanded, tailMask).reshaped(1, 1, 1, pastLen)
                } else {
                    prefixTokenMask = expanded.reshaped(1, 1, 1, pastLen)
                }
            } else {
                prefixTokenMask = MLXArray.zeros([1, 1, 1, 0], type: Bool.self)
            }
            let winBlocks = (0 ..< W).map { a -> Int32 in
                let pos = pastLen + plan.depths[a]
                return Int32(Swift.min(pos / compressRatio, Swift.max(0, completeBlocks - 1)))
            }
            let winInTail = (0 ..< W).map { a -> Bool in
                (pastLen + plan.depths[a]) >= rowTailStart
            }
            let winBlockSelected = take(blockMember, MLXArray(winBlocks), axis: 0)
            let winVisible = MLX.logicalAnd(
                MLXArray(winBool),
                MLX.logicalOr(MLXArray(winInTail), winBlockSelected)
            ).reshaped(1, 1, 1, W)
            rowMasks.append(concatenated([prefixTokenMask, winVisible], axis: 3))
        }
        return .mask(concatenated(rowMasks, axis: 2))
    }
}
