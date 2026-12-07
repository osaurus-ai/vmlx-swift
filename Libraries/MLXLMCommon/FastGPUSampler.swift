// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX

/// Parallel two-stage Metal GPU sampler for full-vocabulary temperature, top-p,
/// top-k, and min-p sampling.
///
/// Replaces full-vocabulary `argSort` + `takeAlong` + `cumsum` + `putAlong` +
/// `argPartition` chains in `TopPSampler` with fused two-stage Metal dispatches:
///
/// - **Small-top-K fast path (`1 <= topK <= 64`, `vocab <= 327_680`)**:
///   Stage 1 (`vmlx_sample_topk_s1`) computes each block's exact `max`,
///   `sum_exp`, and top-`K` `(score, id)` pairs (~22 KB total for V=200k, K=20
///   instead of 3.2 MB). Stage 2 (`vmlx_sample_topk_s2`) merges the block tops
///   across 128 sorted streams, computes the exact full-vocab normalizer `Z`,
///   applies `top_p` / `min_p`, and draws via Philox-4x32-10 Gumbel-max.
/// - **General filtered path (`top_p < 1`, `min_p > 0`, or `topK > 64`)**:
///   Stage A (`vmlx_sample_chunks`) partitions each row into 1024-element
///   chunks with in-register + shared-memory bitonic sort and prefix softmax
///   masses; Stage B (`vmlx_sample_reduce`) binary-searches exact `(score, id)`
///   suffix cutoffs, skips chunks below the combined floor, and draws
///   `argmax_v ((score - max) / T + G)`.
///
/// Unfiltered temperature sampling (`top_p == 1`, `top_k == 0`, `min_p == 0`)
/// returns `nil` so MLX's single-pass fused `categorical` reduction handles it
/// directly without intermediate buffers.
///
/// Because the random seed is passed as a 2-word `uint32` GPU buffer drawn from
/// `randomState.next()`, ordinary decode remains 100% lazy/asynchronous with zero
/// CPU-GPU synchronization.
enum FastGPUSampler {

    /// Opt-out switch for paired A/B verification (`VMLX_FAST_GPU_SAMPLER=0`).
    static let isEnabled: Bool = {
        let env = ProcessInfo.processInfo.environment["VMLX_FAST_GPU_SAMPLER"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return env != "0" && env != "false" && env != "off" && env != "no"
    }()

    private static let chunkSize = 1024
    private static let headerWords = 8
    private static let chunkWords = headerWords + 4 * chunkSize  // 4104 uint32 words
    private static let maxSupportedVocab = 1_048_576
    private static let maxFastTopK = 64
    private static let maxFastTopKBlocks = 128
    private static let maxFastTopKVocab = 327_680  // 128 blocks * 256 threads * 10 regs

    /// Sample one token per row from `logits` (`[..., vocab]`), returning shape
    /// `logits.shape.dropLast()` of dtype `.int32` (or `nil` to fall back to
    /// MLX ops on non-Metal / unsupported / unfiltered inputs).
    static func sample(
        logits: MLXArray,
        temperature: Float,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        seedWords: MLXArray,
        basePosition: UInt64 = 0
    ) -> MLXArray? {
        #if canImport(Metal)
        guard isEnabled,
            Device.defaultDevice() == .gpu,
            temperature > 0, temperature.isFinite,
            logits.ndim >= 1
        else { return nil }

        let dtype = logits.dtype
        guard dtype == .float32 || dtype == .float16 || dtype == .bfloat16 else {
            return nil
        }

        let vocab = logits.dim(-1)
        guard vocab > 0, vocab <= maxSupportedVocab else { return nil }

        let effectiveTopP = (topP > 0 && topP < 1) ? topP : 1.0
        let effectiveTopK: UInt32 = (topK > 0 && topK < vocab) ? UInt32(topK) : 0
        let effectiveMinP: Float = (minP > 0 && minP.isFinite) ? minP : 0.0

        // Unfiltered temperature sampling already has a single-pass fused Metal
        // reduction in MLX `categorical`; only intercept when a filter is active.
        guard effectiveTopP < 1.0 || effectiveTopK > 0 || effectiveMinP > 0.0 else {
            return nil
        }

        let outShape = Array(logits.shape.dropLast())
        let rows = outShape.reduce(1, *)
        guard rows > 0 else { return nil }

        let flatLogits = contiguous(logits.reshaped(rows, vocab))

        // Fast small-top-K path (K <= 64, V <= 327680): emits only K (val, id)
        // pairs per block (~22 KB total for V=200k, K=20 instead of 3.2 MB) and
        // performs a 128-way parallel merge + exact full-vocab Z top-p/min-p draw.
        if effectiveTopK > 0, Int(effectiveTopK) <= maxFastTopK, vocab <= maxFastTopKVocab {
            let nBlk = Swift.min(maxFastTopKBlocks, Swift.max(1, (vocab + 255) / 256))
            let k = Int(effectiveTopK)
            let paramsU = MLXArray([
                UInt32(vocab),
                UInt32(nBlk),
                effectiveTopK,
                UInt32(truncatingIfNeeded: basePosition),
                UInt32(truncatingIfNeeded: basePosition >> 32),
            ])
            let paramsF = MLXArray([
                Float(1.0 / temperature),
                effectiveTopP,
                effectiveMinP,
            ])
            let s1 = topKStage1Kernel(
                [flatLogits, paramsU, paramsF],
                template: [("T", dtype)],
                grid: (nBlk * 256, rows, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[rows, nBlk, 4], [rows, nBlk, k], [rows, nBlk, k]],
                outputDTypes: [.uint32, .float32, .uint32]
            )
            let drawn = topKStage2Kernel(
                [s1[0], s1[1], s1[2], seedWords, paramsU, paramsF],
                grid: (256, rows, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[rows]],
                outputDTypes: [.int32]
            )[0]
            return outShape.isEmpty ? drawn.reshaped() : drawn.reshaped(outShape)
        }

        // Fast sorting-free pivot Gumbel-max path for top_k == 0 (unbounded nucleus / min_p):
        // 1 Metal dispatch, zero chunk sorting, zero multi-MB scratch buffer.
        if effectiveTopK == 0 {
            return sampleUnified(
                logits: flatLogits,
                outShape: outShape,
                temperature: temperature,
                topP: effectiveTopP,
                topK: 0,
                minP: effectiveMinP,
                seedWords: seedWords,
                basePosition: basePosition,
                scaleBeforeFilter: true)
        }

        let chunks = (vocab + chunkSize - 1) / chunkSize
        let topPCut: Float = effectiveTopP < 1.0 ? max(0.0, 1.0 - effectiveTopP) : 0.0

        let paramsU = MLXArray([
            UInt32(vocab),
            UInt32(chunks),
            effectiveTopK,
            UInt32(truncatingIfNeeded: basePosition),
            UInt32(truncatingIfNeeded: basePosition >> 32),
        ])
        let paramsF = MLXArray([
            Float(1.0 / temperature),
            topPCut,
            effectiveMinP,
        ])

        let partials = stageAKernel(
            [flatLogits, seedWords, paramsU, paramsF],
            template: [("T", dtype)],
            grid: (chunks * chunkSize, rows, 1),
            threadGroup: (chunkSize, 1, 1),
            outputShapes: [[rows, chunks, chunkWords]],
            outputDTypes: [.uint32]
        )[0]

        let drawn = stageBKernel(
            [partials, paramsU, paramsF],
            grid: (chunkSize, rows, 1),
            threadGroup: (chunkSize, 1, 1),
            outputShapes: [[rows]],
            outputDTypes: [.int32]
        )[0]

        return outShape.isEmpty ? drawn.reshaped() : drawn.reshaped(outShape)
        #else
        return nil
        #endif
    }

    /// Convenience wrapper drawing a lazy 64-bit GPU seed from `randomState`.
    static func sample(
        logits: MLXArray,
        temperature: Float,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        randomState: MLXRandom.RandomState
    ) -> MLXArray? {
        #if canImport(Metal)
        guard isEnabled, Device.defaultDevice() == .gpu else { return nil }
        let seedWords = randomState.next()
        return sample(
            logits: logits,
            temperature: temperature,
            topP: topP,
            topK: topK,
            minP: minP,
            seedWords: seedWords,
            basePosition: 0)
        #else
        return nil
        #endif
    }

    #if canImport(Metal)
    private static let sharedHeader = """
        constant constexpr uint kSampleChunk = 1024;
        constant constexpr uint kSampleHeader = 8;
        constant constexpr uint kSampleChunkWords = kSampleHeader + 4 * kSampleChunk;

        // Monotonic order-preserving uint32 key for IEEE-754 float (-0 and +0 share a key).
        inline uint vmlx_sample_key(float f) {
          uint u = (f == 0.0f) ? 0u : as_type<uint>(f);
          return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }

        inline float vmlx_key_to_float(uint key) {
          uint u = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
          return as_type<float>(u);
        }

        inline bool vmlx_sample_better(float a, int ai, float b, int bi) {
          return ai >= 0 && (bi < 0 || a > b || (a == b && ai < bi));
        }

        inline uint4 vmlx_philox4x32(uint4 c, uint2 k) {
          for (int r = 0; r < 10; r++) {
            uint hi0 = metal::mulhi(0xD2511F53u, c.x), lo0 = 0xD2511F53u * c.x;
            uint hi1 = metal::mulhi(0xCD9E8D57u, c.z), lo1 = 0xCD9E8D57u * c.z;
            c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
            k += uint2(0x9E3779B9u, 0xBB67AE85u);
          }
          return c;
        }

        // Standard Gumbel -ln(-ln u) with full tail precision near u = 1.
        inline float vmlx_gumbel(uint2 seed, ulong position, uint token) {
          uint4 r = vmlx_philox4x32(
              uint4(token, uint(position), uint(position >> 32), 0u),
              seed);
          const float s32 = 2.3283064365386963e-10f;
          float e;
          if (r.x < 0x80000000u) {
            e = -metal::precise::log((float(r.x) + (float(r.y) + 0.5f) * s32) * s32);
          } else {
            float v = (float(~r.x) + (float(~r.y) + 0.5f) * s32) * s32;
            e = v > 0.0625f
                ? -metal::precise::log(1.0f - v)
                : v * (1.0f + v * (0.5f + v * (1.0f / 3.0f + v * (0.25f + v * (0.2f +
                      v * (1.0f / 6.0f + v * (1.0f / 7.0f)))))));
          }
          return -metal::precise::log(e);
        }

        struct VmlxSampleShared {
          float f[64];
          uint u[64];
          int i[64];
        };

        inline float vmlx_tg_sum(
            float v, threadgroup VmlxSampleShared& sh, ushort lane, ushort sg, thread uint& phase) {
          const uint bank = (phase++ & 1u) * 32u;
          v = metal::simd_sum(v);
          if (lane == 0) sh.f[bank + sg] = v;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          return metal::simd_sum(sh.f[bank + lane]);
        }

        inline uint vmlx_tg_sum_u(
            uint v, threadgroup VmlxSampleShared& sh, ushort lane, ushort sg, thread uint& phase) {
          const uint bank = (phase++ & 1u) * 32u;
          v = metal::simd_sum(v);
          if (lane == 0) sh.u[bank + sg] = v;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          return metal::simd_sum(sh.u[bank + lane]);
        }

        inline uint vmlx_tg_max_u(
            uint v, threadgroup VmlxSampleShared& sh, ushort lane, ushort sg, thread uint& phase) {
          const uint bank = (phase++ & 1u) * 32u;
          v = metal::simd_max(v);
          if (lane == 0) sh.u[bank + sg] = v;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          return metal::simd_max(sh.u[bank + lane]);
        }

        inline int vmlx_tg_argmax(
            float v, int id, threadgroup VmlxSampleShared& sh, ushort lane, ushort sg, thread uint& phase) {
          const uint bank = (phase++ & 1u) * 32u;
          for (ushort off = 16; off > 0; off >>= 1) {
            float ov = metal::simd_shuffle_down(v, off);
            int oi = metal::simd_shuffle_down(id, off);
            if (vmlx_sample_better(ov, oi, v, id)) {
              v = ov;
              id = oi;
            }
          }
          if (lane == 0) {
            sh.f[bank + sg] = v;
            sh.i[bank + sg] = id;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float bv = sh.f[bank + lane];
          int bi = sh.i[bank + lane];
          for (ushort off = 16; off > 0; off >>= 1) {
            float ov = metal::simd_shuffle_down(bv, off);
            int oi = metal::simd_shuffle_down(bi, off);
            if (vmlx_sample_better(ov, oi, bv, bi)) {
              bv = ov;
              bi = oi;
            }
          }
          return metal::simd_broadcast(bi, 0);
        }

        inline float vmlx_tg_max(
            float v, threadgroup VmlxSampleShared& sh, ushort lane, ushort sg, thread uint& phase) {
          const uint bank = (phase++ & 1u) * 32u;
          v = metal::simd_max(v);
          if (lane == 0) sh.f[bank + sg] = v;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          return metal::simd_max(sh.f[bank + lane]);
        }

        // First index in sorted 1024-entry chunk with (key, id) >= target.
        template <typename Ptr>
        inline uint vmlx_chunk_lower_bound(Ptr c, uint key, uint id) {
          uint lo = 0, hi = kSampleChunk;
          while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            uint mk = vmlx_sample_key(as_type<float>(c[kSampleHeader + 4 * mid]));
            uint mi = c[kSampleHeader + 4 * mid + 1];
            if (mk < key || (mk == key && mi < id)) {
              lo = mid + 1;
            } else {
              hi = mid;
            }
          }
          return lo;
        }

        template <typename Ptr>
        inline float vmlx_chunk_mass_below(
            Ptr c, uint key, uint id, float top, float inv_temp) {
          if (c[1] == 0 || c[0] != 0) return 0.0f;
          uint end = vmlx_chunk_lower_bound(c, key, id);
          if (end == 0) return 0.0f;
          float prefix = as_type<float>(c[kSampleHeader + 4 * (end - 1) + 2]);
          return prefix * metal::precise::exp((as_type<float>(c[2]) - top) * inv_temp);
        }

        template <typename Ptr>
        inline uint vmlx_chunk_count_ge(Ptr c, uint key, uint id) {
          if (c[1] == 0 || c[0] != 0) return 0u;
          uint start = vmlx_chunk_lower_bound(c, key, id);
          return kSampleChunk - start;
        }
        """

    private static let stageAKernel = MLXFast.metalKernel(
        name: "vmlx_sample_chunks",
        inputNames: ["logits", "seed_words", "params_u", "params_f"],
        outputNames: ["partials"],
        source: """
            threadgroup VmlxSampleShared sh;
            uint phase = 0;
            threadgroup float scores[kSampleChunk];
            threadgroup uint ids[kSampleChunk];

            const uint chunk = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;
            const ushort sg = ushort(simdgroup_index_in_threadgroup);
            const ushort lane = ushort(thread_index_in_simdgroup);
            const ushort tid = sg * 32u + lane;

            const uint vocab = params_u[0];
            const uint chunks = params_u[1];
            const uint top_k = params_u[2];
            const ulong base_pos = ulong(params_u[3]) | (ulong(params_u[4]) << 32);
            const float inv_temp = params_f[0];
            const float top_p_cut = params_f[1];
            const uint2 seed = uint2(seed_words[0], seed_words[1]);

            const uint lo = chunk * kSampleChunk;
            const uint len = lo < vocab ? metal::min(kSampleChunk, vocab - lo) : 0u;
            const auto x = logits + ulong(row) * ulong(vocab);

            bool bad = false;
            float score = -INFINITY;
            uint id = 0xFFFFFFFFu;
            if (tid < len) {
              float raw = float(x[lo + tid]);
              if (isnan(raw) || raw == INFINITY) {
                bad = true;
              } else {
                score = raw;
              }
              id = lo + tid;
            }

            uint finite = vmlx_tg_sum_u(uint(score != -INFINITY), sh, lane, sg, phase);
            bool any_bad = vmlx_tg_sum_u(uint(bad), sh, lane, sg, phase) != 0u;
            int best_id = vmlx_tg_argmax(
                score, score != -INFINITY ? int(id) : -1, sh, lane, sg, phase);
            float chunk_max = vmlx_tg_max(score, sh, lane, sg, phase);

            device uint* dst = partials + (ulong(row) * ulong(chunks) + ulong(chunk)) * ulong(kSampleChunkWords);
            if (tid == 0) {
              dst[0] = uint(any_bad);
              dst[1] = finite;
              dst[2] = as_type<uint>(chunk_max);
              dst[3] = uint(best_id);
              dst[4] = 0u;
              dst[5] = 0u;
              dst[6] = 0u;
              dst[7] = 0u;
            }
            if (finite == 0u || any_bad) {
              return;
            }

            const ulong position = base_pos + ulong(row);
            if (top_p_cut == 0.0f && top_k == 0u) {
              // Plain temperature / min-p needs no bitonic sort or prefix scan.
              const uint at = kSampleHeader + 4u * uint(tid);
              dst[at] = as_type<uint>(score);
              dst[at + 1] = id;
              dst[at + 2] = 0u;
              dst[at + 3] = as_type<uint>(
                  score != -INFINITY ? vmlx_gumbel(seed, position, id) : -INFINITY);
              return;
            }

            // Bitonic sort ascending by (score, id). Strides < 32 stay in SIMD registers.
            for (uint width = 2; width <= kSampleChunk; width <<= 1) {
              for (uint stride = width >> 1; stride != 0; stride >>= 1) {
                float other;
                uint other_id;
                if (stride < 32u) {
                  other = metal::simd_shuffle_xor(score, ushort(stride));
                  other_id = metal::simd_shuffle_xor(id, ushort(stride));
                } else {
                  scores[tid] = score;
                  ids[tid] = id;
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                  other = scores[tid ^ stride];
                  other_id = ids[tid ^ stride];
                  threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                bool lower = ((uint(tid) & width) == 0u) == ((uint(tid) & stride) == 0u);
                bool other_less = other < score || (other == score && other_id < id);
                bool other_more = other > score || (other == score && other_id > id);
                if (lower ? other_less : other_more) {
                  score = other;
                  id = other_id;
                }
              }
            }

            // Chunk-relative inclusive softmax prefix mass (rescaled to global max in Stage B).
            float weight = (score != -INFINITY)
                ? metal::precise::exp((score - chunk_max) * inv_temp)
                : 0.0f;
            float mass = metal::simd_prefix_inclusive_sum(weight);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 31u) sh.f[sg] = mass;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float before = metal::simd_prefix_exclusive_sum(sh.f[lane]);
            mass += metal::simd_broadcast(before, sg);

            const uint at = kSampleHeader + 4u * uint(tid);
            dst[at] = as_type<uint>(score);
            dst[at + 1] = id;
            dst[at + 2] = as_type<uint>(mass);
            dst[at + 3] = as_type<uint>(
                score != -INFINITY ? vmlx_gumbel(seed, position, id) : -INFINITY);
            if (tid == kSampleChunk - 1) {
              dst[4] = as_type<uint>(mass);
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)

    private static let stageBKernel = MLXFast.metalKernel(
        name: "vmlx_sample_reduce",
        inputNames: ["partials", "params_u", "params_f"],
        outputNames: ["tokens"],
        source: """
            threadgroup VmlxSampleShared sh;
            uint phase = 0;

            const uint row = threadgroup_position_in_grid.y;
            const ushort sg = ushort(simdgroup_index_in_threadgroup);
            const ushort lane = ushort(thread_index_in_simdgroup);
            const ushort tid = sg * 32u + lane;

            const uint vocab = params_u[0];
            const uint chunks = params_u[1];
            const uint top_k = params_u[2];
            const float inv_temp = params_f[0];
            const float top_p_cut = params_f[1];
            const float min_p = params_f[2];

            const auto row_base = partials + ulong(row) * ulong(chunks) * ulong(kSampleChunkWords);

            bool bad = false;
            uint finite = 0u;
            float best = -INFINITY;
            int best_id = -1;
            for (uint cidx = uint(tid); cidx < chunks; cidx += kSampleChunk) {
              const auto c = row_base + ulong(cidx) * ulong(kSampleChunkWords);
              bad = bad || (c[0] != 0u);
              finite += c[1];
              float sc = as_type<float>(c[2]);
              int id = int(c[3]);
              if (c[1] != 0u && vmlx_sample_better(sc, id, best, best_id)) {
                best = sc;
                best_id = id;
              }
            }
            bad = vmlx_tg_sum_u(uint(bad), sh, lane, sg, phase) != 0u;
            finite = vmlx_tg_sum_u(finite, sh, lane, sg, phase);
            int argmax_id = vmlx_tg_argmax(best, best_id, sh, lane, sg, phase);
            float top = vmlx_tg_max(best, sh, lane, sg, phase);

            int chosen = argmax_id >= 0 ? argmax_id : 0;
            if (!bad && finite > 0u) {
              const uint neg_inf_key = vmlx_sample_key(-INFINITY);
              uint eff_key = 0u;
              uint eff_id = 0u;
              bool has_suffix_cut = false;

              if (top_p_cut > 0.0f) {
                float total = 0.0f;
                for (uint cidx = uint(tid); cidx < chunks; cidx += kSampleChunk) {
                  const auto c = row_base + ulong(cidx) * ulong(kSampleChunkWords);
                  if (c[1] != 0u) {
                    total += as_type<float>(c[4]) *
                        metal::precise::exp((as_type<float>(c[2]) - top) * inv_temp);
                  }
                }
                total = vmlx_tg_sum(total, sh, lane, sg, phase);
                const float budget = top_p_cut * total;

                uint cut_key = 0u;
                for (int bit = 31; bit >= 0; bit--) {
                  uint probe = cut_key | (1u << uint(bit));
                  float mass = 0.0f;
                  for (uint cidx = uint(tid); cidx < chunks; cidx += kSampleChunk) {
                    mass += vmlx_chunk_mass_below(
                        row_base + ulong(cidx) * ulong(kSampleChunkWords),
                        probe, 0u, top, inv_temp);
                  }
                  if (vmlx_tg_sum(mass, sh, lane, sg, phase) <= budget) {
                    cut_key = probe;
                  }
                }
                uint lo = 0u, hi = vocab;
                while (lo < hi) {
                  uint probe = lo + (hi - lo + 1u) / 2u;
                  float mass = 0.0f;
                  for (uint cidx = uint(tid); cidx < chunks; cidx += kSampleChunk) {
                    mass += vmlx_chunk_mass_below(
                        row_base + ulong(cidx) * ulong(kSampleChunkWords),
                        cut_key, probe, top, inv_temp);
                  }
                  if (vmlx_tg_sum(mass, sh, lane, sg, phase) <= budget) {
                    lo = probe;
                  } else {
                    hi = probe - 1u;
                  }
                }
                eff_key = cut_key;
                eff_id = lo;
                has_suffix_cut = true;
              }

              if (top_k > 0u && top_k < finite) {
                // Largest (topk_key, topk_id) whose suffix has >= top_k tokens
                // (same ascending (score, id) order as top_p so the intersection
                // is always a non-empty suffix).
                uint tk_key = 0u;
                for (int bit = 31; bit >= 0; bit--) {
                  uint probe = tk_key | (1u << uint(bit));
                  if (probe <= neg_inf_key) {
                    tk_key = probe;
                    continue;
                  }
                  uint cnt = 0u;
                  for (uint cidx = uint(tid); cidx < chunks; cidx += kSampleChunk) {
                    cnt += vmlx_chunk_count_ge(
                        row_base + ulong(cidx) * ulong(kSampleChunkWords), probe, 0u);
                  }
                  if (vmlx_tg_sum_u(cnt, sh, lane, sg, phase) >= top_k) {
                    tk_key = probe;
                  }
                }
                uint lo = 0u, hi = vocab;
                while (lo < hi) {
                  uint probe = lo + (hi - lo + 1u) / 2u;
                  uint cnt = 0u;
                  for (uint cidx = uint(tid); cidx < chunks; cidx += kSampleChunk) {
                    cnt += vmlx_chunk_count_ge(
                        row_base + ulong(cidx) * ulong(kSampleChunkWords), tk_key, probe);
                  }
                  if (vmlx_tg_sum_u(cnt, sh, lane, sg, phase) >= top_k) {
                    lo = probe;
                  } else {
                    hi = probe - 1u;
                  }
                }
                if (!has_suffix_cut || tk_key > eff_key || (tk_key == eff_key && lo > eff_id)) {
                  eff_key = tk_key;
                  eff_id = lo;
                  has_suffix_cut = true;
                }
              }

              // Conservative lower bound on score to skip dead chunks in 1 header check.
              // Cap at `top` so every max-score chunk is still visited for retain-one fallback.
              float skip_floor = -INFINITY;
              if (has_suffix_cut) {
                skip_floor = vmlx_key_to_float(eff_key);
              }
              if (min_p > 0.0f) {
                float mp_floor = top + metal::precise::log(min_p) / inv_temp - 1e-3f;
                skip_floor = metal::max(skip_floor, mp_floor);
              }
              skip_floor = metal::min(skip_floor, top);

              float draw = -INFINITY;
              int draw_id = -1;
              uint last_max_id = 0u;
              for (uint cidx = 0u; cidx < chunks; cidx++) {
                const auto c = row_base + ulong(cidx) * ulong(kSampleChunkWords);
                if (c[1] == 0u) continue;
                if (as_type<float>(c[2]) < skip_floor) continue;
                const uint at = kSampleHeader + 4u * uint(tid);
                float score = as_type<float>(c[at]);
                uint id = c[at + 1];
                if (score == -INFINITY || id >= vocab) continue;
                if (score == top) {
                  last_max_id = metal::max(last_max_id, id);
                }
                bool live = true;
                if (has_suffix_cut) {
                  uint key = vmlx_sample_key(score);
                  live = (key > eff_key || (key == eff_key && id >= eff_id));
                }
                float lw = (score - top) * inv_temp;
                if (live && min_p > 0.0f) {
                  live = metal::precise::exp(lw) >= min_p;
                }
                if (live) {
                  float candidate = lw + as_type<float>(c[at + 3]);
                  if (vmlx_sample_better(candidate, int(id), draw, draw_id)) {
                    draw = candidate;
                    draw_id = int(id);
                  }
                }
              }
              int winner = vmlx_tg_argmax(draw, draw_id, sh, lane, sg, phase);
              if (winner >= 0) {
                chosen = winner;
              } else {
                uint retain_id = vmlx_tg_max_u(last_max_id, sh, lane, sg, phase);
                chosen = int(retain_id);
              }
            }

            if (tid == 0u) {
              tokens[row] = chosen;
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)

    private static let topKStage1Kernel = MLXFast.metalKernel(
        name: "vmlx_sample_topk_s1",
        inputNames: ["logits", "params_u", "params_f"],
        outputNames: ["blk_meta", "blk_vals", "blk_idxs"],
        source: """
            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = tid >> 5;
            const uint lane = tid & 31u;
            const uint blk = threadgroup_position_in_grid.x;
            const uint row = threadgroup_position_in_grid.y;

            const uint vocab = params_u[0];
            const uint n_blk = params_u[1];
            const uint top_k = params_u[2];
            const float inv_temp = params_f[0];

            const uint chunk = (vocab + n_blk - 1u) / n_blk;
            const uint base = blk * chunk;
            const uint end = metal::min(base + chunk, vocab);

            constexpr uint MAX_E = 10u;
            float vals[MAX_E];
            uint idxs[MAX_E];
            uint count = 0u;
            bool bad = false;
            uint t_fin = 0u;
            float t_max = -INFINITY;

            const auto x = logits + ulong(row) * ulong(vocab);
            for (uint j = base + tid; j < end && count < MAX_E; j += 256u) {
              float raw = float(x[j]);
              if (isnan(raw) || raw == INFINITY) {
                bad = true;
                vals[count] = -INFINITY;
                idxs[count] = 0xFFFFFFFFu;
              } else {
                vals[count] = raw;
                idxs[count] = j;
                if (raw != -INFINITY) {
                  t_fin++;
                  t_max = metal::max(t_max, raw);
                }
              }
              count++;
            }
            for (uint c = count; c < MAX_E; ++c) {
              vals[c] = -INFINITY;
              idxs[c] = 0xFFFFFFFFu;
            }

            threadgroup uint sg_bad[8];
            threadgroup uint sg_fin[8];
            threadgroup float sg_max[8];
            threadgroup float sg_sum[8];
            threadgroup float sg_v[8];
            threadgroup uint sg_i[8];
            threadgroup uint win_idx_sh;

            uint sb = metal::simd_sum(uint(bad));
            uint sf = metal::simd_sum(t_fin);
            float smax = metal::simd_max(t_max);
            if (lane == 0u) {
              sg_bad[sg] = sb;
              sg_fin[sg] = sf;
              sg_max[sg] = smax;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint any_bad = metal::simd_sum(lane < 8u ? sg_bad[lane] : 0u);
            uint finite = metal::simd_sum(lane < 8u ? sg_fin[lane] : 0u);
            float chunk_max = metal::simd_max(lane < 8u ? sg_max[lane] : -INFINITY);

            float t_sum = 0.0f;
            if (finite > 0u && any_bad == 0u) {
              for (uint c = 0u; c < count; ++c) {
                if (vals[c] != -INFINITY) {
                  t_sum += metal::precise::exp((vals[c] - chunk_max) * inv_temp);
                }
              }
            }
            float ssum = metal::simd_sum(t_sum);
            if (lane == 0u) sg_sum[sg] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float chunk_sum = metal::simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);

            const ulong meta_off = (ulong(row) * ulong(n_blk) + ulong(blk)) * 4u;
            if (tid == 0u) {
              blk_meta[meta_off + 0u] = uint(any_bad != 0u);
              blk_meta[meta_off + 1u] = finite;
              blk_meta[meta_off + 2u] = as_type<uint>(chunk_max);
              blk_meta[meta_off + 3u] = as_type<uint>(chunk_sum);
            }

            const ulong out_off = (ulong(row) * ulong(n_blk) + ulong(blk)) * ulong(top_k);
            if (finite == 0u || any_bad != 0u) {
              if (tid < top_k) {
                blk_vals[out_off + tid] = -INFINITY;
                blk_idxs[out_off + tid] = 0xFFFFFFFFu;
              }
              return;
            }

            for (uint k = 0u; k < top_k; ++k) {
              float bv = vals[0];
              uint bi = idxs[0];
              uint bc = 0u;
              #pragma clang loop unroll(full)
              for (uint c = 1u; c < MAX_E; ++c) {
                if (vals[c] > bv || (vals[c] == bv && idxs[c] < bi)) {
                  bv = vals[c];
                  bi = idxs[c];
                  bc = c;
                }
              }
              float sm = metal::simd_max(bv);
              uint si = metal::simd_min((bv == sm) ? bi : 0xFFFFFFFFu);
              if (lane == 0u) {
                sg_v[sg] = sm;
                sg_i[sg] = si;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (tid == 0u) {
                float gv = sg_v[0];
                uint gi = sg_i[0];
                for (uint s = 1u; s < 8u; ++s) {
                  if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                  }
                }
                win_idx_sh = gi;
                blk_vals[out_off + k] = gv;
                blk_idxs[out_off + k] = gi;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (bi == win_idx_sh && bi != 0xFFFFFFFFu) {
                vals[bc] = -INFINITY;
                idxs[bc] = 0xFFFFFFFFu;
              }
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)

    private static let topKStage2Kernel = MLXFast.metalKernel(
        name: "vmlx_sample_topk_s2",
        inputNames: ["blk_meta", "blk_vals", "blk_idxs", "seed_words", "params_u", "params_f"],
        outputNames: ["tokens"],
        source: """
            const uint tid = thread_position_in_threadgroup.x;
            const uint sg = tid >> 5;
            const uint lane = tid & 31u;
            const uint row = threadgroup_position_in_grid.y;

            const uint vocab = params_u[0];
            const uint n_blk = params_u[1];
            const uint top_k = params_u[2];
            const ulong base_pos = ulong(params_u[3]) | (ulong(params_u[4]) << 32);
            const float inv_temp = params_f[0];
            const float top_p = params_f[1];
            const float min_p = params_f[2];

            uint bad_b = 0u;
            uint fin_b = 0u;
            float cmax_b = -INFINITY;
            float csum_b = 0.0f;
            if (tid < n_blk) {
              const ulong mo = (ulong(row) * ulong(n_blk) + ulong(tid)) * 4u;
              bad_b = blk_meta[mo + 0u];
              fin_b = blk_meta[mo + 1u];
              cmax_b = as_type<float>(blk_meta[mo + 2u]);
              csum_b = as_type<float>(blk_meta[mo + 3u]);
            }

            threadgroup uint sg_bad[8];
            threadgroup uint sg_fin[8];
            threadgroup float sg_max[8];
            threadgroup float sg_sum[8];
            threadgroup float sg_v[8];
            threadgroup uint sg_i[8];
            threadgroup float top_v[64];
            threadgroup uint top_i[64];
            threadgroup uint win_idx_sh;

            uint sb = metal::simd_sum(bad_b);
            uint sf = metal::simd_sum(fin_b);
            float smax = metal::simd_max(cmax_b);
            if (lane == 0u) {
              sg_bad[sg] = sb;
              sg_fin[sg] = sf;
              sg_max[sg] = smax;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint any_bad = metal::simd_sum(lane < 8u ? sg_bad[lane] : 0u);
            uint finite = metal::simd_sum(lane < 8u ? sg_fin[lane] : 0u);
            float top = metal::simd_max(lane < 8u ? sg_max[lane] : -INFINITY);

            float scaled_sum = (tid < n_blk && fin_b > 0u && any_bad == 0u)
                ? (csum_b * metal::precise::exp((cmax_b - top) * inv_temp))
                : 0.0f;
            float ssum = metal::simd_sum(scaled_sum);
            if (lane == 0u) sg_sum[sg] = ssum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float Z = metal::simd_sum(lane < 8u ? sg_sum[lane] : 0.0f);

            if (any_bad != 0u || finite == 0u) {
              if (tid == 0u) tokens[row] = 0;
              return;
            }

            const ulong blk_off = (ulong(row) * ulong(n_blk) + ulong(tid)) * ulong(top_k);
            uint ptr = 0u;
            float cur_v = -INFINITY;
            uint cur_i = 0xFFFFFFFFu;
            if (tid < n_blk && fin_b > 0u) {
              cur_v = blk_vals[blk_off];
              cur_i = blk_idxs[blk_off];
            }

            for (uint k = 0u; k < top_k; ++k) {
              float sm = metal::simd_max(cur_v);
              uint si = metal::simd_min((cur_v == sm) ? cur_i : 0xFFFFFFFFu);
              if (lane == 0u) {
                sg_v[sg] = sm;
                sg_i[sg] = si;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (tid == 0u) {
                float gv = sg_v[0];
                uint gi = sg_i[0];
                for (uint s = 1u; s < 8u; ++s) {
                  if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                  }
                }
                top_v[k] = gv;
                top_i[k] = gi;
                win_idx_sh = gi;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (cur_i == win_idx_sh && cur_i != 0xFFFFFFFFu) {
                ptr++;
                if (ptr < top_k) {
                  cur_v = blk_vals[blk_off + ptr];
                  cur_i = blk_idxs[blk_off + ptr];
                } else {
                  cur_v = -INFINITY;
                  cur_i = 0xFFFFFFFFu;
                }
              }
            }

            if (tid == 0u) {
              const uint2 seed = uint2(seed_words[0], seed_words[1]);
              const ulong position = base_pos + ulong(row);
              const float inv_z = (Z > 0.0f) ? (1.0f / Z) : 0.0f;
              float cum_p = 0.0f;
              float best_draw = -INFINITY;
              int best_id = -1;
              for (uint k = 0u; k < top_k; ++k) {
                float v = top_v[k];
                uint id = top_i[k];
                if (v == -INFINITY || id >= vocab) break;
                float lw = (v - top) * inv_temp;
                float e = metal::precise::exp(lw);
                bool keep_p = (top_p <= 0.0f || top_p >= 1.0f) ? true : (cum_p < top_p);
                bool keep_m = (min_p <= 0.0f) ? true : (e >= min_p);
                cum_p += e * inv_z;
                if (keep_p && keep_m) {
                  float cand = lw + vmlx_gumbel(seed, position, id);
                  if (vmlx_sample_better(cand, int(id), best_draw, best_id)) {
                    best_draw = cand;
                    best_id = int(id);
                  }
                }
              }
              int fallback = (top_i[0] < vocab) ? int(top_i[0]) : 0;
              tokens[row] = (best_id >= 0) ? best_id : fallback;
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)

    /// Single-kernel sorting-free pivot Gumbel-max rejection sampler.
    /// Handles arbitrary `topK` (including `topK == 0`), `topP`, and `minP` in one
    /// 1024-thread Metal dispatch per row with zero vocab sorting and zero scratch.
    static func sampleUnified(
        logits: MLXArray,
        outShape: [Int]? = nil,
        temperature: Float,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        seedWords: MLXArray,
        basePosition: UInt64 = 0,
        scaleBeforeFilter: Bool = true
    ) -> MLXArray? {
        guard isEnabled,
            Device.defaultDevice() == .gpu,
            temperature > 0, temperature.isFinite,
            logits.ndim >= 1
        else { return nil }
        let dtype = logits.dtype
        guard dtype == .float32 || dtype == .float16 || dtype == .bfloat16 else {
            return nil
        }
        let vocab = logits.dim(-1)
        guard vocab > 0 else { return nil }
        let shapeOut = outShape ?? Array(logits.shape.dropLast())
        let rows = shapeOut.reduce(1, *)
        guard rows > 0 else { return nil }

        let flatLogits = contiguous(logits.reshaped(rows, vocab))
        let effK: UInt32 = (topK > 0 && topK < vocab) ? UInt32(topK) : 0
        let effP: Float = (topP > 0 && topP < 1) ? topP : 1.0
        let effM: Float = (minP > 0 && minP < 1 && minP.isFinite) ? minP : 0.0
        let logMinP: Float = effM > 0 ? log(effM) : -Float.infinity

        let paramsU = MLXArray([
            UInt32(vocab),
            effK,
            UInt32(truncatingIfNeeded: basePosition),
            UInt32(truncatingIfNeeded: basePosition >> 32),
            scaleBeforeFilter ? UInt32(1) : UInt32(0),
        ])
        let paramsF = MLXArray([
            Float(1.0 / temperature),
            effP,
            logMinP,
        ])
        let drawn = unifiedPivotKernel(
            [flatLogits, seedWords, paramsU, paramsF],
            template: [("T", dtype)],
            grid: (1024, rows, 1),
            threadGroup: (1024, 1, 1),
            outputShapes: [[rows]],
            outputDTypes: [.int32]
        )[0]
        return shapeOut.isEmpty ? drawn.reshaped() : drawn.reshaped(shapeOut)
    }

    private static let unifiedPivotKernel = MLXFast.metalKernel(
        name: "vmlx_sample_unified_pivot",
        inputNames: ["logits", "seed_words", "params_u", "params_f"],
        outputNames: ["tokens"],
        source: """
            constexpr uint TG = 1024u;
            constexpr uint NSIMDS = 32u;
            constexpr uint MAX_ITERS = 64u;

            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup;
            const uint sgi = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;

            const uint vocab = params_u[0];
            const uint top_k = params_u[1];
            const ulong base_pos = ulong(params_u[2]) | (ulong(params_u[3]) << 32);
            const bool scale_before = (params_u[4] != 0u);
            const float inv_temp = params_f[0];
            const float top_p = params_f[1];
            const float log_min_p = params_f[2];
            const bool has_k = (top_k > 0u && top_k < vocab);
            const bool has_p = (top_p > 0.0f && top_p < 1.0f);
            const bool has_m = metal::isfinite(log_min_p);

            const uint2 seed = uint2(seed_words[0], seed_words[1]);
            const ulong position = base_pos + ulong(row);
            const size_t row_base = size_t(row) * size_t(vocab);

            threadgroup float s_f[NSIMDS];
            threadgroup uint  s_u[NSIMDS];

            float t_max = -INFINITY;
            float t_norm = 0.0f;
            float t_gval = -INFINITY;
            int   t_gidx = 0;

            for (uint idx = tid; idx < vocab; idx += TG) {
              float v = float(logits[row_base + idx]);
              if (metal::isnan(v)) v = -INFINITY;
              float fv = (scale_before && v != -INFINITY) ? (v * inv_temp) : v;
              if (has_p && fv != -INFINITY) {
                float nm = metal::max(t_max, fv);
                t_norm = t_norm * metal::exp(t_max - nm) + metal::exp(fv - nm);
                t_max = nm;
              } else if (has_m) {
                t_max = metal::max(t_max, fv);
              }
              float sv = scale_before ? fv : ((v == -INFINITY) ? -INFINITY : (v * inv_temp));
              float gv = (sv == -INFINITY) ? -INFINITY : (sv + vmlx_gumbel(seed, position, idx));
              if (vmlx_sample_better(gv, int(idx), t_gval, t_gidx)) {
                t_gval = gv;
                t_gidx = int(idx);
              }
            }

            float g_max = -INFINITY;
            if (has_p || has_m) {
              float sm = simd_max(t_max);
              if (lane == 0u) s_f[sgi] = sm;
              threadgroup_barrier(mem_flags::mem_threadgroup);
              float bm = (tid < NSIMDS) ? s_f[tid] : -INFINITY;
              if (sgi == 0u) {
                float gm = simd_max(bm);
                if (lane == 0u) s_f[0] = gm;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              g_max = s_f[0];
            }

            float g_norm = 1.0f;
            if (has_p) {
              float tn = (t_norm != 0.0f) ? (t_norm * metal::exp(t_max - g_max)) : 0.0f;
              float ss = simd_sum(tn);
              if (lane == 0u) s_f[sgi] = ss;
              threadgroup_barrier(mem_flags::mem_threadgroup);
              float bs = (tid < NSIMDS) ? s_f[tid] : 0.0f;
              if (sgi == 0u) {
                float gs = simd_sum(bs);
                if (lane == 0u) s_f[0] = gs;
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              g_norm = metal::max(s_f[0], 1e-30f);
            }

            {
              float vb = t_gval;
              int   ib = t_gidx;
              for (ushort off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(vb, off);
                int   oi = simd_shuffle_down(ib, off);
                if (vmlx_sample_better(ov, oi, vb, ib)) { vb = ov; ib = oi; }
              }
              if (lane == 0u) { s_f[sgi] = vb; s_u[sgi] = uint(ib); }
              threadgroup_barrier(mem_flags::mem_threadgroup);
              if (sgi == 0u) {
                float bv = (lane < NSIMDS) ? s_f[lane] : -INFINITY;
                int   bi = (lane < NSIMDS) ? int(s_u[lane]) : 0;
                for (ushort off = 16u; off > 0u; off >>= 1u) {
                  float ov = simd_shuffle_down(bv, off);
                  int   oi = simd_shuffle_down(bi, off);
                  if (vmlx_sample_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) { s_f[0] = bv; s_u[0] = uint(bi); }
              }
              threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            int cand_idx = int(s_u[0]);

            if (!has_k && !has_p && !has_m) {
              if (tid == 0u) tokens[row] = cand_idx;
              return;
            }

            for (uint iter = 0u; iter < MAX_ITERS; ++iter) {
              float craw = float(logits[row_base + uint(cand_idx)]);
              if (metal::isnan(craw)) craw = -INFINITY;
              float cand_v = (scale_before && craw != -INFINITY) ? (craw * inv_temp) : craw;

              uint  t_cnt = 0u;
              float t_mass = 0.0f;
              float n_gval = -INFINITY;
              int   n_gidx = cand_idx;

              for (uint idx = tid; idx < vocab; idx += TG) {
                float v = float(logits[row_base + idx]);
                if (metal::isnan(v)) v = -INFINITY;
                float fv = (scale_before && v != -INFINITY) ? (v * inv_temp) : v;
                if (vmlx_sample_better(fv, int(idx), cand_v, cand_idx)) {
                  if (has_k) t_cnt += 1u;
                  if (has_p && fv != -INFINITY) {
                    t_mass += metal::exp(fv - g_max) / g_norm;
                  }
                  float sv = scale_before ? fv : ((v == -INFINITY) ? -INFINITY : (v * inv_temp));
                  float gv = (sv == -INFINITY) ? -INFINITY : (sv + vmlx_gumbel(seed, position, idx));
                  if (vmlx_sample_better(gv, int(idx), n_gval, n_gidx)) {
                    n_gval = gv;
                    n_gidx = int(idx);
                  }
                }
              }

              uint g_cnt = 0u;
              if (has_k) {
                uint sc = simd_sum(t_cnt);
                if (lane == 0u) s_u[sgi] = sc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint bc = (tid < NSIMDS) ? s_u[tid] : 0u;
                if (sgi == 0u) {
                  uint gc = simd_sum(bc);
                  if (lane == 0u) s_u[0] = gc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                g_cnt = s_u[0];
              }

              float g_mass = 0.0f;
              if (has_p) {
                float sm = simd_sum(t_mass);
                if (lane == 0u) s_f[sgi] = sm;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float bm = (tid < NSIMDS) ? s_f[tid] : 0.0f;
                if (sgi == 0u) {
                  float gm = simd_sum(bm);
                  if (lane == 0u) s_f[0] = gm;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                g_mass = s_f[0];
              }

              bool passed = true;
              if (has_k && g_cnt >= top_k) passed = false;
              if (has_p && g_mass >= top_p) passed = false;
              if (has_m && cand_v < g_max + log_min_p) passed = false;

              if (passed || iter == MAX_ITERS - 1u) {
                if (tid == 0u) tokens[row] = cand_idx;
                return;
              }

              {
                float vb = n_gval;
                int   ib = n_gidx;
                for (ushort off = 16u; off > 0u; off >>= 1u) {
                  float ov = simd_shuffle_down(vb, off);
                  int   oi = simd_shuffle_down(ib, off);
                  if (vmlx_sample_better(ov, oi, vb, ib)) { vb = ov; ib = oi; }
                }
                if (lane == 0u) { s_f[sgi] = vb; s_u[sgi] = uint(ib); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sgi == 0u) {
                  float bv = (lane < NSIMDS) ? s_f[lane] : -INFINITY;
                  int   bi = (lane < NSIMDS) ? int(s_u[lane]) : cand_idx;
                  for (ushort off = 16u; off > 0u; off >>= 1u) {
                    float ov = simd_shuffle_down(bv, off);
                    int   oi = simd_shuffle_down(bi, off);
                    if (vmlx_sample_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
                  }
                  if (lane == 0u) { s_f[0] = bv; s_u[0] = uint(bi); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
              }
              cand_idx = int(s_u[0]);
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)
    #endif
}
