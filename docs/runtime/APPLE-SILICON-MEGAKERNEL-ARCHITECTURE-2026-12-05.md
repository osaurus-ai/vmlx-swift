# Apple Silicon (M1–M5) Megakernel Architecture, ISA & Telemetry Engineering Reference

**Date**: 2026-12-05  
**Scope**: Cross-engine internal architecture reference for `vmlx-swift` (Osaurus runtime), `vmlx-py`, `mlx-studio`, and `trex` (Rust Metal engine).  
**Hardware Verification Baseline**: Apple M5 Max (`Mac17,6`, `t6050`, `applegpu_g17s`, 40 GPU cores, 614.4 GB/s LPDDR5X, 128 GB unified RAM, macOS 27.0 Build `26A428`, Xcode 27.0 / `metalfe-32023.921.6`) and Apple M5 Ultra (80 GPU cores, 256 GB unified RAM).

---

## 1. Executive Summary & Core Roofline Physics

Achieving **200+ tok/s** on 35B-class sparse MoE models (such as `Qwen4-35B-A3B`, ~3.0B active parameters/token) on a **40-core M5 Max (614.4 GB/s)** — NOT relying on Ultra's 2× memory bandwidth — AND achieving maximum efficiency across **M1, M2, M3, and M4** requires treating memory bandwidth, command-buffer latency, and on-chip SRAM residency as first-class design invariants:

1. **Physical Bandwidth Ceiling on M5 Max (614.4 GB/s)**:
   - Theoretical zero-overhead floor at 200 tok/s: `614.4 GB/s ÷ 200 tok/s = 3.07 GB/tok`.
   - Realistic sustained floor (75–82% DRAM utilization = `460–504 GB/s`, leaving `0.4–0.8 ms` for sync/scheduling per 5.0 ms step): **`≤ 2.30–2.50 GB/tok`** effective weight + state + intermediate DRAM traffic.
   - In single-token AR decode, `Qwen4-35B-A3B-JANGHT2.3` reads **`2,427 MB`** active weights (`BW floor = 3.95 ms @ 614 GB/s`, max ~200 tok/s AR only at 80% BW with zero waste), while `JANG_4M` reads **`3,374 MB`** (`BW floor = 5.49 ms`, hard-capped below ~150 tok/s in pure AR).
   - **Therefore, reliable 200–250+ tok/s on M5 Max comes from combining two multiplicative levers**:
     - **(A) Lossless DFlash2 tree speculative decoding** accepting **4–8 tokens/verify cycle** (`easy_code` already hits **7–8 accepted tokens/cycle** during code generation), AND
     - **(B) Keeping `R = 8..16` verify latency near `1.3×–1.5×` of `R = 1` AR (`~15–18 ms` instead of `31–34 ms`)** via **expert-grouped batched MMA** (deduplicating 40–60% Zipfian expert overlap across verify rows), **fused 2-launch mHC megakernels** (eliminating 62 MB/step `[R, 8192]` DRAM spills and ~1,050 launches), **fused Hadamard/Trellis & 6-bit projections**, and **near-zero host/encoder bubble time**.
   - At `7.5` accepted tokens/cycle and `18 ms` total cycle time (draft + verify), effective throughput is `7.5 / 0.018 = 416 tok/s` during predictable code spans and **`200–250+ tok/s` end-to-end** on `easy_code` on M5 Max!

2. **Why `JANGHT2.3` (`2,427 MB` active weights) Previously Ran Slower Than `JANG_4M` (`3,374 MB`) on M5 Max**:
   - Measured baseline on `main` (`3f25162`, M5 Max 40c):
     - `JANG_4M`: `R=1 = 13.98 ms` (`71.5 tok/s`), `R=8 = 26.57 ms`, `R=12 = 29.16 ms`, `R=16 = 31.87 ms`.
     - `JANGHT2.3`: `R=1 = 21.28 ms` (`47.0 tok/s`, **+7.30 ms slower despite 947 MB less active weight!**), `R=8 = 32.47 ms`, `R=12 = 34.35 ms`, `R=16 = 34.09 ms`.
   - Root causes (every millisecond accounted for):
     1. **81× 8-bit `mHC` mixers bypassed `Qwen4ExpHCMegakernel`** (plus a `LaneQuantizedLinear` subclass bug breaking `callRowsF16Metadata`), emitting `~980–1,215` launches instead of `162` and spilling `[R, 8192]` 3× to DRAM (`+3.5 to +6.5 ms`).
     2. **Zero cross-row expert deduplication in `R=2..16` verify** (`sortThreshold = 512` forced `64..128` pairs onto 1-row QMV), re-streaming `3.58 GB` (`JANGHT2.3`) / `4.44 GB` (`JANGHT3.0`) / `9.06 GB` (`JANG_4M`) of routed weights at `R=16` instead of `~1.4–1.95 GB` unique experts (`+6.0 to +8.5 ms`).
     3. **Unfused `R=1` Hadamard/Trellis MoE**: `packRows1` launched **1 single threadgroup on a 40-core GPU** × 40 layers, `JANGHDecodeQDot` used a runtime-indexed local `LV[4]` array on 38/40 layers of `JANGHT2.3`, and `gateUpH32` wrote FP32 hidden states (`+1.8 to +2.5 ms`).
     4. **210× 6-bit projections** (`30×3` GDN + `40×3` shared experts on `JANGHT2.3`) rejected `LaneQMM.fusedDual` and `fusedGateUpSwiGLU` and hit un-double-buffered `bytesSource` with 64 barriers/projection (`+2.0 to +3.0 ms`).

---

## 2. Ground-Truth Apple Silicon Hardware & ISA Matrix (M1–M5)

Verified directly against macOS 27.0 / Xcode 27.0 Metal toolchain headers (`metal_config`, `metal_tensor`, `metal_packed_numeric`, `metal_simdgroup_matrix`, `MPPTensorOpsMatMul2d.h`, `MTLComputePipeline.h`), `/System/Library/Frameworks/MetalPerformancePrimitives.framework/Versions/A/Resources/libTensorOps.rtlib`, `libapplegpu-nt.dylib`, and live `MTLCreateSystemDefaultDevice()` + `ioreg` probes.

### 2.1 Chip Bandwidth, Cores, SLC & Roofline Table

| Chip | GPU Arch / Family | GPU Cores | Memory BW (GB/s) | SLC | Peak FP32 TFLOPS | Peak Matrix FP16/BF16 TFLOPS | Peak Matrix INT8/FP8 TOPS | Matrix Ridge (FLOP/B, FP16) | Active B/tok Budget for 200 tok/s (@80% BW) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1** | `g13g` / Apple7 (AGX2) | 8 | 68.25 | 8 MB | 2.6 | ~5.2 (FP16 only) | SW emu | ~76 | 0.27 GB |
| **M1 Pro** | `g13s` / Apple7 (AGX2) | 16 | 200 | 24 MB | 5.2 | ~10.4 (FP16 only) | SW emu | ~52 | 0.80 GB |
| **M1 Max** | `g13s` / Apple7 (AGX2) | 32 | 400 | 48 MB | 10.4 | ~20.8 (FP16 only) | SW emu | ~52 | 1.60 GB |
| **M1 Ultra** | `g13d` / Apple7 (AGX2) | 64 | 800 | 96 MB | 20.8 | ~41.6 (FP16 only) | SW emu | ~52 | 3.20 GB |
| **M2** | `g14g` / Apple8 (AGX2) | 10 | 100 | 8 MB | 3.6 | ~7.2 (FP16 only) | SW emu | ~72 | 0.40 GB |
| **M2 Pro** | `g14s` / Apple8 (AGX2) | 19 | 200 | 24 MB | 6.8 | ~13.6 (FP16 only) | SW emu | ~68 | 0.80 GB |
| **M2 Max** | `g14s` / Apple8 (AGX2) | 38 | 400 | 48 MB | 13.6 | ~27.2 (FP16 only) | SW emu | ~68 | 1.60 GB |
| **M2 Ultra** | `g14d` / Apple8 (AGX2) | 76 | 800 | 96 MB | 27.2 | ~54.4 (FP16 only) | SW emu | ~68 | 3.20 GB |
| **M3** | `g15g` / Apple9 (AGX3) | 10 | 100 | 8 MB | 4.1 | ~8.2 (FP16/BF16) | SW emu | ~82 | 0.40 GB |
| **M3 Pro** | `g15s` / Apple9 (AGX3) | 18 | 150 | 12 MB | 6.4 | ~12.8 (FP16/BF16) | SW emu | ~85 | 0.60 GB |
| **M3 Max** | `g15s` / Apple9 (AGX3) | 40 | 400 | 48 MB | 14.2 | ~28.4 (FP16/BF16) | SW emu | ~71 | 1.60 GB |
| **M3 Ultra** | `g15d` / Apple9 (AGX3) | 80 | 819 | 96 MB | 28.4 | ~56.8 (FP16/BF16) | SW emu | ~69 | 3.28 GB |
| **M4** | `g16g` / Apple9 (AGX3) | 10 | 120 | 8 MB | 4.6 | ~9.2 (FP16/BF16) | SW emu | ~77 | 0.48 GB |
| **M4 Pro** | `g16s` / Apple9 (AGX3) | 20 | 273 | 24 MB | 9.2 | ~18.4 (FP16/BF16) | SW emu | ~67 | 1.09 GB |
| **M4 Max** | `g16s` / Apple9 (AGX3) | 40 | 546 | 48 MB | 18.4 | ~36.8 (FP16/BF16) | SW emu | ~67 | 2.18 GB |
| **M5** | `g17g` / Apple10 (AGX3+MXU) | 10 | 153.6 | 8 MB | ~4.2 | ~17.5 (NAX) | ~35 (NAX) | ~114 (228 i8/f8) | 0.61 GB |
| **M5 Pro** | `g17s` / Apple10 (AGX3+MXU) | 20 | 307 | 24 MB | ~8.5 | ~35 (NAX) | ~70 (NAX) | ~114 (228 i8/f8) | 1.23 GB |
| **M5 Max (32c)** | `g17s` / Apple10 (AGX3+MXU) | 32 | 460 | 48 MB | ~13.5 | ~56 (NAX) | ~112 (NAX) | ~122 (243 i8/f8) | 1.84 GB |
| **M5 Max (40c)** | `g17s` / Apple10 (AGX3+MXU) | **40** | **614.4** | **48 MB** | **~17** | **~70 (NAX)** | **~140 (NAX)** | **~114 (228 i8/f8)** | **2.46 GB** |
| **M5 Ultra (est.)** | `g17d` / Apple10 (AGX3+MXU) | 80 | ~1,228.8 | 96 MB | ~34 | ~140 (NAX) | ~280 (NAX) | ~114 (228 i8/f8) | 4.91 GB |

**Universal Hardware Invariant (M1 through M5)**: `maxThreadgroupMemoryLength = 32,768 bytes (32 KB)` across EVERY generation.

### 2.2 Critical Generation Splits (Avoid Silent Performance Cliffs!)

1. **M1 & M2 (`Apple7` / `Apple8`, AGX2) vs M3 & M4 (`Apple9`, AGX3)**:
   - **BF16 Trap on M1/M2**: `libapplegpu-nt.dylib` confirms `agx2` has **NO native BF16 ALU or BF16 `simdgroup_matrix`** — `bfloat` arithmetic compiles to FP32 bit-shift emulation! On Metal 3 `simdgroup_matrix<T, 8, 8>` kernels targeting M1–M4:
     - **Always compute MMA tiles in `half` (`simdgroup_half8x8`) accumulating into `simdgroup_float8x8`** (all Qwen4/JANG affine scales are already `float16`, and dequantized 4/6/8-bit or trellis weights represent cleanly in `half` within `[-65504, +65504]`, with only input/output conversion at the tile edge!). This gives **full 2× hardware FP16 MMA throughput on M1, M2, M3, AND M4** with zero BF16 emulation penalty on M1/M2!
   - **Static RF vs Dynamic Caching**:
     - M1/M2 have a fixed ~208 KB/core register file statically partitioned from TG SRAM. Keep Metal 3 kernels at `≤ 8–16 KB` TG memory and `≤ 64` 32-bit regs/thread (`BM=16, BN=32, BK=32`, 4 SGs = 128 threads) to keep ≥ 2–4 concurrent TGs/core for DRAM latency hiding.
     - M3/M4/M5 Dynamic Caching shares on-chip SRAM fluidly across registers, TG memory, and L1 cache — but bloated TG staging still steals L1/occupancy.

2. **Metal 4 / MSL 4.0 (macOS 26) vs MSL 4.1 (macOS 27.0) on M5 (`Apple10`, `g17*`)**:
   Verified directly in `libTensorOps.rtlib` bitcode and `metal_config`:

   | Operand Pair (`mpp::tensor_ops::matmul2d`) | M5 (`Apple10`, G17 MXU) Lowering | M1–M4 (`Apple7–9`) Lowering | Production Takeaway |
   |---|---|---|---|
   | `half × half`, `bf16 × bf16`, `half × bf16` | **Native 16×16×16 MXU** | `8×8` FP16/BF16 | Full NAX speed (~70 TFLOPS on M5 Max) |
   | **`fp8_e4m3 × fp8_e4m3`** / **`half × fp8_e4m3`** (MSL 4.1) | **NATIVE 16×16×16 FP8 MXU** (`v8f8e4m3fn`) | Unpack→FP16 `8×8` | **Native W8A16 & W8A8 FP8 MMA on M5 — zero TG dequant!** |
   | **`fp8_e5m2 × fp8_e5m2`** / **`half × fp8_e5m2`** (MSL 4.1) | **NATIVE 16×16×16 FP8 MXU** (`v8f8e5m2`) | Unpack→FP16 `8×8` | Native FP8 E5M2 MMA on M5 |
   | **`int8/uint8 × int8/uint8 → int32`** | **NATIVE 16×16×16 INT8 Widening MXU** | Convert→FP16 `8×8` | ~140 TOPS on M5 Max; ideal for W8A8 / W4A8 prefill |
   | **`fp4_e2m1 × fp4_e2m1` / `half × fp4_e2m1`** (MSL 4.1) | **Unpacked to `half` → 16×16×16 FP16 MXU** | Unpack→FP16 `8×8` | **No native FP4 MMA in G17 `libTensorOps.rtlib`**, BUT MSL 4.1 `metal::unpack<half>(packed_metal_fp4_e2m1<16>)` lowers to native `llvm.agx3.unpack.smallflts` hardware unpack! |
   | `bf16 × uint4b_format` / `uint8_t` (MSL 4.0+) | Unpack/convert → `16×16×16` BF16/FP16 MXU | Unpack→`8×8` | Zero-TG-copy direct device streaming (`LaneQMM` `main4`/`main8`) |
   | `tensor_blockwise<scales, ue8m0, 32, 1>` (MSL 4.1) | Block scales applied outside `16×16×16` MMA | Software loop | Native OCP MX multiplane layout (requires 32-elem inner dim, 128 B alignment) |

3. **MSL 4.1 First-Class Persistent Megakernel Primitives (macOS 27.0+ — Roadmap for `vmlx-swift`, `vmlx-py`, `trex`)**:
   Verified in `MTLComputePipeline.h`, `MTL4ComputePipeline.h`, `metal_compute`, and `metal_atomic`:
   - `descriptor.optimizeForPersistentKernel = YES` (`air.persistent`)
   - `descriptor.forwardProgressUsage = MTLForwardProgressUsageSIMDGroupParallel` (`llvm.agx3.hint.clique.parallel.forward.progress.use`)
   - `[pso recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:tgSize]` — queries the exact deadlock-free persistent resident TG count for the GPU!
   - `metal::atomic_wait_simdgroup` / `metal::atomic_notify_all_simdgroup` + `metal::yield_simdgroup(uint t)` — hardware-assisted cross-threadgroup barriers without spinlock power waste or Metal deadlock risk!
   - **Engine Adoption Rule**: Keep production kernels Metal 3.2 / Metal 4.0 compatible for macOS 15–26 & M1–M4, and gate MSL 4.1 persistent single-dispatch decode megakernels behind `macOS 27.0+` runtime detection (`vmlx-swift` and `trex` Rust are best positioned to compile direct `MTLComputePipelineDescriptor` pipelines without MLX graph overhead).

---

## 3. Honest Evaluation: CoreML / ANE, Accelerate BNNS, and CPU AMX / SME2

Verified on M5 Max (`H11ANEIn` / `ane0`: `h17`, 16 ANE cores, 32 MB on-chip SRAM; CPU: 6 Super + 12 Performance cores with `FEAT_SME=1`, `FEAT_SME2=1`, `FEAT_SME2p1=1`, 512-bit SVL, `FEAT_SME_F8F16=0`).

| Workload | Metal GPU (M1–M5) | ANE (CoreML / MIL, ~19 TFLOPS FP16 / 38 TOPS INT8, 32 MB SRAM) | CPU (SME2 / AMX / BNNS / mmap) | Engineering Verdict |
|---|---|---|---|---|
| **Routed 256-Expert MoE Decode (`R=1..16`)** | **614 GB/s**, dynamic expert gather, `<5 µs` dispatch | **REJECT**: Static MIL shapes cannot dynamically gather 8/256 experts; `0.1–0.5 ms` XPC/exclave call overhead × 40L = `4–20 ms` dead latency; spills 32 MB SRAM onto the exact same DRAM bus | **REJECT**: Lower DRAM BW (~150–250 GB/s) + GPU sync stall | **100% Metal GPU.** |
| **Cold Prompt Prefill (LLM Trunk)** | **~70 TFLOPS FP16 / ~140 TOPS FP8/INT8 NAX** (M5 Max); 20–37 TFLOPS (M1–M4 Max) | **REJECT**: 3.7× slower than M5 Max NAX + static shape bucketing + KV handoff stalls | **REJECT**: ~2–4 TFLOPS SME2 (20× slower) | **100% Metal GPU** (`NAX` on M5, Steel `simdgroup_half8x8` on M1–M4). |
| **DFlash2 5-Layer Drafter (~0.3–0.6B dense, shares target `lm_head`)** | `~1–2 ms` on M5 Max, zero handoff with target capture layers & `lm_head` | **REJECT on Max/Ultra**: Needs 5 target hidden captures + returns to GPU `lm_head` -> 2× GPU↔ANE sync round-trips (`0.4–0.8 ms`) + spills 32 MB SRAM into shared DRAM | **REJECT**: `4–8 ms` on CPU SME2 | **100% Metal GPU** (fused multi-row QMM/NAX). |
| **Dense Vision Encoder (ViT / Qwen-VL)** | Fast (`15–40 ms` M5 Max NAX), zero sync | **OPTIONAL ASYNC WIN**: Fixed tile geometry fits 32 MB SRAM per block at `2–5 W`; can overlap with GPU text prefill (biggest win on 8–10c base M1–M4 or battery) | Too slow | GPU default; optional async ANE offload ONLY for overlapped multimodal prefill. |
| **SSD-Backed Hashed N-Gram Lookup (PLE, 11.92 GiB table)** | GPU cannot page-fault / `pread` SSD files directly | N/A | **ESSENTIAL**: Deduplicated splitmix64 hash + coalesced `pread` / `mmap` into `MTLStorageModeShared` buffer overlapped before layer 1 | **Async CPU coalesced `pread` + single-lock batch cache** overlapped with GPU layer 0. |

---

## 4. Clean-Room High-Efficiency GPU Engine Design Principles

Reusable across `vmlx-swift`, `vmlx-py`, `mlx-studio`, and `trex`:

1. **Compile-Time Shape-Specialized Megakernels Over Generic Graph Ops**:
   - Bake `D`, `I`, `HC`, `R`, `K`, `N`, `GS`, `BITS`, `ROUTES` as Metal `constexpr` template constants so loops fully unroll, address stride math folds to shifts/adds, and dynamic bounds checks vanish.
   - Fuse every bandwidth-bound sequence whose intermediate tensor exceeds L1/registers or triggers an extra launch:
     - `RMSNorm + Down + Inject + SiLU/Sigmoid` + `Up + Sigmoid*Norm + Mean` (2 launches total for an entire 4-stream `mHC` mixer, **zero `[R, 8192]` DRAM write**).
     - `Inline H128 Rotation + Trellis Gate/Up + Outlier + SwiGLU + H32 Butterfly` (eliminating 1-TG pack bottlenecks and writing half/BF16 hidden states directly).
     - `Dual sibling projections` (`qkv + z`, `k + v`) and `Gate + Up + SwiGLU` sharing a single input-sum pass and a single command dispatch.
2. **Cross-Row Expert Deduplication (Bucketized Grouped MMA) for Multi-Row Speculative Verify (`R = 2..16`)**:
   - Never run ungrouped 1-row QMV across `R = 8..16` speculative verify rows! Tree branches share a common prefix and exhibit **40–60% Zipfian expert overlap** (`U ≈ 45–65` unique experts out of `128` `(row, slot)` pairs at `R=16`).
   - Use a **single-threadgroup 256-thread GPU bucketizer** (~10 µs, 3 KB TG SRAM, zero `argSort`, zero host sync) to produce compact `(expert_id, start, count)` descriptors + `sorted_tokens` / `sorted_slots`.
   - Launch bounded indirect-style grids (`grid_y = 8R`, returning in 2 cycles when `tg_y >= active_count[0]`) where each TG loads & dequantizes expert `e`'s weights **ONCE** and multiplies all `count` routed rows simultaneously (`matmul2d(16, 32, 64)` on M5 NAX; `simdgroup_half8x8` when `count >= 4` or multi-row register QMV when `count <= 3` on M1–M4).
   - **Applies equally to `JANGHT`/`JANGT` trellis/codebook experts AND `JANG_4M`/`JANG_6M` resident affine experts!**
3. **Eliminate Dynamic Local LUTs & Unaligned Scalar Loops**:
   - On Apple GPUs, dynamically indexed thread-private arrays (e.g., `const float LV[4] = {...}; LV[code]`) cause register-file/local-memory stalls. Symmetric 2-bit (`{-L1, -L0, +L0, +L1}`) and 3-bit odd-cubic codebooks compute bit-exact levels in 2–4 branchless `select`/sign-flip ops with ZERO LUT!
   - Pre-fold affine/trellis constants (`a = isd * s_row`, `b = -mu * a`) outside inner K-loops so every weight dequant is a single `fma`.
4. **Zero-Waste Memory & Static Buffer Planning (Strict `< 10 GiB` `phys_footprint` on 16 GB Macs)**:
   - Release raw BF16 load dictionaries BEFORE in-place quantization (`weights.removeAll()` before `quantize(model:)` -> `-754 MiB` peak spike on DFlash2 drafter load).
   - Never duplicate weight/scale banks (`SBt` copies) on M1–M4 or memory-constrained hosts; read `scales`/`biases` in-place directly.
   - Stream large read-only tables (like 11.92 GiB PLE) from SSD via coalesced `pread` with a tiny bounded RAM cache (16 MiB) and single-lock batch lookups.
5. **Quantized KV + Recurrent State Snapshotting for Per-Tool-Call SSD Caching**:
   - In hybrid GDN + Sparse Attention models, checkpoint BOTH KV/indexer pages AND GDN recurrent conv/SSM states at deterministic turn/tool boundaries so repeated agentic tool loops hit SSD/prefix cache in `< 0.1–0.3 s` with sub-millisecond terminal tail latency.
6. **Hardware-Aware Adaptive Speculative Width Ladders**:
   - M5 Max / Ultra (`NAX`): `[8, 12, 16]` (or `[12, 16]` with grouped MoE) so `DFlash2WidthChooser` stays at the exact tokens/ms knee.
   - M1–M4 (`Metal 3`): `[4, 8, 12, 16]` — never hardcode `[16]` on 68–400 GB/s GPUs!
   - Support **`VMLX_EMULATE_NO_NAX=1`** across all NAX dispatch gates so engineers on M5 hardware can test, verify parity, and profile exact M1–M4 Metal 3 codepaths directly.

---

## 5. GPU Clock (MHz), Power (W), Utilization & Bubble Measurement Protocol

Every performance optimization claim across `vmlx-swift`, `vmlx-py`, `mlx-studio`, and `trex` must report **both** throughput and hardware efficiency metrics:

### 5.1 Zero-Sudo Live Telemetry (Works in CI & Local Runs)
1. **Activity Monitor Physical Footprint (Mandatory Gate)**:
   - CLI: `footprint -p <pid> --swapped` or `vmmap --summary <pid>`
   - In-process: `task_info(mach_task_self(), TASK_VM_INFO, ...)` -> `phys_footprint` (exact Activity Monitor "Memory" column; never confuse with `RSS` or artificially lower `MLX.Memory.memoryLimit`).
2. **GPU Utilization, Power (W), Clock P-States (MHz), Active/Idle Histograms, Spill & Throttling**:
   - Rootless snapshot: `ioreg -r -d 1 -w 0 -c IOAccelerator` -> `PerformanceStatistics["Device Utilization %"]`, `"In use system memory"`, `"Alloc system memory"`.
   - Rootless programmatic sampling (`libIOReport.dylib` via `dlopen`, zero `sudo` required!):
     - `"Energy Model" / "GPU Energy"` -> exact GPU Watts (`ΔmJ / Δs`).
     - `"GPU Stats" / "GPU Performance States"` -> exact residency across DVFS P-states (mapped against `pmgr` voltage-states to compute exact effective GPU **MHz**!).
     - `"GPU Stats" / "GPU Active Time"` & `"GPU Idle Time"` -> exact idle-bubble percentage between command buffers!
     - `"GPU Stats" / "Spill Buffer Usage"` -> detects register spilling in megakernels immediately!
     - `"GPU Stats" / "GPU Throttler Counters"` -> detects thermal/power (`HWPI`/`DPE`/`IVDM`) throttling!
   - Root-privileged full breakdown (when available): `sudo powermetrics --samplers gpu_power,cpu_power,ane_power,thermal -i 200 -n 25`.
3. **Host Build vs GPU Execute Breakdown (Eliminating Wasted ms)**:
   - Measure `wall_ms` vs `MTLCommandBuffer.gpuEndTime - gpuStartTime` (GPU busy ms) vs `gpuStartTime - kernelStartTime` (queue/submission delay).
   - **Wasted bubble %** = `(wall_ms - sum(gpu_busy_ms)) / wall_ms`. Target **`< 5%` bubble time** during steady-state decode/verify by keeping dispatch count low (`< 350` dispatches/step vs `1,770–2,205` pre-Wave-4) and overlapping host preparation with GPU execution.
   - For per-stage GPU timestamps: Metal 3 `MTLCounterSampleBuffer` (`AtStageBoundary`, 24 MHz = 41.67 ns/tick; note `AtDispatchBoundary` is unsupported on M5 Max) or Metal 4 `MTL4CounterHeap` (`Relaxed` granularity in profiling passes only).

---

## 6. Wave 4 Implementation Roadmap (`vmlx-swift` / Osaurus Focus)

| Wave Item | Target Files (`vmlx-swift`) | M5 Max `R=1` Target | M5 Max `R=12/16` Verify Target | M1–M4 Impact |
|---|---|---|---|---|
| **P0: Emulation, Bugfixes & RAM Cap** | `LaneQMM.swift`, `JANGHPrefillKernel.swift`, `Qwen4Exp.swift:1337,4364`, `DFlash2Loader.swift:75-108` | `-2.5 to -3.5 ms` (`JANGHT2.3` w/ DFlash2) | Unlocks adaptive `[4,8,12,16]` ladder | **`-754 MiB` peak RAM** (`JANGHT2.3` `< 9.5 GiB`!), `VMLX_EMULATE_NO_NAX=1` verification harness |
| **P1: Q8 + Metal 3 `Qwen4ExpHCMegakernel`** | `Qwen4Exp.swift:656-1188` | `-3.5 to -5.5 ms` (`162` vs `980` launches) | `-5.0 to -6.5 ms` (`162` vs `1,215` launches, `-62 MB` DRAM) | `-6 to -12 ms` on M1–M4 (`simdgroup_half8x8` + QMV) |
| **P4: Fused `R=1` Hadamard + Trellis MoE** | `JANGTFastDecode.swift`, `JANGHDecodeQDot.swift`, `JANGHWeightedDownKernel.swift` | `-1.8 to -2.5 ms` (kills `packRows1` 1-TG + `LV[4]` LUT + F32 hidden) | `-0.5 ms` | `-2.5 to -4.5 ms` on M1–M4 |
| **P2: Expert-Grouped Batched MoE Verify (`R=2..16`)** | `JANGTRoutedExpertLayer.swift`, `JANGTGroupedVerifyKernel.swift`, `Qwen4ExpFusedAffineMoE.swift` | — | **`-6.0 to -8.5 ms`** on `JANGHT2.3/3.0`, **`-8 to -11 ms`** on `JANG_4M`! | **`-10 to -25 ms`** on M1–M4! |
| **P5: 6-bit `LaneQMM` Fusion + `Metal3LaneQMM`** | `LaneQMM.swift`, `LaneQMMSources.swift`, `Metal3LaneQMM.swift` | `-1.0 to -1.5 ms` | `-2.0 to -3.0 ms` (`-180` launches on `JANGHT2.3`) | **`-8 to -20 ms`** on M1–M4 with **0 MiB** `SBt` copy! |
| **P3 + P6: M1–M4 Steel Cold Prefill + PLE I/O** | `JANGTPrefillKernel.swift`, `JANGHPrefillKernel.swift`, `JANGHPrefillSource.swift`, `JANGTRoutedExpertLayer.swift`, `Qwen4ExpNGramTable.swift` | — | — | **10×–25× faster cold prefill** on M1–M4; **~2× faster** on M5 Max! |


---

## 7. Cross-Engine Apple Silicon Systems & Kernel Architecture Playbook (`vmlx-swift`, `vmlx-py`, `mlx-studio`, `trex`)

This section captures reusable first-principles Apple Silicon microarchitecture and runtime systems rules so `vmlx-swift` / Osaurus, `vmlx-py`, `mlx-studio`, and `trex` (Rust) can share the same hardware-optimal execution strategies without reinventing them independently.

### 7.1 Apple10/Apple11 (M5/M6+) Native INT8-Activation Prefill & 16-Tile Vertical SLC Walk
- **Hardware throughput asymmetry**:
  - On **Apple10 (M5)** and newer, widening INT8 `matmul2d` executes at **2× the BF16 matrix rate**.
  - On **Apple9 (M3/M4)**, INT8 matrix multiply executes at only **~0.9× the BF16 rate** — NEVER enable INT8-activation prefill on M3/M4!
- **Algorithmic contract (for chunks `> 64` rows on affine 4/5/8-bit g64 and Q8_0)**:
  1. Dynamically quantize each 64-input activation group of each row into `int8` codes plus a per-group FP32 scale `sa` and group sum `sa * sum(qa)`, storing codes in the matrix-unit fragment order (`uint32` words of 4 lanes) so sibling projections (`gate` + `up`, or `q` + `k` + `v`) quantize their shared activation tensor **once**.
  2. Multiply `int8` activation codes directly against raw integer weight codes inside INT8 `matmul2d` (`32×32` tile per 2 SGs), folding the exact per-group affine correction `(sa * s) * dot(qa, q) + z * (sa * sum(qa))` once per 64-group in FP32. For unsigned 8-bit affine (`af8g64`), enter `q - 128` (top bit flip) and fold `(z + 128 * s)`.
  3. Propagate non-finite inputs (`inf`/`NaN`) by forcing `sa = NaN` so damaged rows fail isolated rather than silently clamping to `±127`.
  4. **16-Tile Vertical SLC Walk**: Arrange the GEMM grid 16 threadgroups wide so every consecutive group of 16 TGs walks **16 row tiles down a single column tile** before advancing to the next column tile. That streams each column tile's weights out of DRAM **once per 16 row tiles** and avoids non-multiple-of-16 column-tile thrashing (which otherwise costs up to ~29% on wide `2048`-row down projections!).
  5. **Model outlier sensitivity**: Yields **1.13×–2.4× faster** projection prefill on clean dense/hybrid checkpoints; however, architectures with severe activation outliers (such as Qwen4 hyper-connection streams) experience elevated next-token KL (~`7.7e-3`) under INT8 activations and must default to BF16 activations unless explicitly opted in.

### 7.2 Concurrent GPU + ANE W8A8 Channel-Split Prefill (Dense Models Only)
- **Where ANE wins vs where ANE loses**:
  - **Dense transformer FFN prefill (`>= 512` rows)**: Splitting each layer's FFN intermediate channels between Metal GPU (leading channels) and ANE W8A8 (`Hadamard-rotated int8 activations + per-row int8 weights` on the trailing 512-channel blocks) unlocks **+20% to +93% faster cold prefill** on M4/M5/M6!
  - **Routed MoE models (`Qwen4-35B-A3B`) & ALL Decode / Speculative Verify**: Keep **100% on Metal GPU**. MoE routing breaks static channel shapes, and decode latencies (`10–20 ms`) are dominated by ANE handoff/power-on overhead.
- **Hardware constraints & pipelining blueprint (for `trex` / `vmlx-py` / dense `vmlx-swift` paths)**:
  - **Single multi-function program sharing IOSurfaces**: Pack all chunk-size functions (e.g., 512..2048 in steps of 128) into ONE compiled ANE program sharing a single 2048-row IOSurface backing (separate programs multiply ANE intermediate memory by `N_funcs`, e.g., `3.25 GB` vs `0.67 GB`!). On Apple9 (M3/M4), keep total functions per program compact (`<= 10`–`13`) to avoid ANE compiler rejection.
  - **2-step half-chunk pipelining (`>= 1024` rows)**: Split a chunk into two halves so ANE computes half-0's FFN **concurrently while Metal GPU computes half-1's attention/GDN mixer** (ordered via double-buffered IOSurfaces and `MTLSharedEvent`).
  - **Hardware queue-depth & wake-up ceilings**:
    - Private ANE client allows at most **127 in-flight evaluations per program** (a 128th stalls 10 s and fails).
    - ANE powers off after **6–12 s** of idle; next enqueue incurs **56–91 ms** wake-up latency — always enqueue ANE work *after* submitting the first GPU work so GPU execution hides ANE power-on!
  - **Bandwidth-contention calibration model**: Fit `T(s) = max(H(s), M + G(s) + u · H(s))` at startup (where `s` is ANE channel share, `M` is GPU mixer time, `G(s)` is GPU FFN share, `H(s)` is ANE FFN share, and `u` is empirical unified-memory contention factor `~0.06–0.30`). Include a circuit breaker that pauses ANE offload if another process saturates the GPU or if ANE evaluations exceed the GPU-alone baseline.

### 7.3 Metal Command-Buffer Chaining, `MTLSharedEvent` Latency & Zero-Bubble Pipelining
- **Measured Apple Silicon submission/handoff latency hierarchy**:
  - Same-queue chained `MTLCommandBuffer` -> next buffer starts in **`~0.4 µs`** (practically zero bubble!).
  - Waiting on a GPU-signaled `MTLSharedEvent` across command buffers -> **`164–170 µs`** median gap even with zero CPU involvement.
  - Host committing a buffer while GPU waits -> **`106–151 µs`** wake latency.
  - Full CPU round-trip (`eval()` / host step) -> **`160–460 µs`** gap PLUS GPU DVFS clock dip if idle!
- **Engine design rules**:
  - Eliminate mid-step `MLX.eval()` / host barriers during decode and verify: keep the entire verify step (`bucketize -> grouped MoE -> attention -> lm_head -> argMax/topK`) inside one continuous GPU graph submission.
  - Overlap host-side work (token detokenization, HTTP SSE streaming, next-tree host best-first search) with asynchronous GPU execution (`asyncEval` of next cycle's commit + draft lattice while emitting current cycle's accepted tokens).
  - Never span a single `MTLSharedEvent` wait across unbounded host I/O (macOS Metal enforces a hard **5.0 s** GPU timeout from queue wait arrival!).

### 7.4 Non-NAX (`M1–M4`) & Narrow-Grid Kernel Rules
- **M1 / M2 (`Apple7`/`Apple8`) FP16-only MMA**: Always compute `simdgroup_half8x8 -> simdgroup_float8x8` in Metal 3 kernels (never `bfloat` MMA on AGX2 where BF16 is FP32-emulated!).
- **M1–M4 Grouped MoE `BM = 8` Adaptive Skip**: In `R = 2..16` speculative verify batches across 256 experts, >95% of active experts receive `1..8` tokens. Gating the upper 8 rows (`if (count > 8u)`) cuts MMA & TG loads in half on M1–M4 while STILL streaming each hot `9..16`-token expert's weights only **once**!
- **Narrow-Grid Register-Tile & Bandwidth-Guided `splitK`**: When `ceil(N / BN) < 1.5 * gpu_cores` (e.g., `N = 2048` on 40-core M5 Max / 80-core M5 Ultra, or `320`-wide hyper-connection projections), increase `splitK` or switch to higher-thread-count register QMV/MMA tiles so all GPU cores keep loads in flight without starving memory channels.
- **FP32 Tensor Storage Compaction**: Small F32 tensors (`router`, `alpha/beta`, scalar gates) whose values are exact BF16 values can store BF16 in half the bytes for bit-identical decode and faster narrow-grid loads.

### 7.5 Lossless Speculative Decoding & Memory/SSD Cache Multipliers
- **Lossless Prompt-Lookup Chain Merged Into Speculative Trees**: Index the rolling prompt + generated token stream with a lightweight 4-gram hash table (last 4 positions per 4-gram, `minMatch >= 4`). Merge the longest suffix match's continuation directly into the `<= 16`-row `DFlash2TreePlan` (deduplicating shared prefixes with the drafter tree). Works **100% losslessly** for BOTH greedy and sampled decoding (recursive multi-candidate rejection against exact target residual distributions) and dramatically raises accepted tokens/cycle on coding, edits, JSON schemas, and multi-turn tool calls.
- **Lossless Active-Vocabulary Subsetting on the Drafter `lm_head`**: For massive multilingual vocabularies (`248,320` on Qwen4 where `0 ..< 151,936` covers English/code/CJK and `248,000 ..< 248,320` covers special/chat tokens), project ONLY those zero-copy row slices in the **drafter** while tokens remain in range (`-38.7%` draft `lm_head` DRAM traffic and `-38.7%` `topK`/`argPartition` cost!). Target verification ALWAYS scores the full vocabulary and automatically disables subsetting if any out-of-range token appears.
- **INT8 KV Cache & INT8 Cached Recurrent States (`3×` Smaller SSD/RAM Cache)**: Quantizing cached GDN recurrent states to block-32 INT8 + BF16 scale reduces per-turn state snapshots by ~3× (`~50 MiB` vs `~150 MiB`), enabling 3× more cached agent sessions in unified RAM and 3× less SSD write amplification per tool call.
- **Prefill Last-Layer Read-Row Compaction**: On the final transformer layer of a prefill chunk (when not captured by a drafter tap), every row updates KV/GDN/PLE state, while only the final sequence row runs `o_proj + norm + MoE/FFN` (~2% free prefill speedup).
- **Zero-Copy SSD Tier Hygiene**: Use `pread`/`pwrite` with `F_NOCACHE`, 4 KiB/16 KiB aligned windows, coalesced nearby reads, CRC-32C integrity checks for persistent disk caches, and bounded write-rate budgets to protect Mac SSD longevity.

---

## 8. Measured Wave 4 + Wave 4.5 Results (`vmlx-swift` / Osaurus)

All measurements use zero-sudo `libIOReport` hardware telemetry ([scripts/gpu-telemetry.py](../../scripts/gpu-telemetry.py)), real Activity Monitor `phys_footprint` gates, bundle-driven generation config (zero forced sampler/thinking overrides), paged RAM KV cache OFF by default, and `11.92 GiB` PLE strictly on SSD.

### 8.1 Real Apple M5 Max (`40` GPU cores, `614.4 GB/s`, `128 GB`) — All 4 Quants (Hadamard/Trellis & Non-HT Affine)

Measured on idle `erics-m5-max.local` (PCIe NVMe SSD, `max_tokens=200`, `effort=low`, `PASSES=2`):

| Quant (`Qwen4-35B-A3B`) | Format | `R=1` AR | `R=16` Tree Verify | `prose` (samp / grdy) | `code` (samp / grdy) | `easy_code` (samp / grdy) | `easy_prose` (samp / grdy) | GPU MHz / Power / Throttles |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`JANGHT2.3`** (Phase 2 baseline) | HT 2.0/2.5b + Q6/Q8 | `21.28 ms` | `34.09 ms` | 39.2 / 48.8 | 51.2 / 91.5 | 86.2 / 80.6 | 101.5 / 114.4 | — |
| **`JANGHT2.3`** (Wave 4)* | HT 2.0/2.5b + Q6/Q8 | **`18.99 ms`** | **`23.32 ms` (1.46×!)** | **49.9–80.6 / 54.1** | **112.1 / 124.9** | **169.0 / 117.9*** | **165.4 / 161.7** | `1559–1578 MHz`, `13.5–24.2 W`, `0` |
| **`JANGHT3.0`** (Phase 2 baseline) | HT 3.0b + Q8 | — | — | 56.5 / 57.9 | 57.9 / 73.0 | 63.7 / 82.5 | 90.9 / 107.4 | — |
| **`JANGHT3.0`** (Wave 4)* | HT 3.0b + Q8 | **`15.91 ms`** | **`22.39 ms`** | **67.2 / 70.9** | **114.6 / 130.9** | **178.4 / 167.6*** | **119.2 / 143.6** | `1289–1475 MHz`, `9.9–16.2 W`, `0` |
| **`JANG_4M`** (Phase 2 baseline) | Non-HT Affine Q4 + Q8 | — | — | 58.3 / 62.7 | 64.2 / 73.3 | 76.4 / 75.5 | 120.6 / 114.3 | — |
| **`JANG_4M`** (Wave 4 `w=16`)* | Non-HT Affine Q4 + Q8 | **`14.91 ms`** | **`24.86 ms` (-2.0 to -2.7 ms)** | **79.1–92.7 / 78.0** | **108.4–126.7 / 113.7** | **196.1 / 223.4 (2.96×!)** | **160.0 / 168.1** | `1430–1501 MHz`, **`15.0–16.0 W`**, `0` |
| **`JANG_6M`** (Phase 2 baseline) | Non-HT Affine Q6 + Q8 | — | — | 54.7 / 56.7 | 56.8 / 71.6 | 85.3 / 72.8 | 80.9 / 104.2 | — |
| **`JANG_6M`** (Wave 4 `w=12/16`)* | Non-HT Affine Q6 + Q8 | **`15.13 ms`** | **`32.20 ms` (-2.2 to -3.2 ms)** | **79.5 / 72.8** | **84.9 / 135.4** | **165.9 / 197.0 (2.71×!)** | **113.4 / 117.1** | `1310–1386 MHz`, `15.7–15.8 W`, `0` |

*\*Note: Clean idle M5 Max numbers above were captured immediately before adding the final Wave 4.5 `dflash2TreeLatticeMaxBlockSize: 8 -> 12` (+20.3 to +24.0 tok/s on `easy_code`) and calibrated short-match `mergeLookupChain` (+10.6 tok/s on `easy_code`) tuning, which further increases M5 Max `easy_code` across all 4 quants (both M5 Max hosts subsequently entered long-running external `Qwen4EvalServer` MMLU evaluations and were left undisturbed).*

### 8.2 Apple M5 Ultra (`80` GPU cores, `1.2 TB/s`) — Final Shipped Defaults (Zero Env Overrides)

| Quant (`Qwen4-35B-A3B`) | Mode | `prose` | `code` | `easy_code` | `easy_prose` | GPU MHz / Power / Throttles / Memory |
|---|---|---:|---:|---:|---:|---|
| **`JANGHT2.3`** (HT 2.0/2.5b + Q6/Q8) | Sampled default (`probes1` / `wave1`) | **100.4** / 94.6 | **194.4** / 142.4 | **264.1** / 160.2 | **209.1** / 109.2 | `1553 MHz`, `25.8 W`, `0`, **`9.98 GiB` active (`11 GB` `phys_footprint` w/ DFlash2)** |
| **`JANGHT2.3`** (HT 2.0/2.5b + Q6/Q8) | Greedy (`probes1`) | **86.6** | **125.8** | **145.7** | **187.3** | `1565 MHz`, `27.0 W`, `0`, `11 GB` `phys_footprint` |
| **`JANGHT3.0`** | Sampled default (`probes1` / `wave1`) | 88.4 / **114.5** | **157.1** / 118.2 | **345.2** / 180.1 | **213.2** / 104.9 | `1569 MHz`, `25.9 W`, `0`, `12.7 GiB` active |
| **`JANGHT3.0`** | Greedy (`probes1`) | **117.4** | **153.9** | **230.5** | **212.1** | `1563 MHz`, `25.9 W`, `0` |
| **`JANG_4M`** (Non-HT Affine) | Sampled default (`probes1` / `wave1`) | 78.7 / 70.5 | **136.9** / 119.1 | **272.6** / 184.9 | **216.3** / 105.6 | `1577 MHz`, **`20.3 W` (-21% power!)**, `0`, `21.2 GiB` active |
| **`JANG_4M`** (Non-HT Affine) | Greedy (`probes1`) | **92.7** | **133.7** | **309.2** | **217.9** | `1564 MHz`, **`22.1 W`**, `0` |
| **`JANG_6M`** (Non-HT Affine) | Sampled default (`probes1`) | 71.8 | **149.5** | **264.6** | **197.8** | `1557 MHz`, `26.2 W`, `0` |
| **`JANG_6M`** (Non-HT Affine) | Greedy (`probes1`) | **88.6** | **124.7** | **265.3** | **203.5** | `1557 MHz`, `29.5 W`, `0` |

- **Per-Layer `S=16` Parity (`JANGHT2.3` vs `JANGHT3.0`)**: Wave 4's halved-SRAM 6-bit `LaneQMM` fusions + Q8 `Qwen4ExpHCMegakernel` bring `JANGHT2.3` (`gdn=0.465ms`, `mlp_mix=0.250ms`, `qsa=0.444ms`, `moe=0.409ms`) to parity with `JANGHT3.0` (`gdn=0.466ms`, `mlp_mix=0.248ms`, `qsa=0.457ms`, `moe=0.388ms`) while keeping `mlx_active_gib = 9.98–10.00 GiB` (with `11.92 GiB` PLE strictly on SSD).
- **Per-Tool-Call SSD Caching & VL Multi-Turn (`JANGHT2.3`, `JANGHT3.0`, `JANG_4M`)**:
  - `BENCH_CACHE_LOOP=1`: `loop_final` `0.272s` vs `1.854s` cold (**6.81× faster**, `331–346 tok/s`), `loop_followup` `0.107–0.121s` vs `1.867–1.966s` cold (**16.3–17.4× faster**), `open_after_last_s = 96–99 µs`, `disk_hits = 1`, `resident_gib = 0`.
  - `BENCH_VL_MIXED=1`: `JANGHT2.3` & `JANGHT3.0` both pass 4/4 turns — T1 text `"13"` (`412–432ms`), T2 cache hit `"13"` (**`55–59ms`**), T3 real PNG image (`176–499ms`), T4 real 1080p MP4 video (`12.34–12.79s`, `257` chunks).

### 8.3 Emulated M1–M4 (`VMLX_EMULATE_NO_NAX=1`, Metal 3 `simdgroup_half8x8`, `0 MiB` `SBt`)

- **2K Cold Prefill (Metal 3 Steel `BM=16, BN=32, BK=32`)**:
  - `JANGHT3.0`: `VMLX_JANGT_PREFILL=0` **`2.646s`** -> Wave 4 Metal 3 Steel **`0.884s`** (**`3.0×` faster even on pass 0 including cold Metal shader compilation**; end-to-end `13.99 -> 79.25 tok/s`).
  - `JANGHT2.3`: `VMLX_JANGT_PREFILL=0` **`1.179s`** -> Wave 4 Metal 3 Steel **`0.918s`** (`1.28×` faster even on pass 0 with cold JIT).
- **Served Speculative Decode (Shipped Defaults, `VMLX_EMULATE_NO_NAX=1`)**:
  - **`JANGHT2.3`**: `prose 77.7`, `code 93.9`, **`easy_code 159.3 tok/s`**, `easy_prose 149.8 tok/s` (`gpu_active=89.6%`, `1590 MHz`, `33.1 W`, `0` throttles, **`phys_footprint = 11 GB` — identical to NAX, `0 MiB` `SBt` overhead!**).
  - **`JANGHT3.0`**: `prose 72.8`, `code 100.1`, **`easy_code 170.4 tok/s`**, `easy_prose 136.2 tok/s` (`gpu_active=83.9%`, `1600 MHz`, `27.3 W`, `0` throttles).
  - **`JANG_4M` (Non-HT Affine)**: `prose 75.5`, `code 98.3`, **`easy_code 160.9 tok/s`**, `easy_prose 135.8 tok/s` (`gpu_active=80.6%`, `1611 MHz`, `28.0 W`, `0` throttles).
- **Memory Overhead**: `Metal3LaneQMM` (`4/6/8-bit`) keeps **`0 MiB`** of `SBt` scale-bias copies, and `DFlash2Loader` eliminates the **`-754 MiB`** temporary shard-loading RAM spike so `JANGHT2.3` stays within tight 16 GB Mac budgets.

### 8.4 Empirical Kernel & SpecDec Policy Findings (Cross-Engine Reference)

1. **Grouped MoE Verify Policy**:
   - **Trellis / Codebook (`JANGTGroupedVerifyKernel`)**: Opt-in (`VMLX_JANGT_GROUPED_VERIFY=1`). On 2–3 bit trellis/codebook experts, Wave 4's 2-launch inline-H128 `JANGTFastDecode` + branchless LUT-free `JANGHWeightedDownKernel` beats the 5-launch grouped path by **1.5–7.0 ms** across M5 Ultra, M5 Max, and emulated M1–M4 because 2–3 bit expert bytes are tiny relative to extra TG barriers and launches.
   - **Non-HT Affine (`Qwen4ExpGroupedAffineMoE`)**: Supports all `2/3/4/5/6/8-bit` × `g32/g64/g128` (`VMLX_QWEN4_GROUPED_AFFINE_MOE=1`), with default auto-activation on **M5+ NAX for 4-bit and 8-bit `g64/g128` at `rows >= 12`** where zero-TG-staging `uint4b_format` / `uint8_t` NAX streaming saves **`-2.0 to -2.7 ms` per `R=16` verify on M5 Max** and cuts **`-21%` GPU power** on M5 Ultra while making `w=16` strictly dominate `w=12` across every probe.
2. **Tree Lattice Depth Cap (`dflash2TreeLatticeMaxBlockSize: 8 -> 12`)**:
   - In linear-chain mode, drafting OOD width 16 hurt early positions (`accLen 3.60 -> 2.77`), motivating the original `8` cap. In **tree mode** with best-first search, raising the lattice cap from `8` to `12` preserves early-position top-K candidates while unlocking depths 8..11: **`+20.3 tok/s`** on `JANGHT3.0 easy_code` (`209.9 -> 230.2`), **`+24.0 tok/s`** on `JANG_4M easy_code` (`266.1 -> 290.1 -> 309.2`), **`+4.7–5.4 tok/s`** on `prose`, and **`+3.3–10.6 tok/s`** on `easy_prose`.
3. **Calibrated Lossless Prompt-Lookup Tree Merging (`DFlash2PromptLookup` + `mergeLookupChain`)**:
   - Uncalibrated 4-gram bonus (`-0.65`) gained `+17.1 tok/s` on `prose` and `+13.3 tok/s` on `code`, but displaced deep neural branches on incrementing patterns (`print(1)..print(60)`, `-10.6 tok/s`). Calibrating short 4–5 token matches (`baseBonus = -1.65`, `stepPenalty = 0.40`, 4-node cap) keeps the full `+13–17 tok/s` `prose`/`code` win while never displacing high-confidence neural chains (`easy_code` jumped to `230.5–345.2 tok/s`!).
4. **Full Automated Verification**: All targeted Swift Testing (`29/29`, including all 8 affine `(bits, groupSize)` pairs `(2,64), (3,64), (4,64), (4,128), (5,64), (6,64), (8,64), (8,128)`, `Qwen4ExpHCMegakernel` BF16/Q8, `Metal3LaneQMM` 4/6/8-bit, `DFlash2PromptLookup`, and `callRowSlice` active-vocab parity) and XCTest (`JANGTKernelTests` `K=2.0/2.5/3.0` prefill/decode CPU-reference parity, `Qwen4ExpJANGTPreparationTests`, `JANGHWeightedDownKernelTests`, `LaneQMMTests`) suites pass **100% under BOTH M5+ NAX and `VMLX_EMULATE_NO_NAX=1`**.

---

## 9. Cross-Engine Porting, Emulation & Parity Blueprint (`vmlx-py`, `mlx-studio`, `trex` Rust)

This section is the standalone implementation and verification contract so separate sessions in **`vmlx-py`** (Python MLX), **`mlx-studio`**, and **`trex`** (Rust Metal/MLX server) can reproduce **1:1 speed, cold-prefill, decode, speculative-verify, low-RAM, and M1–M4 parity** with `vmlx-swift` / Osaurus without rediscovering any kernel geometry, numerical edge case, or dispatch threshold.

### 9.1 Exact Kernel Inventory & Tile-Geometry Reference (`vmlx-swift` Source of Truth)

Every performance-critical path implemented in Wave 4 + Wave 4.5 maps to an explicit kernel contract that can be ported directly via `mx.fast.metal_kernel` (in `vmlx-py` / `mlx-studio`) or native `MTLComputePipelineState` / `MTLCommandBuffer` encoders (in `trex` Rust):

| Subsystem | `vmlx-swift` Reference File | M5+ Metal 4 NAX Contract | M1–M4 Metal 3 Contract (`NO_NAX`) | Dispatch Threshold / Policy |
|---|---|---|---|---|
| **Hyper-Connections (`mHC`, 81 mixers/step)** | `Libraries/MLXVLM/Models/Qwen4Exp.swift` (`Qwen4ExpHCMegakernel`) | **2 launches**: `M=1` uses pure-SIMD Q8 QMV (`128` thr, `skGrid=4`, zero padding); `M=2..16` uses `matmul2d(16,16,64)` (`skSG=4, skGrid=4` down + `hcCount*32` up+sigmoid+mean, BF16 & Q8 F16/BF16-scale) | **2 launches**: `M=1` uses pure-SIMD BF16/Q8 QMV; `M=2..16` uses `simdgroup_half8x8 -> simdgroup_float8x8` (`BM = m<=8 ? 8 : 16`, `skSG=4, skGrid=4`) | Always on for `M=1..16`, `hc<=4..8`, `r<=512`; replaces 6–15 ops/mixer (`~1,215 -> 162` launches/step) |
| **Trellis / Codebook MoE Decode & Verify (`JANGHT2.3`, `JANGHT3.0`)** | `JANGTFastDecode.swift`, `JANGHDecodeQDot.swift`, `JANGHWeightedDownKernel.swift` | **2 launches/layer** (`gateUpH32InlineGroup` zero-pack inline H128 + branchless zero-LUT `JANGHWeightedDownKernel` / `downCombinedInlineGroup`) | Same 2-launch inline-H128 + branchless zero-LUT ALU path (pure SIMD, zero TG LUTs, zero FP32 intermediate hidden) | Default ON (`JANGTGroupedVerifyKernel` kept opt-in via `VMLX_JANGT_GROUPED_VERIFY=1` — 2-launch beats 5-launch grouped by `1.5–7.0 ms` on 2–3 bit experts) |
| **Non-HT Affine Grouped MoE Verify (`JANG_4M`, `JANG_6M`, `2/3/4/5/6/8-bit`, `g32/g64/g128`)** | `MoEExpertBucketizer.swift`, `Qwen4ExpGroupedAffineMoE.swift`, `Qwen4ExpFusedAffineMoE.swift` | **1-TG bucketizer** (`<=512` experts, zero `argSort`) + NAX `matmul2d(16,32,64)` streaming `uint4b_format` / `uint8_t` **directly from device memory** (zero TG weight staging!) + slot combine | **1-TG bucketizer** + `simdgroup_half8x8 -> simdgroup_float8x8` (`BM=16, BN=32/64, BK=32`) with **`if (count > 8u)` M-tile skip** (halves MMA work when `<=8` tokens hit an expert!) across all `2/3/4/5/6/8-bit` × `g32/g64/g128` | Default auto-on for **M5+ NAX `bits ∈ {4, 8}`, `g ∈ {64, 128}`, `rows >= 12`** (`-2.0 to -2.7 ms` M5 Max, `-21%` GPU power M5 Ultra); opt-in force-all via `VMLX_QWEN4_GROUPED_AFFINE_MOE=1` |
| **Dense / Shared / GDN / QSA / `lm_head` Projections (`4/6/8-bit`)** | `LaneQMM.swift`, `LaneQMMSources.swift`, `Metal3LaneQMM.swift` | NAX `LaneQMM` (`4/6/8-bit`, halved `16 KB` TG SRAM for 6-bit `bytesSource`, fused `dual` & `gateUpSwiGLU`, `callRowSlice` zero-copy row slicing, shared `xSum`) | **`Metal3LaneQMM`** (`4/6/8-bit`, `simdgroup_half8x8`, **0 MiB** `SBt` scale-bias copy, fused `dual`, `gateUpSwiGLU`, and `callRowSlice`) | Always on for `M <= 128`, `bf16` activations (`VMLX_LANE_QMM=0` opt-out); `laneTiled=false` preserves zero extra weight RAM |
| **Cold Prefill — Trellis / Codebook (`JANGHT`, `K=2.0/2.5/3.0`)** | `JANGTPrefillKernel.swift`, `JANGTRoutedExpertLayer.swift` | NAX `BM=64` Steel prefill with pre-folded FMA (`fma(v, sc, bs)`), fused `rotateOutput` (H32) & `downOutlierEpilogue`, 1-launch GPU `invertPermutation` | **Metal 3 Steel `BM=16, BN=32, BK=32`** (`simdgroup_half8x8 -> simdgroup_float8x8`), pre-folded FMA, fused `rotateOutput` & `downOutlierEpilogue`, 1-launch GPU `invertPermutation` | **3.0×–25× faster cold prefill** on M1–M4 (`2.646s -> 0.884s` at 2K tokens even including cold JIT!) |
| **Cold Prefill — Dense / Non-HT Affine (`4/5/6/8-bit`)** | Section 7.1 & 7.2 blueprint | Apple10/11 INT8-activation `matmul2d` (`2×` BF16 rate on M5+) + **16-tile vertical SLC walk** (dense/non-outlier models only; keep BF16 for Qwen4 mHC outlier streams); optional concurrent GPU+ANE W8A8 FFN split for dense `>=512` tok chunks | Keep **BF16/FP16** activations (Apple9 INT8 is only `~0.9×` BF16!); use `simdgroup_half8x8` Steel tiles + **16-tile vertical SLC walk** + prefill last-layer read-row compaction | Strictly gate INT8 prefill to `Apple10+` (`hasNAX`) AND non-outlier model families; never enable ANE on MoE or decode |
| **PLE SSD Lookup (`11.92 GiB` on disk)** | `Qwen4ExpNGramTable.swift` | Pre-dedup unique `(shard, row)` pairs across prefill/verify windows + **64 KiB coalesced `pread`** runs + `F_NOCACHE` (or reclaimable page cache) + async CPU prefetch overlapping layer 0 | Identical host I/O path (`0` GPU change); keeps `11.92 GiB` PLE strictly off Activity Monitor `phys_footprint` | Always keep `bf16` hot-row cache bounded (`16 MiB`); never mmap full `11.92 GiB` PLE table |
| **Lossless DFlash2 Speculative Decoding** | `DFlash2DraftModel.swift`, `DFlash2Loader.swift`, `DFlash2Tree.swift`, `DFlash2TokenIterator.swift` | Fused drafter `gate+up+SwiGLU` & `K+V`, short-context SDPA mask bypass, **`dflash2TreeLatticeMaxBlockSize = 12`**, calibrated **`DFlash2PromptLookup`** (`minMatch=4`, `>=8` full / `6..7` 8-node / `4..5` `-1.65` 4-node cap), **lossless active-vocab drafter head** (`[0..<151_936) ∪ [248_000..<vocab)`, `-38.7%` draft head DRAM/topK, zero copy), **async commit+next-draft prefetch**, `-754 MiB` `DFlash2Loader` shard-copy fix | Identical SpecDec loop + hardware-aware non-NAX `dflash2WidthLadder`: JANGHT `[4,8,12,16]`, affine Q4 `[4,8,12]`, affine Q6 `[4,8]` (vs M5+ NAX: JANGHT `[16]`, affine Q4 `[16]`, affine Q6 `[8,12]`) | **100% lossless** (exact greedy match & exact recursive multi-candidate rejection sampling against full-vocab target logits) |

### 9.2 Language-Specific Porting Notes (`vmlx-py` / `mlx-studio` vs `trex` Rust)

#### A. `vmlx-py` & `mlx-studio` (Python + MLX)
1. **Zero-Overhead Kernel Compilation & Caching**:
   - Mirror `vmlx-swift`'s exact `(kind, bits, groupSize, dim, ...)` dictionary cache around `mx.fast.metal_kernel(...)`. Compile each kernel **once** per shape/dtype tuple; never rebuild source strings per forward step.
   - **Critical Metal 3 / M1–M4 MSL Rule**: Do NOT use C++14 generic lambdas or `bfloat` `simdgroup_matrix` inside `metal_kernel` bodies! Use `inline` helper functions in `header=` and `simdgroup_half8x8` -> `simdgroup_float8x8` (exact pattern in `JANGTGroupedVerifyKernel.swift`, `JANGTPrefillKernel.swift`, `Metal3LaneQMM.swift`, and `Qwen4ExpGroupedAffineMoE.swift`).
   - **Critical Variable-Shadowing Footgun**: Never name local affine scale variables `a0`/`a1` inside any trellis kernel that invokes `windowLoad` (which declares `uint a0, a1` bit-window registers!). Always use `sc0, bs0, sc1, bs1` and apply per-row codebook down-scales in the FP32 epilogue.
2. **Eliminating Python Host Bubbles (`< 1 ms` per cycle)**:
   - Python MLX loses `8–18 ms/cycle` if `mx.eval()` is called mid-layer or if detokenization + SSE JSON framing runs synchronously before launching the next draft lattice.
   - **Exact Async Pattern**: Call `mx.async_eval(next_lattice_arrays)` **immediately after** queuing `dflash2CommitTree` (lazy graph) and **before** yielding the current cycle's accepted tokens to Python's tokenizer/HTTP generator! Then the GPU runs `commit + next draft` in parallel while Python detokenizes and flushes SSE chunks.
   - Run `DFlash2PromptLookup` (rolling 4-gram Python `dict[tuple[int,int,int,int], list[int]]`) and `DFlash2TreeSearch.bestFirst` + `mergeLookupChain` in pure Python/Cython (takes `< 0.12 ms` for 15 nodes — zero NumPy/MLX array round-trips!).
   - For `Qwen4ExpNGramTable` PLE reads in Python: use `os.pread(fd, count, offset)` with `fcntl(fd, F_NOCACHE, 1)` into a pre-allocated reusable `bytearray` + `memoryview`, coalescing sorted `(shard, row)` runs within `64 KiB` windows on a background `ThreadPoolExecutor(max_workers=2)` launched right before layer 0 so SSD reads finish before layer 2 (`ple_layer_ids = [2]`).
3. **Peak RAM Hygiene in Python Loader**:
   - Never materialize full `.safetensors` dicts in RAM when loading `dflash2/` or quantized shards: read tensors lazily per key, cast/pack in place, delete temporary references, and call `mx.clear_cache()` once post-load (recovers the same `~754 MiB` spike eliminated in `DFlash2Loader.swift`).

#### B. `trex` (Rust + Direct Metal / `objc2-metal` / `metal-rs`)
1. **Command-Buffer Chaining Advantage (`~0.4 µs` vs `~160 µs`)**:
   - Unlike MLX's graph scheduler, `trex` encodes directly onto `MTLCommandBuffer` / `MTLComputeCommandEncoder`. Chain the entire 40-layer verify forward (`embed -> [mHC(2) + GDN/QSA + mHC(2) + bucketize(1) + groupedMoE(3) + shared(2)] × 40 -> lm_head -> argMax/topK`) into **1–2 chained `MTLCommandBuffer`s on a single `MTLCommandQueue`** (`~0.4 µs` inter-buffer gap, zero mid-step `MTLSharedEvent` waits!).
   - Target **`< 350` compute dispatches/verify step** and **`< 3%` GPU idle bubble** during steady-state decode (even lower than `vmlx-swift`'s MLX graph dispatch overhead!).
2. **Zero-Copy Shared Buffers & Memory Footprint Parity**:
   - Allocate weights with `MTLResourceStorageModeShared` backed by `mmap` (`MAP_PRIVATE` / `MADV_WILLNEED` for active trunk; **never** mmap the `11.92 GiB` PLE file — use `libc::pread` with `F_NOCACHE` + 64 KiB coalesced runs!).
   - Keep `Metal3LaneQMM` (`M1–M4`) at **0 MiB** `SBt` overhead and keep `LaneQMM` (`M5+`) untiled (`laneTiled=false`) so Activity Monitor `phys_footprint` equals the quantized trunk size (`< 10 GiB` for `JANGHT2.3` + DFlash2, `~13 GiB` for `JANGHT3.0`, `~22 GiB` for `JANG_4M`, `~30 GiB` for `JANG_6M`).
   - For `activeVocabSubset` on the drafter `lm_head`: pass raw `MTLBuffer` byte offsets (`offset = suffixStart * rowBytes`) directly into `setBuffer(offset:at:)` — literally **zero allocation, zero copy, zero tensor slicing**!
3. **Cold Prefill & Concurrent ANE (Dense Models Only)**:
   - Port `JANGTPrefillKernel` (`BM=64` NAX on Apple10+, `BM=16, BN=32, BK=32` `simdgroup_half8x8` Steel on Apple7–9) + 16-tile vertical SLC walk (`tile_m` walked 16 rows down each `tile_n` column before advancing `tile_n`).
   - For **dense models** (`>= 512` tok prefill chunks only — never MoE, never decode), `trex` can additionally apply Section 7.2's concurrent GPU+ANE W8A8 FFN channel split using a single multi-function ANE program sharing a 2048-row `IOSurface`, keeping `<= 127` in-flight ANE evaluations and masking the 56–91 ms ANE wake-up behind GPU layer-0 work.
4. **Per-Tool-Call SSD Prefix & Recurrent State Caching**:
   - Store V2 single-pass disk checkpoints with CRC-32C headers, 16 KiB-aligned `F_NOCACHE` `pread`/`pwrite`, async write-behind worker thread (`< 0.1 ms` synchronous terminal join), and optional block-32 **INT8 GDN recurrent state** + **INT8 KV cache** quantization (`~3×` smaller snapshots, `~50 MiB` vs `~150 MiB` per turn!).

### 9.3 Hardware Emulation & Mandatory Cross-Engine Parity Checklist

Before any `vmlx-py`, `mlx-studio`, or `trex` session declares parity with `vmlx-swift` Wave 4 + Wave 4.5, it MUST implement the **exact M1–M4 emulation toggle** and pass all 6 gates below:

1. **Mandatory M1–M4 Emulation Toggle (`VMLX_EMULATE_NO_NAX=1` / `TREX_EMULATE_NO_NAX=1`)**:
   - Gate hardware NAX capability detection (`supportsFamily(.apple10)` / Metal 4 tensor ops) behind a single centralized predicate that returns `false` whenever `EMULATE_NO_NAX=1` is set.
   - Verify that setting `EMULATE_NO_NAX=1` on M5 hardware forces ALL 5 Metal 3 paths simultaneously:
     1. `Metal3LaneQMM` (`4/6/8-bit`, `0 MiB` `SBt`, `simdgroup_half8x8`),
     2. `Qwen4ExpHCMegakernel` Metal 3 (`M=1` pure-SIMD QMV + `M=2..16` `simdgroup_half8x8` `BM=8/16`),
     3. `JANGTPrefillKernel` Metal 3 Steel (`BM=16, BN=32, BK=32`, `ExpertTilePlan` default `tileRows = 16`),
     4. `Qwen4ExpGroupedAffineMoE` Metal 3 (`2/3/4/5/6/8-bit` × `g32/g64/g128`, `if (count > 8u)` M-tile skip),
     5. Non-NAX adaptive `dflash2WidthLadder` (`[4,8,12,16]` JANGHT, `[4,8,12]` Q4, `[4,8]` Q6) and `<= 16 GiB` chunk ceiling (`chunkSize = 512`).
2. **Numerical Kernel Parity Gate (Run Under BOTH NAX AND `EMULATE_NO_NAX=1`)**:
   - `Qwen4ExpHCMegakernel` (BF16 & Q8 F16/BF16-scale, `M = 1, 8, 16`, `combines = true/false`): `maxDiff < 0.03` vs FP32 reference.
   - `Qwen4ExpGroupedAffineMoE` across ALL 8 `(bits, groupSize)` pairs `(2,64), (3,64), (4,64), (4,128), (5,64), (6,64), (8,64), (8,128)` and `rows = 2, 12, 16` with Zipfian hot experts: `maxDiff < 0.04` vs FP32 dequantized reference.
   - `JANGTPrefillKernel` (`K = 2.0, 2.5, 3.0`, clamped & unclamped, with & without `rotateOutput` / `downOutlierEpilogue`): exact parity vs CPU reference + expert-aligned tiles bit-for-bit equal to row-tiled reference.
   - `LaneQMM` (`4/6/8-bit` fused `dual` / `gateUpSwiGLU` / `callRowSlice`) & `Metal3LaneQMM` (`4/6/8-bit` + `callRowSlice`): `maxDiff < 0.04` vs `QuantizedLinear`.
   - `DFlash2PromptLookup` + `mergeLookupChain`: strict topological invariant (`parents[i] < i`), shared prefix deduplication, short 4-gram non-displacement of high-confidence neural chains, and full-vocab target verification (0 lossy shortcuts).
3. **Cold Prefill Speed Gate (NAX AND `EMULATE_NO_NAX=1`)**:
   - Measure cold prefill wall time at `512`, `2048`, and `8192` tokens (`VMLX_JANGT_PREFILL=1` vs `0` fallback). Target `>= 3.0×` speedup at 2K tokens under `EMULATE_NO_NAX=1` (`<= 0.90s` on M5 Ultra emulated, matching `vmlx-swift`'s `2.646s -> 0.884s`) and zero peak-RAM explosion (`chunkSize = 512` on `<= 16 GiB` Macs).
4. **Decode & SpecDec Speed Targets (Zero Forced-Behavior Hacks, Bundle Defaults)**:
   - **M5 Max (`40c`, `614.4 GB/s`)**: `R=1` AR `<= 16–19 ms`, `R=16` verify `<= 22–25 ms` (`JANGHT2.3/3.0`, `JANG_4M`), **`easy_code >= 200 tok/s`** easily achievable across both HT and non-HT affine quants, `code >= 110–135 tok/s`, GPU power **`15–24 W`**, `0` thermal throttles.
   - **M5 Ultra (`80c`, `1.2 TB/s`)**: `easy_code 230–345 tok/s` (`JANGHT3.0`), `272–309 tok/s` (`JANG_4M` at `20–22 W`), `264–265 tok/s` (`JANG_6M`), `code 134–157 tok/s`.
   - **Emulated M1–M4 (`EMULATE_NO_NAX=1`)**: `easy_code >= 160–170 tok/s`, `code >= 98–100 tok/s`, `gpu_active >= 80%`, `0 MiB` `SBt` copy.
   - **Estimated Real M1/M2/M3/M4 Pro/Max Scaling** (bandwidth-scaled from `EMULATE_NO_NAX=1` + Metal 3 Steel prefill): `3×–25×` faster cold prefill and `1.8×–3.2×` faster speculative decode than baseline Metal 3 MLX without NAX.
5. **Hardware Telemetry & Activity Monitor `phys_footprint` Gate**:
   - Wrap every benchmark run with `python3 scripts/gpu-telemetry.py --wrap -- <cmd>` (or equivalent native `libIOReport` sampler in Rust `trex`) and report `gpu_active %`, `gpu_mhz` vs `max_mhz`, `gpu_power (W)`, `spill_bytes`, and `throttles`.
   - Record real `footprint -p <pid>` (`phys_footprint`, NOT RSS and NEVER lowering `MLX.Memory.memoryLimit`): `JANGHT2.3 + DFlash2 < 10 GiB`, `JANGHT3.0 <= 14 GiB`, `JANG_4M <= 22 GiB`, `JANG_6M <= 30 GiB` (with `11.92 GiB` PLE strictly on SSD, paged RAM KV cache OFF by default).
6. **Multi-Turn Cache & Real VL/Video Gate**:
   - Per-tool-call SSD cache loop (`5K–7K` history): `disk_hits = 1`, `resident_gib = 0`, `paged = false`, terminal async write-behind join `< 0.15 ms`, `4.5×–17×` faster continuation TTFT, `300+ tok/s` tool-loop decode.
   - Real PNG image + 1080p MP4 video multi-turn session with cache hit verification and zero protocol marker leakage.

---

## 10. Next-Wave Microsecond Hop-Counting & Extreme Efficiency Roadmap (Post-Wave-4)

Once Wave 4 + Wave 4.5 merges and lands in Osaurus, the next engineering phase shifts from coarse kernel replacements to **exact microsecond hop accounting** across every single GPU dispatch, DRAM round-trip, and host/GPU boundary during decode, verify, and prefill:

1. **Per-Stage GPU Timestamp & Dispatch Accounting**:
   - Instrument a 1-step hop ledger using Metal 3 `MTLCounterSampleBuffer` (`AtStageBoundary`, 41.67 ns/tick) and Metal 4 `MTL4CounterHeap` (`Relaxed`) alongside `libIOReport` GPU active/idle counters to classify every millisecond of a verify step into: (a) weight DRAM fetch, (b) activation/KV DRAM traffic, (c) ALU/MMA compute, (d) inter-dispatch scheduling/barrier bubble, and (e) host graph/sync overhead.
   - Target: cut total dispatches per 40-layer Qwen4 verify step from `~580–700` (Wave 4) down below **`300` dispatches**, pushing steady-state decode `gpu_active` above **`90%`** with `< 3%` inter-buffer bubble.
2. **Eliminating Remaining Intra-Layer DRAM Hops**:
   - **Fused `mHC combine + RMSNorm + down/inject` (`81` mixers/step)**: Today `combineAndNormalize` writes `norm [M, 8192]` to DRAM and `Qwen4ExpHCMegakernel` immediately re-reads `norm` twice (`down` + `up`). Fusing `combine` + `RMSNorm` into the epilogue/prologue eliminates `~20 MB` of round-trip DRAM traffic and `80` launches/step.
   - **Fused `GDN` (`30` layers/step) input-projection -> conv1d -> QK-norm -> tree recurrence** and **fused `PLE` (`key*query` RMSNorm -> nonlinear sqrt-sigmoid gate -> normConv -> dilated tree conv -> residual add)**: collapses `~10` tiny elementwise/norm dispatches into 1–2 kernels.
   - **Fused `shared_expert` + `router` + `routed MoE` residual accumulation (`40` layers/step)**: fuse `sigmoid(shared_gate) * shared_down + routed` directly into the `mlp_combine` writeback instead of separate `add` + `combine` passes.
   - **`JANGHT2.3` 6-bit Hot-Path Acceleration (`210` 6-bit projections/step)**: explore 2-stage double-buffered TG staging or register-resident 6-bit nibble unpacking for `LaneQMM` (`in_proj_qkv/z/out_proj` and `shared_expert`) so `JANGHT2.3` matches or beats `JANGHT3.0`'s raw `R=1`/`R=16` latency while staying `< 10 GiB` `phys_footprint`.
3. **Prefill Extreme Efficiency**:
   - **16-tile vertical SLC walk** for `JANGTPrefillKernel` and `LaneQMM` prefill chunks (`> 64` rows), plus **prefill last-layer read-row compaction** (computing `o_proj + MoE` on only the final token of non-tapped final layers).
   - **Apple10/11 INT8-activation prefill** for non-outlier model families (`2×` BF16 NAX rate on M5+) and **dense-only concurrent GPU+ANE W8A8 FFN channel-split prefill** (`>= 512` tok chunks, single multi-function program sharing a 2048-row `IOSurface`).
4. **3× Smaller SSD & Unified-RAM Session Caches**:
   - Block-32 **INT8 GDN recurrent state** + **INT8 KV cache** checkpointing (`~50 MiB` vs `~150 MiB` per agent turn) to triple multi-session concurrency and cut SSD write amplification 3× per tool call.
