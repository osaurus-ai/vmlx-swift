# Apple Silicon (M1–M5) Megakernel Architecture, ISA & Telemetry Engineering Reference

**Date**: 2026-12-05  
**Scope**: Cross-engine internal architecture reference for `vmlx-swift` (Osaurus runtime), `vmlx-py`, `mlx-studio`, and `trex` (Rust Metal engine).  
**Companion Master Handbook (Waves 1–9E, All 5 SpecDec Engines, VL/Audio & Full 20+ Family Matrix)**: [WAVES-1-TO-9-CROSS-RUNTIME-ADAPTATION-HANDBOOK.md](./WAVES-1-TO-9-CROSS-RUNTIME-ADAPTATION-HANDBOOK.md).  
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

---

## 11. Qwen4 Three-Pillar Local Architecture Analysis (Cloud-Batch Design vs Local Apple Silicon)

Qwen4-35B-A3B (`qwen4_exp`) introduces three architectural innovations designed originally for high-batch cloud clusters that create acute local Apple Silicon bottlenecks unless systematically solved in the runtime (`vmlx-swift`, `vmlx-py`, `mlx-studio`, and `trex` Rust):

### 11.1 Pillar 1 — 4-Lane Working Memory (Hyper-Connections / mHC: "240 Tiny Toll Booths" at Batch=1)

- **Architectural Tradeoff**: Hyper-Connections widen the residual highway `4×` (`hcCount = 4`, `4 × 2048 = 8192` wide residual tensor) so layers stop overwriting shared representations, improving reasoning efficiency and reducing wasted tokens. On a cloud GPU at batch `B = 128`, the `8192 -> 128 -> 8192` bottleneck MLP is compute-bound and amortizes cleanly. At **local `batch = 1`**, there are `40` layers × `2` residual sites/layer (`pre-mixer` + `pre-MoE`) + `1` final readout = **`81` mHC mixers** (`~240–320` micro-kernel toll booths per decode token on stock MLX!).
- **How `vmlx-swift` Collapses the 240 Toll Booths (and How `vmlx-py` / `trex` Must Replicate It)**:
  1. **2-Launch `Qwen4ExpHCMegakernel` (`Libraries/MLXVLM/Models/Qwen4Exp.swift`)**: Collapses `down_proj -> SiLU -> up_proj -> Sigmoid -> stream_mean` + `inject_proj` from `7–15` ops/mixer down to **2 kernel launches/mixer** (`162` launches total across all 81 mixers), supporting BOTH BF16 and Q8 (`g64`, F16/BF16 scales) weights on BOTH M5+ NAX (`matmul2d(16,16,64)`) and M1–M4 Metal 3 (`M=1` pure-SIMD QMV; `M=2..16` `simdgroup_half8x8 -> simdgroup_float8x8`).
  2. **Fused Post-Sublayer Combine + Next RMSNorm (`Qwen4ExpHCCombineNorm`)**: Eliminates separate residual-stream writeback and next-site `hc_norm` pass between sublayers.
  3. **Amortizing mHC Toll Booths via SpecDec (`S = 8..16`) & Batched Decode (`B = 2..16`)**: Because mHC weights are bandwidth-bound at `M = 1`, Wave 5 extends `Qwen4ExpHCMegakernel` to any `m = B * S in 1...16` (`B=1` AR, DFlash2 tree `S=12..16`, Native MTP, DSpark, and `BatchEngine` `B=2..16`). Loading the `8192 × 128` mixer weights **once** across `12–16` tokens cuts per-token mHC bandwidth & launch tax by **`~8–12×`**, bringing cloud-batch amortization to single-user Apple Silicon.
  4. **Next-Frontier Dispatch Target (`trex` / Metal 4)**: Fuse `combine -> hc_norm -> mHC down/inject` into a single pass (`~80 -> ~40` dispatches per verify step, removing `~20 MB` of `[M, 8192]` DRAM bounce traffic).

### 11.2 Pillar 2 — 20B Cheat Sheet (Per-Layer Embeddings / N-Gram Table: 11.92 GiB Offloaded to NVMe)

- **Architectural Tradeoff**: A `~20B`-parameter N-Gram lookup table (`11.92 GiB` quantized) offloads rote memorization from the main MoE trunk so the active 3B parameters focus on reasoning. On a cloud host with 1 TB DDR5 CPU RAM, keeping 12 GB resident is trivial; on a local 16 GB / 24 GB / 36 GB Mac, eager RAM loading doubles footprint (`JANGHT2.3` jumps from `~9.5 GiB` to `~21.5 GiB`) and triggers swap death.
- **How `vmlx-swift` Keeps the 11.92 GiB Table Strictly on NVMe at `< 0.2 ms` Effective Cost**:
  1. **Zero-`mmap` Direct NVMe `pread` (`Qwen4ExpNGramTable.swift`)**: Never `mmap` the `11.92 GiB` table into unified memory (macOS Activity Monitor charges mapped file pages and clean-file churn against memory pressure). Use direct `pread` (`F_NOCACHE`) with a strictly bounded `16 MiB` hot-row BF16 cache, deduplicating `(shard, row)` pairs and coalescing sorted runs into `64 KiB` I/O transactions.
  2. **Hidden Async Prefetch Behind Layer 0 (`Qwen4Exp.swift:3864-3958`)**: On speculative linear verify (`S = 2..16`), `deferPLEPrefetch` queues Layer 0 on Metal GPU (`asyncEval`) first so there is zero CPU stall waiting for drafter token readback, then prefetches Layer 1+ PLE rows on CPU concurrently while Metal executes Layer 0. On tree verify (`DFlash2TreeScope`), tree token IDs are already on host so PLE SSD prefetch starts immediately before Layer 0 and completes before `ple_layer_ids = [2]`.
  3. **Proven Footprint**: `JANGHT2.3 + DFlash2` runs at **`9.98 GiB` active / `11 GB` Activity Monitor `phys_footprint`** (`11.92 GiB` PLE strictly on SSD) with zero speed penalty vs resident PLE.
  4. **Porting Contract (`vmlx-py` / `trex`)**: Use `os.pread` / `libc::pread` + `fcntl(fd, F_NOCACHE, 1)` on a 2-thread background pool with `64 KiB` sorted-offset coalescing and a hard `<= 16 MiB` LRU cache cap.

### 11.3 Pillar 3 — Built for 1M Context (Qwen Sparse Attention — QSA: Short-Prompt Overhead Elimination + Long-Context Scaling)

- **Architectural Tradeoff**: QSA's compressed-block indexer (`indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`, `indexer_compress_ratio = 4`, `indexer_budget = 2048`) lets Qwen4 fly on giant 100K–1M token codebases by attending only to the top `2048` relevant KV tokens. On **short prompts (`total <= 2048`)**, however, every token is visible anyway — so paying the indexer's projection, pooling, normalization, RoPE, and top-K overhead is pure tax.
- **Three-Stage QSA Optimization Stack (Zero Lossless Degradation Across Short AND Long Context)**:
  1. **Short-Prompt Key-Only Row Slice (`Qwen4ExpQSARuntime.shortKeyOnly`, Wave 5, `VMLX_QSA_SHORT_KEY_ONLY=0` opt-out)**:
     - `index_qk_proj` has shape `[640, 2048]` (`512` query rows `0..<512` = `80%`, `128` key rows `512..<640` = `20%`).
     - Whenever `total <= 2048` (`indexerBudget`), the 4 query heads are never used. Wave 5 zero-copy slices `index_qk_proj` to **only the 128 key rows `[512 ..< 640]`** via `LaneQuantizedLinear.callRowSlice`, `Metal3QuantizedLinear.callRowSlice`, `QuantizedLinear` slice, or `Linear` slice — **cutting short-prompt QSA indexer projection compute & DRAM by `5×` (`-80%`)** across all 10 QSA layers while still persisting bit-exact `indexerKeys` into `QSAKVCache` so growing past `2048` tokens into 16K–1M context transitions seamlessly!
  2. **Append-Only Derived Pooled-Block Cache (`Qwen4ExpQSARuntime.poolCache`, `VMLX_QSA_POOL_CACHE=0` opt-out)**:
     - Once context exceeds `2048` tokens, completed `ratio = 4` key blocks never change content or RoPE position. Caching normalized/rotated pooled blocks incrementally inside `QSAKVCache` converts per-step indexer work from **`O(context)` to `O(1)`** (only newly completed 4-token blocks are pooled/rotated).
  3. **Fused Sparse-QSA Multi-Row Decode & Tree Attention (`MultiRowDecodeAttention.attendSparseQSA` + `QSAKVCache.compactTreeWindow`)**:
     - Above `2048` tokens, `attendSparseQSA` gathers ONLY the `<= 2048` selected KV positions directly inside the fused multi-row Metal attention kernel for both linear decode and branching DFlash2 trees, keeping decode latency nearly flat from `4K` through `32K+` context!

---

## 12. Wave 5 Architecture: Universal SpecDec, Batching, Fast SSD Reuse, CoreML ANE Hybrid Islands & Sustained Long-Context

### 12.1 Universal SpecDec (`DFlash2`, `DSpark`, `Native MTP`) & `BatchEngine` (`B >= 2`)

Prior to Wave 5, untiled NAX `LaneQMM` and M1–M4 `0 MiB` `Metal3LaneQMM` were installed only inside `DFlash2TokenIterator`, leaving `NativeMTPTokenIterator`, `DSpark`, and `BatchEngine` (`B >= 2`) on slower generic `quantizedMM`. Wave 5 unifies all four lanes:

- **Idempotent Target Installer (`LaneQMM.installForSpeculativeOrBatchedTarget(_:)`, `Libraries/MLXLMCommon/LaneQMM.swift`)**: Called once on demand by `DFlash2TokenIterator`, `NativeMTPTokenIterator`, `TokenIterator.setupDSpark`, and `BatchEngine.stepBatchDecode` (`liveIndices.count >= 2`). Installs untiled NAX `LaneQuantizedLinear` on M5+ (`0` extra weight RAM) and `0 MiB` `SBt` `Metal3QuantizedLinear` on M1–M4 (`VMLX_EMULATE_NO_NAX=1`).
- **Batched `Qwen4ExpHCMegakernel` & `Qwen4ExpFusedAffineMoE` (`B = 2..16, S = 1`)**: Both kernels now accept `[B, 1, H]` batched decode (`m = B * S <= 16`) with zero weight duplication, preserving bit-exact slot-0 vs solo per-row MoE arithmetic.
- **Universal Lossless Active-Vocab Drafter Slicing**:
  - Extended `projectToDraftSubsetLogits` (`[0..<151_936) ∪ [248_000..<vocab)`, `-38.7%` draft `lm_head` DRAM/topK) to **all three SpecDec families**:
    - `DFlash2`: `DFlash2DraftModel.propose(...)` (`useActiveVocabSubset`).
    - `DSpark`: `DFlash2DraftModel.proposeDSpark(...)` + zero-copy `DSparkMarkovHead.bias(previous:prefixCount:suffixStart:)`, plus lossless rolling `DFlash2PromptLookup` (`minMatch = 6`, `VMLX_DSPARK_PROMPT_LOOKUP=0` opt-out) wired into `DSparkDecoder` + AR token recording in `Evaluate.swift`.
    - `Native MTP`: `@TaskLocal NativeMTPDraftVocabScope` in `TokenEmbedderModel.swift`, `NativeMTPTokenIterator.makeDrafts`, and `Qwen4Exp.nativeMTPForward`, remapping subset token IDs back to full-vocab IDs on-graph (`MLX.where(t .>= prefix, t + gap, t)`) while target verification ALWAYS scores the full vocabulary (100% lossless).

### 12.2 Hyper-Efficient Prefix Caching, Zero-Terminal-Wait Write-Behind & Per-Tool-Call SSD Reuse

Agentic coding loops issue 6–20+ sequential tool calls where each turn appends a short tool result (100–600 tokens) to a 2.4K–32K+ growing prefix. Every millisecond of synchronous cache I/O adds directly to terminal wait / TTFT.

| Layer | Mechanism in `vmlx-swift` | Porting Contract (`vmlx-py` / `mlx-studio` / `trex` Rust) |
|---|---|---|
| **End-of-Turn Write Path (Zero Terminal Wait)** | `DiskCache` write-behind queue (`diskPending` in-flight payload reuse, `SafetensorsByteWriter.writeGathered` via `writev` up to `IOV_MAX` segments / `1 GiB` per call, zero-copy strided views for non-contiguous KV slices, multi-threaded SIMD NaN/Inf screening on host bytes) | Keep evaluated cache arrays alive in an in-flight RAM table (`diskPending`) while a background I/O thread writes gathered `writev` buffers + atomic `rename`. If the next tool call arrives before SSD flush completes, serve directly from `diskPending` (`open_after_last_s < 0.15 ms`, zero terminal block!). |
| **Hybrid Strip Boundary Capture** | `hybridStripBoundary` captures a prefix snapshot right before the assistant generation suffix during prefill (`storeCapturedHybridBoundary`) so growing-turn chats and edited-last-turn retries hit SSD without re-deriving recurrent GDN/Mamba state | For hybrid SSM/GDN + attention models, snapshot KV + recurrent state at the canonical pre-suffix token boundary during prefill (before generation suffix tokens mutate recurrent state). |
| **Single-Pass Contiguous Reader (Wave 5)** | `SafetensorsByteWriter.read(from:screenNonFinite:skipScreenKeys:)` (`Libraries/MLXLMCommon/Cache/SafetensorsByteWriter.swift`, opt-out `VMLX_DISK_CACHE_FAST_READ=0`) replaces 3 separate opens + 160–400 lazy MLX `Load` `pread` nodes + CPU-stream `MLX.eval` with: **1 `open(O_RDONLY)` + Darwin `F_RDAHEAD` + bounded `<= 64 MiB` scratch buffer + 4-way parallel `pread` (for spans `>= 8 MiB`) + inline hot-cache multi-threaded SIMD NaN/Inf screening + direct `MLXArray(Data(bytesNoCopy:), shape, dtype:)`** | **Exact byte/algorithm spec for `vmlx-py` / `trex`**: Open once, `fcntl(fd, F_RDAHEAD, 1)`, validate 8-byte LE header length + JSON tensor bounds fail-closed, sort tensors by offset, group into `<= 64 MiB` contiguous spans, read each span with 4-way parallel `pread` (saturating Apple NVMe 7+ GB/s queue depth), run AVX/NEON/SIMD exponent-all-ones NaN/Inf check while lines are hot in L2/SLC (aborting before allocating tensors if corrupt), then construct runtime buffers directly with zero lazy graph nodes. |
| **Block-32 INT8 GDN/SSM Recurrent Compaction (Wave 5)** | `TQDiskSerializer.quantizeSSMBlock32` / `dequantizeSSMBlock32` (`VMLX_DISK_CACHE_INT8_SSM=1`, backwards-compatible deserialization + strict fail-closed `DiskCache.recurrentGeometry` validation) | Quantizes FP32 recurrent states (`slot > 0`, e.g., 30 layers × `[1, 32, 128, 128]` = `60 MiB` on Qwen4, `120–240 MiB` on 122B+ hybrids) along last dim in blocks of 32: `scale = max(|x|) / 127` (FP32, `1.0` where all-zero so zeros stay exact), `q = round(clip(x / scale, -127, 127))` (`int8`). Stored as `mamba_{i}_q8_{s}` (`int8`) + `mamba_{i}_q8s_{s}` (`float32`): **`3.56×` smaller recurrent disk payload** (`4.0 -> 1.125 B/elem`), `~0.53%` Gaussian rel-L2 error, zero FP16 exponent overflow risk, fail-closed on older binaries. |

### 12.3 Public-API Core ML / Apple Neural Engine (ANE) Hybrid Islands (M1–M6)

Inspired by heterogeneous GPU+ANE execution research and verified with live hardware probes on Apple Silicon (both `CoreMLANEHybrid.swift` public API and historical `exp/ane-mtp-draft` M5 Max fabric measurements):

#### Hardware Physics & Exact Dispatch Rules (M1–M6)
1. **Fabric Concurrency Physics (Measured on M5 Max & M5 Ultra)**:
   - ANE streams ~`130 GB/s` effective (INT8/FP16) with `~90–140 µs` dispatch floor (`0.138 ms` for `[2048->2048]` @ `S=16`, `0.296 ms` for Qwen4 `shared_expert` SwiGLU `[2048->512->2048] + sigmoid gate` @ `S=256`).
   - **Compute-bound GPU + ANE overlap**: **0% GPU contention** (ANE runs completely free in parallel with Metal GEMM/prefill!). Live `CoreMLANEIsland` benchmark (`S=256`, Qwen4 `shared_expert` SwiGLU on ANE overlapped with Metal GPU routed compute): **`0.926 ms` GPU-only -> `0.677 ms` GPU+ANE (`1.37×` wall-clock speedup)** with **9/9 ops on `MLNeuralEngineComputeDevice` (`0` GPU, `0` CPU)** and **`0.999951` FP16 cosine parity**!
   - **Bandwidth-bound GPU 4-bit decode + ANE overlap**: GPU slows only `+3.8%` while ANE runs unchanged; however, because GPU reads 2–4 bit weights at `614–1200 GB/s` (`1.05+ T params/s`) while ANE expands 4-bit LUTs at compile time and reads `>= 1 B/param` (`0.13 T params/s`), **NEVER move bandwidth-bound single-user M5 trunk decode onto ANE**.
2. **Where ANE Wins (Cross-Chip Decision Matrix)**:
   - **MoE `shared_expert` SwiGLU & Dense FFN Overlap during Prefill (`S = 256..1024`)**: Static-shape, always-active, compute-bound -> runs concurrently on ANE (`MLComputeUnits.cpuAndNeuralEngine`, zero GPU queue contention) while Metal GPU runs sparse `routed_experts`! Wins on **M1–M5+ AND M6 dual-ANE**.
   - **Speculative Draft Head (`Native MTP` / `DFlash2` / `DSpark`) with Pruned Active Vocab (`32K–152K`)**:
     - On **M1–M4** (where GPU drafting takes `13+ ms` vs ANE `~2–4.5 ms`), offloading the draft head to ANE cuts draft latency `~3×`!
     - On **multi-request `BatchEngine` (`B >= 2`)** on M1–M6, ANE drafts Request B concurrently while Metal GPU verifies Request A, hiding draft latency behind verify!
     - On **single-user M5 Max/Ultra**, GPU `DFlash2` draft is already `~1.0 ms` (faster than CoreML handoff), so single-user M5 stays Metal GPU by default (`VMLX_ACCELERATOR=metal`).
3. **Mandatory CoreML / ANE Authoring Rules (for `vmlx-swift`, `vmlx-py`, `trex`)**:
   - **NCHW `[1, C, 1, S]` 1×1 `conv` layout** in native FP16 (maps directly to ANE MAC array; `S % 32 == 0` ensures 64-byte spatial pitch alignment without stride padding!).
   - **Always verify `MLMultiArray.strides[1]`**: ANE `IOSurface`-backed outputs pad channel stride when `S % 32 != 0`; always check `strideC == seqLen` before fast `memcpy`.
   - **Never call scalar CPU stride-copy on transposed tensors**: Always call `MLX.contiguous(x.transposed(1, 0).asType(.float16))` + `.noCopy` before copying into a reusable `MLMultiArray` (eliminated a `267 ms` host stride-copy trap -> `0.296 ms` ANE!).
   - **FP16 Exact-Integer Ceiling = `2048`**: Any ANE-side `argmax` over vocab `> 2048` MUST split index recovery into two FP16-exact parts (`group64_id < 256` and `local_offset < 64`) or run `argmax` on host/GPU — a flat FP16 index ramp rounds `5214 -> 5216` and drafts corrupt tokens!
   - **Programmatic Hardware & Parity Gate**: Use `MLComputePlan.load(contentsOf:configuration:)` (`aneOps > 0`, `gpuOps == 0`) + `validateParity(minCosine: 0.999)` before admitting any island under `VMLX_ACCELERATOR=auto|ane-coreml`. Keep `VMLX_ACCELERATOR=metal` as the shipping default until per-model live speedups are logged.

### 12.4 Wave 5 Live M5 Max Verification Ledger (`erics-m5-max.local`, 40c, 614.4 GB/s, 128 GB)

All runs executed on an **idle Apple M5 Max (`40c`, `614.4 GB/s`)** with shipped Wave 5 defaults (zero forced-behavior overrides, paged RAM KV cache OFF by default, `11.92 GiB` PLE strictly on SSD):

#### A. Single-Stream DFlash2 + Short-Prompt QSA (`BENCH_SPEED=1`, `max_tokens=300`)

| Model | `prose` | `code` | `easy_code` | `easy_prose` | GPU Power / Clock / Throttles | Notes |
|---|---:|---:|---:|---:|---|---|
| **`Qwen4-35B-A3B-JANG_4M`** (Non-HT Affine) | `72.76` (peak `80.25`) | **`131.42`** (Python `147.84`) | **`252.37`** (Python **`292.00`**, JS `212.74`) | **`399.19`** (peak **`404.31`**) | **`19.34 W`**, `1581 MHz` (max `1620`), `throttles=0` | `R=1` AR `13.68 ms` (`min 13.38 ms`, `74.7` raw AR); `VMLX_QSA_SHORT_KEY_ONLY=1` saves `-0.28..-0.52 ms`/step |
| **`Qwen4-35B-A3B-JANGHT2.3`** (Hadamard/Trellis, `<11 GB` RAM) | `61.80` (peak `64.84`) | **`104.82`** (TS `106.19`) | **`248.77`** (Python `249.42`, JS `248.12`) | **`310.38`** (peak **`411.21`**) | **`16.92 W`**, `1520 MHz`, `throttles=0` | **`+47%` `easy_code`**, **`+88%` `easy_prose`** vs Wave 4 pre-`draftMax=12` (`169.0` / `165.4`) |

#### B. Sustained Long-Context (`20K–38K` Tokens) Cold Prefill + Multi-Turn Decode + SSD Prefix Restore

| Model & Context Span | Cold Prefill (`tok/s`) | SSD Prefix Restore (`prompt_s` / `TTFT`) | Multi-Turn Decode (`tok/s`) | Active / Peak RAM (`GiB`) | Telemetry (`gpu_active`, `MHz`, `W`, `throttles`) |
|---|---|---|---|---|---|
| **`JANGHT2.3` `19.9K -> 21.6K`** (`CL_SYSTEM_TOKENS=16000`, 5 turns) | `19,880 tok` in `10.68 s` (**`1,861 tok/s`**) | `21,600` rest + `41` new: **`0.163 s`** (`TTFT 0.209 s`, **`65.5×` faster**), `open_after=0.17 ms` | **`74.5 -> 101.9 -> 165.9`** (followup `61.5`) | **`10.03–10.49`** active / `11.73` peak | `53.6%`, `1399 MHz`, **`20.90 W`**, `throttles=0` |
| **`JANGHT2.3` `36.7K -> 37.9K`** (`CL_SYSTEM_TOKENS=30000`, 4 turns) | `36,678 tok` in `20.50 s` (**`1,789 tok/s`**) | `37,822` rest + `41` new: **`0.193 s`** (`TTFT 0.267 s`, **`106×` faster**), `open_after=0.17 ms` | **`98.4 -> 111.7`** (followup `71.6`) | **`9.94–10.84`** active / `12.44` peak | `64.9%`, `1404 MHz`, **`27.23 W`**, `throttles=0` |
| **`JANG_4M` `19.9K -> 21.6K`** (`CL_SYSTEM_TOKENS=16000`, 5 turns) | `19,880 tok` in `13.16 s` (**`1,511 tok/s`**) | `21,600` rest + `41` new: **`0.156 s`** (`TTFT 0.193 s`, **`84.4×` faster**), `open_after=0.17 ms` | **`51.9–63.1`** steady | `21.16–21.39` active / `22.97` peak | `50.3%`, `1372 MHz`, **`14.46 W`**, `throttles=0` |

#### C. Per-Tool-Call SSD Prefix Cache A/B (`JANGHT2.3`, `3.6K -> 6.0K` Agentic Loop, `waits = 0`)

- **Single-Pass Contiguous Reader (`VMLX_DISK_CACHE_FAST_READ=1` vs `0`)**: Improves every single disk-restore turn (`loop_1`: `2.551s -> 2.237s`, `loop_2`: `0.566s -> 0.544s`, `loop_final`: `0.452s -> 0.437s`, `loop_followup`: `0.138s -> 0.132s` with `open_after_last_s = 0.09 ms`, `edit_turn2`: `0.170s -> 0.155s` **`-9%`**) with 100% identical outputs.
- **Block-32 INT8 GDN Compaction (`VMLX_DISK_CACHE_INT8_SSM=1`, opt-in)**: Preserves `warm_equals_cold = true` across tool-loop turns (`loop_1..loop_final`), `loop_followup = 0.134 s` (`120.6 tok/s`, `open_after_last_s = 0.09 ms`), while shrinking FP32 recurrent state payloads **`3.56×`** (`4.0 -> 1.125 B/elem`).

#### D. `BatchEngine` (`B=4`, `B=8`), Native MTP & DSpark Empirical Threshold Findings

- **`BatchEngine B=4 & B=8` (`JANG_4M`, NAX & `VMLX_EMULATE_NO_NAX=1`)**: `100%` **`slot 0 vs solo B=1 reference: IDENTICAL ✓` (`39 vs 39` tokens)** across every run; `B=8` batched/serial ratio `0.86` with zero cross-slot mixing.
- **Empirical `LaneQMM` Tile-Width Threshold Gate**: Live A/B on M5 Max proved that forcing untiled NAX `BM=16` `LaneQMM` onto narrow verify widths (`Native MTP` `D1..D3` `M=2..4`, or `MiniMax-M3.1 DSpark` `block=7`) incurs 16-row tile padding (`-4%` on Native MTP, `-15%` on MiniMax-M3.1 DSpark). Wave 5 therefore gates `LaneQMM.installForSpeculativeOrBatchedTarget` strictly to **`width/B >= 8`** (`NativeMTP maxDepth >= 7`, `BatchEngine B >= 8`, `DSpark blockSize >= 12`), while keeping `DSparkPromptLookup` always-on (`+2.12 tok/s` `easy_prose` under M1–M4 emulation) and `NativeMTPDraftVocabScope` gated to `S >= 4`.

#### E. Live M5 Max Public-API CoreML / ANE Hybrid Island & Test Verification (`92/92` NAX + `18/18` M1–M4)

- **`CoreMLANEIsland` on M5 Max (`40c`)**:
  - `MLComputePlan` placement: **`9/9` compute ops on `MLNeuralEngineComputeDevice`** (`0` CPU, `0` Metal GPU).
  - FP16 Parity vs MLX Metal GPU: SwiGLU `shared_expert` (`[2048->512->2048] + sigmoid gate`, `S=256`) **`cosine = 0.999951` (`maxAbs = 0.01562`, `meanAbs = 0.00176`)**; speculative draft projection (`[2048->2048]`, `S=16`) **`cosine = 1.000000` (`maxAbs = 0.00195`)**.
  - Pure ANE hardware compute: **`0.255–0.275 ms`** (`shared_expert` `S=256`) and **`0.186 ms`** (`draft_2048x2048` `S=16`).
  - **Concurrent Metal-GPU + ANE Overlap (`S=256`)**: `0.968 ms` GPU-only -> **`0.600 ms`** GPU+ANE (**`1.61×` speedup** on NAX; **`1.73×` speedup** `1.007 ms -> 0.580 ms` under `VMLX_EMULATE_NO_NAX=1`)!
- **Full Wave 5 Automated Suite on M5 Max**: `92/92` tests across 12 suites (`Qwen4MegaKernelAndTreeTests`, `TQDiskSerializerTests`, `MambaPersistentDiskTests`, `Safetensors`, `RuntimeAcceleration`) + `18/18` under `VMLX_EMULATE_NO_NAX=1` passed (`exit code 0`).

---

## 13. Wave 6 Architecture: Deep Hop-Reduction Metal Fusions (`-190` to `-270` Dispatches/Step)

Guided by the per-stage Hop Ledger (`VMLX_DIAGNOSTICS_STDERR=1 VMLX_QWEN4_EXP_PROFILE_LAYER=0|1|3 VMLX_QWEN4_EXP_PROFILE_SEQUENCE=1|16`) on idle Apple M5 Max (`40c`, `614.4 GB/s`), Wave 6 collapses the dominant non-GEMM dispatch chains across all 30 GDN layers, 40 MoE layers, and 80 mHC residual sites — with **zero extra weight RAM** and **universal gains on M5+ NAX, M1–M4 Metal 3 (`VMLX_EMULATE_NO_NAX=1`), `JANG_4M` affine, and `JANGHT2.3` / `JANGHT3.0` trellis bundles**.

### 13.1 Exact Kernel Specifications & Cross-Engine Porting Contracts (`vmlx-py` / `mlx-studio` / `trex`)

| Fusion | Source Site & Opt-Out | Dispatches Collapsed | Exact Threading, Memory & Rounding Contract (Port Verbatim to `vmlx-py` / `trex`) |
|---|---|---|---|
| **W6.1a — `vmlx_gdn_tree_conv_silu_qknorm`** (`treeConvSiluQKNormKernel`) | `Libraries/MLXVLM/Models/Qwen35.swift` (`GatedDeltaNet.treeForward`), opt-out `VMLX_GDN_FUSED_TREE_CONV_QKNORM=0` | **5 → 1 per GDN layer** (`-120` dispatches/verify step): eliminates `treeConvSiluKernel`, `Qwen4ExpGDNQKNorm`, and **3 hidden contiguous-copy dispatches** that MLX inserted because `split[2]` (`v`) and `groupedNorm[.., ..<Hk, ..]` (`q`/`k`) were strided slices into `vlmGatedDeltaTreeKernel` (`ensureRowContiguous: true`)! | Grid: `((2*Hk + Hv) * threads, W, 1)`, TG: `(threads, 1, 1)` where `threads = ((HEAD_DIM + 127) / 128) * 32` (`32` threads = **1 simdgroup, zero `threadgroup_barrier`s** for `HEAD_DIM = 128`!). Each thread processes 4 contiguous columns of its head `h`: runs causal tree depthwise conv over `windows[w * K + k]`, applies `silu`, **rounds to activation dtype `T` (`T(s)`) before squaring** (`ss += float(vt)^2` — preserves bit-exact parity with `Qwen4ExpGDNQKNorm`). Value heads (`h >= 2*Hk`) write directly to contiguous `v_out[w, vh, :]` and return early (uniform TG branch). Q/K heads compute `inv_rms = precise::rsqrt(simd_sum(ss) / HEAD_DIM + 1e-6f)`, then under `#pragma clang fp contract(off)` / `reassociate(off)` write `T(float(T(float(vt) * inv_rms)) * float(T(scales[q?0:1])))` to **separate contiguous** `q_out [1, W, Hk, D]` and `k_out [1, W, Hk, D]`. |
| **W6.1b — `vmlx_gdn_decode_conv_silu_qknorm`** (`decodeConvSiluQKNormKernel`) | `Libraries/MLXVLM/Models/Qwen35.swift` (`GatedDeltaNet.callAsFunction`, `S == 1, B >= 1`), opt-out `VMLX_GDN_FUSED_DECODE_CONV_QKNORM=0` | **6–8 → 1 per GDN layer** (`-150` to `-210` dispatches per AR / `BatchEngine` step): eliminates `concat([convState, mixedQKV])`, tail slice/copy, `conv1d`, `silu`, `Qwen4ExpGDNQKNorm` (or 4 unfused ops for `B > 1`), and strided `q/k/v` copies. | Grid: `((2*Hk + Hv) * threads, B, 1)`, TG: `(threads, 1, 1)`. Reads each `conv_state[b, k, col]` ONCE into a register, accumulates the depthwise conv FMA **and shifts `cs_val` into `next_conv_state[b, k-1, col]` (for `k > 0`) plus `mixed_qkv[b, col]` into slot `NKEEP - 1` in the same loop**, then applies identical `silu` + `T` rounding + Q/K RMSNorm+scale and outputs 4 contiguous tensors `[q_out, k_out, v_out, next_conv_state]`. |
| **W6.2 — `vmlx_gdn_fused_ba_g`** (`gdnBAGKernel`) | `Libraries/MLXVLM/Models/Qwen35.swift` (`GatedDeltaNet.callAsFunction` + `treeForward` + `gatedDeltaUpdate(precomputedG:)`), opt-out `VMLX_GDN_FUSED_BA_G=0` | **3 → 1 per GDN layer** (`-60` dispatches/step across AR `S=1`, `BatchEngine`, and DFlash2 tree `W=1..32`): replaces dense `in_proj_b(x)` + dense `in_proj_a(x)` + `_vlmCompiledComputeG` (`exp(-exp(a_log) * softplus(a + dt_bias))`), reading `x` once. | Grid: `(32, rows, Hv)`, TG: `(32, 1, 1)` (1 simdgroup per `(row, head)`; `y = rows` keeps all rows of head `hv` hot on the same `wb[hv]`/`wa[hv]` cache lines!). Each lane sweeps `k = lane*4; k < D; k += 128` (4-wide coalesced 256B loads per simdgroup), accumulating `acc_b` and `acc_a` in FP32, then `simd_sum`. Lane 0 rounds `bt = T(acc_b)`, `at = T(acc_a)`, computes `sum_f = DT_IS_F32 ? (float(at)+float(dt_bias[hv])) : float(T(float(at)+float(dt_bias[hv])))`, stable `softplus = max(sum_f, 0) + log(1 + exp(-abs(sum_f)))`, and `g = exp(-exp(float(a_log[hv])) * sp)` (`float32`), emitting `(b_out [B, S, Hv] T, g_out [B, S, Hv] float32)`. Capped at `rows <= 32` so large prefill (`S > 32`) keeps matrix-unit GEMM. |
| **W6.3 — `vmlx_qwen4_fused_shared_gate_sigmoid_add`** (`fusedSharedGateSigmoidAddKernel`) | `Libraries/MLXVLM/Models/Qwen35.swift` (`SparseMoeBlock.callAsFunction`), opt-out `VMLX_MOE_FUSED_SHARED_GATE_ADD=0` | **2 → 1 per MoE layer** (`-40` tiny `[rows, 2048] @ [2048, 1]` matmul launches/step across `W=16` DFlash2 & `BatchEngine`). | Grid: `(256, rows, 1)`, TG: `(256, 1, 1)` (1 TG = 8 simdgroups per row). Phase 1: 256 threads compute `dot(x[r], gate_w)` across `D` (`8` FMAs/thread for `D=2048`), reduce via `simd_sum` + `threadgroup float sg_sums[8]` + second `simd_sum`, broadcast `sig = 1 / (1 + exp(-float(T(total))))` via `shared_sig[0]`. Phase 2: every thread writes `out[r, j] = T(float(routed[r, j]) + float(T(sig * float(shared[r, j]))))`. Capped at `rows <= 64`. |
| **W6.4 — Batched mHC Combine/Norm + GDN QK-Norm + `BatchEngine` MoE Guard + `treeForward` Hadamard Group** | `Qwen4ExpHCCombineNorm.swift`, `Qwen4ExpHCCombine.swift`, `Qwen4ExpGDNQKNorm.swift`, `Qwen4Exp.swift`, `Qwen35.swift` | **Fixes `-10.4 ms/step` `BatchEngine B=2..4` serial MoE trap** + enables fused mHC combine+norm (80×) and GDN QK-norm (30×) for `B >= 2` + wires `hadamardQKVZGroup` into `treeForward`. | `SparseMoeBlock.requiresDecodeEquivalentRows` previously checked `let rows = x.size / x.dim(-1)` instead of `x.dim(0) == 1 && (2...4).contains(x.dim(1))`, accidentally sending `BatchEngine B=2..4` (`[B, 1, H]`) through a serial per-row MoE loop (`160` MoE calls instead of `40`!). Scoping strictly to `x.dim(0) == 1` preserves `NativeMTP` single-batch row-exactness while keeping `BatchEngine` on the batched routed bank. |

### 13.2 Wave 6 Live A/B Verification Ledger (`erics-m5-max.local`, 40c, 614.4 GB/s, 128 GB)

All A/B comparisons were run back-to-back on the **same idle M5 Max Release binary**, toggling only Wave 6 flags (`VMLX_GDN_FUSED_TREE_CONV_QKNORM=0 VMLX_GDN_FUSED_DECODE_CONV_QKNORM=0 VMLX_GDN_FUSED_BA_G=0 VMLX_MOE_FUSED_SHARED_GATE_ADD=0` vs default ON):

#### A. Raw Per-Step Forward Latency (`BENCH_ROWCOST=1` A/B, Idle M5 Max)

| Model | `plain rows=1` (AR) | `exact rows=1` | `plain rows=8` | `exact rows=8` | Notes |
|---|---|---|---|---|---|
| **`JANG_4M`** Wave 5 → **Wave 6** | `13.99 ms` (`min 13.69`) → **`12.62 ms`** (**`min 12.38`**, **`-9.8%`** / **`80.8 tok/s` raw peak**) | `14.85` → **`13.06 ms`** (**`-12.1%`**) | `26.51` → **`24.52 ms`** (**`-7.5%`**) | `33.52` → **`31.48 ms`** (`-6.1%`) | Live pure-AR (`BENCH_SPEED_ARM=ar`) `easy_code` hit **`87.56 tok/s`**! |
| **`JANGHT2.3`** (`<11 GB` RAM) Wave 5 → **Wave 6** | `17.28 ms` (`min 17.09`) → **`14.70 ms`** (**`min 14.45`**, **`-14.9%`** / **`+17.5%` raw AR speedup!**) | `18.11` → **`15.03 ms`** (**`-17.0%`**) | `31.90` → **`30.52 ms`** (`-4.3%`) | `43.24` → **`38.40 ms`** (**`-11.2%`**) | Layer-0 `S=1` Hop Ledger `gdn` dropped `0.312–0.331 ms -> 0.291–0.295 ms` (incl. `~0.10 ms` sync drain). |

#### B. End-to-End `BENCH_SPEED=1` (`DFlash2` Default, Idle M5 Max — NAX & Emulated M1–M4)

| Model & Hardware Path | `prose` | `code` | `easy_code` | `easy_prose` | GPU Power / Clock / Throttles |
|---|---:|---:|---:|---:|---|
| **`JANG_4M` (M5 Max NAX)** Wave 5 (OFF) | `70.99` | `122.74` | `244.90` | `398.66` | — |
| **`JANG_4M` (M5 Max NAX)** **Wave 6 (ON)** | **`79.35–79.90`** (**`+12.6%`**) | **`126.98–127.16`** (**`+3.5%`**) | **`274.79–274.88`** (**`+12.2%`**) | **`408.57`** (**new peak!**) | **`20.23 W`**, `1600 MHz` (`max 1620`), `64.8%` active, **`throttles=0`** |
| **`JANGHT2.3` (`<11 GB`, M5 Max NAX)** Wave 5 (OFF) | `62.52` | `106.43` | `253.38` | `311.70` | — |
| **`JANGHT2.3` (`<11 GB`, M5 Max NAX)** **Wave 6 (ON)** | **`73.62–74.23`** (**`+18.7%`**) | **`131.59–131.67`** (**`+23.7%`** — faster than `JANG_4M` at half the RAM!) | **`246.35–247.89`** | **`339.22–339.48`** (**`+8.9%`**) | **`25.34 W`**, `1586 MHz` (`max 1620`), `61.7%` active, **`throttles=0`** |
| **`JANGHT3.0` (M5 Max NAX)** **Wave 6 (ON)** | **`72.18`** | **`114.29`** | **`211.43`** | **`303.91`** | — |
| **`JANGHT2.3` (Emulated M1–M4, `NO_NAX=1`)** Wave 5 → **Wave 6** | `67.59` → **`76.99`** (**`+13.9%`**) | `109.08` → **`115.18`** (**`+5.6%`**) | `181.48` → **`183.13`** | `192.54` → **`205.38`** (**`+6.7%`**) | All 4 categories improved on Metal 3! |
| **`JANG_4M` (Emulated M1–M4, `NO_NAX=1`)** Wave 5 → **Wave 6** | `73.45` → **`85.04`** (**`+15.8%`**) | `96.55` → `90.74` | `141.26` → **`177.51`** (**`+25.7%`**) | `227.97` → `217.55` | Massive AR/prose & easy_code jump on Metal 3! |

#### C. Multi-Turn Coherency, SSD Prefix Cache (`BENCH_CACHE_LOOP=1`), `BatchEngine B=4/8` & Automated Tests

- **Multi-Turn SSD Prefix Cache (`JANGHT2.3`, `3.6K -> 7.1K`, `BENCH_CACHE_LOOP=1`)**: `warm_equals_cold = true` on **every single turn** (`loop_0`, `loop_1`, `loop_2`, `loop_final`, `loop_followup`, `partial_new_chat`, `edit_turn1`, `edit_turn2`, `edit_turn2_edited`); `loop_followup` restored `7,079` tokens + prefilled `41` new tokens in **`0.129 s`** (`TTFT 0.147 s` vs `2.950 s` cold = **`20.1×` faster**), `open_after_last_s = 0.098 ms`, `97.1 tok/s` decode, **`10.00 GiB` active / `10.87 GiB` peak** (`13.70 W`, `1577 MHz`, `throttles=0`).
- **`BatchEngine` Concurrent Parity (`BENCH_BATCH_B4=1`)**: `100%` **`slot 0 vs solo B=1 reference: IDENTICAL ✓`** across `JANG_4M B=4` (`37 vs 37`), `JANG_4M B=8` (`37 vs 37`), `JANGHT2.3 B=4` (`56 vs 56`), and `JANG_4M B=4` Emulated M1–M4 (`39 vs 39`).
- **Automated Unit Tests on M5 Max**: `45/45` across 5 NAX suites (`Qwen4MegaKernelAndTreeTests`, `Qwen4ExpGDNQKNormTests`, `Qwen4ExpHCCombineNormTests`, `Qwen4ExpHCCombineTests`, `Qwen4ExpQSATests`) + `23/23` under `VMLX_EMULATE_NO_NAX=1` passed (`exit code 0`).

---

## 14. Wave 7: `Qwen35RouterTail` at `S=1` & Agent "Keep Cache in RAM" Per-Tool-Call Zero-Wait Architecture (M1–M4 + M5)

### 14.1 `W7.1` — `Qwen35RouterTail` at `S=1` (`-160` Dispatches/Step) & Empirical `FusedQMV` Threshold Finding

- **`W7.1` (`Libraries/MLXVLM/Models/Qwen35.swift`, `SparseMoeBlock.routerSelection`, opt-out `VMLX_MOE_ROUTER_TAIL_S1=0`)**:
  - At `x.dim(1) == 1` (pure AR decode and `BatchEngine` `B >= 1`), `Qwen35RouterTail` reproduces `softmax + argPartition + takeAlong + sum/div` bit-for-bit in **1 Metal kernel** instead of `Qwen4ExpCompiledMoE.denseRouter`'s 5-dispatch GPU merge sort (`-160` dispatches/step on 40-layer Qwen4-35B, `-192` dispatches/step on 48-layer 512-expert Allosaurus-125B / Qwen3.8-Flash-Next).
  - **Idle M5 Max A/B (`BENCH_ROWCOST=1`, same Release binary, NAX & `VMLX_EMULATE_NO_NAX=1`)**:
    - **`JANGHT2.3` (NAX)**: `exact rows=1` `12.92 -> 12.65 ms` (**`min 11.98 ms` = `83.5 tok/s` pure AR!**), `exact rows=2` `29.86 -> 29.18 ms`, `exact rows=6` `38.43 -> 35.96 ms` (`-2.47 ms`), `exact rows=8` `41.15 -> 38.02 ms` (`-3.13 ms`), `plain rows=1` `12.51 -> 12.39 ms`, `plain rows=2` `29.64 -> 28.90 ms`.
    - **`JANGHT2.3` (M1–M4 Emulated)**: `exact rows=2` `30.69 -> 28.63 ms` (`-2.06 ms`), `exact rows=3` `33.13 -> 29.66 ms` (`-3.47 ms`), `exact rows=4` `35.18 -> 31.63 ms` (`-3.55 ms`), `plain rows=2` `29.57 -> 29.09 ms`, `plain rows=4` `35.17 -> 34.40 ms`.
    - **`JANG_4M` (NAX)**: faster on **every single row** (`exact rows=1` `12.59 -> 12.49 ms`, `exact rows=2` `22.92 -> 22.49 ms`, `plain rows=1` `12.54 -> 12.43 ms`, `plain rows=2` `18.22 -> 17.85 ms`, `plain rows=5..8` `-0.38` to `-0.51 ms`).
- **Empirical `FusedQMV` Rejection (Recorded for `vmlx-py` / `mlx-studio` / `trex` Teams)**:
  - We implemented and A/B-tested zero-weight-copy narrow-row (`M = 1..3`) `FusedQMV.gateUpSwiGLU` (`shared_expert`) and `FusedQMV.dual` (`in_proj_qkv + in_proj_z`, `k_proj + v_proj`).
  - **Empirical result**: MLX's hand-tuned `qmv_fast` beat our generic 1-TG-per-8-rows scalar-loop `FusedQMV` at `M=1` (`+0.07–0.09 ms` regression on NAX, `+0.04–0.15 ms` on M1–M4) and across all rows for `dual` (`+0.06–0.52 ms`), winning only at `M=2..3` NAX `gateUpSwiGLU` (`-0.25` to `-0.48 ms`).
  - **Porting rule**: Never replace MLX `qmv_fast` unless the fused kernel adopts `qmv_fast`'s exact `uint32` packed-word vectorized SIMDgroup layout and is strictly proven faster on BOTH M5 NAX and M1–M4 Metal 3 at `M=1`. `FusedQMV` was reverted cleanly.

---

### 14.2 Agent Advanced "Keep Cache in RAM" (`keepCacheInRAM`) — Per-Tool-Call Zero-Wait RAM + SSD Efficiency (M1–M4 + M5)

#### Root-Cause Audit & Fixes Shipped in Wave 7 (`vmlx-swift`) + Queued for Next `osaurus` Pin PR

Default model loading **always keeps paged RAM & resident RAM OFF** (SSD-only prefix cache with async write-behind, compliant with `AGENTS.md`). When a user explicitly toggles **Agent Settings → General → Advanced Settings → Generation Overrides → "Keep Cache in RAM" = ON** (`keepCacheInRAM = true`), the following five end-to-end fixes guarantee **sub-millisecond in-RAM restore, zero cold prefill after long tool calls, and `< 0.1 ms` terminal wait** — especially on constrained **16–32 GB M1/M2/M3/M4 Macs**:

| Fix ID | Files Changed | Root-Cause Bug Found | Exact Fix & Porting Contract (`vmlx-py` / `mlx-studio` / `trex`) |
|---|---|---|---|
| **RAM-1** | `DiskCache.swift`, `CacheStoreBudget.swift` | `DiskCache._retainResidentLocked` checked `MLX.Memory.activeMemory > 0.92 * Memory.memoryLimit` (allocator bookkeeping against Safe Auto's 70% limit) and executed `_trimResidentLocked(protecting: nil, toBytes: 0)` — silently **wiping ALL resident RAM entries to 0** on tight 16–32 GB M1–M4 Macs running mmap/JANG models! | Replace with real host kernel **`TASK_VM_INFO.phys_footprint` vs `0.90 * physicalMemory`** (`DiskCache.residentRetentionTargetBytes`). Under real physical pressure, shed **oldest LRU turns first** while **protecting the newest active post-tool-call tip**; refuse retention only if even evicting all older entries still exceeds 90% physical RAM. Also refresh resident LRU timestamp on `DiskCache.store` validated-file skips so hot system/tool roots aren't evicted during long tool chains. |
| **RAM-2** | `CacheCoordinator.swift`, `CacheHelpers.swift`, `BatchEngine.swift`, `DFlash2TokenIterator.swift` | For hybrid/rotating/paged-incompatible models with `keepCacheInRAM = true`, `CacheCoordinator` uses `usesExactBoundaryResidentRAMTier` and skips `pagedCache`, yet `self.pagedCache` remained non-nil. `storeCapturedHybridBoundary` (`CacheHelpers.swift:77`) and `BatchEngine.canDeferAppendOnlyCheckpoint` (`BatchEngine.swift:2632`) gated on `pagedCache == nil`, **silently disabling early prefill-boundary spill** (doubling live KV RAM during long tool calls + stalling terminal wait!), while `DFlash2TokenIterator` needlessly extracted `perLayerData` + `ssmStates` only for `storeAfterGeneration` to discard them. | Expose `CacheCoordinator.usesPagedTier = (pagedCache != nil && !isPagedIncompatible && !usesExactBoundaryResidentRAMTier)` and gate `storeCapturedHybridBoundary`, `canDeferAppendOnlyCheckpoint`, and `DFlash2TokenIterator.needsPaged` on `usesPagedTier`. |
| **RAM-3** | `ExactBoundaryMemoryStore.swift` (NEW), `CacheCoordinator.swift` | When a user disabled SSD disk caching (`enableDiskCache == false`, e.g. to prevent SSD wear on a 256 GB M1/M2 MacBook) while toggling `Keep Cache in RAM = ON`, `diskCache == nil` caused `usesExactBoundaryResidentRAMTier == false`, leaving hybrid/rotating/DSV4/ERNIE/ZAYA models with **zero in-RAM caching** (100% cold prefill every turn!). | Add pure in-RAM LRU `ExactBoundaryMemoryStore` instantiated ONLY when `diskCache == nil && residentEntryBytes > 0`, honoring the exact same `phys_footprint` headroom guard, `CacheDetail.memory` telemetry, early hybrid spill, and `releaseVolatile()` cleanup with **zero SSD I/O or SQLite overhead**. |
| **RAM-4** | `Evaluate.swift`, `NativeMTPTokenIterator.swift`, `Qwen2.swift`, `Qwen3.swift`, `Qwen3MoE.swift` | (a) `TokenIterator` and `NativeMTPTokenIterator` ran a redundant full-KV GPU deep copy (`cache.map { $0.copy() }` = `x * 1` across every layer) on the final post-answer/post-tool-call store right before the iterator exited — spiking peak RAM and terminal wait on 16–32 GB M1–M4 Macs. (b) Non-whitelisted models dropped post-tool-call KV state on every tool call (`includeGeneratedBoundary == false`), forcing full re-prefill of 500–2,000-token tool calls on Turn 2. | (a) Track `ownsCache = (cache == nil)` on `TokenIterator` and `NativeMTPTokenIterator`; hand off iterator-owned `cache` directly (`ownsSnapshot: ownsCache`) with zero full-KV GPU copy at turn end. (b) Conform `Qwen2Model`, `Qwen3Model`, and `Qwen3MoEModel` to `ToolCallTurnBoundaryModel`, and add `pagedOnly: Bool` on `CacheCoordinator.storeAfterGeneration` so ALL other trimmable models store incremental block-shared post-tool-call KV blocks into `pagedCache` RAM when `Keep Cache in RAM` is ON (**zero speculative SSD writes, zero re-prefill of long tool calls**). |
| **RAM-5** | `OsaurusCore/Services/ModelRuntime.swift` (queued for next `osaurus` pin PR) | Housekeeping `.background` calls (title generation, follow-up suggestions, `SessionStateExtraction`, memory distillation) pass `keepCacheInRAM: nil`, causing `prepareContainer` to tear down `BatchEngine` and replace an active interactive agent's RAM `CacheCoordinator` with an empty SSD-only coordinator between turns! | When `intent == .background && keepCacheInRAM == nil` on an already-resident model, **preserve** the active interactive holder's `CacheCoordinator` and `BatchEngine` untouched (`.auxiliary` prompts never persist boundaries anyway). |

#### Wave 7 Live Verification (`erics-m5-max.local`)

- **Automated Tests**: **`42/42` NAX** (`DiskCacheResidentEntryTests` including 4 new tests covering 16 GB M1–M4 `phys_footprint` retention + LRU trim, pure RAM-only hybrid mode with `enableDiskCache=false`, early hybrid spill with `Keep Cache in RAM = ON`, and `pagedOnly` post-tool-call RAM blocks + `StreamingLatencyAndCachePerfTests` + `Qwen4MegaKernelAndTreeTests`) + **`38/38` Emulated M1–M4 (`VMLX_EMULATE_NO_NAX=1`)** passed (`exit code 0`).
- **Live `BENCH_CACHE_LOOP=1` A/B (`Qwen4-35B-A3B-UNCENSORED-JANGHT2.3`, `waits=0`, 3.6K → 5.4K tool loop)**:
  - **5/5 turns bit-for-bit identical** (`text_sha` matches on every turn between `w7_ssd_only` and `w7_ram_resident`).
  - `w7_ssd_only` (`VMLX_RESIDENT_CACHE_GB=0`): `resident_entries = 0`, `resident_gib = 0.00`; `loop_1` `TTFT 2.374 s`, `loop_followup` `TTFT 0.147 s` (`wall 0.381 s`), `open_after_last_s = 0.103 ms`.
  - `w7_ram_resident` (`VMLX_RESIDENT_CACHE_GB=4`): `resident_entries = 1..5`, `resident_gib = 0.996 GiB`; faster on **every single turn**: `loop_1` `TTFT 2.220 s` (`-154 ms`), `loop_2` `wall 0.581 s` (`-32 ms`), `loop_final` `wall 0.518 s` (`-21 ms`), `loop_followup` `TTFT 0.128 s` (**`17.5×` faster than cold `2.239 s`**), `wall 0.343 s` (**`-10%`**), `open_after_last_s = 0.098 ms` (`98 µs`).
- **`BatchEngine B=4` (`JANGHT2.3`)**: `slot 0 (B=4) vs solo B=1 reference: IDENTICAL ✓ (58 vs 58 tokens)`.

---

## 15. Wave 8+ Master Roadmap: 128 GB-Class Fleet + `Qwen3.8-27B` DFlash2 + Older M1–M4 Decode & Cold Prefill

Audited directly against the live `vmlx-swift` codebase for all 128 GB-fitting bundles on `erics-m5-max.local` (`Allosaurus-v0.1-125B-A6B-JANGH2` 88 GB, `Qwen3.8-Flash-Next-JANGH4` 126 GB, `Qwen3.8-27B-JANG_4D` 25 GB / `JANGH2` 18 GB + `dflash2/`, `Ornith-1.5-122B-JANGH2` 41 GB, `MiniMax-M3.1-Flash-JANGHT1.9` 96 GB, `GLM-5.3-Flash-JANGHT2.4` 94 GB, `Nemotron-3.5-Super-VL-120B-A12B-JANG_4M` 69 GB, and `DeepSeek-V4` / `V4.1`), plus **strict M1–M4 Metal 3 & default SSD-cache / terminal-wait parity**:

| Wave / Track | Target Bottleneck (Exact Source Sites) | Affected Models (M5 Max + M1–M4) | Expected Speedup |
|---|---|---|---|
| **W8.1 — Native MTP Donation + Prefetch Fix** | Replace `NativeMTPCacheCheckpoint` (`x * 1` deep copy breaking buffer donation every cycle) with O(1) `SpeculativeCacheListCheckpoint` (+ `QSAKVCache` conformance); reuse dedicated prefetch stream; lift `deferPLEPrefetch` lockout (`Qwen4Exp.swift:3939`) & inline `verifyEarlySubmit` stalls (`:3911`); remove `verifyPrefetchMaxContext = 2048` cliff. | **Allosaurus 125B**, **Qwen3.8-Flash-Next**, **Ornith 122B**, **Nemotron-H 120B** | **+25–60% Native MTP decode** at `2K–32K+` ctx (M5 + M1–M4) |
| **W8.2 — JANGHT Fast Decode Generalization & Default-On** | Generalize `JANGTFastDecode` beyond hardcoded `2048x512` (`JANGTRoutedExpertLayer.swift:378, 426, 462`), enable by default (`JANGTFastDecode.swift:26`, `MiniMaxM3FusedDecode.swift:37`), and relax `downParallel` `slots >= 8` guard (`JANGTKernels.swift:733`, `JANGHWeightedDownKernel.swift:238`) to `slots >= 4`. | **MiniMax-M3.1-JANGHT1.9**, **GLM-5.3-JANGHT2.4**, **DeepSeek-V4.1 JANGHT**, **Qwen4 JANGHT2.3/3.0** | **+20–35% decode** (`-4` to `-9 ms/tok`, M5 + M1–M4!) |
| **W8.3 — Wave 6/7 Fleet Wiring + QSA Sparse MTP Verify + `Qwen3.8-27B` DFlash2** | Pass `fuseQKNormalization: true` in `Qwen35Language.DecoderLayer` (fixes **Ornith-122B** + **Qwen3.8-27B** 48L GDN bypass, `-216` to `-336` dispatches/step!); route Native MTP verify `S=2..8` through `packActiveKernel` + `MultiRowDecodeAttention.attendSparseQSA` (fixes O(N) dense 2-row QSA SDPA) + batched `Qwen35RouterTail` (`E=512, K=10` parallel 4-SG top-K, eliminates `240` serial GPU merge sorts/verify) + `fuseHCCombineNorm`/`fuseGDNQKNorm` under `recordPrefixCommitStates`; enable `fusedSharedGateSigmoidAdd` by default; wire `SigmoidRouterKernels` on `MiniMax-M3.1`. | **Qwen3.8-27B DFlash2** (JANG_4D & JANGH2, M1–M4 + M5!), **Allosaurus 125B**, **Qwen3.8-Flash-Next**, **Ornith 122B**, **MiniMax-M3.1** | **+10–25% AR / DFlash2**, **+30–80% Native MTP verify** at `8K–64K+` ctx |
| **W8.4 — Chunk-64 WY Matrix Prefill for GDN, KDA & Mamba-2** | Replace scalar `for (t = 0; t < T)` loops in `vlmGatedDeltaKernel` (`Qwen35.swift:880`) & `kdaKernel` (`KDADelta.swift:50`) with chunk-64 WY matrix prefill (NAX `matmul2d` on M5, `simdgroup_half8x8 -> float` Steel on M1–M4); shrink Mamba-2 `ssmAttn` `step 256 -> 64` + fuse `segsum/exp/tril` (`SSM.swift:131`). | **Qwen3.8-27B (48L GDN)**, **Qwen4-35B**, **Allosaurus 125B**, **Qwen3.8-Flash-Next**, **Ornith 122B**, **GLM-5.3 (34L KDA)**, **Nemotron-3.5-Super (40L Mamba2)** | **10–15× linear-attn prefill / +25–45% end-to-end cold prefill** (M5 + M1–M4!) |
| **W8.5 — JANGH2/H4 Routed Prefill/Decode + M1–M4 FP16 Steel + Nemotron `relu2` MoE** | Wire `ExpertTilePlan` (`BM=16, WM=1, WN=2` adaptive) + 16-tile vertical SLC walk + single `argSort`+`invertPermutation` in `JANGHRoutedDecodeBlock`/`JANGHPrefillKernel`/`JANGTPrefillKernel`; port fused `BM=16` FP16 Steel prefill to `JANGH` (fixes M1/M2 BF16 MMA emulation!); eliminate `JANGH4` `LV[16]` thread-private stack LUT spill & `H=640` 75% lane waste; fuse `NemotronH` BF16-read/FP32-accum router (`320 -> 160 MB/tok`) + `relu2` MoE. | **Allosaurus-125B-JANGH2**, **Qwen3.8-Flash-Next-JANGH4**, **Qwen3.8-27B-JANGH2**, **Ornith-122B-JANGH2**, **Nemotron-120B-JANG_4M** | **+20–35% prefill (M5) / +40–60% (M1–M4)**; **+10–25% decode** |
| **W8.6 — DeepSeek-V4.1 NAX/Metal-3 Slab Attention + Indexer + `DSparkV41` + `S>16` mHC Prefill** | Enable `DSV41IndexedAttentionNAX.attendSlab` by default on M5 + Metal-3 tiled 4-bit slab prefill for M1–M4; wire `DeepseekV41MPPIndexScores.decodeIndexScores` (`L=1..8`); keep `DSparkV41` `markovHeadT` in BF16 (`660 -> 330 MB` or top-K), fuse draft attn/mHC/MoE, set `commitsAnyPrefix = true`; extend `Qwen4ExpHCMegakernel` to tiled `S > 16` prefill (`-28 GB` DRAM spill at `S=2048`) and enable `MHCFusedDecode` on `DeepseekV4`. | **DeepSeek-V4 / V4.1**, **Allosaurus 125B**, **Qwen3.8-Flash-Next**, **Qwen4-35B** | **2.0–3.5× DSV4.1 cold prefill**, **+20–45% DSV4.1 decode/dSpark**, **+10–15% Qwen4Exp cold prefill** |
| **Backlog (Much Later)** | Controlled RAM-matched (same Activity Monitor `phys_footprint` GB) speed + quality (MMLU `reasoning=high` selected question bank) head-to-head parity against external comparison engine locally on `erics-m5-max.local`. | Full quant-tier parity matrix | Validation & regression gate |

---

## 16. Multi-Batch Concurrency (`B = 2..16+`) Sustained Scaling Architecture (`vmlx-swift` + `osaurus` + Porting Spec for `vmlx-py` / `mlx-studio` / `trex`)

On Apple Silicon unified memory (`400–614 GB/s` M3–M5 Max, `800+ GB/s` Ultra), `B = 1` decode is almost 100% weight-bandwidth bound (~1 FLOP/B). Scaling from `B = 1 -> 16` should amortize weight reads `8–14×` (dense) and `4–9×` (MoE), delivering **`4×–10×` aggregate tok/s** with minimal per-slot latency degradation. Full source audit across `vmlx-swift` and `osaurus` identified four stacked walls blocking that scaling today — every fix below applies to **both M5+ NAX (Metal 4 `matmul2d`) and older M1–M4 Metal 3 (`simdgroup_half8x8` / `simdgroup_float8x8`)**:

### 16.1 Wall 1 — Hard `B = 1` Serializers Before `BatchEngine` Even Batches (`P0.1`, `P0.4`)

| Bottleneck | Exact Source Sites | Failure Mode Today | Clean-Room Fix & Porting Contract |
|---|---|---|---|
| **DFlash2 / dSpark solo lease** | `osaurus`: `MLXBatchAdapter.swift:1081-1083, 1735, 2169` | `requiresSoloLease` returns `true` for ANY DFlash2/dSpark model even when `maxBatchSize = 8..16`, serializing all requests to `B = 1` across `prepareInput`, `generate`, AND post-turn SSD save. | Restrict `requiresSoloLease` strictly to `maxBatchSize == 1`; move SSD save out of the solo gate. |
| **Solo fast-path starvation / cancellation** | `vmlx-swift`: `BatchEngine.swift:579-582, 711-782, 1182, 1568` | When slot 1 runs `startSoloFastPath`, concurrent `NativeMTP`/`Uno` requests are **immediately cancelled**, while concurrent `DFlash2`/AR requests starve in `waitQueue` until slot 1 finishes. | Add **live solo-to-batch handoff**: set `promoteSoloToBatch = true` on 2nd arrival; at the top of the next solo verify/decode commit boundary, transfer the live `BatchSlot` (cache, sampler, continuation) into `activeSlots` and enter `ensureLoopRunning()` with zero lost tokens or cancellations. Optional `B = 2..4` batched SpecDec while `B * (K + 1) <= 16`. |
| **`Qwen4Exp` hard `B = 1` clamp** | `Qwen4Exp.swift:2499, 2730, 2911, 3342, 3411, 3668, 3904, 4095`; `BatchArraysCache.swift:69`; `BatchEngine.swift:3483` | `maximumSupportedDecodeBatchSize = 1`; `BatchArraysCache` traps on `numSlots > 2` (6-slot PLE `MambaCache`); no `BatchQSAKVCache`; scalar RoPE offset corrupts skewed lengths; `dilatedConvKernel` & QSA masks gated `B == 1`. | Generalize `BatchArraysCache` to arbitrary `numSlots` + `pleHostHistory`; add `BatchQSAKVCache` exposing per-slot `offsetArray`; index `b = tg.z` in `dilatedConvKernel` & QSA mask/gate kernels; pass `[B]` host token IDs from `BatchEngine` into `ple.prefetch` (eliminating `inputIds.asArray` sync!). |

### 16.2 Wall 2 — Per-Step `O(B·L)` KV/SSM Full-History Copies, HoL Blocking & Missing CPU-GPU Overlap (`P0.2`, `P0.3`, `P1.1`)

| Bottleneck | Exact Source Sites | Measured / Calculated Cost | Clean-Room Fix (NAX + M1–M4 Metal 3) |
|---|---|---|---|
| **`BatchKVCache` full-history pad+concat** | `BatchKVCache.swift:92-122`; `BatchMask.swift:44-115`; `MultiRowDecodeAttention.swift:75` | At `B = 8, L = 4096, Hkv = 8, D = 256` BF16: **536 MB/layer** copied every step (**8.6 GB/step** on 16L hybrid = `-15 to -21 ms/step`; **34.3 GB/step** on 64L dense!). Skewed batches waste `32×` attention BW on padded slots. | **`PagedBatchKVCache` + `BatchedPagedDecodeAttention`**: flat pool `[numPages, Hkv, pageSize, D]` + `page_table[B, maxPages]` + `seq_lens[B]`. Single scatter kernel writes only `B` tokens (~32 KB/layer); split-K paged GQA kernel exits at each slot's exact `seq_lens[b]` (NAX `matmul2d(16, 32, D)` for `G >= 8`, Metal 3 `simdgroup_half8x8` / SIMD-lane dot for M1–M4). |
| **`BatchArraysCache` per-step concat+split** | `BatchArraysCache.swift:88-98, 104-124` | Copies+splits all `B` recurrent GDN/Mamba states every step (~2 GB/step across 48L GDN = **`3–5 ms/step`**). | **`SlotIndexedArraysCache`**: persistent `[maxBatchSize, ...]` state pool with `[B]` `activeSlotIndices` passed directly into `vlmGatedDeltaKernel` & `fusedDecodeConvSiluQKNorm` -> **0 MB/step copy**. |
| **Whole-prompt HoL blocking + sync `finishSlot`** | `BatchEngine.swift:1863-1871, 2123-3084, 3556-3568, 3659-3820` | New 8K prompt freezes all `B - 1` active decode slots for 1–6 s; `finishSlot` runs disk save + SSM re-derivation + `Memory.clearCache()` synchronously inside `stepBatchDecode`. | **Chunked prefill interleaving** (`512–1024` tokens / 30–50 ms budget per tick) + off-actor `coordinator.fetch` + detached async `finishSlot` persistence + high-watermark-only `Memory.clearCache()`. |
| **Zero CPU-GPU overlap + per-step reflection** | `BatchEngine.swift:1892, 3489-3572, 3582-3637` | Sync `token.item()` drains GPU before step `t+1` is built (**1.5–4.0 ms/step** GPU idle); `String(reflecting:)` runs `B × L` times/step (`1024` allocs at `B=16`); `maybeCompressSlotCache` runs `2× B × L` checks even when `.none`. | **1-step `asyncEval` double-buffering** (mirroring `TokenIterator` in `Evaluate.swift:3803-3833`); cache `slot.compatibilityKey` on admission only; skip `maybeCompressSlotCache` when `.none`; compiled fixed-bucket decode (`B ∈ {1,2,4,8,16}`) once paged/slot-indexed shapes are fixed. |

### 16.3 Wall 3 — MoE & Quantized-Linear Weight-Reuse Cliffs + Shared-Prefix Cascade (`P1.2`, `P1.3`, `P1.4`, `P1.5`, `P2.1`)

- **Affine MoE (`Qwen4ExpFusedAffineMoE.swift:450`, `Qwen4ExpGroupedAffineMoE.swift:598`, `MoEExpertBucketizer.swift:161`, `SwitchLayers.swift:221, 600`)**:
  - Enable `Qwen4ExpGroupedAffineMoE` for **`isBatchedDecode`** (not only `isSpeculativeDFlash2`), lower `rows >= 12 -> rows >= 4`, activate existing `m3PairSource`/`m3DownSource` on M1–M4 Metal 3, add register-shared multi-row QMV for `count <= 3` buckets (100% weight reuse even at `B = 2, 4` without 16-row NAX padding waste!), stride `MoEExpertBucketizer` past `pairs = 256`, and replace `SwitchLayers`'s 2nd `argSort` with O(N) `invertPermutation`.
- **JANGT & JANGH MoE (`JANGTRoutedExpertLayer.swift:63, 378, 384`, `JANGHRoutedDecodeBlock.swift:55`, `JANGTKernels.swift:733`, `JANGHSelectedRoutedExpertLayer.swift:70`)**:
  - Remove hardcoded `2048×512` `qwen4FastAllowed` gate; enable parameterized `JANGTGroupedVerifyKernel` by default at `B >= 4` (NAX + M1–M4 Metal 3, chunked past `rows = 16`!).
  - Raise `JANGHRoutedDecodeBlock` 64-row prefill cliff from `indices.size >= 64` (`B = 7..8` -> 97% padding waste!) to `indices.size >= 512` (or `avgTokensPerExpert >= 8`), bridging `B = 2..32` with a bucketized `JANGHGroupedDecodeKernel` (register-shared codebook decode for `count <= 3`, 16-row NAX / Metal 3 Steel for `count >= 4`).
  - Fix `JANGHSelectedRoutedExpertLayer` (`:70-87`) for `B > 1` (take union of active experts across `B` tokens once per layer, no per-layer bank rebuild or sync `eval`).
- **`LaneQMM` / `Metal3LaneQMM` & `Qwen35` (`BatchEngine.swift:3433`, `Metal3LaneQMM.swift:422`, `Qwen35.swift:619, 681, 1206, 4020`, `Qwen4Exp.swift:1756, 3244`)**:
  - Install `LaneQMM`/`Metal3LaneQMM` at `BatchEngine.init` (never mid-decode at `B >= 8`, which caused multi-second live stalls and missed `B = 2..7`!); add `grid.y` M-tiling to `Metal3LaneQMM` (lifts `m <= 16` cap); add `|| q is Metal3QuantizedLinear` in `Qwen35.swift:4020`; exclude `attn/mlp_hyper_connection` from `LaneQMM.readsRawPackedWeight`; flatten `B * S` in `Qwen4ExpCompiledMoE` shared expert (`Qwen35.swift:619, 681`) and `useSharedXSum` (`Qwen4Exp.swift:3244`); add F32 template to `Qwen35RouterTail` (`:1206`); register-tile `fusedBAG` across `B_tile = 8`.
- **Shared-Prefix Prefill Coalescing & Two-Stage Cascade Attention (`BatchEngine.swift:2998`)**:
  - Detect common prefix (`L_lcp >= 256`) across queued/in-flight slots, prefill once into ref-counted shared KV pages, and execute **Stage 1 (Shared Prefix GEMM over `B × G` queries reading shared KV ONCE)** + **Stage 2 (Unique Suffix paged decode)** merged via exact log-sum-exp (`4×–8×` faster multi-agent `spawn_batch` TTFT + `-4 to -15 ms/step` long-prefix batched decode!).

### 16.4 Wall 4 — Osaurus Host Contention & Silent Teardowns (`P3.1`, `P3.2`, `P3.3`)

- **P3.1 / Bug O1 (`OsaurusCore/Services/ModelRuntime.swift:5048-5092`)**: Background/auxiliary calls (`ChatTitleService`, `FollowUpSuggestionService`, `SessionStateExtraction`) pass `keepCacheInRAM: nil` / `mtp: nil`, causing `prepareContainer` to drain all active batch slots, call `shutdownEngine`, wipe the active agent's resident RAM KV cache, or even `strictEvict` model weights! **Fix**: Never reconfigure cache settings or evict/reload MTP on `intent == .background` / auxiliary requests when `modelCache[name]` is already resident.
- **P3.2 (`MetalGate.swift:127-136`, `MLXBatchAdapter.swift:1779..2069`)**: Foreign waiters (`embed`, `pii`, `decision`) trigger anti-starvation draining `B = 8 -> 0` repeatedly during agent tool loops. **Fix**: Run lightweight CPU/CoreML embedders & PII off `MetalGate`; add `BatchEngine.pauseBetweenSteps()` (~10–20 ms step-boundary yield) for MLX-Metal embedders so active batches stay resident; merge `MLXBatchAdapter`'s double `enterGeneration` gap into one continuous lease.
- **P3.3 (`MLXBatchAdapter.swift:1882, 1995, 2587-2730`, `BatchEngine.swift:429`)**: Move CPU image decode, template rendering, BPE tokenization, and schema compilation off `ModelContainer`'s `SerialAccessContainer` (parallel across concurrent burst submits!) and remove `MainActor.run` hops; drop `initialAdmissionCoalescingNanos` from `25 ms` to `0–2 ms` once chunked prefill lands.

---

## 17. Long-Context Multi-Turn Scaling up to 1M Tokens (`32K -> 1M`) — Decode, Cold Prefill, DFlash2 & Incremental SSD/RAM Prefix Caching

Full source & bundle `config.json` audit of scaling `Qwen3.8-27B`, `Qwen4-35B-A3B`, `Allosaurus-125B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1`, and DFlash2 drafters from `32K -> 1M` tokens:

### 17.1 Exact Resident Cache Memory Math (`32K` to `1M` Tokens)

| Model | Cache Mode | `32K` | `128K` | `256K` | `512K` | `1M` (`1024K`) |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen3.8-27B`** (16 Full Attn `64 KiB/tok` + 48 GDN `147 MiB`) | BF16 (`KVCacheSimple`) | 2.14 GiB | 8.14 GiB | 16.14 GiB | 32.14 GiB | **64.14 GiB** |
| | Current `TurboQuantKVCache` (**2.2× BUG!**) | 4.54 GiB | 17.74 GiB | 35.34 GiB | 70.54 GiB | **140.94 GiB** |
| | Target Q4 (`g64`) / Fused 3.5-bit TQ | 0.60–0.71 GiB | 1.98–2.39 GiB | 3.82–4.64 GiB | 7.50–9.14 GiB | **14.86–18.14 GiB** |
| **`Qwen4-35B-A3B`** (10 QSA `23.1 KiB/tok` + 30 GDN `62 MiB`) | BF16 (`QSAKVCache` + idx) | 0.78 GiB | 2.95 GiB | 5.84 GiB | 11.62 GiB | **23.19 GiB** |
| | Target Q4 KV + dropped cold raw idx (`pooled` INT8) | 0.25 GiB | 0.81 GiB | 1.56 GiB | 3.06 GiB | **6.06 GiB** |
| **`Allosaurus-125B` / `Qwen3.8-Flash-Next`** (12 QSA `27.8 KiB/tok` + 36 GDN `110 MiB`) | BF16 (`QSAKVCache` + idx) | 0.97 GiB | 3.58 GiB | 7.05 GiB | 13.98 GiB | **27.86 GiB** |
| | Target Q4 KV + dropped cold raw idx (`pooled` INT8) | 0.34 GiB | 1.01 GiB | 1.91 GiB | 3.71 GiB | **7.31 GiB** |
| **`DeepSeek-V4.1`** (40 SWA-128 `5 MiB` + 4 shared Q4 pools `0.88 KiB/tok`) | Native 4-bit g64 shared pools | 0.03 GiB | 0.11 GiB | 0.22 GiB | 0.44 GiB | **0.88 GiB** |

### 17.2 Seven `O(N)` / `O(N²)` Scaling Cliffs Identified & Clean-Room Fixes

| ID | Root Cause (Exact File & Line) | Cliff Impact at `128K–1M` | Clean-Room Fix (`vmlx-swift` + Porting Contract for `vmlx-py` / `mlx-studio` / `trex`) |
|---|---|---|---|
| **LC-1** | **Linear `step = 256` KV & indexer growth + unused `reserveRows`** (`KVCache.swift:590, 607, 637-650, 929-939, 1455`; `TurboQuantKVCache.swift:107`) | **22–62.5 TB** wasted KV copy during 1M prefill + **2× transient KV RAM OOM spike** + multi-GB stall every 256 decode tokens. | Wire `reserveRows(until: totalPromptTokens)` on all prefill entrypoints (`Evaluate.swift:2620`, `DFlash2TokenIterator.swift:1087`, `NativeMTPTokenIterator`, `Qwen35`/`Qwen4Exp`); switch to geometric-then-capped growth (`min(cap * 2, cap + 16384)`) and 4096-token paged slabs for `>= 128K`. |
| **LC-2** | **Materialized `[T_chunk, offset + T_chunk]` bool causal masks** (`KVCache.swift:441-443`; `MLXVLM/Models/Qwen35.swift:4736, 4785`) | Allocates **512 MB–2.05 GB** bool mask per chunk at 1M and defeats FlashAttention `.causal` skip (**~4 TB** wasted mask reads/1M prefill!). | Return `.causal` in `BaseKVCache.makeMask` whenever `windowSize == nil && !returnArray` (MLX SDPA `.causal` is already bottom-right aligned for `offset > 0`!); drop `returnArray: true` in `Qwen35.swift:4736, 4785`. |
| **LC-3** | **Non-tree QSA verify (`S = 2..16`) falls back to `O(N)` dense SDPA + `verifyPrefetch` gated off at `ctx > 2048` + single-TG `packActiveKernel`** (`Qwen4Exp.swift:2948, 3087, 3388, 3438-3465`; `Qwen4ExpQSA.swift:107-207, 248-273`; `NativeMTPTokenIterator.swift:438, 2793`) | Native MTP & linear-chain DFlash2 verify **64×–500× slower than AR** on QSA layers at `128K–1M`; `packActiveKernel` runs 2,931 barriers/layer at 1M; `argPartition` sorts 250K blocks; `verifyPrefetch` permanently off on real chats. | Route linear-chain `S = 2..16` through packed sparse QSA (`causalWindowBits(S)`); replace single-TG `packActiveKernel` with `O(W * K)` direct dedup/compaction (zero `O(N)` scan!); port 2-stage block-64 top-k + fused ReLU-sum indexer + chunked 16K restore (`processBlocks`); unify prefetch onto primary GPU stream and remove the `2048` QSA cap! |
| **LC-4** | **Monolithic SSD prefix writes (`556 MB/turn` at 5K -> `8.4–64.4 GiB/turn` at `128K–1M`!)** (`DiskCache.swift:1456`, `CacheCoordinator.swift:1756, 1857`, `TQDiskSerializer.swift:259, 511`, `DFlash2PrefixContext.swift:72`, `DFlash2TokenIterator.swift:998, 2430`) | Exact `Qwen3.8-27B` 5K snapshot = `298 MB` BF16 KV + `154 MB` FP32 GDN (`int8SSM` default OFF!) + `105 MB` raw pre-`fc` DFlash2 hidden = `556 MB/turn` (`2.2 GB` in 4 turns!). At `256K`, `16.4 GiB/turn` exceeds `diskCacheMaxGB = 10 GB` -> **0% SSD cache hit rate**! | (a) Enable **INT8 block-32 SSM disk compaction by default** (`154 -> 42.5 MB`, `3.6×` smaller); (b) persist **post-`fc` (or INT8) DFlash2 conditioning** (`105 -> 10.5–21 MB`, `5–10×` smaller) + deduplicate strip vs post-answer writes; (c) implement **content-addressed 4K-token `BlockDiskCache`** writing immutable 4096-token KV blocks ONCE and storing only lightweight manifests + `<4K` tails + recurrent tips (`16.4 GiB -> ~75 MB/turn` = **>200× write reduction!**). |
| **LC-5** | **DFlash2 drafter unbounded full-attn KV, per-cycle double-copy ring, unbounded `generatedContextRows`, & 1M-entry Swift dict `DFlash2PromptLookup`** (`DFlash2DraftModel.swift:507-553, 1024-1034`, `DFlash2TokenIterator.swift:116, 469-478, 982, 1108`, `DFlash2Tree.swift:343-372`) | Full-attn drafters (`Ripple-65B`, `MiniCPM-V-4.7`) hit **51.2 GB RAM + 52 TB concat copies** at 1M; all-sliding drafters (`Qwen3.8-27B`, `Qwen4-35B`) copy their entire KV ring **2×/layer/cycle**; `DFlash2PromptLookup` allocates ~300 MB heap + multi-s stall at 1M. | Default `draftContextWindow = 4096` for any `full_attention` drafter; bound `generatedContextRows` ring to `drafterContextLimit`; add zero-copy ring-buffer Metal drafter attention kernel; pack 4-gram lookup into `UInt64` open-addressed table over trailing `32K` tokens (`<2 MB`, `<1 ms`). |
| **LC-6** | **Cold prefill throughput cliffs** (`Qwen4Exp.swift:4304, 4347`, `GatedDelta.swift:89`, `KDADelta.swift:88`, `SSM.swift:131`, `Qwen4ExpNGramTable.swift:435`) | `Qwen4Exp` uses `prefillStepSize = 512` (10 rows/expert) & computes `[1, T, 248320]` (`254 MB–1 GB`) final logits; scalar `O(T)` GDN/KDA loops; non-pipelined PLE SSD gather. | Override `Qwen4Exp.recommendedPrefillStepSize = 2048`; slice hidden to `[-1...]` before final `lm_head` & skip dead intermediate `lm_head`; ship **Chunk-64 WY matrix prefill** for GDN/KDA + Mamba-2 `step = 64`; pipeline PLE prefetch for chunk `k+1` during chunk `k` GPU execution. |
| **LC-7** | **`TurboQuantKVCache` 2.2× RAM dead-buffer bug & unfused `QuantizedKVCache` OOM** (`TurboQuantKVCache.swift:86-101, 198-209, 398-415`; `KVCache.swift:2519-2607, 2664, 2703`) | `TurboQuantKVCache` keeps **3 live GPU copies** (`2.2×` BF16 = `140.9 GiB` at 1M on 27B!) including completely unread `decodedKeyBuffer`/`decodedValueBuffer`; `QuantizedKVCache` materializes `[B, H, L, N]` (`24.6 GB/layer` at `L=512, 1M`). | Immediately delete dead `decodedKeyBuffer`/`decodedValueBuffer`; implement a **fused quantized / TurboQuant flash-decoding kernel** (M5 NAX + M1–M4 Metal 3, `L = 1..16` with optional QSA `activeBlocks` indirection), deleting `unifiedKeys`/`unifiedValues` full FP16 copy and unlocking **3.5–4.5× KV RAM & bandwidth reduction** at `128K–1M` across all models including `QSAKVCache`! |

### 17.3 Consolidated Execution Waves (`8A` → `8E`)

| Wave | Scope | Status |
|---|---|---|
| **Wave 8A** (`perf/wave8-fleet-decode-prefill-mtp-qwen38`) | Donation-preserving O(1) `NativeMTPCacheCheckpoint` + persistent `prefetchStream` + `deferPLEPrefetch` unlock (`W8.1`); `Qwen35Language` GDN QK-norm fusion + register-resident parallel `Qwen35RouterTail` + multi-row verify router (`W8.2`); 64-thread `BlockMMA` `steelSplitK` + fused `tq_gather_qmm_steel` (M1–M4!) + `JANGHRoutedDecodeBlock` `ExpertTilePlan`/`invertPermutation` + `slots >= 4` parallel down (`W8.3`). | **Verified Live on M5 Max (NAX + M1–M4 Emulated); PR Open** |
| **Wave 8B** (`perf/wave8b-1m-prefill-wy-ssd-compaction`) | **LC-1** (geometric KV/QSA growth + `reserveRows`), **LC-2** (`.causal` FlashAttention mask fix), **LC-6** (`Qwen4Exp` `step=2048` + final-row logits slice + **Chunk-64 WY matrix prefill** for GDN/KDA + Mamba-2 `step=64`), **LC-4a/b** (default-ON INT8 SSM compaction + post-`fc` DFlash2 conditioning), **LC-5** (`DFlash2PromptLookup` `UInt64` ring + `generatedContextRows` cap + full-attn drafter window cap), **LC-7a** (delete dead `TurboQuantKVCache` buffers). | **Next Immediately After Wave 8A PR** |
| **Wave 8C** (`perf/wave8c-qsa-sparse-verify-batchengine-fast`) | **LC-3** (non-tree QSA packed sparse verify `S=2..16` + O(W·K) `packActiveKernel` + block-64 top-k + unified prefetch lifting `2048` gate); **P1.1a** (`BatchEngine` 1-step `asyncEval` double-buffering + `compatibilityKey` cache + skip `.none` compress); **P1.2a + P1.3a + P1.4** (`Qwen4ExpGroupedAffineMoE` batched decode NAX+M3, `JANGTGroupedVerifyKernel` generalized default-ON, `JANGHRoutedDecodeBlock` threshold fix, `LaneQMM`/`Metal3LaneQMM` init-time install + M-tiling + `Qwen35` shared expert `B > 1` + F32 router tail); **P0.1b** (live solo-to-batch handoff). | **Queued** |
| **Wave 8D** (`perf/wave8d-paged-batch-block-ssd-qkv-flash`) | **P0.2 + P0.3 + P0.4 + P1.5** (`PagedBatchKVCache` + `BatchedPagedDecodeAttention` NAX/M3 + `SlotIndexedArraysCache` + chunked prefill interleaving + detached `finishSlot` + `Qwen4Exp` `BatchQSAKVCache` `B > 1` + shared-prefix Cascade Attention); **LC-4c** (4K-token content-addressed `BlockDiskCache`); **LC-7b** (fused Q4/TurboQuant flash-decoding kernel for NAX & M1–M4 + `QSAKVCache` Q4 support). | **Queued** |
| **Wave 8E** (`perf/wave8e-dsv41-nemotron-jangh4`) | **DeepSeek-V4.1** (`DSV41IndexedAttentionNAX` default-ON + Metal 3 slab prefill + wired `decodeIndexScores` + `DSparkV41` BF16 Markov / `commitsAnyPrefix`), **Nemotron-120B** (BF16-read router + `relu2` MoE), **JANGH4** (`LV[16]` stack spill + `H=640` lane waste), `S > 16` tiled mHC prefill. | **Queued** |
| **Osaurus Pin PRs** (Rolling) | **Pin #2 (next after `vmlx-swift#832` merges)**: pin Wave 6 + Wave 7 + **Bug O1 / P3.1** (background/auxiliary calls never tear down `BatchEngine` or wipe resident RAM KV cache). **Pin #3 (after Wave 8C/8D)**: remove DFlash2/dSpark from `requiresSoloLease`, `MetalGate` step-boundary yielding (`P3.2`), parallel off-actor `prepareInput` tokenization (`P3.3`). | **Queued (Rolling)** |

### 17.4 Wave 8A Live Verification Scorecard (`erics-m5-max.local`)

- **Automated Unit Tests (`erics-m5-max.local`)**:
  - **NAX**: `100%` passed across `JANGHPrefillKernelTests` (incl. `testDenseSplitKMatchesReference` & `testSteelFP16ExpertAlignedAndMixedBitsParity`), `JANGHRoutedPrefillTests`, `JANGHWeightedDownKernelTests`, `MiniMaxM3JANGHTTests`, `Qwen35RouterTailTests` (bit-for-bit across `E=128/256/512`), `Qwen4ExpDenseRouterTests` ("verify-window router rows equal the 1-row router bit for bit"), `NativeMTPDepth3AutoLaunchTests`, `NativeMTPPromptPrimingTests`.
  - **M1–M4 Emulated (`VMLX_EMULATE_NO_NAX=1`)**: `19/19` XCTests + `3/3` Swift Testing suites (`JANGHPrefillKernelTests` incl. Steel `projectDenseSplitK` + `JANGHRoutedPrefillTests` + `JANGHWeightedDownKernelTests` + `MiniMaxM3JANGHTTests` + `Qwen35RouterTailTests`) passed (`exit code 0`).
- **Empirical Lesson Recorded for `vmlx-py` / `mlx-studio` / `trex`**:
  - A first-draft standalone 128-thread `simdgroup_half8x8` Steel kernel (`X_sh + Wg_sh + Wu_sh + g_sh + u_sh`, 10.5 KB TG SRAM, strided `w32` loads, no Split-K) regressed `Qwen3.8-27B-JANGH2` (`VMLX_EMULATE_NO_NAX=1`) from `82.39 -> 52.45 tok/s` (`-36%`).
  - Replacing it with MLX's 64-thread `mlx::steel::BlockMMA` (`tq_dense_qmm_steel_splitk` + register-fused `tq_gather_qmm_steel` with zero `g_sh`/`u_sh` and `expertAligned` support) vaulted `Qwen3.8-27B-JANGH2` M1–M4 emulated to **`93.00 tok/s`** (`+77%` over first draft, **`+17.5%` to `+24.9%` over control**)! Always keep Metal 3 JANGH tiles at 64 threads (2 SGs) with Split-K for dense verify windows (`m <= 16`).

| Model & Hardware Path | Arm | `prose` | `code` | `easy_code` | `easy_prose` | Wall / GPU Telemetry |
|---|---|---:|---:|---:|---:|---|
| **`Qwen3.8-27B-JANGH2`** DFlash2 (M5 Max NAX) | Baseline → **Wave 8A** | `49.96` → **`53.57`** (**`+7.2%`**) | `75.65` → **`107.69`** (**`+42.4%`**) | `231.89` → `229.94` | `237.61` → `232.10` | Wall `50.74 → 43.34 s` (**`-14.6%`**), `gpu_active 66.9% → 72.2%`; `loop_0` cold prefill `6.10 → 5.75 s` (`-5.6%`) |
| **`Qwen3.8-27B-JANGH2`** DFlash2 (M1–M4 `NO_NAX=1`) | Control (`SPLITK=0, FUSED=0`) → **Wave 8A** | `27.87` → **`29.98`** (**`+7.6%`**) | `34.76` → **`43.42`** (**`+24.9%`**) | `79.15` → **`93.00`** (**`+17.5%`**) | `86.45` → **`90.62`** (**`+4.8%`**) | `1603 MHz`, `42.30 W`, `86.7%` active, `throttles=0` (also beat cold `1603 MHz` baseline in all 4 buckets!) |
| **`Allosaurus-125B-JANGH2`** Native MTP (M5 Max NAX) | Control (`LIGHT_CKPT=0, DEFER_PLE=0, RT_S1=0`) → **Wave 8A** | `52.45` → **`52.92`** (`+3.4%` clk-norm) | `68.41` → **`72.18`** (**`+5.5%`** raw / **`+8.2%`** clk-norm) | `96.33` → **`102.78`** (**`+6.7%`** raw / **`+9.4%`** clk-norm) | `120.70` → **`126.27`** (**`+4.6%`** raw / **`+7.2%`** clk-norm) | `55.02 s` wall (**`-21.5%`** vs baseline `70.08 s`!), `23.49 W` (vs `25.36 W` ctrl, `-7.4%` power), `1510` vs `1548 MHz`, `throttles=0` |
| **`MiniMax-M3.1-JANGHT1.9`** (M5 Max NAX, `top-4` baseline) | Wave 8A (`slots>=4` par down) | `34.73` | `37.71` | `50.26` | `52.30` | `gpu_active = 43.3%`, `21.43 W`, `1496 MHz`, `throttles=0` (sets baseline for Wave 8C `JANGTFastDecode` generalization) |

### 17.5 Wave 8B Live Verification Scorecard (`erics-m5-max.local`, Release `RunBench`)

**What Wave 8B Landed (`perf/wave8b-1m-prefill-wy-ssd-compaction`)**:
- **O(1) upfront KV reservation + geometric-then-capped growth**: `KVCacheSimple.update` and `QSAKVCache.updateIndexerKeys` now grow `min(max(step, cap * 2), cap + 16_384)` instead of linear `+256` copies (`KVCache.swift`), and `TokenIterator`, `NativeMTPTokenIterator`, `DFlash2TokenIterator`, and `Qwen4Exp` (text + media) pre-reserve exact prompt rows via `reserveRows(until:)` before prefill.
- **Model-recommended MoE prefill step wiring**: `GenerateParameters` tracks `hasExplicitPrefillStepSize` so default `GenerateParameters()` automatically promotes to `model.recommendedPrefillStepSize` (`2048` for >32 GB Macs, `1024` for 32 GB, `256` for 16 GB on `Qwen4Exp`; `2048` on `Ornith-122B`, `MiniMax-M3.1`, `Ernie55`, `HyV4Flash`) across `TokenIterator`, `NativeMTPTokenIterator`, `DFlash2TokenIterator`, and `BatchEngine`, while preserving explicit `GenerateParameters(prefillStepSize: ...)` and post-init mutations verbatim.
- **Last-row `lm_head` + dead intermediate skip on `Qwen4Exp`**: skips dead `lm_head` on intermediate chunks and slices `forward.mixed[0..., (-1)..., 0...]` on the final chunk (saving 254 MB–1.02 GB per prefill).
- **Zero-mask `.causal` prefill skip on `Qwen35` + register-hoisted GDN recurrence**: eliminates `[T_chunk, offset + T_chunk]` bool mask allocations (up to 2 GB/chunk at 1M) via `Qwen35CausalPrefillMask.appliesWithoutMask`, and hoists `g_val` + `k_val[n_per_t]` into registers inside single-dispatch `makeVLMGatedDeltaKernel` (bit-identical recurrence, half the `k_` global reads on both NAX and M1–M4).
- **1M long-context RAM & CPU cliffs fixed**: deleted completely unread `decodedKeyBuffer`/`decodedValueBuffer` in `TurboQuantKVCache` & `CompilableTurboQuantKVCache` (halving TQ GPU RAM `2.2x -> 1.2x`), capped `DFlash2` full-attention drafters at `draftContextWindow = 4096` + bounded `generatedContextRows` ring, replaced `[[Int]: [Int]]` in `DFlash2PromptLookup` with value-type `NGram4` + 32K trailing cap (`80K` prompt init in `12 ms`), shrank `SSM.swift` `ssmAttn` default `step: 256 -> 64` (16x smaller `segsum` in L2/SLC), and gated `DSparkPromptLookup` on `!initialPromptTokens.isEmpty` (fixing pre-existing `DSparkSpeculationFocusedTests` zero-accept synthetic regression).

| Model / Lane (M5 Max `erics-m5-max.local`) | Arm | `loop_0` Cold Prefill (`~3.7K` tok) | `loop_0` TTFT | `loop_final` Warm Tool Prefill (`577` tok) | Coherency / Memory / Telemetry |
|---|---|---:|---:|---:|---|
| **`Allosaurus-125B-JANGH2`** (Native MTP, NAX, warm PSO) | Control (`STEP=512`) | `5.557 s` (`677 pp/s`) | `6.167 s` | `2.717 s` (`212 pp/s`) | `loop_0` `text_sha=509d4f39b508faf4`, `1510 MHz`, `throttles=0` |
| **`Allosaurus-125B-JANGH2`** (Native MTP, NAX, warm PSO) | **Wave 8B Default (`STEP=2048`)** | **`4.534 s` (`830 pp/s`, `+22.6%`)** | **`5.192 s` (`-0.98 s`)** | **`0.870 s` (`663 pp/s`, `3.12x` faster!)** | **Bit-identical `loop_0` `text_sha=509d4f39b508faf4`**, `mlx_active=35.32 GiB` (`+0 GiB` retained), `1538 MHz`, `throttles=0` |
| **`Qwen4-35B-A3B-JANGHT2.3-c05`** (NAX) | Control (`STEP=512`) vs **Wave 8B (`STEP=2048`)** | `8.220 s -> 4.253 s` (**`1.93x` faster!**) | `8.898 -> 4.766 s` | — | **100% bit-identical `text_sha` on all 3 turns**, identical `10.798 GiB` peak RAM |
| **`Qwen3.8-27B-JANGH2`** (DFlash2, NAX) | Wave 8A vs **Wave 8B (`reserveRows` + zero-mask `.causal`)** | `5.754 s -> 5.244 s` (**`+9.7%`**, `-510 ms`) | — | `1.843 s` | **100% bit-identical `text_sha`**, `mlx_active=16.09 GiB`, `throttles=0` |
| **`Qwen3.8-27B-JANGH2`** (DFlash2, M1–M4 `VMLX_EMULATE_NO_NAX=1`) | Wave 8B (`CHUNK64=0` register-hoisted GDN) | **`10.966 s`** (beats prior `12.50 s` by **`-1.53 s`**!) | `11.603 s` | `1.949 s` (`loop_followup` `40` tok: **`0.242 s`**) | **Bit-identical `loop_0` & `loop_followup` `text_sha`** vs NAX! `mlx_active=15.51 GiB` |

**Key Apple Silicon Hardware Lessons (Critical for `vmlx-py` / `mlx-studio` / `trex` ports)**:
1. **Why unfused Swift Chunk-64 WY GDN (`VLMGatedDeltaChunk64`) lost to single-dispatch `vlmGatedDeltaKernel` on Apple Silicon UMA**: `vlmGatedDeltaKernel` already launches `Dv * Hv = 128 * 48 = 6,144` parallel simdgroups, holds the entire `128x128` state in 4 FP32 registers/thread, and makes **zero** intermediate HBM writes (~0.11 ms/layer at `T = 512`). By contrast, an unfused MLX-op WY graph writes 25–100 MB/layer of FP32 `sHistAll`/`uAll`/`wAll`/`aMat`/`tInv` to HBM and emits 40–110 Metal dispatches/layer (`+0.54 s` slower on Qwen3.8-27B, `+4.84 s` slower on Allosaurus-125B, plus slight FP reassociation drift). Therefore `VLMGatedDeltaChunk64` is kept strictly opt-in (`VMLX_GDN_CHUNK64_PREFILL=1`) for research/unit parity, while default prefill uses register-hoisted `makeVLMGatedDeltaKernel` (zero extra HBM, 1 dispatch, 100% bit-identical). Any future WY GDN prefill on Apple Silicon **must** be a single fused Metal kernel holding intra-chunk tiles in TG SRAM with BF16 NAX / `simdgroup_half8x8` MMA — never unfused Python/Swift ops!
2. **Why `VMLX_DISK_CACHE_INT8_SSM` remains opt-in (`default OFF`)**: INT8 SSM compression saved `108 MB/turn` (`583 -> 475 MB`, `-19.6%`) on `Qwen3.8-27B`, but shifted `loop_final` greedy `text_sha` (`0cf94ba1 -> 9ebd91ad`). Default SSD cache must stay 100% bit-exact lossless.
3. **Why `STEP=2048` gives `1.93x–3.12x` on 256–512-expert MoE models**: at `STEP=512` with 512 experts top-10, each expert sees only ~10 rows (deeply bandwidth-bound) and typical 500–1,000-token agent tool results split into 2 chunks. At `STEP=2048`, each expert sees ~40 rows (saturating NAX/Steel tiles) and single-chunk tool results skip the extra chunk eval + cache-clear barrier.
4. **NAX `T = 39` PSO compile stall observation**: On `Qwen3.8-27B`, `loop_followup` (`prefilled = 40 -> 39 + 1`) took `1.28 s` on NAX vs `0.24 s` on Metal 3 due to first-time NAX `JANGHPrefillKernel` PSO compilation for the `T = 39` bucket (`splitK` specialization). Wave 8C/8E will quantize/share Split-K PSO keys to eliminate cold bucket shader compiles.

### 17.6 Wave 8C Live Verification Scorecard (`erics-m5-max.local`, Release `RunBench`)

**What Wave 8C Landed (`perf/wave8c-qsa-sparse-verify-batchengine-fast`)**:
- **1M Long-Context Non-Tree Packed Sparse QSA Verify (`Qwen4ExpQSA.swift`, `Qwen4Exp.swift`)**:
  - Extended `Qwen4ExpQSA.select(..., allowSparseBlocks: true)` to emit GPU-compacted `.packedSparseBlocks` for linear-chain verify (`B == 1, 2 <= S <= 16`) via `MultiRowDecodeAttention.causalWindowBits(S)` and routed non-tree verify (Native MTP / linear DFlash2) directly into `MultiRowDecodeAttention.attendSparseQSA` (both M5 NAX and M1–M4 Metal 3 via `simdgroup_matrix<float, 8, 8>`), eliminating `[1, 1, S, keyLen]` bool mask allocations and O(N) dense SDPA fallback at `ctx > 2048`.
  - Upgraded `packActiveKernel` with an **O(W·K)** compaction fast path (`dense_mask == 0 && compact_only != 0`), touching only `<= W * blockTopK` selected blocks instead of scanning all `committed_blocks` (drops 250K-block / 2,931-barrier scan at 1M to 32 iterations and shrinks `active_blocks`/`active_vis` from 1 MB/layer to `<= 32 KB/layer`).
  - Chunked `Qwen4Exp` `processBlocks(have ..< blocks)` in 16K-block slices so 256K–1M SSD restores never spike multi-GB temporary RoPE/norm buffers.
- **`JANGTFastDecode` Production Fleet Default-ON (`JANGTFastDecode.swift`, `JANGTRoutedExpertLayer.swift`, `MiniMaxM3FusedMoE.swift`)**:
  - Added `JANGTFastDecode.isEnabledFor(hiddenSize:intermediateSize:)`: defaults ON for all production JANGT/JANGHT widths (`D >= 2048 && I >= 512`: `MiniMax-M3.1` 6144×3072, `GLM-5.3` 4096×1536, `Allosaurus-125B` 4096×1024, `Qwen4-35B` 2048×512; opt-out `VMLX_JANGT_FAST=0`) while preserving synthetic `D <= 1024` bit-exact v3 SHA-256 fixtures.
- **Multi-Batch Concurrency & Grouped Affine MoE Fast Wins (`BatchEngine.swift`, `BatchScheduler.swift`, `Qwen4ExpFusedAffineMoE.swift`, `Qwen4ExpGroupedAffineMoE.swift`)**:
  - Added **1-step `asyncEval` double-buffering** (`VMLX_BATCH_DOUBLE_BUFFER != "0"`) in `BatchEngine.stepBatchDecode`: submits step `k` forward + sampling to GPU while retiring step `k-1`'s `pendingOutputToken` on CPU (with pre-retirement before `maxTokens`, exact 1-row trim on EOS for trimmable caches, exact `forwardedEOSTokenID` post-answer key for non-trimmable hybrids, and clean `cancel` / `finishEarly` drain).
  - Cached `slot.cachedCompatibilityKey` (kills `B × L` `String(reflecting:)` calls/step), added `.none` early-return in `maybeCompressSlotCache` (kills 3× `ModelCacheTopologySnapshot` reflection passes/token/slot), moved zero-copy `LaneQMM` install to `BatchEngine.init` (`maxBatchSize >= 8`), and unlocked `Qwen4ExpGroupedAffineMoE` for `isBatchedDecode` (`rows >= 8` on NAX).

| Model / Lane (M5 Max `erics-m5-max.local`) | Control Arm | **Wave 8C Arm** | **Measured Delta** | Coherency & Telemetry |
|---|---|---|---|---|
| **`MiniMax-M3.1-Flash-JANGHT1.9`** (`BENCH_SPEED=1`, NAX) | `VMLX_JANGT_FAST=0` (`1441 MHz`, `25.31 W`): `35.42 / 36.69 / 47.72 / 49.17` | **Wave 8C Default (`1379 MHz`, `14.32 W`)**: **`36.31 / 40.09 / 53.47 / 56.70`** | **`+2.5% / +9.3% / +12.0% / +15.3%` raw (`+7.1%` to `+20.5%` clk-norm!)** | **`-43.4%` GPU power (`25.31 -> 14.32 W`)**, identical coherent previews across all prompts |
| **`Ornith-1.5-122B-JANGH2`** (`B=4` concurrent, NAX) | `DOUBLE_BUFFER=0` gen wall: `6.061 s` (`1458 MHz`, `gpu_active=15.5%`) | **Wave 8C Default**: **`3.961 s`** (`1594 MHz`, `gpu_active=31.0%`) | **`+53.0%` raw (`+40.0%` clk-norm!)** | **100% bit-identical** tokens across all 4 slots (`31/50/35/32`), `throttles=0` |
| **`Qwen3.8-27B-JANGH2`** (`B=4` concurrent, NAX) | `DOUBLE_BUFFER=0` gen wall: `16.143 s` (`1575 MHz`, `gpu_active=55.9%`, `26.56 W`) | **Wave 8C Default**: **`13.735 s`** (`1463 MHz`, `gpu_active=66.3%`, `24.33 W`) | **`+17.5%` raw (`+26.5%` clk-norm!)** | **100% bit-identical** tokens across all 4 slots (`76/128/62/90`), lower power, `throttles=0` |
| **`Qwen3.8-27B-JANGH2`** (`B=4` concurrent, **M1–M4 `NO_NAX=1`**) | `DOUBLE_BUFFER=0` gen wall: `14.992 s` (`1409 MHz`, `gpu_active=72.0%`) | **Wave 8C Default**: **`12.642 s`** (`1479 MHz`, `gpu_active=78.8%`) | **`+18.6%` raw (`+13.0%` clk-norm!)** | **`slot 0 vs solo B=1 IDENTICAL ✓`** (`76 vs 76`), 100% bit-identical across all 4 slots, `throttles=0` |
| **`Allosaurus-125B-JANGH2`** (`13.4K` ctx Native MTP, NAX) | `QSA_LINEAR_PACKED=0` dense mask (`1315 MHz`, `20.90 W`): `48.72 / 40.35` | **Wave 8C Default (`1295 MHz`, `19.68 W`)**: **`48.91 / 40.96`** (`40.10` w/ prefetch) | **`+2.0% / +3.1%` clk-norm at 13.4K (O(1) constant to 1M vs O(N) dense)** | **100% bit-identical `text_sha`** on all 3 turns (`5dc8 / ae98 / fa8e`), lower power, `throttles=0` |

### 17.7 Wave 8D Live Verification Scorecard (`erics-m5-max.local`, Release `RunBench` + NAX / M1–M4 Metal 3)

**What Wave 8D Landed (`perf/wave8d-paged-batch-block-ssd-qkv-flash`)**:
- **W8D.1 — Zero-Copy Variable-Length `BatchKVCache` Decode Attention (`BatchKVCache.swift`, `AttentionUtils.swift`, `Qwen35.swift`)**:
  - Replaced the per-layer `O(B * H_kv * maxLen * D)` `padAndConcatenate` KV history copy + `[B, 1, 1, maxLen]` boolean mask materialization with `BatchKVCache.attendZeroCopyDecode(queries:keys:values:scale:windowSize:)` (`VMLX_BATCH_ZERO_COPY_ATTN != "0"`): updates each slot's cache in place and dispatches unmasked `.none` single-slot FlashDecoding directly over each slot's zero-copy `[1, H_kv, seqLen_i, D]` storage.
  - Uses a lock-protected weak-reference `MLXArray` identity ring (`===`) populated by `BatchKVCache.makeMask(n: 1, windowSize: ...)` so `attentionWithCacheUpdate` recovers exact `windowSize` without evaluating the lazy mask tensor on GPU while rejecting custom/vision/tree `.array` masks cleanly.
  - Natively handles `KVCacheSimple`, `QSAKVCache`, `RotatingKVCache` (wrapped and unwrapped), `TurboQuantKVCache`, and `QuantizedKVCacheProtocol` (zero-copy tail slice when `!isWrapped && seqLen > windowSize`); skips lazy batch mask graph construction entirely in `Qwen35.swift` on `L == 1` decode.
- **W8D.2 — Fused Q4 / Q8 Split-KV Flash-Decoding Metal Kernel (`QuantizedFlashDecodeAttention.swift`, `KVCache.swift`)**:
  - Pure Metal 3 two-pass Split-KV online FlashDecoding (`VMLX_QKV_FLASH_DECODE != "0"`), 100% NAX-free (full speed on **M1–M4** and **M5+**), supporting `D ∈ {64, 128, 256}`, `bits ∈ {4, 8}`, `groupSize ∈ {32, 64}`, `1 <= L <= 16`, `B >= 1`, `.none` / `.causal`, `float16` / `bfloat16` / `float32`, and zero-copy strided `QuantizedKVCache` slices (`ensureRowContiguous: false`).
  - Up to 8 simdgroups (`256` threads) share one `(b, h_kv)` KV head in L1 data cache (all 6 GQA heads of `Qwen3.8-27B` share 1 HBM read per KV row), with `BK = 4`-key unrolled pipelining (4× memory-level parallelism + 1 rescale check per 4 keys) and folded affine bias accumulators (`q_sum * kb` and single per-lane `vb_acc`).
  - Eliminates the `[B, H_q, L, N]` score tensor HBM allocation (up to `24.6 GB/layer` at 1M context) and upgrades `QuantizedKVCache.updateQuantized` to geometric-then-capped growth (`min(max(step, cap * 2), cap + 16_384)`).
- **W8D.3 — Chunked Prefill Interleaving (`BatchEngine.swift`, `BatchScheduler.swift`) + Post-`fc` DFlash2 Conditioning Compaction (`DFlash2DraftModel.swift`, `DFlash2PrefixContext.swift`, `DFlash2TokenIterator.swift`)**:
  - When active `.decode` slots exist, newly arriving multi-chunk plain-text prefills advance at most one `prefillStepSize` chunk per scheduler tick (`VMLX_BATCH_CHUNKED_PREFILL != "0"`), respecting `hybridBoundarySplit` and `reserveRows(until:)` upfront so active decode streams never freeze for 5–40 s.
  - Compacts DFlash2 conditioning features immediately through token-independent `hiddenNorm(fc(x))` during prefill, verify commit, and AR capture (`[1, L, 5*D] -> [1, L, D]`, **5× smaller conditioning RAM & SSD payload**, `VMLX_DFLASH2_COMPACT_CONTEXT != "0"`), persisted as backward-compatible `DFlash2PrefixContext` v2 (existing v1 disk caches restore and upgrade transparently).

| Benchmark / Model (`erics-m5-max.local`) | Control Arm | **Wave 8D Arm** | **Measured Delta** | Parity & Memory |
|---|---|---|---|---|
| **W8D.1 `Q27B-B4-short64`** (`[64]*4`, NAX / M1–M4) | `pad=1.192 / 1.198 ms` | **`zeroCopy=0.668 / 0.654 ms`** | **`1.78x` NAX / `1.83x` M1–M4** | Bit-identical to solo `B=1` (`diff=0.0`) |
| **W8D.1 `Q27B-B4-mix16K`** (`[512,2K,8K,16K]`, NAX / M1–M4) | `pad=7.210 / 7.338 ms (+342.7 MB)` | **`zeroCopy=1.811 / 1.731 ms (+7.8 MB)`** | **`3.98x` NAX / `4.24x` M1–M4** | **`-335 MB` transient GPU RAM/layer**, bit-identical to solo `B=1` |
| **W8D.1 `Q27B-B8-mix32K`** (`[256..32K]`, NAX / M1–M4) | `pad=29.798 / 30.151 ms (+1,353 / +1,408 MB)` | **`zeroCopy=3.774 / 3.773 ms (+17.1 MB)`** | **`7.90x` NAX / `7.99x` M1–M4** | **`-1.34 to -1.39 GB` transient GPU RAM/layer!** |
| **W8D.1 `Llama-B8-mix16K`** (`[256..16K]`, NAX / M1–M4) | `pad=16.526 / 16.732 ms (+936 / +1,192 MB)` | **`zeroCopy=3.332 / 3.318 ms (+3.3 MB)`** | **`4.96x` NAX / `5.04x` M1–M4** | **`-933 to -1,189 MB` transient GPU RAM/layer!** |
| **W8D.2 `Q27B-Q4-L1-32K / 128K`** (NAX / M1–M4) | `ref=0.913 / 2.541 ms` (`0.907 / 2.547 ms`) | **`fused=0.634 / 1.763 ms`** (`0.637 / 1.762 ms`) | **`1.44x` NAX / `1.45x` M1–M4** | Zero `[B,H_q,L,N]` score tensor OOM to 1M; `<1e-4` FP32 / `<5e-3` FP16 / `<2.5e-2` BF16 |
| **W8D.2 `Q27B-Q4-L8-32K`** (verify, NAX / M1–M4) | `ref=6.448 / 6.533 ms` | **`fused=3.097 / 3.088 ms`** | **`2.08x` NAX / `2.12x` M1–M4** | Exact causal mask across `L=1..16` |
| **W8D.3 `Qwen3.8-27B-JANGH2`** (`DFlash2` 4K ctx SSD cache, NAX) | `COMPACT=0`: `499 MB/entry` (`5.8 GB`), peak `+1.53 GiB`, cache `2.66 GiB`, `prose 39.35 tok/s` | **`COMPACT=1`**: **`419 MB/entry` (`4.9 GB`)**, peak **`+1.39 GiB`**, cache **`2.21 GiB`**, **`prose 42.17 tok/s`** | **`-80 MB/entry` (`-16%` SSD), `-461 MiB` pool, `+7.2%` prose decode** | **10/10 identical prompt outputs**, `easy_code 195.25`, `easy_prose 185.26 tok/s` |
| **W8D.1/3 Live `BatchEngine` B=4/B=8** (`Q27B` & `Ornith-122B`, NAX + `NO_NAX=1`) | `ZERO_COPY=0` | **`ZERO_COPY=1`** | 100% parity across all 8 arms | Bit-identical tokens vs control on all 4/8 slots; `slot 0 vs solo B=1 IDENTICAL ✓` on M1–M4; chunked interleaving unit test matches solo `B=1` bit-for-bit |

**Porting Blueprint for `vmlx-py`, `mlx-studio`, and `trex` (Rust)**:
1. **Zero-Copy Per-Slot Decode Attention**: Never pad/stack heterogeneous KV caches along sequence length during `L == 1` batch decode. Iterate per slot `i`, update slot `i`'s KV in-place, slice trailing `windowSize` if `!isWrapped && seqLen > windowSize`, run unmasked `.none` SDPA (or fused Q4/Q8 FlashDecoding for quantized slots), and concatenate only the tiny `[B, H_q, 1, D]` outputs. Track `makeMask(n: 1)` outputs in a weak-ref identity ring so custom masks automatically fall back.
2. **Pure Metal 3 `BK = 4` Split-KV Q4/Q8 FlashDecoding**: Assign `E = D / 32` contiguous elements per lane so every lane maps to exactly 1 group `g = (lane * E) / G` (`D ∈ {64,128,256}, G ∈ {32,64}`). Pack up to 8 simdgroups sharing the same `(b, h_kv)` head into one threadgroup for L1 KV reuse, fold `q_sum * kb` and per-lane scalar `vb_acc`, and unroll 4 keys per loop iteration to keep 4× K/V cache-line loads in flight while eliminating the `[B, H_q, L, N]` score buffer.
3. **Chunked Prefill Interleaving & Post-`fc` DFlash2 Compaction**: Yield back to decode after every `prefillStepSize` chunk whenever decode slots are active (stopping strictly before hybrid/seed boundaries); project DFlash2 target taps through `hiddenNorm(fc(x))` per chunk immediately before caching/saving to SSD (`v2` descriptor with `v1` fallback).

### 17.8 Wave 8E Live Verification Scorecard (`erics-m5-max.local`) & Real In-App Multi-Turn Standard

**What Wave 8E Landed (`perf/wave8e-dsv41-nemotron-jangh4-block-ssd`)**:
- **W8E.1 — `JANGH4` `LV[16]` Stack-Spill Elimination + `K % 32 == 0` (`H = 640`) Routed Fast Decode (`JANGHDecodeQDot.swift`, `JANGHProjectionKernel.swift`, `JANGHRoutedFastDecode.swift`)**:
  - Replaced dynamically-indexed thread-local `const float LV[16]` (which spilled to Metal thread-local stack memory on Apple GPUs!) with an **8-register odd-symmetric `csel` tree** (`L0..L7`, IEEE-754 bitwise identical to `u * fma(beta, u*u, alpha)`); moved `JANGHDenseFastQMV`'s `LV` table to program-scope `constant float` memory.
  - Relaxed `JANGHRoutedFastDecode.eligible` from `k.isMultiple(of: 512)` to `k.isMultiple(of: 32)` with a `if (cbase >= K) continue;` lane guard in both QMV and weighted-down kernels — unlocking `Qwen3.8-Flash-Next-JANGH4` (`H = 640`) and every `K % 32 == 0` routed JANGH MoE across M1–M5+.
- **W8E.2 — `DeepSeek-V4.1` Prefill & Decode Acceleration (`DSV41IndexedAttentionNAX.swift`, `DeepseekV41Indexer.swift`, `DSparkV41.swift`)**:
  - Defaulted `DSV41IndexedAttentionNAX.enabled` ON whenever NAX is available (`VMLX_DSV41_ATTN_NAX != "0"`).
  - Wired `DeepseekV41MPPIndexScores.decodeIndexScores` onto the `L == 1` decode path for `rows >= 128` (`VMLX_DSV41_INDEX_MPP_DECODE != "0"`).
  - Kept `DSparkV41` `markovHeadT` in compact **BF16** (`16 MB` vs `32 MB` FP32, `VMLX_DSPARK_V41_BF16_MARKOV != "0"`), halving Markov head RAM and HBM bandwidth on M1–M5+.
- **W8E.3 — `Nemotron-3.5-Super-VL-120B` Vectorized 128-Bit BF16-Read FP32-Accumulate Router + Compiled `relu2` (`NemotronH.swift`)**:
  - Added pure Metal 3 `NemotronHBF16RouterKernel` (`VMLX_NEMOTRON_BF16_ROUTER != "0"`): zero per-token `meta` array allocation (compile-time `E`/`K` template constants), 2 rows/simdgroup × 2 simdgroups/TG (`128` TGs on `E = 512`), 128-bit `uint4` coalesced loads (`8` BF16/lane = `256` elems/iter -> `16` loop iterations for `K = 4096`), promoting to exact FP32 in registers with row-exact `M = 1..16` bitwise parity across M1–M5+ while saving **`-164 MB` weight RAM** and **`-164 MB/tok` HBM reads** across `Nemotron-120B`'s 41 × `[512, 4096]` MoE routers (`-78.6 MB` on `Nemotron-Bolt`).
  - Fused `relu2(x)` via `compile(shapeless: true)` (`private nonisolated(unsafe) let compiledRelu2`).
  - *Kernel Engineering Lesson (V1 → V2)*: V1 allocated a 3-int `meta` `MLXArray` 41×/token and launched only 64 TGs with 64-bit loads (`-1.7%` slower, `42.37 tok/s`); moving `E`/`K` to compile-time template constants, upgrading to 128-bit `uint4` loads, and doubling TG occupancy to 128 TGs swung live `Nemotron-120B` by **`+3.4%`** to **`43.67 tok/s`** (`+1.7%` faster than FP32 Control!).
- **W8E.4 — `Qwen4Exp` Bit-Exact Vectorized `bfloat4` mHC Prefill Gate-Reduce Fusion (`Qwen4Exp.swift`)**:
  - Added pure Metal 3 `Qwen4ExpMHCPrefillGateReduce` (`VMLX_QWEN4_MHC_PREFILL_FUSED != "0"`) replacing `sigmoid(projected) * normalized -> mean(axis: -2)` for `M > 16` prefill chunks with compile-time `D`/`HC` templates, 64-bit `ushort4` (`4 × BF16`) coalesced loads, and exact MLX `Sigmoid` + BF16 `Sum` integer RNE rounding (`100.000%` bitwise identical, `maxDiff == 0.0`, `exactMatches == 1.0`).
  - *Kernel Engineering Lesson (V1 → V2)*: Metal `-fmetal-math-mode=fast` fused `bfloat` adds into FP32 FMA (`exactMatches = 0.47`) and scalar 16-bit loads ran `-2.5%` slower than MLX's `n_reads = 4` `col_reduce_small`; explicit 2-op integer BF16 RNE rounding + 64-bit `ushort4` vectorization achieved **100.0% bitwise parity** AND **`1.50×–1.55×` speedup** (`-23.2` to `-33.8 ms` per 2048-token chunk across 97 mixers, eliminating ~23 GB HBM intermediates/chunk!).

| Benchmark / Model (`erics-m5-max.local`) | Control Arm | **Wave 8E Arm** | **Measured Delta** | Parity & Memory |
|---|---|---|---|---|
| **`DeepSeek-V4.1-Flash-1017-JANGHT1.4`** (`4K` ctx, NAX, `RunBench`) | `ATTN_NAX=0, MPP_DEC=0, BF16_MARKOV=0`: median TTFT `5.91 s` (`635 pp/s`), `easy_code 75.81`, `easy_prose 85.60` | **Wave 8E Default**: median TTFT **`4.96 s` (`756 pp/s`)**, `easy_code 79.29`, `easy_prose 86.82`, `prose 32.08` | **`+19.1%` 4K cold prefill (`-0.95 s`/prompt!)**, `+1.3%–4.6%` identical-row decode | `-16 MB` Markov head RAM; coherent across all 10 prompts |
| **`Nemotron-3.5-Super-VL-120B-A12B-JANG_4M`** (NAX, `RunBench`) | `BF16_ROUTER=0` (FP32): `43.12 / 42.95 / 42.98 / 42.94` (med `42.95`, mean pp `223.0`) | **Wave 8E V2 (`BF16_ROUTER=1`)**: **`43.69 / 43.71 / 43.61 / 43.58`** (med **`43.67`**, mean pp **`233.1`**) | **`+1.7%` decode across all 4 buckets (`+4.5%` mean pp)** | **`-164 MB` weight RAM / `-164 MB/tok` HBM reads**, 10/10 identical previews, row-exact FP32 parity (`M=1..16`) |
| **`Qwen4ExpMHCPrefillGateReduce` V2** (`2048 × 4 × 2560`, NAX / M1–M4) | Unfused MLX (`sigmoid * norm -> mean`): `1.041 ms` NAX / `0.671 ms` `NO_NAX=1` | **Wave 8E V2 (`ushort4`)**: **`0.692 ms`** NAX / **`0.432 ms`** `NO_NAX=1` | **`1.50x` NAX (`-33.8 ms`/chunk) / `1.55x` M1–M4 (`-23.2 ms`/chunk)** | **100.000% bitwise identical (`maxDiff == 0.0`, `exactMatches == 1.0`)**; 10/10 identical previews on live `Allosaurus-125B` 4K |
| **`Qwen3.8-Flash-Next-JANGH4`** (`H = 640`, NAX, `RunBench`) | Previously ineligible (`K % 512 != 0`) + stack-spilled `LV[16]` | **Wave 8E Default**: `prose 41.29`, `code 72.76`, `easy_code 83.96`, `easy_prose 88.10` (peak `105.1 tok/s`) | Unlocked `K % 32 == 0` routed fast decode & 8-reg `csel` tree | `Wave8EModelKernelsTests` 6/6 passed on NAX & M1–M4 `NO_NAX=1` (`H=640` 4-bit `maxErr < 1e-3`) |

**Porting Blueprint for `vmlx-py`, `mlx-studio`, and `trex` (Rust)**:
1. **Zero-Spill 4-Bit Symmetric Codebook Lookup**: Never declare a dynamically-indexed thread-local `float LV[16]` array in Metal — the Apple GPU compiler spills it to stack memory! Because symmetric codebooks satisfy `LV[15 - c] == -LV[c]`, hold only 8 positive registers `L0..L7` and decode via a branchless `csel` tree (`(c & 8) ? val : -val`), or place `LV[16]` in `constant` address space.
2. **Zero-`meta` 128-Bit BF16-Read FP32-Accumulate Routers**: Specialize `(E, K)` as compile-time constants (eliminating 41× per-token host-to-GPU metadata buffer allocations), issue 128-bit `uint4` loads (`8` BF16/lane -> `256` elems/simdgroup/iter), and map 2 rows/simdgroup × 2 simdgroups/TG so `E = 240..512` saturates 40-core GPUs while keeping MoE router weights in BF16 (half RAM, half HBM traffic, exact FP32 routing order).
3. **Bit-Exact Fused BF16 Prefill Reductions**: Always match the framework's vector load width (`ushort4` = 64-bit coalesced loads) AND use a 2-instruction integer RNE barrier (`u += 0x7fffu + ((u >> 16) & 1u); as_type<float>(u & 0xffff0000u)`) whenever `-fmetal-math-mode=fast` would otherwise elide intermediate `bfloat` rounding and cause greedy divergence between prefill and decode.

**Mandatory Real In-App Verification Standard (Osaurus Swift Dev App vs `RunBench`)**:
- **`RunBench` is an isolated kernel/model micro-benchmark ONLY — its tok/s and TTFT numbers are NOT parity with real in-app Osaurus speeds.** Real app sessions additionally traverse `MLXBatchAdapter`, `MetalGate`, `SoloGenerationGate`, `ModelContainer.perform` actor serialization, `CacheCoordinator`, `DiskCache` / `ExactBoundaryMemoryStore` ("Keep Cache in RAM"), `SSMCompanionDiskStore`, post-generation store drains (`LEASE-ACQUIRED waitMs`), Jinja chat/tool rendering (`prepareInput totalMs`), SSE chunk streaming, and Activity Monitor `phys_footprint`.
- Every release-facing speedup wave MUST therefore be validated end-to-end inside a **keychain-free Release `osaurus.app` Swift dev build** (`scripts/live-proof/build-keychain-free-osaurus.sh` + `launch-keychain-free-osaurus.sh`) exercising multi-turn conversations, required tool-call loops, SSD vs "Keep Cache in RAM" warm restores, and concurrent `B > 1` streaming batches over `/v1/chat/completions` + `/health`.
- *Operational Memory Hygiene (128 GB Macs)*: Never chain `126–284 GB` models (`DeepSeek-V4.1` `284 GB`, `Qwen3.8-Flash-Next-JANGH4` `126 GB`, `Allosaurus-125B` `88 GB`) back-to-back in a single shell session without checking `vm_stat` compressor pressure; macOS 27.0 RAM compressor saturation (`>45 GB` compressed) can stall `watchdogd` for `>90 s` and trigger a kernel panic reboot.

### 17.9 Wave 8F Live Verification Scorecard (`erics-m5-max.local`) — 4K-Block Delta SSD Cache, `Qwen4Exp` `B > 1` Batching & `LaneQMM` PSO Unification

**What Wave 8F Landed (`perf/wave8f-block-ssd-qwen4-batch-pso-bucket`)**:
- **W8F.1 — `LaneQMM` `EDGE` PSO Unification (`LaneQMM.swift`)**:
  - Previously, `LaneQMM` compiled separate Metal PSOs for `edge = mp % block != 0 ? 1 : 0` (`block = 32` for `TMR = 2`, `m = 17..128`), causing cold sessions to hit TWO full shader-compilation passes whenever a prompt mixed full `512`-token chunks (`EDGE = 0`) and remainder chunks (`EDGE = 1`, e.g. `m = 37 -> mp = 48`) or varied prompt lengths (`m = 38` then `m = 54`).
  - `LaneQMM.resolvedEdge(mp:block:)` (`VMLX_LANE_QMM_UNIFY_EDGE != "0"`) unifies all `block > 16` (`TMR = 2`) shapes onto `EDGE = 1` (since every `EDGE` guard in `LaneQMMSources.swift` is simply `const bool live = !EDGE || rb + t * 16 < MP;`), while keeping `m = 1..16` (`block == 16`) on `EDGE = 0`.
  - Live `Qwen3.8-27B-JANGH2` (`64` layers, `12,837`-token cold prompt): **cold TTFT cut by `-2.16 s` (`20.21 s -> 18.05 s`, `-10.7%`)** with zero numerical difference (`text_sha` 100% identical)!
- **W8F.2 — `Qwen4Exp` `B > 1` Continuous Batching Unlock (`BatchArraysCache.swift`, `BatchKVCache.swift`, `Qwen4Exp.swift`)**:
  - Lifted `BatchArraysCache`'s `numSlots <= 2` cap so 6-slot PLE+GDN `MambaCache` layers (`persistentSlotCount == 4`) merge/split cleanly across `0 ..< persistentSlotCount` while mirroring/slicing `pleHostHistory` on CPU with zero GPU->CPU syncs.
  - Added `BatchKVCache.syncOffsetsFromSlots()`, `Qwen4Exp.batchDecodeEnabled` (`VMLX_QWEN4_BATCH_DECODE != "0"`), lifted `Qwen4Exp.maximumSupportedDecodeBatchSize` from `1` to `nil` (uncapped `B > 1`), added `Qwen4ExpQSA.selectBatchedDecode(_:slotCaches:)` (batched `Q/K/V`/indexer projections + per-slot zero-copy dense/sparse QSA attention respecting per-slot `mediaPositionOffset` / `perSlotPositionOffsets`).
  - *M1–M4 (`NO_NAX=1`) Finding*: Unit tests proved 2 consecutive `B = 2` steps mixing dense QSA (`len=5`) and sparse QSA (`len=16 > budget=8`) match solo `B = 1` to `<= 1` BF16 ULP (`0.00390625`) with exact `argMax` parity on BOTH NAX and `NO_NAX=1`. Live `Qwen4-35B-A3B-JANG_4M` `B = 4` on `NO_NAX=1` matched NAX's 37-token output bit-for-bit (whereas `NO_NAX=1` solo `B = 1` QMV hit a 1-ULP tie-break at token 26: `"some kind of artifact"` vs `"some artifact"` — zero cross-slot corruption).
- **W8F.3 — 4K-Token Content-Addressed Delta-Only `BlockDiskCache` (`DiskCacheBlockStore.swift`, `DiskCache.swift`, `DiskCacheIndexSchema.swift`, `SafetensorsByteWriter.swift`)**:
  - Multi-turn agentic chats at `12K–1M` context previously rewrote the entire full-prefix KV `.safetensors` file on every turn (`O(T^2)` SSD wear across turns).
  - Wave 8F partitions any entry with `tokenCount >= blockTokens` (default `4096`, env `VMLX_DISK_CACHE_BLOCK_TOKENS`, min `256`, disable via `VMLX_DISK_CACHE_BLOCK_DEDUP=0`) into:
    1. Immutable `blockTokens`-wide prefix slices stored once under `<cacheDir>/blocks/<blockHash>.safetensors` keyed by an O(T) Merkle-chained SHA-256 (`H_0 = SHA256(header || modelKey || mediaSalt || layout || blockTokens)`, `H_{b+1} = SHA256(H_b || tokens_b)` — zero platform dependence on `CryptoKit` vs Linux `swift-crypto`/BoringSSL struct copy semantics).
    2. A compact entry file `<cacheDir>/<entryHash>.safetensors` containing ONLY the `< blockTokens` tail slice, non-token-axis companion state (`ssm_*`, `ple_*`, rotating KV, `__offset__`), and a JSON manifest in `__metadata__["vmlx_blocks_v1"]`.
  - Additive SQLite tables `kv_blocks` + `kv_block_refs` (same `user_version = 2`), wired through both synchronous and write-behind stores, cold fast-read + fallback fetches, orphan block GC on `_deleteEntryLocked`, `clear()`, quota accounting (`_payloadUsageLocked`), and fail-closed restore (`nil` if any block is missing/corrupt).

| Benchmark / Model (`erics-m5-max.local`) | Wave 8E Control | **Wave 8F Default** | **Measured Delta** | Parity & Verification |
|---|---|---|---|---|
| **W8F.1 `Qwen3.8-27B-JANGH2`** (`12,837`-tok cold `loop_0`, NAX) | `UNIFY_EDGE=0`: `ttft=20.21 s` (`prompt_s=20.20 s`) | **`UNIFY_EDGE=1`**: **`ttft=18.05 s`** (`prompt_s=18.04 s`) | **`-2.16 s` (`-10.7%`) cold TTFT** | 100% identical `text_sha` (`fe9c8099f106b314`) |
| **W8F.2 `Qwen4-35B-A3B-JANG_4M`** (`BENCH_BATCH_B4=1`, `max=64`, NAX) | `BATCH_DECODE=0` (serial `B=1`): `2.73 s` (`83.9 tok/s` agg) | **`BATCH_DECODE=1` (`B=4`)**: **`1.74 s`** (**`131.6 tok/s`** agg) | **`+56.9%` (`1.57x`) throughput** | `active=4, highWatermark=4`; `slot 0 vs solo B=1 IDENTICAL ✓` |
| **W8F.2 `Qwen4-35B-A3B-JANG_4M`** (`BENCH_BATCH_B4=1`, `max=256`, NAX) | `BATCH_DECODE=0`: `5.69 s` (`487 tok`, `85.6 tok/s` agg) | **`BATCH_DECODE=1` (`B=4`)**: **`3.57 s`** (`426 tok`, **`119.3 tok/s`** agg) | **`+39.4%` throughput / `-37.3%` wall** | `slot 0 vs solo B=1 IDENTICAL ✓` (37/37 tokens) |
| **W8F.3 `Qwen3.8-27B-JANGH2`** (`6`-turn `12.8K->15.8K`, 8 stores) | `BLOCK_DEDUP=0`: `8.72 GB` entries (`1.19 GB` max/turn) | **`BLOCK_DEDUP=1`**: **`2.28 GB` tails (`383 MB` max/turn) + `~0.92 GB` blocks once = `~3.20 GB`** | **`-63.3%` SSD bytes written (`2.73x` less wear!)** | 100% bit-exact `text_sha` across all 6 turns; scales to `10x–50x` at 20–100 turns / 64K–1M ctx |
| **W8F.3 `Qwen4-35B-A3B-JANG_4M`** (`6`-turn `12.7K->15.6K`, 8 stores) | `BLOCK_DEDUP=0`: `3.41 GB` entries (`464 MB` max/turn), cold `5.85 s` | **`BLOCK_DEDUP=1`**: **`0.90 GB` tails (`150 MB` max/turn) + `~0.36 GB` blocks once = `~1.25 GB`**, cold **`5.03 s`** | **`-63.3%` SSD bytes written**, warm `followup` `179 -> 172 ms` | 100% bit-exact `text_sha` across all 6 turns (`97d9aa72`..`873c6bc8`) |

**Porting Blueprint for `vmlx-py`, `mlx-studio`, and `trex` (Rust)**:
1. **Merkle-Chained 4K-Token Content-Addressed Block Store**: Compute `H_0 = SHA256("vmlx_kvblk_v1:" || modelKey || 0 || mediaSalt || 0 || layoutSig || 0 || le32(B))`, then `H_{b+1} = SHA256(H_b || le64(tokens[b*B ..< (b+1)*B]))`. Write each missing `[b*B ..< (b+1)*B]` slice once to `blocks/<H_{b+1}>.safetensors`, write only the `< B` tail + recurrent/SSM/PLE state + JSON manifest in `__metadata__["vmlx_blocks_v1"]` to `<entryHash>.safetensors`, track block refs in `kv_block_refs` for orphan GC, and fail closed (`None`) if any referenced block is missing or mismatched.
2. **Continuous Batching for Hybrid GDN+PLE+QSA Models**: Keep `BatchArraysCache` generic across `0 ..< persistentSlotCount` (including 6-slot PLE+GDN caches) and mirror `pleHostHistory` on CPU so `B > 1` PLE lookups incur zero GPU->CPU syncs. Batch `Q/K/V` and QSA indexer projections at `[B, 1, H]`, then run zero-copy per-slot dense or top-K sparse QSA attention using each slot's own `QSAKVCache` and `mediaPositionOffset`.
3. **PSO Bucket Unification**: Never specialize Metal prefill GEMM shaders on `mp % tileM != 0` for multi-tile (`TMR >= 2`) kernels when the edge predicate is a 1-cycle thread-live boolean (`!EDGE || row < MP`); unifying onto `EDGE = 1` eliminates duplicate `~2 s` cold PSO compilation stalls across chunk/remainder boundaries.

### 17.10 Wave 8G Live Verification Scorecard (`erics-m5-max.local`) — Dense `JANGH` Multi-Row QMV, Fused Gate+Up+SiLU MLP & Release `osaurus.app` Parity

**What Wave 8G Landed (`perf/wave8g-jangh-dense-multirow-fused-mlp`)**:
- **W8G.1 — Register-Shared Multi-Row `JANGHDenseFastQMV` (`M = 1..4`, `JANGHProjectionKernel.swift`, `JANGHDenseModelPreparation.swift`)**:
  - Previously, `Qwen3.8-27B-JANGH2` (`64` dense MLP layers, `5120 -> 17408 -> 5120`) routed `M = 2..4` (`B = 2..4` continuous batching and small verify windows) through `projectDenseSplitK` (allocating 192 host `meta` arrays, writing `~453 MB/step` of FP32 partials, launching 192 reduction kernels, and executing up to 544 barriers/projection).
  - Wave 8G adds `multiRowKernel` (`M = 2..4`, `R_OUT = 4`, `VMLX_JANGH_DENSE_MULTIROW != "0"`, `VMLX_JANGH_DENSE_MULTIROW_MAX_M` default `4`), loading & codebook-decoding each output row's packed weights ONCE and sharing across `M` input rows in the **100% bitwise-identical FMA order** of `JANGHProjectionKernel`, writing directly in `OUT_T` (no extra `.asType` kernel) and rotating inputs via single-pass FP32 `JANGHRowRotation` (1 dispatch vs `x.asType(.float32)` + `decode.hadamard32`).
- **W8G.2 — V2 Zero-Register-Pressure Fused `JANGHDenseFastGateUpSiLU` (`M = 1..4`) + Shared H32 & Cached Split-K Meta (`M >= 5`) (`JANGHProjectionKernel.swift`, `JANGHPrefillKernel.swift`, `JANGHDenseModelPreparation.swift`, `Qwen35.swift`)**:
  - `M == 1` (`singleGateUpKernel`): preloads `values[16]` ONCE per K-block and streams 2 gate + 2 up rows/simdgroup with zero `w[16]` register arrays, eliminating the separate `up_proj`, `_vlmCompiledSwiGLU`, redundant `hadamard32`, and both `[1, 17408]` intermediate HBM tensors (`-256` dispatches/step across 64 layers!).
  - `M = 2..4` (`fusedGateUpKernel` V2): reuses a single `w[16]` register buffer sequentially across `gate` then `up` (halving register pressure vs dual `gw+uw` arrays), emitting BF16 RNE-rounded `silu(gate) * up` directly.
  - `M >= 5` (`DFlash2` `b=16` verify, `B >= 8`, prefill `M = 512`): shares a single `rowRotation(x)` across `gate` & `up` (`-64` H32 dispatches/step) and caches `projectDenseSplitK`'s 4-int `meta` `MLXArray` (`-192` host allocations/step).
  - *Kernel Engineering Lesson (Rejected Prefill Fusion)*: Fusing `gate+up+silu+H32` inside 64×64 NAX prefill `projectSorted` regressed `-4.8%` (`5.96 -> 6.25 ms/layer` on `M = 512`) due to halved threadgroup occupancy from dual weight tiles + H32 shared memory; keeping the zero-cost shared H32 rotation with separate 64×64 NAX tiles avoided any prefill regression.
  - *Hardware Crossover Discovery*: Warm-clock microbenchmarks across BOTH M5 Max NAX and M1–M4 (`NO_NAX=1`) proved `M = 1..4` wins `1.21x–2.50x` (`-5.3` to `-56.1 ms/step`), while Split-K NAX/Steel wins cleanly at `M >= 5` (`1.03 ms` flat vs `1.63–2.14 ms`), pinning `multiRowMaxM = 4`.

| Benchmark / Model (`erics-m5-max.local`) | Wave 8F Control | **Wave 8G Default** | **Measured Delta** | Parity & Notes |
|---|---|---|---|---|
| **Microbench `Q3.8-27B` MLP `M=1 / M=2 / M=4`** (`NO_NAX=1` warm) | `0.474 / 1.032 / 1.011 ms` | **`0.392 / 0.441 / 0.738 ms`** | **`1.21x / 2.34x / 1.37x`** (`-5.3 / -37.9 / -17.5 ms/step`) | 100% bitwise `multiRowQMV`; `<1e-2` relErr fused GateUpSiLU |
| **Live `Qwen3.8-27B-JANGH2` AR (`B=1`, NAX, 10 prompts)** | `23.77 / 24.49 / 24.93 / 25.13` tok/s | **`26.91 / 27.06 / 26.90 / 26.91`** tok/s | **`+13.2%` prose / `+10.5%` code / `+7.9%` easy_code** | All 4 buckets faster; pure Metal 3 |
| **Live `Qwen3.8-27B-JANGH2` AR (`B=1`, M1–M4 `NO_NAX=1`)** | `26.40 / 26.57 / 26.73 / 26.82` tok/s | **`27.91 / 28.04 / 28.15 / 28.20`** tok/s | **`+5.1% to +5.7%` across all 4 buckets** | Older M1–M4 chips gain full AR speedup |
| **Live `Qwen3.8-27B-JANGH2` `B=2` Concurrent (NAX / `NO_NAX=1`)** | `3.98 s` NAX / `3.59 s` `NO_NAX=1` | **`2.45 s` NAX / `2.31 s` `NO_NAX=1`** | **`1.62x` (`+62.4%`) NAX / `1.55x` (`+55.4%`) M1–M4!** | `BatchEngine B=2 concurrent: passed` on both |
| **Live `Qwen3.8-27B-JANGH2` `B=4` Concurrent (M1–M4 `NO_NAX=1`)** | `8.70 s` (solo `3.26 s`) | **`8.19 s` (solo `2.78 s`)** | **`+6.2%` `B=4` / `+17.3%` solo AR** | `slot 0 vs solo B=1 IDENTICAL ✓` (`[76,128,63,84]`) |
| **Live `Qwen3.8-27B-JANGH2` `DFlash2` (`b=16`, NAX)** | `prose 44.04`, `easy_code 208.92` | **`prose 45.90`**, **`easy_code 209.74`** (peak `223.95`) | **`+4.2%` prose**, `-64` H32 + `-192` meta allocs/verify | `widths=5:1, 16:21`; zero `arFallback` |

**Baseline Real Release `osaurus.app` Swift Dev App Measurements (Pre-Wave-8E/8F/8G Pin, `c1fc3bf`)**:
- Tested 5-arm real HTTP SSE multi-turn + required tool-call + `B=4` concurrent batch matrix in keychain-free Release `osaurus.app` (`127.0.0.1:1337`, `PUT /admin/runtime-settings`, `/admin/cache-stats`, Activity Monitor `phys_footprint`):
  - **`Qwen3.8-27B-JANGH2` (SSD + DFlash2)**: Turn 1 clean `count_lines` tool call (`65.6 tok/s`, `8.51 GB`), Turn 2 warm SSD hit (`235.6 ms` TTFT), Turn 3 (`106.1 tok/s`, `1.44 s` TTFT — caught the exact `+1.23 s` Wave 8D `LaneQMM` `EDGE` PSO stall that Wave 8F eliminates!).
  - **`Qwen3.8-27B-JANGH2` ("Keep Cache in RAM" ON + DFlash2)**: `ram_hits=2`, `ram_entries=10`, Turn 2 warm RAM hit **`213.5 ms`**, Turn 3 **`105.95 tok/s`**, `8.62–9.91 GB` `phys_footprint`.
  - **`Qwen3.8-27B-JANGH2` (True `B=4` AR, `hwm=4`)**: **`62.96 tok/s` aggregate** (`+20%` vs serialized DFlash2 `52.46 tok/s`) with **`14.9x` lower P99 TTFT (`1.01 s` vs `15.03 s`)**!
  - **`Qwen4-35B-A3B-JANG_4M` (SSD vs "Keep Cache in RAM" ON + DFlash2)**: `ram_hits=2`, Turn 2 caught `+1.74 s` Wave 8D `LaneQMM` `EDGE` PSO stall (`1.86 s`), Turn 3 **`123.6 ms` warm RAM hit (`138.2 ms` SSD)**, **`123.12 tok/s` SSE (`101.78 tok/s` e2e)**, `22.07 GB` `phys_footprint`, `cap=1` (pre-Wave-8F).
  - Re-measuring this exact 5-arm Release `osaurus.app` matrix right after pinning Waves 8E–8G will directly verify Wave 8F's `LaneQMM` stall elimination, `Qwen4-35B` `cap=1 -> cap=4`, 4K-block SSD dedup, and Wave 8G's `B=1..4` speedup inside the real app.

**Porting Blueprint for `vmlx-py`, `mlx-studio`, and `trex` (Rust)**:
1. **Dense Codebook Multi-Row QMV Crossover (`M <= 4` vs Split-K `M >= 5`)**: For dense codebook MLPs (`2/4`-bit Hadamard-32), use a register-shared pure-Metal-3 multi-row QMV + fused Gate+Up+SiLU kernel for `M = 1..4` (reusing a single `float w[16]` buffer sequentially across `gate` then `up`, zero `w[16]` buffer at `M = 1`), and hand off to Split-K MMA (`M = 5..16`) or tiled GEMM (`M > 16`) with a **shared single H32 rotation** across `gate` and `up` — never fuse dual weight tiles + H32 into a single 64×64 NAX prefill kernel (`-4.8%` occupancy cliff).
2. **Zero Per-Step `meta` Allocations**: Cache small `[M, N, K, SPLITK]` shape metadata arrays (or specialize as compile-time constants) so 64-layer models never emit 192 host-to-GPU metadata allocations per verify step.

---

### 17.11 Wave 8E–8G Live Release `osaurus.app` Proof & Wave 9A (`2026-12-05`)

#### Real Release `osaurus.app` Verification (`vmlx-swift` `744545f`, M5 Max 128 GB, `temp=0`, `max_tokens=256`, `mode=performance`, `conc=4`)
| Workload (Real HTTP/SSE + `CacheCoordinator` + `BatchEngine`) | Pre-Wave-8E/8F/8G (`c1fc3bf`) | Wave 8E–8G (`744545f`) | Delta |
|---|---|---|---|
| `Qwen3.8-27B-JANGH2` SSD + DFlash2 (3-turn tool loop) | T2 `235.6 ms`, **T3 `1,440 ms` TTFT**, T1 `65.6 tok/s` | T2 **`209.7 ms`**, **T3 `205.4 ms` TTFT**, T1 `67.3`, T3 `90.8 tok/s` | **`7.0x` faster T3 TTFT** (PSO stall gone), `8.76 GB`, 0 leaks |
| `Qwen3.8-27B-JANGH2` Keep Cache in RAM + DFlash2 | T2 `213.5 ms`, `ram_hits=2` | T2 **`191.7 ms`**, T3 **`186.6 ms`**, T3 `95.6 tok/s` | `ram_hits=2`, `ram_entries=6`, `9.71 GB`, 0 leaks |
| `Qwen3.8-27B-JANGH2` True `B=4` AR (`mtp=off`) | `~63.0 tok/s` agg | **`65.66 tok/s` pure decode agg** (`hwm=4`) | `14.0 GB`, 0 leaks |
| `Qwen3.8-27B-JANGH2` 4K-Block SSD Dedup (`4.4K` tok, 6 stores) | `~3.47 GB` monolith | **`1.12 GB` total** (`blocks/`: 1 file = `256 MB`) | **`-68%` SSD bytes**, T2/T3 `241.6 / 236.0 ms`, `103.9 tok/s` T3 |
| `Qwen4-35B-A3B-JANG_4M` SSD + DFlash2 (3-turn tool loop) | **T2 `1,860 ms` TTFT**, T3 `123.12 tok/s` | **T2 `366.3 ms` TTFT**, T3 **`137.7 ms`**, **`131.24 tok/s`** | **`5.1x` faster T2 TTFT**, **`+6.6%` T3 decode**, `21.21 GB` |
| `Qwen4-35B-A3B-JANG_4M` Keep Cache in RAM + DFlash2 | T3 `123.6 ms`, `ram_hits=2` | T2 **`349.2 ms`**, T3 **`121.4 ms`**, `129.5 tok/s` (`105.9` e2e) | `ram_hits=2`, `ram_entries=6`, `21.59 GB`, 0 leaks |
| `Qwen4-35B-A3B-JANG_4M` True `B=4` AR (`mtp=off`) | `cap=1` (serialized) | **`152.83 tok/s` pure decode agg** (`35.2–39.8 tok/s`/slot, `hwm=4`) | **True `B=4` Qwen4Exp batching live in-app**, `21.53 GB` |

#### Wave 9A (`perf/wave9a-qwen4-mtp-ple-batch-kv`) — Shipped & Measured on `erics-m5-max.local`
1. **W9A.1 (`Qwen4ExpPLE.dilatedConvKernel` `batch >= 1`)**: Generalized fused dilated conv+SiLU+add Metal kernel (`grid.z = batch`, `full_shape[1]`, `gated_shape[1]`), eliminating the 4-tap unfused BF16 fallback loop on `B > 1` for `Qwen4-35B`, `Allosaurus-125B`, and `Qwen3.8-Flash-Next`.
2. **W9A.2 (Hoisted Batched `offsetArray` `MLXFast.RoPE` in `Qwen4ExpAttention`)**: Collapses `2*B` per-slot RoPE launches into `2` batched RoPE launches per QSA layer (`-60` to `-360` launches/step at `B=4..16`).
3. **W9A.3 (`Qwen35` Compiled `sharedExpert` for `B = 2..16`)**: Extends compiled fused `silu(gate)*up` + `sigmoid*shared` to batched decode `[B, 1, K]`.
4. **W9A.4 (`Qwen4Exp` Deferred PLE Prefetch + Bit-Exact Native MTP Verify Cleanup)**: Defers PLE NVMe prefetch after Layer-0 `asyncEval` on `seqLen == 1` (`B >= 1`), re-enables bit-exact `fuseHCCombineNorm` + `fuseGDNQKNorm` (`-132` norm launches/verify) and `linearSparseBlocks` (`attendSparseQSA` at `32K..1M`) during Native MTP verify. (Rejected enabling `Qwen4ExpHCMegakernel` by default on Native MTP verify because FP32 reduction order shifted greedy parity vs AR; rejected lowering `BatchEngine` `LaneQMM` min batch from `8 → 2` after A/B isolation proved `+3.06 s` NAX / `+0.68 s` `NO_NAX=1` regression at `B=4`.)
5. **W9A.5 (`JANGHRoutedDecodeBlock` `B >= 7/8` Prefill-Tile Cliff Fix)**: Keeps `M <= 16` sparse MoE on the decode path whenever `pairs < 1.5 * experts` instead of hard-switching to 64-row NAX prefill tiles at `pairs >= 64`.
6. **W9A.6 (`QuantizedKVCache` & `TurboQuantKVCache` Symbolic `.causal` Mask)**: Overrides `makeMask` to return bottom-right-aligned `.causal` at `offset > 0` (`windowSize == nil && !returnArray`), eliminating multi-GB `[chunk, N]` Bool mask allocations on long prefill and unlocking `QuantizedFlashDecodeAttention` on `L = 2..16` SpecDec/MTP verify.

**Measured Wave 9A Results (`erics-m5-max.local`)**:
- `Qwen4-35B-A3B-JANGHT3.0` (`26 GB`) `B=4` NAX: **`2.94 s → 2.53 s` (`-14.0%` wall / `+16.2%`, `141.5 tok/s` agg)**, `slot 0 vs solo IDENTICAL ✓`.
- `Qwen4-35B-A3B-JANGHT3.0` (`26 GB`) `B=4` M1–M4 `NO_NAX=1`: **`3.50 s → 2.80 s` (`-20.0%` wall / `+25.0%`, `119.3 tok/s` agg)**, `slot 0 vs solo IDENTICAL ✓`.
- `Allosaurus-v0.1-125B-A6B-JANGH2` (`88 GB` disk / `35.4 GB` resident): AR `63.0 tok/s`; Native MTP `D=3` `56.7 → 57.1 tok/s` (100% bit-exact with baseline) + `32K..1M` sparse QSA verify unlocked.
- `QuantizedFlashDecodeAttention` `L=4` at `offset=96`: eligible & `maxDiff < 0.02` on Q4 and Q8 (both NAX and `NO_NAX=1`).

#### Porting Blueprint (`vmlx-py` / `mlx-studio` / `trex`)
- Always keep `LaneQMM` batch installation gated at `B >= 8` (below `B = 8`, native QMV wins cleanly on both M5 NAX and M1–M4).
- Append-only quantized/compressed KV caches (`QuantizedKVCache`, `TurboQuantKVCache`) return keys trimmed to `prevOffset + n`, so bottom-right `.causal` is exact at every `offset >= 0` — never materialize `[chunk, N]` Bool masks for them.
- Gate sparse MoE decode vs sorted prefill tiles on `avgRowsPerExpert = (M * routes) / numExperts < 1.5` rather than a fixed `pairs < 64` threshold.

#### Next Wave Roadmap (Wave 9B–9D)
- **Wave 9B (Shipped Below)**: `JANGTFastDecode` `M=1..16` inline H128 + direct `outputDType` + generalized routes, Zero-Copy Circular-Ring `DFlash2` Split-KV Attention, and Persistent `BatchEngine` SSM Pool.
- **Wave 9C (Adaptive Native MTP Megakernels, Cache-Wipe Fixes & Controller Upgrades)**:
  - Eliminate cold-start, 256-token calibration, and hybrid `MambaCache` demotion `mtpCache` wipes + copy-proposer `lm_head` waste + `consumerWaitTotal` clock mismatch (`NativeMTPTokenIterator.swift`).
  - Row-exact multi-row Metal 3 `Qwen4ExpHCMegakernel` (BF16 & Q8), 4-bit `RowExactAffineQMV` `L=5..8`, QSA `shortKeyOnly` + fused `transposeSigmoidGateKernel` during verify, `nativeMTPForward` last-row slice + `nativeMTPPrime` head skip (`Qwen4Exp.swift`, `Qwen35.swift`).
  - Batched GDN `callTailGated` + `outProj` during verify & state-only `vlmGatedDeltaCommitTree` (`-65%` partial-accept commit cost across 36–48 GDN layers).
  - Expert-deduplicated row-exact `JANGH2` MoE (`MoEExpertBucketizer`) for `2 <= T <= 16` + clock-tracking `NativeMTPDepthChooser`.
- **Wave 9D (Sustained `128K → 1M`, Dense `JANGH2` `M=5..8`, Cold Prefill & `DeepSeek-V4.1`)**:
  - Tiled Q4/Q8 FlashAttention prefill (`L > 16`, O(1) scratch RAM) + fused TurboQuant Split-KV attention deleting persistent FP16 `unifiedKeys`/`unifiedValues` (`77 GiB → 15 GiB` at 1M on `Qwen3.8-27B`).
  - `Qwen4ExpQSA` fused indexer score + 2-stage block-64 top-k + `QuantizedQSAKVCache` (discarding committed raw `indexerKeys`).
  - `< 16 KB` NAX Gate+Up prefill (2 TGs/core), 64-thread Steel `JANGTPrefillKernel` + inline `H32` `JANGHPrefillSource.steel`, single-dispatch fused Metal Chunk-32 WY GDN prefill, and `DeepSeek-V4.1` Q4-direct Indexer + `L=2..8` MLA SplitAttention.

---

### 17.12 Wave 9B Live Verification Scorecard (`erics-m5-max.local`) — `JANGHT` `M=1..16` Inline + Direct Dtype, Zero-Copy `DFlash2` Ring Attention & Persistent `BatchEngine` SSM Pool (`2026-12-05`)

**What Wave 9B Landed (`perf/wave9b-janght-m16-dflash2-ring-ssm-pool`)**:
1. **W9B.1 (`JANGTFastDecode.swift`, `JANGTRoutedExpertLayer.swift`) — `M=1..16` Inline H128, Direct `outputDType`, Generalized Routes & Pure-Trellis `combinedMultiRow`**:
   - Raised inline H128 gate/up & down max rows from `4 → 16` (`VMLX_JANGT_INLINE_GU_MAX_M`, `VMLX_JANGT_INLINE_DN_MAX_M`, default `16`), generalized `downCombinedInlinePSG(slots:)` (`4/3/2/1`) to support arbitrary route counts (`4, 6, 8, 12, 16`, unlocking `MiniMax-M3.1` `routes=4` and `DeepSeek-V4.1` `routes=6`), emitted directly in `outputDType` (`bfloat16`/`float16`/`float32`, eliminating `40–64` trailing `.asType` launches/step), emitted `outputDType: .float16` from `gateUpH32Group` fallback (`2×` less hidden DRAM), and enabled `combinedMultiRow: true` on pure-trellis `JANGTFastDecode.down`.
2. **W9B.2 (`KVCache.swift`, `DFlash2Kernels.swift`, `DFlash2DraftModel.swift`) — Pure Metal 3 Zero-Copy Circular-Ring `DFlash2` Attention**:
   - Added `RotatingKVCache.RawRingView` + `rawRingView()` exposing exact zero-copy circular-ring bounds matching `temporallyOrderedKV()`.
   - Added pure Metal 3 (`<= 8 KB` TG SRAM, NAX-free, Linux `#if canImport(Metal)` guarded) `ringBlockAttnSinglePassKernel` (`activeCtx < 256`) and 2-stage Split-KV `ringBlockAttnSplitStage1Kernel` / `ringBlockAttnSplitStage2Kernel` (`activeCtx >= 256`, opt-out `VMLX_DFLASH2_RING_ATTN=0`) that directly attend over the circular ring + transient `propKeys`/`propValues` with analytical sliding + causal/bidirectional masking — **0 `temporallyOrderedKV` copies, 0 `concatenated` copies, 0 Bool mask allocations**.
   - *Numerical Precision Finding*: M5 Max NAX FP32 SDPA truncates inputs to TF32 (`~1.5e-3` error vs CPU FP64), whereas `DFlash2Kernels.ringBlockAttention` accumulates in full IEEE-754 FP32 (`3e-8` max error vs CPU FP64 across wrapped `keep=0/4`, sliding/causal/bidirectional, `D=64/128/256`, and Split-KV!).
3. **W9B.3 (`BatchArraysCache.swift`, `BatchCacheList.swift`, `BatchEngine.swift`) — Persistent `BatchEngine` SSM/Mamba Pool**:
   - Added `BatchArraysCache.syncStepOffsets()` and `PersistentBatchSSMGroup` reuse across consecutive `B > 1` decode steps with unchanged `slotIDs` (`VMLX_BATCH_PERSISTENT_SSM=0` opt-out), flushing `splitBack()` ONLY on batch-membership change, slot finish/cancel/finishEarly/error, `B == 1` transition, or shutdown — eliminating `0.5–4.6 GB/step` of per-step GDN/conv concat + slice copies across hybrid models while keeping graph depth `O(1)` via `asyncEval`.

| Benchmark / Model (`erics-m5-max.local`) | Control Arm | **Wave 9B Default** | **Measured Delta** | Parity & Tests |
|---|---|---|---|---|
| **`Qwen4-35B-A3B-JANGHT3.0` `B=4`** (M5 Max NAX) | `PERSISTENT_SSM=0`: `4.53 s` (`90.1 tok/s` agg) | **`3.35 s` (`121.8 tok/s` agg)** | **`-26.0%` wall / `+35.2%` throughput!** | `IDENTICAL ✓` (`[36,208,78,86]`) |
| **`Qwen4-35B-A3B-JANGHT3.0` `B=4`** (M1–M4 `NO_NAX=1`) | `PERSISTENT_SSM=0`: `4.40 s` (`90.9 tok/s` agg) | **`3.87 s` (`103.4 tok/s` agg)** | **`-12.0%` wall / `+13.7%` throughput!** | `IDENTICAL ✓` (`[36,219,57,88]`) |
| **`Qwen3.8-27B-JANGH2` `B=4`** (M1–M4 `NO_NAX=1`) | `PERSISTENT_SSM=0`: `7.52 s` | **`7.36 s`** | **`-2.1%` wall** | `IDENTICAL ✓` (`[76,136,63,84]`) |
| **`Qwen4-35B-A3B-JANGHT3.0` `DFlash2`** (`2200`-tok wrapped ring, NAX) | `RING_ATTN=0`: `code 100.31`, `easy_code 148.05` | **`code 111.21`**, **`easy_code 165.31`** | **`+10.9%` code / `+11.7%` easy_code** | `prose 66.06`, `easy_prose 339.72`; exact parity |
| **`Qwen4-35B-A3B-JANGHT3.0` `DFlash2`** (`2200`-tok wrapped ring, M1–M4 `NO_NAX=1`) | `RING_ATTN=0`: `code 81.89`, `easy_prose 205.26` | **`code 87.18`**, **`easy_prose 226.76`** | **`+6.5%` code / `+10.5%` easy_prose** | `easy_code 122.26`, `prose 67.15`; exact parity |
| **Unit Suites (`Wave9BJANGTDFlash2RingAndSSMPoolTests`, `JANGTFastDecodeTests`)** | — | **4/4 NAX + 4/4 `NO_NAX=1` + 6/6 `JANGT` PASSED** | `0.38 s` / `0.37 s` / `9.37 s` | CPU FP64 `maxDiff = 3e-8`; `R=1..16` & DSpark verify == decode |

#### Porting Blueprint (`vmlx-py` / `mlx-studio` / `trex`)
- **Zero-Copy Circular-Ring SpecDec Attention**: Expose `(ringKeys, ringValues, ringLen, keep, writePos, totalTokens)` directly from `RotatingKVCache` and map logical token index `t` to physical slot `t < keep ? t : keep + ((startPos + (t - keep)) % (ringLen - keep))` inside a pure Metal 3 single-pass (`activeCtx < 256`) / 2-stage Split-KV (`activeCtx >= 256`) kernel, reading transient `[B, H_kv, qLen, D]` proposed KV directly without ever calling `temporallyOrderedKV()` or `concatenated()`.
- **Persistent Batched Recurrent State Pool**: For hybrid GDN/Mamba continuous batching, keep the merged `[B, ...]` recurrent state live across consecutive `B > 1` decode steps whenever `activeSlotIDs` is unchanged (only syncing `slot.offset` each step and appending the merged tensors to `asyncEval`), and flush `splitBack()` strictly on membership changes, slot completion/cancellation, `B == 1` transitions, or shutdown.
- **Inline H128 Trellis Epilogue**: Emit directly in `outputDType` (`bfloat16`/`float16`) inside fused trellis down-combine kernels and emit `.float16` hidden activations from `gateUp` so both inline (`M <= 16`) and multi-row fallback paths halve hidden DRAM traffic and eliminate trailing `.asType` launches.

---

### 17.13 Wave 9C Live Verification Scorecard (`erics-m5-max.local`) — Adaptive Native MTP Megakernels, `mtpCache` Preservation, Batched GDN Tail & State-Only Commit (`2026-12-05`)

**What Wave 9C Landed (`perf/wave9c-adaptive-native-mtp-megakernels`)**:
1. **W9C.1 (`NativeMTPTokenIterator.swift`) — Eliminated All 3 `mtpCache` Wipes + Clock/Copy-Proposer Fixes**:
   - **Cold-start `arSafety` wipe**: Skips wasted initial `makeDrafts`, folds the bridge + seed AR step 1 via `nativeMTPPrime` into the prompt-primed `mtpCache` (`VMLX_MTP_PRESERVE_PRIMED_HEAD != "0"`), preserving prompt priming into verify cycle #1 while keeping AR step timing unbiased.
   - **256-token periodic calibration wipe**: Folds verified pairs + cal AR step 1 via `nativeMTPPrime` and resumes with `preserveHeadCache: true`.
   - **Hybrid `MambaCache` demotion wipe**: Enables `supportsHeadPreservingBlockDemotion` for staged hybrid verify and wires `preserveConfirmedHead` into `arSafetyDemoteOrPause`.
   - **Copy-proposer `lm_head` waste & `consumerWaitTotal` clock mismatch**: Copy proposer uses `nativeMTPPrime` (skipping `lm_head`) and `recordAdaptiveCycle` / `depthChooser` use `arSafetyClockNow()` excluding consumer wait.
2. **W9C.2 (`Qwen4Exp.swift`) — Row-Exact Multi-Row `Qwen4ExpHCMegakernel` (BF16 & Q8), 4-Bit `L=5..8` QMV Chunking, QSA `shortKeyOnly` + Fused Gate, Last-Row Draft Slice & Active Vocab Subset**:
   - Generalized Metal 3 QMV (`m3DownBF16QMVMultiBody`, `m3UpBF16QMVMultiBody`, `m3DownQ8QMVMultiBody`, `m3UpQ8QMVMultiBody`) to `M = 2..8` with 64-bit `bfloat4` loads, `_Pragma("clang loop unroll(full)")` over compile-time `BM ∈ {4, 8}` (runtime `mbuf[0]` eliminates mid-generation shader recompilation when adaptive depth shifts while preventing thread-local array stack spills!), and `threadgroup bfloat act_bf16[BM * R]` (halving TG SRAM). Defaulted `VMLX_QWEN4_MTP_HC_MEGA != "0"` with `rowExact: isFlashVerify`, cutting 97 mixers per verify from ~1,164 unfused dispatches to 2 dispatches/mixer with 100% bitwise `M = 1` AR parity across M5+ NAX and M1–M4!
   - Chunked 4-bit `RowExactAffineQMV` at `L = 5..8` by `launchRows(bits:)` (2 weight streams vs 5–8), unlocked `Qwen4ExpQSA` `shortKeyOnly` (row-exact `[512..<640]` key slice, `-80%` indexer bandwidth at `<= 2048` ctx) and elementwise `transposeSigmoidGateKernel` during verify, fused `Qwen4ExpMTPZeroCenteredRMSNorm` onto `MLXFast.rmsNorm`, sliced `lastPreMixer` BEFORE `mtp.mixed` + `lm_head` in `nativeMTPForward`, unlocked `draftActiveVocabSplit` (`-38.7%` draft `lm_head` DRAM) for `M >= 1` (`VMLX_QWEN4_MTP_DRAFT_VOCAB_SUBSET != "0"`), and overrode `nativeMTPPrime` to skip `mtp.mixed` + `lm_head` graph build.
3. **W9C.3 (`MLXVLM/Qwen35.swift`, `MLXLLM/Qwen35.swift`, `JANGHFusedGateUpKernel.swift`, `NativeMTPDepthChooser.swift`)**:
   - Enabled single-stream batched `Qwen4ExpCompiledGDNInputs.callTailGated` + `qwen4ExpProjection(outProj, gated)` for `exactRowVerifier` (`VMLX_GDN_BATCHED_TAIL != "0"`), eliminating `36 × (S - 1)` serial `outProj` weight reads per verify on `Allosaurus-125B`.
   - Staged precomputed `g` in `verifyStagingSlots[3]` and switched partial-accept `commitVerifyStaged` (`n < blockLength`) to state-only `vlmGatedDeltaCommitTree` (`VMLX_GDN_STATE_ONLY_COMMIT != "0"`), skipping `computeGatedDeltaG`, `q` reads, and `y` writes across 36–48 GDN layers; removed stale `!recordPrefixCommitStates` guard on `Qwen4ExpGDNQKNorm`; enabled `compileDecodeRegions: true` on `MTPDecoderLayer`; sliced last row before `mtp.norm` + `headLogits` + added `nativeMTPPrime` overrides.
   - Vectorized `JANGHFusedGateUpKernel` `x` loads to 128-bit `float4` when `inputRotation == .hadamard32` (`4×` fewer load ops/K-block across all routed `JANGH` MoE layers).
   - Upgraded opt-in `NativeMTPDepthChooser` (`VMLX_MTP_DEPTH_CHOOSER=1`) with clock-tracking (`cost = base * scale`), context bucketing, monotonic wider-rung cost bounding, 3% switch hysteresis, and sampled-mode support.
   - *Kernel Engineering Lessons (Rejected / Fixed via A/B Isolation)*:
     1. **Rejected `V1` `8 KB` `x_sh` bucketized `JANGH` MoE**: Static `threadgroup float x_sh[4 * 512]` + `32`-float accumulators cut GPU occupancy and spilled registers across all buckets, regressing `Allosaurus-125B` `-17%` to `-44%` in single-knob isolation; removed cleanly.
     2. **Fixed M1–M4 (`NO_NAX=1`) `BM = 8` stack spill**: Looping `for (int m = 0; m < M; ++m)` over a dynamic bound forced LLVM Air to spill `float acc[BM][RN]` to stack memory (`code 80.87 → 75.46` `-6.7%`). Switching to `_Pragma("clang loop unroll(full)") for (int m = 0; m < BM; ++m) if (m < M)` + `threadgroup bfloat act_bf16[BM * R]` swung M1–M4 `code` `+20.3%` (`75.46 → 90.79`) and beat Control across all 4 buckets!

| Benchmark / Model (`erics-m5-max.local`, `300` tok) | Control Arm (Wave 9A) | **Wave 9C Default** | **Measured Delta** | Parity & Notes |
|---|---|---|---|---|
| **`Allosaurus-125B-JANGH2` M5 Max NAX** (`adaptive`, greedy) | `57.41 / 77.72 / 103.90 / 132.37` | **`59.05 / 99.69 / 121.94 / 168.04`** | **`+2.9%` prose / `+28.3%` code / `+17.4%` easy_code / `+26.9%` easy_prose!** | Peaks `113.33` code; fixed Control's Rust AR drift (`std::fmt` ✓) |
| **`Allosaurus-125B-JANGH2` M5 Max NAX** (`DEPTH_CHOOSER=1`) | `57.13 / 78.97 / 110.74 / 142.34` | `54.93` / **`105.75`** / **`122.21`** / `153.60` | **`+33.9%` code** (`opt-in`, default governor wins prose & easy_prose) | Clock-tracking + monotonic bounds verified |
| **`Allosaurus-125B-JANGH2` M1–M4 `NO_NAX=1`** (`adaptive`, greedy) | `56.98 / 90.14 / 100.39 / 128.14` | **`60.48 / 90.79 / 112.18 / 147.96`** | **`+6.1%` prose / `+0.7%` code / `+11.7%` easy_code / `+15.5%` easy_prose!** | All 4 buckets beat Control on older Apple Silicon |
| **`Allosaurus-125B-JANGH2` M5 Max NAX** (`SAMPLED=1`) | — | **`50.29 / 77.41 / 102.87 / 138.52`** | Clean sampled Adaptive Native MTP | Staged commits, zero crashes |
| **Single-Knob Isolation (`128` tok, NAX)** | `56.52 / 79.18 / 98.66 / 113.93` | `HC_MEGA` `63.25/101.07`, `PRIMED` `90.51`, `GDN_TAIL` `61.15/81.55`, `STATE_COMMIT` `61.41/81.67`, `VOCAB_SUB` `61.13/83.31` | Every retained lever wins independently (`+3%` to `+28%`) | Regressive `MOE_BUCKETIZE` V1 removed |
| **Unit Suites (`Wave9C`, `JANGHRoutedPrefill`, `MTPRuntimeFocused`)** | — | **100% PASSED NAX & `NO_NAX=1`** | `0.0` bitwise diff across BF16/Q8 HC & `float4` JANGH | `97/97` `MTPRuntimeFocusedTests` green |

#### Porting Blueprint (`vmlx-py` / `mlx-studio` / `trex`)
- **Zero-Spill Bucketed Multi-Row QMV (`BM ∈ {4, 8}`)**: When writing multi-row row-exact QMV kernels for dynamic speculative verify widths, bucket `BM` to `{4, 8}` with runtime `M` in a tiny uniform buffer AND ALWAYS unroll `for (int m = 0; m < BM; ++m)` with an inner `if (m < M)` guard — never index `acc[m]` with a dynamic loop bound (`m < M`) or LLVM Air spills the accumulator array to stack memory! Store intermediate BF16 activations in `threadgroup bfloat` (not `float`) to halve TG SRAM.
- **State-Only GDN Partial-Accept Commit**: Stage precomputed decay `g` alongside `(k, v, b)` during staged verify and replay accepted prefix `0..<n` through a state-only recurrence kernel (skipping `computeGatedDeltaG`, `q` reads, and `y` writes across all 36–48 GDN layers).
- **Zero-Wipe Adaptive MTP Head Cache**: Never discard a prompt-primed MTP head cache across cold-start AR seed timing, periodic 256-token calibration, or staged-verify demotions; fold confirmed `(hidden, token)` pairs via a logits-free `nativeMTPPrime` hook and slice `nativeMTPForward` to the last row BEFORE the MTP final mixer/norm and `lm_head`.


---

### 17.14 Wave 9D Live Verification Scorecard (`erics-m5-max.local`) — Two-Tier Q4/Q8 FlashAttention-2 Prefill (Up to 1M Context), Dense `JANGH2` 128-Bit Loads & Fused Cold Prefill (`2026-12-05`)

**What Wave 9D Landed (`perf/wave9d-1m-ctx-qkv-prefill-dense-h32`)**:
1. **W9D.1 (`QuantizedFlashDecodeAttention.swift`, `KVCache.swift`) — Two-Tier Fast Quantized Prefill (`L > 16`, Up to 1M Context)**:
   - **Tier A (`dequantBytes <= 512 MiB` & `N >= 2048 || (N >= 1024 && gqa * L >= 2 * D)`)**: Dequantizes only the compact GQA `[B, H_kv, N, D]` K/V tensors (6×–24× smaller than stock's `[B, H_q, L, N]` score tensor!) and routes directly into MLX's fused FlashAttention-2 kernel (NAX on M5+, Steel on M1–M4) with **zero `[B, H_q, L, N]` score tensor** in HBM! Covers up to `128K` context on `Qwen3.8-27B` (`H_kv=4, D=256`) and `256K` on `Qwen4-35B` (`H_kv=2, D=256`).
   - **Tier B (`dequantBytes > 512 MiB`, 256K–1M+ contexts, `.none`/`.causal`)**: Blocked online-softmax `quantizedMM` (`attendPrefill`) tiling `N` into `512..4096`-token slabs (`~32 MiB` BF16 / `~64 MiB` FP32), skipping causal mask generation on 93%–99.9% of non-diagonal slabs, guarding all-masked `-inf` rows against `(-inf) - (-inf) = NaN`, and checkpointing every 2 slabs so physical HBM stays strictly O(1) up to 1M+ tokens.
   - Controlled by `VMLX_QKV_FLASH_PREFILL` (default ON; `=0` disables) and `VMLX_QKV_PREFILL_MAX_DEQUANT_MB` (default `512`).
2. **W9D.2 (`JANGHProjectionKernel.swift`, `JANGHDenseModelPreparation.swift`) — Dense `JANGH2` 128-Bit `float4`/`half4` Loads & Fused Cold Prefill (`M >= 17`)**:
   - Vectorized activation loads/dots in `JANGHDenseFastQMV` (`singleKernel`, `multiRowKernel`, `singleGateUpKernel`, `fusedGateUpKernel`) via `vmlx_jangh_load16` / `vmlx_jangh_dot16` (`float4` 128-bit for FP32 rotated inputs, `half4` 64-bit for FP16, template fallback for BF16) while preserving exact sequential FMA order (`100%` bitwise `admitted=true`).
   - Wired `JANGHDenseLinear.fusedMLP` for `M >= 17` (`VMLX_JANGH_DENSE_FUSED_PREFILL_MIN_M`, default `17`) directly into `JANGHPrefillKernel.projectSorted(..., upPacked:, upScales:, rotateOutput: down.rotation == .hadamard32)` → `down.project2D(fusedHidden, preRotated: rotateDown)`, eliminating separate `up_proj`, `swiglu`, and `down.rowRotation` dispatches + `5.7 GB` of wasted HBM per 512-token cold prefill chunk across 64 dense layers on `Qwen3.8-27B-JANGH2`.
   - *Kernel Engineering Lessons (Rejected via Single-Knob A/B Isolation)*:
     1. **Rejected scalar-FMA QKV prefill kernel (`vmlx_qkv_flash_prefill_v1`)**: At `L = 512`, attention is matrix-unit compute-bound (`NAX` / `simdgroup_matrix`); scalar FP32 FMA ran `5×–6×` slower than `quantizedMM` (`118.2 ms` vs `18.9 ms` at `N=32K`). Switching to Two-Tier `dequantized(K/V) + MLXFast.scaledDotProductAttention` flipped that from `0.16×` to **`1.51×–3.31× FASTER`** AND **`3.0×–5.6×` LESS RAM** on both NAX and M1–M4!
     2. **Rejected 256-thread fused H32 epilogue (`M=1..4`)**: Widening `singleGateUpKernel` from `64` threads (`4,352` TGs, zero barriers) to `256` threads (`544` TGs + `threadgroup_barrier` + `4` rows/SG) lost `-2.4%` AR (`24.67 → 24.08`) and `-4.0%` B=4 (`7.92 s → 8.24 s`), outweighing `<1 ms` of `rowRotation` savings; reverted cleanly.
     3. **Verified universal `M >= 17` crossover (`M=5..16` Split-K vs Fused)**: On `Qwen3.8-27B-JANGH2` `DFlash2` (`H32` reverted), Split-K beat unsplit Fused at `M=5..16` on **both** M5 Max NAX (`46.31/64.48` vs `42.42/51.16`) **and** M1–M4 `NO_NAX=1` (`31.12/42.54` vs `30.29/38.75`), while Fused `M >= 17` won cold prefill on both (`-4.9%..-5.1%` NAX, `-1.5%` M1–M4).

| Benchmark (`erics-m5-max.local`, Release) | Control / Stock | **Wave 9D Default** | Delta / RAM |
|---|---:|---:|---|
| **QKV Flash Prefill `N=2K` (`Qwen3.8-27B`, `D=256`, Q4, `L=512`, NAX)** | `3.65 ms` (`87.7 MB`) | **`1.10 ms` (`28.6 MB`)** | **`3.31×` faster**, **`3.1×` less RAM** (`maxDiff 2.4e-4`) |
| **QKV Flash Prefill `N=4K` (`L=512`, NAX / M1–M4 `NO_NAX=1`)** | `4.77` / `4.82 ms` (`139 MB`) | **`1.59` / `1.57 ms` (`38.9 MB`)** | **`3.00×` / `3.07×` faster**, **`3.6×` less RAM** |
| **QKV Flash Prefill `N=16K` (`L=512`, NAX / M1–M4 `NO_NAX=1`)** | `13.39` / `13.00 ms` (`447 MB`) | **`6.12` / `6.07 ms` (`100.4 MB`)** | **`2.19×` / `2.14×` faster**, **`4.4×` less RAM** |
| **QKV Flash Prefill `N=32K` (`L=512`, NAX / M1–M4 `NO_NAX=1`)** | `26.66` / `26.73 ms` (`857 MB`) | **`12.11` / `12.04 ms` (`182.6 MB`)** | **`2.20×` / `2.22×` faster**, **`4.7×` less RAM** |
| **QKV Flash Prefill `N=64K` (`L=512`, NAX / M1–M4 `NO_NAX=1`)** | `39.31` / `40.03 ms` (`1,677 MB`) | **`26.11` / `25.91 ms` (`346.6 MB`)** | **`1.51×` / `1.54×` faster**, **`4.8×` less RAM** |
| **QKV Flash Prefill `N=128K` (`L=512`, NAX / M1–M4 `NO_NAX=1`)** | `>3.8 GB` transient | **`50.41` / `49.59 ms` (`674.6 MB`)** | **`>5.6×` less RAM**, linear scaling |
| **`Qwen3.8-27B-JANGH2` Cold Prefill `4K` (NAX, TokenIter / BatchEngine)** | `6,177` / `6,523 ms` | **`5,875` / `6,192 ms`** | **`-4.9%` / `-5.1%` TTFT**, identical tokens |
| **`Qwen3.8-27B-JANGH2` Cold Prefill `4K` (`NO_NAX=1`, TokenIter / BatchEngine)** | `14,740` / `15,511 ms` | **`14,526` / `15,319 ms`** | **`-1.5%` / `-1.2%` TTFT**, identical tokens |
| **`Qwen3.8-27B-JANGH2` `DFlash2` (`200` tok, NAX prose / code)** | `43.74` / `62.87 tok/s` | **`46.31` / `64.48 tok/s`** | **`+5.9%` prose / `+2.6%` code** |
| **`Qwen3.8-27B-JANGH2` `DFlash2` (`200` tok, M1–M4 `NO_NAX=1` prose / code)** | `31.12` / `42.54 tok/s` | **`31.12` / `42.54 tok/s`** | Zero regression; preserves Split-K `M=5..16` |
| **Unit Suites (`Wave9D` + `Wave8G` + `Wave8D`, NAX & `NO_NAX=1`)** | — | **16/16 PASSED** (`5.69 s` / `2.36 s`) | Tier-A + Tier-B NaN-free + bitwise `admitted=true` |

---

### 17.15 Wave 9E Live Verification Scorecard (`erics-m5-max.local`) — Direct `TurboQuantKVCache` Split-KV Flash-Decoding (`5.9×` Less KV RAM, `2.0–2.7×` Faster SSD Restore) & Fused `Qwen4ExpQSA` Indexer Scorer (`2026-12-05`)

**What Wave 9E Landed (`perf/wave9e-direct-turboquant-splitkv-prefill`)**:
1. **W9E.1 (`TurboQuantFlashAttention.swift`, `TQEncoder.swift`, `TurboQuantKVCache.swift`, `CompilableTurboQuantKVCache.swift`, `AttentionUtils.swift`) — Direct Orthogonal-Domain Split-KV Flash-Decoding Deleting Persistent FP16 `unifiedKeys`/`unifiedValues`**:
   - Previously, `TurboQuantKVCache` decoded its entire compressed prefix back into persistent FP16 `unifiedKeys`/`unifiedValues` buffers on both `compressFloatKV` and `restoreCompressed` (negating TurboQuant's ~5–6× KV RAM savings and burning `~1.3 s` + `+2.5 GB` peak footprint on every 10K SSD restore), AND `sinkData`/`tailData` slices held zero-copy views pinning the full source FP16 KV buffer in GPU memory.
   - Wave 9E adds a pure Metal 3 3-dispatch orthogonal-domain Split-KV kernel (`VMLX_TQ_FLASH_ATTN != "0"`, 100% M1–M5+ universal):
     - `prepQueryKernel`: Multi-SG L1-shared in-register Sylvester Hadamard `q_rot = H * diag(signs_K) * (scale * q)` + coalesced FP16 `half2` row-dot `q_qjl = q_rot @ S_scaled^T` (`qjlSTransposedScaled` precomputed once in FP16 on shared `TQEncoder.EncoderState.shared(...)`, 128 KB at `D=256`).
     - `pass1Kernel`: Compile-time `SG_PER_TG`-unrolled Collaborative GQA TG dequantization (`6×` less unpack work for `Qwen3.8-27B`, `8×` for `Qwen4-35B`/`Allosaurus`), zero `simd_shuffle` instructions in Phase A, direct L1-coalesced loads, division-free incremental `(w3, p3)` + branchless 60-bit `ulong` 3-bit bitfield extraction (`ulong(w0) | (ulong(w1) << 30)`), direct hardware constant-buffer codebook lookup (`k_cb[c]` / `v_cb[c]`), bank-conflict-free `half2` TG tiles (`k_sh[u][p][lane]`, `sgn_sh[u][p][lane]`, `v_sh[u][p][lane]`), and pure `half2` FMA + tile-accumulated FP32 `o_reg` in Phase B.
     - `pass2AndExactMergeKernel`: Fused Split-KV reduction + in-register Sylvester inverse Hadamard (`diag(signs_V) * H`) + zero-copy online-softmax merge over exact float `sink`, `tail`, and `window` regions (chunked at `L = 16` for multi-turn continuation so `unifiedKeys` is never materialized).
   - Detached `sinkData`/`tailData` into compact Metal buffers (`TQEncoder.detachedCopy`) and evaluated them immediately in `compressFloatKV` so MLX releases the source FP16 KV buffers right away; deduplicated per-layer `EncoderState` via `TQEncoder.EncoderState.shared(...)`; kept `CompilableTurboQuantKVCache.prefersDirectCompressedStorage = false` so compiled decode graphs remain intact.
   - *Kernel Engineering Lessons (Iterative Optimization `v1 → v9`: `~5.0 ms → 0.54 ms` at 64K)*:
     1. **64-bit integer `/ 10u` inside 3-bit loop (`~5.0 → 1.75 ms`)**: Replacing per-token `/ 10u` with incremental `(w3, p3)` stepping cut latency `~2.9×`.
     2. **7-way `selp` LUT + per-head duplicate unpack (`1.75 → 0.95 ms`)**: Collaborative GQA TG dequantization (`6×` fewer unpacks) + 60-bit `ulong` shift cut `pass1` nearly in half.
     3. **Dynamic-bound `scores[8]` thread-private stack spill (`0.95 → 0.67 ms`)**: Templating `SG_PER_TG` and fully unrolling `u = 0 ..< SG_PER_TG` promoted `scores[]` to registers and cut TG SRAM `8.4 → 6.2 KB`.
     4. **Cross-lane `simd_shuffle` throughput bottleneck (`0.63 → 0.43 ms`)**: A/B comparing register-only `G=3` (`1.08 ms`, 2× unpacks) vs collaborative TG (`0.63 ms`, 1× unpack) proved Phase A's 20 arbitrary `simd_shuffle`s/token were the final bottleneck; replacing them with direct L1 loads + constant-buffer `k_cb`/`v_cb` dropped `pass1` to **`0.43–0.44 ms`**, beating legacy FP16 SDPA at 64K–128K on both NAX and M1–M4!
2. **W9E.3 (`Qwen4ExpQSA.swift`) — Single-Pass Pure Metal 3 Fused QSA Indexer Scorer (`VMLX_QSA_FUSED_SCORE != "0"`)**:
   - Replaces the 5-to-8 dispatch `[B, H_idx, S, N_blk]` `matmul -> cast -> maximum(0) -> sum(axis: 1) -> / sqrt(D) -> causal where` chain across `select`, `selectedTokenMask`, and `selectTree` with `vmlx_qsa_indexer_score_v2`:
     - `S == 1` (`H_idx <= 8`, all contexts `16K..1M`): hoists all query heads into registers once and sweeps 16 pooled blocks/simdgroup (zero intermediate `[B, H_idx, 1, N_blk]` DRAM traffic).
     - `2 <= S <= 32` (`S * nBlk <= 131_072`, covering MTP/DFlash2 verify up to 64K–256K): loads each pooled block once into registers across all `S` rows and `H_idx` heads with inline causal `-inf` masking; routes larger `S * nBlk > 131_072` back to matrix-unit GEMM cleanly.
3. **Rejected via A/B Isolation — `< 16 KB` Shared-`Wg` NAX Gate+Up Cold Prefill (`VMLX_JANGH_NAX_SHARE_WG`)**:
   - Reusing `Wg` (`18.4 → 9.2 KB`) sequentially for gate then up on M5 Max NAX regressed `Allosaurus-125B` 5K cold prefill by **`-3.5%` (`3.54 → 3.67 s`, `step=512`)** and **`-2.2%` (`3.07 → 3.14 s`, `step=2048`)** because doubling TG barriers (2 → 4/K-step) and reloading `Atile` twice outweighed TG SRAM savings on M5 Max's 64 KB SRAM/core; reverted cleanly.

| Benchmark / Model (`erics-m5-max.local`) | Control / Legacy | **Wave 9E Default** | **Measured Delta** |
|---|---:|---:|---|
| **W9E.1 Direct TQ Split-KV `N=64K` (`Q27B D=256 3-bit`, NAX / `NO_NAX=1`)** | `0.55` / `0.56 ms` (`323.0 MB`) | **`0.55` / `0.54 ms` (`54.6 MB`)** | **`1.00–1.03×` speed, `5.92×` LESS KV RAM**, `maxDiff=0.00000` |
| **W9E.1 Direct TQ Split-KV `N=128K` (`Q27B D=256 3-bit`, NAX / `NO_NAX=1`)** | `1.02` / `1.04 ms` (`645.0 MB`) | **`0.98` / `0.95 ms` (`108.2 MB`)** | **`1.04–1.09×` FASTER, `5.96×` LESS KV RAM**, `maxDiff=0.00000` |
| **W9E.1 Live `Qwen3.8-27B-JANGH2` `10.4K` Multi-Turn TQ+SSD (NAX)** | `peak 26.47 GB`, T1 `16.89 s`, T2 TTFT **`2.096 s`** | **`peak 23.98 GB`**, T1 **`13.83 s`**, T2 TTFT **`1.030 s`** | **`-2.49 GB` Activity Monitor peak**, **`2.03×` faster T2 SSD restore**, exact recall |
| **W9E.1 Live `Qwen3.8-27B-JANGH2` `10.4K` Multi-Turn TQ+SSD (`NO_NAX=1`)** | `peak 26.47 GB`, T2 TTFT `2.096 s` | **`peak 23.98 GB`**, T2 TTFT **`0.774 s`** | **`-2.49 GB` peak**, **`2.71×` faster T2 SSD restore**, exact recall |
| **W9E.3 Fused QSA Scorer `S=1` (`16K / 64K / 128K / 256K / 1M`, NAX)** | `0.212 / 0.269 / 0.339 / 0.442 / 0.396 ms` | **`0.058 / 0.073 / 0.113 / 0.170 / 0.261 ms`** | **`3.66× / 3.67× / 3.00× / 2.59× / 1.52×` FASTER** (`1.32–3.78×` `NO_NAX=1`) |
| **W9E.3 Fused QSA Scorer `S=8` (`16K / 64K`, NAX / `NO_NAX=1`)** | `0.351 / 0.335 ms` (`0.344 / 0.339 ms`) | **`0.097 / 0.187 ms`** (`0.086 / 0.185 ms`) | **`3.64–4.01×` (`16K`) / `1.39–1.86×` (`64K`)**, matrix crossover `>64K` |
| **W9E.3 Live `Allosaurus-125B` `10.4K` Multi-Turn Native MTP=4 (NAX)** | T2 `prompt 0.472 s`, `ttft 0.539 s`, `wall 0.96 s` | T2 **`prompt 0.443 s`**, **`ttft 0.508 s`**, **`wall 0.91 s`** | **`-6.1%` T2 prompt / `-5.8%` T2 TTFT**, `peak 40.41 GB`, exact recall |
| **Unit Suites (`Wave9E TQ` + `Wave9E QSA` + `Qwen4ExpQSA` + `Wave9D` + `CompilableTQ`)** | — | **24/24 + XCTest PASSED (NAX & `NO_NAX=1`)** | `14.81 s` NAX / `14.96 s` `NO_NAX=1` |

#### Porting Blueprint (`vmlx-py` / `mlx-studio` / `trex`)
- **Direct Orthogonal-Domain TurboQuant Attention**: Never materialize persistent FP16 decoded KV buffers after TurboQuant compression or SSD restore. Rotate `q_rot = H * diag(signs_K) * (scale * q)` and project `q_qjl = q_rot @ (sqrt(pi/2)/D * S^T)` (with FP16 `S^T` cached once per geometry across all layers), run Collaborative GQA TG dequantization using branchless 60-bit `ulong` 3-bit shifts + constant-buffer codebook loads (avoiding cross-lane `simd_shuffle` LUTs and dynamic-index `scores[]` stack spills) into bank-conflict-free `half2[u][p][lane]` TG tiles, then apply inverse Hadamard `diag(signs_V) * H` ONCE per query row after Split-KV reduction before merging exact float `sink`/`tail`/`window` regions. Always detach `sink`/`tail` slices into fresh compact buffers so retaining them never pins the source FP16 KV buffer.
- **Fused QSA Indexer Scorer**: For single-KV-head sparse indexers (`ReLU(q @ k^T).sum(axis: 1) / sqrt(D)`), hoist all query heads into registers on `S == 1` decode and sweep 16 pooled blocks/simdgroup to hit HBM roofline from `16K` through `1M` context with zero `[B, H_idx, S, N_blk]` intermediates; on `S >= 2` verify, fuse inline causal `-inf` masking while `S * nBlk <= 131_072` and hand larger matrix shapes back to GEMM.
