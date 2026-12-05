# Waves 1–9+ Cross-Runtime Adaptation Handbook (`vmlx-swift` → `trex` / `mlx-studio` / `vmlx-py`)

**Date**: 2026-12-05  
**Source of Truth**: `osaurus-ai/vmlx-swift` (`main` through `d16c39c`, PRs `#812`–`#847`) and `osaurus-ai/osaurus` (`main` through `ef7b40eed`, PRs `#3624`–`#3644`).  
**Companion Deep-Dive**: [APPLE-SILICON-MEGAKERNEL-ARCHITECTURE-2026-12-05.md](./APPLE-SILICON-MEGAKERNEL-ARCHITECTURE-2026-12-05.md) (full M1–M5 ISA tables, roofline physics, `libIOReport` telemetry protocol, and per-wave A/B scorecards §8–§17.15).  
**Target Downstream Engines**:
- **`trex`** (Rust + direct `MTLComputePipelineState` / `MTLCommandBuffer` / `MTL4` Metal engine)
- **`mlx-studio`** (desktop/server orchestration & Swift/Python MLX runtime host)
- **`vmlx-py`** (Python/MLX engine using `mx.fast.metal_kernel` / custom C++ Metal extensions)

This handbook consolidates **every Wave 1 through Wave 9E+ advancement** into an exact, implementation-ready porting specification covering **quantization binary layouts**, **universal Apple Silicon megakernels (M1–M4 Metal 3 + M5+ NAX)**, **all 5 Speculative Decoding engines (`Adaptive Native MTP`, `DFlash2`, `dSpark`, `DFly2`, `LiLiCorr`)**, **VL/multimodal & audio contracts**, **all 20+ frontier & standard model families**, **1M-context & 4K-block SSD/RAM/TurboQuant caching**, **sustained `B = 2..16+` concurrency**, **single-model smart-swap**, and **empirically rejected pitfalls** so downstream engines never repeat failed experiments.

---

## Table of Contents

1. [Master Waves 1–9E Ledger (`vmlx-swift` & `osaurus`)](#1-master-waves-19e-ledger-vmlx-swift--osaurus)
2. [Foundational Quantization Formats & Binary Layouts (Waves 1–3)](#2-foundational-quantization-formats--binary-layouts-waves-13)
3. [Universal Apple Silicon Megakernel Catalog & Hardware Crossover Rules (M1–M5+)](#3-universal-apple-silicon-megakernel-catalog--hardware-crossover-rules-m1m5)
4. [Complete 5-Engine Speculative Decoding Porting Specification](#4-complete-5-engine-speculative-decoding-porting-specification)
   - [4.1 Adaptive Native MTP (+ Prompt Priming, Copy Proposer, Prism Sidecar)](#41-adaptive-native-mtp--prompt-priming-copy-proposer-prism-sidecar)
   - [4.2 DFlash2 (+ Tree Verify, Zero-Copy Ring Attention, Active Vocab, Uno)](#42-dflash2--tree-verify-zero-copy-ring-attention-active-vocab-uno)
   - [4.3 DSpark (Generic Engine + 4 Family Implementations)](#43-dspark-generic-engine--4-family-implementations)
   - [4.4 DFly2 (Inline 0-KV-Byte DSA Speculation)](#44-dfly2-inline-0-kv-byte-dsa-speculation)
   - [4.5 LiLiCorr (NVFP4 Block Drafter + Relative-Slot Lattice Head)](#45-lilicorr-nvfp4-block-drafter--relative-slot-lattice-head)
5. [VL / Multimodal & Omni-Audio Runtime + Cache Contracts](#5-vl--multimodal--omni-audio-runtime--cache-contracts)
6. [Complete Cross-Family Adaptation Matrix (20+ Frontier & Standard Families)](#6-complete-cross-family-adaptation-matrix-20-frontier--standard-families)
7. [Cache Stack, 1M Long-Context, Concurrency (`B = 2..16+`) & Smart-Swap](#7-cache-stack-1m-long-context-concurrency-b--216--smart-swap)
8. [Downstream Engine Porting Playbooks (`trex`, `mlx-studio`, `vmlx-py`)](#8-downstream-engine-porting-playbooks-trex-mlx-studio-vmlx-py)
9. [Consolidated `VMLX_*` Environment Flag Registry](#9-consolidated-vmlx_-environment-flag-registry)
10. [Empirically Rejected Paths & Apple Silicon Pitfalls (Do Not Re-Implement)](#10-empirically-rejected-paths--apple-silicon-pitfalls-do-not-re-implement)
11. [Mandatory Verification Gates (`phys_footprint`, `NO_NAX=1`, Real In-App Proof)](#11-mandatory-verification-gates-phys_footprint-no_nax1-real-in-app-proof)

---

## 1. Master Waves 1–9E Ledger (`vmlx-swift` & `osaurus`)

### 1.1 `osaurus-ai/vmlx-swift` (Waves 1–9E)

| Wave | PR | Commit | Scope & Primary Speedup / RAM / Correctness Wins |
|---|---:|---|---|
| **Wave 1** | `#812`, `#813` | `09c5d32`, `182a8aa` | Upstream MLX v0.33 / mlx-c v0.8 sync; native M5 NAX FP8 + mixed FP8/MXFP4/NVFP4 support; `BailingMoeV3VL` (Ling-3.2-Air) MXFP4/FP8 VL + staged MTP + hybrid cache. |
| **Wave 2** | `#814`, `#819` | `a1dbf79`, `2fc6bbc` | Fused two-stage Metal GPU sampler (`FastGPUSampler.swift`); JANGHT/JANGH loader + post-SiLU clamp for `BailingMoeV3VL`. |
| **Wave 3** | `#820`, `#821`, `#824` | `69f7d92`, `d85b7f6`, `1b294da` | Eliminated 53-char streaming holdback; 12–100× faster chat templating/tokenization; exact-boundary resident RAM cache (`ExactBoundaryMemoryStore`) for hybrid/rotating models; removed per-layer GPU syncs in `TQDiskSerializer.readMetaInt32`; native `Qwen4-35B-A3B` (`qwen4_exp`/`qwen4_moe`) + DFlash2 priority. |
| **Wave 3.5** | `#828` | `3f25162` | `DFlash2` tree verify megakernels (`gdconv_k2`, 2-stage exact `topK`, fused Markov kernels, tree-ancestor `apply_penalties`), packed sparse QSA, fast per-tool-call SSD caching. |
| **Wave 4** | `#829` | `b1db992` | M5 Max NAX + M1–M4 Metal 3 megakernels (`Qwen4ExpHCMegakernel` Q8/M3, `JANGTFastDecode`, `JANGTGroupedVerifyKernel`, `Qwen4ExpFusedAffineMoE`, `Metal3LaneQMM` 0-MiB `SBt`, `JANGTPrefillKernel` / `JANGHPrefillKernel` Steel M1–M4, `VMLX_EMULATE_NO_NAX=1`, `-754 MiB` DFlash2 load RAM fix). |
| **Wave 5** | `#830` | `8f3921a` | Short-prompt QSA key-only slice, batched `mHC`/`MoE` foundations, fast SSD reader, INT8 SSM snapshots, public-API CoreML ANE hybrid islands. |
| **Wave 6** | `#831` | `3fae552` | Deep hop-reduction Metal fusions (`-190` to `-270` dispatches/step): fused GDN `conv+QKNorm`, fused `B/A/G` decay-gate, fused MoE shared gate+add, batched `mHC`/`MoE` fixes. |
| **Wave 7** | `#832` | `ef8ec21` | `Qwen35RouterTail` at `S=1` (`-160` dispatches/step); Agent "Keep Cache in RAM" (`keepCacheInRAM`) zero-wait per-tool-call reuse across M1–M5. |
| **Wave 8A** | `#834` | `ae91bd4` | Light `NativeMTPCacheCheckpoint` (offset-only, preserving MLX buffer donation), `Qwen3.8` GDN/router fusion, Metal 3 Steel Split-K (`Metal3LaneQMM`). |
| **Wave 8B** | `#835` | `ba85eea` | 1M KV geometric pre-reservation (`KVCacheSimple` doubling), 2048 MoE prefill chunk step, zero-mask `Qwen3.5` prefill, `TurboQuantKVCache` RAM halving. |
| **Wave 8C** | `#836` | `812375c` | 1M non-tree packed sparse QSA verify, `BatchEngine` CPU–GPU double-buffering, `JANGTFastDecode` fleet unlock (MiniMax-M3 / DeepSeek-V4.1 / Qwen4 / GLM-5.3). |
| **Wave 8D** | `#837` | `c1fc3bf` | Zero-copy `BatchKVCache` decode, Metal 3 Q4/Q8 `QuantizedFlashDecodeAttention` (`BK=4`), `BatchEngine` chunked prefill, post-`fc` 5× compacted `DFlash2` conditioning + active-vocab subsetting (`-38.7%`). |
| **Wave 8E** | `#838` | `3bed5f0` | `JANGH4` register `csel` / `H=640`, DeepSeek-V4.1 NAX/MPP/BF16-Markov, Nemotron 128-bit BF16 router, bit-exact `Qwen4` mHC prefill. |
| **Wave 8F** | `#839` | `77b452d` | 4K-block Merkle delta SSD cache (`DiskCacheBlockStore`), `Qwen4Exp` `B > 1` batching, `LaneQMM` EDGE PSO unification. |
| **Wave 8G** | `#840` | `744545f` | Dense `JANGH` multi-row QMV (`JANGHDenseFastQMV`), fused Gate+Up+SiLU MLP, shared H32, cached Split-K metadata. |
| **Wave 9A** | `#842` | `d6e25ca` | `Qwen4` PLE `B > 1` conv (`dilatedConvKernel`), hoisted batched `offsetArray` RoPE, compiled `Qwen35` `sharedExpert`, deferred PLE prefetch, `JANGHRoutedDecodeBlock` `B >= 8` cliff fix (`pairs < 1.5*E`), symbolic `.causal` QKV/TQ masks. |
| **Wave 9B** | `#843` | `3805fc5` | `JANGTFastDecode` `M = 1..16` inline H128 + direct `outputDType`; zero-copy pure Metal 3 circular-ring `DFlash2` Split-KV attention (`+10.9–11.7%` NAX / `+6.5–10.5%` M1–M4); persistent `BatchEngine` SSM/Mamba pool (`Qwen4-35B` `B=4` `+35.2%` NAX / `+13.7%` M1–M4). |
| **Wave 9C** | `#844` | `318f5e7` | Adaptive Native MTP megakernels (`Qwen4ExpHCMegakernel` `M=2..8` BF16/Q8, `Allosaurus-125B` NAX `+2.9%..+28.3%`, M1–M4 `+0.7%..+15.5%`), zero-wipe `mtpCache` via `nativeMTPPrime`, batched GDN tail + state-only GDN commit, `JANGHFusedGateUpKernel` `float4` H32 loads, upgraded `NativeMTPDepthChooser`. |
| **Wave 9D** | `#845` | `fec3403` | Two-Tier Q4/Q8 FlashAttention-2 Prefill up to 1M context (`1.51×–3.31×` faster, `3.0×–5.6×` less RAM on NAX & `NO_NAX=1`), dense `JANGH2` 128-bit `float4`/`half4` loads & `M >= 17` fused cold prefill (`-4.9%..-5.1%` NAX / `-1.5%` M1–M4 TTFT). |
| **Wave 9E** | `#847` | `d16c39c` | Direct orthogonal-domain `TurboQuantKVCache` Split-KV Flash-Decoding (`5.96×` less KV RAM, `-2.49 GB` live `peak_footprint` at 10.4K, `2.03×–2.71×` faster SSD restore TTFT, `maxDiff=0.00000`) + single-pass fused `Qwen4ExpQSA` indexer scorer (`vmlx_qsa_indexer_score_v2`, `1.52×–4.01×` kernel speedup up to 1M context). |

### 1.2 `osaurus-ai/osaurus` (Integration & Residency PRs)

| PR | Commit | Scope |
|---:|---|---|
| `#3624` | `54472f0b6` | `Qwen4-35B-A3B` runtime pin, Engram RAM accounting, DFlash2 UI & agent generation parity. |
| `#3632`, `#3636`, `#3638`, `#3640`, `#3643` | `c39c80263`..`8283dba4f` | Rolling engine pins Waves 3.5–8G + preserving resident RAM cache across background helper calls (`#3638`). |
| `#3644` | `ef7b40eed` | Smart-swap single-model residency fix: preserve main chat handoff parent & `keepCacheInRAM` across subagent/tool model swaps (`only keep one model in RAM`). |

---

## 2. Foundational Quantization Formats & Binary Layouts (Waves 1–3)

Every downstream runtime must decode these formats bit-identically without confusing identical bit-packing for identical dequantization math (see `JANGHFormatContract.swift`).

### 2.1 `JANGH` / `JANGH2` / `JANGH3` (Hadamard-32 Odd-Cubic Codebook Quantization)
- **Files**: `JANGHFormatContract.swift`, `JANGHBankLayout.swift`, `JANGHRowRotation.swift`, `JANGHDecodeQDot.swift`, `JANGHFusedGateUpKernel.swift`, `JANGHWeightedDownKernel.swift`, `JANGHDenseModelPreparation.swift`, `JANGHPrefillKernel.swift`.
- **Metadata Contract (`config.json`)**:
  - Top-level `jangtq` header (`version`, `packing`, `scale_dtype`, `codebook_family`, `rotation` ∈ `{none, hadamard32}`, `codebooks[bits] = {alpha, beta, levels}`).
  - Per-projection descriptor under `quantization`: `{mode: "jangtq2", bits ∈ {2,3,4,6,8}, rotation}`.
- **Tensor Layout**:
  - Weights packed LSB-first into `uint32` words (`16` 2-bit codes/word, `32` 3-bit codes per 3 words, `8` 4-bit codes/word).
  - Per-group (`G = 32` elements along `K`) FP16 scales `scales [N, K/32]` (and optional biases/means where specified); dense models also support 1-expert `switch1` banks (`Qwen3.8-27B`, `Ripple-65B`, `K2-Horizon`).
- **Activation Transform**:
  - When `rotation == hadamard32`: orthogonal 32-point Walsh-Hadamard transform (5 butterfly stages, scale `1/sqrt(32) = 0.176776695`) applied per 32-element activation block **inline in registers** via SIMD butterfly (`simd_shuffle_xor(v, 1/2/4/8/16)`), fused directly into QMV / Gate+Up / Prefill kernels (never materialized as a separate DRAM tensor!).
- **Branchless Odd-Cubic Codebook Decode (Zero Local LUT)**:
  - **2-bit** (`{-L1, -L0, +L0, +L1}`): `sign = (code & 2) ? +1 : -1`, `mag = (code & 1) ? L1 : L0` → zero thread-private LUT arrays!
  - **3-bit** (`±{L0, L1, L2, L3}`): bit-2 = sign, bits `0..1` = symmetric magnitude via branchless `select`.
  - **4-bit (`JANGH4`, Wave 8E)**: pure register `csel` tree — zero dynamic local array indexing (`LV[code]` causes register-file spills on AGX).
- **128-Bit Coalesced Loads (Wave 9C/9D)**:
  - Always load packed 2-bit/3-bit weights and rotated activations via `float4`/`half4`/`uint4` (128-bit LDG) to saturate 614 GB/s LPDDR5X on M5 Max and 100–400 GB/s on M1–M4.

### 2.2 `JANGT` / `JANGHT` (Hadamard-128 Trellis-Coded Quantization, `v2_halfbits`)
- **Files**: `JANGTKernels.swift`, `JANGTFastDecode.swift`, `JANGTGroupedVerifyKernel.swift`, `JANGTPrefillKernel.swift`, `JANGTRoutedExpertLayer.swift`.
- **Metadata**: Projection has `"mode": "jangt"` with fractional/integer code width `K ∈ {1.0, 1.5, 2.0, 2.5, 3.0}` (a bundle like `Qwen4-35B-A3B-JANGHT3.0` or `JANGHT2.3` mixes `JANGT` routed experts with affine 4/6/8-bit dense/attention/shared projections).
- **Trellis State Machine (`L = 12` bits/state → 2 weights/step)**:
  - Given 12-bit state `s`:
    ```c
    uint32_t h = s * MULT;                      // mod 2^32
    uint32_t p = (h & MASK2) | ORB2;            // two fp16 raw halves packed in uint32
    // half2 raw = as_type<half2>(p);
    // w_even = (raw.x - mu0) * isd0;  w_odd = (raw.y - mu1) * isd1;
    ```
  - Per output row (LSB-first bitstream): `state_0 = S[0..11]`; each subsequent step `t` shifts in `kpat(K)[t & 1]` new bits (`K=1: 2`, `K=1.5: 4/2`, `K=2: 4`, `K=2.5: 6/4`, `K=3: 6`), so `state_t = (S >> offset_t) & 0xFFF`.
  - **Offset Factoring Out of Inner Loop**:
    ```
    y = ((Σ x_even * raw_even - mu0 * Σ x_even) * isd0
       + (Σ x_odd  * raw_odd  - mu1 * Σ x_odd ) * isd1) * row_scale
    ```
  - **Lane Ownership**: 1 lane owns 16 consecutive weights = 8 steps; 1 SIMDgroup (32 lanes) owns a 512-value block. Non-multiples of 512 (e.g. `I = 640` on Qwen4 down-proj) run full 512-blocks unmasked + 1 lane-masked tail block.
  - **Activation Rotation**: 128-point Hadamard transform (`su` sign vector + 7-stage butterfly / `simd_shuffle_xor`), plus sparse outlier columns (`ocol`, `wout`, `cs` CSR/COO correction) folded directly in the decode kernel.
  - **Wave 9B Upgrade (`JANGTFastDecode.swift`)**: Handles `M = 1..16` (generalized across `routes = 4, 6, 8, 10` for MiniMax-M3, DeepSeek-V4.1, Qwen4, GLM-5.3) with **inline H128 rotation** (eliminating the separate 1-TG `packRows1` launch) and **direct `outputDType` write** (FP16/BF16, zero FP32 intermediate buffer!).

### 2.3 `JANGTQ` (`mxtq` Polar/TurboQuant Weight Compression + Low-RAM Active Streaming)
- **Files**: `JANGTQKernels.swift`, `JANGTQDenseLinear.swift`, `JANGTQStreamingExperts.swift`, `TurboQuantSwitchLinear.swift`.
- Used for ultra-low-RAM routed MoE bundles (`Qwen35JANGTQ`, `DeepseekV4JANGTQ`, `MiniMaxJANGTQ`, `Mistral3*JANGTQ`, `NemotronHJANGTQ`, `Zaya`, `Laguna`).
- **Mandatory Low-RAM Default**: Unstacked routed `JANGTQ` MUST default to the active-streaming path (`JANGTQStreamingExperts`) — never write or load permanent prestacked routed overlays unless explicitly requested as a diagnostic.

### 2.4 Native `MXFP4` (OCP E2M1), `MXFP8` (E4M3 / Block-128 FP8), `NVFP4` (ModelOpt) & Affine `JANG_4M`/`6M`
- **Files**: `FP8Quantization.swift`, `LaneQMM.swift`, `LaneQMMSources.swift`, `Metal3LaneQMM.swift`, `MixedQuantizedSwitchGLU.swift`, `Ernie55MXFP4Kernels.swift`, `NemotronLiLiCorr.swift`.
- **Critical Format Distinctions**:
  - **OCP `MXFP4`**: `groupSize = 32`, `ue8m0` E8M0 power-of-2 shared exponents, E2M1 4-bit nibbles. On M5 MSL 4.1, `metal::unpack<half>(packed_metal_fp4_e2m1<16>)` lowers to native `llvm.agx3.unpack.smallflts` hardware unpack into FP16 `16×16×16` MXU (note: G17 has NO native FP4×FP4 MXU instruction — FP4 unpacks to FP16).
  - **OCP `MXFP8` & Block-128 FP8**: `E4M3` / `E5M2` weights with per-32 `ue8m0` (MXFP8) or `[ceil(N/128), ceil(K/128)]` FP32 `weight_scale_inv` (Block-128 FP8, used in Hy4-flash, ERNIE 5.5, MiniMax-M3). On M5 MSL 4.1, `fp8_e4m3 × fp8_e4m3` and `half × fp8_e4m3` execute natively in the `16×16×16` FP8 MXU (`~140 TOPS` on M5 Max)!
  - **NVIDIA ModelOpt `NVFP4`** (`LiLiCorr`, `Inkling-2`): `groupSize = 16`, `bits = 4`, `mode = .nvfp4`, PLUS a scalar/tensor global FP32 `weight_scale_2` that MUST be multiplied **post-matmul in output dtype** (`y = quantizedMM(x, w, scales, mode: .nvfp4) * weight_scale_2.asType(y.dtype) + bias`), NEVER pre-folded into the FP8/E4M3 micro-scales (which overflows/underflows the micro-scale exponent range).
  - **Affine `JANG_4M` / `JANG_6M` (`LaneQMM` / `Metal3LaneQMM`)**: `groupSize ∈ {32, 64, 128}`, `bits ∈ {2, 3, 4, 6, 8}`, `w = q * scale + bias`.
    - Supports `fusedDual` (`qkv+z`, `k+v`) and `fusedGateUpSwiGLU` for **4-bit, 6-bit, AND 8-bit** (Wave 4/8F).
    - **Wave 8F PSO Unification**: Unified `EDGE` PSOs across `LaneQMM` cut cold pipeline compilation spikes dramatically.
    - **M1–M4 Rule (`Metal3LaneQMM`)**: Reads `scales`/`biases` directly in place with **0 MiB `SBt` transposed copy**, uses `simdgroup_half8x8` accumulating into `simdgroup_float8x8` (avoiding AGX2 BF16 emulation), and uses Metal 3 Steel Split-K (Wave 8A/8G) when `N` is narrow.

### 2.5 Fused Two-Stage Metal GPU Sampler (`FastGPUSampler.swift`, Wave 2)
- Replaces multi-dispatch MLX sampling chains (`temperature`, `top_p`, `top_k`, `min_p`, categorical Gumbel/multinomial) with a 2-stage Metal GPU reduction returning a single `int32` token without copying `[1, V]` logits to CPU.

---

## 3. Universal Apple Silicon Megakernel Catalog & Hardware Crossover Rules (M1–M5+)

### 3.1 Non-Negotiable Apple Silicon Hardware Rules
1. **32 KB TG SRAM Ceiling (`M1` through `M5`)**: Every generation has `maxThreadgroupMemoryLength = 32,768 B`. Keep production Metal 3 kernels at `≤ 8–16 KB` TG SRAM and `≤ 64` 32-bit regs/thread to preserve occupancy (especially on M1/M2 static RF).
2. **AGX2 (`M1`/`M2`) BF16 Trap**: `Apple7`/`Apple8` have **no native BF16 ALU or BF16 `simdgroup_matrix`**. Always run Metal 3 `simdgroup_matrix` tiles in **`half` (`simdgroup_half8x8`) accumulating into `float` (`simdgroup_float8x8`)**, converting BF16 only at global load/store edges!
3. **Never Index Dynamic Thread-Private Arrays (`float scores[8]` with runtime loop bound or `const float LV[4]`)**: Forces LLVM Air register-file stack spills (`Spill Buffer Usage > 0`). Always specialize/unroll bounds via Metal function constants or `constexpr` template parameters (Wave 9C `BM ∈ {4,8}`, Wave 9E `SG_PER_TG`).
4. **Minimize Cross-Lane `simd_shuffle(val, dynamic_lane)`**: On Apple GPUs, arbitrary cross-lane shuffles execute on the lower-throughput shuffle unit. Prefer `simd_shuffle_xor` (butterfly) or TG-memory collaborative staging when a value is consumed by multiple lanes (Wave 9E removing 20 shuffles/tok from `pass1` cut latency by `-32%`).
5. **128-Bit Coalesced Vector Loads (`float4`/`half4`/`uint4`)**: Essential for both M5 Max (`614.4 GB/s`) and M1–M4 (`68–546 GB/s`) decode QMV and quantized attention kernels.
6. **Always Dual-Verify with `VMLX_EMULATE_NO_NAX=1`**: Every NAX gate MUST check the `VMLX_EMULATE_NO_NAX=1` override so M1–M4 Metal 3 paths can be bit-parity tested and profiled on M5 hardware.

### 3.2 Complete Megakernel Inventory & Dispatch Crossovers

| Kernel Family | Source File (`vmlx-swift`) | M5+ (`Apple10` NAX) Path | M1–M4 (`Apple7–9` Metal 3) Path | Dispatch Crossover / Guard |
|---|---|---|---|---|
| **mHC 4-Stream Mixer** | `Qwen4Exp.swift` (`Qwen4ExpHCMegakernel`) | 2-launch fused QMV (`M=1`, unrolled `BM∈{4,8}` for `M=2..8` BF16/Q8); NAX `matmul2d` for prefill (`M >= 16`) | Pure Metal 3 `simdgroup_half8x8` + unrolled QMV (`BM∈{4,8}`) | **NEVER use NAX `matmul2d` on `M=2..8` MTP verify** (Wave 9C: unrolled QMV is `+15–28%` faster & exact). |
| **Bucketized MoE Verify (`JANGT`)** | `JANGTGroupedVerifyKernel.swift`, `JANGTFastDecode.swift` | 256-thr GPU bucketizer (~10 µs) + NAX `matmul2d(16,32,64)` for unique experts (`M=1..16` inline H128 + direct `outputDType`) | `simdgroup_half8x8` (`count >= 4`) / multi-row register QMV (`count <= 3`) | `M=1..16` inline H128 (`routes ∈ {4,6,8,10}`); prefill `JANGTPrefillKernel` for `M >= 17`. |
| **Bucketized MoE (`JANGH2/3/4`)** | `JANGHRoutedDecodeBlock.swift`, `JANGHFusedGateUpKernel.swift`, `JANGHWeightedDownKernel.swift`, `JANGHPrefillKernel.swift` | `JANGHFusedGateUpKernel` (`float4` H32, Wave 9C) + `JANGHWeightedDownKernel`; NAX prefill `M >= 17` (Wave 9D) | Pure Metal 3 QMV (`float4`/`half4`) + Steel `simdgroup_half8x8` prefill | **Wave 9A cliff guard**: stay on direct decode when `pairs < 1.5 * E` (`B=8` MoE cliff fix!); dense `JANGHDenseFastQMV` for `M=1..16`, `JANGHPrefillKernel` for `M >= 17`. |
| **Bucketized Affine MoE (`JANG_4M/6M`)** | `Qwen4ExpFusedAffineMoE.swift`, `MixedQuantizedExpertKernel.swift` | GPU bucketizer + NAX grouped MMA (`4/6/8-bit`) | `simdgroup_half8x8` / register QMV (`0 MiB` `SBt`) | Replaces ungrouped `SwitchGLU` QMV across `R = 2..16` tree/batch rows (`-40–60%` DRAM reads via Zipfian dedup). |
| **Dense / Shared Projections** | `LaneQMM.swift`, `Metal3LaneQMM.swift` | NAX `main4`/`main6`/`main8` + `fusedDual` + `fusedGateUpSwiGLU` + EDGE PSO unification | `Metal3LaneQMM` (`simdgroup_half8x8` + Steel Split-K, `0 MiB` `SBt`) | Disable on `glm5_next` target (`LaneQMMTargetPolicy`); disable at `B < 8` where ungrouped QMV wins. |
| **GDN / KDA / SSM Recurrent** | `GatedDelta.swift`, `Qwen4Exp.swift`, `KDADelta.swift`, `KDAFusedDecode.swift`, `SSM.swift` | Fused `conv+QKNorm` + fused `B/A/G` (W6) + `vlmGatedDeltaTree`/`CommitTree` (W9C state-only commit + batched tail) | Identical pure Metal 3 kernels | `PersistentBatchSSMGroup` (W9B) keeps `[maxSlots, ...]` persistent buffers in `BatchEngine` (eliminates per-step `O(B·L)` stack/split). |
| **Router & Shared Gate Fusions** | `Qwen35.swift` (`Qwen35RouterTail`), `Qwen4Exp.swift`, `DeepseekV41*.swift` | `Qwen35RouterTail` at `S=1` (`-160` launches/step, W7); MoE shared gate+add (W6); 128-bit BF16 Nemotron router (W8E) | Identical pure Metal 3 kernels | `VMLX_QWEN35_ROUTER_TAIL != 0`. |
| **Multi-Row Decode & Ring Attn** | `MultiRowDecodeAttention.swift`, `DFlash2Kernels.swift` (`ringBlockAttention`) | Pure Metal 3 zero-copy circular-ring `1pass` (`<256`) / Split-KV `split_s1+s2` (`>=256`), `<= 8 KB` TG SRAM | Identical pure Metal 3 kernels (`+6.5–10.5%` M1–M4, `+10.9–11.7%` NAX) | `D ∈ {64,128,256}`, `L <= 64`; analytical causal/window/tree bitmask; FP32 accum (`maxDiff = 3e-8`). |
| **Quantized KV Flash Decode & 1M Prefill** | `QuantizedFlashDecodeAttention.swift` (W8D + W9D) | Decode (`L <= 16`): `BK=4` Q4/Q8 Split-KV Flash-Decoding. Prefill (`L > 16`): **Tier-A** `dequant+FA2` (`<= 512 MiB`) / **Tier-B** blocked online-softmax `quantizedMM` (`1M+` O(1) RAM) | Identical pure Metal 3 kernels (`1.51×–3.31×` faster, `3.0×–5.6×` less RAM) | Symbolic `.causal` mask (W9A, zero `[B,1,L,N]` mask tensor!); `VMLX_QKV_PREFILL_MAX_DEQUANT_MB=512`. |
| **Direct TurboQuant Split-KV Attn** | `TurboQuantFlashAttention.swift`, `TQEncoder.swift` (W9E) | Direct orthogonal-domain `pass0` (Hadamard+QJL query prep) + collaborative-TG `pass1` (compile-time `SG_PER_TG`, zero dynamic shuffles) + `pass2` online-softmax merge w/ FP16 sink+tail | Identical pure Metal 3 kernels (`0.54 ms` at 64K, `0.95 ms` at 128K, **`5.96×` less KV RAM**) | Zero persistent `unifiedKeys`/`unifiedValues`; requires `TQEncoder.detachedCopy` on `sinkData`/`tailData` + shared `EncoderState`. |
| **QSA Sparse Indexer Scorer** | `Qwen4ExpQSA.swift` (`vmlx_qsa_indexer_score_v2`, W9E) | `S=1`: register-hoisted `H_idx <= 8`, 16 blocks/SG (`1.52×–3.67×` up to 1M); `S=2..16`: fused inline causal `-inf` mask (`S * nBlk <= 131_072`, `1.39×–4.01×`) | Identical pure Metal 3 kernel (`1.32×–3.78×` on `NO_NAX=1`) | Falls back to matrix-unit GEMM above `S * nBlk > 131_072` (where NAX compute dominates). |

---

## 4. Complete 5-Engine Speculative Decoding Porting Specification

**Universal Losslessness Invariant**: Every SpecDec engine MUST preserve the exact target distribution — bit/argmax-exact in greedy mode, and exact multi-candidate rejection sampling or position-keyed Gumbel-Max coupling when `temperature > 0`. Zero temperature/penalty/tag hacks are ever permitted.

### 4.1 Adaptive Native MTP (+ Prompt Priming, Copy Proposer, Prism Sidecar)
- **Source Files**: `NativeMTPTokenIterator.swift`, `NativeMTPDepthChooser.swift`, `NativeMTPDepthPolicy.swift`, `NativeMTPPromptPrimer.swift`, `NativeMTPCopyProposer.swift`, `PrismNativeMTP.swift`, `MTPRuntime.swift`.
- **Fail-Closed Activation**:
  - Supported families: `qwen4_exp`/`qwen4_moe`, `qwen3_5`/`qwen3_6` (+ `_moe`/`_text`), `nemotron_h`, `bailing_moe_v3_vl`.
  - When MTP is disabled, scrub `mtp_num_hidden_layers`, `mtp.num_hidden_layers`, and (for `bailing_moe_v3_vl`) `num_nextn_predict_layers` to `0` at load so unused weights never consume RAM.
- **No Fixed Hardcoded Depth (`NativeMTPDepthPolicy.adaptiveToRuntimeCeiling`)**:
  - `verifierTopRung = FlashVerificationScope.rowExactVerifyRows.upperBound - 1 = 7` (rows `2..8` are guaranteed row-exact with AR decode).
  - `runtimeTopRung` resolution order: `VMLX_MTP_DEPTH_CAP` → `NativeMTPAdaptiveCeilingModel` (correctness cap only) → `NativeMTPBlockDraftModel` (`min(block-1, 7)`) → `7`.
- **Wave 9C Architectural Invariants (Mandatory for High Speed & Low RAM)**:
  1. **Light Offset-Only Checkpoint (`NativeMTPCacheCheckpoint`)**: Save ONLY scalar offsets (`KVCacheSimple.offset`, `QSAKVCache.(offset, mediaPositionOffset)`, `stagedMamba.offset`). Never deep-copy KV or recurrent tensors on speculative verify — this preserves MLX buffer donation and eliminates multi-GB spikes.
  2. **Per-Chunk `MLX.eval` in `NativeMTPPromptPrimer`**: Fold `(h_i, x_{i+1})` per prefill chunk via logits-free `nativeMTPPrime` AND call `MLX.eval(cache, pending!)` **at every chunk boundary**. *Warning*: leaving priming lazy caused a **52 GB** footprint spike on 32K prompts on `Allosaurus-125B`!
  3. **Zero-Wipe `mtpCache` Preservation**: Never wipe `mtpCache` during cold-start AR seed, 256-token calibration pauses, or hybrid `MambaCache` staged demotions — fold confirmed `(hidden, token)` pairs via `nativeMTPPrime` (skipping `lm_head`).
  4. **State-Only GDN Commit + Batched GDN Tail (`vlmGatedDeltaTree`/`CommitTree`)**: During verify, compute multi-row GDN with `convWindows` and on acceptance commit only the final accepted state (`keep - 1`) without re-running conv/projection layers.
  5. **AR-Safety Governor Invariants**:
     - Always time BOTH MTP and AR using `arSafetyClockNow()`, which **subtracts `consumerWaitTotal`** (host detokenization / SSE streaming wait). Including host wait falsely blames MTP and triggers spurious AR fallback!
     - On 256-token calibration pauses, resume directly at `arSafetyCalibrationResumeDepth` — NEVER restart via a depth-1 probe.
  6. **Greedy Copy Proposer (`NativeMTPCopyProposer`)**: Rolling 4-gram suffix copy (`minMatch=8, startWidth=3, maxWidth=7, positionsKept=4, maxExtend=256`, silences 16 cycles after 2 consecutive first-token misses); primes `mtpCache` via `nativeMTPPrime` without running `lm_head`.
  7. **Verify Prefetch Gate**: Overlapping verify on a dedicated stream (`VMLX_MTP_VERIFY_PREFETCH`) is capped to `ctx <= 2048` by default to prevent QSA indexer stream-fence stalls at long context.
  8. **Cost-Model Depth Chooser (`NativeMTPDepthChooser`, opt-in `VMLX_MTP_DEPTH_CHOOSER=1`)**: 4 context buckets (`<4K, <16K, <64K, >=64K`), clock-tracking `cost = base * scale` (`scaleRate=0.25, baseRate=0.05`), monotonic wider-rung cost bounding, `decay = 0.90`, `1.03` hysteresis, `probeEvery = 64`.
- **Prism Sidecar (`PrismNativeMTP.swift`)**:
  - `<bundle>/mtp/mtp-v2-head.safetensors`: strict affine 4-bit, `group_size=32` (`uint32 [rows, W/8]` + `float16 [rows, W/32]` scales/biases), translating 8 GGUF projection stems (`nextn.eh_proj → fc`, `attn_{q,k,v,output}`, `ffn_{gate,up,down}`) and 7 norm stems under `language_model.mtp.*`; shares target Hadamard embed & `lm_head`.

### 4.2 DFlash2 (+ Tree Verify, Zero-Copy Ring Attention, Active Vocab, Uno)
- **Source Files**: `DFlash2Kernels.swift`, `DFlash2DraftModel.swift`, `DFlash2PrefixContext.swift`, `DFlash2Tree.swift`, `DFlash2WidthChooser.swift`, `DFlash2TokenIterator.swift`, `Glm5NextDFlash2.swift`, `Uno.swift`.
- **5 Mandatory Fused Metal Kernels (`DFlash2Kernels.swift`)**:
  1. `vmlx_dflash2_gdconv_k2`: 1-dispatch causal grouped dynamic convolution (`K=2`, `G_SZ` template, 256 thr/TG).
  2. `vmlx_dflash2_topk_s1` + `_s2`: 2-stage exact top-K (`1 <= K <= 24`, `V <= 393,216`, `nBlocks=256`, `MAX_E=6`, lowest-index tie-break; `~1.0 ms → 0.06 ms`).
  3. `vmlx_dflash2_mkv_sel_{greedy,sampled}{,_q4}`: Single-TG (256 thr, 8 SGs) sequential Markov path trace across all `P` positions in 1 dispatch (`rank=256`, `K <= 32`, inline softcap `cap * tanh(sc/cap)`, inline Q4 g64 dequant for `_q4`).
  4. `vmlx_dflash2_apply_penalties`: Single-dispatch `[1, W, V]` (`W <= 32, repCap <= 256`) tree-ancestor-aware `repetition_penalty` + `presence_penalty` in FP32 with zero host readback.
  5. **Wave 9B Zero-Copy Circular-Ring + Transient-Block Attention** (`vmlx_dflash2_ring_attn_1pass` for `activeCtx < 256`, `_split_s1` + `_split_s2` for `>= 256`): Pure Metal 3 (`<= 8 KB` TG SRAM, `D ∈ {64,128,256}`, `L <= 64`), indexes `RotatingKVCache.rawRingView()` directly (`j < keep ? j : ringStart + (j - keep) % rotSpan`) concatenated virtually with transient `propK/propV` — **zero KV concatenation/materialization copies**! (`+10.9–11.7%` NAX / `+6.5–10.5%` M1–M4; `maxDiff = 3e-8` vs CPU FP64).
- **High-Leverage Memory & Traffic Reductions**:
  - **5× Conditioning Compaction (`DFlash2PrefixContext` v2)**: Apply token-independent `hiddenNorm(fc(taps))` immediately before caching/saving → shrinks RAM and SSD conditioning by `len(targetLayerIds)×` (`5×` on Qwen3.8-27B & Qwen4). Persisted as `__dflash2_context_descriptor__` (`Int64[4 + len(layerIDs)]`: `[version, start, end, width, layerIDs...]`) + `__dflash2_context_hidden__` (`[1, rows, width]`), CPU-screened for finite values.
  - **Active-Vocab Subsetting (`VMLX_DFLASH2_ACTIVE_VOCAB`)**: Zero-copy slice `[0..<prefixCount) ∪ [suffixStart..<V)` (`151,936 + 320` on Qwen4 → **`-38.7%` drafter `lm_head` & topK traffic**); remap `idx >= prefix` by `+(suffixStart - prefix)`. Auto-disable if any prompt/output token enters the excluded gap; verifier always scores full vocab.
  - **Tree Lattice + Prompt Lookup (`DFlash2Tree.swift`)**: Best-first search (`tau=1.5, edgeWeight=0.6, children=4`) merged with 4-gram `DFlash2PromptLookup` (`minMatch=4, maxExtend=128`, trailing `32,768` prompt cap) calibrated by match length (`>=8` full budget, `6..7` cap 8, `4..5` cap 4) preserving `parents[i] < i`.
- **Width Chooser & Hardware Ladders (`DFlash2WidthChooser.swift`)**:
  - Counterfactual exact emitted-token scoring for all narrower widths `w' <= verifyWidth` from best-first pop indices; process-wide `DFlash2WidthCostTable` (discards 1st warmup cycle + Cycle-1 prompt ingestion); `decay = 0.85` ONLY on cycles verifying `>= 1` draft position.
  - **Mandatory Hardware Split**: M5 NAX uses `[16]` (JANGHT / affine `<=4b`) or `[8, 12]` (`6b`); M1–M4 (`NO_NAX=1`) MUST use `[4, 8, 12, 16]` (JANGHT) / `[4, 8, 12]` (Q4) / `[4, 8]` (Q6).
  - **Critical Model Caveat (`Glm5Next`)**: MUST disable `LaneQMM` on the `glm5_next` target (`enabled=false, tiled=false, untiledMinRows=Int.max`) — enabling `LaneQMM` on `glm5_next` corrupts output past `index_topk` (~3K–6K)!
- **Note on `Uno` (`Uno.swift`)**: IFM conditional-LoRA self-speculation (2 causal forwards/cycle: LoRA draft on noise rows + base verify); reuses `DFlash2WidthCostTable(tracksClock: true)` and `DFlash2WidthChooser(decay: 0.95, lazyExploration: true, rewardsWinningProbes: true)`.

### 4.3 DSpark (Generic Engine + 4 Family Implementations)
- **Core Files**: `SpecDec/DSpark.swift`, `SpecDec/DSparkWidthPlanner.swift`.
- **Core Engine Primitives**:
  - **Coupled Sampled Speculation (`DSparkSampling`)**: Position-keyed Gumbel-Max trick:
    ```
    key(pos) = MLXRandom.key((seed * 2654435761 + pos * 40503 + 1) & 0x7FFF_FFFF_FFFF_FFFF)
    tok(pos) = argMax(filteredLogprobs(logits) + gumbel(key(pos)))
    ```
    Drafter, verifier, and governor AR fallback share the identical absolute-position Gumbel draw → mathematically unbiased regardless of spec/AR switching!
  - **Ratio-of-EMAs Governor (`DSparkGovernor`)**: Tracks `EMA(seconds) / EMA(emittedTokens)` (`alpha=0.15`, NOT mean of per-step ratios!), skipping each width's first process-wide forward (`DSparkForwardWidths.firstUse`) to exclude JIT spikes. Defaults: `probeEvery=16, arProbeEvery=64, warmupSpec=2, arSwitchStreak=2, arMargin=1.03`.
  - **Width Selection Hierarchy**: (1) `pinnedWidth`, (2) `DSparkWidthPlanner` (opt-in `VMLX_DSPARK_MEASURED_WIDTH=1`, measured wall-cost EMA + `±1` neighbor explore), (3) `DSparkPricedWidth` (default ON, maximizes `(1 + Σ Π p_i) / (1 + costPerRow * k)`), (4) acceptance EMA `round(ladderTop * acceptEMA)`.
  - **Prompt Lookup Bypass**: Greedy mode bypasses drafter forward whenever `DFlash2PromptLookup(minMatch: 6)` matches `w` non-stop tokens.
- **Exact Specs for All 4 Family Flavors**:
  1. **`DSparkV41` (DeepSeek-V4.1, `DSparkV41.swift`)**: Sidecar `dspark/dspark.safetensors`; 3 stages, `blockSize=5, ladderTop=5, noiseTokenId=128799`, taps `[37,38,39]` (mean over 4 hc streams), `slidingWindow=128`, 4-stream Sinkhorn mHC + 1-KV-head MLA (`D=512, qkRope=64` interleaved + inverse RoPE + grouped `wo_a`/`wo_b`) + 128-exp top-3 MoE (`sqrt(softplus)`) + BF16 full-vocab Markov (`rank=256`). `commitsAnyPrefix = false` (`k==0` refeeds 2 tokens); `k > 0` replays `DSV41VerifyCapture` including exact Engram n-gram rollback.
  2. **`MiniMaxM3DSpark` (MiniMax-M3/M3.1, `MiniMaxM3DSpark.swift`)**: Sidecar `dspark/` (MXFP8 or affine); dense SwiGLU-OAI (`alpha=1.702, limit=7.0`), `(1+w)` RMSNorm, per-head `q_norm`/`k_norm`, partial neox RoPE, sliding non-causal block attn, Markov top-32 rescoring (`VMLX_DSPARK_MARKOV_CANDIDATES=32`). `commitsAnyPrefix = true`; O(1) `.trim(total - keep)` rollback.
  3. **`Ernie55DSpark` (ERNIE 5.5 Flash, `Ernie55DSpark.swift`)**: Sidecar (`JANGH3` H32 experts + 4b affine) OR inline MXFP4 (`model.mtp.{0..2}.*`); `blockSize=7, ladderTop=14, maskTokenId=1024`, 0-based taps `[39,40,41]`, `slidingWindow=128`, 3 HCA-window layers (**CRITICAL**: plain RoPE `theta=8e6, factor=1.0` — **NOT** target HCA YaRN `160k/16`!), Virtual Head Attention, 4-stream mHC, 512-exp top-10 MoE (`ernie55` clamped SwiGLU). Greedy full-vocab fast path runs single fused 512×256 Metal kernel `Ernie55Kernels.dsparkMarkovArgmax` (zero 201K intermediate; sampled raises candidates `>= 256`). `commitsAnyPrefix = true`.
  4. **`Inkling2DSpark` (Inkling-2-Mini, `Inkling2DSpark.swift`, `Inkling2DSparkSession.swift`)**: Inline `mtp.safetensors`; 3 layers (local `[0,2]` window `1024`, global `[1]`), `blockSize=8` (`dsparkBlockSize=7`), learned `mask_embed [H]`, softmax-mixed 4 taps `[5,23,41,48]` with separate `k_proj_ctx`/`v_proj_ctx`/`k_norm_ctx`. **RNN-Hidden Markov Head**: folds `W_U @ hidden_out.weight` `[V, 256]` + bias at load, runs GRU-like latent update + `softcap(..., 30)[..<200058]`. **Cache Ownership**: Draft KV (`3× KVCacheSimple`) + `1-slot MambaCache` (`f_rnn`) live INSIDE the request cache array so SSD/RAM prefix restores keep drafter state synchronized.

### 4.4 DFly2 (Inline 0-KV-Byte DSA Speculation)
- **Source File**: `Libraries/MLXLLM/Models/HyV4FlashDFly2.swift` (plugged into `DSparkSpeculativeModel`).
- **Zero-Extra-KV Architecture**:
  - 5 inline layers (`model.dfly_layers.{0..4}.*`) **directly reuse** target DSA layers `dfly_target_kv_layers = [25, 29, 33, 37, 41]` latent KV `(cKV [1,1,sCtx,512], kPE [1,1,sCtx,64])` AND precomputed `lastTopKIndices` (`top-2048` from `IndexPool`), keeping draft attention `O(2048)` up to 1M context with **0 B extra drafter KV cache**!
  - Input block: `[seed, mask_token_id × 5]` (`dfly_mask_token_id = 120009`).
  - Slot 0 applies `HyV4MTPFusion`: `emb0 + gate * eh_proj(concat(enorm(emb0), hnorm(targetLastHidden)))`.
  - MLA attention (`32h, qLora=1024, kvLora=512, nope=192, rope=64, v=256`, interleaved RoPE `theta=1e7`, absorbed `embedQT`/`unembedOutT`, `learnable_sink_param`, sigmoid `linear_gate`) dispatches `Ernie55Kernels.sparseMLAPrefill` over `[ctxRow, causal block ids]`.
  - Optional sequential `HyV4HiddenCorrection` (`2H → H → H` SwiGLU residual over `step = 1...k`) before `target.projectLogits`.
  - Verify commit (`commitsAnyPrefix = true`): captures `HyV4VerifyCapture`, re-pools kept DSA groups via `indexer.poolGroupsFP32`, replays `engramHasher.hashForLayers` for exact `engramTail` rollback, and updates `lastPostNormHidden`.
- **Env Flags**: `VMLX_DFLY2=0`, `VMLX_DFLY2_WIDTH`, `VMLX_DFLY2_MAX_DRAFT`, `VMLX_DFLY2_ROW_COST` (default `0.08`).

### 4.5 LiLiCorr (NVFP4 Block Drafter + Relative-Slot Lattice Head)
- **Source Files**: `Libraries/MLXLLM/Models/NemotronLiLiCorr.swift`, `NemotronLiLiCorrLane.swift` (wired into `NativeMTPTokenIterator` via `NativeMTPBlockDraftModel`).
- **Detection**: `<bundle>/lilicorr/config.json` with `dflash_config.projector_type == "lilicorr"` when MTP is requested and `!model.hasRecursiveMTPHead`.
- **Pipeline Contract**:
  1. **Context Taps**: Target backbone block outputs (`dflash_config.target_layer_ids`, before `norm_f`) → `hidden_norm(fc(concat(taps)))` → rolling window `contextK`/`contextV` (`neoxRoPE`, `k_norm`).
  2. **2-Sided Dynamic Grouped Conv + Non-Causal Block Attention**: Each `LiLiCorrDraftLayer` wraps BOTH attention (per-head `q_norm`/`k_norm`, `attention_sink_bias`, non-causal inside block, left-window `kpos > qpos - window`) AND SwiGLU MLP with 2-sided `LiLiCorrGroupedConv` (`base_kernel [2, taps, D]`, `kernel_projection: D → 2*taps*(D/G)`, causal within `p % blockSize >= t`).
  3. **NVFP4 Linear Rule**: `y = quantizedMM(x, w, scales, mode: .nvfp4) * weight_scale_2.asType(y.dtype) [+ bias]` (post-matmul `weight_scale_2`!).
  4. **Relative-Slot Lattice Head (`LiLiCorrHead`)**:
     - FP32 `log_softmax` over full vocab `[S, V]` → **descending-sorted** top-K (`argPartition` + `argSort` — rank order is semantically required!).
     - Candidate state `[S, K, H_l]`: `token_proj(embed(ids)) + pass_hidden_proj(h)[:,None] + feature_mlp(LN([logp, exp(logp), logp-max, rank/(K-1), isTop1])) + slot_emb + rank_emb`.
     - Bidirectional `LiLiCorrLatticeLayer` blocks with additive `relative_slot_bias[clamp(si-sj)] + same_slot_bias`.
     - FP32 factor scoring with 3-way split `factor_input_proj` (`self`, `anchor`, `self*anchor`), FP32 L2-normalized `outVec`/`inVec`/`anchorOut` (`max(||x||_2, vector_eps)`), `start [K]` + `pair [S-1, K, K]` scaled by `logit_scale`, followed by fully on-GPU lazy left-to-right `greedyWalk` (1 single sync!).
  5. **Lane Ownership (`NemotronLiLiCorrLane`)**: Recorder chunks keyed by `ObjectIdentifier(targetCache[attentionCacheIndex])` (`keep = window + 2*blockSize`). If SSD-restored without taps, cleanly degrades to `useLiLiCorr = false` (`top1` fallback).

---

## 5. VL / Multimodal & Omni-Audio Runtime + Cache Contracts

Every downstream runtime adapting multimodal models MUST enforce these 4 invariants:

1. **Chunked Embedding Prefill (`ChunkedPrefillVLM.swift`)**:
   - Default `windowSize = 512`. Slice `[B, T, D]` along `T`, check task cancellation, execute layer stack, call **`MLX.eval(cache)`**, report `PrefillProgressReporter` units, and call **`MLX.Memory.clearCache()`** between chunks. Prevents single-buffer Metal OOM on high-res images & multi-frame video MoE prompts.
2. **Deterministic Media Salt (`MediaSalt.swift`)**:
   - `computeMediaSalt(for:)` hashes `"image:"`/`"video:"` (dimCount, dims, dtype, raw contiguous pixel bytes, `THW` frame grids) and `"audio:"` (`sampleRate`, waveform shape/dtype/bytes, `clipSampleCounts`) with SHA-256.
   - Mix this hex salt into SSD block hashes, RAM exact-boundary keys, and SSM companion keys so identical `<image>`/`<audio>` placeholder tokens with different payloads NEVER alias in prefix cache!
3. **Cache-Scoped `mediaPositionOffset` (Preferred) vs Model-Scoped Reconstruction**:
   - M-RoPE compresses 2D/3D visual/video grids so subsequent text positions sit at `cache.offset + delta` (`delta <= 0`).
   - **Recommended pattern (`Qwen4Exp`)**: Store `mediaPositionOffset: Int?` directly inside `QSAKVCache` (copied on `.copy()`, saved in `NativeMTPCacheCheckpoint`, serialized in `TQDiskSerializer`/`CacheHelpers`) → concurrent/batch-safe, SSD-restore-safe, and enables `NativeMTPMediaCapable`.
   - **Fallback (`Qwen35`)**: `armRestoredPrefixPositions(inputIds:imageGridTHW:videoGridTHW:)` recomputes M-RoPE delta from token IDs + `THW` grids without re-running the vision tower.
4. **Multimodal SpecDec & Encoder Taxonomy**:
   - **`DFlash2MediaPrefillModel`** (`Qwen4Exp`, `Qwen35`): Runs vision tower ONLY when `restoredPrefix == 0` or suffix has new media placeholders; computes full-prompt M-RoPE once; invokes `onBoundary()` + `onChunk(taps)` per prefill chunk; sets `dflash2PositionDelta` for subsequent text-only tree verify.
   - **5 Multimodal Input Paradigms Supported**:
     1. *ViT + Spatial Merge + M-RoPE* (`Qwen4Exp`, `Qwen35`, `BailingMoeV3VL`, `Glm5Next`, `Qwen2/2.5/3VL`, `Glm4v`/`GlmOcr`).
     2. *NaViT Thumbnail/Slice Canvas* (`MiniCPMV47` — video explicitly refused).
     3. *Encoder-Free Unified Raw Patches* (`Gemma4 Unified` — raw merged patches + 2D pos embeddings).
     4. *Discrete VQ Tokenizers* (`Apertus1p5` — 131K visual + audio codebooks spliced directly into `embed_tokens` in `prepare()`, zero projector).
     5. *Omni-Audio Encoders* (`NemotronHOmni` RADIO ViT + Parakeet Conformer; `Audex` Qwen2-Audio/NV-Whisper; `LFM3Omni` log-mel + Conv2d + windowed LFM2; `MiMoV26` Vision + Audio; `Gemma4Audio` USM/Conformer).

---

## 6. Complete Cross-Family Adaptation Matrix (20+ Frontier & Standard Families)

### 6.1 Frontier Hybrid / Sparse / Custom-Quant Families

| Family (`model_type`) | Core Attention / Recurrent / Residual | FFN / MoE / External Tables | Quant Formats | SpecDec Lanes | Highest-ROI Waves 1–9E Megakernels to Port First |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B / Allosaurus-125B / Qwen3.8-Flash-Next** (`qwen4_exp`, `qwen4_moe`) | Hybrid **GDN** (30–36L) + **QSA** (10–12L, block-64 indexer) + **4-stream mHC** | 256–512 exp top-8/10 MoE + shared + **SSD PLE** (11.9–51 GiB) | `JANGHT` (2.3/3.0 + Q6/Q8), `JANGH2`, `JANG_4M/6M` | **DFlash2** (Tree + Ring + ActiveVocab + Media), **Adaptive Native MTP** | `Qwen4ExpHCMegakernel` (BF16/Q8, `BM∈{4,8}`), `JANGTFastDecode` (M1..16 inline), `JANGTGroupedVerifyKernel`, `Qwen4ExpFusedAffineMoE`, `vlmGatedDeltaTree`/`CommitTree`, `vmlx_qsa_indexer_score_v2`, `PersistentBatchSSMGroup`, `DFlash2` Ring Attn, `Two-Tier QKV` + `TurboQuantFlashAttention` |
| **Qwen3.5 / 3.6 / 3.8-27B / Ornith-122B** (`qwen3_5*`) | Hybrid **GDN** + Full GQA (`D=256, H_kv=4` on 27B) | Dense (27B, 64L) or 256-exp MoE + shared | `JANGH2` (dense & routed), `JANGTQ`, `JANG_4D/4M` | **DFlash2** (Tree + Ring + Media), **Adaptive Native MTP** (+ `Prism` 4b/g32) | `JANGHDenseFastQMV` (`float4`/`half4`), `JANGHPrefillKernel` (`M>=17`), `Qwen35RouterTail` (`S=1`), `DFlash2` Ring Attn, `Direct TurboQuant Split-KV` (`-2.5 GB` @ 10K, `6×` less KV), `Two-Tier QKV Prefill`, `PersistentBatchSSMGroup` |
| **MiniCPM-V 4.7** (`minicpmv4_7`) | Qwen3.5 GDN + GQA + NaViT canvas | Dense (1B) or 256-exp MoE (35B) | `JANGH2`, Affine | **DSpark-on-DFlash2**, Native MTP | Same as `Qwen35`/`Qwen35MoE` + `ChunkedPrefillVLM` + `computeMediaSalt` |
| **DeepSeek-V4 / V4.1-Flash** (`deepseek_v4*`) | Hybrid **CSA/HCA** (win 128 + indexer) + **MLA** (`D=512`, `qkRope=64`) + **4-stream Sinkhorn mHC** | MoE (`sqrt(softplus)`) + shared + **Engram** | `JANGHT` + **MXFP8** + Affine8, `JANGTQ`, FP4+FP8 | **DSparkV41** (3-stage MoE+mHC+BF16 Markov) | `DeepseekV41FP8Rows`, `DeepseekV41FusedMoE`, `DeepseekV41HCRows`, `DeepseekV41FusedIndexScores`/`MPPIndexScores`, `DSV41IndexedAttentionNAX`, `JANGTFastDecode` (`routes=6`) |
| **ERNIE 5.5 Flash** (`ernie5_5_moe`) | Hybrid **HCA** (win 128 + YaRN + VHA) + **MLA** + **4-stream mHC** | 2 dense + 512-exp top-10 clamped MoE + **MultiMax** | `JANGH3` + **MXFP8**, native **MXFP4** + Block-128 FP8 | **Ernie55DSpark** (plain RoPE `8e6` + `dsparkMarkovArgmax`) | `Ernie55Kernels` (`sparseMLAPrefill`, `prepareHCARows`, `invRoPEVHAGroup`, `fusedHCCollapseNorm`, `dsparkMarkovArgmax`), `Ernie55MXFP4Kernels`, `JANGHFusedGateUpKernel` (`float4`) |
| **Hy4-flash** (`hy_v4_flash`) | Hybrid **DSA** (MLA + IndexPool top-512/2048) + **SWA** (512) + **4-stream iHC** | 41 **LatentMoE** (512 exp top-16) + **118 GiB SSD Engram** | Native pre-stacked **MXFP4** + **Block-128 FP8** | **DFly2** (5L inline, **0 B extra KV**) | `HyV4FlashKernels`, `Ernie55Kernels.sparseMLAPrefill`, `ResidentSafetensorsReader` (`F_NOCACHE`) |
| **MiniMax-M3 / M3.1** (`minimax_m3*`) | **MSA** (block-128 max-pool + top-K blocks), `(1+w)` RMSNorm, partial RoPE | Sigmoid MoE (SwiGLU-OAI `1.702/7.0`) | `JANGHT`, **MXFP8**, Affine | **MiniMaxM3DSpark** (Markov top-32 + `DSparkPricedWidth`) | `MiniMaxM3FusedAttention`/`FusedDecode`/`FusedMoE`/`MSA`, `JANGTFastDecode` (`routes=4`) |
| **GLM-5.3-Flash** (`glm5_next`) | Hybrid **KDA** + **MLA/DSA** + **4-stream Sinkhorn mHC** | Sparse MoE + shared | `JANGHT`, `JANGH2`, Affine | **DFlash2** (`Glm5NextDFlash2`, **`LaneQMM` OFF on target!**) | `JANGTFastDecode`, `KDAFusedDecode`, `DFlash2` Ring Attn (drafter), `PersistentBatchSSMGroup` |
| **Ling 3.0 / 3.2 Air** (`bailing_moe_v3_vl`) | Hybrid **KDA** (35L) + **MLA** (7L, YaRN + M-RoPE) | 2 dense + 40 MoE (512 exp top-8, L35–41 clamps) | `JANGHT`, `JANGH2`, MXFP4/FP8 | **Adaptive Native MTP** (Layer-42 head, `MediaCapable` + `PromptPriming`) | `BailingMoeV3Kernels`, `KDAFusedDecode`, `JANGTFastDecode`/`JANGH*`, `PersistentBatchSSMGroup` |
| **Inkling-2-Mini** (`inkling2_loop`) | **Looped 24L** (`[6,18)` × 3 → 48 slots!) + 20 SWA / 4 Full + **No RoPE** + 4 FP32 convs/L | 128-exp top-8 softcapped MoE | `JANGHT`, `JANGH2`, Affine8 | **Inkling2DSpark** (folded RNN Markov, state in cache array) | `Inkling2Kernels`/`Decode`/`Verify`, `JANGH*`/`JANGT*`, `LaneQMMTargetPolicy` |
| **Nemotron-H / 3.5-Bolt / Omni / Audex** (`nemotron_h*`) | Hybrid **Mamba-2 SSM** + GQA | Gate-less **ReLU²** MoE (`fc1`/`fc2`) | `JANGH2` (`Relu2`), `JANGTQ`, **NVFP4** (LiLiCorr), Affine | **LiLiCorr** (`NativeMTPBlockDraftModel`), recursive **MTP**, **DFlash2** | `JANGHRelu2RoutedExpertLayer`, 128-bit BF16 router (W8E), `PersistentBatchSSMGroup`, `Two-Tier QKV` + `TurboQuantFlashAttention` |
| **Ripple-65B** (`ricursive`) | 80L 4:1 SWA (RoPE) + Full (**No RoPE**), value-residual `lerp`, gated attn | Dense clamped SwiGLU (`±20`) | `JANGH2` dense 1-exp, Affine | **DFlash2** (`draftWindow=16384`, `no_rope_layers`) | `JANGHDenseFastQMV` (`float4`), `JANGHPrefillKernel` (`M>=17`), `DFlash2` Ring Attn, `TurboQuantFlashAttention` |
| **K2-Horizon** (`k2_horizon`) | GQA + **Grouped RMSNorm** (`4` groups) | Dense / 1-exp `JANGH2` | `JANGH2`, Affine | **DFlash2** (Tree) + **Uno** self-spec | `K2GroupedNormFusion`, `JANGHDenseFastQMV`, `DFlash2Kernels` |
| **Gemma 4 / Unified / Diffusion** (`gemma4*`, `diffusion_gemma`) | Hybrid SWA + Full GQA + PLE; `DiffusionGemma` block diffusion | Dense (12B/31B) or MoE (26B-A4B) | **MXFP4 QAT**, `JANG_4M`, Affine, BF16 | `BlockDiffusionTokenIterator` | `LaneQMM`/`Metal3LaneQMM`, `Two-Tier QKV Prefill`, `TurboQuantFlashAttention` |
| **Flint / Naive-N0.5 / MiMo-V2.6 / LFM2-3 / ZAYA1 / Mistral 3-4 / DeepSeek-V3 / Kimi K2.5 / MiniMax-M2 / Laguna / Step 3.5-3.7 / Muse / Apertus 1.5 / Spark 2.5** | Hybrid SWA/Full, MLA (`Mistral 4`/`DSV3`), FP8 Indexer (`Naive-N0.5`), CCA (`ZAYA1`), Conv+GQA (`LFM2/3`) | Dense or MoE (`JANGH2` / `JANGTQ` / `MXFP4` / Affine) | Format-dependent (`JANGH2`, `JANGTQ`, `MXFP4`, Affine) | Family-specific | Universal Waves 8–9E stack (`LaneQMM`/`Metal3LaneQMM`, `JANGTQStreamingExperts`, `PersistentBatchSSMGroup`, `Two-Tier QKV Prefill`, `Direct TurboQuant Split-KV`) |

### 6.2 Standard LLM & VLM Families (Automatic Universal Speedups)
All standard models (`Llama`, `Qwen2/3/3MoE/3Next`, `Gemma 1–3n`, `Phi 1–4/MoE`, `Mixtral`, `GLM4/4V/OCR`, `Granite/MoEHybrid`, `FalconH1`, `Jamba`, `Cohere`, `Starcoder2`, `InternLM2`, `MiniCPM`, `Nanbeige`, `Bitnet`, `SmolLM3`, `Olmo 2/3/E`, `Qwen2/2.5/3VL`, `Pixtral`, `Idefics3`, `SmolVLM2`, `FastVLM`, `DeepseekOCR`) inherit automatically without per-model code changes:
- `LaneQMM` / `Metal3LaneQMM` (`4/6/8-bit` fused dual + Gate+Up+SiLU + `0 MiB` `SBt` + Steel Split-K)
- `FastGPUSampler` (2-stage GPU sampling)
- `Two-Tier QKV FlashAttention-2 Prefill` (W9D) + `QuantizedFlashDecodeAttention` `BK=4` (W8D)
- `Direct TurboQuant Split-KV Flash-Decoding` (W9E, `5.96×` less KV RAM)
- `BatchEngine` zero-copy `BatchKVCache` + double-buffering + chunked prefill + `PersistentBatchSSMGroup` (W8C–W9B)
- `DiskCacheBlockStore` 4K-block Merkle SSD cache + `ExactBoundaryMemoryStore` Keep Cache in RAM (W3/W7/W8F)

---

## 7. Cache Stack, 1M Long-Context, Concurrency (`B = 2..16+`) & Smart-Swap

### 7.1 3-Tier Prefix Cache Architecture
1. **Tier 0 — Exact-Boundary Resident RAM Cache (`ExactBoundaryMemoryStore.swift`, Wave 3/7)**:
   - Default **OFF** on ordinary single-batch loads (`AGENTS.md` low-RAM rule); enabled via Agent "Keep Cache in RAM" (`keepCacheInRAM`).
   - Keyed by `(tokens, mediaSalt)` at exact turn/tool boundaries; stores KV + SSM/GDN recurrent state + compacted `DFlash2` v2 conditioning so repeated agent tool-call turns hit in **`< 10–30 ms` warm TTFT** with zero disk I/O and zero SSM re-prefill.
   - Must survive background helper/subagent calls (`osaurus#3638`) and single-model smart-swap handoffs (`osaurus#3644`).
2. **Tier 1 — 4K-Block Merkle Delta SSD Cache (`DiskCacheBlockStore.swift`, `DiskCache.swift`, `TQDiskSerializer.swift`, `SSMCompanionDiskStore.swift`, Wave 8F)**:
   - Splits KV history into **content-addressed 4,096-token immutable blocks** chained by cryptographic Merkle hashes (`parentHash || blockTokens || mediaSalt`), writing **only the new delta block + tail** on each multi-turn tool call (`O(1)` write per turn instead of rewriting 32K–256K bytes!).
   - **Zero-Terminal-Wait Write-Behind**: Detached asynchronous snapshot writers under `DiskWriterPayloadBudget` so users never block on SSD flushes between turns.
   - **Hybrid Companion Snapshots**: Stores quantized/INT8 GDN/Mamba/KDA states + `QSAKVCache.mediaPositionOffset` + `DFlash2PrefixContext` v2 alongside block checkpoints; `TQDiskSerializer.readMetaInt32` reads metadata directly from disk without per-layer GPU slice syncs (Wave 3).
   - **Wave 9E Direct TurboQuant SSD Restore**: `TurboQuantKVCache.restoreCompressed` keeps restored layers in compressed `EncodedKeys`/`EncodedValues` directly (skipping FP16 reconstruction!), cutting 10.4K SSD restore TTFT by **`2.03×` on M5 Max** (`2.096 → 1.030 s`) and **`2.71×` on M1–M4 `NO_NAX=1`** (`2.096 → 0.774 s`).
3. **Paged RAM KV Cache Default Policy**:
   - **MUST default to OFF** on standard single-batch chat/server loads (`LoadConfiguration`). Reserve paged RAM cache strictly for explicit high-concurrency / benchmark opt-in.

### 7.2 1M Long-Context Sustained Stack (`32K → 1M`)
1. **Geometric Pre-Reservation (`KVCacheSimple`, Wave 8B)**: Doubles capacity instead of fixed 256-token reallocs — eliminates `O(N²)` copy cliffs during long generation.
2. **Symbolic `.causal` Masking (Wave 9A)**: Never materialize `[B, 1, L, N]` float masks for quantized/TurboQuant KV attention — pass symbolic `.causal` directly into kernels (saves `> 8 GiB` transient RAM at `L=2048, N=512K`).
3. **Two-Tier Quantized KV Prefill (`QuantizedFlashDecodeAttention.swift`, Wave 9D)**:
   - **Tier-A (`dequantBytes <= 512 MiB`, covers up to ~128K–256K)**: Dequantizes K/V once and dispatches `MLXFast.scaledDotProductAttention` (`FA2`, zero `[B, H_q, L, N]` score tensor).
   - **Tier-B (`dequantBytes > 512 MiB`, up to 1M+)**: Blocked online-softmax `quantizedMM` over `CK ∈ [512, 4096]` targeting `<= 16M` score elements (`~32 MiB` BF16) → strict **`O(1)` peak transient HBM** at 1M context! (`1.51×–3.31×` faster, `3.0×–5.6×` less RAM across NAX & `NO_NAX=1`).
4. **Direct Orthogonal-Domain `TurboQuantKVCache` Split-KV (Wave 9E)**:
   - Deletes persistent FP16 `unifiedKeys`/`unifiedValues` entirely! Keeps compressed `EncodedKeys`/`EncodedValues` (`5.96×` smaller than FP16 at 3-bit `D=256`).
   - **Critical Memory Ownership Fix (`TQEncoder.detachedCopy`)**: MLX slice views (`keys[..., 0..<4, :]`) share `std::shared_ptr<Data>` with the parent `320 MB` FP16 buffer! You MUST materialize a fresh compact buffer (`detachedCopy`) for `sinkData`/`tailData` and call `MLX.eval` immediately before dropping the parent tensor — otherwise the parent FP16 KV remains pinned in GPU RAM (`-2.49 GB` live `peak_footprint` fix!). Also deduplicate per-layer rotation/QJL matrices via `TQEncoder.EncoderState.shared(...)` (storing FP16 `qjlSTransposedScaled`).
5. **Single-Pass Fused QSA Indexer Scorer (`Qwen4ExpQSA.swift`, Wave 9E)**:
   - `vmlx_qsa_indexer_score_v2`: `S=1` hoists all `H_idx <= 8` query heads in registers & sweeps 16 blocks/SG (`3.67×` at 64K, `3.00×` at 128K, `1.52×` at 1M); `S=2..16` fuses inline causal `-inf` mask up to `S * nBlk <= 131_072` (`4.01×` at 16K).

### 7.3 Multi-Batch Concurrency (`B = 2..16+`, Waves 8C–9B)
1. **Zero-Copy `BatchKVCache` Decode (Wave 8D)**: In-place scatter-write at each slot's cursor (`leftPadding` + per-slot `offsets`) — eliminates per-step `O(B·L)` KV concatenation copies!
2. **Persistent `BatchEngine` SSM/Mamba Pool (`PersistentBatchSSMGroup`, Wave 9B)**: Allocates persistent `[maxSlots, ...]` recurrent conv & SSM state buffers across decode steps instead of stacking/splitting per-request `MambaCache` arrays every token (`Qwen4-35B` `B=4`: **`+35.2%` NAX / `+13.7%` M1–M4**, bit-identical!).
3. **CPU–GPU Double-Buffering + Chunked Prefill (Waves 8C/8D)**: Overlaps token sampling/detokenization with next-step GPU execution; interleaves long prefill chunks (`step = 512..2048`) so new arrivals never cause head-of-line decode stalls.
4. **Hoisted Batched RoPE & `B > 1` PLE Conv (Wave 9A)**: Hoists `offsetArray` outside layer loops and vectorizes `dilatedConvKernel` across `B > 1`.
5. **MoE `B >= 8` Routing Cliff Guard (Wave 9A)**: Keeps `JANGHRoutedDecodeBlock` on direct fast decode whenever `pairs < 1.5 * numExperts` instead of paying bucketizer + padded GEMM overhead on sparse `B=8` batches.

### 7.4 Single-Model Smart-Swap Residency ("Only Keep One Model in RAM", `osaurus#3644`)
- When a local main-chat model delegates to a local subagent/tool model (LLM, VLM, or image-gen/edit) under `keepOneModelInRAM`:
  1. Finalize & persist the main chat's prefix checkpoint to 4K-block SSD cache (and preserve its handoff parent pointer + `keepCacheInRAM` setting — **never** clear `keepCacheInRAM` or clobber the main chat's parent cache chain during swap!).
  2. Unload main model → wait for `phys_footprint` reclamation → load delegate model → run subagent task → unload delegate model.
  3. Reload main chat model → restore from 4K-block SSD prefix cache (`~0.7–1.0 s` TTFT with Wave 9E Direct TurboQuant or `< 0.5 s` with QSA/GDN snapshots) and resume seamlessly with zero lost context.

---

## 8. Downstream Engine Porting Playbooks (`trex`, `mlx-studio`, `vmlx-py`)

### 8.1 `trex` (Rust + Direct Metal / `objc2-metal`)
`trex` has the **highest ultimate ceiling** because it eliminates MLX lazy-graph construction & command-buffer split overhead:
1. **Direct `MTLComputePipelineState` Compilation**: Lift the exact Metal shader strings verbatim from `vmlx-swift` (`Qwen4ExpHCMegakernel`, `JANGTFastDecode`, `JANGH*`, `DFlash2Kernels`, `TurboQuantFlashAttention`, `Qwen4ExpQSA`, `QuantizedFlashDecodeAttention`), specializing constants (`D, I, HC, BM, SG_PER_TG, G_SZ`) via `MTLFunctionConstantValues`!
2. **Command-Buffer Chaining & Zero-Bubble Single-Encoder Decode**: Encode an entire transformer layer (or full model decode step) into 1–2 `MTLComputeCommandEncoder`s using explicit `memoryBarrier(scope: .buffers)` between dependent dispatches. Target **`< 3%` GPU idle bubble** vs `5–10%` in graph runtimes.
3. **MSL 4.1 Persistent Megakernels (macOS 27.0+ Opt-In)**: Use `descriptor.optimizeForPersistentKernel = YES`, `recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup`, and `metal::atomic_wait_simdgroup` / `atomic_notify_all_simdgroup` for true 1-dispatch decode on M5+, keeping Metal 3.2 pipelines as the universal M1–M4 / macOS 15–26 path.
4. **Zero-Copy Static Buffer Arena**: Pre-allocate persistent `[maxSlots, ...]` `MTLStorageModePrivate` KV/SSM pools (matching Wave 9B `PersistentBatchSSMGroup`) and `MTLStorageModeShared` ring buffers for async SSD `pread` (PLE/Engram tables) + `FastGPUSampler` token readback.
5. **Prioritized Port Order for `trex`**:
   - Phase 1: `JANGH2/3/4` + `JANGT` (`v2_halfbits` inline H128) + `Metal3LaneQMM` (`0 MiB` `SBt`, FP16 MMA on M1–M4) + `Qwen4ExpHCMegakernel` (`BM∈{4,8}`).
   - Phase 2: `DFlash2` (`gdconv_k2`, 2-stage `topK`, fused Markov, zero-copy circular-ring Split-KV) + `Adaptive Native MTP` (light offset checkpoint + `nativeMTPPrime` chunk eval) + `DSpark` (Gumbel coupling) + `DFly2` (0-KV DSA reuse) + `LiLiCorr` (post-matmul `weight_scale_2`).
   - Phase 3: `Direct TurboQuant Split-KV` (`pass0`/`pass1`/`pass2`, detached sink/tail) + `Two-Tier QKV Prefill` + `vmlx_qsa_indexer_score_v2` + 4K-block Merkle SSD cache.

### 8.2 `vmlx-py` (Python + MLX `mx.fast.metal_kernel`)
1. **Direct Kernel Translation**: `vmlx-swift` uses `MLXFast.metalKernel(...)` with explicit `template: [(String, Any)]`, `grid:`, and `threadGroup:` — which maps **1:1** to Python `mx.fast.metal_kernel(name=..., input_names=..., output_names=..., source=..., header=..., ensure_row_contiguous=True)`!
2. **Critical Python/MLX Gotchas**:
   - **Detached Slice Trap (Wave 9E)**: Just like Swift MLX, Python slices `k[:, :, :4, :]` retain a `std::shared_ptr` reference to the entire source FP16 tensor! Always call `mx.eval(mx.array(k[:, :, :4, :]))` or `mx.contiguous(k[:, :, :4, :])` (forcing a fresh compact allocation) before deleting the source tensor when compressing to TurboQuant.
   - **Per-Chunk `mx.eval` in MTP Prompt Priming & VLM Prefill**: Never accumulate lazy graphs across 512-token chunks — call `mx.eval(cache)` + `mx.clear_cache()` every chunk.
   - **Avoid Python Per-Token Dispatch Loops**: Keep `DFlash2` Markov path trace, 2-stage `topK`, `apply_penalties`, `LiLiCorr` `greedyWalk`, and `FastGPUSampler` inside single `mx.fast.metal_kernel` dispatches to prevent Python GIL / host-overhead stalls.
   - **Re-Use Exact Kernel Strings**: `JANGTKernels.swift` was originally ported line-for-line from `vmlx_engine/jangt/*.py` — keep `vmlx-swift` and `vmlx-py` shader bodies synchronized (especially Wave 9B `JANGTFastDecode` `M=1..16`, Wave 9C `float4` H32, Wave 9D Two-Tier QKV & dense `JANGH2`, Wave 9E Direct TurboQuant `v9` & QSA Scorer `v2`).

### 8.3 `mlx-studio` (Orchestration, App Server & Multi-Model Runtime)
1. **Exact Caching & Residency Settings**:
   - Default `pagedRAMCache = false` and `keepCacheInRAM = false` on ordinary single-batch loads; expose explicit Agent `keepCacheInRAM` toggle backed by `ExactBoundaryMemoryStore`.
   - Adopt 4K-block Merkle delta SSD caching (`DiskCacheBlockStore`) with async write-behind (`DiskWriterPayloadBudget`) and `computeMediaSalt` SHA-256 media keying.
   - Preserve main-chat parent pointer and `keepCacheInRAM` across `keepOneModelInRAM` smart-swaps (`osaurus#3644`).
2. **Real Prefill Progress Telemetry**: Wire `PrefillProgressReporter` directly from chunked prefill / vision tower / SSD restore stages (never fake UI timers).
3. **Hardware-Aware SpecDec Defaults**: Surface `Adaptive Native MTP`, `DFlash2`, `DSpark`, `DFly2`, and `LiLiCorr` automatically from bundle metadata without hardcoded draft depths; select NAX vs M1–M4 width ladders from actual GPU family detection.

---

## 9. Consolidated `VMLX_*` Environment Flag Registry

| Flag | Default | Purpose / Scope |
|---|---|---|
| `VMLX_EMULATE_NO_NAX` | unset (`0`) | Forces all NAX dispatch gates onto M1–M4 Metal 3 paths on M5 hardware for parity testing & profiling. |
| `VMLX_TQ_DIRECT_SPLIT_KV` | ON (`!=0`) | Wave 9E direct orthogonal-domain `TurboQuantKVCache` Split-KV Flash-Decoding (`0` = legacy FP16 reconstruct). |
| `VMLX_QSA_FUSED_SCORE` | ON (`!=0`) | Wave 9E single-pass fused `vmlx_qsa_indexer_score_v2` (`0` = legacy multi-op indexer). |
| `VMLX_QKV_FLASH_DECODE` / `VMLX_QKV_FLASH_PREFILL` | ON (`!=0`) | Wave 8D `BK=4` Q4/Q8 Flash-Decoding & Wave 9D Two-Tier Q4/Q8 FlashAttention-2 Prefill. |
| `VMLX_QKV_PREFILL_MAX_DEQUANT_MB` | `512` | Byte budget crossover between Tier-A FA2 and Tier-B `O(1)`-RAM blocked `quantizedMM` prefill. |
| `VMLX_DFLASH2_RING_ATTN` | ON (`!=0`) | Wave 9B zero-copy circular-ring `DFlash2` Split-KV attention (`1pass` / `split`). |
| `VMLX_DFLASH2_COMPACT_CONTEXT` | ON (`!=0`) | Wave 8D 5× post-`fc` conditioning compaction (`DFlash2PrefixContext` v2). |
| `VMLX_DFLASH2_ACTIVE_VOCAB` | ON (`!=0`) | Wave 8D zero-copy active-vocab subsetting (`-38.7%` draft `lm_head` on Qwen4). |
| `VMLX_DFLASH2_TREE` / `_PROMPT_LOOKUP` / `_PENALTIES` | ON (`!=0`) | DFlash2 tree verify, 4-gram lookup merge, and single-dispatch Metal penalty kernel. |
| `VMLX_DFLASH2_WIDTHS` / `_BLOCK` / `_DRAFT_WINDOW` | auto | Override DFlash2 adaptive width ladder (`0` disables chooser), block size, or draft KV window. |
| `VMLX_MTP_DEPTH_CAP` | auto (`7`) | Optional cap on Adaptive Native MTP `runtimeTopRung` (`<= 7` row-exact ceiling). |
| `VMLX_MTP_LIGHT_CHECKPOINT` / `_ALIGNED_HEAD_CACHE` / `_PRESERVE_PRIMED_HEAD` | ON (`!=0`) | Wave 8A/9C offset-only checkpointing & zero-wipe `mtpCache` preservation via `nativeMTPPrime`. |
| `VMLX_NATIVE_MTP_PROMPT_PRIMING` / `_COPY` / `_AR_SAFETY` | ON (`!=0`) | Per-chunk eval MTP prompt priming, greedy 4-gram copy proposer, reversible AR-safety governor. |
| `VMLX_MTP_DEPTH_CHOOSER` / `_COMPILED_VERIFY` | OFF (`0`) | Opt-in clock-tracking MTP cost-model depth chooser & opt-in compiled staged verify. |
| `VMLX_MTP_VERIFY_PREFETCH` / `_MAX_CTX` | ON / `2048` | Dedicated-stream verify prefetch (capped at 2048 ctx to prevent QSA stream fences). |
| `VMLX_DSPARK` / `VMLX_DSV41_DSPARK` / `VMLX_DFLY2` | ON (`!=0`) | Enable/disable `DSpark` family lanes (`V41`, `MiniMaxM3`, `Ernie55`, `Inkling2`) and `DFly2`. |
| `VMLX_DSPARK_PRICED_WIDTH` / `_MEASURED_WIDTH` / `_PROMPT_LOOKUP` | ON / OFF / ON | DSpark width planners & greedy prompt-lookup bypass. |
| `VMLX_DSPARK_MARKOV_CANDIDATES` / `_V41_BF16_MARKOV` | `32/64` / ON | Markov top-K candidate count and DeepSeek-V4.1 BF16 Markov head toggle. |
| `VMLX_DFLY2_WIDTH` / `_MAX_DRAFT` / `_ROW_COST` | auto / `0.08` | DFly2 width, max draft, and priced-width row cost. |
| `VMLX_QWEN35_ROUTER_TAIL` | ON (`!=0`) | Wave 7 fused `S=1` `Qwen35RouterTail` (`-160` launches/step). |
| `VMLX_ERNIE_FUSE_PROJ` | ON (`!=0`) | Fused `wq_b + o_gate` projection in `Ernie55DSpark`. |

---

## 10. Empirically Rejected Paths & Apple Silicon Pitfalls (Do Not Re-Implement)

Every entry below was benchmarked A/B on real Apple Silicon hardware (M5 Max 40c and/or `VMLX_EMULATE_NO_NAX=1`) and **reverted or strictly gated**:

| Rejected / Gated Approach | Observed Failure / Regression | Proven Replacement |
|---|---|---|
| **NAX `matmul2d` for `Qwen4ExpHCMegakernel` on `M=2..8` MTP verify** | Regressed verify latency vs register QMV due to matrix-tile padding overhead on narrow `M`. | Unrolled `BM ∈ {4, 8}` pure Metal 3 QMV (Wave 9C: `+15–28%` faster). |
| **Shared-`Wg` `< 16 KB` NAX Gate+Up cold prefill (`VMLX_JANGH_NAX_SHARE_WG`)** | Regressed `Allosaurus-125B` 5K cold prefill `-2.2%..-3.5%` (4 vs 2 TG barriers/K-step + 2× `Atile` loads on M5's 64 KB SRAM/core). | Keep independent 2-barrier NAX tiles (`JANGHPrefillKernel` Wave 9D). |
| **Zero-barrier register-only `G=3` TurboQuant `pass1` (`v7`)** | Regressed `0.63 → 1.08 ms` (`1.71×` slower) from doing `2×` bit-unpacks instead of `1×` shared TG unpack. | Collaborative-TG `v9` with compile-time `SG_PER_TG` & zero dynamic shuffles (`0.43 ms` `pass1` at 64K). |
| **Dynamic loop-bound `float scores[8]` / local `const float LV[4]` LUTs** | Forced LLVM Air register-file stack spills (`+30–40%` slowdown). | Compile-time `SG_PER_TG` / `BM` specialization & branchless `select`/sign-flip codebooks. |
| **Retaining MLX slices (`keys[..., 0..<4, :]`) as `sinkData`/`tailData`** | Silently pinned entire `320 MB` parent FP16 KV buffer via shared `std::shared_ptr<Data>` (`+2.49 GB` wasted `phys_footprint`!). | `TQEncoder.detachedCopy(_:)` + immediate `MLX.eval` before releasing parent KV (Wave 9E). |
| **`LaneQMM` enabled on `glm5_next` target** | Corrupts generation output past `index_topk` (~3K–6K context). | Hard-disable `LaneQMM` on `glm5_next` via `LaneQMMTargetPolicy`. |
| **`LaneQMM` enabled at small batch `B < 8` or `JANGHRoutedDecodeBlock` at `pairs < 1.5*E`** | Padded tiled GEMM loses to direct QMV when active row density is sparse (`B=8` cliff). | Gate `JANGH` bucketized GEMM on `pairs >= 1.5 * E` (Wave 9A). |
| **Scalar-FMA quantized KV prefill kernel** | Orders of magnitude slower than matrix-unit FA2 / `quantizedMM` on long prompts. | Two-Tier `dequant+FA2` (`<= 512 MiB`) / blocked `quantizedMM` (Wave 9D: `1.51×–3.31×` faster). |
| **Lazy `NativeMTPPromptPrimer` without per-chunk `MLX.eval`** | Spiked peak memory to **52 GB** on 32K prompt (`Allosaurus-125B`). | Per-chunk `MLX.eval(cache, pending!)` in `NativeMTPPromptPrimer`. |
| **Using target HCA YaRN (`160k/16`) inside `Ernie55DSpark` drafter** | Silently collapses draft acceptance rate. | Plain RoPE (`theta = 8e6, factor = 1.0`) in `Ernie55DSpark`. |
| **Pre-folding `NVFP4` `weight_scale_2` into micro-scales** | Overflows/underflows FP8 micro-scale exponent range, corrupting `LiLiCorr` logits. | Apply `weight_scale_2` **post-matmul** in output dtype. |
| **Timing AR-safety governor with wall clock including host SSE/detokenize wait** | Spurious AR fallback during streaming/tool-call backpressure. | Always use `arSafetyClockNow()` excluding `consumerWaitTotal`. |
| **256-thread H32 epilogue at `M = 1..4`** | Underutilized SGs + barrier overhead on tiny row counts. | Unrolled single-SG / narrow-TG epilogue for `M <= 4`. |
| **INT8-activation prefill on Apple9 (`M3`/`M4`) or high-outlier `mHC` models** | Apple9 INT8 MMA is `~0.9×` BF16; `mHC` outliers yield `KL ~ 7.7e-3`. | Restrict INT8-activation prefill strictly to Apple10+ (`M5+`) clean dense/hybrid checkpoints. |
| **ANE offload for routed MoE or SpecDec decode** | Static MIL shapes cannot dynamically gather experts; `0.1–0.5 ms` XPC latency × 40L = `4–20 ms` dead stall. | 100% Metal GPU for all MoE & decode; ANE only for dense FFN prefill (`>= 512` rows) or async ViT overlap. |

---

## 11. Mandatory Verification Gates (`phys_footprint`, `NO_NAX=1`, Real In-App Proof)

Before any downstream engine (`trex`, `mlx-studio`, `vmlx-py`, `vmlx-swift`, `osaurus`) declares a kernel, SpecDec lane, or cache wave complete:

1. **Dual-Architecture Parity (`NAX` + `VMLX_EMULATE_NO_NAX=1`)**: Every kernel and model test suite MUST pass on both M5 NAX and emulated M1–M4 Metal 3 with exact/within-ULP numerical parity and zero regressions.
2. **Real Activity Monitor `phys_footprint` Gate**: Measure `footprint -p <pid>` or `task_info(TASK_VM_INFO).phys_footprint` (never confuse with RSS, and never artificially lower `MLX.Memory.memoryLimit`).
3. **Coherency + Multi-Turn + Cache Telemetry Proof**: Record exact `tok/s`, multi-turn recall across turns, zero protocol-marker leakage, zero loops/length-cap fake passes, and exact cache telemetry (KV mode, prefix/SSD/RAM hits, `turbo_quant_kv_layer_count`).
4. **Real In-App Verification (`RunBench` Is NOT App Parity)**: Standalone kernel/model harnesses (`RunBench`) omit HTTP/SSE tokenization, prompt templating, tool-call parsing, SSD write-behind, and residency management. Always validate end-to-end multi-turn, tool-call, SpecDec, TurboQuant, and concurrent `B > 1` runs inside the real Release desktop/server application (`osaurus.app` / `mlx-studio` / `trex` server).
