import Foundation
import MLX
import MLXFast

/// Exact-shape Qwen4Exp/Ornith q2/q3/q4/q5/q6 affine routed-MoE decode kernels.
///
/// Gate and up share one packed-weight walk. The second kernel applies the
/// router scores while reducing the down projections directly into the
/// hidden vector, avoiding a materialized `[routes, hidden]` routed
/// output. Inputs and outputs are BF16; quantized dot products and reduction
/// accumulate in FP32 registers.
public enum Qwen4ExpFusedAffineMoE {
    public typealias Reducer = (MLXArray, MLXArray, MLXArray) -> MLXArray?

    private struct Shape: Equatable {
        let inputDimensions: Int
        let expertDimensions: Int
        let routes: Int
    }

    /// Deliberately exact, audited production contracts. Do not turn this into
    /// an arbitrary-shape fast path without adding parity and live rows.
    private static let qwen4ExpShape = Shape(
        inputDimensions: 2560, expertDimensions: 640, routes: 10)
    private static let ornith35Shape = Shape(
        inputDimensions: 2048, expertDimensions: 512, routes: 8)
    /// Draft qualification: q4g64 BF16 only. See runtime/ornith-122b-affine-kernel.md
    /// for numerical coverage and the outstanding model/app promotion gates.
    private static let ornith122BShape = Shape(
        inputDimensions: 3072, expertDimensions: 1024, routes: 8)
    /// GLM-5.3 (`glm5_next`): hidden 4096, `moe_intermediate_size` 2048, 8 of 288 experts routed.
    ///
    /// Added with the parity coverage this comment asks for — `Qwen4ExpFusedAffineMoEShapeTests`
    /// runs the fused reducer against the generic routed path at exactly this geometry, including
    /// GLM-5.3's mixed expert quantization (gate/up at 2 bits group 128, down at either 2/128 or
    /// 3/64 depending on the layer). Before this, `makeReducer` returned nil for GLM-5.3 and its
    /// `SwitchGLU` fell back to three separate `gatherQuantizedMM` dispatches per layer — on a model
    /// that routes 8 of 288 experts through 42 sparse layers, so the MoE is its dominant decode
    /// compute.
    private static let glm5NextShape = Shape(
        inputDimensions: 4096, expertDimensions: 2048, routes: 8)
    private static let supportedShapes = [qwen4ExpShape, ornith35Shape, ornith122BShape, glm5NextShape]
    private static let supportedBits = Set([2, 3, 4, 5, 6, 8])
    /// 128 joins 32 and 64 for GLM-5.3, whose 2-bit expert projections are grouped at 128.
    ///
    /// Nothing in either kernel is sized by the group: it appears only as `GROUP_SIZE / VALUES_PER_PACK`
    /// and `<reduced dim> / GROUP_SIZE`, both plain integer divisions on template constants. What the
    /// group size must satisfy is DIVISIBILITY, and that is now checked directly by
    /// `geometryIsRepresentable` rather than implied by a list — so this set records what has been
    /// QUALIFIED while the guard enforces what is POSSIBLE, and adding a future entry fails safe
    /// instead of computing garbage.
    private static let supportedGroupSizes = Set([32, 64, 128])

    /// How many quantized values share one 32-bit-ish pack, for a given bit width — the packing the
    /// kernels' `VALUES_PER_PACK` computes, restated here so the Swift guard and the Metal source
    /// cannot drift apart.
    private static func valuesPerPack(_ bits: Int) -> Int {
        (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits)
    }

    /// The structural preconditions BOTH kernels assume, checked rather than assumed.
    ///
    /// Gate and up walk the INPUT dimension; down walks the EXPERT dimension. Each needs its packs
    /// to tile its reduced axis, its group to be a whole number of packs, and its reduced axis to be
    /// a whole number of groups. A shape that fails any of these does not run slowly — it reads off
    /// the end of a row, so the allow-list above must never be the only thing standing between a new
    /// geometry and the kernel.
    private static func geometryIsRepresentable(
        _ shape: Shape, gate: QuantizedSwitchLinear, up: QuantizedSwitchLinear,
        down: QuantizedSwitchLinear
    ) -> Bool {
        func tiles(_ reduced: Int, _ bits: Int, _ groupSize: Int) -> Bool {
            let perPack = valuesPerPack(bits)
            return perPack > 0 && reduced % perPack == 0 && groupSize % perPack == 0
                && reduced % groupSize == 0
        }
        return tiles(shape.inputDimensions, gate.bits, gate.groupSize)
            && tiles(shape.inputDimensions, up.bits, up.groupSize)
            && tiles(shape.expertDimensions, down.bits, down.groupSize)
    }
    /// Decode and native-MTP verification (up to 4 rows; wider DFlash2 verify blocks
    /// stay on MLX's batched SwitchGLU where cross-row expert reuse wins on JANG_4M/6M).
    private static let maximumRows: Int = {
        if let raw = RuntimeEnvironment.value("VMLX_QWEN4_EXP_FUSED_AFFINE_MOE_MAX_ROWS"),
            let value = Int(raw), value > 0
        {
            return value
        }
        return 4
    }()

    private static let ornith35SwitchGLUMinRows: Int = {
        if let raw = RuntimeEnvironment.value("VMLX_QWEN4_ORNITH35_SWITCHGLU_MIN_ROWS"),
            let value = Int(raw), value >= 2
        {
            return value
        }
        return 4
    }()

    private static let enabled: Bool = {
        let raw = RuntimeEnvironment.value("VMLX_QWEN4_EXP_FUSED_AFFINE_MOE") ?? "1"
        return raw != "0" && raw.lowercased() != "false"
    }()

    // METAL-ONLY: case 2. Metal kernel; the generic `SwitchGLU` path computes the same with
    // MLX ops, but `SwitchGLU.qwen4ExpReduced` (on unless `VMLX_QWEN4_EXP_FUSED_AFFINE_MOE=0`)
    // does not pick it for the shapes this kernel handles, so this path needs a Metal device.
    private static let pairKernel = MLXFast.metalKernel(
        name: "vmlx_qwen4_q4g64_pair_swiglu",
        inputNames: ["x", "gw", "gs", "gb", "uw", "us", "ub", "inds", "lim"],
        outputNames: ["act"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint sgid = tid / 32u;
            uint lane = thread_index_in_simdgroup;
            uint m = sgid % EXPERT_DIM;
            uint route_row = sgid / EXPERT_DIM;
            uint k = route_row % ROUTES;
            uint row = route_row / ROUTES;
            uint e = uint(inds[row * ROUTES + k]);
            size_t rowoff = size_t(e) * EXPERT_DIM + m;
            constexpr uint G_VALUES_PER_PACK = (G_BITS == 3 || G_BITS == 5) ? 8u : (G_BITS == 6 ? 4u : 32u / G_BITS);
            constexpr uint U_VALUES_PER_PACK = (U_BITS == 3 || U_BITS == 5) ? 8u : (U_BITS == 6 ? 4u : 32u / U_BITS);
            constexpr uint G_BYTES_PER_PACK = G_BITS == 5 ? 5u : ((G_BITS == 3 || G_BITS == 6) ? 3u : 4u);
            constexpr uint U_BYTES_PER_PACK = U_BITS == 5 ? 5u : ((U_BITS == 3 || U_BITS == 6) ? 3u : 4u);
            constexpr uint G_PACKS_INPUT = INPUT_DIM / G_VALUES_PER_PACK;
            constexpr uint U_PACKS_INPUT = INPUT_DIM / U_VALUES_PER_PACK;
            constexpr uint G_PACKS_PER_GROUP = G_GROUP_SIZE / G_VALUES_PER_PACK;
            constexpr uint U_PACKS_PER_GROUP = U_GROUP_SIZE / U_VALUES_PER_PACK;
            constexpr ulong G_CODE_MASK = (ulong(1) << G_BITS) - ulong(1);
            constexpr ulong U_CODE_MASK = (ulong(1) << U_BITS) - ulong(1);
            const device uint8_t* grow = reinterpret_cast<const device uint8_t*>(gw)
                + rowoff * G_PACKS_INPUT * G_BYTES_PER_PACK;
            const device uint8_t* urow = reinterpret_cast<const device uint8_t*>(uw)
                + rowoff * U_PACKS_INPUT * U_BYTES_PER_PACK;
            size_t gsoff = rowoff * (INPUT_DIM / G_GROUP_SIZE);
            size_t usoff = rowoff * (INPUT_DIM / U_GROUP_SIZE);
            float gacc = 0.0f;
            float uacc = 0.0f;
            for (uint pack_idx = lane; pack_idx < G_PACKS_INPUT; pack_idx += 32u) {
              uint grp = pack_idx / G_PACKS_PER_GROUP;
              float gsc = float(gs[gsoff + grp]);
              float gbi = float(gb[gsoff + grp]);
              const device uint8_t* gp = grow + pack_idx * G_BYTES_PER_PACK;
              ulong gwrd;
              if (G_BITS == 5) {
                gwrd = ulong(gp[0]) | (ulong(gp[1]) << 8u) | (ulong(gp[2]) << 16u)
                    | (ulong(gp[3]) << 24u) | (ulong(gp[4]) << 32u);
              } else if (G_BITS == 3 || G_BITS == 6) {
                gwrd = ulong(gp[0]) | (ulong(gp[1]) << 8u) | (ulong(gp[2]) << 16u);
              } else {
                gwrd = ulong(*reinterpret_cast<const device uint32_t*>(gp));
              }
              uint xbase = pack_idx * G_VALUES_PER_PACK;
              float qsg = 0.0f;
              float xs = 0.0f;
              if (G_BITS == 4 && sizeof(T) == 2) {
                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(x + row * INPUT_DIM + xbase);
                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(x + row * INPUT_DIM + xbase + 4u);
                const float f0 = float(x0.x), f1 = float(x0.y), f2 = float(x0.z), f3 = float(x0.w);
                const float f4 = float(x1.x), f5 = float(x1.y), f6 = float(x1.z), f7 = float(x1.w);
                xs = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
                const uint w32 = uint(gwrd);
                qsg = fma(f0, float(w32 & 15u), fma(f1, float((w32 >> 4u) & 15u),
                      fma(f2, float((w32 >> 8u) & 15u), fma(f3, float((w32 >> 12u) & 15u),
                      fma(f4, float((w32 >> 16u) & 15u), fma(f5, float((w32 >> 20u) & 15u),
                      fma(f6, float((w32 >> 24u) & 15u), f7 * float((w32 >> 28u) & 15u))))))));
              } else {
                for (uint j = 0; j < G_VALUES_PER_PACK; ++j) {
                  float xv = float(x[row * INPUT_DIM + xbase + j]);
                  xs += xv;
                  qsg += xv * float((gwrd >> (G_BITS * j)) & G_CODE_MASK);
                }
              }
              gacc += gsc * qsg + gbi * xs;
            }
            for (uint pack_idx = lane; pack_idx < U_PACKS_INPUT; pack_idx += 32u) {
              uint grp = pack_idx / U_PACKS_PER_GROUP;
              float usc = float(us[usoff + grp]);
              float ubi = float(ub[usoff + grp]);
              const device uint8_t* up = urow + pack_idx * U_BYTES_PER_PACK;
              ulong uwrd;
              if (U_BITS == 5) {
                uwrd = ulong(up[0]) | (ulong(up[1]) << 8u) | (ulong(up[2]) << 16u)
                    | (ulong(up[3]) << 24u) | (ulong(up[4]) << 32u);
              } else if (U_BITS == 3 || U_BITS == 6) {
                uwrd = ulong(up[0]) | (ulong(up[1]) << 8u) | (ulong(up[2]) << 16u);
              } else {
                uwrd = ulong(*reinterpret_cast<const device uint32_t*>(up));
              }
              uint xbase = pack_idx * U_VALUES_PER_PACK;
              float qsu = 0.0f;
              float xs = 0.0f;
              if (U_BITS == 4 && sizeof(T) == 2) {
                const vec<T, 4> x0 = *reinterpret_cast<const device vec<T, 4>*>(x + row * INPUT_DIM + xbase);
                const vec<T, 4> x1 = *reinterpret_cast<const device vec<T, 4>*>(x + row * INPUT_DIM + xbase + 4u);
                const float f0 = float(x0.x), f1 = float(x0.y), f2 = float(x0.z), f3 = float(x0.w);
                const float f4 = float(x1.x), f5 = float(x1.y), f6 = float(x1.z), f7 = float(x1.w);
                xs = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
                const uint w32 = uint(uwrd);
                qsu = fma(f0, float(w32 & 15u), fma(f1, float((w32 >> 4u) & 15u),
                      fma(f2, float((w32 >> 8u) & 15u), fma(f3, float((w32 >> 12u) & 15u),
                      fma(f4, float((w32 >> 16u) & 15u), fma(f5, float((w32 >> 20u) & 15u),
                      fma(f6, float((w32 >> 24u) & 15u), f7 * float((w32 >> 28u) & 15u))))))));
              } else {
                for (uint j = 0; j < U_VALUES_PER_PACK; ++j) {
                  float xv = float(x[row * INPUT_DIM + xbase + j]);
                  xs += xv;
                  qsu += xv * float((uwrd >> (U_BITS * j)) & U_CODE_MASK);
                }
              }
              uacc += usc * qsu + ubi * xs;
            }
            gacc = simd_sum(gacc);
            uacc = simd_sum(uacc);
            if (lane == 0u) {
              float g = float(T(gacc));
              float u = float(T(uacc));
              // GLM-5.3 ships `swiglu_limit` 10.0, and its clamp is NOT "clamp the activation":
              // it bounds the gate from ABOVE only, before the SiLU, and bounds the up projection
              // on BOTH sides — `silu(min(g, L)) * clip(u, -L, L)`. That is what the reference's
              // `_clamped_swiglu` does and what this model's own eager path does. An earlier
              // version of this kernel clamped `silu(g)` symmetrically and left `u` alone, which is
              // a different function; it went unnoticed because the parity oracle restated the
              // kernel's formula instead of the model's. CLAMP is a template constant, so the
              // branch disappears for models that set no limit.
              if (CLAMP) {
                float L = float(lim[0]);
                g = metal::min(g, L);
                u = metal::clamp(u, -L, L);
              }
              float activated = (g / (1.0f + metal::fast::exp(-g))) * u;
              act[(row * ROUTES + k) * EXPERT_DIM + m] = T(activated);
            }
            """,
        // Native MTP supplies lazy/sliced multi-row input, route, and score
        // views. The kernel indexes those arrays as flat row-major storage, so
        // accepting arbitrary strides silently reads the wrong tokens/routes.
        // MLX only materializes inputs that need it; dense single-row decode
        // remains the same allocation-free contract.
        ensureRowContiguous: true)

    // METAL-ONLY: case 2. Metal kernel; the generic `SwitchGLU` path computes the same with
    // MLX ops, but `SwitchGLU.qwen4ExpReduced` (on unless `VMLX_QWEN4_EXP_FUSED_AFFINE_MOE=0`)
    // does not pick it for the shapes this kernel handles, so this path needs a Metal device.
    private static let downKernel = MLXFast.metalKernel(
        name: "vmlx_qwen4_q4g64_weighted_down10",
        inputNames: ["act", "dw", "ds", "db", "inds", "scores"],
        outputNames: ["out"],
        source: """
            uint tid = thread_position_in_grid.x;
            uint sgid = tid / 32u;
            uint lane = thread_index_in_simdgroup;
            uint d = sgid % INPUT_DIM;
            uint row = sgid / INPUT_DIM;
            float weighted = 0.0f;
            for (uint k = 0; k < ROUTES; ++k) {
              uint e = uint(inds[row * ROUTES + k]);
              size_t rowoff = size_t(e) * INPUT_DIM + d;
              constexpr uint VALUES_PER_PACK = (BITS == 3 || BITS == 5) ? 8u : (BITS == 6 ? 4u : 32u / BITS);
              constexpr uint BYTES_PER_PACK = BITS == 5 ? 5u : ((BITS == 3 || BITS == 6) ? 3u : 4u);
              constexpr uint PACKS_HIDDEN = EXPERT_DIM / VALUES_PER_PACK;
              constexpr uint PACKS_PER_GROUP = GROUP_SIZE / VALUES_PER_PACK;
              constexpr ulong CODE_MASK = (ulong(1) << BITS) - ulong(1);
              const device uint8_t* dwrow = reinterpret_cast<const device uint8_t*>(dw)
                  + rowoff * PACKS_HIDDEN * BYTES_PER_PACK;
              size_t soff = rowoff * (EXPERT_DIM / GROUP_SIZE);
              float acc = 0.0f;
              for (uint pack_idx = lane; pack_idx < PACKS_HIDDEN; pack_idx += 32u) {
                uint grp = pack_idx / PACKS_PER_GROUP;
                float sc = float(ds[soff + grp]);
                float bi = float(db[soff + grp]);
                const device uint8_t* dp = dwrow + pack_idx * BYTES_PER_PACK;
                ulong wrd;
                if (BITS == 5) {
                  wrd = ulong(dp[0]) | (ulong(dp[1]) << 8u) | (ulong(dp[2]) << 16u)
                      | (ulong(dp[3]) << 24u) | (ulong(dp[4]) << 32u);
                } else if (BITS == 3 || BITS == 6) {
                  wrd = ulong(dp[0]) | (ulong(dp[1]) << 8u) | (ulong(dp[2]) << 16u);
                } else {
                  wrd = ulong(*reinterpret_cast<const device uint32_t*>(dp));
                }
                size_t abase = (size_t(row) * ROUTES + k) * EXPERT_DIM
                    + pack_idx * VALUES_PER_PACK;
                float qs = 0.0f;
                float xs = 0.0f;
                if (BITS == 4 && sizeof(T) == 2) {
                  const vec<T, 4> a0 = *reinterpret_cast<const device vec<T, 4>*>(act + abase);
                  const vec<T, 4> a1 = *reinterpret_cast<const device vec<T, 4>*>(act + abase + 4u);
                  const float f0 = float(a0.x), f1 = float(a0.y), f2 = float(a0.z), f3 = float(a0.w);
                  const float f4 = float(a1.x), f5 = float(a1.y), f6 = float(a1.z), f7 = float(a1.w);
                  xs = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
                  const uint w32 = uint(wrd);
                  qs = fma(f0, float(w32 & 15u), fma(f1, float((w32 >> 4u) & 15u),
                       fma(f2, float((w32 >> 8u) & 15u), fma(f3, float((w32 >> 12u) & 15u),
                       fma(f4, float((w32 >> 16u) & 15u), fma(f5, float((w32 >> 20u) & 15u),
                       fma(f6, float((w32 >> 24u) & 15u), f7 * float((w32 >> 28u) & 15u))))))));
                } else {
                  for (uint j = 0; j < VALUES_PER_PACK; ++j) {
                    float av = float(act[abase + j]);
                    xs += av;
                    qs += av * float((wrd >> (BITS * j)) & CODE_MASK);
                  }
                }
                acc += sc * qs + bi * xs;
              }
              acc = simd_sum(acc);
              weighted += float(scores[row * ROUTES + k]) * acc;
            }
            if (lane == 0u) out[row * INPUT_DIM + d] = T(weighted);
            """,
        // `act` is dense, but `indices` and `scores` may be strided views from
        // top-k selection during multi-token verification. This kernel also
        // indexes them as flat row-major storage.
        ensureRowContiguous: true)

    private static let reportLock = NSLock()
    nonisolated(unsafe) private static var reportedShapes = Set<String>()
    nonisolated(unsafe) private static var didReportConstructionRejection = false
    nonisolated(unsafe) private static var didReportInvocationRejection = false

    private static func reportConstructionRejection(
        gate: QuantizedSwitchLinear,
        up: QuantizedSwitchLinear,
        down: QuantizedSwitchLinear
    ) {
        reportLock.lock()
        defer { reportLock.unlock() }
        guard !didReportConstructionRejection else { return }
        didReportConstructionRejection = true
        RuntimeDiagnostics.write(
            Data(
                ("[Qwen4Exp] fused_affine_moe_decode=construction_rejected"
                    + " gate=\(gate.inputDims)x\(gate.outputDims):\(gate.bits)b:g\(gate.groupSize):\(gate.mode):\(gate.weight.dtype):\(gate.scales.dtype):\(String(describing: gate.biases?.dtype))"
                    + " up=\(up.inputDims)x\(up.outputDims):\(up.bits)b:g\(up.groupSize):\(up.mode):\(up.weight.dtype):\(up.scales.dtype):\(String(describing: up.biases?.dtype))"
                    + " down=\(down.inputDims)x\(down.outputDims):\(down.bits)b:g\(down.groupSize):\(down.mode):\(down.weight.dtype):\(down.scales.dtype):\(String(describing: down.biases?.dtype))\n")
                    .utf8))
    }

    private static func reportInvocationRejection(
        input: MLXArray, indices: MLXArray, scores: MLXArray
    ) {
        reportLock.lock()
        defer { reportLock.unlock() }
        guard !didReportInvocationRejection else { return }
        didReportInvocationRejection = true
        RuntimeDiagnostics.write(
            Data(
                ("[Qwen4Exp] fused_affine_moe_decode=invocation_rejected"
                    + " input=\(input.shape):\(input.dtype):size\(input.size)"
                    + " indices=\(indices.shape):\(indices.dtype):size\(indices.size)"
                    + " scores=\(scores.shape):\(scores.dtype):size\(scores.size)\n").utf8))
    }

    private static func reportActivation(shape: Shape, rows: Int) {
        reportLock.lock()
        defer { reportLock.unlock() }
        let label = "\(shape.inputDimensions)x\(shape.expertDimensions):topk\(shape.routes):rows\(rows)"
        guard reportedShapes.insert(label).inserted else { return }
        // Built piecewise on purpose, for the reason already recorded above the
        // `compiled_gdn_front=rejected` diagnostic in Qwen35.swift: as a single `+` chain with
        // interpolations wrapped in `Data(...).utf8`, this exceeds the type checker's budget and the
        // file does not compile on Swift 6.4 (swiftlang-6.4.0.33.1) — "unable to type-check this
        // expression in reasonable time". Identical output.
        var diag = "[Qwen4Exp] fused_affine_moe_decode=active rows=\(rows)"
        diag += " shape=\(shape.inputDimensions)x\(shape.expertDimensions) topk=\(shape.routes)"
        diag += " mixed_q2_q3_q4_q5_q6_g32_g64 input=bfloat16 output=bfloat16"
        diag += " affine_metadata=bf16_or_f16 router_scores=bf16_or_f32"
        diag += " accumulator=float32"
        diag += " weighted_down=true\n"
        RuntimeDiagnostics.write(Data(diag.utf8))
    }

    private static func supports(_ projection: QuantizedSwitchLinear) -> Bool {
        // JANG_4M stores affine metadata as BF16 while JANG_1L stores the
        // same affine scale and zero-point payloads as F16. The Metal kernels
        // convert either storage type to FP32 registers before accumulation
        // and still write BF16 activations/results. Excluding F16 here only
        // forced the 1L bundle onto the slower generic routed path.
        let metadataDType = projection.scales.dtype
        return supportedBits.contains(projection.bits)
            && supportedGroupSizes.contains(projection.groupSize)
            && projection.mode == .affine
            && projection.weight.dtype == .uint32
            && (metadataDType == .bfloat16 || metadataDType == .float16)
            && projection.biases?.dtype == metadataDType
    }

    /// - Parameter swigluLimit: upper bound on raw gate and symmetric bounds on raw up,
    ///   applied before SiLU and multiplication,
    ///   for models that set one (GLM-5.3's `swiglu_limit` is 10.0). `nil` means unclamped, which is
    ///   what Qwen4-Exp and Ornith use and leaves their generated kernel unchanged.
    public static func makeReducer(
        gate: QuantizedSwitchLinear,
        up: QuantizedSwitchLinear,
        down: QuantizedSwitchLinear,
        swigluLimit: Float? = nil
    ) -> Reducer? {
        // The projections give the two dimensions but not the route count, so it is looked up from
        // the qualified shape whose dimensions match. This was a two-way ternary defaulting to
        // Qwen4-Exp's 10 routes, which silently mislabels any third shape and then fails its own
        // allow-list check — the failure mode being a fast path that is never taken for a reason
        // that never appears anywhere.
        guard let matched = supportedShapes.first(where: {
            $0.inputDimensions == gate.inputDims && $0.expertDimensions == gate.outputDims
        }) else {
            reportConstructionRejection(gate: gate, up: up, down: down)
            return nil
        }
        let shape = matched
        // The 122B bundle has a different geometry from the older Ornith.
        // Admit only its measured affine layout; other quantization/storage
        // combinations retain the generic implementation until qualified.
        if shape == ornith122BShape,
            ![gate, up, down].allSatisfy({
                $0.bits == 4 && $0.groupSize == 64
                    && $0.scales.dtype == .bfloat16 && $0.biases?.dtype == .bfloat16
            })
        {
            return nil
        }
        guard enabled,
            supportedShapes.contains(shape),
            geometryIsRepresentable(shape, gate: gate, up: up, down: down),
            up.inputDims == shape.inputDimensions,
            up.outputDims == shape.expertDimensions,
            down.inputDims == shape.expertDimensions,
            down.outputDims == shape.inputDimensions,
            supports(gate), supports(up), supports(down),
            let gateBiases = gate.biases, let upBiases = up.biases,
            let downBiases = down.biases
        else {
            reportConstructionRejection(gate: gate, up: up, down: down)
            return nil
        }

        let gateWeight = gate.weight
        let gateScales = gate.scales
        let upWeight = up.weight
        let upScales = up.scales
        let downWeight = down.weight
        let downScales = down.scales
        let gateUpBits = gate.bits
        let upBits = up.bits
        let downBits = down.bits
        let gateGroupSize = gate.groupSize
        let upGroupSize = up.groupSize
        let downGroupSize = down.groupSize

        // Built once, not per token: a one-element scalar carrying the SwiGLU clamp. It is passed
        // even when unclamped (the kernel's CLAMP template constant decides whether it is read), so
        // the input list has one shape for every specialization.
        let limitArray = MLXArray([swigluLimit ?? 0]).asType(.float32)

        return { input, indices, scores in
            // The 4M bundle quantizes its router and produces BF16 scores.
            // The 1L bundle keeps the router dense F32, so precise softmax
            // produces F32 scores. The reduction already converts scores to
            // FP32 registers; both are native inputs and neither changes the
            // BF16 activation/result contract.
            let rows = input.size / shape.inputDimensions
            let leadingShape = Array(input.shape.dropLast())
            // Extra verifier rows must retain the single-row expert arithmetic: every row is its own
            // grid slice here, so the kernel IS the 1-row step per row. Ornith (Qwen3.5 MoE) native-MTP
            // verify enters the same scope; without it a 2-row verify fell back to the generic gather +
            // BF16 sum and differed from AR in the MoE output (Ornith 122B 4M, layer 9).
            // Keep ordinary prefill and other model geometries on their existing routes.
            let isSpeculativeDFlash2 =
                DFlash2TreeScope.current != nil || MultiRowDecodeAttention.speculativeScope
            let isBatchedDecode =
                input.ndim == 3 && input.dim(0) >= 2 && input.dim(1) == 1
            let rowLimit: Int
            if isSpeculativeDFlash2 || isBatchedDecode {
                rowLimit = max(16, maximumRows)
            } else if [qwen4ExpShape, ornith35Shape, ornith122BShape].contains(shape)
                && FlashVerificationScope.usesRowExactVerification(
                    inputShape: input.shape, site: "moe")
            {
                rowLimit = 8
            } else {
                rowLimit = maximumRows
            }
            guard input.dtype == .bfloat16,
                scores.dtype == .bfloat16 || scores.dtype == .float32,
                rows >= 1, rows <= rowLimit,
                input.size == rows * shape.inputDimensions,
                input.dim(-1) == shape.inputDimensions,
                indices.size == rows * shape.routes, indices.dim(-1) == shape.routes,
                scores.size == rows * shape.routes, scores.dim(-1) == shape.routes,
                Array(indices.shape.dropLast()) == leadingShape,
                Array(scores.shape.dropLast()) == leadingShape
            else {
                reportInvocationRejection(input: input, indices: indices, scores: scores)
                return nil
            }

            if (isSpeculativeDFlash2 || isBatchedDecode),
                shape == ornith35Shape,
                rows >= ornith35SwitchGLUMinRows,
                RuntimeEnvironment.value("VMLX_QWEN4_GROUPED_AFFINE_MOE") != "1",
                !FlashVerificationScope.usesRowExactVerification(inputShape: input.shape, site: "moe")
            {
                return nil
            }

            if (isSpeculativeDFlash2 || isBatchedDecode), rows >= 2,
                !FlashVerificationScope.usesRowExactVerification(inputShape: input.shape, site: "moe"),
                let grouped = Qwen4ExpGroupedAffineMoE.reduce(
                    input: input, indices: indices, scores: scores,
                    gateWeight: gateWeight, gateScales: gateScales, gateBiases: gateBiases,
                    gateBits: gateUpBits, gateGroupSize: gateGroupSize,
                    upWeight: upWeight, upScales: upScales, upBiases: upBiases,
                    upBits: upBits, upGroupSize: upGroupSize,
                    downWeight: downWeight, downScales: downScales, downBiases: downBiases,
                    downBits: downBits, downGroupSize: downGroupSize,
                    inputDim: shape.inputDimensions, expertDim: shape.expertDimensions,
                    routes: shape.routes, swigluLimit: swigluLimit, limitArray: limitArray,
                    minNAXRows: isBatchedDecode ? 8 : 12)
            {
                reportActivation(shape: shape, rows: rows)
                return grouped
            }

            let pairShape =
                Array(input.shape.dropLast())
                + [shape.routes, shape.expertDimensions]
            let pair = pairKernel(
                [
                    input,
                    gateWeight, gateScales, gateBiases,
                    upWeight, upScales, upBiases,
                    indices, limitArray,
                ],
                template: [
                    ("T", input.dtype),
                    ("CLAMP", swigluLimit != nil ? 1 : 0),
                    ("G_BITS", gateUpBits),
                    ("U_BITS", upBits),
                    ("G_GROUP_SIZE", gateGroupSize),
                    ("U_GROUP_SIZE", upGroupSize),
                    ("INPUT_DIM", shape.inputDimensions),
                    ("EXPERT_DIM", shape.expertDimensions),
                    ("ROUTES", shape.routes),
                ],
                grid: (32 * rows * shape.expertDimensions * shape.routes, 1, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [pairShape],
                outputDTypes: [input.dtype])[0]
            let output = downKernel(
                [
                    pair,
                    downWeight, downScales, downBiases,
                    indices, scores,
                ],
                template: [
                    ("T", input.dtype),
                    ("BITS", downBits),
                    ("GROUP_SIZE", downGroupSize),
                    ("INPUT_DIM", shape.inputDimensions),
                    ("EXPERT_DIM", shape.expertDimensions),
                    ("ROUTES", shape.routes),
                ],
                grid: (32 * rows * shape.inputDimensions, 1, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [input.shape],
                outputDTypes: [input.dtype])[0]

            reportActivation(shape: shape, rows: rows)
            return output
        }
    }
}
