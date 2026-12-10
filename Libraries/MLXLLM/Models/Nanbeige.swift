// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// Nanbeige 4.2 / 4.3 is a looped Transformer: one physical stack of Llama-shaped
/// layers is executed repeatedly with independent KV state for every
/// (loop, layer) pair.
public struct NanbeigeConfiguration: Codable, Sendable {
    let hiddenSize: Int
    let hiddenLayers: Int
    let intermediateSize: Int
    let attentionHeads: Int
    let kvHeads: Int
    let headDimensions: Int
    let kvChannels: Int?
    let rmsNormEps: Float
    let vocabularySize: Int
    let maxPositionEmbeddings: Int?
    let ropeTheta: Float
    let tieWordEmbeddings: Bool
    let attentionBias: Bool
    let mlpBias: Bool

    let numLoops: Int
    let loopLossWeights: [Float]?
    let skipLoopFinalNorm: Bool

    let enableDoubleLoopSplit: Bool?
    let loopShareKV: Bool?
    let enableHyperConnection: Bool?
    let enableMHC: Bool?
    let enableDepthAttention: Bool?
    let qkLayerNorm: Bool?
    let embeddingNeighborCount: Int?

    let runtime: RuntimeContract?

    var totalLoops: Int {
        if let loopLossWeights, !loopLossWeights.isEmpty {
            return loopLossWeights.count + 1
        }
        return max(1, numLoops)
    }

    var cacheSlots: Int {
        hiddenLayers * totalLoops
    }

    struct RuntimeContract: Codable, Sendable {
        let architecture: String
        let cacheLayout: String
        let numLoops: Int
        let hiddenLayers: Int
        let cacheSlots: Int
        let cacheSlotFormula: String
        let loopFinalNorm: String
        let sharedLayerWeights: Bool
        let sharedPositionIDs: Bool
        let normConvention: String

        enum CodingKeys: String, CodingKey {
            case architecture
            case cacheLayout = "cache_layout"
            case numLoops = "num_loops"
            case hiddenLayers = "num_hidden_layers"
            case cacheSlots = "cache_slots"
            case cacheSlotFormula = "cache_slot_formula"
            case loopFinalNorm = "loop_final_norm"
            case sharedLayerWeights = "shared_layer_weights_across_loops"
            case sharedPositionIDs = "position_ids_shared_across_loops"
            case normConvention = "norm_convention"
        }
    }

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case hiddenLayers = "num_hidden_layers"
        case intermediateSize = "intermediate_size"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDimensions = "head_dim"
        case kvChannels = "kv_channels"
        case rmsNormEps = "rms_norm_eps"
        case vocabularySize = "vocab_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case ropeTheta = "rope_theta"
        case tieWordEmbeddings = "tie_word_embeddings"
        case attentionBias = "attention_bias"
        case mlpBias = "mlp_bias"
        case numLoops = "num_loops"
        case loopLossWeights = "loop_loss_weights"
        case skipLoopFinalNorm = "skip_loop_final_norm"
        case enableDoubleLoopSplit = "enable_double_loop_split"
        case loopShareKV = "loop_share_kv"
        case enableHyperConnection = "enable_hyper_connection"
        case enableMHC = "enable_mhc"
        case enableDepthAttention = "enable_depth_attention"
        case qkLayerNorm = "qk_layernorm"
        case embeddingNeighborCount = "emb_neighbor_num"
        case runtime = "jang_runtime"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        hiddenSize = try container.decode(Int.self, forKey: .hiddenSize)
        hiddenLayers = try container.decode(Int.self, forKey: .hiddenLayers)
        intermediateSize = try container.decode(Int.self, forKey: .intermediateSize)
        attentionHeads = try container.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try container.decodeIfPresent(Int.self, forKey: .kvHeads) ?? attentionHeads
        let explicitHeadDimensions = try container.decodeIfPresent(
            Int.self, forKey: .headDimensions)
        kvChannels = try container.decodeIfPresent(Int.self, forKey: .kvChannels)
        if let headDimensions = explicitHeadDimensions ?? kvChannels {
            self.headDimensions = headDimensions
        } else {
            throw DecodingError.keyNotFound(
                CodingKeys.headDimensions,
                DecodingError.Context(
                    codingPath: container.codingPath,
                    debugDescription:
                        "Nanbeige requires head_dim or kv_channels; hidden_size / heads is invalid"))
        }
        rmsNormEps = try container.decode(Float.self, forKey: .rmsNormEps)
        vocabularySize = try container.decode(Int.self, forKey: .vocabularySize)
        maxPositionEmbeddings = try container.decodeIfPresent(
            Int.self, forKey: .maxPositionEmbeddings)
        ropeTheta = try container.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10_000
        tieWordEmbeddings =
            try container.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
        attentionBias = try container.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        mlpBias = try container.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false

        numLoops = try container.decodeIfPresent(Int.self, forKey: .numLoops) ?? 1
        loopLossWeights = try container.decodeIfPresent([Float].self, forKey: .loopLossWeights)
        skipLoopFinalNorm =
            try container.decodeIfPresent(Bool.self, forKey: .skipLoopFinalNorm) ?? false

        enableDoubleLoopSplit = try container.decodeIfPresent(
            Bool.self, forKey: .enableDoubleLoopSplit)
        loopShareKV = try container.decodeIfPresent(Bool.self, forKey: .loopShareKV)
        enableHyperConnection = try container.decodeIfPresent(
            Bool.self, forKey: .enableHyperConnection)
        enableMHC = try container.decodeIfPresent(Bool.self, forKey: .enableMHC)
        enableDepthAttention = try container.decodeIfPresent(
            Bool.self, forKey: .enableDepthAttention)
        qkLayerNorm = try container.decodeIfPresent(Bool.self, forKey: .qkLayerNorm)
        embeddingNeighborCount = try container.decodeIfPresent(
            Int.self, forKey: .embeddingNeighborCount)
        runtime = try container.decodeIfPresent(RuntimeContract.self, forKey: .runtime)

        try validate(container: container)
    }

    private func validate(
        container: KeyedDecodingContainer<CodingKeys>
    ) throws {
        func reject(_ condition: Bool, _ key: CodingKeys, _ description: String) throws {
            if condition {
                throw DecodingError.dataCorruptedError(
                    forKey: key, in: container, debugDescription: description)
            }
        }

        try reject(
            enableDoubleLoopSplit == true, .enableDoubleLoopSplit,
            "Nanbeige double-loop split is not implemented")
        try reject(
            loopShareKV == true, .loopShareKV,
            "Nanbeige shared-KV loops are not compatible with independent loop slots")
        try reject(
            enableHyperConnection == true, .enableHyperConnection,
            "Nanbeige hyper-connections are not implemented")
        try reject(enableMHC == true, .enableMHC, "Nanbeige mHC is not implemented")
        try reject(
            enableDepthAttention == true, .enableDepthAttention,
            "Nanbeige depth attention is not implemented")
        try reject(qkLayerNorm == true, .qkLayerNorm, "Nanbeige QK layer norm is not implemented")
        try reject(
            (embeddingNeighborCount ?? 0) != 0, .embeddingNeighborCount,
            "Nanbeige n-gram neighbor embeddings are not implemented")
        try reject(numLoops < 1, .numLoops, "Nanbeige num_loops must be positive")

        if let runtime {
            try reject(
                runtime.architecture != "looped_transformer", .runtime,
                "Nanbeige jang_runtime architecture must be looped_transformer")
            try reject(
                runtime.cacheLayout != "looped_kv_v1", .runtime,
                "Nanbeige jang_runtime cache_layout must be looped_kv_v1")
            try reject(
                runtime.numLoops != totalLoops, .runtime,
                "Nanbeige jang_runtime num_loops does not match the effective loop count")
            try reject(
                runtime.hiddenLayers != hiddenLayers, .runtime,
                "Nanbeige jang_runtime num_hidden_layers does not match config")
            try reject(
                runtime.cacheSlots != cacheSlots, .runtime,
                "Nanbeige jang_runtime cache_slots must equal layers * loops")
            try reject(
                runtime.cacheSlotFormula != "layer_idx + loop_idx * num_hidden_layers", .runtime,
                "Nanbeige jang_runtime cache_slot_formula is unsupported")
            try reject(
                runtime.loopFinalNorm
                    != (skipLoopFinalNorm ? "after_all_loops" : "every_loop"),
                .runtime,
                "Nanbeige jang_runtime loop_final_norm does not match skip_loop_final_norm")
            try reject(
                !runtime.sharedLayerWeights, .runtime,
                "Nanbeige requires shared layer weights across loops")
            try reject(
                !runtime.sharedPositionIDs, .runtime,
                "Nanbeige requires shared positions across loops")
            try reject(
                runtime.normConvention != "llama_rmsnorm_no_plus_one", .runtime,
                "Nanbeige requires plain Llama RMSNorm weights")
        }
    }

    var llamaConfiguration: LlamaConfiguration {
        LlamaConfiguration(
            hiddenSize: hiddenSize,
            hiddenLayers: hiddenLayers,
            intermediateSize: intermediateSize,
            attentionHeads: attentionHeads,
            headDimensions: headDimensions,
            rmsNormEps: rmsNormEps,
            vocabularySize: vocabularySize,
            kvHeads: kvHeads,
            maxPositionEmbeddings: maxPositionEmbeddings,
            ropeTheta: ropeTheta,
            ropeTraditional: false,
            tieWordEmbeddings: tieWordEmbeddings,
            attentionBias: attentionBias,
            mlpBias: mlpBias)
    }
}

public final class NanbeigeModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    let layers: [LlamaTransformerBlock]
    let norm: RMSNorm
    let totalLoops: Int
    let skipLoopFinalNorm: Bool

    init(_ configuration: NanbeigeConfiguration) {
        precondition(configuration.vocabularySize > 0)
        let llama = configuration.llamaConfiguration
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: configuration.vocabularySize,
            dimensions: configuration.hiddenSize)
        layers = (0 ..< configuration.hiddenLayers).map { _ in
            LlamaTransformerBlock(llama)
        }
        norm = RMSNorm(
            dimensions: configuration.hiddenSize,
            eps: configuration.rmsNormEps)
        totalLoops = configuration.totalLoops
        skipLoopFinalNorm = configuration.skipLoopFinalNorm
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        forwardWithLoopReference(inputs, cache: cache, referencePass: nil).finalHidden
    }

    func forwardWithLoopReference(
        _ inputs: MLXArray,
        cache: [KVCache]? = nil,
        referencePass: Int?
    ) -> (finalHidden: MLXArray, referenceHidden: MLXArray?) {
        var hidden = embedTokens(inputs)
        let expectedCacheSlots = layers.count * totalLoops
        precondition(
            cache == nil || cache?.count == expectedCacheSlots,
            "nanbeige: expected \(expectedCacheSlots) cache slots, got \(cache?.count ?? 0)")

        // Every loop processes the same token positions. Compute the mask once,
        // before any loop advances its independent cache.
        let mask = createAttentionMask(h: hidden, cache: cache?.first)
        let clampedRefPass: Int? =
            if let referencePass, totalLoops > 1 {
                min(max(0, referencePass), totalLoops - 2)
            } else {
                nil
            }
        var refHidden: MLXArray? = nil

        for loopIndex in 0 ..< totalLoops {
            for (layerIndex, layer) in layers.enumerated() {
                let cacheIndex = layerIndex + loopIndex * layers.count
                hidden = Self.runLayer(layer, hidden, mask: mask, cache: cache?[cacheIndex])
            }
            if !skipLoopFinalNorm {
                hidden = norm(hidden)
            }
            if let clampedRefPass, loopIndex == clampedRefPass {
                refHidden = hidden
            }
        }
        if skipLoopFinalNorm {
            hidden = norm(hidden)
            if let captured = refHidden {
                refHidden = norm(captured)
            }
        }
        return (hidden, refHidden)
    }

    private static func runLayer(
        _ layer: LlamaTransformerBlock,
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray {
        let attnIn = layer.inputLayerNorm(x)
        let attnOut: MLXArray
        if let fused = NanbeigeFusedQMV.attention(
            attnIn, attention: layer.attention, mask: mask, cache: cache)
        {
            attnOut = fused
        } else {
            attnOut = layer.attention(attnIn, mask: mask, cache: cache)
        }
        let h = x + attnOut

        let mlpIn = layer.postAttentionLayerNorm(h)
        let mlpOut: MLXArray
        if let fused = NanbeigeFusedQMV.mlp(mlpIn, mlp: layer.mlp) {
            mlpOut = fused
        } else {
            mlpOut = layer.mlp(mlpIn)
        }
        return h + mlpOut
    }
}

/// Zero-weight-copy Metal 3 fused decode kernels (`M = 1...4`) for Nanbeige's
/// affine `group_size = 32 / 64 / 128`, `bits = 6 / 8` BF16/FP16 layers.
///
/// Nanbeige 4.3 executes 22 physical layers × 2 loops = 44 layer passes per
/// decode token, where `q_proj`/`k_proj`/`v_proj` share identical 8-bit g32
/// affine geometry and `gate_proj`/`up_proj` share identical 6-bit or 8-bit g32
/// affine geometry. Fusing QKV (3 launches → 1) and Gate+Up+SwiGLU (4 ops → 1
/// launch, zero `[B, L, 10752]` intermediate buffers) eliminates 220+ Metal
/// launches per token across every Apple Silicon GPU (M1–M5, no NAX required)
/// with zero extra weight memory. Disable with `VMLX_NANBEIGE_FUSED_QMV=0`.
enum NanbeigeFusedQMV {
    private static let enabled: Bool =
        ProcessInfo.processInfo.environment["VMLX_NANBEIGE_FUSED_QMV"] != "0"

    private static let sharedHeader = """
        template <typename T, int BITS>
        inline float nb_load_vec(const device T* x, thread float* xt) {
          float sum = 0.0f;
          if constexpr (BITS == 6) {
            for (int i = 0; i < 8; i += 4) {
              float x0 = float(x[i]);
              float x1 = float(x[i + 1]);
              float x2 = float(x[i + 2]);
              float x3 = float(x[i + 3]);
              sum += x0 + x1 + x2 + x3;
              xt[i] = x0;
              xt[i + 1] = x1 / 64.0f;
              xt[i + 2] = x2 / 16.0f;
              xt[i + 3] = x3 / 4.0f;
            }
          } else {
            for (int i = 0; i < 8; ++i) {
              float v = float(x[i]);
              sum += v;
              xt[i] = v;
            }
          }
          return sum;
        }

        template <int BITS>
        inline float nb_qdot(
            const device uchar* w,
            const thread float* xt,
            float scale,
            float bias,
            float sum) {
          float accum = 0.0f;
          if constexpr (BITS == 6) {
            for (int i = 0; i < 2; ++i) {
              const thread float* xp = xt + 4 * i;
              const device uchar* wp = w + 3 * i;
              accum += (wp[0] & 0x3f) * xp[0];
              accum += (wp[0] & 0xc0) * xp[1];
              accum += (wp[1] & 0x0f) * (xp[1] * 256.0f);
              accum += (wp[1] & 0xf0) * xp[2];
              accum += (wp[2] & 0x03) * (xp[2] * 256.0f);
              accum += (wp[2] & 0xfc) * xp[3];
            }
          } else {
            const device uchar4* w4 = (const device uchar4*)w;
            uchar4 a = w4[0];
            uchar4 b = w4[1];
            accum += xt[0] * float(a.x) + xt[1] * float(a.y) + xt[2] * float(a.z) + xt[3] * float(a.w);
            accum += xt[4] * float(b.x) + xt[5] * float(b.y) + xt[6] * float(b.z) + xt[7] * float(b.w);
          }
          return scale * accum + sum * bias;
        }
        """

    private static let fusedQKVKernel = MLXFast.metalKernel(
        name: "nanbeige_fused_qkv_qmv",
        inputNames: ["x", "wq", "sq", "bq", "wk", "sk", "bk", "wv", "sv", "bv"],
        outputNames: ["q", "k", "v"],
        source: """
            constexpr int bytes_per_pack = (BITS == 8) ? 4 : 3;
            constexpr int block_bytes = 256 * bytes_per_pack / 4;
            constexpr int scale_step = GROUP_SIZE / 8;
            constexpr int groups_per_block = 256 / GROUP_SIZE;
            const long packed_row_bytes = long(K) * bytes_per_pack / 4;
            const long groups = long(K) / GROUP_SIZE;

            const uint row = threadgroup_position_in_grid.x;
            const uint n_global = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
            const uint simd_lid = thread_index_in_simdgroup;

            const device uchar* w_base;
            const device T* s_base;
            const device T* b_base;
            device T* y_out;
            long n_local;

            if (n_global < uint(NQ)) {
              n_local = long(n_global);
              w_base = (const device uchar*)wq;
              s_base = sq;
              b_base = bq;
              y_out = q + long(row) * NQ + n_local;
            } else if (n_global < uint(NQ + NK)) {
              n_local = long(n_global) - NQ;
              w_base = (const device uchar*)wk;
              s_base = sk;
              b_base = bk;
              y_out = k + long(row) * NK + n_local;
            } else {
              n_local = long(n_global) - NQ - NK;
              w_base = (const device uchar*)wv;
              s_base = sv;
              b_base = bv;
              y_out = v + long(row) * NV + n_local;
            }

            const device uchar* ws = w_base + n_local * packed_row_bytes + long(simd_lid) * (2 * bytes_per_pack);
            const device T* ss = s_base + n_local * groups + long(simd_lid / scale_step);
            const device T* bs = b_base + n_local * groups + long(simd_lid / scale_step);
            const device T* xs = x + long(row) * K + long(simd_lid) * 8;

            float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float xt[8];

            for (int kk = 0; kk < K; kk += 256) {
              float sum = nb_load_vec<T, BITS>(xs, xt);
              for (int r = 0; r < 4; ++r) {
                result[r] += nb_qdot<BITS>(
                    ws + long(r) * packed_row_bytes,
                    xt,
                    float(ss[long(r) * groups]),
                    float(bs[long(r) * groups]),
                    sum);
              }
              ws += block_bytes;
              ss += groups_per_block;
              bs += groups_per_block;
              xs += 256;
            }

            for (int r = 0; r < 4; ++r) {
              float val = simd_sum(result[r]);
              if (simd_lid == 0) {
                y_out[r] = static_cast<T>(val);
              }
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)

    private static let fusedGateUpSwiGLUKernel = MLXFast.metalKernel(
        name: "nanbeige_fused_gate_up_swiglu_qmv",
        inputNames: ["x", "wg", "sg", "bg", "wu", "su", "bu"],
        outputNames: ["out"],
        source: """
            constexpr int bytes_per_pack = (BITS == 8) ? 4 : 3;
            constexpr int block_bytes = 256 * bytes_per_pack / 4;
            constexpr int scale_step = GROUP_SIZE / 8;
            constexpr int groups_per_block = 256 / GROUP_SIZE;
            const long packed_row_bytes = long(K) * bytes_per_pack / 4;
            const long groups = long(K) / GROUP_SIZE;

            const uint row = threadgroup_position_in_grid.x;
            const long n0 = long(threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup * 2);
            const uint simd_lid = thread_index_in_simdgroup;

            const long w_off = n0 * packed_row_bytes + long(simd_lid) * (2 * bytes_per_pack);
            const long s_off = n0 * groups + long(simd_lid / scale_step);
            const device uchar* wsg = (const device uchar*)wg + w_off;
            const device T* ssg = sg + s_off;
            const device T* bsg = bg + s_off;
            const device uchar* wsu = (const device uchar*)wu + w_off;
            const device T* ssu = su + s_off;
            const device T* bsu = bu + s_off;
            const device T* xs = x + long(row) * K + long(simd_lid) * 8;
            device T* ys = out + long(row) * N + n0;

            float g_res[2] = {0.0f, 0.0f};
            float u_res[2] = {0.0f, 0.0f};
            float xt[8];

            for (int kk = 0; kk < K; kk += 256) {
              float sum = nb_load_vec<T, BITS>(xs, xt);
              for (int r = 0; r < 2; ++r) {
                const long rw = long(r) * packed_row_bytes;
                const long rs = long(r) * groups;
                g_res[r] += nb_qdot<BITS>(wsg + rw, xt, float(ssg[rs]), float(bsg[rs]), sum);
                u_res[r] += nb_qdot<BITS>(wsu + rw, xt, float(ssu[rs]), float(bsu[rs]), sum);
              }
              wsg += block_bytes;
              ssg += groups_per_block;
              bsg += groups_per_block;
              wsu += block_bytes;
              ssu += groups_per_block;
              bsu += groups_per_block;
              xs += 256;
            }

            for (int r = 0; r < 2; ++r) {
              float g = simd_sum(g_res[r]);
              float u = simd_sum(u_res[r]);
              if (simd_lid == 0) {
                float sg_val = g / (1.0f + metal::exp(-g));
                ys[r] = static_cast<T>(sg_val * u);
              }
            }
            """,
        header: sharedHeader,
        ensureRowContiguous: true)

    private static func isSupportedAffine(_ linear: Linear, dtype: DType) -> QuantizedLinear? {
        guard type(of: linear) == QuantizedLinear.self,
            let q = linear as? QuantizedLinear,
            q.mode == .affine,
            q.bias == nil,
            (q.bits == 6 || q.bits == 8),
            (q.groupSize == 32 || q.groupSize == 64 || q.groupSize == 128),
            q.weight.dtype == .uint32,
            q.weight.ndim == 2,
            q.scales.dtype == dtype,
            let biases = q.biases,
            biases.dtype == dtype,
            q.weight.dim(0) % 8 == 0
        else { return nil }
        return q
    }

    static func attention(
        _ x: MLXArray,
        attention: LlamaAttention,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?
    ) -> MLXArray? {
        guard enabled,
            x.ndim == 3,
            (x.dtype == .bfloat16 || x.dtype == .float16)
        else { return nil }
        let B = x.dim(0)
        let L = x.dim(1)
        let rows = B * L
        let K = x.dim(2)
        guard (1 ... 4).contains(rows), K > 0, K % 256 == 0 else { return nil }
        guard
            let wq = isSupportedAffine(attention.wq, dtype: x.dtype),
            let wk = isSupportedAffine(attention.wk, dtype: x.dtype),
            let wv = isSupportedAffine(attention.wv, dtype: x.dtype),
            wq.bits == wk.bits, wq.bits == wv.bits,
            wq.groupSize == wk.groupSize, wq.groupSize == wv.groupSize,
            let bq = wq.biases, let bk = wk.biases, let bv = wv.biases
        else { return nil }

        let nq = wq.weight.dim(0)
        let nk = wk.weight.dim(0)
        let nv = wv.weight.dim(0)
        guard (wq.weight.dim(1) * 32) / wq.bits == K,
            (wk.weight.dim(1) * 32) / wk.bits == K,
            (wv.weight.dim(1) * 32) / wv.bits == K
        else { return nil }

        let totalBlocks = (nq + nk + nv) / 8
        let outs = fusedQKVKernel(
            [x, wq.weight, wq.scales, bq, wk.weight, wk.scales, bk, wv.weight, wv.scales, bv],
            template: [
                ("T", x.dtype), ("BITS", wq.bits), ("GROUP_SIZE", wq.groupSize),
                ("K", K), ("NQ", nq), ("NK", nk), ("NV", nv),
            ],
            grid: (rows * 32, totalBlocks * 2, 1),
            threadGroup: (32, 2, 1),
            outputShapes: [[B, L, nq], [B, L, nk], [B, L, nv]],
            outputDTypes: [x.dtype, x.dtype, x.dtype])

        let headDim = attention.args.resolvedHeadDimensions
        var queries = outs[0].reshaped(B, L, -1, headDim).transposed(0, 2, 1, 3)
        var keys = outs[1].reshaped(B, L, -1, headDim).transposed(0, 2, 1, 3)
        let values = outs[2].reshaped(B, L, -1, headDim).transposed(0, 2, 1, 3)

        queries = applyRotaryPosition(attention.rope, to: queries, cache: cache)
        keys = applyRotaryPosition(attention.rope, to: keys, cache: cache)

        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: attention.scale,
            mask: mask
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, L, -1)

        return attention.wo(output)
    }

    static func mlp(_ x: MLXArray, mlp: LlamaMLP) -> MLXArray? {
        guard enabled,
            x.ndim == 3,
            (x.dtype == .bfloat16 || x.dtype == .float16)
        else { return nil }
        let B = x.dim(0)
        let L = x.dim(1)
        let rows = B * L
        let K = x.dim(2)
        guard (1 ... 4).contains(rows), K > 0, K % 256 == 0 else { return nil }
        guard
            let wg = isSupportedAffine(mlp.gate, dtype: x.dtype),
            let wu = isSupportedAffine(mlp.up, dtype: x.dtype),
            wg.bits == wu.bits,
            wg.groupSize == wu.groupSize,
            let bg = wg.biases, let bu = wu.biases
        else { return nil }

        let n = wg.weight.dim(0)
        guard wu.weight.dim(0) == n,
            (wg.weight.dim(1) * 32) / wg.bits == K,
            (wu.weight.dim(1) * 32) / wu.bits == K
        else { return nil }

        let activated = fusedGateUpSwiGLUKernel(
            [x, wg.weight, wg.scales, bg, wu.weight, wu.scales, bu],
            template: [
                ("T", x.dtype), ("BITS", wg.bits), ("GROUP_SIZE", wg.groupSize),
                ("K", K), ("N", n),
            ],
            grid: (rows * 32, (n / 4) * 2, 1),
            threadGroup: (32, 2, 1),
            outputShapes: [[B, L, n]],
            outputDTypes: [x.dtype])[0]

        return mlp.down(activated)
    }
}

public final class NanbeigeModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public let model: NanbeigeModelInner
    let configuration: NanbeigeConfiguration
    public var loopCDConfiguration: LoopCDConfiguration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ configuration: NanbeigeConfiguration) {
        let vocabularySize = configuration.vocabularySize
        let hiddenSize = configuration.hiddenSize
        let cacheSlots = configuration.cacheSlots
        let runtimeCacheSlots = configuration.runtime?.cacheSlots
        let tiedWordEmbeddings = configuration.tieWordEmbeddings

        self.configuration = configuration
        self.vocabularySize = vocabularySize
        self.loopCDConfiguration = LoopContrastiveDecoding.nanbeigeConfiguration()
        kvHeads = Array(
            repeating: configuration.kvHeads,
            count: cacheSlots)
        model = NanbeigeModelInner(configuration)
        if !tiedWordEmbeddings {
            _lmHead.wrappedValue = Linear(
                hiddenSize,
                vocabularySize,
                bias: false)
        }
        precondition(
            runtimeCacheSlots == nil || runtimeCacheSlots == kvHeads.count,
            "nanbeige: bundle cache_slots does not match runtime cache topology")
    }

    private func project(_ hidden: MLXArray) -> MLXArray {
        if let lmHead {
            return lmHead(hidden)
        }
        return model.embedTokens.asLinear(hidden)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let cfg = loopCDConfiguration
        guard cfg.mode.isEnabled, model.totalLoops > 1 else {
            return project(model(inputs, cache: cache))
        }
        let (finalHidden, refHidden) = model.forwardWithLoopReference(
            inputs, cache: cache, referencePass: cfg.referencePass)
        guard let refHidden else {
            return project(finalHidden)
        }
        switch cfg.mode {
        case .off:
            return project(finalHidden)
        case .hidden(let strength):
            let guided = LoopContrastiveDecoding.blendHidden(
                final: finalHidden, reference: refHidden, strength: strength)
            return project(guided)
        case .fixedLogits(let strength):
            // Zero-coda linear head: identical to hidden blend for unbiased linear lm_head,
            // computed via batched single-weight-read lm_head for exact verification.
            let t = finalHidden.dim(1)
            if t <= 16 {
                let paired = MLX.concatenated([finalHidden, refHidden], axis: 1)
                let logits = project(paired)
                return LoopContrastiveDecoding.blendFixedLogits(
                    finalLogits: logits[0..., ..<t, 0...],
                    referenceLogits: logits[0..., t..., 0...],
                    strength: strength)
            }
            let guided = LoopContrastiveDecoding.blendHidden(
                final: finalHidden, reference: refHidden, strength: strength)
            return project(guided)
        case .adaptiveLogits(let maxStrength):
            // Batch [finalHidden, refHidden] along sequence axis so lm_head weights are read ONCE.
            // On large prefill chunks (T > 16), apply adaptive guidance to the final token only
            // so prefill does not double vocab-projection memory or FLOPs.
            let t = finalHidden.dim(1)
            if t <= 16 {
                let paired = MLX.concatenated([finalHidden, refHidden], axis: 1)
                let logits = project(paired)
                return LoopContrastiveDecoding.blendAdaptiveLogits(
                    finalLogits: logits[0..., ..<t, 0...],
                    referenceLogits: logits[0..., t..., 0...],
                    maxStrength: maxStrength)
            }
            let prefixLogits = project(finalHidden[0..., ..<(t - 1), 0...])
            let lastPair = MLX.concatenated(
                [finalHidden[0..., (t - 1)..., 0...], refHidden[0..., (t - 1)..., 0...]],
                axis: 1)
            let lastLogits = project(lastPair)
            let guidedLast = LoopContrastiveDecoding.blendAdaptiveLogits(
                finalLogits: lastLogits[0..., ..<1, 0...],
                referenceLogits: lastLogits[0..., 1..., 0...],
                maxStrength: maxStrength)
            return MLX.concatenated([prefixLogits, guidedLast], axis: 1)
        }
    }

    public var cacheComputationIdentity: String? {
        if model.totalLoops > 1, let tag = loopCDConfiguration.cacheIdentityTag {
            return "nanbeige.\(tag)"
        }
        return nil
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        weights.filter { !$0.key.contains("self_attn.rotary_emb.inv_freq") }
    }

    public func messageGenerator(tokenizer: any Tokenizer) -> any MessageGenerator {
        do {
            _ = try tokenizer.applyChatTemplate(messages: [
                ["role": "system", "content": "test"]
            ])
            return DefaultMessageGenerator()
        } catch {
            return NoSystemMessageGenerator()
        }
    }
}

extension NanbeigeModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
