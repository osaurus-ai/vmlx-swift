// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXFast
import MLXLMCommon
import MLXNN

// Amazon Ergo hybrid-attention MoE (`model_type: "ergo"`).
// Ported from vMLX Python `vmlx_engine/models/ergo/ergo.py` (commit 96f1e25).

public struct ErgoConfiguration: Codable, Sendable {
    public let modelType: String
    public let vocabSize: Int
    public let hiddenSize: Int
    public let numHiddenLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let intermediateSize: Int
    public let firstDenseIntermediateSize: Int
    public let sharedIntermediateSize: Int
    public let moeIntermediateSize: Int
    public let numExperts: Int
    public let numExpertsPerTok: Int
    public let numDenseBlocks: Int
    public let globalAttentionEveryNLayers: Int
    public let localAttentionWindow: Int
    public let rmsNormEps: Float
    public let ropeTheta: Float
    public let moeRoutedScalingFactor: Float
    public let moeExpertOutputRMSNorm: Bool
    public let maxPositionEmbeddings: Int
    public let tieWordEmbeddings: Bool
    public let eosTokenId: Int?

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case firstDenseIntermediateSize = "first_dense_intermediate_size"
        case sharedIntermediateSize = "shared_intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case numExperts = "num_experts"
        case numExpertsPerTok = "num_experts_per_tok"
        case numDenseBlocks = "num_dense_blocks"
        case globalAttentionEveryNLayers = "global_attention_every_n_layers"
        case localAttentionWindow = "local_attention_window"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case moeRoutedScalingFactor = "moe_routed_scaling_factor"
        case moeExpertOutputRMSNorm = "moe_expert_output_rms_norm"
        case maxPositionEmbeddings = "max_position_embeddings"
        case tieWordEmbeddings = "tie_word_embeddings"
        case eosTokenId = "eos_token_id"
    }

    public init(
        modelType: String = "ergo",
        vocabSize: Int = 262144,
        hiddenSize: Int = 8192,
        numHiddenLayers: Int = 64,
        numAttentionHeads: Int = 64,
        numKeyValueHeads: Int = 8,
        headDim: Int = 128,
        intermediateSize: Int = 4096,
        firstDenseIntermediateSize: Int = 32768,
        sharedIntermediateSize: Int = 8192,
        moeIntermediateSize: Int = 4096,
        numExperts: Int = 256,
        numExpertsPerTok: Int = 8,
        numDenseBlocks: Int = 1,
        globalAttentionEveryNLayers: Int = 4,
        localAttentionWindow: Int = 512,
        rmsNormEps: Float = 1e-12,
        ropeTheta: Float = 1_000_000.0,
        moeRoutedScalingFactor: Float = 2.8284271247461903,
        moeExpertOutputRMSNorm: Bool = true,
        maxPositionEmbeddings: Int = 1_048_576,
        tieWordEmbeddings: Bool = false,
        eosTokenId: Int? = 1
    ) {
        self.modelType = modelType
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.headDim = headDim
        self.intermediateSize = intermediateSize
        self.firstDenseIntermediateSize = firstDenseIntermediateSize
        self.sharedIntermediateSize = sharedIntermediateSize
        self.moeIntermediateSize = moeIntermediateSize
        self.numExperts = numExperts
        self.numExpertsPerTok = numExpertsPerTok
        self.numDenseBlocks = numDenseBlocks
        self.globalAttentionEveryNLayers = globalAttentionEveryNLayers
        self.localAttentionWindow = localAttentionWindow
        self.rmsNormEps = rmsNormEps
        self.ropeTheta = ropeTheta
        self.moeRoutedScalingFactor = moeRoutedScalingFactor
        self.moeExpertOutputRMSNorm = moeExpertOutputRMSNorm
        self.maxPositionEmbeddings = maxPositionEmbeddings
        self.tieWordEmbeddings = tieWordEmbeddings
        self.eosTokenId = eosTokenId
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "ergo"
        self.vocabSize = try c.decode(Int.self, forKey: .vocabSize)
        self.hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        self.numHiddenLayers = try c.decode(Int.self, forKey: .numHiddenLayers)
        self.numAttentionHeads = try c.decode(Int.self, forKey: .numAttentionHeads)
        self.numKeyValueHeads = try c.decode(Int.self, forKey: .numKeyValueHeads)
        self.headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? 128
        self.intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4096
        self.firstDenseIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .firstDenseIntermediateSize) ?? 32768
        self.sharedIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .sharedIntermediateSize) ?? 8192
        self.moeIntermediateSize = try c.decodeIfPresent(Int.self, forKey: .moeIntermediateSize) ?? 4096
        self.numExperts = try c.decodeIfPresent(Int.self, forKey: .numExperts) ?? 256
        self.numExpertsPerTok = try c.decodeIfPresent(Int.self, forKey: .numExpertsPerTok) ?? 8
        self.numDenseBlocks = try c.decodeIfPresent(Int.self, forKey: .numDenseBlocks) ?? 1
        self.globalAttentionEveryNLayers = try c.decodeIfPresent(Int.self, forKey: .globalAttentionEveryNLayers) ?? 4
        self.localAttentionWindow = try c.decodeIfPresent(Int.self, forKey: .localAttentionWindow) ?? 512
        self.rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-12
        self.ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 1_000_000.0
        self.moeRoutedScalingFactor = try c.decodeIfPresent(Float.self, forKey: .moeRoutedScalingFactor) ?? 2.8284271247461903
        self.moeExpertOutputRMSNorm = try c.decodeIfPresent(Bool.self, forKey: .moeExpertOutputRMSNorm) ?? true
        self.maxPositionEmbeddings = try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 1_048_576
        self.tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? false
        self.eosTokenId = try c.decodeIfPresent(Int.self, forKey: .eosTokenId)
    }

    public func isGlobalLayer(_ layerIdx: Int) -> Bool {
        globalAttentionEveryNLayers > 0 && ((layerIdx + 1) % globalAttentionEveryNLayers == 0)
    }
}

// MARK: - Core Building Blocks

private func ergoRelu2(_ x: MLXArray) -> MLXArray {
    let r = maximum(x, MLXArray(0, dtype: x.dtype))
    return r * r
}

final class ErgoRMSNorm: Module {
    let eps: Float
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(dimensions: Int, eps: Float = 1e-12) {
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let orig = x.dtype
        return MLXFast.rmsNorm(x.asType(.float32), weight: weight.asType(.float32), eps: eps).asType(orig)
    }
}

final class ErgoResidualGate: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    private var cachedGates: (bg: MLXArray, rg: MLXArray)?

    init(dimensions: Int) {
        self._weight.wrappedValue = MLXArray.zeros([dimensions], dtype: .float32)
        super.init()
    }

    func invalidateCache() { cachedGates = nil }

    private func gates() -> (bg: MLXArray, rg: MLXArray) {
        if let cachedGates { return cachedGates }
        let w = weight.asType(.float32)
        let bg = sigmoid(w)
        let rg = sqrt(MLXArray(Float(1.0)) + bg) * exp(MLXArray(Float(-0.5)) * logAddExp(MLXArray(Float(0.0)), w))
        MLX.eval(bg, rg)
        cachedGates = (bg, rg)
        return (bg, rg)
    }

    func callAsFunction(_ hiddenStates: MLXArray, residual: MLXArray) -> MLXArray {
        let (bg, rg) = gates()
        return bg * hiddenStates.asType(.float32) + rg * residual.asType(.float32)
    }
}

// MARK: - Attention

final class ErgoAttention: Module {
    let nHeads: Int
    let nKVHeads: Int
    let headDim: Int
    let scale: Float
    let isFull: Bool
    let ropeTheta: Float

    @ModuleInfo(key: "qkv_proj") var qkvProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: ErgoRMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: ErgoRMSNorm

    init(_ args: ErgoConfiguration, layerIdx: Int) {
        self.nHeads = args.numAttentionHeads
        self.nKVHeads = args.numKeyValueHeads
        self.headDim = args.headDim
        self.scale = pow(Float(args.headDim), -0.5)
        self.isFull = args.isGlobalLayer(layerIdx)
        self.ropeTheta = args.ropeTheta

        let qkvOut = (nHeads + 2 * nKVHeads) * headDim
        self._qkvProj.wrappedValue = Linear(args.hiddenSize, qkvOut, bias: false)
        self._oProj.wrappedValue = Linear(nHeads * headDim, args.hiddenSize, bias: false)
        self._qNorm.wrappedValue = ErgoRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        self._kNorm.wrappedValue = ErgoRMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        super.init()
    }

    func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        ropeTables: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        let B = x.dim(0)
        let L = x.dim(1)
        let offset = cache?.offset ?? 0
        let qkvRaw = qkvProj(x)

        var q: MLXArray
        var k: MLXArray
        var v: MLXArray

        if headDim == 128,
            !isFull,
            offset + L > 32768,
            let tables = ropeTables,
            let fused = ErgoFastDecode.fusedQKVNormRoPETables(
                qkv: qkvRaw, qw: qNorm.weight, kw: kNorm.weight,
                cosTable: tables.cos, sinTable: tables.sin,
                nHeads: nHeads, nKVHeads: nKVHeads, eps: qNorm.eps, outDType: x.dtype
            )
        {
            (q, k, v) = fused
        } else if headDim == 128,
            (isFull || offset + L <= 32768),
            let fused = ErgoFastDecode.fusedQKVNormRoPE(
                qkv: qkvRaw, qw: qNorm.weight, kw: kNorm.weight,
                nHeads: nHeads, nKVHeads: nKVHeads, eps: qNorm.eps,
                doRoPE: !isFull, ropeTheta: ropeTheta, offset: offset, outDType: x.dtype
            )
        {
            (q, k, v) = fused
        } else {
            let qkv = qkvRaw.reshaped([B, L, nHeads + 2 * nKVHeads, headDim])
            let parts = split(qkv, indices: [nHeads, nHeads + nKVHeads], axis: 2)
            q = qNorm(parts[0]).transposed(0, 2, 1, 3)
            k = kNorm(parts[1]).transposed(0, 2, 1, 3)
            v = parts[2].transposed(0, 2, 1, 3)
            if !isFull {
                q = MLXFast.RoPE(q.asType(.float32), dimensions: headDim, traditional: true, base: ropeTheta, scale: 1.0, offset: offset).asType(x.dtype)
                k = MLXFast.RoPE(k.asType(.float32), dimensions: headDim, traditional: true, base: ropeTheta, scale: 1.0, offset: offset).asType(x.dtype)
            }
        }

        if let cache {
            (k, v) = cache.update(keys: k, values: v)
        }

        let isCausalOrNone: Bool
        switch mask {
        case .none, .causal: isCausalOrNone = true
        default: isCausalOrNone = false
        }

        let out: MLXArray
        if isFull,
            let splitK = ErgoFastDecode.gqaSplitKSDPA(
                q: q, cache: cache, scale: scale, isCausalOrUnmasked: isCausalOrNone
            )
        {
            out = splitK
        } else {
            out = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: mask
            )
        }
        return oProj(out.transposed(0, 2, 1, 3).reshaped([B, L, -1]))
    }
}

// MARK: - MLP & MoE

final class ErgoDenseMLP: Module, UnaryLayer {
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(hiddenSize: Int, intermediateSize: Int) {
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        downProj(ergoRelu2(upProj(x)))
    }
}

final class ErgoTopkRouter: Module {
    let topK: Int
    let routedScalingFactor: Float

    @ModuleInfo(key: "linear") var linear: Linear
    @ParameterInfo(key: "e_score_correction_bias") var eScoreCorrectionBias: MLXArray

    init(_ args: ErgoConfiguration) {
        self.topK = args.numExpertsPerTok
        self.routedScalingFactor = args.moeRoutedScalingFactor
        self._linear.wrappedValue = Linear(args.hiddenSize, args.numExperts, bias: false)
        self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([args.numExperts], dtype: .float32)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> (indices: MLXArray, weights: MLXArray) {
        let xf = x.reshaped([-1, x.dim(-1)])
        let logits = matmul(xf.asType(.float32), linear.weight.asType(.float32).transposed())
        let scores = sigmoid(logits)
        let biased = scores + eScoreCorrectionBias.asType(.float32)
        let topkIndices = argPartition(-biased, kth: topK - 1, axis: -1)[0..., ..<topK]
        var topkWeights = takeAlong(scores, topkIndices, axis: -1)
        topkWeights = (topkWeights / (topkWeights.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20)))) * MLXArray(routedScalingFactor)
        return (topkIndices, topkWeights.asType(x.dtype).asType(.float32))
    }
}

/// Gate-less ReLU² SwitchMLP fallback for unquantized/small test models (replaced by JANGH/JANGT routed experts on real bundles).
final class ErgoSwitchMLP: Module, WeightedRoutedExpertLayer {
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    init(inputDims: Int, hiddenDims: Int, numExperts: Int) {
        self._upProj.wrappedValue = SwitchLinear(inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false)
        self._downProj.wrappedValue = SwitchLinear(inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: false)
        super.init()
    }

    public func callRouted(_ input: MLXArray, indices: MLXArray, scores: MLXArray) -> MLXArray {
        let xExp = expandedDimensions(input, axes: [-2, -3])
        let h = ergoRelu2(upProj(xExp, indices))
        let y = downProj(h, indices).squeezed(axis: -2)
        return (y * expandedDimensions(scores, axis: -1)).sum(axis: -2)
    }
}

final class ErgoMoE: Module, UnaryLayer {
    let useExpertOutputNorm: Bool

    @ModuleInfo(key: "gate") var gate: ErgoTopkRouter
    @ModuleInfo(key: "shared_experts") var sharedExperts: ErgoDenseMLP
    @ModuleInfo(key: "switch_mlp") var switchMLP: any WeightedRoutedExpertLayer
    @ModuleInfo(key: "expert_output_norm") var expertOutputNorm: ErgoRMSNorm?

    init(_ args: ErgoConfiguration) {
        self.useExpertOutputNorm = args.moeExpertOutputRMSNorm
        self._gate.wrappedValue = ErgoTopkRouter(args)
        self._sharedExperts.wrappedValue = ErgoDenseMLP(hiddenSize: args.hiddenSize, intermediateSize: args.sharedIntermediateSize)
        self._switchMLP.wrappedValue = ErgoSwitchMLP(
            inputDims: args.hiddenSize, hiddenDims: args.moeIntermediateSize, numExperts: args.numExperts
        )
        self._expertOutputNorm.wrappedValue = args.moeExpertOutputRMSNorm
            ? ErgoRMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
            : nil
        super.init()
    }

    func installRoutedExperts(_ routed: any WeightedRoutedExpertLayer) {
        self._switchMLP.wrappedValue = routed
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let origShape = x.shape
        let xf = x.reshaped([-1, origShape[origShape.count - 1]])
        let (indices, weights) = gate(xf)
        var routed = switchMLP.callRouted(xf, indices: indices, scores: weights)
        if let expertOutputNorm {
            routed = expertOutputNorm(routed)
        }
        let shared = sharedExperts(xf)
        return (routed + shared).reshaped(origShape)
    }
}

// MARK: - Decoder Layer & Model

final class ErgoDecoderLayer: Module {
    let layerIdx: Int

    @ModuleInfo(key: "self_attn") var selfAttn: ErgoAttention
    @ModuleInfo(key: "mlp") var mlp: any UnaryLayer
    @ModuleInfo(key: "input_layernorm") var inputLayernorm: ErgoRMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayernorm: ErgoRMSNorm
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFeedforwardLayernorm: ErgoRMSNorm
    @ModuleInfo(key: "post_feedforward_layernorm") var postFeedforwardLayernorm: ErgoRMSNorm
    @ModuleInfo(key: "attention_residual_gate") var attentionResidualGate: ErgoResidualGate
    @ModuleInfo(key: "feedforward_residual_gate") var feedforwardResidualGate: ErgoResidualGate

    init(_ args: ErgoConfiguration, layerIdx: Int) {
        self.layerIdx = layerIdx
        self._selfAttn.wrappedValue = ErgoAttention(args, layerIdx: layerIdx)
        if layerIdx < args.numDenseBlocks {
            self._mlp.wrappedValue = ErgoDenseMLP(hiddenSize: args.hiddenSize, intermediateSize: args.firstDenseIntermediateSize)
        } else {
            self._mlp.wrappedValue = ErgoMoE(args)
        }
        self._inputLayernorm.wrappedValue = ErgoRMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postAttentionLayernorm.wrappedValue = ErgoRMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._preFeedforwardLayernorm.wrappedValue = ErgoRMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._postFeedforwardLayernorm.wrappedValue = ErgoRMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        self._attentionResidualGate.wrappedValue = ErgoResidualGate(dimensions: args.hiddenSize)
        self._feedforwardResidualGate.wrappedValue = ErgoResidualGate(dimensions: args.hiddenSize)
        super.init()
    }

    func prepare() {
        attentionResidualGate.invalidateCache()
        feedforwardResidualGate.invalidateCache()
    }

    func callAsFunction(
        _ hiddenStates: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode,
        cache: KVCache?,
        ropeTables: (cos: MLXArray, sin: MLXArray)? = nil
    ) -> MLXArray {
        let branchDType: DType = {
            let dt = selfAttn.oProj.weight.dtype
            return (dt == .bfloat16 || dt == .float16 || dt == .float32) ? dt : .bfloat16
        }()
        var residual = hiddenStates
        var h = inputLayernorm(residual).asType(branchDType)
        h = selfAttn(h, mask: mask, cache: cache, ropeTables: ropeTables)
        h = postAttentionLayernorm(h.asType(.float32))
        residual = attentionResidualGate(h, residual: residual)

        h = preFeedforwardLayernorm(residual).asType(branchDType)
        h = mlp(h)
        h = postFeedforwardLayernorm(h.asType(.float32))
        return feedforwardResidualGate(h, residual: residual)
    }
}

final class ErgoModelInner: Module {
    let args: ErgoConfiguration
    let ropeInvFreqF64: [Double]

    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "layers") var layers: [ErgoDecoderLayer]
    @ModuleInfo(key: "norm") var norm: ErgoRMSNorm

    init(_ args: ErgoConfiguration) {
        self.args = args
        let hd = args.headDim
        let theta = Double(args.ropeTheta)
        self.ropeInvFreqF64 = stride(from: 0, to: hd, by: 2).map { i in
            1.0 / pow(theta, Double(i) / Double(hd))
        }
        self._embedTokens.wrappedValue = Embedding(embeddingCount: args.vocabSize, dimensions: args.hiddenSize)
        self._layers.wrappedValue = (0 ..< args.numHiddenLayers).map { ErgoDecoderLayer(args, layerIdx: $0) }
        self._norm.wrappedValue = ErgoRMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        super.init()
    }

    private func precomputeLongRoPETables(offset: Int, length: Int) -> (cos: MLXArray, sin: MLXArray) {
        let half = ropeInvFreqF64.count
        var cosBuf = [Float](repeating: 0, count: length * half)
        var sinBuf = [Float](repeating: 0, count: length * half)
        for l in 0 ..< length {
            let pos = Double(offset + l)
            let row = l * half
            for j in 0 ..< half {
                let f = pos * ropeInvFreqF64[j]
                cosBuf[row + j] = Float(cos(f))
                sinBuf[row + j] = Float(sin(f))
            }
        }
        return (MLXArray(cosBuf, [length, half]), MLXArray(sinBuf, [length, half]))
    }

    func forward(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        captureTaps: [Int]? = nil
    ) -> (hidden: MLXArray, taps: MLXArray?) {
        var h = embedTokens(inputs).asType(.float32)
        let caches: [KVCache?] = cache ?? Array(repeating: nil, count: layers.count)

        let fullIdx = layers.firstIndex(where: { $0.selfAttn.isFull })
        let swaIdx = layers.firstIndex(where: { !$0.selfAttn.isFull })
        let fullMask = fullIdx.map { createAttentionMask(h: h, cache: caches[$0]) } ?? .none
        let swaMask = swaIdx.map {
            createAttentionMask(h: h, cache: caches[$0], windowSize: args.localAttentionWindow)
        } ?? .none

        var swaRoPETables: (cos: MLXArray, sin: MLXArray)? = nil
        if let swaIdx, args.headDim == 128 {
            let swaOffset = caches[swaIdx]?.offset ?? 0
            let L = h.dim(1)
            if swaOffset + L > 32768 {
                swaRoPETables = precomputeLongRoPETables(offset: swaOffset, length: L)
            }
        }

        let tapSet = captureTaps.map(Set.init)
        var tapsByIdx: [Int: MLXArray] = [:]

        for (idx, layer) in layers.enumerated() {
            let m = layer.selfAttn.isFull ? fullMask : swaMask
            let rt = layer.selfAttn.isFull ? nil : swaRoPETables
            h = layer(h, mask: m, cache: caches[idx], ropeTables: rt)
            if let tapSet, tapSet.contains(idx) {
                tapsByIdx[idx] = h.asType(.bfloat16)
            }
        }

        let normed = norm(h)
        if let captureTaps {
            let stacked = concatenated(captureTaps.compactMap { tapsByIdx[$0] }, axis: -1)
            return (normed, stacked)
        }
        return (normed, nil)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forward(inputs, cache: cache, captureTaps: nil).hidden
    }
}

public final class ErgoModel: Module, LLMModel, KVCacheDimensionProvider {
    public let args: ErgoConfiguration
    public let vocabularySize: Int
    public let kvHeads: [Int]
    public var loraLayers: [Module] { model.layers }

    @ModuleInfo(key: "model") var model: ErgoModelInner
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    public var excludedTensorNames: Set<String> = []

    public init(_ args: ErgoConfiguration) {
        self.args = args
        self.vocabularySize = args.vocabSize
        self.kvHeads = Array(repeating: args.numKeyValueHeads, count: args.numHiddenLayers)
        self._model.wrappedValue = ErgoModelInner(args)
        self._lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabSize, bias: false)
        super.init()
    }

    public func projectLogits(_ hidden: MLXArray) -> MLXArray {
        let dt: DType = {
            let wdt = lmHead.weight.dtype
            return (wdt == .bfloat16 || wdt == .float16 || wdt == .float32) ? wdt : .bfloat16
        }()
        return lmHead(hidden.asType(dt))
    }

    public func forwardWithTaps(
        _ inputs: MLXArray,
        cache: [KVCache]?,
        captureTaps: [Int]?,
        tailOnly: Bool = false
    ) -> (logits: MLXArray, taps: MLXArray?) {
        let (hidden, taps) = model.forward(inputs, cache: cache, captureTaps: captureTaps)
        let toProject = (tailOnly && hidden.dim(1) > 1) ? hidden[0..., (hidden.dim(1) - 1)..., 0...] : hidden
        return (projectLogits(toProject), taps)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        projectLogits(model(inputs, cache: cache))
    }

    public func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        try withError { error -> PrepareResult in
            let stepSize = (windowSize == nil || windowSize == 512) ? 2048 : max(windowSize!, 1)
            var flatTokens = input.text.tokens.reshaped([-1])
            let totalTokens = flatTokens.size
            guard totalTokens > 0 else { return .tokens(input.text) }
            while flatTokens.size > stepSize {
                try Task.checkCancellation()
                let step = min(stepSize, flatTokens.size - 1)
                let chunkTokens = flatTokens[..<step][.newAxis, 0...]
                _ = model(chunkTokens, cache: cache)
                MLX.eval(cache)
                try error.check()
                flatTokens = flatTokens[step...]
                PrefillProgressReporter.reportCompletedUnits(totalTokens - flatTokens.size)
            }
            let finalTokens = flatTokens[.newAxis, 0...]
            let hidden = model(finalTokens, cache: cache)
            let lastHidden = hidden[0..., (hidden.dim(1) - 1)..., 0...]
            let logits = projectLogits(lastHidden)
            MLX.eval(logits)
            try error.check()
            PrefillProgressReporter.reportCompletedUnits(totalTokens)
            if totalTokens > 512 { Memory.clearCache() }
            return .logits(LMOutput(logits: logits))
        }
    }

    public func prepareDecode() {
        for layer in model.layers { layer.prepare() }
        Memory.clearCache()
    }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        (0 ..< args.numHiddenLayers).map { idx -> KVCache in
            if args.isGlobalLayer(idx) {
                return KVCacheSimple()
            }
            return RotatingKVCache(maxSize: args.localAttentionWindow)
        }
    }

    public func installRoutedExperts(_ byLayer: [Int: any WeightedRoutedExpertLayer]) {
        for (idx, layer) in byLayer {
            guard idx >= 0, idx < model.layers.count,
                let moe = model.layers[idx].mlp as? ErgoMoE
            else { continue }
            moe.installRoutedExperts(layer)
        }
    }

    public func excludeFromGenericSafetensorsLoad(key: String) -> Bool {
        excludedTensorNames.contains(key)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        // Already sanitized (`model.*` / `lm_head.*`) without FP8 scale keys -> pass through.
        let hasFP8Scales = weights.keys.contains(where: { $0.hasSuffix(".weight_scale_inv") })
        if !hasFP8Scales, weights.keys.first(where: { $0.hasPrefix("model.") || $0.hasPrefix("lm_head.") }) != nil {
            return weights
        }
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for (k, v) in weights {
            if k.hasSuffix(".weight_scale_inv") { continue }
            var val = v
            if let sInv = weights[k + "_scale_inv"] {
                // FP8 block-128 dequantization -> bfloat16
                let wF = fromFP8(v, dtype: .float32)
                let M = wF.dim(0), N = wF.dim(1)
                let bm = M / sInv.dim(0), bn = N / sInv.dim(1)
                val = (wF.reshaped([sInv.dim(0), bm, sInv.dim(1), bn])
                    * sInv.asType(.float32).reshaped([sInv.dim(0), 1, sInv.dim(1), 1]))
                    .reshaped([M, N]).asType(.bfloat16)
            }
            out[k] = val
        }
        return out
    }
}
