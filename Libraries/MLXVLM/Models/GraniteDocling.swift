// Granite Docling v2 (model_type "granite_docling"): IBM's page-to-DocLang model.
//
// Port of mlx-vlm 0.8.2 `mlx_vlm/models/granite_docling`, read against transformers'
// `models/granite_docling` (IBM's reference implementation). One deliberate difference from
// mlx-vlm: the vision MLP applies the activation the checkpoint names (`hidden_act`,
// gelu_pytorch_tanh: the tanh approximation, in float32 as PyTorch computes it), where mlx-vlm
// 0.8.2 uses the erf form.
//
// The model reads each tile's connector path from the prompt: a run of `coarseTokensPerTile`
// image tokens is a coarse tile, a run of four times as many a fine one. A prompt built by
// any processor therefore needs no side channel. With `automaticFineRoute`, the density
// router of the 500M checkpoint picks the path of each page of a coarse prompt, and `prepare`
// reports the expanded prompt in `LMOutput.effectivePromptTokens`.

import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum GraniteDoclingError: LocalizedError, Equatable {
    case invalidPrompt(String)
    case invalidImage(String)
    case unsupported(String)

    public var errorDescription: String? {
        switch self {
        case .invalidPrompt(let message): "Granite Docling prompt: \(message)"
        case .invalidImage(let message): "Granite Docling image: \(message)"
        case .unsupported(let message): "Granite Docling: \(message)"
        }
    }
}

// MARK: - Configuration

public struct GraniteDoclingConfiguration: Codable, Sendable {

    public struct TextConfiguration: Codable, Sendable {
        public var modelType: String
        public var hiddenSize: Int
        public var intermediateSize: Int
        public var numHiddenLayers: Int
        public var numAttentionHeads: Int
        public var numKeyValueHeads: Int
        public var rmsNormEps: Float
        public var vocabSize: Int
        public var maxPositionEmbeddings: Int
        public var attentionBias: Bool
        public var mlpBias: Bool
        public var embeddingMultiplier: Float
        public var logitsScaling: Float
        public var residualMultiplier: Float
        public var attentionMultiplier: Float
        public var ropeTheta: Float
        public var ropeScaling: [String: StringOrNumber]?
        public var tieWordEmbeddings: Bool
        public var numMtpLayers: Int

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numKeyValueHeads = "num_key_value_heads"
            case rmsNormEps = "rms_norm_eps"
            case vocabSize = "vocab_size"
            case maxPositionEmbeddings = "max_position_embeddings"
            case attentionBias = "attention_bias"
            case mlpBias = "mlp_bias"
            case embeddingMultiplier = "embedding_multiplier"
            case logitsScaling = "logits_scaling"
            case residualMultiplier = "residual_multiplier"
            case attentionMultiplier = "attention_multiplier"
            case ropeTheta = "rope_theta"
            case ropeScaling = "rope_scaling"
            case tieWordEmbeddings = "tie_word_embeddings"
            case numMtpLayers = "num_mtp_layers"
            case ropeParameters = "rope_parameters"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "granite_docling_text"
            hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1024
            intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 2048
            numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 28
            numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
            numKeyValueHeads =
                try c.decodeIfPresent(Int.self, forKey: .numKeyValueHeads) ?? numAttentionHeads
            rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
            vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 133_800
            maxPositionEmbeddings =
                try c.decodeIfPresent(Int.self, forKey: .maxPositionEmbeddings) ?? 32768
            attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
            mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
            embeddingMultiplier =
                try c.decodeIfPresent(Float.self, forKey: .embeddingMultiplier) ?? 12
            logitsScaling = try c.decodeIfPresent(Float.self, forKey: .logitsScaling) ?? 4
            residualMultiplier =
                try c.decodeIfPresent(Float.self, forKey: .residualMultiplier) ?? 0.263
            attentionMultiplier =
                try c.decodeIfPresent(Float.self, forKey: .attentionMultiplier) ?? 0.015625
            ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10000
            ropeScaling = try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
            tieWordEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tieWordEmbeddings) ?? true
            numMtpLayers = try c.decodeIfPresent(Int.self, forKey: .numMtpLayers) ?? 0
            // Transformers 5 keeps the RoPE base and any scaling in rope_parameters.
            if let parameters = try c.decodeIfPresent(
                [String: StringOrNumber].self, forKey: .ropeParameters)
            {
                if let theta = parameters["rope_theta"]?.asFloat() { ropeTheta = theta }
                if case .string(let type)? = parameters["rope_type"], type != "default" {
                    ropeScaling = parameters
                }
            }
        }

        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(modelType, forKey: .modelType)
            try c.encode(hiddenSize, forKey: .hiddenSize)
            try c.encode(intermediateSize, forKey: .intermediateSize)
            try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
            try c.encode(numAttentionHeads, forKey: .numAttentionHeads)
            try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
            try c.encode(rmsNormEps, forKey: .rmsNormEps)
            try c.encode(vocabSize, forKey: .vocabSize)
            try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
            try c.encode(attentionBias, forKey: .attentionBias)
            try c.encode(mlpBias, forKey: .mlpBias)
            try c.encode(embeddingMultiplier, forKey: .embeddingMultiplier)
            try c.encode(logitsScaling, forKey: .logitsScaling)
            try c.encode(residualMultiplier, forKey: .residualMultiplier)
            try c.encode(attentionMultiplier, forKey: .attentionMultiplier)
            try c.encode(ropeTheta, forKey: .ropeTheta)
            try c.encodeIfPresent(ropeScaling, forKey: .ropeScaling)
            try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
            try c.encode(numMtpLayers, forKey: .numMtpLayers)
        }
    }

    public struct VisionConfiguration: Codable, Sendable {
        public var modelType: String
        public var hiddenSize: Int
        public var intermediateSize: Int
        public var numHiddenLayers: Int
        public var numAttentionHeads: Int
        public var numChannels: Int
        /// Tile size in pixels.
        public var imageSize: Int
        public var patchSize: Int
        public var layerNormEps: Float
        /// The text hidden size that the connector projects to.
        public var outHiddenSize: Int
        /// Pixel-shuffle factor of the coarse connector path; the fine path uses half of it.
        public var scaleFactor: Int
        /// Encoder layers (0-based) whose outputs become DeepStack features.
        public var deepstackVisualIndexes: [Int]
        public var useFineRoute: Bool
        public var hiddenAct: String

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case numHiddenLayers = "num_hidden_layers"
            case numAttentionHeads = "num_attention_heads"
            case numChannels = "num_channels"
            case imageSize = "image_size"
            case patchSize = "patch_size"
            case layerNormEps = "layer_norm_eps"
            case outHiddenSize = "out_hidden_size"
            case scaleFactor = "scale_factor"
            case deepstackVisualIndexes = "deepstack_visual_indexes"
            case useFineRoute = "use_fine_route"
            case hiddenAct = "hidden_act"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "granite_docling_vision"
            hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 768
            intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 3072
            numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 12
            numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 12
            numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
            imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 512
            patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 16
            layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
            outHiddenSize = try c.decodeIfPresent(Int.self, forKey: .outHiddenSize) ?? 1024
            scaleFactor = try c.decodeIfPresent(Int.self, forKey: .scaleFactor) ?? 4
            deepstackVisualIndexes =
                try c.decodeIfPresent([Int].self, forKey: .deepstackVisualIndexes) ?? [3, 7, 10]
            useFineRoute = try c.decodeIfPresent(Bool.self, forKey: .useFineRoute) ?? true
            hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "gelu_pytorch_tanh"
        }
    }

    public var textConfig: TextConfiguration
    public var visionConfig: VisionConfiguration
    public var modelType: String
    public var imageTokenId: Int
    /// The density router of the 500M checkpoint; nil when the checkpoint has none.
    public var densityRouterHiddenSize: Int?
    /// Router probability from which a page takes the fine path.
    public var densityRouterThreshold: Float
    public var eosTokenIds: [Int]?

    enum CodingKeys: String, CodingKey {
        case textConfig = "text_config"
        case visionConfig = "vision_config"
        case modelType = "model_type"
        case imageTokenId = "image_token_id"
        case densityRouterHiddenSize = "density_router_hidden_size"
        case densityRouterThreshold = "density_router_threshold"
        case eosTokenIds = "eos_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        textConfig = try c.decode(TextConfiguration.self, forKey: .textConfig)
        visionConfig = try c.decode(VisionConfiguration.self, forKey: .visionConfig)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "granite_docling"
        imageTokenId = try c.decodeIfPresent(Int.self, forKey: .imageTokenId) ?? 100_337
        densityRouterHiddenSize = try c.decodeIfPresent(Int.self, forKey: .densityRouterHiddenSize)
        densityRouterThreshold =
            try c.decodeIfPresent(Float.self, forKey: .densityRouterThreshold) ?? 0.4
        if let one = try? c.decodeIfPresent(Int.self, forKey: .eosTokenIds) {
            eosTokenIds = [one]
        } else {
            eosTokenIds = try c.decodeIfPresent([Int].self, forKey: .eosTokenIds)
        }
        guard visionConfig.outHiddenSize == textConfig.hiddenSize else {
            throw DecodingError.dataCorruptedError(
                forKey: .visionConfig, in: c,
                debugDescription:
                    "vision_config.out_hidden_size (\(visionConfig.outHiddenSize)) must equal "
                    + "text_config.hidden_size (\(textConfig.hiddenSize))")
        }
        if densityRouterHiddenSize != nil, !visionConfig.useFineRoute {
            throw DecodingError.dataCorruptedError(
                forKey: .densityRouterHiddenSize, in: c,
                debugDescription: "the density router selects the fine path; it needs use_fine_route")
        }
    }

    /// Image tokens of a tile on the coarse path.
    public var coarseTokensPerTile: Int {
        let side = (visionConfig.imageSize / visionConfig.patchSize) / visionConfig.scaleFactor
        return side * side
    }

    /// Image tokens of a tile on the fine path (half the pixel-shuffle factor).
    public var fineTokensPerTile: Int { 4 * coarseTokensPerTile }
}

// MARK: - Vision

enum GraniteDoclingVision {

    final class Embeddings: Module {
        @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
        @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            _patchEmbedding.wrappedValue = Conv2d(
                inputChannels: config.numChannels, outputChannels: config.hiddenSize,
                kernelSize: .init(config.patchSize), stride: .init(config.patchSize))
            let side = config.imageSize / config.patchSize
            _positionEmbedding.wrappedValue = Embedding(
                embeddingCount: side * side, dimensions: config.hiddenSize)
        }

        /// tiles: (tiles, height, width, channels).
        func callAsFunction(_ tiles: MLXArray) -> MLXArray {
            let patches = patchEmbedding(tiles)
            let embeddings = patches.reshaped(patches.dim(0), -1, patches.dim(-1))
            return embeddings + positionEmbedding.weight[..<embeddings.dim(1)]
        }
    }

    final class Attention: Module {
        let heads: Int
        let scale: Float
        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "out_proj") var outProj: Linear

        init(_ dims: Int, heads: Int) {
            self.heads = heads
            scale = pow(Float(dims / heads), -0.5)
            _qProj.wrappedValue = Linear(dims, dims, bias: true)
            _kProj.wrappedValue = Linear(dims, dims, bias: true)
            _vProj.wrappedValue = Linear(dims, dims, bias: true)
            _outProj.wrappedValue = Linear(dims, dims, bias: true)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let (b, l) = (x.dim(0), x.dim(1))
            let q = qProj(x).reshaped(b, l, heads, -1).transposed(0, 2, 1, 3)
            let k = kProj(x).reshaped(b, l, heads, -1).transposed(0, 2, 1, 3)
            let v = vProj(x).reshaped(b, l, heads, -1).transposed(0, 2, 1, 3)
            let out = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: .none)
            return outProj(out.transposed(0, 2, 1, 3).reshaped(b, l, -1))
        }
    }

    final class MLP: Module {
        let activation: String
        @ModuleInfo var fc1: Linear
        @ModuleInfo var fc2: Linear

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            activation = config.hiddenAct
            _fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
            _fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let projected = fc1(x)
            let activated: MLXArray
            switch activation {
            case "gelu_pytorch_tanh":
                // PyTorch's tanh GELU computes half-precision input in float32 and rounds once, as
                // safeGeluApproximateFloat32 does (the activation of Idefics3's vision MLP too).
                activated = safeGeluApproximateFloat32(projected)
            default:
                activated = gelu(projected)
            }
            return fc2(activated)
        }
    }

    final class EncoderLayer: Module {
        @ModuleInfo(key: "self_attn") var attention: Attention
        @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
        @ModuleInfo var mlp: MLP
        @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            _attention.wrappedValue = Attention(config.hiddenSize, heads: config.numAttentionHeads)
            _layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
            _mlp.wrappedValue = MLP(config)
            _layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let h = x + attention(layerNorm1(x))
            return h + mlp(layerNorm2(h))
        }
    }

    final class Encoder: Module {
        @ModuleInfo var layers: [EncoderLayer]

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in EncoderLayer(config) }
        }
    }

    /// Fixed 2D sine-cosine embedding of a `grid` x `grid` token grid, rows in row-major order,
    /// each row laid out as [sin_w | cos_w | sin_h | cos_h], the layout of the checkpoints.
    /// Computed in Double, as both references do, then rounded to Float.
    static func sincosPositionTable(embedDim: Int, grid: Int) -> [Float] {
        precondition(embedDim % 4 == 0, "embedDim must be divisible by 4")
        let quarter = embedDim / 4
        let omega = (0 ..< quarter).map { 1.0 / pow(10000.0, Double($0) / Double(quarter)) }
        var table = [Float](repeating: 0, count: grid * grid * embedDim)
        for row in 0 ..< grid {
            for col in 0 ..< grid {
                let base = (row * grid + col) * embedDim
                for i in 0 ..< quarter {
                    let w = Double(col) * omega[i]
                    let h = Double(row) * omega[i]
                    table[base + i] = Float(sin(w))
                    table[base + quarter + i] = Float(cos(w))
                    table[base + 2 * quarter + i] = Float(sin(h))
                    table[base + 3 * quarter + i] = Float(cos(h))
                }
            }
        }
        return table
    }

    /// (batch, seq, dim) -> (batch, seq / s^2, dim * s^2) over a square token grid.
    static func pixelShuffle(_ x: MLXArray, scale s: Int) -> MLXArray {
        let (b, seq, d) = (x.dim(0), x.dim(1), x.dim(2))
        let side = Int(Double(seq).squareRoot().rounded())
        var y = x.reshaped(b, side, side / s, d * s)
        y = y.transposed(0, 2, 1, 3)
        y = y.reshaped(b, side / s, side / s, d * s * s)
        y = y.transposed(0, 2, 1, 3)
        return y.reshaped(b, seq / (s * s), d * s * s)
    }

    final class DeepStackMerger: Module {
        @ModuleInfo(key: "layer_norm") var layerNorm: LayerNorm
        @ModuleInfo(key: "linear_1") var linear1: Linear
        @ModuleInfo(key: "linear_2") var linear2: Linear

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration, scale: Int) {
            let merged = config.hiddenSize * scale * scale
            _layerNorm.wrappedValue = LayerNorm(dimensions: merged)
            _linear1.wrappedValue = Linear(merged, config.outHiddenSize)
            _linear2.wrappedValue = Linear(config.outHiddenSize, config.outHiddenSize)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            linear2(gelu(linear1(layerNorm(x))))
        }
    }

    /// Pixel shuffle, projection, fixed 2D positions and the DeepStack mergers of one path.
    final class ConnectorPath: Module {
        let scale: Int
        let grid: Int
        let embedDim: Int
        let positionTable: [Float]
        @ModuleInfo var projection: Linear
        @ModuleInfo(key: "deepstack_mergers") var deepstackMergers: [DeepStackMerger]

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration, scale: Int) {
            self.scale = scale
            grid = (config.imageSize / config.patchSize) / scale
            embedDim = config.outHiddenSize
            positionTable = GraniteDoclingVision.sincosPositionTable(embedDim: embedDim, grid: grid)
            _projection.wrappedValue = Linear(
                config.hiddenSize * scale * scale, config.outHiddenSize, bias: false)
            _deepstackMergers.wrappedValue = config.deepstackVisualIndexes.map { _ in
                DeepStackMerger(config, scale: scale)
            }
        }

        func callAsFunction(_ hidden: MLXArray, taps: [MLXArray]) -> (MLXArray, [MLXArray]) {
            var x = projection(GraniteDoclingVision.pixelShuffle(hidden, scale: scale))
            let positions = MLXArray(positionTable, [grid * grid, embedDim]).asType(x.dtype)
            x = x + positions
            let deepstack = zip(deepstackMergers, taps).map { merger, tap in
                merger(GraniteDoclingVision.pixelShuffle(tap, scale: scale)).reshaped(-1, embedDim)
            }
            return (x, deepstack)
        }
    }

    /// Turns per-tile vision features into image tokens. The coarse path uses `scale_factor`;
    /// the optional fine path half of it, for four times as many tokens per tile. The layer
    /// norms and the output projection are shared.
    final class Connector: Module {
        @ModuleInfo(key: "ln_in") var lnIn: LayerNorm
        @ModuleInfo var coarse: ConnectorPath
        @ModuleInfo var fine: ConnectorPath?
        @ModuleInfo(key: "ln_mid") var lnMid: LayerNorm
        @ModuleInfo(key: "mlp_fc2") var mlpFc2: Linear
        @ModuleInfo(key: "ln_out") var lnOut: LayerNorm

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            _lnIn.wrappedValue = LayerNorm(dimensions: config.hiddenSize)
            _coarse.wrappedValue = ConnectorPath(config, scale: config.scaleFactor)
            _fine.wrappedValue =
                config.useFineRoute ? ConnectorPath(config, scale: config.scaleFactor / 2) : nil
            _lnMid.wrappedValue = LayerNorm(dimensions: config.outHiddenSize)
            _mlpFc2.wrappedValue = Linear(config.outHiddenSize, config.outHiddenSize, bias: false)
            _lnOut.wrappedValue = LayerNorm(dimensions: config.outHiddenSize)
        }

        /// (image tokens, D) and one (image tokens, D) DeepStack feature per tap.
        func callAsFunction(_ hidden: MLXArray, taps: [MLXArray], fine useFine: Bool) throws
            -> (MLXArray, [MLXArray])
        {
            guard let path = useFine ? fine : coarse else {
                throw GraniteDoclingError.unsupported("this checkpoint has no fine connector path")
            }
            var (x, deepstack) = path(lnIn(hidden), taps: taps)
            x = lnOut(mlpFc2(gelu(lnMid(x))))
            return (x.reshaped(-1, x.dim(-1)), deepstack)
        }
    }

    final class VisionModel: Module {
        let config: GraniteDoclingConfiguration.VisionConfiguration
        @ModuleInfo var embeddings: Embeddings
        @ModuleInfo var encoder: Encoder
        @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm
        @ModuleInfo var connector: Connector

        init(_ config: GraniteDoclingConfiguration.VisionConfiguration) {
            self.config = config
            _embeddings.wrappedValue = Embeddings(config)
            _encoder.wrappedValue = Encoder(config)
            _postLayerNorm.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize, eps: config.layerNormEps)
            _connector.wrappedValue = Connector(config)
        }

        /// Encoder output (after the final layer norm) and the DeepStack taps, before the connector.
        func encode(_ tiles: MLXArray) -> (MLXArray, [MLXArray]) {
            var x = embeddings(tiles.asType(embeddings.patchEmbedding.weight.dtype))
            let tapped = Set(config.deepstackVisualIndexes)
            var taps = [MLXArray]()
            for (index, layer) in encoder.layers.enumerated() {
                x = layer(x)
                if tapped.contains(index) { taps.append(x) }
            }
            return (postLayerNorm(x), taps)
        }
    }

    /// Predicts from the vision features of a page's tiles whether the page needs the fine path.
    final class DensityRouter: Module {
        @ModuleInfo var att: Linear
        @ModuleInfo var norm: LayerNorm
        @ModuleInfo var fc1: Linear
        @ModuleInfo var fc2: Linear

        init(visionHiddenSize: Int, hiddenSize: Int) {
            _att.wrappedValue = Linear(visionHiddenSize, 1)
            _norm.wrappedValue = LayerNorm(dimensions: visionHiddenSize)
            _fc1.wrappedValue = Linear(visionHiddenSize, hiddenSize)
            _fc2.wrappedValue = Linear(hiddenSize, 1)
        }

        /// One logit per page: attention-pool the patches of every tile, average a page's tiles.
        func callAsFunction(_ hidden: MLXArray, tilesPerPage: [Int]) -> MLXArray {
            let weights = softmax(att(hidden), axis: 1)
            let tiles = (hidden * weights).sum(axis: 1)
            var start = 0
            var pages = [MLXArray]()
            for count in tilesPerPage {
                pages.append(tiles[start ..< start + count].mean(axis: 0))
                start += count
            }
            return fc2(gelu(fc1(norm(stacked(pages))))).squeezed(axis: -1)
        }
    }
}

// MARK: - Language

enum GraniteDoclingLanguage {
    typealias Configuration = GraniteDoclingConfiguration.TextConfiguration

    /// An affine-quantized weight with group biases, as `RowExactAffineQMV` takes it.
    struct AffineWeight {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray
        let groupSize: Int
        let bits: Int

        init?(weight: MLXArray, scales: MLXArray, biases: MLXArray?, groupSize: Int, bits: Int,
              mode: QuantizationMode)
        {
            guard mode == .affine, let biases else { return nil }
            (self.weight, self.scales, self.biases) = (weight, scales, biases)
            (self.groupSize, self.bits) = (groupSize, bits)
        }

        init?(_ linear: Linear) {
            guard let q = linear as? QuantizedLinear, q.bias == nil else { return nil }
            self.init(
                weight: q.weight, scales: q.scales, biases: q.biases, groupSize: q.groupSize, bits: q.bits,
                mode: q.mode)
        }
    }

    /// Native MTP's output law: inside its verify forward (`FlashVerificationScope`, 2...8 rows) every row must
    /// reproduce, bit for bit, the one-token decode step at its position. A multi-row call lets MLX choose other
    /// kernels (gemm or qmm instead of gemv or qmv), with another reduction order, so each row is computed with
    /// the call a decode step makes. On the GPU, affine-quantized weights stream once for all rows through
    /// `RowExactAffineQMV`, and a dense `[N, K]` weight (`dense`, the operand of `x @ denseᵀ`) through
    /// `RowExactDenseGEMV`, each admitted per shape only when it equals those per-row calls bit for bit; anything
    /// else makes the per-row calls. Outside the verify scope this is `call(x)`.
    static func rowExact(
        _ x: MLXArray, site: String, affine: AffineWeight? = nil, dense: MLXArray? = nil,
        _ call: (MLXArray) -> MLXArray
    ) -> MLXArray {
        guard x.ndim == 3, FlashVerificationScope.usesRowExactVerification(inputShape: x.shape, site: site)
        else { return call(x) }
        let rows = x.dim(1)
        let flat = x.reshaped(rows, x.dim(2))
        func perRow(_ input: MLXArray) -> MLXArray {
            concatenated(
                (0 ..< rows).map { call(input[$0 ..< ($0 + 1)].reshaped(1, 1, -1)).reshaped(1, -1) },
                axis: 0)
        }
        // MLX launches a custom Metal kernel only on the GPU (elsewhere, Linux included, the launch is a fatal
        // error); there the per-row calls are the route.
        // METAL-ONLY: case 1. Guards the row-exact Metal kernels; other devices keep the per-row calls.
        let onGPU = Device.defaultDevice().deviceType == .gpu
        if onGPU, let affine,
            let y = RowExactAffineQMV.project(
                flat, weight: affine.weight, scales: affine.scales, biases: affine.biases,
                groupSize: affine.groupSize, bits: affine.bits, reference: perRow)
        {
            return y.reshaped(1, rows, -1)
        }
        if onGPU, let dense, let y = RowExactDenseGEMV.project(flat, weight: dense, reference: perRow) {
            return y.reshaped(1, rows, -1)
        }
        return perRow(flat).reshaped(1, rows, -1)
    }

    static func project(_ linear: Linear, _ x: MLXArray, site: String) -> MLXArray {
        // Only a plain, bias-free Linear is `x @ weightᵀ` (a QuantizedLinear or an adapter subclass is not).
        let dense = type(of: linear) == Linear.self && linear.bias == nil ? linear.weight : nil
        return rowExact(x, site: site, affine: AffineWeight(linear), dense: dense) { linear($0) }
    }

    final class Attention: Module {
        let heads: Int
        let kvHeads: Int
        let scale: Float
        let rope: RoPELayer
        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "o_proj") var oProj: Linear

        init(_ config: Configuration) {
            heads = config.numAttentionHeads
            kvHeads = config.numKeyValueHeads
            let headDim = config.hiddenSize / heads
            // Granite scales attention by attention_multiplier, not 1/sqrt(head_dim).
            scale = config.attentionMultiplier
            _qProj.wrappedValue = Linear(config.hiddenSize, heads * headDim, bias: config.attentionBias)
            _kProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
            _vProj.wrappedValue = Linear(config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
            _oProj.wrappedValue = Linear(heads * headDim, config.hiddenSize, bias: config.attentionBias)
            rope = initializeRope(
                dims: headDim, base: config.ropeTheta, traditional: false,
                scalingConfig: config.ropeScaling,
                maxPositionEmbeddings: config.maxPositionEmbeddings)
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
        ) -> MLXArray {
            let (b, l) = (x.dim(0), x.dim(1))
            var q = GraniteDoclingLanguage.project(qProj, x, site: "proj").reshaped(b, l, heads, -1).transposed(0, 2, 1, 3)
            var k = GraniteDoclingLanguage.project(kProj, x, site: "proj").reshaped(b, l, kvHeads, -1).transposed(0, 2, 1, 3)
            let v = GraniteDoclingLanguage.project(vProj, x, site: "proj").reshaped(b, l, kvHeads, -1).transposed(0, 2, 1, 3)
            q = applyRotaryPosition(rope, to: q, cache: cache)
            k = applyRotaryPosition(rope, to: k, cache: cache)
            let out: MLXArray
            if let cache, type(of: cache) == KVCacheSimple.self, b == 1,
                FlashVerificationScope.usesRowExactVerification(inputShape: x.shape, site: "attn")
            {
                // Verify rows: each row attends over the keys up to its own position, unmasked, as the
                // decode step at that position does.
                let prefix = cache.offset
                let (keys, values) = cache.update(keys: k, values: v)
                out = concatenated(
                    (0 ..< l).map { row in
                        MLXFast.scaledDotProductAttention(
                            queries: q[0..., 0..., row ..< (row + 1), 0...],
                            keys: keys[0..., 0..., ..<(prefix + row + 1), 0...],
                            values: values[0..., 0..., ..<(prefix + row + 1), 0...],
                            scale: scale, mask: .none)
                    }, axis: 2)
            } else {
                out = attentionWithCacheUpdate(
                    queries: q, keys: k, values: v, cache: cache, scale: scale, mask: mask)
            }
            return GraniteDoclingLanguage.project(oProj, out.transposed(0, 2, 1, 3).reshaped(b, l, -1), site: "proj")
        }
    }

    final class MLP: Module {
        @ModuleInfo(key: "gate_proj") var gate: Linear
        @ModuleInfo(key: "up_proj") var up: Linear
        @ModuleInfo(key: "down_proj") var down: Linear

        init(_ config: Configuration) {
            _gate.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: config.mlpBias)
            _up.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: config.mlpBias)
            _down.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: config.mlpBias)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            GraniteDoclingLanguage.project(
                down,
                silu(GraniteDoclingLanguage.project(gate, x, site: "proj"))
                    * GraniteDoclingLanguage.project(up, x, site: "proj"),
                site: "proj")
        }
    }

    final class Block: Module {
        let residualMultiplier: Float
        @ModuleInfo(key: "self_attn") var attention: Attention
        @ModuleInfo var mlp: MLP
        @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
        @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

        init(_ config: Configuration) {
            residualMultiplier = config.residualMultiplier
            _attention.wrappedValue = Attention(config)
            _mlp.wrappedValue = MLP(config)
            _inputLayerNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
            _postAttentionLayerNorm.wrappedValue = RMSNorm(
                dimensions: config.hiddenSize, eps: config.rmsNormEps)
        }

        func callAsFunction(
            _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
        ) -> MLXArray {
            let h = x + attention(inputLayerNorm(x), mask: mask, cache: cache) * residualMultiplier
            return h + mlp(postAttentionLayerNorm(h)) * residualMultiplier
        }
    }

    /// DeepStack features of one prefill window: the positions of its image tokens within the
    /// window, and one (positions, D) array per tapped layer.
    struct DeepStack {
        let positions: MLXArray
        let features: [MLXArray]
    }

    final class TextModel: Module {
        let embeddingMultiplier: Float
        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        @ModuleInfo var layers: [Block]
        @ModuleInfo var norm: RMSNorm

        init(_ config: Configuration) {
            embeddingMultiplier = config.embeddingMultiplier
            _embedTokens.wrappedValue = Embedding(
                embeddingCount: config.vocabSize, dimensions: config.hiddenSize)
            _layers.wrappedValue = (0 ..< config.numHiddenLayers).map { _ in Block(config) }
            _norm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        }

        func callAsFunction(
            _ inputs: MLXArray?, inputEmbedding: MLXArray?, cache: [KVCache]?,
            deepstack: DeepStack?
        ) -> MLXArray {
            // The multiplier applies to every input embedding, image tokens included.
            var h = (inputEmbedding ?? embedTokens(inputs!)) * embeddingMultiplier
            let mask = createAttentionMask(h: h, cache: cache?.first)
            for (index, layer) in layers.enumerated() {
                h = layer(h, mask: mask, cache: cache?[index])
                if let deepstack, index < deepstack.features.count {
                    let rows = h[0..., deepstack.positions, 0...]
                    h[0..., deepstack.positions, 0...] =
                        rows + deepstack.features[index].asType(h.dtype).expandedDimensions(axis: 0)
                }
            }
            return norm(h)
        }
    }

    final class LanguageModel: Module {
        let logitsScaling: Float
        @ModuleInfo var model: TextModel
        @ModuleInfo(key: "lm_head") var lmHead: Linear?

        init(_ config: Configuration) {
            logitsScaling = config.logitsScaling
            _model.wrappedValue = TextModel(config)
            if !config.tieWordEmbeddings {
                _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabSize, bias: false)
            }
        }

        func callAsFunction(
            _ inputs: MLXArray?, inputEmbedding: MLXArray? = nil, cache: [KVCache]?,
            deepstack: DeepStack? = nil
        ) -> MLXArray {
            logits(model(inputs, inputEmbedding: inputEmbedding, cache: cache, deepstack: deepstack))
        }

        /// The vocabulary projection of normalized hidden states, before the division by
        /// logits_scaling. The MTP heads draft from it undivided.
        func project(_ hidden: MLXArray) -> MLXArray {
            if let lmHead { return GraniteDoclingLanguage.project(lmHead, hidden, site: "logits") }
            let embedding = model.embedTokens
            let affine = (embedding as? QuantizedEmbedding).flatMap {
                GraniteDoclingLanguage.AffineWeight(
                    weight: $0.weight, scales: $0.scales, biases: $0.biases, groupSize: $0.groupSize,
                    bits: $0.bits, mode: $0.mode)
            }
            let dense = type(of: embedding) == Embedding.self ? embedding.weight : nil
            return GraniteDoclingLanguage.rowExact(hidden, site: "logits", affine: affine, dense: dense) {
                embedding.asLinear($0)
            }
        }

        func logits(_ hidden: MLXArray) -> MLXArray {
            project(hidden) / logitsScaling
        }
    }
}

// MARK: - MTP heads

/// Granite Docling v2's chained MTP heads, a port of mlx-vlm 0.8.2's
/// `speculative/drafters/granite_docling_mtp`. Head k at position i reads the token t[i + k + 1] and
/// the output row of head k - 1 at i (the target's normalized hidden state h[i] for head 0), and
/// predicts t[i + k + 2]. Each head attends to its own earlier positions, so its cache holds a row
/// for every verified position. Drafting adds k speculative rows to head k; the next commit drops
/// them.
enum GraniteDoclingMTP {
    typealias Configuration = GraniteDoclingConfiguration.TextConfiguration

    /// One Granite decoder layer with an input projection and an output norm.
    final class Head: Module {
        let residualMultiplier: Float
        @ModuleInfo(key: "self_attn") var attention: GraniteDoclingLanguage.Attention
        @ModuleInfo var mlp: GraniteDoclingLanguage.MLP
        @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
        @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm
        @ModuleInfo var enorm: RMSNorm
        @ModuleInfo var hnorm: RMSNorm
        @ModuleInfo(key: "eh_proj") var ehProj: Linear
        @ModuleInfo(key: "post_norm") var postNorm: RMSNorm

        init(_ config: Configuration) {
            let dim = config.hiddenSize
            residualMultiplier = config.residualMultiplier
            _attention.wrappedValue = GraniteDoclingLanguage.Attention(config)
            _mlp.wrappedValue = GraniteDoclingLanguage.MLP(config)
            _inputLayerNorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
            _postAttentionLayerNorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
            _enorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
            _hnorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
            _ehProj.wrappedValue = Linear(2 * dim, dim, bias: false)
            _postNorm.wrappedValue = RMSNorm(dimensions: dim, eps: config.rmsNormEps)
        }

        /// `tokens` (1, n, D): the embedded tokens, without the target's embedding multiplier.
        /// `hidden` (1, n, D): the rows this head reads.
        func callAsFunction(tokens: MLXArray, hidden: MLXArray, cache: KVCache) -> MLXArray {
            let x = ehProj(concatenated([enorm(tokens), hnorm(hidden)], axis: -1))
            let mask = createAttentionMask(h: x, cache: cache)
            let h = x + attention(inputLayerNorm(x), mask: mask, cache: cache) * residualMultiplier
            return postNorm(h + mlp(postAttentionLayerNorm(h)) * residualMultiplier)
        }
    }

    final class Heads: Module {
        @ModuleInfo var layers: [Head]

        init(_ config: Configuration) {
            _layers.wrappedValue = (0 ..< config.numMtpLayers).map { _ in Head(config) }
        }
    }

    /// The chain state of one request. It sits after the head caches in `makeNativeMTPCache()`,
    /// so concurrent requests never share it, and `MLX.eval` of that cache array evaluates its
    /// rows. It holds no keys or values.
    final class ChainState: KVCache {
        /// For head k: the last row of head k - 1 that head k has not read yet.
        var pending: [MLXArray?]
        /// For head k: the speculative rows the last draft wrote into its cache.
        var draftRows: [Int]

        init(heads: Int) {
            pending = Array(repeating: nil, count: heads)
            draftRows = Array(repeating: 0, count: heads)
        }

        var offset: Int { 0 }
        var maxSize: Int? { nil }
        var isTrimmable: Bool { true }
        var state: [MLXArray] {
            get { [] }
            set {}
        }
        var metaState: [String] {
            get { [] }
            set {}
        }

        func innerState() -> [MLXArray] { pending.compactMap { $0 } }

        func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
            preconditionFailure("the Granite Docling MTP chain state is not an attention cache")
        }

        @discardableResult
        func trim(_ n: Int) -> Int { 0 }

        func makeMask(n: Int, windowSize: Int?, returnArray: Bool)
            -> MLXFast.ScaledDotProductAttentionMaskMode
        {
            .none
        }

        func copy() -> any KVCache {
            let copy = ChainState(heads: pending.count)
            copy.pending = pending
            copy.draftRows = draftRows
            return copy
        }
    }
}

// MARK: - Model

public final class GraniteDocling: Module, VLMModel, KVCacheDimensionProvider {
    @ModuleInfo(key: "vision_model") var visionModel: GraniteDoclingVision.VisionModel
    @ModuleInfo(key: "language_model") var languageModel: GraniteDoclingLanguage.LanguageModel
    @ModuleInfo(key: "density_router") var densityRouter: GraniteDoclingVision.DensityRouter?
    /// The MTP heads, present when the configuration declares them (text_config.num_mtp_layers);
    /// their weights come from the bundle's mtp/model.safetensors.
    @ModuleInfo(key: "mtp") var mtp: GraniteDoclingMTP.Heads?

    public let config: GraniteDoclingConfiguration

    /// When true, `prepare` lets the density router choose the path of each page of a prompt
    /// whose tiles are all coarse, expands the fine pages' image tokens fourfold, and reports
    /// the expanded prompt in `LMOutput.effectivePromptTokens`. Page boundaries come from
    /// `LMInput.ProcessedImage.frames` (one `THW(1, rows, cols)` per page); without them all
    /// tiles count as one page. Needs a checkpoint with a router (the 500M one).
    public var automaticFineRoute = false

    public var kvHeads: [Int] {
        Array(repeating: config.textConfig.numKeyValueHeads, count: config.textConfig.numHiddenLayers)
    }

    public var loraLayers: [Module] { languageModel.model.layers }

    public init(_ config: GraniteDoclingConfiguration) {
        self.config = config
        _visionModel.wrappedValue = GraniteDoclingVision.VisionModel(config.visionConfig)
        _languageModel.wrappedValue = GraniteDoclingLanguage.LanguageModel(config.textConfig)
        if let hidden = config.densityRouterHiddenSize {
            _densityRouter.wrappedValue = GraniteDoclingVision.DensityRouter(
                visionHiddenSize: config.visionConfig.hiddenSize, hiddenSize: hidden)
        }
        if config.textConfig.numMtpLayers > 0 {
            _mtp.wrappedValue = GraniteDoclingMTP.Heads(config.textConfig)
        }
    }

    // MARK: Vision entry points

    /// Encoder output and DeepStack taps of `tiles` (tiles, height, width, channels).
    func encode(tiles: MLXArray) -> (MLXArray, [MLXArray]) {
        visionModel.encode(tiles)
    }

    func routerLogits(hidden: MLXArray, tilesPerPage: [Int]) throws -> MLXArray {
        guard let densityRouter else {
            throw GraniteDoclingError.unsupported("this checkpoint has no density router")
        }
        guard tilesPerPage.allSatisfy({ $0 > 0 }), tilesPerPage.reduce(0, +) == hidden.dim(0) else {
            throw GraniteDoclingError.invalidImage(
                "page tile counts \(tilesPerPage) do not account for \(hidden.dim(0)) tiles")
        }
        return densityRouter(hidden, tilesPerPage: tilesPerPage)
    }

    /// For each page, whether the density router sends it on the fine path.
    /// - Parameters:
    ///   - tiles: (tiles, height, width, channels), as the processor makes them.
    ///   - tilesPerPage: the tiles of each page in order (rows * cols, plus 1 for the global
    ///     tile when rows * cols > 1).
    public func predictFineRoute(tiles: MLXArray, tilesPerPage: [Int]) throws -> [Bool] {
        let (hidden, _) = encode(tiles: tiles)
        let logits = try routerLogits(hidden: hidden, tilesPerPage: tilesPerPage)
        return fineRoutes(logits)
    }

    /// The router's decision per page; the sigmoid stays in the logits' dtype, as in the reference.
    private func fineRoutes(_ logits: MLXArray) -> [Bool] {
        (sigmoid(logits) .>= config.densityRouterThreshold).asArray(Bool.self)
    }

    /// Image tokens and DeepStack features, (tokens, D) and (tokens, taps, D), of tiles that all
    /// take the same path.
    func imageFeatures(hidden: MLXArray, taps: [MLXArray], fine: Bool) throws -> (MLXArray, MLXArray) {
        let (features, deepstack) = try visionModel.connector(hidden, taps: taps, fine: fine)
        return (features, stacked(deepstack, axis: 1))
    }

    /// Image tokens and DeepStack features of tiles whose paths may differ, in tile order.
    func imageFeatures(hidden: MLXArray, taps: [MLXArray], routes: [Bool]) throws -> (MLXArray, MLXArray) {
        var features = [MLXArray]()
        var deepstack = [MLXArray]()
        var start = 0
        while start < routes.count {
            var end = start + 1
            while end < routes.count, routes[end] == routes[start] { end += 1 }
            let (f, d) = try imageFeatures(
                hidden: hidden[start ..< end], taps: taps.map { $0[start ..< end] }, fine: routes[start])
            features.append(f)
            deepstack.append(d)
            start = end
        }
        return (concatenated(features, axis: 0), concatenated(deepstack, axis: 0))
    }

    /// The path of each tile, in prompt order, read from its run of image tokens: a run of
    /// `coarseTokensPerTile` tokens is coarse, one of `fineTokensPerTile` fine.
    public static func tileRoutes(tokens: [Int], configuration: GraniteDoclingConfiguration) throws
        -> [Bool]
    {
        let coarse = configuration.coarseTokensPerTile
        let fine = configuration.fineTokensPerTile
        let fineAllowed = configuration.visionConfig.useFineRoute
        var routes = [Bool]()
        var run = 0
        for token in tokens + [-1] {
            if token == configuration.imageTokenId {
                run += 1
                continue
            }
            if run > 0 {
                switch run {
                case coarse: routes.append(false)
                case fine where fineAllowed: routes.append(true)
                default:
                    throw GraniteDoclingError.invalidPrompt(
                        "a run of \(run) image tokens is not a tile (\(coarse)"
                            + (fineAllowed ? " or \(fine)" : "") + " per tile)")
                }
                run = 0
            }
        }
        return routes
    }

    /// The prompt with the image tokens of every fine tile repeated fourfold.
    static func expand(tokens: [Int], routes: [Bool], imageTokenId: Int) -> [Int] {
        var out = [Int]()
        out.reserveCapacity(tokens.count * 2)
        var tile = -1
        var previousWasImage = false
        for token in tokens {
            let isImage = token == imageTokenId
            if isImage, !previousWasImage { tile += 1 }
            previousWasImage = isImage
            if isImage, routes[tile] {
                out.append(contentsOf: repeatElement(token, count: 4))
            } else {
                out.append(token)
            }
        }
        return out
    }

    /// (tiles, height, width, channels) from the processed pixels.
    func tiles(from pixels: MLXArray) throws -> MLXArray {
        var tiles = pixels
        if tiles.ndim == 5, tiles.dim(0) == 1 { tiles = tiles.squeezed(axis: 0) }
        let size = config.visionConfig.imageSize
        let channels = config.visionConfig.numChannels
        guard tiles.ndim == 4, tiles.dim(1) == size, tiles.dim(2) == size, tiles.dim(3) == channels
        else {
            throw GraniteDoclingError.invalidImage(
                "expected (tiles, \(size), \(size), \(channels)) pixels, got \(pixels.shape)")
        }
        return tiles
    }

    // MARK: LanguageModel

    public func prepare(_ input: LMInput, cache: [any KVCache], windowSize: Int?) throws
        -> PrepareResult
    {
        var tokens = input.text.tokens
        if tokens.ndim == 1 { tokens = tokens.expandedDimensions(axis: 0) }
        guard tokens.dim(0) == 1 else {
            throw GraniteDoclingError.unsupported("prepare takes one sequence at a time")
        }
        var ids = tokens[0].asType(.int32).asArray(Int32.self).map(Int.init)
        var effective: [Int]? = nil
        var deepstackRows: MLXArray? = nil
        var imagePositions = [Int]()

        let embedTokens = languageModel.model.embedTokens
        var embeddings: MLXArray
        if let pixels = input.image?.pixels {
            let tiles = try tiles(from: pixels)
            var routes = try Self.tileRoutes(tokens: ids, configuration: config)
            guard routes.count == tiles.dim(0) else {
                throw GraniteDoclingError.invalidPrompt(
                    "\(routes.count) image-token runs for \(tiles.dim(0)) tiles")
            }
            let (hidden, taps) = encode(tiles: tiles)
            if automaticFineRoute, densityRouter != nil, !routes.contains(true) {
                let pages =
                    input.image?.frames?.map { frame in
                        let n = frame.h * frame.w
                        return n + (n > 1 ? 1 : 0)
                    } ?? [tiles.dim(0)]
                let logits = try routerLogits(hidden: hidden, tilesPerPage: pages)
                let pageFine = fineRoutes(logits)
                routes = zip(pages, pageFine).flatMap { count, fine in repeatElement(fine, count: count) }
                if routes.contains(true) {
                    ids = Self.expand(tokens: ids, routes: routes, imageTokenId: config.imageTokenId)
                    effective = ids
                }
            }
            let (features, deepstack) = try imageFeatures(hidden: hidden, taps: taps, routes: routes)
            imagePositions = ids.indices.filter { ids[$0] == config.imageTokenId }
            guard imagePositions.count == features.dim(0) else {
                throw GraniteDoclingError.invalidPrompt(
                    "\(imagePositions.count) image tokens for \(features.dim(0)) image features")
            }
            embeddings = embedTokens(MLXArray(ids.map(Int32.init)).reshaped(1, -1))
            let positions = MLXArray(imagePositions.map(Int32.init))
            embeddings[0..., positions, 0...] =
                features.asType(embeddings.dtype).expandedDimensions(axis: 0)
            deepstackRows = deepstack.asType(embeddings.dtype)
        } else {
            embeddings = embedTokens(tokens)
        }

        // Chunked prefill: each window gets the DeepStack rows of its own image tokens.
        func deepstack(from start: Int, to end: Int) -> GraniteDoclingLanguage.DeepStack? {
            guard let deepstackRows else { return nil }
            let first = imagePositions.partitioningIndex { $0 >= start }
            let last = imagePositions.partitioningIndex { $0 >= end }
            guard first < last else { return nil }
            let local = MLXArray(imagePositions[first ..< last].map { Int32($0 - start) })
            let rows = deepstackRows[first ..< last]
            return .init(
                positions: local, features: (0 ..< rows.dim(1)).map { rows[0..., $0, 0...] })
        }

        // Under native MTP, each window's hidden states also prime the MTP heads, image tokens
        // included, as the reference drafter takes the whole prompt.
        let primer = NativeMTPPromptPrimer.current
        let promptIds = MLXArray(ids.map(Int32.init)).reshaped(1, -1)
        func window(_ start: Int, _ end: Int) -> MLXArray {
            let hidden = languageModel.model(
                nil, inputEmbedding: embeddings[0..., start ..< end, 0...], cache: cache,
                deepstack: deepstack(from: start, to: end))
            primer?.fold(hidden: hidden, tokens: promptIds[0..., start ..< end])
            return hidden
        }

        let count = embeddings.dim(1)
        let step = (windowSize ?? 512) > 0 ? (windowSize ?? 512) : count
        var offset = 0
        while count - offset > step {
            try Task.checkCancellation()
            let end = offset + step
            _ = window(offset, end)
            eval(cache)
            PrefillProgressReporter.reportCompletedUnits(end)
            offset = end
            MLX.Memory.clearCache()
        }
        let logits = languageModel.logits(window(offset, count))
        return .logits(LMOutput(logits: logits, effectivePromptTokens: effective))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        languageModel(inputs, cache: cache)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        let prefixes = [
            ("model.text_model.", "language_model.model."),
            ("model.vision_model.", "vision_model."),
            ("model.density_router.", "density_router."),
            ("lm_head.", "language_model.lm_head."),
        ]
        var sanitized = [String: MLXArray]()
        for (key, value) in weights {
            // The MTP heads arrive as "mtp.layers.N.*" (the loader prefixes mtp/model.safetensors);
            // a model built without heads drops them.
            if key.hasPrefix("mtp."), mtp == nil { continue }
            if key.contains("position_ids") { continue }
            var key = key
            if let (source, target) = prefixes.first(where: { key.hasPrefix($0.0) }) {
                key = target + key.dropFirst(source.count)
            }
            if key.hasPrefix("language_model.lm_head."), config.textConfig.tieWordEmbeddings {
                continue
            }
            var value = value
            // PyTorch convolution weights are (out, in, kH, kW); MLX's are (out, kH, kW, in).
            if key.hasSuffix("patch_embedding.weight"), value.ndim == 4,
                value.dim(1) == config.visionConfig.numChannels,
                value.dim(3) != config.visionConfig.numChannels
            {
                value = value.transposed(0, 2, 3, 1)
            }
            sanitized[key] = value
        }
        return sanitized
    }
}

// MARK: - Native MTP

/// Granite's positions are the cache offsets (1D RoPE), so its native forwards continue after a
/// media prefill without any position shift, and its prefill primes the heads (`prepare`).
extension GraniteDocling: NativeMTPChainedDraftModel, NativeMTPAdaptiveCeilingModel,
    NativeMTPPromptPrimingModel, NativeMTPMediaCapable, NativeMTPNestedDrafterModel
{
    public var nativeMTPPrimesMediaPrompts: Bool { true }
    /// The bundles ship the heads in mtp/ as "layers.N.*"; the model holds them as "mtp.layers.N.*".
    public var nativeMTPNestedDrafterDirectory: String? { mtp == nil ? nil : "mtp" }
    public var nativeMTPNestedDrafterPrefix: String { "mtp." }
    public var nativeMTPAvailable: Bool { mtp != nil }
    public var nativeMTPUsesChainedDrafts: Bool { mtp != nil }
    public var nativeMTPChainDepthLimit: Int { mtp?.layers.count ?? 0 }
    public var nativeMTPAdaptiveDepthCeiling: Int { nativeMTPChainDepthLimit }

    /// One cache per head, then the request's chain state.
    public func makeNativeMTPCache() -> [KVCache] {
        guard let mtp else { return [] }
        return mtp.layers.map { _ in KVCacheSimple() } + [GraniteDoclingMTP.ChainState(heads: mtp.layers.count)]
    }

    /// Text forward. The hidden states are the normalized ones, which the MTP heads read.
    public func nativeBackboneForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
        let hidden = languageModel.model(inputs, inputEmbedding: nil, cache: cache, deepstack: nil)
        return NativeMTPForwardResult(logits: languageModel.logits(hidden), hiddenStates: hidden)
    }

    /// The verify forward, in the row-exact scope: each of 2...8 rows reproduces its decode step bit for bit
    /// (`GraniteDoclingLanguage.rowExact`), so greedy native MTP emits exactly what plain decoding emits.
    public func nativeBackboneMTPVerifyForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
        FlashVerificationScope.withVerification(inputShape: inputs.shape) {
            nativeBackboneForward(inputs, cache: cache)
        }
    }

    /// Commits the pairs and drafts one token with the first head.
    public func nativeMTPForward(hiddenStates: MLXArray, nextTokenIds: MLXArray, cache: [KVCache]?)
        -> NativeMTPForwardResult
    {
        var logits = MLXArray(0)
        let rows = chain(
            hiddenStates: hiddenStates, nextTokenIds: nextTokenIds, depth: 1, cache: cache ?? []
        ) { headLogits in
            logits = headLogits
            return argMax(headLogits, axis: -1)
        }.firstHeadRows
        return NativeMTPForwardResult(logits: logits, hiddenStates: rows)
    }

    public func nativeMTPPrime(hiddenStates: MLXArray, nextTokenIds: MLXArray, cache: [KVCache]) {
        chain(hiddenStates: hiddenStates, nextTokenIds: nextTokenIds, depth: 0, cache: cache) { $0 }
    }

    @discardableResult
    public func nativeMTPChainDraft(
        hiddenStates: MLXArray, nextTokenIds: MLXArray, depth: Int, cache: [KVCache],
        sample: (MLXArray) -> MLXArray
    ) -> Int {
        chain(hiddenStates: hiddenStates, nextTokenIds: nextTokenIds, depth: depth, cache: cache, sample: sample)
            .forwards
    }

    /// mlx-vlm's `GraniteDoclingMTPDraftModel._commit`, with this request's state in `cache.last`.
    @discardableResult
    private func chain(
        hiddenStates: MLXArray, nextTokenIds: MLXArray, depth: Int, cache: [KVCache],
        sample: (MLXArray) -> MLXArray
    ) -> (forwards: Int, firstHeadRows: MLXArray) {
        guard let heads = mtp?.layers, cache.count == heads.count + 1,
            let state = cache.last as? GraniteDoclingMTP.ChainState
        else {
            preconditionFailure("Granite Docling MTP needs the caches of makeNativeMTPCache()")
        }
        // The last draft's speculative rows go first; these pairs are what verification kept.
        for (k, rows) in state.draftRows.enumerated() where rows > 0 {
            cache[k].trim(rows)
        }
        state.draftRows = Array(repeating: 0, count: heads.count)

        // The heads embed tokens without the target's embedding multiplier.
        let embed = languageModel.model.embedTokens
        var tokens = embed(nextTokenIds.reshaped(1, -1))
        var rows = hiddenStates.asType(tokens.dtype)
        var firstHeadRows = rows
        var drawn: [MLXArray] = []  // the draft tokens, (1, 1) each
        var draftRows: MLXArray?  // what the head before wrote on its draft positions
        var forwards = 0

        func draw(_ hidden: MLXArray) {
            let logits = languageModel.project(hidden[0..., (-1)...])
            drawn.append(sample(logits).reshaped(1, 1))
        }

        for (k, head) in heads.enumerated() {
            if k == 0 {
                rows = head(tokens: tokens, hidden: rows, cache: cache[0])
                forwards += 1
                firstHeadRows = rows
                if depth > 0 { draw(rows) }
                continue
            }
            // The heads have seen fewer positions than the chain is long.
            guard rows.dim(1) > 0 else { break }
            // Head k reads the rows of head k - 1 one position later.
            let last = rows[0..., (-1)...]
            if let pending = state.pending[k] {
                rows = concatenated([pending, rows[0..., ..<(rows.dim(1) - 1)]], axis: 1)
            } else {
                rows = rows[0..., ..<(rows.dim(1) - 1)]
                tokens = tokens[0..., 1...]
            }
            state.pending[k] = last
            if k >= depth {
                if rows.dim(1) > 0 {
                    rows = head(tokens: tokens, hidden: rows, cache: cache[k])
                    forwards += 1
                }
                continue
            }
            // The draft positions: the pending row, then the draft rows of head k - 1, reading
            // the draft tokens so far.
            let verified = rows.dim(1)
            let inputRows = [rows, last] + (draftRows.map { [$0] } ?? [])
            let inputTokens = [tokens, embed(concatenated(drawn, axis: 1))]
            let out = head(
                tokens: concatenated(inputTokens.filter { $0.dim(1) > 0 }, axis: 1),
                hidden: concatenated(inputRows.filter { $0.dim(1) > 0 }, axis: 1),
                cache: cache[k])
            forwards += 1
            rows = out[0..., ..<verified]
            draftRows = out[0..., verified...]
            state.draftRows[k] = k
            draw(draftRows!)
        }
        return (forwards, firstHeadRows)
    }
}

extension RandomAccessCollection {
    /// The index of the first element for which `belongs` is true, in a collection where it is
    /// false for a prefix and true for the rest.
    fileprivate func partitioningIndex(where belongs: (Element) -> Bool) -> Index {
        var low = startIndex
        var high = endIndex
        while low != high {
            let mid = index(low, offsetBy: distance(from: low, to: high) / 2)
            if belongs(self[mid]) { high = mid } else { low = index(after: mid) }
        }
        return low
    }
}
