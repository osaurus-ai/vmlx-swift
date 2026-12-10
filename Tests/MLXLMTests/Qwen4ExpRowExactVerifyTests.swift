// Native-MTP target verification for Qwen4Exp (Qwen3.8 Flash-Next): every verify row's logits must be bitwise the
// logits of the single-token AR step at that position (`forwardTokens(autoregressive: true)`, the path plain decoding
// and MTP's own AR steps take), or greedy MTP output drifts from greedy AR. On the released JANG_2L bundle (6-bit
// attention / GDN projections, float16 scales and biases, bfloat16 activations) no verify row matched, at any width,
// in three places: the batched GDN output tail rounded to bfloat16 where the AR tail keeps quantizedMM's promoted
// float32; verify applied RoPE through cos/sin tables where the AR step uses MLXFast.RoPE; and the AR step's fused
// GDN conv + SiLU + Q/K-norm kernel rounds differently from the separate ops verify (and prefill) use.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

@Suite("Qwen4Exp native-MTP verify is row-exact", .serialized)
struct Qwen4ExpRowExactVerifyTests {

    /// Flash-Next-shaped in miniature: one GDN layer with 128-wide heads (the exact-row verifier's shape), one full
    /// attention layer, routed + shared experts, mHC; quantized as the JANG_2L bundle (group 64, float16 scales and
    /// biases) with bfloat16 everything else.
    private func model() throws -> Qwen4Exp {
        let config = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(Self.config.utf8))
        MLXRandom.seed(394)
        let model = Qwen4Exp(config)
        // The bundle's layout: GDN projections 6-bit, routed experts 2-bit, MTP 4-bit, everything else quantized
        // (attention, indexer, router, shared expert, lm_head, embedding) 8-bit; mHC weights and the shared-expert
        // gate stay bfloat16.
        quantize(model: model) { path, module -> (groupSize: Int, bits: Int)? in
            guard module is Linear || module is SwitchLinear || module is Embedding else {
                return nil
            }
            if let linear = module as? Linear, linear.weight.dim(-1) % 64 != 0 { return nil }
            let parts = Set(path.split(separator: ".").map(String.init))
            if parts.contains("shared_expert_gate") || path.contains("hyper_connection") {
                return nil
            }
            if parts.contains("linear_attn") { return (64, 6) }
            if parts.contains("switch_mlp") || parts.contains("experts") { return (64, 2) }
            if parts.contains("mtp") { return (64, 4) }
            return (64, 8)
        }
        let converted = model.parameters().flattened().map { key, value -> (String, MLXArray) in
            if key.hasSuffix(".scales") || key.hasSuffix(".biases") {
                return (key, value.asType(.float16))
            }
            return (key, value.dtype == .float32 ? value.asType(.bfloat16) : value)
        }
        model.update(parameters: ModuleParameters.unflattened(converted))
        MLX.eval(model.parameters())
        return model
    }

    /// (verify width, prompt tokens): depths 1, 3 and 7; 40 tokens puts the full-attention layer past the
    /// indexer budget (sparse selection), 20 keeps it dense.
    @Test("verify rows equal AR steps bitwise", arguments: [(2, 20), (4, 20), (8, 20), (4, 40)])
    func verifyMatchesAutoregressive(width: Int, promptTokens: Int) throws {
        let model = try model()
        let prompt = MLXArray((0 ..< promptTokens).map { Int32(($0 * 37 + 11) % 250) }).reshaped(
            1, -1)
        let tokens = (0 ..< width).map { Int32(($0 * 53 + 3) % 250) }

        let base = model.newCache(parameters: GenerateParameters())
        MLX.eval(model.nativeBackboneForward(prompt, cache: base).logits)
        MLX.eval(base)

        let arCache = base.map { $0.copy() }
        var arRows: [MLXArray] = []
        for token in tokens {
            let out = model.nativeAutoregressiveBackboneForward(
                MLXArray([token]).reshaped(1, 1), cache: arCache)
            let row = out.logits[0, -1].asType(.float32)
            MLX.eval(row)
            arRows.append(row)
        }

        let verifyCache = base.map { $0.copy() }
        let verified = NativeMTPVerifierStatePolicy.withVerifierMode("input_capture_staged") {
            model.nativeBackboneMTPVerifyForward(
                MLXArray(tokens).reshaped(1, width), cache: verifyCache)
        }
        let rows = verified.logits[0].asType(.float32)
        MLX.eval(rows)

        for (row, reference) in arRows.enumerated() {
            let diff = abs(rows[row] - reference).max().item(Float.self)
            #expect(
                diff == 0,
                "width \(width) prompt \(promptTokens) row \(row): max |verify - AR| = \(diff)")
        }
    }

    /// A verify window's later rows hold the head's drafts, which are often wrong. Row 0 sees only the committed
    /// prefix and its own token, so whatever the drafts are (and whichever experts they route to), it must stay
    /// the AR step's row.
    @Test("verify row 0 does not depend on the drafts behind it", arguments: [2, 4, 8])
    func firstRowIgnoresDrafts(width: Int) throws {
        let model = try model()
        let prompt = MLXArray((0 ..< 20).map { Int32(($0 * 37 + 11) % 250) }).reshaped(1, -1)
        let token: Int32 = 3
        let base = model.newCache(parameters: GenerateParameters())
        MLX.eval(model.nativeBackboneForward(prompt, cache: base).logits)
        MLX.eval(base)

        let arCache = base.map { $0.copy() }
        let reference = model.nativeAutoregressiveBackboneForward(
            MLXArray([token]).reshaped(1, 1), cache: arCache
        ).logits[0, -1].asType(.float32)
        MLX.eval(reference)

        for trial in 0 ..< 8 {
            let drafts = (1 ..< width).map { Int32(($0 * 71 + trial * 29 + 5) % 250) }
            let verifyCache = base.map { $0.copy() }
            let verified = NativeMTPVerifierStatePolicy.withVerifierMode("input_capture_staged") {
                model.nativeBackboneMTPVerifyForward(
                    MLXArray([token] + drafts).reshaped(1, width), cache: verifyCache)
            }
            let row = verified.logits[0, 0].asType(.float32)
            let diff = abs(row - reference).max().item(Float.self)
            #expect(diff == 0, "width \(width) drafts \(drafts): max |row 0 - AR| = \(diff)")
        }
    }

    private static let config = #"""
        {"model_type":"qwen4_exp","text_config":{
          "model_type":"qwen4_exp_text","dtype":"bfloat16","mamba_ssm_dtype":"float32",
          "mtp_num_hidden_layers":1,"hidden_size":256,"num_hidden_layers":2,
          "intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":64,
          "linear_num_value_heads":2,"linear_num_key_heads":1,"linear_key_head_dim":128,
          "linear_value_head_dim":128,"linear_conv_kernel_dim":4,"vocab_size":256,
          "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,
          "shared_expert_intermediate_size":64,"layer_types":["linear_attention","full_attention"],
          "hc_count":4,"hc_lowrank":8,"ple_layer_ids":[],"ple_embed_dim":64,
          "ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":101,
          "make_ngram_vocab_size_divisible_by":128,"seed":1234,"split_ngram_parts":4,
          "indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":32,
          "indexer_budget":32,"indexer_compress_ratio":4}}
        """#
}
