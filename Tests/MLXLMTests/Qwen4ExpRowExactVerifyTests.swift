// Native-MTP target verification for Qwen4Exp (Qwen3.8 Flash-Next): every verify row's logits must be bitwise the
// logits of the single-token AR step at that position (`forwardTokens(autoregressive: true)`, the path plain decoding
// and MTP's own AR steps take), or greedy MTP output drifts from greedy AR. On the released JANG_2L bundle (6-bit
// attention / GDN projections, float16 scales and biases, bfloat16 activations) no verify row matched, at any width,
// in three places: the batched GDN output tail rounded to bfloat16 where the AR tail keeps quantizedMM's promoted
// float32; verify applied RoPE through cos/sin tables where the AR step uses MLXFast.RoPE; and the AR step's fused
// GDN conv + SiLU + Q/K-norm kernel rounds differently from the separate ops verify (and prefill) use. A fourth place
// showed only on rarer content (thinking on): the compiled shared expert took a verify window's 1-wide gate as one
// product over the window, which reduces in another order than the AR step's one-row product.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

@Suite("Qwen4Exp native-MTP verify is row-exact", .serialized)
struct Qwen4ExpRowExactVerifyTests {

    /// Flash-Next-shaped in miniature: one GDN layer with 128-wide heads (the exact-row verifier's shape), one full
    /// attention layer, routed + shared experts, mHC; quantized as the JANG_2L bundle (group 64, float16 scales and
    /// biases) with bfloat16 everything else.
    private func model(headDim: Int = 64, heads: Int = 4, attentionLayers: Int = 1) throws -> Qwen4Exp {
        // The indexer rotates as many dimensions as the attention does, so its heads grow along (released models: 256, 128).
        let layers = ["\"linear_attention\""] + Array(repeating: "\"full_attention\"", count: attentionLayers)
        let json = Self.config
            .replacingOccurrences(of: "\"head_dim\":64", with: "\"head_dim\":\(headDim)")
            .replacingOccurrences(of: "\"indexer_head_dim\":32", with: "\"indexer_head_dim\":\(headDim / 2)")
            .replacingOccurrences(of: "\"num_attention_heads\":4", with: "\"num_attention_heads\":\(heads)")
            .replacingOccurrences(of: "\"num_hidden_layers\":2", with: "\"num_hidden_layers\":\(layers.count)")
            .replacingOccurrences(
                of: "[\"linear_attention\",\"full_attention\"]", with: "[\(layers.joined(separator: ","))]")
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(json.utf8))
        try #require(config.base.textConfiguration.headDim == headDim)
        try #require(config.base.textConfiguration.attentionHeads == heads)
        try #require(config.base.textConfiguration.hiddenLayers == layers.count)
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

    /// The model's caches, with the attention layer's keys and values packed to 8 bits (the default on Metal) or not.
    private func caches(_ model: Qwen4Exp, packed: Bool) -> [KVCache] {
        model.newCache(parameters: GenerateParameters()).map { cache in
            guard let qsa = cache as? QSAKVCache else { return cache }
            return QSAKVCache(
                requiringMediaPositionOffset: qsa.requiresMediaPositionOffset, useQ8KV: packed)
        }
    }

    /// (verify width, prompt tokens): depths 1, 3 and 7; 40 tokens puts the full-attention layer past the
    /// indexer budget (sparse selection), 20 keeps it dense, and 28 crosses the budget inside the window. The kernel
    /// that takes a whole sparse window (`attendSparseQSA`) needs heads of 128 or 256, as the released models have.
    @Test(
        "verify rows equal AR steps bitwise",
        arguments: [(2, 20), (4, 20), (8, 20), (8, 28), (2, 31), (8, 30), (2, 40), (4, 40), (8, 40)],
        [(true, 64), (true, 256), (false, 64), (false, 256)])
    func verifyMatchesAutoregressive(
        window: (width: Int, promptTokens: Int), kv: (packed: Bool, headDim: Int)
    ) throws {
        let (width, promptTokens) = window
        let (packed, headDim) = kv
        try expectRowsMatch(
            try model(headDim: headDim), width: width, promptTokens: promptTokens, packed: packed, "heads \(headDim)")
    }

    /// Two kernels that do the same arithmetic in another order differ in the last bit of a few values only, which the
    /// small model can miss: it passed after #887 gave the decode step, but not verify, a fused norm and RoPE kernel,
    /// while no row matched on Flash-Next. This one has 24,576 query values per row, a third of Flash-Next's.
    @Test(
        "verify rows equal AR steps bitwise in a wide model",
        arguments: [(2, 20), (8, 20), (2, 40), (8, 40)], [true, false])
    func verifyMatchesAutoregressiveWide(window: (width: Int, promptTokens: Int), packed: Bool) throws {
        try expectRowsMatch(
            try model(headDim: 256, heads: 16, attentionLayers: 6), width: window.width,
            promptTokens: window.promptTokens, packed: packed, "wide")
    }

    private struct Outputs {
        /// Logits of the whole prompt, of one decode step per token, and of one verify window over the same tokens.
        let prompt: MLXArray
        let steps: [MLXArray]
        let verify: MLXArray
        /// What the caches hold after the prompt, after the steps, and after the window with all its tokens accepted.
        /// Logits alone hide a difference here: the indexer's keys only choose which blocks a later row attends to.
        let promptState: [MLXArray]
        let stepState: [MLXArray]
        let verifyState: [MLXArray]
    }

    private func state(_ caches: [KVCache]) -> [MLXArray] {
        let state = caches.flatMap { $0.state }.map { $0.asType(.float32) }
        MLX.eval(state)
        return state
    }

    /// The largest difference between two arrays, infinite if their shapes differ.
    private func largest(_ a: MLXArray, _ b: MLXArray) -> Float {
        a.shape == b.shape ? abs(a - b).max().item(Float.self) : .infinity
    }

    private func largest(_ a: [MLXArray], _ b: [MLXArray]) -> [Float] {
        a.count == b.count ? zip(a, b).map { largest($0, $1) } : [.infinity]
    }

    private func outputs(_ model: Qwen4Exp, width: Int, promptTokens: Int, packed: Bool) -> Outputs {
        let prompt = MLXArray((0 ..< promptTokens).map { Int32(($0 * 37 + 11) % 250) }).reshaped(
            1, -1)
        let tokens = (0 ..< width).map { Int32(($0 * 53 + 3) % 250) }

        let base = caches(model, packed: packed)
        let promptLogits = model.nativeBackboneForward(prompt, cache: base).logits[0].asType(.float32)
        MLX.eval(promptLogits)
        MLX.eval(base)
        #expect(base.contains { ($0 as? QSAKVCache)?.isQ8KV == packed })
        let promptState = state(base)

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
        #expect(
            model.commitStagedVerifiedBlock(cache: verifyCache, acceptedInputs: width, blockLength: width))
        return Outputs(
            prompt: promptLogits, steps: arRows, verify: rows, promptState: promptState,
            stepState: state(arCache), verifyState: state(verifyCache))
    }

    private func expectRowsMatch(
        _ model: Qwen4Exp, width: Int, promptTokens: Int, packed: Bool, _ label: String
    ) throws {
        let out = outputs(model, width: width, promptTokens: promptTokens, packed: packed)
        for (row, reference) in out.steps.enumerated() {
            let diff = abs(out.verify[row] - reference).max().item(Float.self)
            #expect(
                diff == 0,
                "width \(width) prompt \(promptTokens) packed \(packed) \(label) row \(row): max |verify - AR| = \(diff)")
        }
        let stored = largest(out.verifyState, out.stepState)
        #expect(
            stored.allSatisfy { $0 == 0 },
            "width \(width) prompt \(promptTokens) packed \(packed) \(label): caches differ by \(stored)")
    }

    /// Most windows end with a rejected draft. The iterator then trims the attention caches and commits the accepted
    /// rows only, which the linear layers compute from their staged inputs by another kernel than for a whole window.
    @Test(
        "after rejected drafts the caches hold what the accepted steps leave",
        arguments: [(2, 20), (4, 20), (8, 28), (8, 40)], [true, false])
    func rejectedDraftsLeaveTheStepsState(window: (width: Int, promptTokens: Int), packed: Bool) throws {
        let (width, promptTokens) = window
        let model = try model(headDim: 256)
        let prompt = MLXArray((0 ..< promptTokens).map { Int32(($0 * 37 + 11) % 250) }).reshaped(1, -1)
        let tokens = (0 ..< width).map { Int32(($0 * 53 + 3) % 250) }
        func step(_ token: Int32, _ caches: [KVCache]) -> MLXArray {
            let row = model.nativeAutoregressiveBackboneForward(
                MLXArray([token]).reshaped(1, 1), cache: caches
            ).logits[0, -1].asType(.float32)
            MLX.eval(row)
            return row
        }

        let base = caches(model, packed: packed)
        MLX.eval(model.nativeBackboneForward(prompt, cache: base).logits)
        MLX.eval(base)

        for accepted in 1 ..< width {
            let label = "width \(width) prompt \(promptTokens) packed \(packed) accepted \(accepted)"
            let stepCache = base.map { $0.copy() }
            for token in tokens.prefix(accepted) { _ = step(token, stepCache) }

            let verifyCache = base.map { $0.copy() }
            let verified = NativeMTPVerifierStatePolicy.withVerifierMode("input_capture_staged") {
                model.nativeBackboneMTPVerifyForward(MLXArray(tokens).reshaped(1, width), cache: verifyCache)
            }
            MLX.eval(verified.logits)
            for layer in verifyCache where layer.isTrimmable {
                #expect(layer.trim(width - accepted) == width - accepted)
            }
            #expect(
                model.commitStagedVerifiedBlock(cache: verifyCache, acceptedInputs: accepted, blockLength: width))

            let stored = largest(state(verifyCache), state(stepCache))
            #expect(stored.allSatisfy { $0 == 0 }, "\(label): caches differ by \(stored)")
            // The next step also reads what the caches derive from their state (the indexer's pooled blocks).
            let next = largest(step(97, verifyCache), step(97, stepCache))
            #expect(next == 0, "\(label): max |next step after verify - after steps| = \(next)")
        }
    }

    /// The app's adaptive depth may climb to 7, the verifier's widest exact window. At that ceiling the iterator
    /// replaces the model's quantized layers by multi-row ones for good (as two requests decoded together do). Those
    /// round a window's rows differently from one row, and the router called them directly: other expert weights, or
    /// other experts, than the decode step. The indexer took a prompt's keys from them, rounded, so a long prompt
    /// attended to other blocks. Not covered: a prompt piece of 2 or 3 tokens, which they still read differently.
    @Test(
        "an adaptive native-MTP request leaves the model's arithmetic as it was",
        arguments: [
            (2, 4), (2, 5), (2, 7), (2, 9), (2, 12), (2, 16), (2, 17),
            (2, 20), (3, 40), (4, 40), (6, 40), (8, 40),
        ])
    func adaptiveRequestKeepsArithmetic(window: (width: Int, promptTokens: Int)) throws {
        let (width, promptTokens) = window
        let model = try model(headDim: 256, heads: 16, attentionLayers: 6)
        let before = outputs(model, width: width, promptTokens: promptTokens, packed: true)

        var parameters = GenerateParameters(maxTokens: 4, temperature: 0)
        parameters.draftStrategy = .nativeMTP(depth: 3)
        parameters.nativeMTPDepthPolicy = .adaptiveToRuntimeCeiling
        let prompt = MLXArray((0 ..< promptTokens).map { Int32(($0 * 37 + 11) % 250) })
        _ = try NativeMTPTokenIterator(
            input: LMInput(tokens: prompt), model: model, parameters: parameters, depth: 3)

        // Without the replacement this test would compare the model with itself.
        #expect(
            model.leafModules().flattened().contains {
                $0.1 is Metal3QuantizedLinear || $0.1 is LaneQuantizedLinear
            })

        let after = outputs(model, width: width, promptTokens: promptTokens, packed: true)
        let read = largest(after.prompt, before.prompt)
        let label = "width \(width) prompt \(promptTokens)"
        #expect(read == 0, "\(label): max |prompt after - before| = \(read)")
        let stored = largest(after.promptState, before.promptState)
        #expect(stored.allSatisfy { $0 == 0 }, "\(label): caches after the prompt differ by \(stored)")
        for (row, reference) in before.steps.enumerated() {
            let step = largest(after.steps[row], reference)
            let verify = largest(after.verify[row], reference)
            #expect(step == 0, "\(label) row \(row): max |step after - before| = \(step)")
            #expect(verify == 0, "\(label) row \(row): max |verify after - step before| = \(verify)")
        }
    }

    @Test(
        "verify rows of a multi-row layer equal its one-row call bitwise",
        arguments: [4, 6, 8], [2, 3, 4, 8])
    func multiRowLayerRowsMatchOneRowCall(bits: Int, rows: Int) throws {
        MLXRandom.seed(431)
        let (weight, scales, biases) = MLX.quantized(
            MLXRandom.normal([128, 512]) * 0.02, groupSize: 64, bits: bits)
        let layer = Metal3QuantizedLinear(
            weight: weight, bias: nil, scales: scales.asType(.float16),
            biases: try #require(biases).asType(.float16), groupSize: 64, bits: bits)
        let x = MLXRandom.normal([1, rows, 512]).asType(.bfloat16)
        let verified = FlashVerificationScope.withVerification(inputShape: [1, rows]) {
            qwen4ExpProjection(layer, x)
        }
        let steps = concatenated((0 ..< rows).map { layer(x[0..., $0 ..< ($0 + 1)]) }, axis: 1)
        let diff = abs(verified.asType(.float32) - steps.asType(.float32)).max().item(Float.self)
        #expect(diff == 0, "bits \(bits) rows \(rows): max |verify - step| = \(diff)")
    }

    /// The exact-row arithmetic reads a layer's weight, scales and biases only, so it must leave a layer that computes
    /// more than that to the layer itself.
    @Test("verify rows keep a LoRA layer's adapter", arguments: [4, 8])
    func adapterStaysInVerifyRows(bits: Int) throws {
        MLXRandom.seed(431)
        let (weight, scales, biases) = MLX.quantized(
            MLXRandom.normal([128, 256]) * 0.02, groupSize: 64, bits: bits)
        let base = QuantizedLinear(
            weight: weight, scales: scales.asType(.float16), biases: biases?.asType(.float16),
            groupSize: 64, bits: bits)
        let lora = QLoRALinear(256, 128, linear: base)
        try lora.update(
            parameters: ModuleParameters.unflattened([("lora_b", MLXRandom.normal([8, 128]))]),
            verify: [])
        let x = MLXRandom.normal([1, 4, 256]).asType(.bfloat16)
        let rows = FlashVerificationScope.withVerification(inputShape: [1, 4]) {
            qwen4ExpProjection(lora, x)
        }
        let expected = lora(x).asType(.float32)
        let diff = abs(rows.asType(.float32) - expected).max().item(Float.self)
        let adapter = abs(expected - base(x).asType(.float32)).max().item(Float.self)
        #expect(adapter > 0.1, "the adapter must change the output for this test to say anything")
        #expect(diff < adapter / 100, "bits \(bits): max |verify - layer| = \(diff), adapter \(adapter)")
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

    /// The compiled shared expert (`Qwen4ExpCompiledMoE`, both its float16- and its bfloat16-metadata region): each
    /// row of a verify window must equal the region's one-row output, which is the AR step's. Each row here is
    /// +2^14, a run of 2^-10 terms and -2^14, against an all-ones shared-expert gate: a float32 partial sum that
    /// holds 2^14 drops the small terms, so the gate logit depends on the order of its reduction, and a product
    /// that reduces in another order than the AR step's shows.
    @Test(
        "compiled shared expert: verify rows equal its one-row step bitwise",
        arguments: [DType.float16, .bfloat16], [2, 4, 8])
    func compiledSharedExpertRowsMatchOneRowStep(metadata: DType, rows: Int) throws {
        let k = 2560  // Flash-Next's hidden size
        let intermediate = 512
        MLXRandom.seed(407)
        func layer(_ outputs: Int, _ inputs: Int) -> QuantizedLinear {
            let (weight, scales, biases) = MLX.quantized(
                MLXRandom.normal([outputs, inputs]) * 0.02, groupSize: 64, bits: 8)
            return QuantizedLinear(
                weight: weight, scales: scales.asType(metadata), biases: biases?.asType(metadata),
                groupSize: 64, bits: 8)
        }
        let gate = layer(intermediate, k)
        let up = layer(intermediate, k)
        let down = layer(k, intermediate)
        let gateWeight = MLX.ones([1, k], dtype: .bfloat16)
        func shared(_ x: MLXArray) -> MLXArray? {
            metadata == .float16
                ? Qwen4ExpCompiledMoE.sharedExpertRowsF16Metadata(
                    x, gate: gate, up: up, down: down, gateBiases: gate.biases!,
                    upBiases: up.biases!, downBiases: down.biases!, sharedGateWeight: gateWeight)
                : Qwen4ExpCompiledMoE.sharedExpert(
                    x, gateWeight: gate.weight, gateScales: gate.scales, gateBiases: gate.biases!,
                    upWeight: up.weight, upScales: up.scales, upBiases: up.biases!,
                    downWeight: down.weight, downScales: down.scales, downBiases: down.biases!,
                    sharedGateWeight: gateWeight, groupSize: 64, bits: 8, mode: .affine)
        }
        for trial in 0 ..< 4 {
            var values = [Float](repeating: 1.0 / 1024, count: rows * k)
            for r in 0 ..< rows {
                values[r * k + (r * 613 + trial * 97) % (k / 2)] = 16384
                values[r * k + k / 2 + (r * 211 + trial * 59) % (k / 2)] = -16384
            }
            let window = MLXArray(values).reshaped(1, rows, k).asType(.bfloat16)
            let verified = try #require(
                FlashVerificationScope.withVerification(inputShape: [1, rows]) { shared(window) })
            for r in 0 ..< rows {
                let input = MLXArray(Array(values[(r * k) ..< ((r + 1) * k)])).reshaped(1, 1, k)
                    .asType(.bfloat16)
                let step = try #require(shared(input))
                let diff = abs(verified[0, r].asType(.float32) - step[0, 0].asType(.float32))
                    .max().item(Float.self)
                #expect(
                    diff == 0,
                    "\(metadata) rows \(rows) trial \(trial) row \(r): max |verify - step| = \(diff)"
                )
            }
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
