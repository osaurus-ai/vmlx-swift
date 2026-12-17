// BENCH_DSV41_ROWPARTS=1 — DeepSeek-V4.1 verify cost by row count, whole forward and per part (DSV4.1 JANGHT
// campaign, 2026-10-26; Swift side of the Python row-cost numbers: 1 row 36 ms, ~7-8 ms per extra row on m5-max).
//
// Loads the bundle as served (dSpark head attached unless BENCH_ROWPARTS_HEAD=0), prefills a ~1k-token prompt, then
// for each R in BENCH_ROWPARTS_ROWS (default 1,2,4,6):
//   forward  one R-token forward from an in-place checkpoint of the prefilled cache, with the dSpark verify capture
//            on (what a verify runs), restored after each repetition;
//   parts    the same projections over every layer on random rows, one eval per part: the mxfp8 attention
//            projections (wq_a, wq_b, wkv, wo_b), the mxfp8 shared expert (gate, up, down), and the routed experts
//            (R rows, top-k distinct random experts per row) through the layer's own routed module.
// Median of BENCH_ROWPARTS_REPS (default 7) after 2 warm-ups. Prints "[ROWPARTS] part=... rows=R ms=...".

import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXNN
import VMLXTokenizers

func runDSV41RowParts(modelPath: String) async throws {
    let env = ProcessInfo.processInfo.environment
    if let cacheMB = env["BENCH_ROWPARTS_CACHE_MB"].flatMap(Int.init) {
        MLX.Memory.cacheLimit = cacheMB * 1024 * 1024
    } else if ProcessInfo.processInfo.physicalMemory <= 140 * 1024 * 1024 * 1024 {
        MLX.Memory.cacheLimit = 256 * 1024 * 1024
    }
    let modelDir = URL(fileURLWithPath: modelPath)
    let reps = Int(env["BENCH_ROWPARTS_REPS"] ?? "7") ?? 7
    let rowsList = (env["BENCH_ROWPARTS_ROWS"] ?? "1,2,4,6").split(separator: ",").compactMap { Int($0) }
    let targetCtx = Int(env["BENCH_ROWPARTS_CTX"] ?? "1000") ?? 1000
    let context = try await MLXLMCommon.loadModel(
        from: modelDir, using: #huggingFaceTokenizerLoader(), loadConfiguration: .default)
    let model = context.model
    var session: (any DSparkDraftSession)?
    if env["BENCH_ROWPARTS_HEAD"] != "0", let target = model as? any DSparkSpeculativeModel,
        try target.attachDSparkDraft(directory: modelDir.appendingPathComponent("dspark"))
    {
        session = target.makeDSparkDraftSession()
    }
    guard let root = model as? Module else { return }
    var modules: [String: Module] = [:]
    for (name, module) in root.namedModules() { modules[name] = module }
    var layers = 0
    while modules["model.layers.\(layers).self_attn.wq_b"] != nil { layers += 1 }
    let topK = 6

    func median(_ body: () -> Void) -> Double {
        for _ in 0 ..< 2 { body() }
        var times: [Double] = []
        for _ in 0 ..< reps {
            let t0 = CFAbsoluteTimeGetCurrent()
            body()
            times.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
        }
        return times.sorted()[times.count / 2]
    }
    func report(_ part: String, _ rows: Int, _ ms: Double) {
        print(String(format: "[ROWPARTS] part=%@ rows=%d ms=%.2f", part, rows, ms))
    }
    func inputs(of module: Module) -> Int? {
        guard let q = module as? QuantizedLinear else { return (module as? Linear)?.weight.dim(1) }
        return q.scales.dim(-1) * q.groupSize
    }

    // Prefill (~targetCtx tokens of plain text) the way the iterator does.
    let unit = "The quick brown fox jumps over the lazy dog while the compiler checks every branch. "
    let repeats = max(1, targetCtx / 16)
    let text = String(repeating: unit, count: repeats)
    let promptTokens = context.tokenizer.encode(text: text)
    let cache = model.newCache(parameters: GenerateParameters())
    switch try model.prepare(
        LMInput(tokens: MLXArray(promptTokens.map { Int32($0) }).reshaped(1, -1)), cache: cache,
        windowSize: GenerateParameters().prefillStepSize)
    {
    case .tokens(let rest):
        // `prepare` returns the remainder flat; the model takes [1, L] (the iterator adds the batch axis).
        eval(model(LMInput.Text(tokens: rest.tokens.reshaped(1, -1)), cache: cache, state: nil).logits)
    case .logits(let out): eval(out.logits)
    }
    MLX.Memory.clearCache()
    print("[ROWPARTS] layers=\(layers) prompt=\(promptTokens.count) head=\(session != nil)")
    if let session {
        for w in [1, 3, 5] {
            report("draft_greedy", w, median {
                _ = session.draft(seed: 100, cache: cache, count: w)
            })
            report("draft_sampled", w, median {
                _ = session.draft(
                    seed: 100, cache: cache, count: w,
                    philoxSeed: 0x1234_5678_9abc_def0, firstPosition: 42, inverseTemperature: 1.0)
            })
        }
    }

    for rows in rowsList {
        let ids = MLXArray((0 ..< rows).map { Int32(100 + 37 * $0) }).reshaped(1, rows)
        // A restore hands the checkpoint's arrays back to the cache, so each repetition takes a fresh one.
        guard var checkpoint = SpeculativeCacheListCheckpoint(cache) else { break }
        let savedProfile = DeepseekV41PrefillProfile.active
        DeepseekV41PrefillProfile.active = false
        report("forward", rows, median {
            let capturing = session?.beginVerifyCapture(cache: cache) ?? false
            eval(model(LMInput.Text(tokens: ids), cache: cache, state: nil).logits)
            if capturing { session?.endVerifyCapture(cache: cache) }
            checkpoint.restore()
            checkpoint = SpeculativeCacheListCheckpoint(cache)!
        })
        // Forward-only (excluding checkpoint capture/restore and verify capture):
        do {
            for _ in 0 ..< 2 {
                eval(model(LMInput.Text(tokens: ids), cache: cache, state: nil).logits)
                checkpoint.restore()
                checkpoint = SpeculativeCacheListCheckpoint(cache)!
            }
            var times: [Double] = []
            for _ in 0 ..< reps {
                let t0 = CFAbsoluteTimeGetCurrent()
                eval(model(LMInput.Text(tokens: ids), cache: cache, state: nil).logits)
                times.append((CFAbsoluteTimeGetCurrent() - t0) * 1000)
                checkpoint.restore()
                checkpoint = SpeculativeCacheListCheckpoint(cache)!
            }
            report("forward_pure", rows, times.sorted()[times.count / 2])
        }
        if savedProfile {
            DeepseekV41PrefillProfile.active = true
            DeepseekV41PrefillProfile.reset()
            let capturing = session?.beginVerifyCapture(cache: cache) ?? false
            eval(model(LMInput.Text(tokens: ids), cache: cache, state: nil).logits)
            if capturing { session?.endVerifyCapture(cache: cache) }
            checkpoint.restore()
            checkpoint = SpeculativeCacheListCheckpoint(cache)!
            DeepseekV41PrefillProfile.active = false
            var byPart: [String: Double] = [:]
            for (k, v) in DeepseekV41PrefillProfile.seconds {
                let p = k.split(separator: "/").last.map(String.init) ?? k
                byPart[p, default: 0] += v * 1000.0
            }
            let total = byPart.values.reduce(0, +)
            print(String(format: "[ROWPARTS_PROF] rows=%d sum_ms=%.2f", rows, total))
            for (p, ms) in byPart.sorted(by: { $0.value > $1.value }) {
                print(String(format: "[ROWPARTS_PROF]   rows=%d %-18@ %.2f ms (%.1f%%)", rows, p as NSString, ms, 100 * ms / max(total, 1e-6)))
            }
        }
        DeepseekV41PrefillProfile.active = savedProfile
        for name in ["wq_a", "wq_b", "wkv", "wo_b"] {
            let mods = (0 ..< layers).compactMap { modules["model.layers.\($0).self_attn.\(name)"] as? UnaryLayer }
            guard let first = mods.first as? Module, let k = inputs(of: first) else { continue }
            let x = MLXRandom.normal([1, rows, k]).asType(.bfloat16)
            report(name, rows, median { eval(mods.map { $0(x) }) })
        }
        let woAs = (0 ..< layers).compactMap { modules["model.layers.\($0).self_attn.wo_a"] as? QuantizedLinear }
        if let first = woAs.first {
            let k = first.scales.dim(-1) * first.groupSize
            let oGroups = max(1, first.weight.dim(0) / 1024)
            let oLora = first.weight.dim(0) / oGroups
            let x = MLXRandom.normal([oGroups, rows, k]).asType(.bfloat16)
            let prepped = woAs.map { q in
                (
                    q.weight.reshaped(oGroups, oLora, -1),
                    q.scales.reshaped(oGroups, oLora, -1),
                    q.biases?.reshaped(oGroups, oLora, -1),
                    q.groupSize, q.bits, q.mode
                )
            }
            report("wo_a_mlx", rows, median {
                eval(prepped.map { w, s, b, gs, bits, mode in
                    MLX.quantizedMM(x, w, scales: s, biases: b, transpose: true, groupSize: gs, bits: bits, mode: mode)
                })
            })
        }
        if let head = modules["lm_head"] as? Linear, let k = inputs(of: head) {
            let x = MLXRandom.normal([1, rows, k]).asType(.bfloat16)
            report("lm_head_bf16", rows, median { eval(head(x)) })
            report("lm_head_fp32", rows, median { eval(head(x.asType(.float32))) })
            report("lm_head_opt", rows, median { eval(DeepseekV4Math.lmHeadFp32(x, lmHead: head)) })
        }
        if rows == 6, let sampling = DSparkSampling(temperature: 1.0, topP: 1.0, topK: 0, minP: 0, seed: 42) {
            let logits = MLXRandom.normal([rows, 129280]).asType(.float32)
            eval(logits)
            report("sample_pick_unfilt", rows, median {
                eval(sampling.pick(logits, firstPosition: 25601, noise: nil))
            })
            let noise = sampling.noise(first: 25601, count: rows, vocab: 129280)
            eval(noise)
            report("sample_pick_legacy", rows, median {
                eval(sampling.pick(logits, noise: noise))
            })
        }
        let shared = (0 ..< layers).compactMap { modules["model.layers.\($0).mlp.shared_experts"] as? UnaryLayer }
        if let first = modules["model.layers.0.mlp.shared_experts.gate_proj"], let k = inputs(of: first) {
            let x = MLXRandom.normal([1, rows, k]).asType(.bfloat16)
            report("shared", rows, median { eval(shared.map { $0(x) }) })
        }
        let routed = (0 ..< layers).compactMap {
            modules["model.layers.\($0).mlp.switch_mlp"] as? any WeightedRoutedExpertLayer
        }
        if !routed.isEmpty, let k = modules["model.layers.0.mlp.shared_experts.gate_proj"].flatMap(inputs(of:)) {
            let x = MLXRandom.normal([1, rows, k]).asType(.bfloat16) * 0.5
            // Distinct experts across rows: row r takes 6r ..< 6r + 6, spread.
            let idx = MLXArray((0 ..< rows * topK).map { Int32(($0 * 41) % 384) }).reshaped(1, rows, topK)
            let scores = MLXArray.ones([1, rows, topK], dtype: .float32) / Float(topK)
            report("routed_distinct", rows, median { eval(routed.map { $0.callRouted(x, indices: idx, scores: scores) }) })
            // Realistic ~50% shared experts across consecutive verify tokens:
            let idxShared = MLXArray((0 ..< rows).flatMap { r in
                (0 ..< topK).map { s in Int32(s < 3 ? (s * 41 + 7) % 384 : ((r * topK + s) * 41) % 384) }
            }).reshaped(1, rows, topK)
            report("routed_shared50", rows, median { eval(routed.map { $0.callRouted(x, indices: idxShared, scores: scores) }) })
        }
        if rows == 6, let session, let target = model as? any DSparkSpeculativeModel {
            // Measure in-place commitVerifiedPrefix (keep=3) + subsequent eval cost!
            report("fwd_plus_commit3", rows, median {
                let capturing = session.beginVerifyCapture(cache: cache)
                let out = model(LMInput.Text(tokens: ids), cache: cache, state: nil).logits
                eval(out)
                if capturing {
                    _ = session.commitVerifiedPrefix(cache: cache, checkpoint: checkpoint, keep: 3)
                    session.endVerifyCapture(cache: cache)
                    eval(cache.flatMap { $0.innerState() })
                }
                checkpoint.restore()
                checkpoint = SpeculativeCacheListCheckpoint(cache)!
            })
            _ = target
        }
    }
}
