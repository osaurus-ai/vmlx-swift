// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import VMLXJinja
import MLX
import Testing
@testable import MLXLLM
@testable import MLXLMCommon

@Suite("No hidden reasoning close bias")
struct NoHiddenReasoningCloseBiasFocusedTests {
    @Test("decode does not bias or force reasoning close tokens")
    func decodeDoesNotBiasOrForceReasoningCloseTokens() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)

        #expect(!evaluate.contains("ReasoningCloseBiasConfig"))
        #expect(!evaluate.contains("ReasoningCloseBiasProcessor"))
        #expect(!evaluate.contains("reasoningCloseBias"))
        #expect(!evaluate.contains("forceAfterTokens"))
        #expect(!evaluate.contains("parametersWithAutomaticReasoningCloseBias"))
        #expect(!evaluate.contains("_parametersWithAutomaticReasoningCloseBias"))
        #expect(!evaluate.contains("_specialTokenID(\"</think>\", tokenizer: tokenizer)"))
        #expect(!evaluate.contains("reasoningCloseBias active"))
        #expect(!engine.contains("parametersWithAutomaticReasoningCloseBias"))
        #expect(!engine.contains("_parametersWithAutomaticReasoningCloseBias"))

        // The explicit ceiling added for the DSV4 runaway must stay explicit.
        // These assertions are what keep `ReasoningBudget` on the right side
        // of the rule above: it may exist, but it may never arm itself.
        let budget = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/ReasoningBudget.swift"),
            encoding: .utf8)
        #expect(evaluate.contains("public var reasoningBudgetTokens: Int? = nil"))
        #expect(evaluate.contains("public var reasoningBudgetCloseTokenID: Int? = nil"))
        // Armed from one place, and only through the opt-in entry point.
        #expect(engine.contains("ReasoningBudget.armIfNeeded("))
        // The opt-in gate: no environment variable, no budget.
        #expect(budget.contains("VMLX_REASONING_BUDGET"))
        #expect(budget.contains("guard let budget = configuredTokenCount else { return nil }"))
        // No self-arming variant may be introduced alongside it. Targets
        // declarations, not prose, so the doc comment explaining WHY there is
        // no automatic variant does not trip its own guard.
        #expect(!budget.contains("func automatic"))
        #expect(!budget.contains("var automatic"))
        #expect(!engine.contains("ReasoningBudget.automatic"))
    }

    @Test("sampling applies temperature before probability filters")
    func samplingAppliesTemperatureBeforeProbabilityFilters() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)

        #expect(evaluate.contains("Temperature is applied before probability filters"))
        #expect(evaluate.contains("var logprobs = logSoftmax(logits * (1 / temp))"))
        // The draw lives inside the request-owned RNG wrapper; a bare return
        // spelling is not part of the temperature/filter-order contract.
        #expect(evaluate.contains("categorical(logprobs)"))
        #expect(!evaluate.contains("return categorical(logprobs * (1 / temp))"))
        #expect(evaluate.contains("var logprobs = logSoftmax(logits * (1 / MLXArray(temperature)))"))
        #expect(evaluate.contains("return softmax(logprobs, axis: -1, precise: true)"))
        #expect(!evaluate.contains("return softmax(logprobs * (1 / MLXArray(temperature))"))
    }

    @Test(
        "ordinary and speculative sampling scale before nucleus filtering",
        arguments: [[3], [1, 3], [1, 1, 3]], [0, 2])
    func temperatureFilterDistributionsAndDraws(shape: [Int], topK: Int) throws {
        try FocusedMLXTestSupport.withLock {
            for dtype in [DType.float32, DType.bfloat16] {
                let logits = MLX.log(MLXArray([Float(0.5), 0.3, 0.2]))
                    .asType(dtype).reshaped(shape)
                // Exercise the public speculative API with the same ranks as
                // the ordinary sampler; retain singleton axes through filtering.
                let nativeLogits = logits
                let parameters = GenerateParameters(
                    temperature: 0.5, topP: 0.6, topK: topK, randomSeed: 42)
                let ordinary = parameters.sampler()
                let speculative = SpeculativeSamplingController(parameters: parameters)
                let oneHot = MLXArray([Float(1), 0, 0])
                let filtered = TopPSampler(
                    temperature: 0.5, topP: 0.6, topK: topK, randomSeed: 42
                )
                .filteredLogprobs(logits)
                let ordinaryProbabilities = softmax(filtered, axis: -1, precise: true).reshaped(-1)
                let speculativeProbabilities = speculative.probabilities(logits: nativeLogits)
                    .reshaped(
                        -1)
                #expect(MLX.max(abs(ordinaryProbabilities - oneHot)).item(Float.self) < 0.00001)
                #expect(MLX.max(abs(speculativeProbabilities - oneHot)).item(Float.self) < 0.00001)
                for _ in 0 ..< 64 {
                    #expect(ordinary.sample(logits: logits).item(Int.self) == 0)
                    #expect(speculative.sample(logits: nativeLogits).token.item(Int.self) == 0)
                }

                // At T=1 the same nucleus retains two tokens. Filtering before
                // scaling at T=0.5 would incorrectly retain these two as well.
                let host = logits.asType(.float32).reshaped(-1).asArray(Float.self)
                let first = Foundation.exp(Double(host[0]))
                let second = Foundation.exp(Double(host[1]))
                let neutralExpected = MLXArray([
                    Float(first / (first + second)), Float(second / (first + second)), 0,
                ])
                let neutralParameters = GenerateParameters(
                    temperature: 1, topP: 0.6, topK: topK, randomSeed: 42)
                let neutral = neutralParameters.sampler()
                let neutralSpeculative = SpeculativeSamplingController(
                    parameters: neutralParameters)
                let neutralProbabilities = neutralSpeculative.probabilities(logits: nativeLogits)
                    .reshaped(-1)
                #expect(
                    MLX.max(abs(neutralProbabilities - neutralExpected)).item(Float.self) < 0.00001)
                var neutralTokens = Set<Int>()
                for _ in 0 ..< 64 {
                    neutralTokens.insert(neutral.sample(logits: logits).item(Int.self))
                }
                #expect(neutralTokens == Set([0, 1]))

                // Independent host calculation verifies the temperature itself
                // without a nucleus or top-k filter to collapse the distribution.
                let weights = host.map { Foundation.exp(Double($0) / 0.5) }
                let total = weights.reduce(0, +)
                let expected = MLXArray(weights.map { Float($0 / total) })
                let unfiltered = SpeculativeSamplingController(
                    parameters: GenerateParameters(
                        temperature: 0.5, randomSeed: 42)
                ).probabilities(logits: logits).reshaped(-1)
                #expect(MLX.max(abs(unfiltered - expected)).item(Float.self) < 0.00001)
            }
        }
    }

    @Test(
        "speculative filters preserve distinct rows and last-axis masks",
        arguments: [[3, 5], [1, 3, 5], [3, 1, 5]])
    func speculativeFiltersPreserveDistinctRows(shape: [Int]) {
        FocusedMLXTestSupport.withLock {
            let weights: [Float] = [
                0.8, 0.15, 0.03, 0.01, 0.01,
                0.1, 0.6, 0.2, 0.08, 0.02,
                0.4, 0.35, 0.1, 0.09, 0.06,
            ]
            for dtype in [DType.float32, DType.bfloat16] {
                let logits = MLX.log(MLXArray(weights)).asType(dtype).reshaped(shape)
                let host = logits.asType(.float32).reshaped(-1).asArray(Float.self)
                var expected: [Float] = []
                for row in 0 ..< 3 {
                    let scaled = host[(row * 5) ..< ((row + 1) * 5)].map { Double($0) / 0.75 }
                    let maximum = scaled.max()!
                    let mass = scaled.map { Foundation.exp($0 - maximum) }
                    let total = mass.reduce(0, +)
                    let probabilities = mass.map { $0 / total }
                    let ordered = probabilities.indices.sorted {
                        probabilities[$0] > probabilities[$1]
                    }
                    var kept = [Double](repeating: 0, count: 5)
                    var prefixMass: Double = 0
                    for (rank, id) in ordered.enumerated() {
                        let inNucleus = prefixMass < 0.9
                        prefixMass += probabilities[id]
                        if inNucleus, rank < 2,
                            probabilities[id] >= probabilities[ordered[0]] * 0.75
                        {
                            kept[id] = probabilities[id]
                        }
                    }
                    let keptMass = kept.reduce(0, +)
                    #expect(keptMass > 0)
                    expected += kept.map { Float($0 / keptMass) }
                }
                let controller = SpeculativeSamplingController(
                    parameters: GenerateParameters(
                        temperature: 0.75, topP: 0.9, topK: 2, minP: 0.75, randomSeed: 7))
                let actual = controller.probabilities(logits: logits)
                #expect(actual.shape == shape)
                #expect(
                    MLX.max(abs(actual.reshaped(-1) - MLXArray(expected))).item(Float.self)
                        < 0.00001)
                let sampled = controller.sample(logits: logits).token
                #expect(sampled.shape == Array(shape.dropLast()))
                let ids = sampled.asType(.int32).reshaped(-1).asArray(Int32.self)
                #expect(ids.count == 3)
                for (row, id) in ids.enumerated() {
                    #expect(id >= 0 && id < 5)
                    if id >= 0, id < 5 { #expect(expected[row * 5 + Int(id)] > 0) }
                }
            }
        }
    }

    @Test(
        "speculative acceptance and residual correction accept singleton row ranks",
        arguments: [[3], [1, 3], [1, 1, 3]])
    func speculativeAcceptancePreservesSingletonRows(shape: [Int]) throws {
        try FocusedMLXTestSupport.withLock {
            let controller = SpeculativeSamplingController(
                parameters: GenerateParameters(
                    temperature: 1, randomSeed: 7))
            let same = MLXArray([Float(0.1), 0.7, 0.2]).reshaped(shape)
            let accepted = controller.acceptOrCorrect(
                draftToken: MLXArray([Int32(1)]), targetProbabilities: same,
                draftProbabilities: same, acceptanceRoll: { 0.99 })
            #expect(accepted.accepted && accepted.acceptanceProbability == 1)
            #expect(accepted.correction == nil)
            let target = MLXArray([Float(0.1), 0.2, 0.7]).reshaped(shape)
            let draft = MLXArray([Float(0.7), 0.2, 0.1]).reshaped(shape)
            let rejected = controller.acceptOrCorrect(
                draftToken: MLXArray([Int32(0)]), targetProbabilities: target,
                draftProbabilities: draft, acceptanceRoll: { 0.99 })
            #expect(!rejected.accepted)
            #expect(abs(rejected.acceptanceProbability - Float(1.0 / 7.0)) < 0.000001)
            let correction = try #require(rejected.correction)
            #expect(correction.size == 1 && correction.item(Int.self) == 2)
        }
    }

    @Test("Nemotron Omni image preprocessing uses dynamic source grid")
    func nemotronOmniImagePreprocessingUsesDynamicSourceGrid() throws {
        let model = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXVLM/Models/NemotronHOmni/NemotronHOmni.swift"),
            encoding: .utf8)
        let preprocessors = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXVLM/Models/NemotronHOmni/Preprocessors.swift"),
            encoding: .utf8)

        #expect(model.contains("let gridH = pixelValues.dim(2) / config.visionPatchSize"))
        #expect(model.contains("let gridW = pixelValues.dim(3) / config.visionPatchSize"))
        #expect(model.contains("gridH * gridW == P"))
        #expect(!model.contains("RADIO patch count must be a perfect square"))
        #expect(!model.contains("let side = Int(Double(P).squareRoot())"))
        #expect(model.contains("minNumPatches"))
        #expect(model.contains("maxNumPatches"))
        #expect(model.contains("maxModelLen"))
        // Per-image dims, not one shape reused for the whole batch. The
        // earlier form (`tokenCounts.map { _ in THW(1, pixels.dim(2), ...) }`)
        // could only describe a batch whose images all shared a resolution.
        #expect(model.contains("dims.map { THW(1, $0.h, $0.w) }"))
        #expect(model.contains("totalImageTokens = tokenCounts.reduce(0, +)"))

        #expect(preprocessors.contains("private func nemotronOmniSourceTargetPatches("))
        #expect(preprocessors.contains("tokensAvailable: Int"))
        #expect(preprocessors.contains("private func rasterizeImage("))
        #expect(preprocessors.contains("width: Int"))
        #expect(preprocessors.contains("height: Int"))
        // The signature carries per-image dims alongside the token counts,
        // which is what lets a batch mix resolutions.
        #expect(
            preprocessors.contains(
                "throws -> (pixelValues: MLXArray, tokenCounts: [Int], dims: [(h: Int, w: Int)])"))
        // Mixed dynamic resolutions are SUPPORTED now, so the old refusal must
        // be gone. Asserting its absence keeps the capability from silently
        // regressing back into a thrown error.
        #expect(
            !preprocessors.contains(
                "Nemotron Omni image batches with mixed dynamic resolutions are not yet supported"))
        #expect(!preprocessors.contains("rasterizeTile("))
    }

    @Test("RunBench gates do not count reasoning-only output as visible")
    func runBenchGatesDoNotCountReasoningOnlyOutputAsVisible() throws {
        // The retired cold-tier regression driver was removed with its APIs.
        // RunBench now builds the directory's current Swift sources: inventory
        // them all instead of pinning this guard to a deleted driver.
        let root = FocusedMLXTestSupport.sourceURL("RunBench")
        let enumerator = try #require(
            FileManager.default.enumerator(
                at: root, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]))
        let files = enumerator.compactMap { $0 as? URL }
            .filter { $0.pathExtension == "swift" }
            .sorted { $0.path < $1.path }
        #expect(!files.isEmpty)
        #expect(
            Set(files.map(\.lastPathComponent)).isSuperset(of: [
                "Bench.swift", "StabilityBench.swift", "VLBench.swift", "OmniBench.swift",
            ]))
        for file in files {
            let source = try String(contentsOf: file, encoding: .utf8)
            #expect(!source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            #expect(!source.contains("text.isEmpty ? reasoning : text"))
            #expect(!source.contains("visible.isEmpty ? reasoning : visible"))
            #expect(!source.contains("visible.isEmpty ? r.reasoning : visible"))
            #expect(!source.contains("r.text.isEmpty ? r.reasoning : r.text"))
            #expect(!source.contains("visible.isEmpty ? reasoning.trimmingCharacters"))
            #expect(!source.contains("reasoning.isEmpty ? r.text : r.reasoning"))
            #expect(!source.contains("r1.reasoning.isEmpty ? r1.text : r1.reasoning"))
            #expect(!source.contains("r2.reasoning.isEmpty ? r2.text : r2.reasoning"))
            #expect(!source.contains("a.reasoning.isEmpty ? a.text : a.reasoning"))
            #expect(!source.contains("b.reasoning.isEmpty ? b.text : b.reasoning"))
            #expect(!source.contains("let combined = text + reasoning"))
            #expect(!source.contains("(text + reasoning).count"))
            #expect(!source.contains("(text + reasoning).isEmpty"))
            #expect(
                !source.contains(
                    "var p = GenerateParameters(maxTokens: maxNewTokens, temperature: 0)"))
        }

        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"), encoding: .utf8)
        #expect(bench.contains("Reasoning-only output is a"))
        let stability = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/StabilityBench.swift"),
            encoding: .utf8)
        #expect(stability.contains("empty visible output"))
    }

    @Test("VL media-salt proof reports token rate and peak memory gate")
    func vlMediaSaltProofReportsTokenRateAndPeakMemoryGate() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/VLBench.swift"), encoding: .utf8)

        #expect(source.contains("mediaSalt memory pre-load"))
        #expect(source.contains("mediaSalt memory post-load"))
        #expect(source.contains("mediaSalt memory peak"))
        #expect(source.contains("mediaSalt gate:"))
        #expect(source.contains("mediaSalt gate failed"))
        #expect(source.contains("peakDelta > modelMiB"))
        #expect(source.contains("Turn 1 (store): generated %d tokens at %.2f tok/s"))
    }

    @Test("VL batch chat reports peak memory gate")
    func vlBatchChatReportsPeakMemoryGate() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/VLBench.swift"), encoding: .utf8)

        #expect(source.contains("VL batch memory pre-load"))
        #expect(source.contains("VL batch memory post-load"))
        #expect(source.contains("VL batch memory peak"))
        #expect(source.contains("VL batch gate:"))
        #expect(source.contains("VL batch gate failed"))
        #expect(source.contains("batchPeakDelta > modelMiB"))
    }

    @Test("live model matrix exits nonzero when rows fail")
    func liveModelMatrixExitsNonzeroWhenRowsFail() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("scripts/vmlx-live-model-matrix.sh"),
            encoding: .utf8)

        #expect(source.contains("grep -q $'\\tfail:'"))
        #expect(source.contains("matrix completed with failing rows"))
        #expect(source.contains("exit 1"))
        #expect(source.contains("bundle-derived"))
        #expect(source.contains("sampler_defaults"))
        #expect(source.contains("fail:missing-bundle-sampler-defaults-would-use-engine-fallback"))
        #expect(source.contains("missing bundle sampler defaults are failing evidence"))
        #expect(source.contains("assert_runbench_fresh"))
        #expect(source.contains("VMLX_MATRIX_ALLOW_STALE_RUNBENCH"))
        #expect(source.contains("Matrix live proof must not reuse a stale RunBench binary"))
        #expect(source.contains("-newer \"$binary\""))
        #expect(source.contains("assert_live_lane_clear"))
        #expect(source.contains("VMLX_RUNBENCH_LOCK_DIR"))
        #expect(source.contains("VMLX_MATRIX_ALLOW_ACTIVE_RUNBENCH"))
        #expect(source.contains("Refusing to start matrix while another RunBench live row is active"))
        #expect(source.contains("Removing stale RunBench lock before matrix start"))
    }

    /// The reasoning state must be captured in the window BETWEEN the detokenizer
    /// flush and `ReasoningParser.flush()`, and reported from that capture.
    ///
    /// This test used to require the read to happen before `onGenerationEnd` — which
    /// protected the right invariant (`flush()` ends by clearing `insideReasoning`,
    /// so reading afterwards would erase the trapped-thinking signal) but at the
    /// wrong point. The detokenizer withholds a 24-character tail, so a close marker
    /// short enough to sit inside it is still unparsed when the loop ends:
    /// `</think:opensource>` is 20 characters and hides completely, which made
    /// Hunyuan v3 report "thinking didn't close" on streams that closed cleanly.
    ///
    /// Both edges matter, so the capture lives inside `onGenerationEnd`: after the
    /// held-back tail has gone through the parser, before `flush()` clears it.
    @Test("terminal info snapshots unclosed reasoning between the two flushes")
    func terminalInfoSnapshotsUnclosedReasoningBetweenTheTwoFlushes() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)

        guard
            let read = evaluate.range(
                of: "let unclosedReasoning = handler.unclosedReasoning"),
            let flush = evaluate.range(
                of: "handler.onGenerationEnd(emit: continuation.yield)")
        else {
            Issue.record("Evaluate.swift missing unclosed reasoning read or terminal flush")
            return
        }

        // The public read now happens AFTER the flush, because the flush is what
        // pushes the detokenizer's held tail through the parser.
        #expect(flush.lowerBound < read.lowerBound)

        // ...and the value it reads is the snapshot taken inside that flush, before
        // the parser flush clears the flag.
        guard
            let detokFlush = evaluate.range(
                of: "if let chunk = detokenizer.flush(), !dispatch(chunk, emit: emit) {"),
            let capture = evaluate.range(
                of: "terminalInsideReasoning = reasoningParser?.isInsideReasoning ?? false"),
            let parserFlush = evaluate.range(
                of: "for segment in parser.flush() {", range: capture.upperBound ..< evaluate.endIndex)
        else {
            Issue.record("Evaluate.swift missing the terminal reasoning-state capture window")
            return
        }
        #expect(detokFlush.lowerBound < capture.lowerBound)
        #expect(capture.lowerBound < parserFlush.lowerBound)

        #expect(evaluate.contains("unclosedReasoning: unclosedReasoning"))
        #expect(evaluate.contains("var unclosedReasoning: Bool { get }"))
        #expect(
            evaluate.contains(
                "terminalInsideReasoning ?? (reasoningParser?.isInsideReasoning ?? false)"))
    }

    @Test("growing chat cache probe distinguishes unsafe template divergence")
    func growingChatCacheProbeDistinguishesUnsafeTemplateDivergence() throws {
        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"),
            encoding: .utf8)
        let tokenizer = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Tokenizer.swift"),
            encoding: .utf8)
        let input = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/LanguageModel.swift"),
            encoding: .utf8)
        let processor = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/ModelContainer.swift"),
            encoding: .utf8)
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)

        #expect(bench.contains("Native turn-2 common prefix"))
        #expect(bench.contains("Native turn-2 diverged before prompt boundary"))
        #expect(bench.contains("stored prompt window"))
        #expect(bench.contains("turn-2 prompt window"))
        #expect(bench.contains(
            "native turn-2 chat template diverged from the cached turn-1 generation prompt"))
        #expect(bench.contains(
            "native turn-2 chat template matched the prompt boundary but diverged before the raw post-answer boundary"))
        #expect(tokenizer.contains("GenerationPromptControllableTokenizer"))
        #expect(input.contains("cachePrefixTokenCounts"))
        #expect(processor.contains("addGenerationPrompt: false"))
        #expect(engine.contains(": \"history-boundary\")"))
        #expect(!engine.contains("effectivePrefillWindow("))
        #expect(!evaluate.contains("effectivePrefillWindow("))
        #expect(evaluate.contains("cacheSnapshotForBoundary("))
        #expect(evaluate.contains("model.prepare("))
    }

    @Test("growing chat verifier failures exit instead of crashing async main")
    func growingChatVerifierFailuresExitInsteadOfCrashingAsyncMain() throws {
        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"),
            encoding: .utf8)
        guard let envCheck = bench.range(
            of: "if (env[\"BENCH_GROWING_CHAT_CACHE\"] ?? \"0\") == \"1\""),
              let nextCheck = bench.range(
                of: "if (env[\"BENCH_BATCH_TQ_B2\"] ?? \"0\") == \"1\"",
                range: envCheck.upperBound..<bench.endIndex)
        else {
            Issue.record("Could not locate BENCH_GROWING_CHAT_CACHE dispatch block")
            return
        }

        let block = String(bench[envCheck.lowerBound..<nextCheck.lowerBound])
        #expect(block.contains("exit(benchFailureExitCode(for: error))"))
        #expect(!block.contains("throw error"))
    }

    @Test("history-boundary rederive feeds remaining tokens batch-first")
    func historyBoundaryRederiveUsesBatchFirstRemainingTokens() throws {
        let engine = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL(
                "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift"),
            encoding: .utf8)
        guard let start = engine.range(of: "func boundarySnapshot(tokens: [Int]"),
              let end = engine.range(
                of: "storeCacheEntry(",
                range: start.upperBound..<engine.endIndex)
        else {
            Issue.record("Could not locate BatchEngine.finishSlot boundarySnapshot helper")
            return
        }

        let helper = String(engine[start.lowerBound..<end.lowerBound])
        #expect(
            helper.contains("context.model(")
                && helper.contains("remaining[text: .newAxis]")
                && helper.contains("cache: cache")
                && helper.contains("state: nil"),
            "BatchEngine boundarySnapshot must feed rederived remaining tokens as [1,T], not 1D, or ZAYA CCA cache-on rows reach a 2D activation and trap in transposed(0,2,1).")
        #expect(!helper.contains("context.model(remaining, cache: cache, state: nil)"))
    }

    @Test("TokenIterator history-boundary rederive feeds remaining tokens batch-first")
    func tokenIteratorHistoryBoundaryRederiveUsesBatchFirstRemainingTokens() throws {
        let evaluate = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXLMCommon/Evaluate.swift"),
            encoding: .utf8)
        guard let start = evaluate.range(of: "private func cacheSnapshotForBoundary("),
              let end = evaluate.range(
                of: "\n    }\n}\n",  // the end of the helper, which is TokenIterator's last member
                range: start.upperBound..<evaluate.endIndex)
        else {
            Issue.record("Could not locate TokenIterator cacheSnapshotForBoundary helper")
            return
        }

        let helper = String(evaluate[start.lowerBound..<end.lowerBound])
        #expect(
            helper.contains("model(remaining[text: .newAxis], cache: cache, state: nil)")
                || (helper.contains("model(")
                    && helper.contains("remaining[text: .newAxis]")
                    && helper.contains("cache: cache")
                    && helper.contains("state: nil")),
            "TokenIterator cacheSnapshotForBoundary must feed rederived remaining tokens as [1,T], not 1D, or solo cache-on ZAYA rows trap in transposed(0,2,1).")
        #expect(!helper.contains("model(remaining, cache: cache, state: nil)"))
    }
}

@Suite("Harmony parser focused contracts")
struct HarmonyParserFocusedTests {
    @Test("Gemma4 harmony envelope routes reasoning and leaves clean content")
    func gemma4HarmonyEnvelopeRoutesReasoning() {
        var parser = ReasoningParser.fromCapabilityName("gemma4")
        var segments: [ReasoningSegment] = []
        for chunk in chunked("pre<|channel>thought\ninner<channel|>answer", by: 4) {
            segments.append(contentsOf: parser?.feed(chunk) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning == "inner")
        #expect(content == "preanswer")
        #expect(!content.contains("<|channel>"))
        #expect(!content.contains("<channel|>"))
    }

    @Test("GPT-OSS harmony analysis/final channels split reasoning and content")
    func gptOSSHarmonyAnalysisFinalSplit() {
        var parser = ReasoningParser.fromCapabilityName("harmony")
        let stream =
            "<|start|>assistant<|channel|>analysis<|message|>2+2=4<|end|>"
            + "<|start|>assistant<|channel|>final<|message|>4<|return|>"
        var segments: [ReasoningSegment] = []
        for chunk in chunked(stream, by: 7) {
            segments.append(contentsOf: parser?.feed(chunk) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning == "2+2=4")
        #expect(content == "4")
        #expect(!content.contains("<|channel|>"))
        #expect(!content.contains("<|message|>"))
        #expect(!content.contains("<|return|>"))
        #expect(!reasoning.contains("<|channel|>"))
        #expect(!reasoning.contains("<|message|>"))
        #expect(!reasoning.contains("<|end|>"))
    }

    @Test("Harmony parser survives one-character token fragmentation")
    func harmonyParserSurvivesOneCharacterFragments() {
        var parser = ReasoningParser.fromCapabilityName("harmony")
        let stream =
            "lead"
            + "<|start|>assistant<|channel|>analysis<|message|>hidden<|end|>"
            + "<|start|>assistant<|channel|>final<|message|>visible<|return|>"
            + "<|channel>thought\nextra<channel|>tail"
        var segments: [ReasoningSegment] = []
        for scalar in stream {
            segments.append(contentsOf: parser?.feed(String(scalar)) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning == "hiddenextra")
        #expect(content == "leadvisibletail")
        for marker in [
            "<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>",
            "<|channel>", "<channel|>",
        ] {
            #expect(!reasoning.contains(marker))
            #expect(!content.contains(marker))
        }
    }

    @Test("Harmony parser strips stray control tokens from visible free text")
    func harmonyParserStripsStrayControlTokens() {
        var parser = ReasoningParser.fromCapabilityName("harmony")
        let stream = "visible<|message|>tail<|channel|>final"
        var segments: [ReasoningSegment] = []
        for scalar in stream {
            segments.append(contentsOf: parser?.feed(String(scalar)) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning.isEmpty)
        #expect(content == "visibletailfinal")
        for marker in ["<|channel|>", "<|message|>"] {
            #expect(!content.contains(marker))
        }
    }

    @Test("Harmony prompt-tail parser preserves GPT-OSS channel stripping")
    func harmonyForPromptPreservesGPTOSSChannelStripping() {
        var parser = ReasoningParser.forPrompt(
            stampName: "gpt_oss_120b",
            promptTail: "<|start|>assistant")
        let stream =
            "<|start|>assistant<|channel|>analysis<|message|>hidden-plan<|end|>"
            + "<|start|>assistant<|channel|>final<|message|>visible answer<|return|>"
        var segments: [ReasoningSegment] = []
        for chunk in chunked(stream, by: 3) {
            segments.append(contentsOf: parser?.feed(chunk) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning == "hidden-plan")
        #expect(content == "visible answer")
        for marker in ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>"] {
            #expect(!reasoning.contains(marker))
            #expect(!content.contains(marker))
        }
    }

    @Test("Gemma4 prompt-tail open harmony channel routes first bytes to reasoning")
    func gemma4PromptTailOpenHarmonyChannelRoutesFirstBytesToReasoning() {
        var parser = ReasoningParser.forPrompt(
            stampName: "gemma4",
            promptTail: "<start_of_turn>model\n<|channel>thought\n")
        var segments: [ReasoningSegment] = []
        for chunk in chunked("hidden plan<channel|>visible answer", by: 5) {
            segments.append(contentsOf: parser?.feed(chunk) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning == "hidden plan")
        #expect(content == "visible answer")
        #expect(!reasoning.contains("thought"))
        #expect(!content.contains("thought"))
    }

    @Test("Gemma4 prompt-tail partial harmony channel name does not leak thought")
    func gemma4PromptTailPartialHarmonyChannelNameDoesNotLeakThought() {
        var parser = ReasoningParser.forPrompt(
            stampName: "gemma4",
            promptTail: "<start_of_turn>model\n<|channel>tho")
        var segments: [ReasoningSegment] = []
        for chunk in chunked("ught\nhidden plan<channel|>visible answer", by: 3) {
            segments.append(contentsOf: parser?.feed(chunk) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning == "hidden plan")
        #expect(content == "visible answer")
        #expect(!reasoning.contains("thought"))
        #expect(!content.contains("thought"))
    }

    @Test("GPT-OSS model types resolve to Harmony, not think XML")
    func gptOSSModelTypesResolveToHarmony() {
        for modelType in ["gpt_oss", "gpt_oss_20b", "gpt_oss_120b", "GPT_OSS"] {
            #expect(reasoningStampFromModelType(modelType) == "harmony")
            #expect(ReasoningParser.fromCapabilityName(reasoningStampFromModelType(modelType)) != nil)
        }
    }

    @Test("GLM reasoning boundary stays explicit")
    func glmReasoningBoundary() {
        #expect(reasoningStampFromModelType("glm4") == "none")
        #expect(ToolCallFormat.fromCapabilityName("glm4") == .glm4)

        for modelType in ["glm4_moe", "glm4_moe_lite", "glm5", "glm5_air"] {
            #expect(reasoningStampFromModelType(modelType) == "think_xml")
            #expect(ReasoningParser.fromCapabilityName(reasoningStampFromModelType(modelType)) != nil)
            #expect(ToolCallFormat.fromCapabilityName(modelType) == .glm4)
        }
    }

    @Test("Gemma4 harmony reasoning followed by tool call does not leak markers")
    func gemma4HarmonyThenToolCallDoesNotLeak() {
        var parser = ReasoningParser.fromCapabilityName("gemma4")
        let tools = ToolCallProcessor(format: .gemma4)
        let stream =
            "<|channel>thought\nNeed weather.<channel|>"
            + "<|tool_call>call:get_weather{location:<|\"|>Tokyo<|\"|>}<tool_call|>"
            + "Done."
        var visible = ""
        var reasoning = ""

        for chunk in chunked(stream, by: 5) {
            for segment in parser?.feed(chunk) ?? [] {
                switch segment {
                case .reasoning(let text):
                    reasoning += text
                case .content(let text):
                    visible += tools.processChunk(text) ?? ""
                }
            }
        }
        for segment in parser?.flush() ?? [] {
            switch segment {
            case .reasoning(let text):
                reasoning += text
            case .content(let text):
                visible += tools.processChunk(text) ?? ""
            }
        }
        visible += tools.processEOS() ?? ""

        #expect(reasoning == "Need weather.")
        #expect(visible == "Done.")
        #expect(tools.toolCalls.count == 1)
        #expect(tools.toolCalls.first?.function.name == "get_weather")
        #expect(tools.toolCalls.first?.function.arguments["location"] == .string("Tokyo"))
        #expect(!visible.contains("<|channel>"))
        #expect(!visible.contains("<|tool_call>"))
    }

    @Test("Gemma4 decoded thought-channel opener routes to reasoning")
    func gemma4DecodedThoughtChannelOpenerRoutesToReasoning() {
        var parser = ReasoningParser.fromCapabilityName("gemma4")
        let stream = "pre\u{2B55}thought\nhidden<channel|>answer"
        var segments: [ReasoningSegment] = []
        for chunk in chunked(stream, by: 3) {
            segments.append(contentsOf: parser?.feed(chunk) ?? [])
        }
        segments.append(contentsOf: parser?.flush() ?? [])

        let (reasoning, content) = collect(segments)
        #expect(reasoning == "hidden")
        #expect(content == "preanswer")
        #expect(!content.contains("\u{2B55}thought"))
        #expect(!content.contains("<channel|>"))
    }

    @Test("BatchEngine tool-call live probe supplies tools and rejects empty rows")
    func batchEngineToolCallProbeRequiresBehavioralEvidence() throws {
        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"), encoding: .utf8)
        let function = try #require(
            Self.extractFunction(named: "runBatchEngineToolCall", from: bench),
            "runBatchEngineToolCall not found"
        )

        #expect(function.body.contains("let weatherTool: [String: any Sendable]"))
        #expect(
            function.body.contains("tools: [weatherTool]")
                || function.body.contains("ui.tools = [weatherTool]"),
            "The live probe must pass a real tool schema through UserInput."
        )
        #expect(
            function.body.contains("toolCallCount == 0")
                && function.body.contains("trimmingCharacters(in: .whitespacesAndNewlines).isEmpty"),
            "The live probe must fail empty-output/no-tool rows instead of counting them as leak-free."
        )
        #expect(function.body.contains("generationConfig: ctx.configuration.generationDefaults"))
        #expect(function.body.contains("tokps"))
        #expect(function.body.contains("genTokens"))
        #expect(function.body.contains("Tool schema was supplied, but the generation produced no structured .toolCall event."))
    }

    @Test("Gemma4 VLM processor renders normalized tools and preserves raw schemas")
    func gemma4VLMProcessorRendersNormalizedToolsAndPreservesRawSchemas() throws {
        let source = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("Libraries/MLXVLM/Models/Gemma4.swift"),
            encoding: .utf8)

        #expect(source.contains("normalizedToolsForChatTemplate(input.tools)"))
        #expect(source.contains("tools: chatTemplateTools"))
        #expect(source.contains("toolSchemas: input.tools"))
    }

    @Test("Harmony live reasoning probe honors generation defaults")
    func harmonyLiveReasoningProbeHonorsGenerationDefaults() throws {
        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"), encoding: .utf8)
        let function = try #require(
            Self.extractFunction(named: "runHarmonyReasoningCheck", from: bench),
            "runHarmonyReasoningCheck not found"
        )

        #expect(function.body.contains("generationConfig: context.configuration.generationDefaults"))
        #expect(!function.body.contains("temperature: 0"))
    }

    @Test("Qwen multi-turn tool probe honors generation defaults")
    func qwenMultiturnToolProbeHonorsGenerationDefaults() throws {
        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"), encoding: .utf8)
        let function = try #require(
            Self.extractFunction(named: "runQwenMultiturnToolCheck", from: bench),
            "runQwenMultiturnToolCheck not found"
        )

        #expect(function.body.contains("generationConfig: context.configuration.generationDefaults"))
        #expect(!function.body.contains("temperature: 0"))
        #expect(function.body.contains("tokps"))
        #expect(function.body.contains("emptyVisible"))
        #expect(function.body.contains("reasoning-only"))
        #expect(function.body.contains("requiresToolCall"))
        #expect(function.body.contains("$0.requiresToolCall && $0.toolCalls == 0"))
        #expect(function.body.contains("tool-required turn"))
        #expect(function.body.contains("structured .toolCall event"))
    }

    @Test("Qwen multi-turn tool probe keeps prepared tool schemas")
    func qwenMultiturnToolProbeKeepsPreparedToolSchemas() throws {
        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"), encoding: .utf8)
        let function = try #require(
            Self.extractFunction(named: "runQwenMultiturnToolCheck", from: bench),
            "runQwenMultiturnToolCheck not found"
        )

        #expect(function.body.contains("context.processor.prepare(input: UserInput("))
        #expect(function.body.contains("tools: turn.tools"))
        #expect(function.body.contains("input.toolSchemas"))
        #expect(!function.body.contains("LMInput(text: LMInput.Text(tokens: promptIds))"))
    }

    @Test("Qwen multi-turn tool matrix uses production token budget")
    func qwenMultiturnToolMatrixUsesProductionTokenBudget() throws {
        let script = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("scripts/vmlx-live-model-matrix.sh"),
            encoding: .utf8)
        guard let row = script.range(of: "\"${name}.qwen_multiturn_tool\""),
              let nextRow = script.range(
                of: "\"${name}.batch_disk_restore\"",
                range: row.upperBound..<script.endIndex)
        else {
            Issue.record("Could not locate qwen_multiturn_tool matrix row")
            return
        }

        let block = String(script[row.lowerBound..<nextRow.lowerBound])
        #expect(block.contains("BENCH_QWEN_MULTITURN_TOOL=1"))
        #expect(block.contains("BENCH_MAX_TOKENS=\"$(matrix_prod_max_tokens)\""))
        #expect(!block.contains("BENCH_MAX_TOKENS=\"$max_tokens\""))
    }

    @Test("DSV4 coherence gate honors bundle defaults")
    func dsv4CoherenceGateHonorsGenerationDefaults() throws {
        let bench = try String(
            contentsOf: FocusedMLXTestSupport.sourceURL("RunBench/Bench.swift"), encoding: .utf8)
        let function = try #require(
            Self.extractFunction(named: "runDSV4CoherenceGate", from: bench),
            "runDSV4CoherenceGate not found"
        )

        #expect(function.body.contains("generationConfig: ctx.configuration.generationDefaults"))
        #expect(function.body.contains("BENCH_DSV4_TEMP\"].flatMap(Float.init)"))
        #expect(function.body.contains("BENCH_DSV4_TOP_P\"].flatMap(Float.init)"))
        #expect(function.body.contains("BENCH_DSV4_REPETITION_PENALTY\"].flatMap(Float.init)"))
        #expect(function.body.contains("BENCH_DSV4_MAX_REPETITION_PENALTY\"].flatMap(Float.init)"))
        #expect(!function.body.contains("BENCH_DSV4_TEMP\"] ?? \"0\""))
        #expect(!function.body.contains("BENCH_DSV4_TOP_P\"] ?? \"0.95\""))
        #expect(!function.body.contains("BENCH_DSV4_REPETITION_PENALTY\"] ?? \"1.0\""))
        #expect(!function.body.contains("BENCH_DSV4_MAX_REPETITION_PENALTY\"] ?? \"1.05\""))
    }

    private func chunked(_ text: String, by size: Int) -> [String] {
        var chunks: [String] = []
        var index = text.startIndex
        while index < text.endIndex {
            let end = text.index(index, offsetBy: size, limitedBy: text.endIndex) ?? text.endIndex
            chunks.append(String(text[index..<end]))
            index = end
        }
        return chunks
    }

    private static func extractFunction(named name: String, from source: String) -> (line: Int, body: String)? {
        guard let range = source.range(of: "func \(name)") else { return nil }
        guard let brace = source[range.lowerBound...].firstIndex(of: "{") else { return nil }
        let line = source[..<range.lowerBound].reduce(1) { count, character in
            character == "\n" ? count + 1 : count
        }
        var depth = 0
        var index = brace
        while index < source.endIndex {
            let character = source[index]
            if character == "{" {
                depth += 1
            } else if character == "}" {
                depth -= 1
                if depth == 0 {
                    return (line, String(source[range.lowerBound...index]))
                }
            }
            index = source.index(after: index)
        }
        return nil
    }

    private func collect(_ segments: [ReasoningSegment]) -> (reasoning: String, content: String) {
        var reasoning = ""
        var content = ""
        for segment in segments {
            switch segment {
            case .reasoning(let text):
                reasoning += text
            case .content(let text):
                content += text
            }
        }
        return (reasoning, content)
    }
}

@Suite("Hy3 parser and no-leak focused contracts")
struct Hy3ParserFocusedTests {
    @Test("Hy3 parser aliases resolve to Hunyuan tools and think XML reasoning")
    func aliasesResolve() {
        for stamp in ["hunyuan", "tencent", "hy3", "hy_v3", "hy-v3"] {
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .hunyuan)
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
        }
        for modelType in ["hy_v3", "hy-v3", "hy3", "Hy3"] {
            // NOT `think_xml`: Hunyuan v3 gets its own stamp because its markers
            // may carry the `:opensource` suffix, which the plain think_xml
            // parser does not recognise. Stamping it think_xml would leave the
            // close marker unmatched and swallow the answer into reasoning.
            #expect(reasoningStampFromModelType(modelType) == "hy_v3")
            #expect(ToolCallFormat.infer(from: modelType) == .hunyuan)
        }
    }

    /// The shipped Hunyuan v3 bundles stamp `reasoning_parser: "qwen3"` — a
    /// plain-`<think>` parser that can NEVER match `</think:opensource>`. Honouring
    /// that stamp would leave the close marker unmatched and the model's whole
    /// answer, raw protocol markers and all, in the visible reply.
    ///
    /// `shouldIgnoreReasoningStamp` demotes the bogus stamp back to the model-type
    /// resolver, which returns the hy_v3 parser. That demotion is the only thing
    /// standing between the user and a marker leak, so pin the WHOLE chain — the
    /// real bundle's capabilities in, a parser that actually closes on the model's
    /// markers out — not just `fromCapabilityName` in isolation.
    @Test("Hy3's bogus qwen3 reasoning stamp is demoted, not honoured")
    func hy3BogusQwen3StampIsDemoted() {
        // Verbatim from Hy3-JANG_2K's jang_config.json.
        let shipped = JangCapabilities(
            reasoningParser: "qwen3",
            toolParser: "hunyuan",
            thinkInTemplate: false,
            supportsTools: true,
            supportsThinking: true,
            family: "hy_v3")

        #expect(
            ParserResolution.shouldIgnoreReasoningStamp(
                capabilities: shipped, modelType: "hy_v3"),
            "honouring the qwen3 stamp would leak every marker into the answer")

        let resolved = ParserResolution.reasoning(
            capabilities: shipped,
            modelType: "hy_v3",
            chatTemplate: "{%- set HYTK = ':opensource' %}<think:opensource>")
        #expect(resolved.source == .modelTypeHeuristic)

        var parser = try! #require(resolved.parser)
        var reasoning = ""
        var visible = ""
        for segment in parser.feed("deciding</think:opensource>The answer is 42.") {
            switch segment {
            case .reasoning(let text): reasoning += text
            case .content(let text): visible += text
            }
        }
        for segment in parser.flush() {
            if case .content(let text) = segment { visible += text }
        }

        #expect(reasoning == "deciding")
        #expect(visible == "The answer is 42.")
        #expect(!visible.contains(":opensource"))
    }

    /// The bare `</think>` alias is a strict PREFIX of `</think:opensource>`, and
    /// the suffix arrives in a later chunk. A parser that accepts the short
    /// spelling the moment it appears would close reasoning early and then emit
    /// the trailing `:opensource>` as visible text — the exact marker leak we
    /// check every HY3 build for. Feed it one character at a time, the way tokens
    /// actually arrive, and require that never happens.
    @Test("Hy3 streaming: a split :opensource close marker never leaks")
    func hy3SplitCloseMarkerDoesNotLeak() {
        var parser = try! #require(ReasoningParser.fromCapabilityName("hy_v3"))
        var reasoning = ""
        var visible = ""
        let stream = "weighing it</think:opensource>The answer is 42."
        for character in stream {
            for segment in parser.feed(String(character)) {
                switch segment {
                case .reasoning(let text): reasoning += text
                case .content(let text): visible += text
                }
            }
        }
        for segment in parser.flush() {
            if case .content(let text) = segment { visible += text }
        }

        #expect(visible == "The answer is 42.")
        #expect(!visible.contains(":opensource"))
        #expect(!visible.contains("think"))
        #expect(reasoning == "weighing it")
        #expect(!parser.isInsideReasoning)
    }

    /// The marker suffix is a template variable (`'<think{}>'.format(HYTK)`):
    /// open-source packs set it to `:opensource`, preview conversions leave it
    /// empty. The parser starts inside reasoning, so a spelling it cannot match
    /// is not a cosmetic miss — it routes the model's entire answer, tool calls
    /// included, into the thinking block and leaves the visible reply empty.
    @Test("Hy3 reasoning parser closes on both bare and :opensource markers")
    func hy3ReasoningClosesOnEitherMarkerSpelling() {
        for close in ["</think>", "</think:opensource>"] {
            var parser = try! #require(ReasoningParser.fromCapabilityName("hy_v3"))
            var reasoning = ""
            var visible = ""
            for segment in parser.feed("weighing the options\(close)The answer is 42.") {
                switch segment {
                case .reasoning(let text): reasoning += text
                case .content(let text): visible += text
                }
            }
            for segment in parser.flush() {
                if case .content(let text) = segment { visible += text }
            }

            #expect(reasoning == "weighing the options", "close marker \(close)")
            #expect(visible == "The answer is 42.", "close marker \(close)")
            #expect(!parser.isInsideReasoning, "close marker \(close)")
            #expect(!visible.contains(":opensource"), "close marker \(close)")
        }
    }

    @Test("Hy3 Hunyuan parser extracts multiple scalar-argument calls")
    func hunyuanParserExtractsCalls() {
        let parser = HunyuanToolCallParser()
        let calls = parser.parseEOS(
            """
            <tool_calls>
            <tool_call>search_web<tool_sep>
            <arg_key>query</arg_key><arg_value>"hy3 runtime"</arg_value>
            <arg_key>limit</arg_key><arg_value>3</arg_value>
            <arg_key>safe</arg_key><arg_value>true</arg_value>
            </tool_call>
            <tool_call>open_file<tool_sep>
            <arg_key>path</arg_key><arg_value>"/tmp/a b.txt"</arg_value>
            </tool_call>
            </tool_calls>
            """,
            tools: nil)

        #expect(calls.count == 2)
        #expect(calls[0].function.name == "search_web")
        #expect(calls[0].function.arguments["query"] == .string("hy3 runtime"))
        #expect(calls[0].function.arguments["limit"] == .int(3))
        #expect(calls[0].function.arguments["safe"] == .bool(true))
        #expect(calls[1].function.name == "open_file")
        #expect(calls[1].function.arguments["path"] == .string("/tmp/a b.txt"))
    }

    @Test("Hy3 reasoning and Hunyuan tool-call pipeline does not leak markers")
    func reasoningToolPipelineDoesNotLeakMarkers() {
        var reasoningParser = ReasoningParser.fromCapabilityName("hy_v3")
        let toolProcessor = ToolCallProcessor(format: .hunyuan)
        let stream = """
            <think>choose the lookup tool</think>
            <tool_calls>
            <tool_call>search_web<tool_sep>
            <arg_key>query</arg_key><arg_value>"hy3 swift"</arg_value>
            </tool_call>
            <tool_call>open_file<tool_sep>
            <arg_key>path</arg_key><arg_value>"/tmp/hy3.md"</arg_value>
            </tool_call>
            </tool_calls>
            Final answer after tools.
            """

        var visible = ""
        var reasoning = ""
        for scalar in stream {
            if var parser = reasoningParser {
                for segment in parser.feed(String(scalar)) {
                    switch segment {
                    case .reasoning(let text):
                        reasoning += text
                    case .content(let text):
                        visible += toolProcessor.processChunk(text) ?? ""
                    }
                }
                reasoningParser = parser
            }
        }
        if var parser = reasoningParser {
            for segment in parser.flush() {
                switch segment {
                case .reasoning(let text):
                    reasoning += text
                case .content(let text):
                    visible += toolProcessor.processChunk(text) ?? ""
                }
            }
        }
        _ = toolProcessor.processEOS()

        #expect(reasoning.contains("choose the lookup tool"))
        #expect(toolProcessor.toolCalls.map(\.function.name) == ["search_web", "open_file"])
        #expect(toolProcessor.toolCalls[0].function.arguments["query"] == .string("hy3 swift"))
        #expect(toolProcessor.toolCalls[1].function.arguments["path"] == .string("/tmp/hy3.md"))
        #expect(visible.contains("Final answer after tools."))
        for marker in ["<think>", "</think>", "<tool_calls>", "<tool_call>", "<arg_key>", "<arg_value>"] {
            #expect(!visible.contains(marker))
        }
        #expect(!visible.contains("choose the lookup tool"))
    }

    @Test("Hy3 prompt-tail closed think keeps answer content visible")
    func noThinkPromptKeepsContentVisible() {
        let promptTail = "<｜hy_Assistant｜><think>\n\n</think>\n\n"
        var parser = ReasoningParser.forPrompt(stampName: "hy_v3", promptTail: promptTail)!
        let (reasoning, content) = collectParser(&parser, "The capital of France is Paris.")

        #expect(reasoning.isEmpty)
        #expect(content == "The capital of France is Paris.")
    }

    @Test("Hy3 prompt-tail open think routes pre-close text to reasoning only")
    func openThinkPromptSeparatesReasoningAndContent() {
        let promptTail = "<｜hy_Assistant｜><think>\n"
        var parser = ReasoningParser.forPrompt(stampName: "hy_v3", promptTail: promptTail)!
        let (reasoning, content) = collectParser(
            &parser,
            "Let me work this out...\n</think>\nThe answer is 42.")

        #expect(reasoning.contains("Let me work this out..."))
        #expect(content.contains("The answer is 42."))
        #expect(!reasoning.contains("The answer is 42."))
        #expect(!content.contains("Let me work this out..."))
    }

    @Test("Hy3 native model drops preserved nextn layer from base decode cache")
    func nativeModelDropsPreservedNextnFromBaseDecodeCache() throws {
        let config = try minimalHy3Config(numHiddenLayers: 2, numNextnPredictLayers: 1)
        let model = Hy3Model(config)

        #expect(model.kvHeads == [1, 1])
        #expect(model.newCache(parameters: nil).count == 2)
        #expect(model.loraLayers.count == 2)
    }

    @Test("Hy3 sanitizer fuses qkv and drops preserved nextn tensors")
    func sanitizerFusesQKVAndDropsPreservedNextnTensors() throws {
        try FocusedMLXTestSupport.withLock {
            let config = try minimalHy3Config(
                numHiddenLayers: 1,
                firstKDenseReplace: 1,
                numNextnPredictLayers: 1)
            let model = Hy3Model(config)
            let prefix = "model.layers.0.self_attn"
            let weights: [String: MLXArray] = [
                "\(prefix).q_proj.weight": MLXArray.ones([8, 4]),
                "\(prefix).k_proj.weight": MLXArray.ones([4, 4]) * 2,
                "\(prefix).v_proj.weight": MLXArray.ones([4, 4]) * 3,
                "\(prefix).q_proj.scales": MLXArray.ones([8, 1]),
                "\(prefix).k_proj.scales": MLXArray.ones([4, 1]) * 2,
                "\(prefix).v_proj.scales": MLXArray.ones([4, 1]) * 3,
                "model.layers.1.self_attn.q_proj.weight": MLXArray.ones([8, 4]) * 9,
            ]

            let sanitized = model.sanitize(weights: weights)

            #expect(sanitized["\(prefix).qkv_proj.weight"]?.shape == [16, 4])
            #expect(sanitized["\(prefix).qkv_proj.scales"]?.shape == [16, 1])
            #expect(sanitized["\(prefix).q_proj.weight"] == nil)
            #expect(sanitized["\(prefix).k_proj.weight"] == nil)
            #expect(sanitized["\(prefix).v_proj.weight"] == nil)
            #expect(sanitized["model.layers.1.self_attn.q_proj.weight"] == nil)
        }
    }

    @Test("Hy3 sanitizer dequantizes mixed-bit qkv instead of crashing")
    func sanitizerDequantizesMixedBitQKVBeforeFusion() throws {
        try FocusedMLXTestSupport.withLock {
            let config = try minimalHy3Config(
                numHiddenLayers: 1,
                firstKDenseReplace: 1,
                numNextnPredictLayers: 0,
                hiddenSize: 32)
            let model = Hy3Model(config)
            let prefix = "model.layers.0.self_attn"

            let qDense = MLXArray(0 ..< 256, [8, 32]).asType(.float32)
            let kDense = MLXArray(0 ..< 128, [4, 32]).asType(.float32)
            let vDense = (MLXArray(0 ..< 128, [4, 32]) + 100).asType(.float32)
            let (qW, qS, qB) = MLX.quantized(qDense, groupSize: 32, bits: 8)
            let (kW, kS, kB) = MLX.quantized(kDense, groupSize: 32, bits: 4)
            let (vW, vS, vB) = MLX.quantized(vDense, groupSize: 32, bits: 2)

            var weights: [String: MLXArray] = [
                "\(prefix).q_proj.weight": qW,
                "\(prefix).q_proj.scales": qS,
                "\(prefix).k_proj.weight": kW,
                "\(prefix).k_proj.scales": kS,
                "\(prefix).v_proj.weight": vW,
                "\(prefix).v_proj.scales": vS,
            ]
            if let qB { weights["\(prefix).q_proj.biases"] = qB }
            if let kB { weights["\(prefix).k_proj.biases"] = kB }
            if let vB { weights["\(prefix).v_proj.biases"] = vB }

            let sanitized = model.sanitize(weights: weights)

            let fused = try #require(sanitized["\(prefix).qkv_proj.weight"])
            #expect(fused.shape == [16, 32])
            #expect(sanitized["\(prefix).qkv_proj.scales"] == nil)
            #expect(sanitized["\(prefix).q_proj.weight"] == nil)
            #expect(sanitized["\(prefix).k_proj.weight"] == nil)
            #expect(sanitized["\(prefix).v_proj.weight"] == nil)

            let expected = concatenated([
                MLX.dequantized(qW, scales: qS, biases: qB, groupSize: 32, bits: 8)
                    .asType(.float16),
                MLX.dequantized(kW, scales: kS, biases: kB, groupSize: 32, bits: 4)
                    .asType(.float16),
                MLX.dequantized(vW, scales: vS, biases: vB, groupSize: 32, bits: 2)
                    .asType(.float16),
            ], axis: 0)
            let maxDiff = (fused.asType(.float32) - expected.asType(.float32)).abs().max()
                .item(Float.self)
            #expect(maxDiff < 1e-5)
        }
    }

    private func collectParser(
        _ parser: inout ReasoningParser,
        _ text: String
    ) -> (reasoning: String, content: String) {
        var segments = parser.feed(text)
        segments.append(contentsOf: parser.flush())
        var reasoning = ""
        var content = ""
        for segment in segments {
            switch segment {
            case .reasoning(let text):
                reasoning += text
            case .content(let text):
                content += text
            }
        }
        return (reasoning, content)
    }

    private func minimalHy3Config(
        numHiddenLayers: Int = 2,
        firstKDenseReplace: Int = 1,
        numExperts: Int = 2,
        numNextnPredictLayers: Int = 0,
        hiddenSize: Int = 8
    ) throws -> Hy3Configuration {
        let json = """
            {
              "model_type": "hy_v3",
              "architectures": ["HYV3ForCausalLM"],
              "hidden_size": \(hiddenSize),
              "num_hidden_layers": \(numHiddenLayers),
              "num_attention_heads": 2,
              "num_key_value_heads": 1,
              "head_dim": 4,
              "intermediate_size": \(hiddenSize * 2),
              "moe_intermediate_size": 4,
              "expert_hidden_dim": 4,
              "first_k_dense_replace": \(firstKDenseReplace),
              "num_experts": \(numExperts),
              "num_experts_per_tok": 1,
              "num_shared_experts": 1,
              "qk_norm": true,
              "rms_norm_eps": 1e-5,
              "rope_parameters": {"rope_theta": 11158840.0, "rope_type": "default"},
              "max_position_embeddings": 262144,
              "route_norm": true,
              "router_scaling_factor": 2.826,
              "moe_router_enable_expert_bias": true,
              "moe_router_use_sigmoid": true,
              "tie_word_embeddings": false,
              "vocab_size": 32,
              "mxtq_seed": 42,
              "mxtq_bits": 2,
              "num_nextn_predict_layers": \(numNextnPredictLayers)
            }
            """
        return try JSONDecoder.json5().decode(Hy3Configuration.self, from: Data(json.utf8))
    }
}

@Suite("Bailing/Ling thinking-template focused contracts")
struct BailingThinkingTemplateFocusedTests {
    @Test("enable_thinking=true prepends detailed thinking on")
    func enableThinkingTruePrependsDirective() {
        let messages: [Message] = [
            ["role": "system", "content": "You are concise."],
            ["role": "user", "content": "hello"],
        ]

        let out = BailingThinkingTemplateContext.apply(
            to: messages,
            modelType: "bailing_hybrid",
            additionalContext: ["enable_thinking": true])

        #expect(out[0]["role"] as? String == "system")
        #expect(out[0]["content"] as? String == "detailed thinking on\n\nYou are concise.")
        #expect(out[1]["content"] as? String == "hello")
    }

    @Test("enable_thinking=false inserts or replaces detailed thinking off")
    func enableThinkingFalseNormalizesDirective() {
        let missingSystem: [Message] = [["role": "user", "content": "hello"]]
        let inserted = BailingThinkingTemplateContext.apply(
            to: missingSystem,
            modelType: "bailing_moe_v2_5",
            additionalContext: ["enable_thinking": false])

        #expect(inserted.count == 2)
        #expect(inserted[0]["role"] as? String == "system")
        #expect(inserted[0]["content"] as? String == "detailed thinking off")

        let existingDirective: [Message] = [
            ["role": "system", "content": "detailed thinking on\n\nYou are concise."],
            ["role": "user", "content": "hello"],
        ]
        let replaced = BailingThinkingTemplateContext.apply(
            to: existingDirective,
            modelType: "bailing_hybrid",
            additionalContext: ["enable_thinking": false])

        #expect(replaced[0]["content"] as? String == "detailed thinking off\n\nYou are concise.")
    }

    @Test("named required tool choice does not inject a Bailing prompt directive")
    func namedRequiredToolChoiceDoesNotInjectBailingPromptDirective() {
        let messages: [Message] = [
            ["role": "system", "content": "You are concise."],
            ["role": "user", "content": "count lines"],
        ]

        let out = BailingThinkingTemplateContext.apply(
            to: messages,
            modelType: "bailing_hybrid",
            additionalContext: [
                "tool_choice": "required",
                "tool_choice_name": "line_count",
            ])

        let system = out[0]["content"] as? String
        #expect(out[0]["role"] as? String == "system")
        #expect(system == "You are concise.")
        #expect(out.count == messages.count)
    }

    @Test("non-Bailing model and missing toggle are unchanged")
    func nonBailingOrMissingToggleUnchanged() {
        let messages: [Message] = [
            ["role": "system", "content": "You are concise."],
            ["role": "user", "content": "hello"],
        ]

        let nonBailing = BailingThinkingTemplateContext.apply(
            to: messages,
            modelType: "laguna",
            additionalContext: ["enable_thinking": false])
        #expect(nonBailing[0]["content"] as? String == "You are concise.")
        #expect(nonBailing.count == messages.count)

        let noToggle = BailingThinkingTemplateContext.apply(
            to: messages,
            modelType: "bailing_hybrid",
            additionalContext: nil)
        #expect(noToggle[0]["content"] as? String == "You are concise.")
        #expect(noToggle.count == messages.count)
    }
}

@Suite("Nemotron tool-choice template focused contracts")
struct NemotronToolChoiceTemplateFocusedTests {
    @Test("tool_choice required does not prepend Nemotron XML prompt contract")
    func requiredToolChoiceDoesNotPrependNemotronXMLDirective() {
        let messages: [Message] = [
            ["role": "system", "content": "You are concise."],
            ["role": "user", "content": "Use line_count on red\ngreen\nblue."],
        ]

        let out = NemotronToolChoiceTemplateContext.apply(
            to: messages,
            modelType: "nemotron_h",
            additionalContext: ["tool_choice": "required", "tool_choice_name": "line_count"])

        let system = out[0]["content"] as? String
        #expect(out[0]["role"] as? String == "system")
        #expect(system == "You are concise.")
        #expect(out[1]["content"] as? String == "Use line_count on red\ngreen\nblue.")
        #expect(out.count == messages.count)
    }

    @Test("Nemotron named required tool choice leaves existing messages unchanged")
    func namedRequiredToolChoiceLeavesExistingMessagesUnchanged() {
        let messages: [Message] = [
            [
                "role": "system",
                "content": """
                    You are concise.
                    """,
            ],
            ["role": "user", "content": "Use file_read on ./mandelbrot.py."],
        ]

        let out = NemotronToolChoiceTemplateContext.apply(
            to: messages,
            modelType: "nemotron_h",
            additionalContext: ["tool_choice": "required", "tool_choice_name": "file_read"])

        let system = out[0]["content"] as? String
        #expect(system?.contains("You are concise.") == true)
        #expect(system?.contains("return exactly one <tool_call>") == false)
        #expect(out.count == messages.count)
    }

    @Test("Nemotron XML tool parser unescapes multiline string parameters")
    func nemotronXMLParserUnescapesMultilineStringParameters() {
        let output = #"""
            <tool_call>
            <function=line_count>
            <parameter=text>red\ngreen\nblue</parameter>
            </function>
            </tool_call>
            """#
        let call = NemotronToolCallParser().parseEOS(output, tools: lineCountToolSchema()).first

        #expect(call?.function.name == "line_count")
        #expect(call?.function.arguments["text"] == .string("red\ngreen\nblue"))
    }

    @Test("Nemotron required tool choice does not insert synthetic system message")
    func requiredToolChoiceDoesNotInsertSystemWhenMissing() {
        let messages: [Message] = [
            ["role": "user", "content": "Use line_count on one\ntwo."],
        ]

        let out = NemotronToolChoiceTemplateContext.apply(
            to: messages,
            modelType: "nemotron_h",
            additionalContext: ["tool_choice": "required"])

        #expect(out.count == messages.count)
        #expect(out[0]["role"] as? String == "user")
        #expect(out[0]["content"] as? String == "Use line_count on one\ntwo.")
    }

    @Test("Nemotron required fallback does not append a late system turn")
    func requiredFallbackDoesNotAppendLateSystemTurn() {
        #expect(ChatTemplateFallbacks.nemotronMinimal.contains("<IMPORTANT>"))
        #expect(!ChatTemplateFallbacks.nemotronMinimal.contains("""
            {% endfor -%}
            {%- if required_tool_choice %}
            <|im_start|>system
            """))
    }

    @Test("non-required or non-Nemotron messages are unchanged")
    func nonRequiredOrNonNemotronUnchanged() {
        let messages: [Message] = [
            ["role": "system", "content": "You are concise."],
            ["role": "user", "content": "hello"],
        ]

        let auto = NemotronToolChoiceTemplateContext.apply(
            to: messages,
            modelType: "nemotron_h",
            additionalContext: ["tool_choice": "auto"])
        let qwen = NemotronToolChoiceTemplateContext.apply(
            to: messages,
            modelType: "qwen3_5_moe",
            additionalContext: ["tool_choice": "required"])

        #expect(auto[0]["content"] as? String == "You are concise.")
        #expect(qwen[0]["content"] as? String == "You are concise.")
        #expect(auto.count == messages.count)
        #expect(qwen.count == messages.count)
    }

    private func lineCountToolSchema() -> [[String: any Sendable]] {
        let parameters: [String: any Sendable] = [
            "type": "object",
            "properties": [
                "text": ["type": "string"] as [String: any Sendable],
            ] as [String: any Sendable],
            "required": ["text"],
        ]
        let function: [String: any Sendable] = [
            "name": "line_count",
            "parameters": parameters,
        ]
        return [
            [
                "type": "function",
                "function": function,
            ] as [String: any Sendable]
        ]
    }
}

@Suite("Direct capability parser alias focused contracts")
struct DirectCapabilityParserAliasFocusedTests {
    @Test("direct Harmony capability aliases resolve without leaking control markers")
    func harmonyCapabilityAliasesResolve() {
        for stamp in ["gemma4_27b", "gpt_oss_20b", "gpt_oss_120b"] {
            var parser = ReasoningParser.fromCapabilityName(stamp)
            #expect(parser != nil, "\(stamp) should resolve to the Harmony parser")

            let stream =
                "<|start|>assistant<|channel|>analysis<|message|>hidden<|end|>"
                + "<|start|>assistant<|channel|>final<|message|>visible<|return|>"
            let (reasoning, content) = collectParser(&parser, stream)
            #expect(reasoning == "hidden")
            #expect(content == "visible")
            #expect(!content.contains("<|channel|>"))
            #expect(!content.contains("<|message|>"))
            #expect(!content.contains("<|return|>"))
        }
    }

    @Test("versioned Gemma4, GLM5.1, and GPT-OSS aliases keep reasoning and tools aligned")
    func versionedHarmonyAndGLMAliasesResolve() {
        for stamp in ["gemma4_27b", "gemma_4_27b", "gemma-4-27b"] {
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .gemma4)
        }
        for modelType in ["gemma4_text", "gemma_4_text", "gemma-4-text"] {
            #expect(reasoningStampFromModelType(modelType) == "harmony")
            #expect(ToolCallFormat.infer(from: modelType) == .gemma4)
        }

        for stamp in ["glm5_1_flash", "glm_5_1_flash", "glm-5.1-flash"] {
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .glm4)
        }
        for modelType in ["glm5_1_flash", "glm_5_1_flash", "glm-5.1-flash"] {
            #expect(reasoningStampFromModelType(modelType) == "think_xml")
            #expect(ToolCallFormat.infer(from: modelType) == .glm4)
        }

        for stamp in ["gpt_oss_20b", "gpt-oss-20b", "gptoss_20b"] {
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .glm4)
        }
        for modelType in ["gpt_oss_20b", "gpt-oss-20b", "gptoss_20b"] {
            #expect(reasoningStampFromModelType(modelType) == "harmony")
            #expect(ToolCallFormat.infer(from: modelType) == .glm4)
        }
    }

    @Test("ParserResolution facade preserves product/version aliases")
    func parserResolutionFacadePreservesProductVersionAliases() {
        let stampedCases: [(String, ToolCallFormat)] = [
            ("gemma-4-27b", .gemma4),
            ("gpt-oss-20b", .glm4),
            ("glm-5.1-flash", .glm4),
            ("Ling-2.6-flash", .glm4),
            ("hy3-preview", .hunyuan),
        ]

        for (stamp, expectedTool) in stampedCases {
            let cap = JangCapabilities(
                reasoningParser: stamp,
                toolParser: stamp)
            let (parser, parserSource) = ParserResolution.reasoning(
                capabilities: cap,
                modelType: "llama")
            let (toolFormat, toolSource) = ParserResolution.toolCall(
                capabilities: cap,
                modelType: "llama")

            #expect(parser != nil, "\(stamp) should resolve through ParserResolution")
            #expect(parserSource == .jangStamped)
            #expect(toolFormat == expectedTool)
            #expect(toolSource == .jangStamped)
        }

        let heuristicCases: [(String, String, ToolCallFormat)] = [
            ("gemma-4-text", "harmony", .gemma4),
            ("gpt-oss-20b", "harmony", .glm4),
            ("glm-5.1-flash", "think_xml", .glm4),
            ("Ling-2.6-flash", "think_xml", .glm4),
            // Hunyuan v3 resolves to its OWN stamp, not think_xml: its think markers
            // may carry the `:opensource` suffix that the plain think_xml parser
            // cannot match. The hy_v3 parser accepts both spellings.
            ("hy3-preview", "hy_v3", .hunyuan),
        ]

        for (modelType, expectedStamp, expectedTool) in heuristicCases {
            let (parser, parserSource) = ParserResolution.reasoning(
                capabilities: nil,
                modelType: modelType)
            let (toolFormat, toolSource) = ParserResolution.toolCall(
                capabilities: nil,
                modelType: modelType)

            #expect(reasoningStampFromModelType(modelType) == expectedStamp)
            #expect(parser != nil, "\(modelType) should resolve through model_type fallback")
            #expect(parserSource == .modelTypeHeuristic)
            #expect(toolFormat == expectedTool)
            #expect(toolSource == .modelTypeHeuristic)
        }
    }

    @Test("Gemma3n model-type heuristic does not invent tool support")
    func gemma3nModelTypeDoesNotInventToolSupport() {
        for modelType in ["gemma3n", "gemma3n_text", "gemma-3n-e2b-it"] {
            #expect(reasoningStampFromModelType(modelType) == "none")
            #expect(ToolCallFormat.infer(from: modelType) == nil)

            let (_, toolSource) = ParserResolution.toolCall(
                capabilities: nil,
                modelType: modelType)
            #expect(toolSource == .none)
        }

        #expect(ToolCallFormat.infer(from: "gemma3_text") == .gemma)
    }

    @Test("Parser aliases trim metadata whitespace without demoting known families")
    func parserAliasesTrimMetadataWhitespace() {
        for modelType in [" Ling-2.6-flash ", "\tgemma-4-text\n", " glm-5.1-flash "] {
            #expect(reasoningStampFromModelType(modelType) != "none")
            #expect(ToolCallFormat.infer(from: modelType) != nil)
        }

        for stamp in [" Ling-2.6-flash ", "\tgpt-oss-20b\n", " gemma-4-27b "] {
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
            #expect(ToolCallFormat.fromCapabilityName(stamp) != nil)
        }
    }

    @Test("direct think-XML family aliases resolve to parser")
    func thinkXmlCapabilityAliasesResolve() {
        for stamp in [
            "glm4_moe_lite", "glm5_air", "deepseek_v4_flash",
            "laguna_glm_thinking_v5",
        ] {
            var parser = ReasoningParser.fromCapabilityName(stamp)
            #expect(parser != nil, "\(stamp) should resolve to think_xml")
            let (reasoning, content) = collectParser(
                &parser,
                "internal</think>visible")
            #expect(reasoning == "internal")
            #expect(content == "visible")
            #expect(!content.contains("</think>"))
        }
    }

    @Test("GLM5 model-type fallback keeps reasoning and tool parser aligned")
    func glm5ModelTypeFallbackKeepsParsersAligned() {
        for modelType in ["glm5", "glm5_air", "glm5_1_flash"] {
            #expect(reasoningStampFromModelType(modelType) == "think_xml")
            #expect(ToolCallFormat.infer(from: modelType) == .glm4)
        }
    }

    @Test("DeepSeek V4 capability aliases route to DSML before generic DeepSeek")
    func deepseekV4CapabilityAliasesRouteToDSML() {
        for stamp in ["deepseek_v4", "deepseek_v4_flash", "deepseekv4"] {
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .dsml)
        }
        #expect(ToolCallFormat.fromCapabilityName("deepseek") == .glm4)
        #expect(ToolCallFormat.fromCapabilityName("deepseek_v3") == .glm4)
    }

    @Test("explicit Mistral-4 reasoning capability uses bracket THINK parser")
    func explicitMistral4ReasoningCapabilityUsesBracketThinkParser() {
        #expect(reasoningStampFromModelType("mistral4") == "none",
            "model_type fallback remains no-reasoning unless the bundle explicitly stamps a parser")

        var parser = ReasoningParser.fromCapabilityName("mistral4")
        #expect(parser != nil)
        let (reasoning, content) = collectParser(
            &parser,
            "[THINK]plan[/THINK]Visible answer.")

        #expect(reasoning == "plan")
        #expect(content == "Visible answer.")
        #expect(!content.contains("[THINK]"))
        #expect(!content.contains("[/THINK]"))
    }

    @Test("Mistral/Pixtral tool aliases route to Mistral parser")
    func mistralPixtralToolAliasesResolve() {
        #expect(ToolCallFormat.infer(from: "mistral4") == .mistral)
        #expect(ToolCallFormat.infer(from: "pixtral") == .mistral)
        for stamp in ["mistral4_large", "mistral_small_4", "pixtral_large"] {
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .mistral)
        }
    }

    @Test("Ling/Bailing model-type fallback routes tools to GLM parser")
    func bailingModelTypeFallbackRoutesToolsToGLMParser() {
        for modelType in ["bailing_hybrid", "bailing_moe", "bailing_moe_v2_5", "ling", "ling_bailing"] {
            #expect(reasoningStampFromModelType(modelType) == "think_xml")
            #expect(ToolCallFormat.infer(from: modelType) == .glm4)
            #expect(ToolCallFormat.infer(from: modelType.uppercased()) == .glm4)
        }
    }

    @Test("Ling/Bailing capability aliases resolve to thinking and GLM tools")
    func bailingCapabilityAliasesResolveToThinkingAndTools() {
        for stamp in ["bailing", "bailing_hybrid", "bailing_moe_v2_5", "ling", "ling_bailing"] {
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .glm4)
        }
    }

    @Test("Ling legacy deepseek stamp follows JSON tool_call chat template")
    func lingLegacyDeepseekStampFollowsJSONToolCallTemplate() {
        let capabilities = JangCapabilities(
            reasoningParser: "deepseek_r1",
            toolParser: "deepseek",
            supportsTools: true,
            supportsThinking: true,
            family: "bailing_hybrid",
            cacheType: "hybrid")
        let template = #"""
        {%- if tools %}
        <tool_call>
        {"name": <function-name>, "arguments": <args-json-object>}
        </tool_call>
        {%- endif %}
        """#

        let (format, source) = ParserResolution.toolCall(
            capabilities: capabilities,
            modelType: "bailing_hybrid",
            chatTemplate: template)

        #expect(format == .json)
        #expect(source == .chatTemplate)

        let processor = ToolCallProcessor(format: format ?? .glm4)
        #expect(processor.processChunk(#"<tool_call>{"name":"line_count","arguments":{"path":"/tmp/a"}}</tool_call>"#) == nil)
        #expect(processor.toolCalls.first?.function.name == "line_count")
        #expect(processor.toolCalls.first?.function.arguments["path"] == .string("/tmp/a"))
    }

    @Test("Qwen3.6 and Qwen3-VL model-type fallbacks route to XML tools")
    func qwen36AndQwen3VLModelTypeFallbacksRouteToolsToXML() {
        for modelType in ["qwen3_6", "qwen3_6_moe", "qwen3_vl", "qwen3_5_vl"] {
            #expect(ToolCallFormat.infer(from: modelType) == .xmlFunction)
            #expect(ToolCallFormat.infer(from: modelType.uppercased()) == .xmlFunction)
        }
    }

    @Test("Qwen-VL capability aliases resolve to thinking and XML tools")
    func qwenVLCapabilityAliasesResolve() {
        for stamp in ["qwen3_vl", "qwen3_5_vl", "qwen3_6_vl"] {
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .xmlFunction)
        }
    }

    private func collectParser(
        _ parser: inout ReasoningParser?,
        _ text: String
    ) -> (reasoning: String, content: String) {
        var reasoning = ""
        var content = ""
        if var p = parser {
            for chunk in chunked(text, by: 5) {
                for segment in p.feed(chunk) {
                    switch segment {
                    case .reasoning(let text):
                        reasoning += text
                    case .content(let text):
                        content += text
                    }
                }
            }
            for segment in p.flush() {
                switch segment {
                case .reasoning(let text):
                    reasoning += text
                case .content(let text):
                    content += text
                }
            }
            parser = p
        } else {
            content = text
        }
        return (reasoning, content)
    }

    private func chunked(_ text: String, by size: Int) -> [String] {
        var chunks: [String] = []
        var index = text.startIndex
        while index < text.endIndex {
            let end = text.index(index, offsetBy: size, limitedBy: text.endIndex) ?? text.endIndex
            chunks.append(String(text[index..<end]))
            index = end
        }
        return chunks
    }
}

@Suite("Laguna focused parser, template, and rope contracts")
struct LagunaFocusedContractsTests {
    @Test("Laguna parser aliases align with GLM tools and think XML")
    func lagunaParserAliasesAlign() {
        for stamp in ["laguna", "laguna_xs", "laguna_s", "laguna_glm_thinking_v5"] {
            #expect(reasoningStampFromModelType(stamp) == "think_xml")
            #expect(ReasoningParser.fromCapabilityName(stamp) != nil)
            #expect(ToolCallFormat.infer(from: stamp) == .glm4)
            #expect(ToolCallFormat.fromCapabilityName(stamp) == .glm4)
        }
        #expect(ReasoningParser.fromCapabilityName("poolside_v1") != nil)
        #expect(ToolCallFormat.fromCapabilityName("poolside_v1") == .glm4)
    }

    @Test("Laguna minimal template thinking off closes reasoning in prompt")
    func lagunaTemplateThinkingOffClosesReasoning() throws {
        let rendered = try renderLaguna([
            "messages": [
                ["role": "user", "content": "hi"],
            ],
            "add_generation_prompt": true,
            "enable_thinking": false,
        ])

        #expect(rendered.hasPrefix("〈|EOS|〉<system>You are a helpful"))
        #expect(rendered.contains("<user>hi</user>\n"))
        #expect(rendered.hasSuffix("<assistant></think>"))
        #expect(!rendered.contains("<|im_start|>"))

        var parser = ReasoningParser.forPrompt(
            stampName: "laguna",
            promptTail: String(rendered.suffix(128)))!
        let (reasoning, content) = collectParser(&parser, "Visible answer.")
        #expect(reasoning.isEmpty)
        #expect(content == "Visible answer.")
    }

    @Test("Laguna minimal template thinking on opens reasoning in prompt")
    func lagunaTemplateThinkingOnOpensReasoning() throws {
        let rendered = try renderLaguna([
            "messages": [
                ["role": "user", "content": "hi"],
            ],
            "add_generation_prompt": true,
            "enable_thinking": true,
        ])

        #expect(rendered.hasSuffix("<assistant><think>"))

        var parser = ReasoningParser.forPrompt(
            stampName: "laguna",
            promptTail: String(rendered.suffix(128)))!
        let (reasoning, content) = collectParser(
            &parser,
            "private plan</think>Visible answer.")
        #expect(reasoning == "private plan")
        #expect(content == "Visible answer.")
        #expect(!content.contains("</think>"))
    }

    @Test("Laguna Poolside vendor stamp opens reasoning from prompt tail")
    func lagunaPoolsideVendorStampOpensReasoning() throws {
        let rendered = try renderLaguna([
            "messages": [
                ["role": "user", "content": "hi"],
            ],
            "add_generation_prompt": true,
            "enable_thinking": true,
        ])

        #expect(rendered.hasSuffix("<assistant><think>"))

        var parser = ReasoningParser.forPrompt(
            stampName: "poolside_v1",
            promptTail: String(rendered.suffix(128)))!
        let (reasoning, content) = collectParser(
            &parser,
            "private plan</think>Visible answer.")
        #expect(reasoning == "private plan")
        #expect(content == "Visible answer.")
    }

    @Test("Laguna minimal template omitted thinking follows vendor default ON")
    func lagunaTemplateOmittedThinkingOpensReasoning() throws {
        let rendered = try renderLaguna([
            "messages": [
                ["role": "user", "content": "hi"],
            ],
            "add_generation_prompt": true,
        ])

        #expect(rendered.hasSuffix("<assistant><think>"))

        var parser = ReasoningParser.forPrompt(
            stampName: "laguna",
            promptTail: String(rendered.suffix(128)))!
        let (reasoning, content) = collectParser(
            &parser,
            "private plan</think>Visible answer.")
        #expect(reasoning == "private plan")
        #expect(content == "Visible answer.")
    }

    @Test("Laguna assistant history preserves reasoning and content")
    func lagunaAssistantHistoryPreservesReasoningAndContent() throws {
        let rendered = try renderLaguna([
            "messages": [
                ["role": "user", "content": "hi"],
                [
                    "role": "assistant",
                    "reasoning_content": "brief internal note",
                    "content": "Hello!",
                ],
                ["role": "user", "content": "again"],
            ],
            "add_generation_prompt": true,
            "enable_thinking": true,
        ])

        #expect(rendered.contains("<think>brief internal note</think>Hello!</assistant>\n"))
        #expect(rendered.contains("<user>again</user>\n"))
        #expect(rendered.hasSuffix("<assistant><think>"))
    }

    @Test("Laguna mixed rope_parameters decodes dict entries only")
    func lagunaMixedRopeParametersDecode() throws {
        let cfg = try JSONDecoder().decode(
            LagunaConfiguration.self,
            from: #"""
            {
              "model_type": "laguna",
              "hidden_size": 64,
              "intermediate_size": 128,
              "num_hidden_layers": 2,
              "num_attention_heads": 4,
              "num_key_value_heads": 2,
              "head_dim": 16,
              "max_position_embeddings": 4096,
              "vocab_size": 1024,
              "rms_norm_eps": 1.0e-5,
              "tie_word_embeddings": true,
              "layer_types": ["sliding_attention", "full_attention"],
              "moe_intermediate_size": 64,
              "num_experts_per_tok": 2,
              "num_local_experts": 4,
              "num_shared_experts": 1,
              "use_qk_norm": true,
              "rope_parameters": {
                "full_attention": {
                  "rope_theta": 500000.0,
                  "rope_type": "default"
                },
                "sliding_attention": {
                  "rope_theta": 500000.0,
                  "rope_type": "default"
                },
                "original_max_position_embeddings": 4096
              }
            }
            """#.data(using: .utf8)!)

        #expect(cfg.ropeParameters.keys.contains("full_attention"))
        #expect(cfg.ropeParameters.keys.contains("sliding_attention"))
        #expect(!cfg.ropeParameters.keys.contains("original_max_position_embeddings"))
    }

    private func renderLaguna(_ context: [String: Any]) throws -> String {
        let template = try Template(ChatTemplateFallbacks.lagunaMinimal)
        var values: [String: Value] = [:]
        for (key, value) in context {
            values[key] = try Value(any: value)
        }
        return try template.render(values)
    }

    private func collectParser(
        _ parser: inout ReasoningParser,
        _ text: String
    ) -> (reasoning: String, content: String) {
        var segments = parser.feed(text)
        segments.append(contentsOf: parser.flush())
        var reasoning = ""
        var content = ""
        for segment in segments {
            switch segment {
            case .reasoning(let text):
                reasoning += text
            case .content(let text):
                content += text
            }
        }
        return (reasoning, content)
    }
}

@Suite("Mistral and Ministral focused parser boundaries")
struct MistralMinistralFocusedContractsTests {
    @Test("Mistral3 and Ministral3 stay no-reasoning")
    func mistral3AndMinistral3StayNoReasoning() {
        for modelType in ["mistral3", "mistral3_text", "Mistral3", "ministral3"] {
            #expect(reasoningStampFromModelType(modelType) == "none")
            #expect(ReasoningParser.fromCapabilityName(
                reasoningStampFromModelType(modelType)) == nil)
        }
    }

    @Test("Mistral3 and Ministral3 route to Mistral tool parser")
    func mistral3AndMinistral3ToolParser() {
        for modelType in ["mistral3", "mistral3_text", "ministral3"] {
            #expect(ToolCallFormat.infer(from: modelType) == .mistral)
        }
    }

    @Test("None reasoning stamp leaves literal think tags visible")
    func noneReasoningStampDoesNotHideLiteralThinkTags() {
        let parser = ReasoningParser.fromCapabilityName("none")
        #expect(parser == nil)

        let visible = "<think>literal model text</think>Visible."
        #expect(visible.contains("<think>"))
        #expect(visible.contains("</think>"))
    }
}

@Suite("Mistral3 JANGTQ dispatch focused contracts")
struct Mistral3JANGTQDispatchFocusedTests {
    @Test("mxtq Mistral3 dispatch routes to JANGTQ model")
    func mxtqDispatchRoutesToJANGTQModel() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: minimalMistral3Config(weightFormat: "mxtq", mxtqBits: 2),
            modelType: "mistral3")

        #expect(model is Mistral3TextJANGTQModel)
        let typed = try #require(model as? Mistral3TextJANGTQModel)
        #expect(typed.model.layers.count == 2)
    }

    @Test("mxtq bits propagate into packed dense width")
    func mxtqBitsPropagateIntoPackedDenseWidth() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: minimalMistral3Config(weightFormat: "mxtq", mxtqBits: 4),
            modelType: "mistral3")

        let typed = try #require(model as? Mistral3TextJANGTQModel)
        let qPacked = typed.model.layers[0].attention.wq.packed
        #expect(qPacked.shape == [64, 8])
        #expect(qPacked.dim(-1) == 8)
    }

    @Test("mxfp4 and missing format stay on vanilla Mistral3 path")
    func nonMxtqFormatsStayVanilla() async throws {
        for format in ["mxfp4", nil] as [String?] {
            let model = try await LLMTypeRegistry.shared.createModel(
                configuration: minimalMistral3Config(weightFormat: format, mxtqBits: nil),
                modelType: "mistral3")
            #expect(model is Mistral3TextModel)
            #expect(!(model is Mistral3TextJANGTQModel))
        }
    }

    @Test("mxtq dispatch is case-insensitive")
    func mxtqDispatchIsCaseInsensitive() async throws {
        let model = try await LLMTypeRegistry.shared.createModel(
            configuration: minimalMistral3Config(weightFormat: "MXTQ", mxtqBits: 2),
            modelType: "mistral3")
        #expect(model is Mistral3TextJANGTQModel)
    }

    private func minimalMistral3Config(
        weightFormat: String?,
        mxtqBits: Int?
    ) throws -> Data {
        var dict: [String: Any] = [
            "model_type": "ministral3",
            "vocab_size": 128,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1_000_000.0,
            "head_dim": 16,
            "max_position_embeddings": 512,
            "tie_word_embeddings": true,
            "layer_types": Array(repeating: "full_attention", count: 2),
        ]
        if let weightFormat {
            dict["weight_format"] = weightFormat
        }
        if let mxtqBits {
            dict["mxtq_bits"] = mxtqBits
        }
        return try JSONSerialization.data(withJSONObject: dict)
    }
}

@Suite("Gemma4 VLM focused source contracts")
struct Gemma4VLMFocusedSourceContractsTests {
    @Test("Tokenizer addGenerationPrompt overload preserves Gemma4 fallback")
    func tokenizerAddGenerationPromptOverloadPreservesGemma4Fallback() throws {
        let source = try focusedRepositoryFile(
            "Libraries/MLXHuggingFaceMacros/HuggingFaceIntegrationMacros.swift")
        let overloadMarker = """
        func applyChatTemplate(
                                messages: [[String: any Sendable]],
                                tools: [[String: any Sendable]]?,
                                additionalContext: [String: any Sendable]?,
                                addGenerationPrompt: Bool
        """
        guard let overloadRange = source.range(of: overloadMarker) else {
            Issue.record("Tokenizer bridge addGenerationPrompt overload not found")
            return
        }
        let overload = String(source[overloadRange.lowerBound...])

        #expect(overload.contains("ChatTemplateFallbacks.gemma4Minimal"))
        #expect(overload.contains("ChatTemplateFallbacks.gemma4WithTools"))
        #expect(overload.contains("let dsv4Bos ="))
        #expect(overload.contains("ChatTemplateFallbacks.nemotronMinimal"))
        #expect(overload.contains("let hasGemma4NativeToolSentinels ="))
        #expect(overload.contains("upstream.convertTokenToId(\"<|tool_call>\").flatMap { upstream.convertIdToToken($0) } == \"<|tool_call>\""))
        #expect(overload.contains("upstream.convertTokenToId(\"<|turn>\").flatMap { upstream.convertIdToToken($0) } == \"<|turn>\""))
        #expect(overload.contains("!(chatTemplateTools?.isEmpty ?? true)"))
        // The Gemma-4 tool fallback keys on the SENTINELS only. `<bos>` alone used to be
        // sufficient here, which hijacked any ChatML bundle sharing that bos — ZAYA1-VL-8B
        // received Gemma's `<|turn>`/`<turn|>` markers on every tool turn, echoed them back as
        // literal text and emitted no tool call. Assert the narrow form, and assert the weak
        // disjunct cannot come back.
        #expect(overload.contains("&& hasGemma4NativeToolSentinels"))
        #expect(
            !overload.contains("upstream.bosToken == \"<bos>\" || hasGemma4NativeToolSentinels"))
        #expect(overload.contains("upstream.bosToken == \"<s>\""))
        #expect(overload.contains("upstream.convertTokenToId(\"<|im_end|>\").flatMap { upstream.convertIdToToken($0) } == \"<|im_end|>\""))
        #expect(!overload.contains("upstream.convertTokenToId(\"[AVAILABLE_TOOLS]\")"))
        #expect(!overload.contains("upstream.convertTokenToId(\"<tool_response>\")"))
        #expect(overload.contains("addGenerationPrompt: addGenerationPrompt"))
    }

    @Test("Gemma4 prepare supports pre-encoded audio and rejects unsupported video/raw audio")
    func audioProjectionContractIsPresent() throws {
        let source = try gemma4VLMSource()

        #expect(source.contains("if input.video != nil {"))
        #expect(source.contains("throw VLMError.processing("))
        #expect(source.contains("Gemma4 VLM does not implement video inputs"))
        #expect(source.contains("@ModuleInfo(key: \"embed_audio\") private var embedAudio"))
        #expect(source.contains("audioFeatures.dim(-1) == config.audioEmbedDim"))
        #expect(source.contains("let projectedAudio = embedAudio(audioFeatures).asType(emb.dtype)"))
        #expect(source.contains("MLX.equal(input.text.tokens, MLXArray(Int32(config.audioTokenId)))"))
        #expect(source.contains("let llmTokens = MLX.where("))
        #expect(source.contains("MLXArray(Int32(config.textConfig.padTokenId))"))
        let code = source.filter { !$0.isWhitespace }
        #expect(code.contains("languageModel(llmTokens,inputEmbedding:emb,cache:paddedCache"))
        #expect(!code.contains("prefixShape:input.text.tokens.shape"))
        #expect(!code.contains("languageModel(input.text.tokens,inputEmbedding:emb,cache:paddedCache"))
        #expect(source.contains("Gemma4 raw audio for this bundle declares feature_extractor_type "))
        #expect(!source.contains("Gemma4 unified image inputs are not production-supported yet"))
        #expect(!source.contains("Use text-only for this bundle until the unified media encoder is implemented and proven."))
        #expect(source.contains("featuresList.append(embedVision(unifiedVisionEmbedder(singleImage)))"))
        #expect(!source.contains("nk.hasPrefix(\"embed_audio.\") { continue }"))
    }

    @Test("Gemma4 multimodal projection normalizes before projection")
    func multimodalProjectionNormalizesBeforeProjection() throws {
        let source = try gemma4VLMSource()

        #expect(source.contains("func callAsFunction(_ x: MLXArray) -> MLXArray { proj(rmsNormNoScale(x)) }"))
        #expect(!source.contains("rmsNormNoScale(proj(x))"))
    }

    @Test("Gemma4 processor resolves image token without encode special-token drift")
    func imageTokenIdUsesConvertTokenToId() throws {
        let source = try gemma4VLMSource()

        #expect(source.contains("tokenizer.convertTokenToId(\"<|image|>\")"))
        #expect(source.contains("tokenizer.convertTokenToId(\"<|image>\")"))
        #expect(source.contains("tokenizer.convertTokenToId(\"<image|>\")"))
        #expect(source.contains("var softTokenCounts: [Int] = []"))
        #expect(source.contains("softTokenCounts.append(patchCount / (config.poolingKernelSize * config.poolingKernelSize))"))
        #expect(source.contains("let tokenCount = softTokenIterator.next() ?? config.imageSeqLength"))
        #expect(source.contains("hidden = patchNorm2(hidden)"))
        #expect(source.contains("hidden = posNorm(hidden + posHidden.asType(hidden.dtype))"))
        #expect(!source.contains("BENCH_GEMMA4_UNIFIED_VISION_VARIANT"))
        #expect(source.contains("if let beginImageId { exp.append(beginImageId) }"))
        #expect(source.contains("if let endImageId { exp.append(endImageId) }"))
        #expect(!source.contains("tokenizer.encode(text: \"<|image|>\").last"))
        #expect(source.contains("?? 258880"))
    }

    @Test("Gemma4 unified registry and embedder paths are wired")
    func gemma4UnifiedRegistryAndEmbedderPathsAreWired() throws {
        let vlmFactory = try focusedRepositoryFile("Libraries/MLXVLM/VLMModelFactory.swift")
        let llmFactory = try focusedRepositoryFile("Libraries/MLXLLM/LLMModelFactory.swift")
        let source = try gemma4VLMSource()

        // `createSelecting` + the explicit `init(_:requesting:)` is the spelling that says this family
        // CONSULTS the construction request; a plain `create` here would mean the request is dropped.
        #expect(
            vlmFactory.contains(
                #""gemma4_unified": createSelecting(Gemma4Configuration.self, Gemma4.init(_:requesting:))"#
            ))
        #expect(vlmFactory.contains(#""Gemma4UnifiedProcessor": create("#))
        #expect(llmFactory.contains(#""gemma4_unified": create(Gemma4TextConfiguration.self, Gemma4TextModel.init)"#))
        #expect(llmFactory.contains(#""gemma4_unified_text": create(Gemma4TextConfiguration.self, Gemma4TextModel.init)"#))
        #expect(source.contains("@ModuleInfo(key: \"vision_embedder\")"))
        #expect(source.contains("UnifiedVisionEmbedder"))
        #expect(source.contains("usesUnifiedVisionEmbedder"))
    }

    private func gemma4VLMSource() throws -> String {
        let url = FocusedMLXTestSupport.sourceURL("Libraries/MLXVLM/Models/Gemma4.swift")
        return try String(contentsOf: url, encoding: .utf8)
    }

    private func focusedRepositoryFile(_ relativePath: String) throws -> String {
        let url = FocusedMLXTestSupport.sourceURL(relativePath)
        return try String(contentsOf: url, encoding: .utf8)
    }
}
