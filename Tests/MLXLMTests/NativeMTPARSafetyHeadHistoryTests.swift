import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import MLXLMCommon
@testable import MLXVLM

#if DEBUG
/// The AR-safety governor decodes two short stretches autoregressively: the two seed steps of every request, and each
/// two-step calibration, which pauses inside a real verify cycle. Neither may cost the MTP head its history
/// (`preservePrimedHeadAcrossShortAR`), and nor may the governor's wall-clock demotion when the cycle it happens in
/// allows it (`canPreserveHeadOnAdaptiveDemotion`). After every verify cycle the head holds one row per confirmed
/// position, plus the current drafts' speculative rows: the n primed prompt rows, unchanged (the last pairs the prompt
/// with the first sampled token), then one row per later sampled token.
final class NativeMTPARSafetyHeadHistoryTests: XCTestCase {
    private func model(seed: UInt64) throws -> Qwen4Exp {
        MLXRandom.seed(seed)
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(Self.config.utf8))
        return Qwen4Exp(config)
    }

    private struct Run {
        var emitted: [Int] = []
        var checkedCycles = 0
        var calibrationPauses = 0
        var demotions = 0
        var headRefreshes = 0
        var failures: [String] = []
    }

    /// Runs until `cycles` verify cycles have run. Before every `calibrateEvery`-th cycle `tokenCount` jumps 300
    /// ahead, so that cycle pauses for the governor's AR calibration; the jump is subtracted again when counting.
    /// After `loseAfter` cycles the governor is seeded with a 1 µs AR step, so its next judgement, a full window
    /// later and inside a real verify cycle, finds speculation slower than AR and demotes.
    private func run(
        _ model: Qwen4Exp, prompt: [Int32], depth: Int, adaptive: Bool, primed: Bool, cycles: Int,
        calibrateEvery: Int?, loseAfter: Int? = nil
    ) throws -> Run {
        let previous = NativeMTPPromptPrimer.enabled
        NativeMTPPromptPrimer.enabled = primed
        defer { NativeMTPPromptPrimer.enabled = previous }
        var parameters = GenerateParameters(maxTokens: 1_000_000, temperature: 0)
        parameters.draftStrategy = .nativeMTP(depth: depth)
        parameters.nativeMTPDepthPolicy = adaptive ? .adaptive(maximumDepth: depth) : .fixed
        var iterator = try NativeMTPTokenIterator(
            input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: parameters, depth: depth)
        let n = prompt.count
        let primedRows = primed ? iterator.promptPrimedRows : 0
        let promptKeys = iterator.mtpCache[0].state[0][0..., 0..., 0 ..< primedRows, 0...]
        MLX.eval(promptKeys)
        var result = Run()
        var jumped = 0
        var losing = false
        while iterator.verifyCalls < cycles, result.emitted.count < 4 * cycles + 64 {
            if let after = loseAfter, !losing, iterator.verifyCalls >= after,
                !iterator.testingGovernorSnapshot.paused, iterator.testingHeadRows.queuedTokens == 0
            {
                // The ring's first sample at time 0 makes the window's mean cost the whole uptime, and every real
                // cycle costs more than 1 µs per token, so both the mean and the median lose.
                iterator.testingSeedMeasuredGovernor(depth: depth, now: 0, arStepSec: 1e-6)
                losing = true
            }
            let before = iterator.verifyCalls
            let depthBefore = iterator.testingGovernorSnapshot.depth
            let refreshesBefore = iterator.mtpCacheRefreshCount
            let wasPaused = iterator.testingGovernorSnapshot.paused
            if let every = calibrateEvery, before > 0, before % every == 0, !wasPaused,
                iterator.testingHeadRows.queuedTokens == 0
            {
                iterator.tokenCount += 300
                jumped += 300
            }
            guard let token = iterator.next() else { break }
            result.emitted.append(token)
            let snapshot = iterator.testingGovernorSnapshot
            if snapshot.paused, !wasPaused, iterator.verifyCalls > before { result.calibrationPauses += 1 }
            guard iterator.verifyCalls > before else { continue }
            result.checkedCycles += 1
            if snapshot.depth < depthBefore { result.demotions += 1 }
            result.headRefreshes += iterator.mtpCacheRefreshCount - refreshesBefore
            let head = iterator.testingHeadRows
            let sampled = iterator.tokenCount - jumped + head.queuedTokens
            // Unprimed, the head's history begins with the first draft's pair (h_n, second token).
            let expected = (primed ? n + sampled - 1 : sampled - 1) + head.speculative
            if head.rows != expected {
                result.failures.append(
                    "cycle \(iterator.verifyCalls) (paused \(snapshot.paused), depth \(snapshot.depth)): head rows "
                        + "\(head.rows), expected \(expected) (sampled \(sampled), speculative \(head.speculative))")
            }
            if primedRows > 0 {
                // A head cache that was just replaced has no state yet: its primed rows are gone too.
                let state = iterator.mtpCache[0].state
                if state.isEmpty || state[0].dim(2) < primedRows
                    || abs(state[0][0..., 0..., 0 ..< primedRows, 0...] - promptKeys).max().item(Float.self) != 0
                {
                    result.failures.append("cycle \(iterator.verifyCalls): the primed prompt rows changed")
                }
            }
        }
        return result
    }

    private var governorOn: Bool {
        let env = ProcessInfo.processInfo.environment
        return env["VMLX_NATIVE_MTP_AR_SAFETY"] != "0" && env["VMLX_MTP_ALIGNED_HEAD_CACHE"] != "0"
            && env["VMLX_MTP_PRESERVE_PRIMED_HEAD"] != "0"
    }

    func testSeedStepsKeepThePrimedPrompt() throws {
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor, the aligned head cache and head preservation") }
        try MLXMetalTestLock.withLock {
            let prompt: [Int32] = [3, 7, 11, 5, 19, 2, 23, 13, 29]
            let result = try run(
                try model(seed: 7387), prompt: prompt, depth: 1, adaptive: false, primed: true, cycles: 1,
                calibrateEvery: nil)
            XCTAssertEqual(result.checkedCycles, 1)
            XCTAssertEqual(result.failures, [], "the seed's two AR steps must not cost the head its history")
        }
    }

    func testCalibrationPausesKeepEveryConfirmedPair() throws {
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor, the aligned head cache and head preservation") }
        try MLXMetalTestLock.withLock {
            let prompt: [Int32] = [4, 9, 1, 16, 25, 36, 49, 64, 81, 100, 121]
            let on = try run(
                try model(seed: 7388), prompt: prompt, depth: 1, adaptive: false, primed: true, cycles: 24,
                calibrateEvery: 5)
            XCTAssertGreaterThanOrEqual(on.calibrationPauses, 3, "the calibration must pause in real cycles")
            XCTAssertEqual(on.failures, [], "a pause and its resume must keep every confirmed pair")
            let off = try run(
                try model(seed: 7388), prompt: prompt, depth: 1, adaptive: false, primed: false, cycles: 24,
                calibrateEvery: 5)
            XCTAssertEqual(off.failures, [])
            let shared = min(on.emitted.count, off.emitted.count)
            XCTAssertGreaterThan(shared, 24)
            XCTAssertEqual(
                Array(on.emitted.prefix(shared)), Array(off.emitted.prefix(shared)),
                "the head only proposes: its history must not change greedy output")
        }
    }

    func testDeeperDraftsTrimTheirSpeculativeRowsAtResume() throws {
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor, the aligned head cache and head preservation") }
        try MLXMetalTestLock.withLock {
            let prompt: [Int32] = [2, 3, 5, 7, 11, 13, 17]
            // The first cycle only: the resume after the seed must drop the first drafts' two speculative rows
            // before it commits the seed's pairs. (A later demotion keeps the head too; see
            // `testGovernorDemotionKeepsEveryConfirmedPair`.)
            let result = try run(
                try model(seed: 7389), prompt: prompt, depth: 3, adaptive: false, primed: true, cycles: 1,
                calibrateEvery: nil)
            XCTAssertEqual(result.checkedCycles, 1)
            XCTAssertEqual(result.failures, [])
        }
    }

    /// The governor's wall-clock demotion runs inside a verify cycle, after the target's commit. Since #844 it keeps
    /// the head whenever that cycle allows it (`canPreserveHeadOnAdaptiveDemotion`), as the acceptance controller's
    /// demotion does; before, it replaced the head cache on every demotion. Qwen4Exp's greedy verify is staged, so
    /// its hybrid caches allow it.
    func testGovernorDemotionKeepsEveryConfirmedPair() throws {
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor, the aligned head cache and head preservation") }
        try MLXMetalTestLock.withLock {
            let prompt: [Int32] = [6, 28, 12, 44, 3, 91, 17, 60]
            let result = try run(
                try model(seed: 7390), prompt: prompt, depth: 3, adaptive: false, primed: true, cycles: 20,
                calibrateEvery: nil, loseAfter: 2)
            XCTAssertEqual(result.demotions, 1, "the governor must demote once, inside a real verify cycle")
            XCTAssertEqual(result.headRefreshes, 0, "the demotion must not replace the head cache")
            XCTAssertEqual(result.failures, [], "the demotion must keep every confirmed pair")
        }
    }

    private static let config = #"""
    {"model_type":"qwen4_exp","text_config":{
      "model_type":"qwen4_exp_text","dtype":"float32","mamba_ssm_dtype":"float32",
      "mtp_num_hidden_layers":1,"hidden_size":64,"num_hidden_layers":2,
      "intermediate_size":64,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":16,
      "linear_num_value_heads":4,"linear_num_key_heads":1,"linear_key_head_dim":16,
      "linear_value_head_dim":16,"linear_conv_kernel_dim":4,"vocab_size":128,
      "num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":16,
      "shared_expert_intermediate_size":16,"layer_types":["linear_attention","full_attention"],
      "hc_count":4,"hc_lowrank":8,"ple_layer_ids":[],"ple_embed_dim":64,
      "ple_conv_kernel_size":4,"ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":101,
      "make_ngram_vocab_size_divisible_by":128,"seed":1234,"split_ngram_parts":4,
      "indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":8,
      "indexer_budget":32,"indexer_compress_ratio":4}}
    """#
}
#endif
