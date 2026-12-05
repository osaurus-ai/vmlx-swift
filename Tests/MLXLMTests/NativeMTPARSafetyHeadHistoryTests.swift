import Foundation
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import MLXLMCommon
@testable import MLXVLM

#if DEBUG
/// The AR-safety governor decodes some stretches autoregressively: the two seed steps of every request, and each
/// paused stretch (here the 256-token calibration, which pauses inside a real verify cycle). None of them may cost
/// the MTP head its history. After every verify cycle the head holds one row per confirmed position, plus the current
/// drafts' speculative rows: the n primed prompt rows, unchanged (the last pairs the prompt with the first sampled
/// token), then one row per later sampled token.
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
        var failures: [String] = []
    }

    /// Runs until `cycles` verify cycles have run. Before every `calibrateEvery`-th cycle `tokenCount` jumps 300
    /// ahead, so that cycle pauses for the governor's AR calibration; the jump is subtracted again when counting.
    private func run(
        _ model: Qwen4Exp, prompt: [Int32], depth: Int, adaptive: Bool, primed: Bool, cycles: Int,
        calibrateEvery: Int?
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
        while iterator.verifyCalls < cycles, result.emitted.count < 4 * cycles + 64 {
            let before = iterator.verifyCalls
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
    }

    func testSeedStepsKeepThePrimedPrompt() throws {
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor and the aligned head cache") }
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
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor and the aligned head cache") }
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

    /// A stretch longer than `arPendingLimit` commits all its pairs but the newest early. With the limit at 1,
    /// every two-step stretch (the seed's and each calibration's) takes that path.
    func testLongStretchesCommitEarlyAndKeepEveryConfirmedPair() throws {
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor and the aligned head cache") }
        try MLXMetalTestLock.withLock {
            let prompt: [Int32] = [4, 9, 1, 16, 25, 36, 49, 64, 81, 100, 121]
            let result = try NativeMTPTokenIterator.$testingARPendingLimit.withValue(1) {
                try run(
                    try model(seed: 7388), prompt: prompt, depth: 1, adaptive: false, primed: true, cycles: 24,
                    calibrateEvery: 5)
            }
            XCTAssertGreaterThanOrEqual(result.calibrationPauses, 3, "the calibration must pause in real cycles")
            XCTAssertEqual(result.failures, [], "an early commit must keep every confirmed pair")
        }
    }

    func testDeeperDraftsTrimTheirSpeculativeRowsAtResume() throws {
        guard governorOn else { throw XCTSkip("Needs the AR-safety governor and the aligned head cache") }
        try MLXMetalTestLock.withLock {
            let prompt: [Int32] = [2, 3, 5, 7, 11, 13, 17]
            // The first cycle only: Qwen4Exp's GDN caches cannot be trimmed, so a later depth change may
            // legitimately restart the head (`canPreserveHeadOnAdaptiveDemotion`). The resume after the seed must
            // drop the first drafts' two speculative rows before it commits the seed's pairs.
            let result = try run(
                try model(seed: 7389), prompt: prompt, depth: 3, adaptive: false, primed: true, cycles: 1,
                calibrateEvery: nil)
            XCTAssertEqual(result.checkedCycles, 1)
            XCTAssertEqual(result.failures, [])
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
