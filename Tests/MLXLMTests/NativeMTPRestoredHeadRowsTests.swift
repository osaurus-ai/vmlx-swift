import Foundation
import MLX
import MLXRandom
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

/// A request whose prompt the cache restores prefills only the uncached tail, so prompt priming alone folds only the
/// tail into the MTP head and the head drafts without the prompt. Live in Osaurus (Granite Docling 2B, fixed depth 3,
/// a repeated 8013-token page): 1 primed row instead of 8013, 1.27 instead of 3.51 committed tokens per verify, and
/// decode at half speed. The coordinator keeps the head's prompt rows, so a restored request starts from them.
final class NativeMTPRestoredHeadRowsTests: XCTestCase {
    private func model(seed: UInt64) throws -> Qwen4Exp {
        MLXRandom.seed(seed)
        let config = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self, from: Data(Self.config.utf8))
        return Qwen4Exp(config)
    }

    private func parameters(tokens: Int) -> GenerateParameters {
        var parameters = GenerateParameters(maxTokens: tokens, temperature: 0, prefillStepSize: 4)
        parameters.draftStrategy = .nativeMTP(depth: 1)
        parameters.nativeMTPDepthPolicy = .fixed
        return parameters
    }

    /// The chat template's generation prompt, which every request ends with and no boundary includes.
    private static let suffix = [120, 121]

    /// As Osaurus runs it by default: block disk cache on, one coordinator per loaded model for all its requests.
    private func coordinator(_ key: String, root: URL) -> CacheCoordinator {
        let coordinator = CacheCoordinator(
            config: .init(
                usePagedCache: false, enableDiskCache: true, diskCacheDir: root, modelKey: key))
        coordinator.setGenPromptSuffixTokens(Self.suffix)
        return coordinator
    }

    /// A chat request: the rendered messages (`body`, one message boundary at `system`) and the generation prompt.
    private func request(_ body: [Int], system: Int = 3) -> LMInput {
        let ids = body + Self.suffix
        return LMInput(
            tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count), tokenIds: ids,
            cachePrefixTokenCounts: [system, body.count], cacheStablePrefixTokenCounts: [system])
    }

    /// Runs one request to the end and stores its boundaries, as the engines do.
    private func serve(
        _ model: Qwen4Exp, _ body: [Int], coordinator: CacheCoordinator?, tokens: Int = 8
    )
        throws -> (emitted: [Int], primedRows: Int, restored: Int, head: [KVCache])
    {
        var iterator = try NativeMTPTokenIterator(
            input: request(body),
            model: model, parameters: parameters(tokens: tokens), depth: 1,
            cacheCoordinator: coordinator)
        let primedRows = iterator.promptPrimedRows
        let restored = iterator.promptRestoredTokens
        let head = iterator.mtpCache.map { $0.copy() }
        var emitted: [Int] = []
        while let token = iterator.next() { emitted.append(token) }
        iterator.storeCacheAfterGeneration(
            generatedTokenIds: emitted, includeGeneratedBoundary: false)
        return (emitted, primedRows, restored, head)
    }

    private func maxDifference(_ a: [KVCache], _ b: [KVCache], rows: Int) -> Float {
        var worst: Float = 0
        for (x, y) in zip(a, b) {
            for (p, q) in zip(x.state, y.state) where p.ndim == 4 && q.ndim == 4 {
                guard p.dim(2) >= rows, q.dim(2) >= rows else { return .infinity }
                let lhs = p[0..., 0..., 0 ..< rows, 0...].asType(.float32)
                let rhs = q[0..., 0..., 0 ..< rows, 0...].asType(.float32)
                worst = Swift.max(worst, abs(lhs - rhs).max().item(Float.self))
            }
        }
        return worst
    }

    func testRepeatedPromptPrimesTheHeadLikeAColdPrefill() throws {
        try MLXMetalTestLock.withLock {
            let real = try model(seed: 7201)
            // 13 + 2 tokens: not a multiple of the prefill step.
            let body = [3, 7, 11, 5, 19, 2, 23, 13, 29, 31, 37, 41, 43]
            let promptCount = body.count + Self.suffix.count
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(
                UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: root) }
            let shared = coordinator("t403-repeat", root: root)
            let first = try serve(real, body, coordinator: shared)
            XCTAssertEqual(first.restored, 0)
            XCTAssertEqual(
                first.primedRows, promptCount,
                "the first request prefills and primes the whole prompt")

            let repeated = try serve(real, body, coordinator: shared)
            let cold = try serve(real, body, coordinator: nil)
            XCTAssertEqual(cold.restored, 0)
            XCTAssertGreaterThan(
                repeated.restored, 0, "the repeat must take its prompt from the cache")
            XCTAssertEqual(
                repeated.primedRows, cold.primedRows,
                "a restored prompt must give the head every prompt row a cold prefill gives it")
            XCTAssertEqual(repeated.head.first?.offset, cold.head.first?.offset)
            // Rows of the restored part come from the store: the first request's rows, bit for bit.
            XCTAssertEqual(
                maxDifference(repeated.head, first.head, rows: repeated.restored), 0,
                "the restored rows are the rows the first request primed")
            // Against a cold prime without a coordinator only float noise remains: the coordinator splits the
            // prefill at the canonical boundary, which moves the trunk's hidden states by an ulp or so.
            let segmentation = maxDifference(first.head, cold.head, rows: promptCount - 1)
            XCTAssertLessThan(segmentation, 1e-5)
            XCTAssertLessThanOrEqual(
                maxDifference(repeated.head, cold.head, rows: promptCount - 1), 1e-5,
                "the head equals a cold prime's up to prefill segmentation")
            XCTAssertEqual(
                repeated.emitted, cold.emitted, "the head only proposes: output must not change")
        }
    }

    func testTheSwitchRestoresTailOnlyPriming() throws {
        try MLXMetalTestLock.withLock {
            let previous = NativeMTPHeadRowStore.enabled
            NativeMTPHeadRowStore.enabled = false
            defer { NativeMTPHeadRowStore.enabled = previous }
            let real = try model(seed: 7202)
            let body = [3, 7, 11, 5, 19, 2, 23, 13, 29, 31, 37, 41, 43]
            let root = FileManager.default.temporaryDirectory.appendingPathComponent(
                UUID().uuidString)
            defer { try? FileManager.default.removeItem(at: root) }
            let shared = coordinator("t403-switch", root: root)
            _ = try serve(real, body, coordinator: shared)
            let repeated = try serve(real, body, coordinator: shared)
            XCTAssertEqual(repeated.restored, body.count)
            XCTAssertEqual(
                repeated.primedRows, Self.suffix.count, "off: only the uncached tail is primed")
            XCTAssertEqual(shared.nativeMTPHeadRows.count, 0, "off: nothing is kept")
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
