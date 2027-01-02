import Foundation
import MLX
import MLXRandom
import Testing

@testable import MLXLMCommon
@testable import MLXVLM

/// Qwen4 counts the positions of a picture differently from its tokens, and its cache carries the difference
/// (`QSAKVCache.mediaPositionOffset`). A stored state may be continued with any picture or text, if that offset counts
/// only the pictures before it.
@Suite("Qwen4 continues a stored chat with a picture", .serialized)
struct Qwen4ExpReuseBeforePictureTests {
    enum Engine: String, CaseIterable, Sendable { case solo, batched, nativeMTP }

    enum Turn: Equatable, Sendable {
        case text(Int)
        case picture(Int)
        /// The model's own answer to the turns before it.
        case answer([Int])
    }

    /// What the first chat holds after the system prompt, what the second one holds, and how much of it is stored.
    struct Pair: Sendable, CustomTestStringConvertible {
        var testDescription: String
        var first: [Turn]
        var second: [Turn]
        var reused: Int
    }

    private static let system = Array(40 ..< 60)
    private static let suffix = [120, 121]
    private static let imageToken = 125
    private static let videoToken = 126
    /// 4 x 8 patches, merged 2 x 2: 8 tokens, but only 4 positions.
    private static let grid = THW(1, 4, 8)

    private static func tokens(_ turn: Turn) -> [Int] {
        switch turn {
        case .text(let seed): [1] + (0 ..< 9).map { 3 + (seed * 5 + $0 * 7) % 30 } + [2]
        case .picture: [1, 124] + Array(repeating: imageToken, count: 8) + [123, 7, 9, 2]
        case .answer(let ids): suffix + ids
        }
    }

    private static let pairs: [Pair] = {
        let text = system.count + tokens(.text(1)).count
        let picture = system.count + tokens(.picture(1)).count
        return [
            Pair(
                testDescription: "a picture after a stored text chat",
                first: [.text(1)], second: [.text(1), .text(2), .picture(1)], reused: text),
            Pair(
                testDescription: "a text chat after a chat with a picture, same system prompt",
                first: [.picture(1)], second: [.text(1)], reused: system.count - 1),
            Pair(
                testDescription: "a second picture",
                first: [.picture(1)], second: [.picture(1), .text(1), .picture(2)], reused: picture),
            Pair(
                testDescription: "another second picture",
                first: [.picture(1), .text(1), .picture(2)], second: [.picture(1), .text(1), .picture(3)],
                reused: picture + tokens(.text(1)).count),
        ]
    }()

    /// More tokens than the budget, and attention reads only the blocks of 4 that its indexer chooses.
    private static let budgets = [128, 16]

    private static func model(budget: Int = 128) throws -> Qwen4Exp {
        let config = try JSONDecoder().decode(
            Qwen4ExpConfiguration.self,
            from: Data(
                """
                {"model_type": "qwen4_exp", "image_token_id": 125, "video_token_id": 126, "vision_start_token_id": 124,
                 "text_config": {
                    "model_type": "qwen4_exp_text", "dtype": "float32", "mamba_ssm_dtype": "float32",
                    "mtp_num_hidden_layers": 1, "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 64,
                    "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16, "linear_num_value_heads": 4,
                    "linear_num_key_heads": 1, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
                    "linear_conv_kernel_dim": 4, "vocab_size": 128, "num_experts": 4, "num_experts_per_tok": 2,
                    "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
                    "layer_types": ["linear_attention", "full_attention"], "full_attention_interval": 2,
                    "hc_count": 4, "hc_lowrank": 8, "ple_layer_ids": [], "indexer_n_heads": 2, "indexer_kv_heads": 1,
                    "indexer_head_dim": 8, "indexer_budget": \(budget), "indexer_compress_ratio": 4,
                    "mrope_section": [1, 1, 0]},
                 "vision_config": {
                    "model_type": "qwen3_vl", "depth": 2, "hidden_size": 64, "intermediate_size": 128,
                    "out_hidden_size": 64, "num_heads": 4, "patch_size": 14, "spatial_merge_size": 2,
                    "temporal_patch_size": 2, "num_position_embeddings": 64}}
                """.utf8))
        MLXRandom.seed(11)
        let model = try Qwen4Exp(config, requesting: [.text, .vision])
        MLX.eval(model)
        return model
    }

    private static func chat(_ turns: [Turn]) -> LMInput {
        let beforeLastTurn = system + turns.dropLast().flatMap(tokens)
        let history = system + turns.flatMap(tokens)
        let ids = history + suffix
        let pictures = turns.compactMap { turn -> MLXArray? in
            guard case .picture(let seed) = turn else { return nil }
            return MLXRandom.normal([grid.product, 1176], key: MLXRandom.key(UInt64(seed)))
        }
        return LMInput(
            text: .init(tokens: MLXArray(ids.map(Int32.init))[.newAxis], tokenIds: ids),
            image: pictures.isEmpty
                ? nil
                : .init(pixels: concatenated(pictures), frames: Array(repeating: grid, count: pictures.count)),
            mediaTokenIds: [imageToken, videoToken],
            cachePrefixTokenCounts: [system.count, history.count], cacheStablePrefixTokenCounts: [system.count],
            cachePreFinalUserBoundary: beforeLastTurn.count)
    }

    private static func coordinator(_ directory: URL) -> CacheCoordinator {
        let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
            usePagedCache: false, enableDiskCache: true, diskCacheDir: directory, modelKey: "qwen4-pictures"))
        coordinator.setHybrid(true, requiresRecurrentSSMCompanion: true, requiresSeparateRecurrentPayload: false)
        coordinator.setGenPromptSuffixTokens(suffix)
        return coordinator
    }

    /// Answers `turns` with `engine`, which stores the chat, and with it the answer if that ends with the token `stop`.
    @discardableResult
    private static func answer(
        _ turns: [Turn], _ engine: Engine, _ model: Qwen4Exp, _ coordinator: CacheCoordinator, stop: Int? = nil
    ) async throws -> [Int] {
        var generated: [Int] = []
        var parameters = GenerateParameters(maxTokens: 3, temperature: 0, prefillStepSize: 512)
        switch engine {
        case .solo:
            var iterator = try TokenIterator(
                input: chat(turns), model: model, parameters: parameters, cacheCoordinator: coordinator)
            while let token = iterator.next(), token != stop { generated.append(token) }
            iterator.storeCacheAfterGeneration(
                generatedTokenIds: stop == nil ? [] : generated, includeGeneratedBoundary: stop != nil)
        case .nativeMTP:
            parameters.draftStrategy = .nativeMTP(depth: 1)
            parameters.nativeMTPDepthPolicy = .fixed
            var iterator = try NativeMTPTokenIterator(
                input: chat(turns), model: model, parameters: parameters, depth: 1, cacheCoordinator: coordinator)
            while let token = iterator.next(), token != stop { generated.append(token) }
            iterator.storeCacheAfterGeneration(
                generatedTokenIds: stop == nil ? [] : generated, includeGeneratedBoundary: stop != nil)
        case .batched:
            let processor = TestInputProcessor()
            var configuration = processor.configuration
            if let stop { configuration.eosTokenIds = [stop] }
            let context = ModelContext(
                configuration: configuration, model: model, processor: processor,
                tokenizer: processor.tokenizer)
            let batch = BatchEngine(context: context, maxBatchSize: 2, cacheCoordinator: coordinator)
            let (_, stream) = await batch.submit(input: chat(turns), parameters: parameters)
            for await event in stream { if case .token(let token) = event { generated.append(token) } }
            await batch.shutdown()
        }
        #expect(coordinator.waitForPendingDiskWrites())
        return generated
    }

    private final class Progress: @unchecked Sendable {
        private let lock = NSLock()
        private var first: Int?
        /// How much of the prompt was there when the reading began.
        var reused: Int { lock.withLock { first ?? -1 } }
        func record(_ progress: PrefillProgress) {
            lock.withLock { if progress.stage == .prefill, first == nil { first = progress.completedUnitCount } }
        }
    }

    /// Reads `turns` and scores one more token: the position offset, the reused tokens and the scores.
    private static func read(
        _ turns: [Turn], _ model: Qwen4Exp, _ coordinator: CacheCoordinator
    ) throws -> (offset: Int?, reused: Int, scores: MLXArray) {
        let progress = Progress()
        let iterator = try TokenIterator(
            input: chat(turns), model: model,
            parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512),
            cacheCoordinator: coordinator, prefillProgressHandler: { progress.record($0) })
        let cache = iterator.cache.map { $0.copy() }
        let scores = model(MLXArray([Int32(3)])[.newAxis], cache: cache)[0, -1]
        MLX.eval(scores)
        return (cache.lazy.compactMap { $0 as? QSAKVCache }.first?.mediaPositionOffset, progress.reused, scores)
    }

    private struct Outcome: Sendable {
        var reused = -1
        var offset: Int?
        var expectedOffset: Int?
        var difference = Float.nan
    }

    private struct Setting: Sendable, CustomTestStringConvertible {
        var engine: Engine
        var budget: Int
        var testDescription: String { "\(engine.rawValue), budget \(budget)" }
        static let all = Engine.allCases.flatMap { engine in budgets.map { Setting(engine: engine, budget: $0) } }
    }

    @Test("The second chat reads only what is new, and scores as a complete run", arguments: pairs, Setting.all)
    private func secondChat(pair: Pair, setting: Setting) async throws {
        let outcome: Outcome = try await MLXMetalTestLock.withLock {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let model = try Self.model(budget: setting.budget)
            let stored = Self.coordinator(root.appendingPathComponent("stored"))
            try await Self.answer(pair.first, setting.engine, model, stored)
            let second = try Self.read(pair.second, model, stored)
            let complete = try Self.read(pair.second, model, Self.coordinator(root.appendingPathComponent("empty")))
            return Outcome(
                reused: second.reused, offset: second.offset, expectedOffset: complete.offset,
                difference: abs(second.scores - complete.scores).max().item(Float.self))
        }
        print("QWEN4_REUSE \(setting.testDescription), \(pair.testDescription): \(outcome)")
        #expect(outcome.reused == pair.reused)
        #expect(outcome.offset == outcome.expectedOffset)
        #expect(outcome.difference < 0.01)
    }

    @Test(
        "A picture after the model's own answer reads only what is new, and scores as a complete run",
        arguments: Setting.all)
    private func pictureAfterAnswer(setting: Setting) async throws {
        let (outcome, first, answer): (Outcome, Int, [Int]) = try await MLXMetalTestLock.withLock {
            let root = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let model = try Self.model(budget: setting.budget)
            let stored = Self.coordinator(root.appendingPathComponent("stored"))
            let unstopped = try await Self.answer(
                [.text(1)], .solo, model, Self.coordinator(root.appendingPathComponent("unused")))
            let stop = try #require(unstopped.last)
            let answer = try await Self.answer([.text(1)], setting.engine, model, stored, stop: stop)
            let turns: [Turn] = [.text(1), .answer(answer + [stop]), .picture(1)]
            let second = try Self.read(turns, model, stored)
            let complete = try Self.read(turns, model, Self.coordinator(root.appendingPathComponent("empty")))
            return (
                Outcome(
                    reused: second.reused, offset: second.offset, expectedOffset: complete.offset,
                    difference: abs(second.scores - complete.scores).max().item(Float.self)),
                Self.chat([.text(1)]).text.tokens.size, answer
            )
        }
        print("QWEN4_REUSE \(setting.testDescription), a picture after the answer \(answer) to \(first) tokens: \(outcome)")
        #expect(answer.count == 2 && !answer.contains { (124 ... 126).contains($0) })
        #expect(outcome.reused >= first + 2)
        #expect(outcome.offset == outcome.expectedOffset)
        #expect(outcome.difference < 0.01)
    }

    @Test("Each picture and video has its tokens, its pixels and its position offset")
    func items() throws {
        try MLXMetalTestLock.withLock {
            let model = try Self.model()
            let picture = Self.tokens(.picture(1))
            // Two pairs of frames; the time is written before each.
            let video = [1, 124] + Array(repeating: Self.videoToken, count: 4) + [30, 124]
                + Array(repeating: Self.videoToken, count: 4) + [2]
            let ids = [5, 6] + picture + [7] + video + picture + [8]
            let videoGrid = THW(2, 4, 4)
            func input(pictures: Int) -> LMInput {
                LMInput(
                    text: .init(tokens: MLXArray(ids.map(Int32.init))[.newAxis], tokenIds: ids),
                    image: .init(
                        pixels: MLXArray.zeros([pictures * Self.grid.product, 1176]),
                        frames: Array(repeating: Self.grid, count: pictures)),
                    video: .init(pixels: MLXArray.zeros([videoGrid.product, 1176]), frames: [videoGrid]),
                    mediaTokenIds: [Self.imageToken, Self.videoToken])
            }
            let itemModel = try #require(model as Any as? any MediaItemPrefixCacheModel)
            #expect(itemModel.mediaItemSpans(in: input(pictures: 1), tokenIds: ids) == nil)
            let spans = try #require(itemModel.mediaItemSpans(in: input(pictures: 2), tokenIds: ids))
            #expect(spans.map(\.kind) == [.image, .video, .image])
            #expect(spans.map(\.pixelRows) == [0 ..< 32, 0 ..< 32, 32 ..< 64])
            #expect(spans.map(\.frameIndex) == [0, 0, 1])

            var images = 0
            var videos = 0
            for (index, span) in spans.enumerated() {
                let media = span.kind == .image ? Self.imageToken : Self.videoToken
                #expect(ids[span.tokenRange.lowerBound] == media)
                #expect(ids[span.tokenRange.upperBound - 1] == media)
                #expect(ids[span.tokenRange].filter { $0 == media }.count == 8)
                if span.kind == .image { images += 1 } else { videos += 1 }
                let prefix = MLXArray(ids[..<span.tokenRange.upperBound].map(Int32.init))[.newAxis]
                let (_, offset) = Qwen3VLLanguage.getRopeIndex(
                    inputIds: prefix, imageGridTHW: Array(repeating: Self.grid, count: images),
                    videoGridTHW: Array(repeating: videoGrid, count: videos), spatialMergeSize: 2,
                    imageTokenId: Self.imageToken, videoTokenId: Self.videoToken, visionStartTokenId: 124)
                #expect(spans[...index].reduce(0) { $0 + $1.rotaryOffset } == offset.item(Int.self))
            }
        }
    }

    /// The prompt may be cut anywhere outside a picture, so also right after the token that announces the next one.
    @Test("A piece that ends before the next picture keeps its positions")
    func pieceEndsBeforeAPicture() throws {
        MLXMetalTestLock.withLock {
            let ids = [5, 6] + Self.tokens(.picture(1)) + Self.tokens(.picture(2))
            func positions(_ ids: [Int], pictures: Int) -> MLXArray {
                Qwen3VLLanguage.getRopeIndex(
                    inputIds: MLXArray(ids.map(Int32.init))[.newAxis],
                    imageGridTHW: Array(repeating: Self.grid, count: pictures), videoGridTHW: nil, spatialMergeSize: 2,
                    imageTokenId: Self.imageToken, videoTokenId: Self.videoToken, visionStartTokenId: 124).0
            }
            let cut = 2 + Self.tokens(.picture(1)).count + 2
            #expect(ids[cut - 1] == 124)
            let piece = positions(Array(ids[..<cut]), pictures: 1)
            #expect(arrayEqual(piece, positions(ids, pictures: 2)[0..., 0..., ..<cut]).item(Bool.self))
        }
    }
}
