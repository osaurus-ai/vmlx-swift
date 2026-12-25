// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

#if canImport(CoreImage)
import CoreImage
#endif
import Foundation
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXNN
import Testing
import VMLXTokenizers

@testable import MLXVLM

@Suite("Unlimited-SVG / DeepseekOCR Runtime & Parser Contracts", .serialized)
struct UnlimitedSVGDeepseekOCRTests {

    @Test("deepseekocr and deepseek_vl_v2 never trigger DeepSeek reasoning or GLM4 tool parsers")
    func deepseekOCRExcludedFromReasoningAndToolParsers() {
        for mt in ["deepseekocr", "DeepseekOCR", "deepseek_vl_v2", "deepseek-vl-v2"] {
            #expect(reasoningStampFromModelType(mt) == "none")
            #expect(ReasoningParser.fromCapabilityName(mt) == nil)
            #expect(ToolCallFormat.fromCapabilityName(mt) == nil)
            #expect(ToolCallFormat.infer(from: mt) == nil)
        }

        // Control: actual DeepSeek reasoning/tool families stay unaffected.
        #expect(reasoningStampFromModelType("deepseek_v4") == "think_xml")
        #expect(reasoningStampFromModelType("deepseek_r1") == "think_xml")
        #expect(ReasoningParser.fromCapabilityName("deepseek_r1") != nil)
        #expect(ToolCallFormat.fromCapabilityName("deepseek_v4") == .dsml)
        #expect(ToolCallFormat.fromCapabilityName("deepseek_v41") == .dsmlV41)
        #expect(ToolCallFormat.fromCapabilityName("deepseek_v3") == .glm4)
    }

    #if canImport(CoreImage)
    @Test("DeepseekOCRProcessor handles literal <image> markers, pasted SVG <image> tags, multi-turn history, and flattens alpha onto white")
    func processorHandlesMarkersAlphaAndMultiTurn() async throws {
        let configJSON = Data("""
            {
              "model_type": "deepseekocr",
              "image_token_index": 128815
            }
            """.utf8)
        let config = try JSONDecoder().decode(DeepseekOCRConfiguration.self, from: configJSON)
        struct ByteTokenizer: MLXLMCommon.Tokenizer {
            func encode(text: String) -> [Int] { text.utf8.map(Int.init) }
            func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
                String(decoding: tokenIds.compactMap { UInt8(exactly: $0) }, as: UTF8.self)
            }
            func convertTokenToId(_ token: String) -> Int? { nil }
            func convertIdToToken(_ id: Int) -> String? { nil }
            var bosToken: String? { nil }
            var bosTokenId: Int? { 0 }
            var eosToken: String? { nil }
            var eosTokenId: Int? { 1 }
            var unknownToken: String? { nil }
            var unknownTokenId: Int? { nil }
            func applyChatTemplate(messages: [[String: any Sendable]]) throws -> [Int] { [] }
            func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?) throws -> [Int] { [] }
            func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?, additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
        }
        let processor = DeepseekOCRProcessor(config, tokenizer: ByteTokenizer())

        // Transparent 64x64 image (alpha = 0 everywhere). After flattenAlpha -> white (1.0),
        // normalized with mean=0.5, std=0.5 -> +1.0 everywhere inside the square!
        let transparent = CIImage(color: CIColor(red: 0, green: 0, blue: 0, alpha: 0))
            .cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))

        // 1. README-style prompt already containing "<image> SVG:" must NOT crash.
        let readmeInput = UserInput(prompt: .text("<image> SVG:"), images: [.ciImage(transparent)])
        let preparedReadme = try await processor.prepare(input: readmeInput)
        let readmeIds = preparedReadme.text.tokens.reshaped(-1).asArray(Int32.self)
        let imageCount = readmeIds.filter { $0 == 128815 }.count
        // 1024 global view: (16 + 1) * 16 + 1 = 273 image tokens.
        #expect(imageCount == 273)

        // Verify alpha was flattened onto white (+1.0 normalized, not 0.0 mid-gray!).
        let pixels = try #require(preparedReadme.image?.pixels).asType(.float32)
        MLX.eval(pixels)
        #expect(pixels.mean().item(Float.self) > 0.95)

        // 2. Prompt pasting an SVG containing literal `<image>` tags must NOT crash with precondition.
        let svgPrompt = "Edit this SVG: <svg><image href=\"foo.png\"/><image>bar</image></svg>"
        let svgInput = UserInput(prompt: .text(svgPrompt), images: [.ciImage(transparent)])
        let preparedSVG = try await processor.prepare(input: svgInput)
        let svgIds = preparedSVG.text.tokens.reshaped(-1).asArray(Int32.self)
        #expect(svgIds.filter { $0 == 128815 }.count == 273)

        // 3. Multi-turn chat preserves assistant SVG context (more tokens than single-turn user only).
        let singleTurn = UserInput(prompt: .chat([.user("Make it blue")]))
        let multiTurn = UserInput(prompt: .chat([
            .user("SVG:"),
            .assistant("<svg><circle r=\"10\"/></svg>"),
            .user("Make it blue"),
        ]))
        let singlePrepared = try await processor.prepare(input: singleTurn)
        let multiPrepared = try await processor.prepare(input: multiTurn)
        #expect(multiPrepared.text.tokens.size > singlePrepared.text.tokens.size)
        let multiText = ByteTokenizer().decode(
            tokenIds: multiPrepared.text.tokens.reshaped(-1).asArray(Int32.self).dropFirst().map(Int.init),
            skipSpecialTokens: false)
        #expect(multiText.contains("<svg><circle r=\"10\"/></svg>"))
        #expect(multiText.contains("Make it blue"))
    }
    #endif

    @Test("DeepseekOCR.prepare chunks long prompts, reports monotonic progress, and returns last-row logits")
    func prepareChunksAndReturnsLastRowLogits() throws {
        try MLXMetalTestLock.withLock {
            let configJSON = Data("""
                {
                  "model_type": "deepseekocr",
                  "language_config": {
                    "vocab_size": 128,
                    "hidden_size": 64,
                    "intermediate_size": 64,
                    "moe_intermediate_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 4,
                    "n_shared_experts": 1,
                    "n_routed_experts": 4,
                    "num_experts_per_tok": 2,
                    "first_k_dense_replace": 1,
                    "max_position_embeddings": 1024
                  },
                  "projector_config": {
                    "projector_type": "linear",
                    "input_dim": 64,
                    "n_embed": 64
                  }
                }
                """.utf8)
            let config = try JSONDecoder().decode(DeepseekOCRConfiguration.self, from: configJSON)
            let model = DeepseekOCR(config)
            MLX.eval(model)

            let tokens = MLXArray((1 ... 18).map(Int32.init)).reshaped(1, 18)

            // Unchunked reference.
            let refCache = model.newCache(parameters: nil)
            let refFull = model(tokens, cache: refCache)[0..., 17 ..< 18, 0...]
            MLX.eval(refFull)

            // Chunked prepare (windowSize = 6 -> 3 chunks) with progress capture.
            final class ProgressBox: @unchecked Sendable {
                let lock = NSLock()
                var updates: [Int] = []
                func record(_ v: Int) {
                    lock.lock()
                    updates.append(v)
                    lock.unlock()
                }
            }
            let box = ProgressBox()
            let chunkCache = model.newCache(parameters: nil)
            let prepared = try PrefillProgressReporter.withHandler({ box.record($0) }) {
                try model.prepare(LMInput(tokens: tokens), cache: chunkCache, windowSize: 6)
            }
            guard case .logits(let out) = prepared else {
                Issue.record("Expected .logits from DeepseekOCR.prepare")
                return
            }
            MLX.eval(out.logits)

            #expect(out.logits.shape == [1, 1, 128])
            #expect(box.updates == [6, 12, 18])
            let diff = max(abs(out.logits.asType(.float32) - refFull.asType(.float32))).item(Float.self)
            #expect(diff < 5e-3)
        }
    }

    #if canImport(CoreImage)
    @Test("Opt-in live BatchEngine E2E proof for Unlimited-SVG-JANG_4K and Unlimited-SVG-MXFP8")
    func liveUnlimitedSVGBatchEngineE2E() async throws {
        guard let rootPath = ProcessInfo.processInfo.environment["VMLX_UNLIMITED_SVG_LIVE_DIR"],
            !rootPath.isEmpty
        else { return }
        let root = URL(fileURLWithPath: rootPath)
        let imageURL = root.appendingPathComponent("test_logo.png")
        guard FileManager.default.fileExists(atPath: imageURL.path) else {
            Issue.record("Missing test image at \(imageURL.path)")
            return
        }

        for bundleName in ["Unlimited-SVG-JANG_4K", "Unlimited-SVG-MXFP8"] {
            let modelDir = root.appendingPathComponent(bundleName)
            guard FileManager.default.fileExists(atPath: modelDir.appendingPathComponent("config.json").path) else {
                Issue.record("Missing bundle at \(modelDir.path)")
                continue
            }

            let tLoad = CFAbsoluteTimeGetCurrent()
            nonisolated(unsafe) let context = try await MLXLMCommon.loadModel(
                from: modelDir, using: #huggingFaceTokenizerLoader(),
                loadConfiguration: .osaurusProduction)
            let loadSec = CFAbsoluteTimeGetCurrent() - tLoad

            // 1. Verify factory parser stamps: NO DeepSeek reasoning, NO GLM4 tool parser.
            #expect(context.configuration.reasoningParserName == "none")
            #expect(context.configuration.toolCallFormat == nil)

            // 2. Run through real BatchEngine + CacheCoordinator (L2 DiskCache) + compiled decode.
            let diskDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("unlimited-svg-disk-\(bundleName)-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: diskDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: diskDir) }

            let coordinator = CacheCoordinator(config: CacheCoordinatorConfig(
                usePagedCache: false,
                enableDiskCache: true,
                diskCacheMaxGB: 1.0,
                diskCacheDir: diskDir))
            let engine = BatchEngine(
                context: context,
                maxBatchSize: 1,
                cacheCoordinator: coordinator)

            // Turn 1: transparent PNG with README-style "<image> SVG:" prompt.
            var userInput = UserInput(
                prompt: .text("<image> SVG:"),
                images: [.url(imageURL)])
            userInput.additionalContext = ["cache_scope_salt": "test_logo_v1"]
            nonisolated(unsafe) let lmInput1 = try await context.processor.prepare(input: userInput)

            let params = GenerateParameters(
                maxTokens: 220,
                enableCompiledBatchDecode: true,
                temperature: 0.0)
            let stream1 = await engine.generate(input: lmInput1, parameters: params)
            var chunks1 = ""
            var reasoning1 = ""
            var toolCalls1 = 0
            var info1: GenerateCompletionInfo?
            for await event in stream1 {
                switch event {
                case .chunk(let s): chunks1 += s
                case .reasoning(let s): reasoning1 += s
                case .toolCall: toolCalls1 += 1
                case .info(let i): info1 = i
                case .prefillProgress: break
                default: break
                }
            }
            print(String(
                format: "[LIVE %@] load=%.2fs gen=%d tok @ %.1f tok/s reasoning=%d toolCalls=%d",
                bundleName, loadSec, info1?.generationTokenCount ?? 0,
                info1?.tokensPerSecond ?? 0, reasoning1.count, toolCalls1))
            print("[LIVE \(bundleName)] SVG:\n\(chunks1)")

            #expect(reasoning1.isEmpty, "SVG output must NEVER be swallowed into reasoning")
            #expect(toolCalls1 == 0, "SVG output must NEVER emit spurious tool calls")
            #expect(chunks1.contains("<svg"), "Expected valid <svg> output in visible chunk channel")
            #expect(chunks1.contains("</svg>"), "Expected complete </svg> closing tag")
            #expect(!chunks1.contains("#808080"), "Transparent PNG should flatten onto white, not #808080 gray")

            // Turn 2: exact same image + follow-up suffix -> exercises L2 disk cache restore + skip-vision!
            var turn2Input = UserInput(
                prompt: .text("<image> SVG:"),
                images: [.url(imageURL)])
            turn2Input.additionalContext = ["cache_scope_salt": "test_logo_v1"]
            nonisolated(unsafe) let lmInput2 = try await context.processor.prepare(input: turn2Input)
            let stream2 = await engine.generate(input: lmInput2, parameters: params)
            var chunks2 = ""
            var info2: GenerateCompletionInfo?
            for await event in stream2 {
                switch event {
                case .chunk(let s): chunks2 += s
                case .info(let i): info2 = i
                default: break
                }
            }
            print(String(
                format: "[LIVE %@ Turn2-Cached] gen=%d tok @ %.1f tok/s promptTime=%.3fs",
                bundleName, info2?.generationTokenCount ?? 0,
                info2?.tokensPerSecond ?? 0, info2?.promptTime ?? -1))
            #expect(chunks2.contains("<svg"))

            // Turn 3: TurboQuant KV ON with BatchEngine!
            nonisolated(unsafe) let lmInput3 = try await context.processor.prepare(input: userInput)
            let tqParams = GenerateParameters(
                maxTokens: 160,
                kvMode: .turboQuant(keyBits: 4, valueBits: 4),
                enableCompiledBatchDecode: true,
                temperature: 0.0)
            let stream3 = await engine.generate(input: lmInput3, parameters: tqParams)
            var chunks3 = ""
            var info3: GenerateCompletionInfo?
            for await event in stream3 {
                switch event {
                case .chunk(let s): chunks3 += s
                case .info(let i): info3 = i
                default: break
                }
            }
            print(String(
                format: "[LIVE %@ Turn3-TQ44] gen=%d tok @ %.1f tok/s",
                bundleName, info3?.generationTokenCount ?? 0,
                info3?.tokensPerSecond ?? 0))
            #expect(chunks3.contains("<svg"))
        }
    }
    #endif
}
