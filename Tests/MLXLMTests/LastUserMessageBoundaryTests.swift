import CoreImage
import Foundation
import MLX
import MLXLMCommon
import Testing

@testable import MLXLLM
@testable import MLXVLM

/// Every engine cuts a chat before its last user message, and keeps the state there, only if the processor says
/// where that message starts. A processor that leaves it out makes an edited message prefill the whole chat again.
@Suite("Processors declare where the last user message starts", .serialized)
struct LastUserMessageBoundaryTests {
    /// One token per byte, per role, per message end and per special token.
    struct ChatTokenizer: GenerationPromptControllableTokenizer {
        static let user = 11
        /// What the model's template renders for an image.
        var image: [Int] = []
        var special: [String: Int] = [:]

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { special[token] }
        func convertIdToToken(_ id: Int) -> String? { special.first { $0.value == id }?.key }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var rest = Substring(text)
            var tokens: [Int] = []
            while let character = rest.first {
                if let (token, id) = special.first(where: { rest.hasPrefix($0.key) }) {
                    tokens.append(id)
                    rest = rest.dropFirst(token.count)
                } else {
                    tokens += String(character).utf8.map { 100 + Int($0) }
                    rest = rest.dropFirst()
                }
            }
            return tokens
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            try applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext, addGenerationPrompt: true)
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?, addGenerationPrompt: Bool
        ) throws -> [Int] {
            let roles = ["system": 10, "user": Self.user, "assistant": 12]
            var tokens = [1]
            for message in messages {
                tokens.append(roles[message["role"] as? String ?? ""] ?? 13)
                if let text = message["content"] as? String {
                    tokens += encode(text: text, addSpecialTokens: false)
                }
                // Generators build the parts as [String: String] or as [String: any Sendable].
                for case let part as [String: Any] in message["content"] as? [Any] ?? [] {
                    tokens += part["type"] as? String == "image"
                        ? image : encode(text: part["text"] as? String ?? "", addSpecialTokens: false)
                }
                tokens.append(20)
            }
            return addGenerationPrompt ? tokens + [12, 14] : tokens
        }
    }

    enum Images: CaseIterable { case inTheLastMessage, inAnEarlierMessage, inBoth }

    static let last = "And now the last question"

    private func check(
        _ tokenizer: ChatTokenizer = ChatTokenizer(), images: Images? = nil,
        _ processor: (ChatTokenizer) throws -> any UserInputProcessor
    ) async throws {
        let processor = try processor(tokenizer)
        let earlier = images == .inAnEarlierMessage || images == .inBoth
        let latest = images == .inTheLastMessage || images == .inBoth
        // The checks stay outside: an issue recorded under the lock loses the name of its test.
        let (ids, boundary, hasStablePrefix, hasImage) = try await MLXMetalTestLock.withLock {
            let picture = UserInput.Image.ciImage(
                CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64)))
            let prepared = try await processor.prepare(input: UserInput(chat: [
                .system(String(repeating: "s", count: 300)),
                .user(String(repeating: "u", count: 300), images: earlier ? [picture] : []),
                .assistant(String(repeating: "a", count: 300)),
                .user(Self.last, images: latest ? [picture] : []),
            ]))
            return (
                prepared.text.tokenIds, prepared.cachePreFinalUserBoundary,
                !prepared.cacheStablePrefixTokenCounts.isEmpty, prepared.image != nil)
        }
        let prompt = try #require(ids)
        #expect(hasStablePrefix)
        #expect(hasImage == (images != nil))
        let start = try #require(prompt.lastIndex(of: ChatTokenizer.user))
        #expect(boundary == start)
        // Its image stands before the text or after it, as the family's message generator has it.
        #expect(prompt[start...].firstRange(of: Self.last.utf8.map { 100 + Int($0) }) != nil)
        #expect(prompt.suffix(3) == [20, 12, 14])
        // The start token and three messages of 300 characters precede it, and an earlier image in its full length.
        let textOnly = 1 + 3 * 302
        if earlier { #expect(start > textOnly + tokenizer.image.count) } else { #expect(start == textOnly) }
    }

    private func decoded<T: Decodable>(_ json: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    private func qwenConfiguration() throws -> Qwen3VLProcessorConfiguration {
        try decoded(
            """
            {"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"merge_size":2,"patch_size":14,
             "temporal_patch_size":1,"image_processor_type":"Qwen3VLImageProcessor",
             "size":{"min_pixels":3136,"max_pixels":12845056}}
            """)
    }

    private func museConfiguration() throws -> MuseGlimmerProcessorConfiguration {
        try decoded(
            """
            {"image_processor":{"patch_size":14,"merge_size":2,"temporal_patch_size":2,"max_image_tokens":4096}}
            """)
    }

    private func mistralConfiguration() throws -> Mistral3VLMProcessorConfiguration {
        try decoded(
            """
            {"image_processor":{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"patch_size":14,
             "size":{"longest_edge":1540}},"spatial_merge_size":2}
            """)
    }

    private func gemma3Configuration() throws -> Gemma3ProcessorConfiguration {
        try decoded(
            """
            {"processor_class":"Gemma3Processor","image_processor_type":"Gemma3ImageProcessor","do_normalize":true,
             "do_rescale":true,"do_resize":true,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
             "image_seq_length":4,"resample":2,"rescale_factor":0.0039,"size":{"height":28,"width":28}}
            """)
    }

    private func mimoConfiguration() throws -> MiMoV26ProcessorConfiguration {
        let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/MiMoV26/processor-config.json")
        return try JSONDecoder().decode(MiMoV26ProcessorConfiguration.self, from: Data(contentsOf: file))
    }

    // MARK: Text chats

    @Test("GLM-5 processor") func glm() async throws {
        let config: Glm5NextImageProcessorConfiguration = try decoded(
            """
            {"image_mean":[0,0,0],"image_std":[1,1,1],"patch_size":14,
             "merge_size":2,"temporal_patch_size":2,"min_image_tokens":1,"max_image_tokens":16}
            """)
        try await check { Glm5NextProcessor(config: config, tokenizer: $0, imageToken: 99) }
    }

    @Test("MiniCPM-V 4.7 processor") func miniCPM() async throws {
        try await check { MiniCPMV47Processor(MiniCPMV47ProcessorConfiguration(), tokenizer: $0) }
    }

    @Test("MiniCPM-o 5.5 processor") func miniCPMo() async throws {
        try await check { MiniCPMOProcessor(MiniCPMOProcessorConfiguration(), tokenizer: $0) }
    }

    @Test("Gemma 4 processor") func gemma() async throws {
        let config: Gemma4ProcessorConfiguration = try decoded(
            """
            {"processor_class":"Gemma4Processor","patch_size":16,"max_soft_tokens":280,
             "pooling_kernel_size":3,"image_seq_length":280,"audio_seq_length":750}
            """)
        try await check { Gemma4Processor(config, tokenizer: $0) }
    }

    @Test("LFM3-VL processor") func lfm() async throws {
        let config = try qwenConfiguration()
        try await check { LFM3VLProcessor(config, tokenizer: $0) }
    }

    @Test("LFM3-Omni processor") func lfmOmni() async throws {
        try await check { LFM3OmniProcessor(tokenizer: $0, vision: nil) }
    }

    @Test("MiMo-V2.6 processor") func mimo() async throws {
        let config = try mimoConfiguration()
        try await check { try MiMoV26Processor(config, tokenizer: $0) }
    }

    @Test("Nemotron-H Omni processor, both prompt formats", arguments: [false, true])
    func nemotron(templateMarkers: Bool) async throws {
        let config: NemotronHOmniProcessorConfiguration = try decoded(
            "{\"_omni_template_image_markers\":\(templateMarkers)}")
        try await check { NemotronHOmniProcessor(config, tokenizer: $0) }
    }

    @Test("Muse-Glimmer processor") func muse() async throws {
        let config = try museConfiguration()
        try await check { MuseGlimmerProcessor(config, tokenizer: $0) }
    }

    @Test("LFM2-VL processor") func lfm2() async throws {
        let config: LFM2VLProcessorConfiguration = try decoded("{}")
        try await check { LFM2VLProcessor(config, tokenizer: $0) }
    }

    @Test("Mistral 3 processor") func mistral() async throws {
        let config = try mistralConfiguration()
        try await check { Mistral3VLMProcessor(config, tokenizer: $0) }
    }

    @Test("Gemma 3 processor") func gemma3() async throws {
        let config = try gemma3Configuration()
        try await check { Gemma3Processor(config, tokenizer: $0) }
    }

    @Test("Apertus 1.5 processor") func apertus() async throws {
        let config: Apertus1p5ProcessorConfiguration = try decoded("{}")
        try await check { Apertus1p5Processor(config, tokenizer: $0) }
    }

    // MARK: Chats with images: the boundary moves along with the expanded placeholders

    @Test("Qwen3-VL processor, images", arguments: Images.allCases)
    func qwenImages(images: Images) async throws {
        let config = try qwenConfiguration()
        let tokenizer = ChatTokenizer(
            image: [30, 31, 32], special: ["<|vision_start|>": 30, "<|image_pad|>": 31, "<|vision_end|>": 32])
        try await check(tokenizer, images: images) { Qwen3VLProcessor(config, tokenizer: $0) }
    }

    @Test("MiniCPM-V 4.7 processor, images", arguments: Images.allCases)
    func miniCPMImages(images: Images) async throws {
        let tokenizer = ChatTokenizer(
            image: [31],
            special: ["<|image_pad|>": 31, "<image>": 32, "</image>": 33, "<slice>": 34, "</slice>": 35])
        try await check(tokenizer, images: images) {
            MiniCPMV47Processor(MiniCPMV47ProcessorConfiguration(), tokenizer: $0)
        }
    }

    @Test("MiniCPM-o 5.5 processor, images", arguments: Images.allCases)
    func miniCPMoImages(images: Images) async throws {
        let tokenizer = ChatTokenizer(
            image: [31],
            special: [
                "<|image_pad|>": 31, "<image>": 32, "</image>": 33, "<slice>": 34, "</slice>": 35, "<|video_pad|>": 36,
                "<|audio_pad|>": 37, "<unk>": 38, "<|audio_start|>": 39, "<|audio_end|>": 40,
            ])
        try await check(tokenizer, images: images) {
            MiniCPMOProcessor(MiniCPMOProcessorConfiguration(), tokenizer: $0)
        }
    }

    @Test("LFM3-VL processor, images", arguments: Images.allCases)
    func lfmImages(images: Images) async throws {
        let config = try qwenConfiguration()
        try await check(ChatTokenizer(image: [30, 31, 32], special: ["<|image|>": 31]), images: images) {
            LFM3VLProcessor(config, tokenizer: $0)
        }
    }

    @Test("Muse-Glimmer processor, images", arguments: Images.allCases)
    func museImages(images: Images) async throws {
        let config = try museConfiguration()
        try await check(ChatTokenizer(image: [30, 31, 32], special: ["<|patch|>": 31]), images: images) {
            MuseGlimmerProcessor(config, tokenizer: $0)
        }
    }

    @Test("LFM2-VL processor, images", arguments: Images.allCases)
    func lfm2Images(images: Images) async throws {
        let config: LFM2VLProcessorConfiguration = try decoded("{}")
        try await check(ChatTokenizer(image: [30, 31, 32], special: ["<image>": 31]), images: images) {
            LFM2VLProcessor(config, tokenizer: $0)
        }
    }

    @Test("Mistral 3 processor, images", arguments: Images.allCases)
    func mistralImages(images: Images) async throws {
        let config = try mistralConfiguration()
        try await check(ChatTokenizer(image: [31], special: ["[IMG]": 31]), images: images) {
            Mistral3VLMProcessor(config, tokenizer: $0)
        }
    }

    @Test("Gemma 3 processor, images", arguments: Images.allCases)
    func gemma3Images(images: Images) async throws {
        let config = try gemma3Configuration()
        try await check(ChatTokenizer(image: [255_999]), images: images) { Gemma3Processor(config, tokenizer: $0) }
    }

    /// Its generator writes the placeholder into the text.
    @Test("Apertus 1.5 processor, images", arguments: Images.allCases)
    func apertusImages(images: Images) async throws {
        let config: Apertus1p5ProcessorConfiguration = try decoded("{}")
        try await check(ChatTokenizer(special: ["<|image|>": 31]), images: images) {
            Apertus1p5Processor(config, tokenizer: $0)
        }
    }

    @Test("LFM3-Omni processor, images", arguments: Images.allCases)
    func lfmOmniImages(images: Images) async throws {
        let config = try qwenConfiguration()
        try await check(ChatTokenizer(image: [30, 31, 32], special: ["<|image|>": 31]), images: images) {
            LFM3OmniProcessor(tokenizer: $0, vision: config)
        }
    }

    @Test("Nemotron-H Omni processor, images", arguments: Images.allCases)
    func nemotronImages(images: Images) async throws {
        let config: NemotronHOmniProcessorConfiguration = try decoded("{\"_omni_template_image_markers\":true}")
        try await check(ChatTokenizer(image: [18], special: ["<img>": 32, "</img>": 33]), images: images) {
            NemotronHOmniProcessor(config, tokenizer: $0)
        }
    }

    /// MiMo publishes no boundary that lies after an image, so only an image in the last message can be checked.
    @Test("MiMo-V2.6 processor, an image in the last message") func mimoImage() async throws {
        let config = try mimoConfiguration()
        let p = config.processor
        let tokenizer = ChatTokenizer(image: [p.vision_start_token_id, p.image_token_id, p.vision_end_token_id])
        try await check(tokenizer, images: .inTheLastMessage) { try MiMoV26Processor(config, tokenizer: $0) }
    }

    @Test("Inkling 2, images", arguments: Images.allCases)
    func inklingImages(images: Images) async throws {
        var vision = Inkling2VisionConfiguration()
        vision.imageTokenId = 31
        try await check(ChatTokenizer(image: [31]), images: images) {
            LLMUserInputProcessor(
                tokenizer: $0, configuration: .init(id: "fixture/inkling"), modelType: "inkling2",
                messageGenerator: DefaultMessageGenerator(), inkling2Vision: vision)
        }
    }

    @Test("MiniMax-M3, images", arguments: Images.allCases)
    func miniMaxImages(images: Images) async throws {
        let vision = MiniMaxM3VisionPromptConfiguration(processor: .init(), imageTokenId: 31)
        let tokenizer = ChatTokenizer(
            image: [31],
            special: [MiniMaxM3VisionPrompt.startToken: 32, MiniMaxM3VisionPrompt.endToken: 33])
        try await check(tokenizer, images: images) {
            LLMUserInputProcessor(
                tokenizer: $0, configuration: .init(id: "fixture/minimax"), modelType: "minimax_m3",
                messageGenerator: DefaultMessageGenerator(), miniMaxM3Vision: vision)
        }
    }
}
