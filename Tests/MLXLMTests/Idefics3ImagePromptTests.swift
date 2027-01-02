import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// The prompt and the tiles of a chat as the reference builds them (transformers, Idefics3Processor and
/// Idefics3ImageProcessor). The grids below come from the reference's own size functions, with tiles of 32 pixels
/// and a longest edge of 128.
@Suite("Idefics3 and SmolVLM prompts: the whole chat, tiles and an overview", .serialized)
struct Idefics3ImagePromptTests {
    /// Characters become their codes; the special tokens have ids of their own. The template is SmolVLM's: it reads
    /// the content as a list of parts and writes no space before a picture that comes first.
    struct CharacterTokenizer: Tokenizer {
        static let image = 500
        static let special = ["<image>": image, "<fake_token_around_image>": 501, "<global-img>": 502, "<end>": 503]

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }

        func convertTokenToId(_ token: String) -> Int? {
            if let id = Self.special[token] { return id }
            guard let match = token.wholeMatch(of: /<row_(\d)_col_(\d)>/), let row = Int(match.1), let column = Int(match.2)
            else { return nil }
            return 600 + 10 * row + column
        }

        func convertIdToToken(_ id: Int) -> String? {
            (611 ... 666).contains(id)
                ? "<row_\((id - 600) / 10)_col_\((id - 600) % 10)>" : Self.special.first { $0.value == id }?.key
        }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var rest = Substring(text)
            var tokens: [Int] = []
            while let character = rest.first {
                if character == "<", let end = rest.firstIndex(of: ">"), let id = convertTokenToId(String(rest[...end])) {
                    tokens.append(id)
                    rest = rest[rest.index(after: end)...]
                } else {
                    tokens += character.unicodeScalars.map { Int($0.value) }
                    rest = rest.dropFirst()
                }
            }
            return tokens
        }

        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { id in
                convertIdToToken(id) ?? Unicode.Scalar(UInt32(id)).map { String(Character($0)) } ?? "?"
            }.joined()
        }

        func applyChatTemplate(
            messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] {
            let text = messages.map { message in
                let parts = (message["content"] as? [Any] ?? []).compactMap { $0 as? [String: Any] }
                let isPicture = { (part: [String: Any]?) in part?["type"] as? String == "image" }
                return (message["role"] as? String ?? "?") + (isPicture(parts.first) ? ":" : ": ")
                    + parts.map { isPicture($0) ? "<image>" : $0["text"] as? String ?? "" }.joined() + "<end>\n"
            }.joined()
            return encode(text: text + "assistant:", addSpecialTokens: false)
        }
    }

    private static func settings(longestEdge: Int, split: Bool) -> Data {
        Data(
            """
            {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "size": {"longest_edge": \(longestEdge)},
             "max_image_size": {"longest_edge": 32}, "do_image_splitting": \(split), "image_seq_len": 4,
             "video_sampling": {"fps": 1, "max_frames": 8}}
            """.utf8)
    }

    private struct Prompt {
        var text: String
        var pixels: [Int]?
    }

    private static func picture(_ width: Int, _ height: Int) -> UserInput.Image {
        .ciImage(CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: width, height: height)))
    }

    private static func processor(
        smol: Bool = false, longestEdge: Int = 128, split: Bool = true
    ) throws -> any UserInputProcessor {
        let settings = settings(longestEdge: longestEdge, split: split)
        return smol
            ? SmolVLMProcessor(
                try JSONDecoder().decode(SmolVLMProcessorConfiguration.self, from: settings),
                tokenizer: CharacterTokenizer())
            : Idefics3Processor(
                try JSONDecoder().decode(Idefics3ProcessorConfiguration.self, from: settings),
                tokenizer: CharacterTokenizer())
    }

    private func prepare(
        smol: Bool = false, longestEdge: Int = 128, split: Bool = true, _ chat: @escaping @Sendable () -> [Chat.Message]
    ) async throws -> Prompt {
        try await MLXMetalTestLock.withLock {
            let input = try await Self.processor(smol: smol, longestEdge: longestEdge, split: split)
                .prepare(input: UserInput(chat: chat()))
            return Prompt(
                text: CharacterTokenizer().decode(
                    tokenIds: input.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false),
                pixels: input.image?.pixels.shape)
        }
    }

    /// What the reference writes for a picture (`Idefics3Processor.replace_image_token`).
    private func expected(rows: Int, columns: Int, length: Int = 4) -> String {
        let images = String(repeating: "<image>", count: length)
        let overview = "<fake_token_around_image><global-img>\(images)<fake_token_around_image>"
        guard rows > 0 else { return overview }
        return (1 ... rows).map { row in
            (1 ... columns).map { "<fake_token_around_image><row_\(row)_col_\($0)>\(images)" }.joined() + "\n"
        }.joined() + "\n" + overview
    }

    @Test("The system prompt and earlier turns stay in the prompt") func wholeChat() async throws {
        let prompt = try await prepare {
            [.system("Be brief."), .user("One?"), .assistant("Two."), .user("Three?")]
        }
        #expect(
            prompt.text
                == "system: Be brief.<end>\nuser: One?<end>\nassistant: Two.<end>\nuser: Three?<end>\nassistant:")
        #expect(prompt.pixels == nil)
    }

    @Test(
        "A picture becomes tiles and an overview",
        arguments: [
            (150, 190, 4, 4), (90, 30, 2, 4), (640, 480, 3, 4), (20, 300, 4, 1), (375, 284, 3, 4), (80, 311, 4, 1),
        ])
    func tiles(width: Int, height: Int, rows: Int, columns: Int) async throws {
        let prompt = try await prepare { [.user("Read this.", images: [Self.picture(width, height)])] }
        #expect(prompt.text == "user:" + expected(rows: rows, columns: columns) + "Read this.<end>\nassistant:")
        #expect(prompt.pixels == [rows * columns + 1, 32, 32, 3])
    }

    @Test("Without splitting, or if one tile holds it, only the overview is sent") func overviewOnly() async throws {
        let whole = try await prepare(split: false) {
            [.user("Read this.", images: [Self.picture(90, 30)])]
        }
        #expect(whole.text == "user:" + expected(rows: 0, columns: 0) + "Read this.<end>\nassistant:")
        #expect(whole.pixels == [1, 32, 32, 3])
        let small = try await prepare(longestEdge: 32) {
            [.user("Read this.", images: [Self.picture(90, 30)])]
        }
        #expect(small.text == whole.text)
        #expect(small.pixels == [1, 32, 32, 3])
    }

    @Test("Each picture stands in its own message") func severalPictures() async throws {
        let prompt = try await prepare {
            [
                .user("First.", images: [Self.picture(90, 30)]), .assistant("Seen."),
                .user("Second.", images: [Self.picture(20, 300), Self.picture(90, 30)]),
            ]
        }
        let (wide, tall) = (expected(rows: 2, columns: 4), expected(rows: 4, columns: 1))
        #expect(
            prompt.text
                == "user:\(wide)First.<end>\nassistant: Seen.<end>\nuser:\(tall)\(wide)Second.<end>\nassistant:")
        #expect(prompt.pixels == [9 + 5 + 9, 32, 32, 3])
    }

    @Test("SmolVLM takes several pictures and the reference's grid") func smol() async throws {
        let prompt = try await prepare(smol: true) {
            [
                .user("First.", images: [Self.picture(80, 311)]), .assistant("Seen."),
                .user("Second.", images: [Self.picture(90, 30)]),
            ]
        }
        let (tall, wide) = (expected(rows: 4, columns: 1), expected(rows: 2, columns: 4))
        #expect(prompt.text.components(separatedBy: tall).count == 2)
        #expect(prompt.text.components(separatedBy: wide).count == 2)
        #expect(prompt.pixels == [5 + 9, 32, 32, 3])
    }

    @Test("Tiles run row by row from the top left, the overview comes last") func order() async throws {
        // Four colours, 64 x 64 pixels: with a longest edge of 64 each one fills a tile.
        let means = try await MLXMetalTestLock.withLock { () -> [[Float]] in
            let colors: [(CIColor, Int, Int)] = [(.red, 0, 32), (.green, 32, 32), (.blue, 0, 0), (.white, 32, 0)]
            let image = colors.reduce(CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64))) {
                CIImage(color: $1.0).cropped(to: CGRect(x: $1.1, y: $1.2, width: 32, height: 32)).composited(over: $0)
            }
            let input = try await Self.processor(longestEdge: 64)
                .prepare(input: UserInput(chat: [.user("Colours?", images: [.ciImage(image)])]))
            let pixels = try #require(input.image?.pixels)
            #expect(pixels.shape == [5, 32, 32, 3])
            return (0 ..< pixels.dim(0)).map { tile in
                pixels[tile, 12 ..< 20, 12 ..< 20].mean(axes: [0, 1]).asArray(Float.self)
            }
        }
        let wanted: [[Float]] = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1], [1, 1, 1]]
        for (tile, color) in zip(means, wanted) {
            #expect(zip(tile, color).allSatisfy { abs($0 - $1) < 0.05 }, "\(tile) is not \(color)")
        }
    }

    @Test("A placeholder too many is refused") func placeholderInText() async throws {
        await #expect(throws: VLMError.self) {
            try await prepare { [.user("What does <image> mean?", images: [Self.picture(90, 30)])] }
        }
    }

    @Test("The loader takes the length of a picture from processor_config.json") func sequenceLength() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(component: "idefics3-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        func write(_ json: String, to name: String) throws {
            try Data(json.utf8).write(to: folder.appending(component: name))
        }
        func length() async throws -> Int? {
            let (data, _) = try await loadProcessorConfig(from: folder)
            return try JSONDecoder().decode(Idefics3ProcessorConfiguration.self, from: data).imageSequenceLength
        }
        let common = """
            "processor_class": "Idefics3Processor", "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
            "size": {"longest_edge": 1536}, "max_image_size": {"longest_edge": 384}
            """
        try write("{\(common)}", to: "preprocessor_config.json")
        #expect(try await length() == nil)
        try write("{\"image_seq_len\": 81, \"processor_class\": \"Idefics3Processor\"}", to: "processor_config.json")
        #expect(try await length() == 81)
        try write("{\(common), \"image_seq_len\": 100}", to: "preprocessor_config.json")
        #expect(try await length() == 100)
    }

    /// A small model with random weights: a tile of 32 x 32 pixels gives 4 features.
    private static func model() throws -> Idefics3 {
        MLXRandom.seed(461)
        let model = Idefics3(
            try JSONDecoder().decode(
                Idefics3Configuration.self,
                from: Data(
                    """
                    {"model_type": "idefics3", "vocab_size": 700, "scale_factor": 2, "image_token_id": 500,
                     "text_config": {"model_type": "llama", "hidden_size": 32, "num_hidden_layers": 2,
                      "intermediate_size": 48, "num_attention_heads": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-5,
                      "vocab_size": 700, "rope_theta": 10000},
                     "vision_config": {"model_type": "idefics3_vision", "num_hidden_layers": 1, "hidden_size": 16,
                      "intermediate_size": 24, "num_attention_heads": 2, "patch_size": 8, "image_size": 32}}
                    """.utf8)))
        eval(model)
        return model
    }

    private static func logits(_ model: Idefics3, _ input: LMInput) throws -> MLXArray {
        guard case .logits(let output) = try model.prepare(input, cache: model.newCache(parameters: nil), windowSize: nil)
        else { throw VLMError.processing("no logits") }
        return output.logits[0, -1]
    }

    @Test("The model sees the picture") func modelSeesThePicture() async throws {
        let (same, other) = try await MLXMetalTestLock.withLock { () -> (Float, Float) in
            let (model, processor) = (try Self.model(), try Self.processor())
            func answer(_ color: CIColor) async throws -> MLXArray {
                let image = CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: 90, height: 30))
                return try Self.logits(
                    model, try await processor.prepare(input: UserInput(chat: [.user("?", images: [.ciImage(image)])])))
            }
            let red = try await answer(.red)
            return (
                abs(try await answer(.red) - red).max().item(Float.self),
                abs(try await answer(.blue) - red).max().item(Float.self)
            )
        }
        #expect(same == 0)
        #expect(other > 1e-3)
    }

    @Test("A prompt whose placeholders do not match the features is refused") func mismatch() async throws {
        await #expect(throws: VLMError.self) {
            try await MLXMetalTestLock.withLock {
                let tokens = MLXArray([65, CharacterTokenizer.image, 66]).expandedDimensions(axis: 0)
                let input = LMInput(
                    text: .init(tokens: tokens, mask: ones(like: tokens)),
                    image: .init(pixels: MLXArray.zeros([1, 32, 32, 3])))
                eval(try Self.logits(try Self.model(), input))
            }
        }
    }
}
