import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
import VMLXJinja

@testable import MLXVLM

/// The processor used to hand the model the last message only: no system prompt, no earlier turn, no tool call.
@Suite("Apertus 1.5 gets the whole chat", .serialized)
struct Apertus1p5ChatHistoryTests {
    /// Renders a chat as the model's template does, one line per message, and turns every character into its code.
    /// Special tokens become one token each.
    struct ChatTokenizer: Tokenizer {
        static let image = 1_000_001
        static let audio = 1_000_002
        static let special = [
            "<|image|>": image, "<|audio|>": audio, "<|img_start|>": 1_000_003, "<|img_end|>": 1_000_004,
            "<|img_token_start|>": 1_000_005, "<|img_end_of_row|>": 1_000_006,
        ]
        /// The assistant's tool calls, as in the template: one without arguments is refused.
        static let toolCalls = """
            {%- for call in calls -%}
              {%- if call.function %}{%- set call = call.function %}{%- endif %}
              {%- if call.name and call.arguments -%}
                {{- '{"' + call.name + '": ' + (call.arguments if call.arguments is string else call.arguments | tojson) + '}' }}
              {%- else -%}{{- raise_exception("Invalid tool call") -}}{%- endif -%}
            {%- endfor -%}
            """

        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
        func convertIdToToken(_ id: Int) -> String? { Self.special.first { $0.value == id }?.key }

        func encode(text: String, addSpecialTokens: Bool) -> [Int] {
            var rest = Substring(text)
            var tokens: [Int] = []
            while let character = rest.first {
                if let (token, id) = Self.special.first(where: { rest.hasPrefix($0.key) }) {
                    tokens.append(id)
                    rest = rest.dropFirst(token.count)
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
            var text = ""
            for message in messages {
                text += "\(message["role"] as? String ?? "?"): "
                if let content = message["content"] as? String { text += content }
                for case let part as [String: Any] in message["content"] as? [Any] ?? [] {
                    text += part["text"] as? String ?? "<|\(part["type"] as? String ?? "?")|>"
                }
                if let calls = message["tool_calls"] as? [[String: any Sendable]] {
                    text += try Template(Self.toolCalls).render(["calls": Value(any: calls)])
                }
                text += "\n"
            }
            return encode(text: text, addSpecialTokens: false)
        }
    }

    /// The prompt as text, and as the ids the language model gets: codes in place of the placeholders.
    private struct Prompt: Sendable {
        var text = ""
        var ids: [Int] = []
        var pictureCodes: [Int] { ids.filter { 2_000_000 ..< 3_000_000 ~= $0 } }
        /// One list for each `<|audio_start|>` … `<|audio_end|>`.
        var clipCodes: [[Int]] {
            ids.split(separator: 131_080).dropFirst(ids.first == 131_080 ? 0 : 1).map { clip in
                Array(clip.prefix { $0 != 131_081 })
            }
        }
    }

    /// Runs each input through the processor, and through a tiny model with random weights when `encoding`.
    /// The checks stay outside the lock: an issue recorded under it loses the name of its test.
    private func prepare(
        encoding: Bool = false, _ inputs: @escaping @Sendable () -> [UserInput]
    ) async throws -> [Prompt] {
        let processing = try JSONDecoder().decode(
            Apertus1p5ProcessorConfiguration.self,
            from: Data(#"{"min_pixels":256,"max_pixels":1048576,"spatial_factor":16}"#.utf8))
        let configuration = try JSONDecoder().decode(
            Apertus1p5Configuration.self,
            from: Data(
                """
                {"text_config": {"hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 1,
                                 "num_attention_heads": 2, "rms_norm_eps": 1e-5, "vocab_size": 64},
                 "vision_tokenizer_config": {"codebook_size": 64, "embed_dim": 8, "latent_channels": 32,
                                 "base_channels": 32, "channel_multiplier": [1, 1, 1, 1, 1], "num_res_blocks": 1,
                                 "attn_resolutions": [], "resolution": 256, "in_channels": 3},
                 "audio_tokenizer_config": {"codebook_size": 64, "codebook_dim": 512},
                 "image_token_id": \(ChatTokenizer.image), "image_token_offset": 2000000,
                 "audio_token_id": \(ChatTokenizer.audio), "audio_token_offset": 3000000}
                """.utf8))
        return try await MLXMetalTestLock.withLock {
            // Without it, an MLX error ends the whole test run.
            try await withError { error in
                let tokenizer = ChatTokenizer()
                let processor = Apertus1p5Processor(processing, tokenizer: tokenizer)
                MLXRandom.seed(457)
                let model = encoding ? Apertus1p5(configuration) : nil
                if let encoder = model?.audioTokenizer {
                    // The random biases of the LSTM are louder than the clips: every clip would get the same codes.
                    let weights = encoder.parameters().flattened().map { name, value in
                        (name, name.contains(".lstm.") && name.hasSuffix("bias") ? MLXArray.zeros(value.shape) : value)
                    }
                    encoder.update(parameters: ModuleParameters.unflattened(weights))
                }
                if let codebook = model?.audioTokenizer?.quantizer.codebook {
                    // Rows of equal length: otherwise the shortest one is the nearest to every clip.
                    let rows = MLXRandom.normal([64, 512])
                    let embed = rows / sqrt((rows * rows).sum(axis: 1, keepDims: true))
                    codebook.update(parameters: ModuleParameters.unflattened(["embed": embed]))
                }
                var prompts: [Prompt] = []
                for input in inputs() {
                    let prepared = try await processor.prepare(input: input)
                    try error.check()
                    var prompt = Prompt(
                        text: tokenizer.decode(
                            tokenIds: prepared.text.tokens.reshaped(-1).asArray(Int.self), skipSpecialTokens: false))
                    if let model,
                        case .tokens(let text) = try model.prepare(
                            prepared, cache: model.newCache(parameters: nil), windowSize: nil)
                    {
                        try error.check()
                        prompt.ids = text.tokens.reshaped(-1).asArray(Int.self)
                    }
                    prompts.append(prompt)
                }
                return prompts
            }
        }
    }

    private func text(_ input: @escaping @Sendable () -> UserInput) async throws -> String {
        try await prepare { [input()] }.first?.text ?? ""
    }

    private static func picture(_ width: Int, _ height: Int, _ color: CIColor = .red) -> UserInput.Image {
        .ciImage(CIImage(color: color).cropped(to: CGRect(x: 0, y: 0, width: width, height: height)))
    }

    /// What one picture of `rows` × `columns` codes becomes in the prompt.
    private static func grid(_ rows: Int, _ columns: Int) -> String {
        "<|img_start|>\(rows)*\(columns)<|img_token_start|>"
            + Array(repeating: String(repeating: "<|image|>", count: columns), count: rows)
            .joined(separator: "<|img_end_of_row|>") + "<|img_end|>"
    }

    private static func tone(_ samples: Int, hertz: Float, loudness: Float) -> UserInput.Audio {
        .samples((0 ..< samples).map { loudness * sin(2 * .pi * hertz * Float($0) / 24000) }, sampleRate: 24000)
    }

    @Test("System prompt and earlier turns stay in the prompt") func history() async throws {
        let prompt = try await text {
            UserInput(chat: [
                .system("Answer in French."), .user("My name is Ada."), .assistant("Bonjour Ada."),
                .user("What is my name?"),
            ])
        }
        #expect(
            prompt == """
                system: Answer in French.
                user: My name is Ada.
                assistant: Bonjour Ada.
                user: What is my name?

                """)
    }

    @Test("Later system and developer messages join the first one: the template refuses them elsewhere")
    func systemMessages() async throws {
        let prompt = try await text {
            UserInput(chat: [
                .system("Answer in French."), .user("Hello."), .assistant("Bonjour."),
                .init(role: .developer, content: "Be brief."), .user("How are you?"),
            ])
        }
        #expect(
            prompt == """
                system: Answer in French.

                Be brief.
                user: Hello.
                assistant: Bonjour.
                user: How are you?

                """)
    }

    @Test("A single message renders as it is, with or without a picture") func singleMessage() async throws {
        let plain = try await text { UserInput(chat: [.user("Hello.")]) }
        #expect(plain == "user: Hello.\n")
        let picture = try await text { UserInput(chat: [.user("Look.", images: [Self.picture(64, 32)])]) }
        #expect(picture == "user: \(Self.grid(2, 4))Look.\n")
    }

    @Test("Tool calls and their results stay in the prompt, a call without arguments too")
    func tools() async throws {
        let prompt = try await text {
            UserInput(chat: [
                .user("What time is it in Bern?"),
                .assistant(
                    "",
                    toolCalls: [
                        ToolCall(function: .init(name: "clock", arguments: [String: JSONValue]())),
                        ToolCall(function: .init(name: "zone", arguments: ["city": JSONValue.string("Bern")])),
                    ]),
                .tool("12:00"),
            ])
        }
        #expect(prompt.hasPrefix("user: What time is it in Bern?\nassistant: {\"clock\": {}}{\"zone\": "))
        #expect(prompt.contains("Bern\"}}\n"))
        #expect(prompt.hasSuffix("tool: 12:00\n"))
    }

    @Test("Each picture stands in its own message and gets its own codes") func pictures() async throws {
        let prompts = try await prepare(encoding: true) {
            let (first, second) = (Self.picture(64, 32), Self.picture(48, 48, .blue))
            return [
                UserInput(chat: [.user("First.", images: [first])]),
                UserInput(chat: [.user("Second.", images: [second])]),
                UserInput(chat: [
                    .user("First.", images: [first]), .assistant("Red."), .user("Second.", images: [second]),
                ]),
            ]
        }
        let codes = prompts.map(\.pictureCodes)
        #expect(codes[0].count == 8 && codes[1].count == 9)
        #expect(codes[0] != Array(codes[1].prefix(8)))
        #expect(codes[2] == codes[0] + codes[1])
        #expect(
            prompts[2].text == """
                user: \(Self.grid(2, 4))First.
                assistant: Red.
                user: \(Self.grid(3, 3))Second.

                """)
    }

    @Test("Each clip stands in its own message and gets its own codes") func clips() async throws {
        let prompts = try await prepare(encoding: true) {
            let first = Self.tone(1200, hertz: 200, loudness: 0.1)
            let second = Self.tone(1800, hertz: 3000, loudness: 0.4)
            return [
                UserInput(chat: [.user("First.", audios: [first])]),
                UserInput(chat: [.user("Second.", audios: [second])]),
                UserInput(chat: [
                    .user("First.", audios: [first]), .assistant("A hum."), .user("Second.", audios: [second]),
                ]),
            ]
        }
        let codes = prompts.map(\.clipCodes)
        #expect(codes[0].map(\.count) == [2] && codes[1].map(\.count) == [3])
        #expect(codes[0].first != codes[1].first.map { Array($0.prefix(2)) })
        #expect(codes[2] == codes[0] + codes[1])
        #expect(prompts[2].text == "user: <|audio|>First.\nassistant: A hum.\nuser: <|audio|>Second.\n")
    }

    @Test("A picture beside a plain text or beside ready-made messages belongs to the last message")
    func otherPrompts() async throws {
        let plain = try await text { UserInput(prompt: .text("Look."), images: [Self.picture(64, 32)]) }
        #expect(plain == "user: \(Self.grid(2, 4))Look.\n")
        let messages = try await text {
            UserInput(
                prompt: .messages([["role": "system", "content": "Be brief."], ["role": "user", "content": "Look."]]),
                images: [Self.picture(64, 32)])
        }
        #expect(messages == "system: Be brief.\nuser: \(Self.grid(2, 4))Look.\n")
    }

    @Test("A placeholder too many is refused: it would take the codes of another picture or clip")
    func placeholderInText() async throws {
        await #expect(throws: VLMError.self) {
            try await text {
                UserInput(chat: [
                    .user("What does <|image|> mean?"), .assistant("A picture."),
                    .user("Look.", images: [Self.picture(64, 32)]),
                ])
            }
        }
        await #expect(throws: VLMError.self) {
            try await text {
                UserInput(chat: [
                    .user("What does <|audio|> mean?"), .assistant("A clip."),
                    .user("Listen.", audios: [Self.tone(1200, hertz: 200, loudness: 0.1)]),
                ])
            }
        }
    }
}
