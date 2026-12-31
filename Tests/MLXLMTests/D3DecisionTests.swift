import Cmlx
import CoreImage
import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLLM
@testable import MLXLMCommon
@testable import MLXVLM

final class D3DecisionTests: XCTestCase {
    private static func ensureMetallib() {
        if let path = ProcessInfo.processInfo.environment["MLX_TEST_METALLIB_PATH"] {
            _ = path.withCString { mlx_metal_set_metallib_path($0) }
        }
    }

    func testJSONPreservesOrderAndFalsyState() throws {
        let value = try DecisionJSON.parse(
            Data(#"{"z":0,"a":false,"unicode":"हिन्दी","nested":{"b":2,"a":1}}"#.utf8))
        XCTAssertEqual(value.entries?.map(\.0), ["z", "a", "unicode", "nested"])
        XCTAssertEqual(
            value.json, #"{"z": 0, "a": false, "unicode": "हिन्दी", "nested": {"b": 2, "a": 1}}"#)
        XCTAssertEqual(
            value.compactSortedJSON, #"{"a":false,"nested":{"a":1,"b":2},"unicode":"हिन्दी","z":0}"#)
        XCTAssertEqual(D3Prompt.stateText(value["z"]!), "0")
        XCTAssertEqual(D3Prompt.stateText(value["a"]!), "false")
        XCTAssertEqual(D3Prompt.stateText(.object([])), "{}")
        XCTAssertEqual(D3Prompt.stateText(.array([])), "[]")
        XCTAssertEqual(D3Prompt.stateText(.null), "(empty)")
        XCTAssertThrowsError(try DecisionJSON.parse(Data(#"{"a":1,"a":2}"#.utf8)))
    }

    func testPromptAndPublicAnswers() throws {
        let q = try D3Question(
            DecisionJSON.parse(Data(#"{"type":"choice","criteria":{"z":null,"a":"First"}}"#.utf8)))
        XCTAssertEqual(q.keys, ["z", "a"])
        XCTAssertEqual(
            D3Prompt.user(state: .bool(false), question: q, codes: ["A", "B"]),
            "State:\nfalse\n\nQuestion:\nChoose the best matching option.\n\nOptions:\nA: z\nB: a: First\n\nReply with only the code of the best option."
        )
        let n = try D3Question(DecisionJSON.parse(Data(#"{"type":"noul"}"#.utf8)))
        XCTAssertEqual(
            try n.answer(probabilities: [0.75, 0.25]),
            .object(["type": .string("noul"), "noul": .double(0.25)]))
        let score = try D3Question(
            DecisionJSON.parse(Data(#"{"type":"score","criteria":["bad","good"]}"#.utf8)))
        XCTAssertEqual(score.optionTexts, ["bad", "good"])
        XCTAssertThrowsError(
            try D3Question(
                DecisionJSON.parse(Data(#"{"type":"score","criteria":["same","same"]}"#.utf8))))
    }

    func testDecisionBudgetsOverrideGenericCheckpointProcessor() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(
            #"{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"merge_size":2,"patch_size":16,"temporal_patch_size":2,"image_processor_type":"Qwen3VLImageProcessor","size":{"min_pixels":65536,"max_pixels":16777216}}"#
                .utf8
        )
        .write(to: directory.appendingPathComponent("preprocessor_config.json"))
        let config = try D3Model.mediaProcessorConfiguration(directory: directory)
        XCTAssertEqual(config.minPixels, 65_536)
        XCTAssertEqual(config.maxPixels, 1_638_400)
        XCTAssertEqual(config.videoMaxPixels, 200_704 * 32)
        XCTAssertEqual(config.videoMinFrames, 4)
        XCTAssertEqual(config.videoMaxFrames, 32)
    }

    func testNFCStateBoundaryMatchesTokenBytes() throws {
        let state = DecisionJSON.string("e\u{301}")
        let text = "prefix State:\né\n\nQuestion:\nChoose."
        let ids = text.utf8.map(Int.init)
        XCTAssertEqual(
            try D3Prompt.stateTokenCount(ids: ids, state: state, tokenizer: D3ByteTokenizer()),
            "prefix State:\né".utf8.count)
    }

    func testDecisionImageUsesNCHWPatchLayout() throws {
        Self.ensureMetallib()
        let config = try JSONDecoder().decode(
            Qwen3VLProcessorConfiguration.self,
            from: Data(
                #"{"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"merge_size":2,"patch_size":16,"temporal_patch_size":2,"image_processor_type":"Qwen3VLImageProcessor","size":{"min_pixels":2048,"max_pixels":2048}}"#
                    .utf8))
        let processor = Qwen3VLProcessor(
            config, tokenizer: D3ByteTokenizer(), decisionMediaProcessing: true)
        let image = CIImage(color: CIColor(red: 1, green: 0, blue: 0)).cropped(
            to: CGRect(x: 0, y: 0, width: 64, height: 32))
        let (pixels, grid) = try processor.preprocess(images: [image], processing: nil)
        XCTAssertEqual([grid.t, grid.h, grid.w], [1, 2, 4])
        XCTAssertEqual(pixels.shape, [8, 1536])
        let first = pixels[0].asArray(Float.self)
        XCTAssertTrue(first[0 ..< 512].allSatisfy { abs($0 - 1) < 1e-5 })
        XCTAssertTrue(first[512 ..< 1536].allSatisfy { abs($0 + 1) < 1e-5 })
    }

    func testTimestampSeparatedVideoPositionGroups() throws {
        let positions = try D3MRoPE.positions(
            tokens: [7, 9, 9, 9, 9, 8, 9, 9, 9, 9, 6], images: [],
            videos: [THW(2, 4, 4)], merge: 2, imageToken: 10, videoToken: 9)
        XCTAssertEqual(positions[0], [0, 1, 1, 1, 1, 3, 4, 4, 4, 4, 6])
        XCTAssertEqual(positions[1], [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6])
        XCTAssertEqual(positions[2], [0, 1, 2, 1, 2, 3, 4, 5, 4, 5, 6])
        XCTAssertThrowsError(
            try D3MRoPE.positions(
                tokens: [9], images: [], videos: [THW(1, 4, 4)],
                merge: 2, imageToken: 10, videoToken: 9))
    }

    func testMixedMediaAndTextPositions() throws {
        let positions = try D3MRoPE.positions(
            tokens: [7, 10, 10, 8, 9, 9, 6], images: [THW(1, 2, 4)],
            videos: [THW(1, 4, 2)], merge: 2, imageToken: 10, videoToken: 9)
        XCTAssertEqual(positions[0], [0, 1, 1, 3, 4, 4, 6])
        XCTAssertEqual(positions[1], [0, 1, 1, 3, 4, 5, 6])
        XCTAssertEqual(positions[2], [0, 1, 2, 3, 4, 4, 6])
    }

    func testDecisionBundleDetectsD3UpstreamNemotronAndClefFormats() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent("decision-formats-" + UUID().uuidString)
        try fm.createDirectory(at: base, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: base) }

        // 1. Upstream D3.1-nano layout (root decision_config.json + readout.safetensors)
        let d3Dir = base.appendingPathComponent("d3-upstream")
        try fm.createDirectory(at: d3Dir, withIntermediateDirectories: true)
        let codes = (0 ..< 255).map { "C\($0)" }
        let tokenIDs = Array(100 ..< 355)
        let d3Cfg: [String: Any] = [
            "format_id": "d3-code-readout-v1", "format_version": 1, "prompt": "d3",
            "pooling": "last", "attention_mode": "prefix_bidir", "codes": codes,
            "token_ids": tokenIDs, "temperature": 1.0,
        ]
        try JSONSerialization.data(withJSONObject: d3Cfg)
            .write(to: d3Dir.appendingPathComponent("decision_config.json"))
        try Data().write(to: d3Dir.appendingPathComponent("readout.safetensors"))
        XCTAssertTrue(DecisionBundle.isDecisionModel(at: d3Dir))
        XCTAssertTrue(DecisionBundle.declaresDecisionModel(at: d3Dir))
        XCTAssertTrue(NativeCheckpointFormats.loadsUpstreamCheckpoint(at: d3Dir))
        let d3Bundle = try DecisionBundle(directory: d3Dir)
        XCTAssertEqual(d3Bundle.format, .d3CodeReadout)
        XCTAssertTrue(d3Bundle.usesPrefixBidirectionalState)

        // 2. NVIDIA Nemotron 3.5 Decision layout
        let nemDir = base.appendingPathComponent("nemotron")
        try fm.createDirectory(at: nemDir, withIntermediateDirectories: true)
        try Data(#"{"architectures":["NemotronForDecision"],"model_type":"ministral3","is_causal":false}"#.utf8)
            .write(to: nemDir.appendingPathComponent("config.json"))
        try Data(#"{"labels":{"choice":["A","B"],"score":["A","B"],"noul":["A","B"]},"temperature":{"choice":1.0,"score":1.0,"noul":1.0},"noul_options":["false","true"],"readout_token_id":100,"state_end_token_id":101,"decision_attention_layout":"state_sees_own_question"}"#.utf8)
            .write(to: nemDir.appendingPathComponent("decision.json"))
        let tmpl = "{%- if decision_part != 'question' -%}{{- '<|im_start|>user\\n' -}}{%- endif -%}{{- decision_content -}}{%- if decision_part != 'state' -%}{{- '<|im_end|><SPECIAL_100>' -}}{%- endif -%}"
        try Data(tmpl.utf8).write(to: nemDir.appendingPathComponent("decision_template.jinja"))
        XCTAssertTrue(DecisionBundle.isDecisionModel(at: nemDir))
        XCTAssertTrue(NativeCheckpointFormats.loadsUpstreamCheckpoint(at: nemDir))
        let nemBundle = try DecisionBundle(directory: nemDir)
        XCTAssertEqual(nemBundle.format, .nemotronDecision)
        XCTAssertFalse(nemBundle.supportsImages)
        let parts = try NemotronDecisionModel.parseTemplateParts(tmpl)
        XCTAssertEqual(parts.prefix, "<|im_start|>user\n")
        XCTAssertEqual(parts.suffix, "<|im_end|><SPECIAL_100>")

        // 3. Cloudflare Clef & Clef 2 layouts
        for (sub, mt, hidden) in [("clef", "qwen3_5", 5120), ("clef2", "qwen4_moe", 2048)] {
            let clefDir = base.appendingPathComponent(sub)
            try fm.createDirectory(at: clefDir, withIntermediateDirectories: true)
            try Data("{\"model_type\":\"\(mt)\"}".utf8).write(to: clefDir.appendingPathComponent("config.json"))
            try Data("{\"hidden_size\":\(hidden),\"width\":1024,\"routing_layers\":2,\"layers\":4,\"heads\":16,\"feedforward\":4096}".utf8)
                .write(to: clefDir.appendingPathComponent("joint_head_config.json"))
            try Data().write(to: clefDir.appendingPathComponent("joint_head.safetensors"))
            XCTAssertTrue(DecisionBundle.isDecisionModel(at: clefDir))
            XCTAssertTrue(NativeCheckpointFormats.loadsUpstreamCheckpoint(at: clefDir))
            let bundle = try DecisionBundle(directory: clefDir)
            XCTAssertEqual(bundle.format, .clefJointSchema)
            XCTAssertEqual(bundle.clefConfiguration?.backboneModelType, mt)
            XCTAssertEqual(bundle.clefConfiguration?.hiddenSize, hidden)
            XCTAssertTrue(bundle.supportsImages)
            XCTAssertTrue(bundle.supportsVideos)
        }

        // 4. Plain chat model must NEVER be detected as a decision model
        let chatDir = base.appendingPathComponent("plain-chat")
        try fm.createDirectory(at: chatDir, withIntermediateDirectories: true)
        try Data(#"{"model_type":"qwen3_5","architectures":["Qwen3_5ForConditionalGeneration"]}"#.utf8)
            .write(to: chatDir.appendingPathComponent("config.json"))
        XCTAssertFalse(DecisionBundle.isDecisionModel(at: chatDir))
        XCTAssertFalse(DecisionBundle.declaresDecisionModel(at: chatDir))
    }

    func testClefPromptEncoderOrderingSpansAndAnswers() throws {
        let state = try DecisionJSON.parse(Data(#"{"z":1,"a":"hello"}"#.utf8))
        let keep = try DecisionJSON.parse(Data(#"{"type":"noul","instructions":"Keep?"}"#.utf8))
        let kind = try DecisionJSON.parse(
            Data(#"{"type":"choice","instructions":"Kind?","criteria":{"zeta":"Last","alpha":"First"}}"#.utf8))
        let tok = D3ByteTokenizer()
        let encoded = try ClefPromptEncoder.encodeRecord(
            tokenizer: tok, state: state, questions: [("keep", keep), ("kind", kind)], maxLength: 4096)
        XCTAssertEqual(encoded.questions.count, 2)
        // noul order is ["true", "false"]
        XCTAssertEqual(encoded.questions[0].optionIDs, ["true", "false"])
        // choice options are alphabetically sorted inside the prompt, preserving original order for output
        XCTAssertEqual(encoded.questions[1].optionIDs, ["alpha", "zeta"])
        XCTAssertEqual(encoded.questions[1].originalOptionKeys, ["zeta", "alpha"])
        // Verify span slices decode back to exact instruction & compact sorted option JSON
        let q0Text = tok.decode(
            tokenIds: Array(encoded.inputIDs[encoded.questions[0].questionSpan.0 ..< encoded.questions[0].questionSpan.1]),
            skipSpecialTokens: false)
        XCTAssertEqual(q0Text, "Keep?")
        let opt0Text = tok.decode(
            tokenIds: Array(encoded.inputIDs[encoded.questions[1].optionSpans[0].0 ..< encoded.questions[1].optionSpans[0].1]),
            skipSpecialTokens: false)
        XCTAssertEqual(opt0Text, #"{"description":"First","option_id":"alpha"}"#)
        let ans = try ClefPromptEncoder.formatAnswer(
            question: encoded.questions[1], probabilities: ["alpha": 0.2, "zeta": 0.8])
        if case .object(let obj) = ans {
            XCTAssertEqual(obj["choice"], .string("zeta"))
            if case .double(let conf)? = obj["confidence"] {
                let expected = 1.0 - (-(0.8 * log(0.8) + 0.2 * log(0.2)) / log(2.0))
                XCTAssertEqual(conf, expected, accuracy: 1e-5)
            } else {
                XCTFail("Expected numeric confidence")
            }
        } else {
            XCTFail("Expected object answer")
        }
    }

    func testJointSchemaHeadForwardFiniteAndDeterministic() throws {
        Self.ensureMetallib()
        let cfg = DecisionBundle.ClefConfiguration(
            backboneModelType: "qwen3_5", hiddenSize: 32, width: 16,
            routingLayers: 1, layers: 1, heads: 4, feedforward: 32, maxLength: 256)
        let remapped = JointSchemaHead.sanitize(weights: [
            "evidence_layers.0.feedforward.0.weight": MLXArray.zeros([1]),
            "evidence_layers.0.feedforward.3.bias": MLXArray.zeros([1]),
            "residual_scorer.0.weight": MLXArray.zeros([1]),
            "residual_scorer.3.bias": MLXArray.zeros([1]),
        ])
        XCTAssertNotNil(remapped["evidence_layers.0.feedforward_in.weight"])
        XCTAssertNotNil(remapped["evidence_layers.0.feedforward_out.bias"])
        XCTAssertNotNil(remapped["residual_scorer_in.weight"])
        XCTAssertNotNil(remapped["residual_scorer_out.bias"])
        let head = JointSchemaHead(cfg)
        head.train(false)
        let state = DecisionJSON.string("Booking confirmed")
        let keep = try DecisionJSON.parse(Data(#"{"type":"noul","instructions":"Keep?"}"#.utf8))
        let encoded = try ClefPromptEncoder.encodeRecord(
            tokenizer: D3ByteTokenizer(), state: state, questions: [("keep", keep)], maxLength: 2048)
        let seqLen = encoded.inputIDs.count
        let hidden = MLXArray.ones([1, seqLen, 32], dtype: .float32) * 0.1
        let embedTable = MLXArray.ones([256, 32], dtype: .float32) * 0.05
        let out1 = head(hiddenStates: hidden, record: encoded) { ids in embedTable[ids] }
        let out2 = head(hiddenStates: hidden, record: encoded) { ids in embedTable[ids] }
        eval(out1[0], out2[0])
        let v1 = out1[0].asArray(Float.self)
        let v2 = out2[0].asArray(Float.self)
        XCTAssertEqual(v1.count, 2)
        XCTAssertTrue(v1.allSatisfy { $0.isFinite })
        XCTAssertEqual(v1, v2)
    }

    func testQwen4TikTokenTokenizerRoundTripAndSpecials() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tiktoken-test-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        // Build a minimal valid byte-level tiktoken.model (all 256 single bytes + a few BPE merges)
        var lines: [String] = []
        for b in 0 ..< 256 {
            let b64 = Data([UInt8(b)]).base64EncodedString()
            lines.append("\(b64) \(b)")
        }
        lines.append("\(Data("he".utf8).base64EncodedString()) 256")
        lines.append("\(Data("ll".utf8).base64EncodedString()) 257")
        lines.append("\(Data("hello".utf8).base64EncodedString()) 258")
        try lines.joined(separator: "\n").write(
            to: dir.appendingPathComponent("tiktoken.model"), atomically: true, encoding: .utf8)
        let tc: [String: Any] = [
            "tokenizer_class": "Qwen4Tokenizer",
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "added_tokens_decoder": [
                "259": ["content": "<|endoftext|>", "special": true],
                "260": ["content": "<|im_start|>", "special": true],
                "261": ["content": "<|im_end|>", "special": true],
            ],
        ]
        try JSONSerialization.data(withJSONObject: tc)
            .write(to: dir.appendingPathComponent("tokenizer_config.json"))

        XCTAssertTrue(Qwen4TikTokenTokenizer.hasTikTokenBundle(at: dir))
        let tok = try Qwen4TikTokenTokenizer(directory: dir)
        let ids = tok.encode(text: "<|im_start|>hello<|im_end|>", addSpecialTokens: false)
        XCTAssertEqual(ids, [260, 258, 261])
        XCTAssertEqual(tok.decode(tokenIds: ids, skipSpecialTokens: false), "<|im_start|>hello<|im_end|>")
        XCTAssertEqual(tok.decode(tokenIds: ids, skipSpecialTokens: true), "hello")
        // Ordinary encoding must NOT emit special token IDs
        let ordinary = tok.encodeOrdinary("<|im_start|>")
        XCTAssertFalse(ordinary.contains(260))
        XCTAssertEqual(tok.decode(tokenIds: ordinary, skipSpecialTokens: false), "<|im_start|>")
    }

    func testMistral3BidirectionalAndCandidateProjectionExact() throws {
        Self.ensureMetallib()
        let cfg = Mistral3TextConfiguration(
            hiddenSize: 32, hiddenLayers: 2, intermediateSize: 64,
            attentionHeads: 4, rmsNormEps: 1e-5, vocabularySize: 128,
            headDimensions: 8, maxPositionEmbeddings: 512, kvHeads: 2,
            ropeTheta: 10000, tieWordEmbeddings: false)
        let model = Mistral3TextModel(cfg)
        model.train(false)
        let input = MLXArray([Int32(1), 5, 12, 7, 100]).reshaped(1, 5)
        let hidden = try model.decisionHidden(input)
        let lastRow = hidden[0, 4 ..< 5, 0...]
        let candidates = [65, 66, 67, 10]
        let subset = model.decisionProjectCandidates(hidden: lastRow, candidateTokenIDs: candidates)
        let full = model.lmHead!(lastRow).asType(.float32)[0..., MLXArray(candidates.map(Int32.init))]
        eval(subset, full)
        let diff = MLX.max(MLX.abs(subset - full)).item(Float.self)
        XCTAssertLessThan(diff, 1e-5)

        // Verify packed state_sees_no_questions with 1 question matches exact masked computation
        let packedHidden = try model.decisionHidden(
            input,
            positionIds: MLXArray([Int32(0), 1, 2, 3, 4]),
            packedStateLength: 3, packedMarks: [5], stateReadsQuestions: true)
        eval(hidden, packedHidden)
        let packedDiff = MLX.max(MLX.abs(hidden - packedHidden)).item(Float.self)
        XCTAssertLessThan(packedDiff, 1e-4)

        // Independent multi-question block-diagonal packing (packedStateLength == 0) must match
        // separate single-question forwards identically.
        let seqA = MLXArray([Int32(2), 4, 6, 8, 10]).reshaped(1, 5)
        let seqB = MLXArray([Int32(3), 5, 7, 9, 11, 13]).reshaped(1, 6)
        let refA = try model.decisionHidden(seqA)
        let refB = try model.decisionHidden(seqB)
        let packedAB = concatenated([seqA, seqB], axis: 1)
        let posAB = MLXArray([Int32(0), 1, 2, 3, 4, 0, 1, 2, 3, 4, 5])
        let fastAB = try model.decisionHidden(
            packedAB, positionIds: posAB, packedStateLength: 0, packedMarks: [5, 11],
            stateReadsQuestions: false)
        eval(refA, refB, fastAB)
        let diffA = MLX.max(MLX.abs(refA - fastAB[0..., 0..<5, 0...])).item(Float.self)
        let diffB = MLX.max(MLX.abs(refB - fastAB[0..., 5..<11, 0...])).item(Float.self)
        XCTAssertLessThan(diffA, 1e-4, "Independent packed segment A diverged: \(diffA)")
        XCTAssertLessThan(diffB, 1e-4, "Independent packed segment B diverged: \(diffB)")
    }
    func testQwen35PrefixBidirStateOnceMatchesFullForward() throws {
        Self.ensureMetallib()
        let json = """
        {
          "model_type": "qwen3_5",
          "image_token_id": 100,
          "video_token_id": 101,
          "vision_start_token_id": 102,
          "vision_end_token_id": 103,
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "vocab_size": 128,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "full_attention_interval": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
              "rope_theta": 10000,
              "partial_rotary_factor": 0.5,
              "mrope_section": [2, 1, 1],
              "mrope_interleaved": true
            }
          }
        }
        """
        let config = try JSONDecoder.json5().decode(MLXVLM.Qwen35Configuration.self, from: Data(json.utf8))
        let model = try Qwen35(decisionConfiguration: config)
        model.train(false)
        let prefix = [3, 5, 7, 9, 11, 13]
        let q1 = [21, 22, 23, 24]
        let q2 = [31, 32, 33, 34, 35]

        let full1 = LMInput(text: LMInput.Text(tokens: MLXArray((prefix + q1).map(Int32.init)).reshaped(1, prefix.count + q1.count)))
        let full2 = LMInput(text: LMInput.Text(tokens: MLXArray((prefix + q2).map(Int32.init)).reshaped(1, prefix.count + q2.count)))

        let ref1 = try model.decisionHidden(input: full1, stateTokenCount: prefix.count)
        let ref2 = try model.decisionHidden(input: full2, stateTokenCount: prefix.count)

                        let state = try model.decisionPrepareState(input: full1, stateTokenCount: prefix.count)
        // Verify the test actually exercises both linear_attention (GDN) and full_attention layers.
        let hasLinear = state.layers.contains { if case .linear = $0 { return true }; return false }
        let hasAttention = state.layers.contains { if case .attention = $0 { return true }; return false }
        XCTAssertTrue(hasLinear && hasAttention, "Expected both GDN and full-attention layers in StateOnce test")

        let fast1 = try model.decisionHiddenFromState(suffixTokenIDs: q1, state: state)
        let fast2 = try model.decisionHiddenFromState(suffixTokenIDs: q2, state: state)
        let fast1Again = try model.decisionHiddenFromState(suffixTokenIDs: q1, state: state)

        eval(ref1, ref2, fast1, fast2, fast1Again)
        let diff1 = MLX.max(MLX.abs(ref1[0, prefix.count..., 0...] - fast1[0])).item(Float.self)
        let diff2 = MLX.max(MLX.abs(ref2[0, prefix.count..., 0...] - fast2[0])).item(Float.self)
        let diffRepeat = MLX.max(MLX.abs(fast1 - fast1Again)).item(Float.self)
        XCTAssertLessThan(diff1, 1e-4, "StateOnce Q1 diverged from full prefix_bidir forward: \(diff1)")
        XCTAssertLessThan(diff2, 1e-4, "StateOnce Q2 diverged from full prefix_bidir forward: \(diff2)")
        XCTAssertLessThan(diffRepeat, 1e-6, "StateOnce repeat diverged: \(diffRepeat)")
    }
}

private struct D3ByteTokenizer: Tokenizer {
    var incrementalByteLevelDecoder: (@Sendable (Int) -> ByteLevelDecodingPiece)? {
        { .bytes([UInt8($0)]) }
    }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.map(UInt8.init), as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}
