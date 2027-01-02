import Foundation
import Testing

@testable import MLXLMCommon

/// Muse Glimmer's turn is a recipient-channel envelope:
///
/// ```
/// <|start|>assistant to=self<|message|>THINKING<|eom|>
/// <|start|>assistant to=user<|message|>ANSWER<|eot|>
/// ```
///
/// A tool call names the tool as the recipient, and that spelling matched no
/// tag or alias, so `to=underwriting_daily_summary<|message|>` streamed
/// verbatim into the reasoning rail — consistently at the end of the first
/// think block, because `<|start|>assistant` had already opened reasoning.
///
/// The header is protocol. These pin that it is consumed, that `self`/`user`
/// keep their tag meanings, and that ordinary prose containing `to=` is not
/// eaten.
@Suite("Muse recipient channel headers")
struct MuseRecipientHeaderTests {

    private func parser() throws -> ReasoningParser {
        try #require(ReasoningParser.fromCapabilityName("muse_glimmer"))
    }

    private func run(_ parser: inout ReasoningParser, _ chunks: [String])
        -> (reasoning: String, content: String)
    {
        var reasoning = "", content = ""
        for chunk in chunks {
            for segment in parser.feed(chunk) {
                switch segment {
                case .reasoning(let t): reasoning += t
                case .content(let t): content += t
                }
            }
        }
        for segment in parser.flush() {
            switch segment {
            case .reasoning(let t): reasoning += t
            case .content(let t): content += t
            }
        }
        return (reasoning, content)
    }

    @Test("a tool recipient header never reaches the rail and closes reasoning")
    func toolHeaderIsConsumed() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=self<|message|>Let's do that.",
            "<|start|>assistant to=underwriting_underwriter_daily_summary<|message|>",
            "<atem:function_calls><atem:invoke name=\"underwriting_underwriter_daily_summary\"><atem:parameter name=\"since\">yesterday</atem:parameter></atem:invoke></atem:function_calls><|eot|>",
        ])
        #expect(!out.reasoning.contains("to=underwriting_underwriter_daily_summary"))
        #expect(!out.reasoning.contains("<|message|>"))
        #expect(!out.reasoning.contains("<atem:function_calls>"))
        #expect(out.reasoning.contains("Let's do that."))
        #expect(out.content.contains("<atem:function_calls>"))
        #expect(!out.content.contains("to=underwriting_underwriter_daily_summary"))
    }

    @Test("the header still goes when split across chunks")
    func splitHeaderIsConsumed() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=self<|message|>thinking",
            "<|start|>assistant to=under",
            "writing_daily<|mess",
            "age|>body<|eom|>",
        ])
        #expect(!out.reasoning.contains("to=under"))
        #expect(!out.reasoning.contains("<|message|>"))
        #expect(out.reasoning.contains("thinking"))
    }

    /// The regression that matters: `to=user<|message|>` is the END alias. If
    /// header consumption swallowed it, reasoning would never close and the
    /// whole answer would stream as thinking.
    @Test("to=user still closes reasoning so the answer is content")
    func userRecipientStillClosesReasoning() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=self<|message|>deliberating<|eom|>",
            "<|start|>assistant to=user<|message|>Here is the answer.<|eot|>",
        ])
        #expect(out.reasoning.contains("deliberating"))
        #expect(out.content.contains("Here is the answer."))
        #expect(!out.content.contains("to=user"))
    }

    @Test("to=self still opens reasoning")
    func selfRecipientStillOpensReasoning() throws {
        var p = try parser()
        let out = run(&p, ["<|start|>assistant to=self<|message|>private thought<|eom|>"])
        #expect(out.reasoning.contains("private thought"))
        #expect(out.content.isEmpty)
    }

    @Test("a full turn: think, call a tool, then answer")
    func fullTurn() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=self<|message|>I need yesterday's summary.<|eom|>",
            "<|start|>assistant to=daily_summary<|message|><atem:function_calls><atem:invoke name=\"daily_summary\"><atem:parameter name=\"since\">yesterday</atem:parameter></atem:invoke></atem:function_calls><|eom|>",
            "<|start|>assistant to=user<|message|>Yesterday had 14 items.<|eot|>",
        ])
        #expect(out.reasoning.contains("I need yesterday's summary."))
        #expect(!out.reasoning.contains("<atem:function_calls>"))
        #expect(!out.reasoning.contains("since"))
        #expect(out.content.contains("<atem:function_calls>"))
        #expect(out.content.contains("Yesterday had 14 items."))
        #expect(!out.reasoning.contains("to=daily_summary"))
        #expect(!out.content.contains("to=daily_summary"))
        #expect(!out.content.contains("<|message|>"))
    }

    // MARK: - Must not eat ordinary text

    @Test("prose containing to= is left alone")
    func proseWithToEqualsSurvives() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=user<|message|>",
            "Set the query to=all and compare it to=none, then report.<|eot|>",
        ])
        #expect(out.content.contains("to=all"))
        #expect(out.content.contains("to=none"))
    }

    @Test("a recipient name with spaces is prose, not a header")
    func spacedRecipientIsNotAHeader() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=user<|message|>",
            "compare to=the first value<|message|> and stop.<|eot|>",
        ])
        #expect(out.content.contains("to=the first value"))
    }

    @Test("the classifier accepts identifiers and rejects prose")
    func recipientNameShapes() {
        for good in ["daily_summary", "a", "tool.v2", "web-search", "T9"] {
            #expect(ReasoningParser.isRecipientName(good), "rejected \(good)")
        }
        for bad in ["", "two words", "has\nnewline", String(repeating: "x", count: 129)] {
            #expect(!ReasoningParser.isRecipientName(bad), "accepted \(bad.debugDescription)")
        }
    }

    // MARK: - The shapes that actually ship

    /// Live Muse output ends the header at `<|message|` with no closing `>`,
    /// because the tool-call envelope after it is consumed downstream.
    /// Requiring the full spelling meant the header never matched — this is
    /// the exact text that leaked in production.
    @Test("the open `<|message|` terminator is enough")
    func openTerminatorIsConsumed() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=self<|message|>Let's call it. ",
            "to=get_current_time<|message|",
        ])
        #expect(!out.reasoning.contains("to=get_current_time"))
        #expect(!out.reasoning.contains("<|message|"))
        #expect(out.reasoning.contains("Let's call it."))
    }

    /// And when the turn simply ends on the header, flush must DROP it rather
    /// than emit what it was holding.
    @Test("a header held at end-of-stream is dropped, not flushed")
    func heldHeaderIsDroppedOnFlush() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=self<|message|>thinking about it. ",
            "to=some_tool",
        ])
        #expect(!out.reasoning.contains("to=some_tool"))
        #expect(out.reasoning.contains("thinking about it."))
        #expect(out.content.isEmpty)
    }

    @Test("the closing `>` is swallowed when it does arrive and body routes to content")
    func closingBracketIsSwallowed() throws {
        var p = try parser()
        let out = run(&p, [
            "<|start|>assistant to=self<|message|>a. ",
            "to=tool_x<|message|>body<|eom|>",
        ])
        #expect(!out.reasoning.contains(">body"), "leaked the closing bracket")
        #expect(!out.content.contains(">body"), "leaked the closing bracket into content")
        #expect(out.content.contains("body"))
        #expect(!out.reasoning.contains("body"))
    }

    // MARK: - Terminal reasoning state & ATEM channel isolation across chunk sizes

    private func runChunked(_ text: String, chunkSize: Int) throws
        -> (reasoning: String, content: String, insideBeforeFlush: Bool)
    {
        var p = try parser()
        var reasoning = ""
        var content = ""
        var idx = text.startIndex
        while idx < text.endIndex {
            let end = text.index(idx, offsetBy: chunkSize, limitedBy: text.endIndex) ?? text.endIndex
            for seg in p.feed(String(text[idx ..< end])) {
                switch seg {
                case .reasoning(let t): reasoning += t
                case .content(let t): content += t
                }
            }
            idx = end
        }
        let insideBeforeFlush = p.isInsideReasoning
        for seg in p.flush() {
            switch seg {
            case .reasoning(let t): reasoning += t
            case .content(let t): content += t
            }
        }
        return (reasoning, content, insideBeforeFlush)
    }

    @Test(
        "tool-call and commentary channels close reasoning across chunk sizes 1, 7, and 1000",
        arguments: [1, 7, 1000]
    )
    func toolCallClosesReasoningAcrossChunkSizes(_ chunkSize: Int) throws {
        let atem =
            "<atem:function_calls>\n<atem:invoke name=\"file_edit\">\n"
            + "<atem:parameter name=\"path\">a.swift</atem:parameter>\n"
            + "</atem:invoke>\n</atem:function_calls>"

        // 1. to=user answer -> isInsideReasoning false
        let userOut = try runChunked(
            "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>done",
            chunkSize: chunkSize
        )
        #expect(!userOut.insideBeforeFlush)
        #expect(userOut.reasoning == "plan")
        #expect(userOut.content == "done")

        // 2. tool call, no terminator -> isInsideReasoning false, ATEM on .content
        let noTerm = try runChunked(
            "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=file_edit<|message|>\(atem)",
            chunkSize: chunkSize
        )
        #expect(!noTerm.insideBeforeFlush)
        #expect(noTerm.reasoning == "plan")
        #expect(noTerm.content == atem)
        #expect(!noTerm.content.hasPrefix(">"))

        // 3. tool call + <|eot|> -> isInsideReasoning false, ATEM on .content
        let withEot = try runChunked(
            "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=file_edit<|message|>\(atem)<|eot|>",
            chunkSize: chunkSize
        )
        #expect(!withEot.insideBeforeFlush)
        #expect(withEot.reasoning == "plan")
        #expect(withEot.content == "\(atem)<|eot|>")

        // 4. tool call + <|eom|> -> isInsideReasoning false, ATEM on .content
        let withEom = try runChunked(
            "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=file_edit<|message|>\(atem)<|eom|>",
            chunkSize: chunkSize
        )
        #expect(!withEom.insideBeforeFlush)
        #expect(withEom.reasoning == "plan")
        #expect(withEom.content == atem)

        // 5. to=commentary -> visible content, isInsideReasoning false
        let commentary = try runChunked(
            "<|start|>assistant to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Editing now.<|eom|><|start|>assistant to=file_edit<|message|>\(atem)",
            chunkSize: chunkSize
        )
        #expect(!commentary.insideBeforeFlush)
        #expect(commentary.reasoning == "plan")
        #expect(commentary.content == "Editing now.\(atem)")

        // 6. genuine unclosed to=self still reports isInsideReasoning true
        let unclosed = try runChunked(
            "<|start|>assistant to=self<|message|>still deliberating",
            chunkSize: chunkSize
        )
        #expect(unclosed.insideBeforeFlush)
        #expect(unclosed.reasoning == "still deliberating")
        #expect(unclosed.content.isEmpty)

        // 7. prose containing "to=" followed by a real tool header in the same buffer
        let proseThenTool = try runChunked(
            "<|start|>assistant to=self<|message|>compare to=1 then act to=file_edit<|message|>\(atem)",
            chunkSize: chunkSize
        )
        #expect(!proseThenTool.insideBeforeFlush)
        #expect(proseThenTool.reasoning == "compare to=1 then act")
        #expect(proseThenTool.content == atem)
    }

    @Test(
        "full ReasoningParser + ATEMToolCallParser routing keeps XML out of reasoning and ignores quoted examples inside to=self",
        arguments: [1, 7, 1000]
    )
    func endToEndReasoningAndAtemToolRouting(_ chunkSize: Int) throws {
        let raw =
            "<|start|>assistant to=self<|message|>I should not run <atem:function_calls>"
            + "<atem:invoke name=\"wrong_tool\"><atem:parameter name=\"x\">1</atem:parameter>"
            + "</atem:invoke></atem:function_calls> inside thinking.<|eom|>"
            + "<|start|>assistant to=file_edit<|message|><atem:function_calls>\n"
            + "<atem:invoke name=\"file_edit\">\n"
            + "<atem:parameter name=\"path\">main.swift</atem:parameter>\n"
            + "<atem:parameter name=\"edits\">[{\"old_string\":\"a\",\"new_string\":\"b\"}]</atem:parameter>\n"
            + "</atem:invoke>\n"
            + "</atem:function_calls>"

        var rp = try parser()
        let tp = ToolCallProcessor(format: .atem, tools: nil)
        var reasoning = ""
        var visible = ""
        var calls: [ToolCall] = []

        func handle(_ segment: ReasoningSegment) {
            let channel: GenerationTextChannel
            let text: String
            switch segment {
            case .reasoning(let r):
                channel = .reasoning
                text = r
            case .content(let c):
                channel = .content
                text = c
            }
            for event in routeGenerationText(text, channel: channel, through: tp) {
                switch event {
                case .reasoning(let r): reasoning += r
                case .chunk(let c): visible += c
                case .toolCall(let call): calls.append(call)
                case .toolCallProgress, .prefillProgress, .info: break
                }
            }
        }

        var idx = raw.startIndex
        while idx < raw.endIndex {
            let end = raw.index(idx, offsetBy: chunkSize, limitedBy: raw.endIndex) ?? raw.endIndex
            for seg in rp.feed(String(raw[idx ..< end])) { handle(seg) }
            idx = end
        }
        let terminalUnclosed = rp.isInsideReasoning
        for seg in rp.flush() { handle(seg) }
        for event in flushGenerationText(
            channel: rp.isInsideReasoning ? .reasoning : .content,
            through: tp
        ) {
            switch event {
            case .reasoning(let r): reasoning += r
            case .chunk(let c): visible += c
            case .toolCall(let call): calls.append(call)
            case .toolCallProgress, .prefillProgress, .info: break
            }
        }

        #expect(!terminalUnclosed)
        #expect(calls.count == 1)
        #expect(calls.first?.function.name == "file_edit")
        #expect(calls.first?.function.arguments["path"] == .string("main.swift"))
        #expect(visible.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        #expect(reasoning.contains("wrong_tool"))
        #expect(!reasoning.contains("file_edit"))
    }
}

/// The parser above is only useful if the Muse bundle actually selects it.
/// `muse_glimmer` had no entry in `reasoningStampFromModelType`, so it fell
/// through to "none" and the recipient-channel parser was never reached — the
/// header kept leaking through two rounds of parser fixes.
@Suite("Muse reasoning stamp resolution")
struct MuseReasoningStampTests {

    @Test(arguments: ["muse_glimmer", "muse-glimmer", "MUSE_GLIMMER", "muse_glimmer_vl"])
    func museResolvesToItsOwnParser(_ modelType: String) {
        #expect(reasoningStampFromModelType(modelType) == "muse_glimmer",
            "\(modelType) resolved to \(reasoningStampFromModelType(modelType))")
    }

    @Test("the resolved stamp builds the recipient-channel parser")
    func stampBuildsTheRightParser() throws {
        let stamp = reasoningStampFromModelType("muse_glimmer")
        let parser = try #require(ReasoningParser.fromCapabilityName(stamp))
        #expect(parser.consumesRecipientHeaders)
    }

    /// Neighbouring families must be untouched.
    @Test func otherFamiliesUnchanged() {
        #expect(reasoningStampFromModelType("gemma4") == "harmony")
        #expect(reasoningStampFromModelType("qwen3") == "think_xml")
        #expect(reasoningStampFromModelType("deepseek_v4") == "think_xml")
        #expect(reasoningStampFromModelType("llama") == "none")
    }
}

/// `forPrompt` is the only constructor the generation loop uses, and it
/// rebuilds the parser field by field. Anything the family configured that is
/// not carried across is silently lost at runtime while every stamp-resolved
/// unit test still passes — which is exactly how the Muse header leak survived
/// three correct parser fixes.
@Suite("forPrompt preserves family capabilities")
struct ForPromptCarryOverTests {

    @Test("recipient-header consumption survives the rebuild")
    func carriesRecipientHeaderFlag() throws {
        let base = try #require(ReasoningParser.fromCapabilityName("muse_glimmer"))
        #expect(base.consumesRecipientHeaders)

        for tail in ["", "<|start|>assistant to=self<|message|>", "some prompt tail"] {
            let live = try #require(
                ReasoningParser.forPrompt(stampName: "muse_glimmer", promptTail: tail))
            #expect(live.consumesRecipientHeaders,
                "lost the flag for promptTail: \(tail.debugDescription)")
        }
    }

    /// The behaviour, not just the flag: a parser built the way the loop
    /// builds it must actually swallow the header.
    @Test("a prompt-resolved parser consumes the header")
    func promptResolvedParserConsumesHeader() throws {
        var p = try #require(
            ReasoningParser.forPrompt(
                stampName: "muse_glimmer",
                promptTail: "<|start|>assistant to=self<|message|>"))
        var reasoning = ""
        for segment in p.feed("thinking. to=get_current_time<|message|") + p.flush() {
            if case .reasoning(let t) = segment { reasoning += t }
        }
        #expect(!reasoning.contains("to=get_current_time"), "leaked: \(reasoning)")
        #expect(!reasoning.contains("<|message|"))
        #expect(reasoning.contains("thinking."))
    }

    /// The other carried fields stay carried.
    @Test("stray-tag policy and aliases still survive")
    func carriesExistingFields() throws {
        let base = try #require(ReasoningParser.fromCapabilityName("muse_glimmer"))
        let live = try #require(
            ReasoningParser.forPrompt(stampName: "muse_glimmer", promptTail: "x"))
        #expect(live.stripStrayTags == base.stripStrayTags)
        #expect(live.startTagAliases == base.startTagAliases)
        #expect(live.endTagAliases == base.endTagAliases)
    }
}
