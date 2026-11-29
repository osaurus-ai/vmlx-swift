import Foundation
import MLXLMCommon
import Testing

@Suite("XMLFunctionParser preserves emitted argument order")
struct XMLFunctionParserArgumentOrderTests {
    private let parser = XMLFunctionParser(startTag: "<tool_call>", endTag: "</tool_call>")

    @Test("attribute parameter form records argumentOrder in emitted order")
    func attributeFormRecordsEmittedOrder() throws {
        let content = """
        <function=agent_action>
        <parameter=verb>
        click
        </parameter>
        <parameter=target>
        {"mark": 4}
        </parameter>
        <parameter=note>
        Open Archive
        </parameter>
        </function>
        """
        let call = try #require(parser.parse(content: content, tools: nil))
        #expect(call.function.name == "agent_action")
        #expect(call.function.argumentOrder == ["verb", "target", "note"])
    }

    @Test("duplicate parameter names are deduplicated in first-seen order")
    func duplicateParameterNamesDeduplicated() throws {
        let content = """
        <function=agent_action>
        <parameter=verb>click</parameter>
        <parameter=target>{"mark": 1}</parameter>
        <parameter=verb>double_click</parameter>
        </function>
        """
        let call = try #require(parser.parse(content: content, tools: nil))
        #expect(call.function.argumentOrder == ["verb", "target"])
        #expect(call.function.arguments["verb"] == .string("double_click"))
    }

    @Test("zero-parameter call leaves argumentOrder nil")
    func zeroParametersHasNilOrder() throws {
        let content = "<function=ping></function>"
        let call = try #require(parser.parse(content: content, tools: nil))
        #expect(call.function.argumentOrder == nil)
    }

    @Test("nested ZAYA parameter form also records emitted order")
    func nestedFormRecordsEmittedOrder() throws {
        let content = """
        <function>file_edit
        <parameter><name>path</name><value>a.txt</value></parameter>
        <parameter><name>old_string</name><value>foo</value></parameter>
        <parameter><name>new_string</name><value>bar</value></parameter>
        </function>
        """
        let call = try #require(parser.parse(content: content, tools: nil))
        #expect(call.function.name == "file_edit")
        #expect(call.function.argumentOrder == ["path", "old_string", "new_string"])
    }
}
