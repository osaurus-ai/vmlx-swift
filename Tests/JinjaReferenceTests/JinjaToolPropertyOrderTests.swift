import Foundation
import Testing
import VMLXJinja

@Suite("Tool schema property-order sidecar at Jinja boundary")
struct JinjaToolPropertyOrderTests {

    private func sampleTool(order: [String]? = nil) -> [String: any Sendable] {
        var tool: [String: any Sendable] = [
            "type": "function",
            "function": [
                "name": "agent_action",
                "description": "Propose the next action.",
                "parameters": [
                    "type": "object",
                    "additionalProperties": false,
                    "properties": [
                        "target": [
                            "type": "object",
                            "properties": [
                                "point": [
                                    "anyOf": [
                                        [
                                            "type": "object",
                                            "properties": [
                                                "y": ["type": "number"],
                                                "x": ["type": "number"],
                                            ] as [String: any Sendable],
                                        ] as [String: any Sendable],
                                        [
                                            "type": "array",
                                            "items": ["type": "number"],
                                        ] as [String: any Sendable],
                                    ] as [any Sendable]
                                ] as [String: any Sendable]
                            ] as [String: any Sendable],
                        ] as [String: any Sendable],
                        "verb": [
                            "type": "string",
                            "enum": ["click"],
                        ] as [String: any Sendable],
                        "actions": [
                            "type": "array",
                            "items": [
                                "type": "object",
                                "properties": [
                                    "target": ["type": "object"],
                                    "verb": ["type": "string"],
                                    "note": ["type": "string"],
                                ] as [String: any Sendable],
                            ] as [String: any Sendable],
                        ] as [String: any Sendable],
                        "note": ["type": "string"],
                    ] as [String: any Sendable],
                    "required": ["verb"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
        if let order {
            tool[Value.toolPropertyOrderKey] = order
        }
        return tool
    }

    @Test("reorders properties in declared order, keeps envelope sorted, and strips sidecar")
    func reordersDeclaredPropertiesAndStripsSidecar() throws {
        let tool = sampleTool(order: ["verb", "target", "x", "y"])
        let value = try Value.chatTemplateToolValue(tool)
        let rendered = try Template("{{ tool | tojson }}").render(["tool": value])

        // Sidecar is never rendered.
        #expect(!rendered.contains(Value.toolPropertyOrderKey))
        #expect(!rendered.contains("_vmlx_tool_property_order"))

        // Envelope keys stay canonical sorted (`function` before `type`, `description` before `name`).
        let fnIdx = try #require(rendered.range(of: #""function""#)?.lowerBound)
        let typeIdx = try #require(rendered.range(of: #""type": "function""#)?.lowerBound)
        #expect(fnIdx < typeIdx)

        // Top-level properties: `verb`, `target`, then remaining sorted (`actions`, `note`).
        let propsRange = try #require(rendered.range(of: #""properties": {"#))
        let topVerb = try #require(rendered.range(of: #""verb""#, range: propsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        let topTarget = try #require(rendered.range(of: #""target""#, range: propsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        let topActions = try #require(rendered.range(of: #""actions""#, range: propsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        let topNote = try #require(rendered.range(of: #""note""#, range: propsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        #expect(topVerb < topTarget)
        #expect(topTarget < topActions)
        #expect(topActions < topNote)

        // Nested `actions.items.properties` also orders `verb`, `target`, `note`.
        let itemsRange = try #require(rendered.range(of: #""items": {"#))
        let nestedVerb = try #require(rendered.range(of: #""verb""#, range: itemsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        let nestedTarget = try #require(rendered.range(of: #""target""#, range: itemsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        let nestedNote = try #require(rendered.range(of: #""note""#, range: itemsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        #expect(nestedVerb < nestedTarget)
        #expect(nestedTarget < nestedNote)

        // Nested `anyOf` branch also keeps `x` before `y`.
        let anyOfRange = try #require(rendered.range(of: #""anyOf""#))
        let xIdx = try #require(rendered.range(of: #""x""#, range: anyOfRange.upperBound ..< rendered.endIndex)?.lowerBound)
        let yIdx = try #require(rendered.range(of: #""y""#, range: anyOfRange.upperBound ..< rendered.endIndex)?.lowerBound)
        #expect(xIdx < yIdx)
    }

    @Test("no sidecar produces byte-identical output to Value(any:)")
    func noSidecarIsByteIdentical() throws {
        let tool = sampleTool(order: nil)
        let template = try Template("{{ tool | tojson }}")
        let baseline = try template.render(["tool": Value(any: tool)])
        let actual = try template.render(["tool": Value.chatTemplateToolValue(tool)])
        #expect(actual == baseline)
    }

    @Test("empty, stale, or duplicate sidecar leaves canonical sorted order untouched and strips sidecar",
          arguments: [[], ["nonexistent_a", "nonexistent_b"], ["verb", "verb"]])
    func invalidOrStaleSidecarIgnored(_ order: [String]) throws {
        let template = try Template("{{ tool | tojson }}")
        let baseline = try template.render(["tool": Value(any: sampleTool(order: nil))])
        let actual = try template.render(["tool": Value.chatTemplateToolValue(sampleTool(order: order))])
        #expect(actual == baseline)
        #expect(!actual.contains(Value.toolPropertyOrderKey))
    }

    @Test("works after Foundation JSONSerialization round-trip and on bare function specs")
    func foundationRoundTripAndBareSpec() throws {
        let raw = sampleTool(order: ["verb", "target"])
        let data = try JSONSerialization.data(withJSONObject: raw, options: [.sortedKeys])
        let bridged = try #require(JSONSerialization.jsonObject(with: data) as? [String: any Sendable])
        let rendered = try Template("{{ tool | tojson }}").render(["tool": Value.chatTemplateToolValue(bridged)])
        #expect(!rendered.contains(Value.toolPropertyOrderKey))
        let propsRange = try #require(rendered.range(of: #""properties": {"#))
        let verbIdx = try #require(rendered.range(of: #""verb""#, range: propsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        let targetIdx = try #require(rendered.range(of: #""target""#, range: propsRange.upperBound ..< rendered.endIndex)?.lowerBound)
        #expect(verbIdx < targetIdx)

        // Bare function spec (e.g. LFM2 native format).
        let bare: [String: any Sendable] = [
            "name": "file_edit",
            "parameters": [
                "type": "object",
                "properties": [
                    "new_string": ["type": "string"],
                    "old_string": ["type": "string"],
                    "path": ["type": "string"],
                ] as [String: any Sendable],
            ] as [String: any Sendable],
            Value.toolPropertyOrderKey: ["path", "old_string", "new_string"],
        ]
        let bareRendered = try Template("{{ tool | tojson }}").render(["tool": Value.chatTemplateToolValue(bare)])
        #expect(!bareRendered.contains(Value.toolPropertyOrderKey))
        let pIdx = try #require(bareRendered.range(of: #""path""#)?.lowerBound)
        let oIdx = try #require(bareRendered.range(of: #""old_string""#)?.lowerBound)
        let nIdx = try #require(bareRendered.range(of: #""new_string""#)?.lowerBound)
        #expect(pIdx < oIdx)
        #expect(oIdx < nIdx)
    }
}
