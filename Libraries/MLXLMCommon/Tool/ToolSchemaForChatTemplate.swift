import Foundation

public typealias ToolSpec = [String: any Sendable]

/// Reserved top-level ToolSpec sidecar key carrying declared `properties` key order
/// for local chat templates. Stripped at the template boundary before rendering.
public let toolPropertyOrderSpecKey = "_vmlx_tool_property_order"

/// INVARIANT: configured chat templates receive the original JSON Schema,
/// including unions, null values, boolean schemas and additionalProperties.
/// Jinja filters own reference-compatible value coercion; the host must not
/// discard constraints or invent types to work around an interpreter error.
/// Historical public names are retained for source compatibility.
public func normalizedToolsForChatTemplate(_ tools: [ToolSpec]?) -> [ToolSpec]? {
    tools
}

public func normalizedToolForChatTemplate(_ tool: ToolSpec) -> ToolSpec {
    tool
}
