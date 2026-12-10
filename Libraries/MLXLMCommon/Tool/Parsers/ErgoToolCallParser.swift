// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation

/// Amazon Ergo tool-call parser (`<ctrl3>{"name":...,"arguments":...}<ctrl4>`, terminated by `<ctrl100>`).
public struct ErgoToolCallParser: ToolCallParser, Sendable {
    private let inner = JSONToolCallParser(startTag: "<ctrl3>", endTag: "<ctrl4>")

    public init() {}

    public var startTag: String? { inner.startTag }
    public var endTag: String? { inner.endTag }
    public var orphanStripTags: [String] { ["<ctrl4>", "<ctrl100>"] }

    public func parse(content: String, tools: [ToolSpec]?) -> ToolCall? {
        inner.parse(content: content, tools: tools)
    }

    public func parseEOS(_ content: String, tools: [ToolSpec]?) -> [ToolCall] {
        inner.parseEOS(content, tools: tools)
    }
}
