import Foundation
import MLX
import XCTest

@testable import MLXLMCommon

/// `NativeMTPHeadRowStore` on plain KV caches whose row `r` holds the value of the prompt position it stands for, so
/// every assertion can read back which rows a request got.
final class NativeMTPHeadRowStoreTests: XCTestCase {
    /// One head layer with a row per entry of `positions`, each row filled with its position.
    private func head(_ positions: [Int], extraRows: Int = 0) -> [KVCache] {
        let cache = KVCacheSimple()
        let values = (positions + Array(repeating: -1, count: extraRows)).map(Float.init)
        let rows = MLXArray(values).reshaped(1, 1, values.count, 1) * MLXArray.ones([1, 1, 1, 4])
        _ = cache.update(keys: rows, values: rows)
        return [cache]
    }

    /// The position each row of `cache` stands for.
    private func rowValues(_ cache: [KVCache]) -> [Int] {
        guard let keys = cache.first?.state.first else { return [] }
        return keys[0, 0, 0..., 0].asArray(Float.self).map { Int($0) }
    }

    func testReusesRowsUpToTheRestoredCountAndTheSharedPrefix() throws {
        try MLXMetalTestLock.withLock {
            let store = NativeMTPHeadRowStore()
            let tokens = Array(100 ..< 110)
            // Nine prompt rows plus the row that pairs the last position with the sampled token, which is not kept.
            store.store(
                tokens: tokens, mediaSalt: nil, positions: Array(0 ..< 9),
                head: head(Array(0 ..< 9), extraRows: 1))

            XCTAssertNil(
                store.rows(tokens: tokens, restored: 0, mediaSalt: nil),
                "nothing restored, nothing to add")
            // Restored 6 tokens: the tail starts at position 6, so rows 0...5 (the last pairs h5 with x6).
            let restored6 = try XCTUnwrap(store.rows(tokens: tokens, restored: 6, mediaSalt: nil))
            XCTAssertEqual(restored6.positions, Array(0 ... 5))
            XCTAssertEqual(rowValues(restored6.cache), Array(0 ... 5))
            XCTAssertEqual(restored6.cache.first?.offset, 6)
            // The whole prompt but its last token restored: every kept row.
            XCTAssertEqual(
                store.rows(tokens: tokens, restored: 9, mediaSalt: nil)?.positions, Array(0 ... 8))
            // Seven shared tokens: row 5 pairs h5 with x6, the last token both prompts share.
            let diverging = Array(tokens.prefix(7)) + [1, 2, 3]
            XCTAssertEqual(
                store.rows(tokens: diverging, restored: 9, mediaSalt: nil)?.positions,
                Array(0 ... 5))
            XCTAssertNil(
                store.rows(tokens: [7] + tokens, restored: 9, mediaSalt: nil), "no shared prefix")
        }
    }

    func testOtherMediaGetsNoRows() throws {
        try MLXMetalTestLock.withLock {
            let store = NativeMTPHeadRowStore()
            let tokens = Array(0 ..< 8)
            store.store(
                tokens: tokens, mediaSalt: "page-1", positions: Array(0 ..< 7),
                head: head(Array(0 ..< 7)))
            XCTAssertNil(
                store.rows(tokens: tokens, restored: 7, mediaSalt: "page-2"),
                "the same placeholder tokens with other media have other hidden states")
            XCTAssertNil(store.rows(tokens: tokens, restored: 7, mediaSalt: nil))
            XCTAssertEqual(
                store.rows(tokens: tokens, restored: 7, mediaSalt: "page-1")?.positions.count, 7)
        }
    }

    func testRowsAreCopiesTheRequestMayWriteTo() throws {
        try MLXMetalTestLock.withLock {
            let store = NativeMTPHeadRowStore()
            let tokens = Array(0 ..< 8)
            let live = head(Array(0 ..< 7))
            store.store(tokens: tokens, mediaSalt: nil, positions: Array(0 ..< 7), head: live)
            // The request that stored them goes on rolling its head back and writing over the same rows...
            let overwrite = MLXArray.ones([1, 1, 3, 4]) * 99
            _ = live[0].trim(3)
            _ = live[0].update(keys: overwrite, values: overwrite)

            // ...and so does the request that fetched them.
            let first = try XCTUnwrap(store.rows(tokens: tokens, restored: 7, mediaSalt: nil))
            let extra = MLXArray.ones([1, 1, 2, 4]) * 42
            _ = first.cache[0].trim(2)
            _ = first.cache[0].update(keys: extra, values: extra)
            XCTAssertEqual(rowValues(first.cache), [0, 1, 2, 3, 4, 42, 42])
            let second = try XCTUnwrap(store.rows(tokens: tokens, restored: 7, mediaSalt: nil))
            XCTAssertEqual(
                rowValues(second.cache), Array(0 ..< 7), "neither write reaches the stored rows")
        }
    }

    func testAContainedEntryIsReplacedAndTheBudgetDropsTheOldest() throws {
        try MLXMetalTestLock.withLock {
            let store = NativeMTPHeadRowStore()
            let turn1 = Array(0 ..< 6)
            let turn2 = turn1 + [50, 51, 52, 53]
            store.store(
                tokens: turn1, mediaSalt: nil, positions: Array(0 ..< 5), head: head(Array(0 ..< 5))
            )
            // The next turn restored turn 1 and primed its tail: its rows extend turn 1's.
            store.store(
                tokens: turn2, mediaSalt: nil, positions: Array(0 ..< 9), head: head(Array(0 ..< 9))
            )
            XCTAssertEqual(store.count, 1, "an entry the newer one contains is dropped")

            let other = Array(200 ..< 210)
            store.store(
                tokens: other, mediaSalt: nil, positions: Array(0 ..< 9), head: head(Array(0 ..< 9))
            )
            XCTAssertEqual(store.count, 2)

            let bytes = store.storedBytes / 2
            let small = NativeMTPHeadRowStore(maxBytes: bytes + bytes / 2)
            small.store(
                tokens: turn2, mediaSalt: nil, positions: Array(0 ..< 9), head: head(Array(0 ..< 9))
            )
            small.store(
                tokens: other, mediaSalt: nil, positions: Array(0 ..< 9), head: head(Array(0 ..< 9))
            )
            XCTAssertEqual(small.count, 1)
            XCTAssertNil(
                small.rows(tokens: turn2, restored: 9, mediaSalt: nil),
                "the least recently used goes")
            XCTAssertNotNil(small.rows(tokens: other, restored: 9, mediaSalt: nil))
        }
    }

    func testAnEntryWithAGapKeepsEachRowsPosition() throws {
        try MLXMetalTestLock.withLock {
            let store = NativeMTPHeadRowStore()
            let tokens = Array(0 ..< 10)
            // Rows 0...2 came from an earlier prompt, then this request restored up to 7 and primed 7 and 8.
            let positions = [0, 1, 2, 7, 8]
            store.store(tokens: tokens, mediaSalt: nil, positions: positions, head: head(positions))
            XCTAssertEqual(
                store.rows(tokens: tokens, restored: 9, mediaSalt: nil)?.positions, positions)
            let restored5 = try XCTUnwrap(store.rows(tokens: tokens, restored: 5, mediaSalt: nil))
            XCTAssertEqual(restored5.positions, [0, 1, 2])
            XCTAssertEqual(rowValues(restored5.cache), [0, 1, 2])
        }
    }

    func testMalformedInputIsNotStored() throws {
        try MLXMetalTestLock.withLock {
            let store = NativeMTPHeadRowStore()
            let tokens = Array(0 ..< 8)
            store.store(tokens: tokens, mediaSalt: nil, positions: [0, 1, 2], head: head([0, 1]))
            store.store(
                tokens: tokens, mediaSalt: nil, positions: [0, 2, 1], head: head([0, 2, 1]))
            store.store(tokens: tokens, mediaSalt: nil, positions: [0, 7], head: head([0, 7]))
            XCTAssertEqual(
                store.count, 0,
                "fewer rows than positions, unordered positions, or a row past the prompt")
        }
    }
}
