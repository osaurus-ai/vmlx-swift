import Testing
@testable import MLXLMCommon

@Suite("Cuts around images")
struct PrefillMediaSplitTests {
    private static let image = TwoImagePrompt.placeholder
    /// Three images of two placeholders each, at 2, 6 and 10.
    private static let ids = [1, 2, image, image, 3, 4, image, image, 5, 6, image, image, 7, 8, 9]

    private func allowed(_ cuts: [Int], restored: Int = 0, separate: Bool = true, media: [Int] = [image]) -> [Int] {
        PrefillMediaSplit.allowedCuts(
            cuts, tokenIds: Self.ids, restored: restored, mediaTokenIds: media,
            items: separate ? TwoImagePrompt.spans(Self.ids) : [])
    }

    @Test("a cut never divides an image, and an opaque payload is not cut between images")
    func allowedCuts() {
        #expect(allowed([1, 5, 7, 9, 13]) == [1, 5, 9, 13], "7 lies inside the second image")
        #expect(allowed([7, 9]) == [9], "7 lies inside the second image, with an image of the same piece on each side")
        #expect(allowed([1, 5, 7, 9, 13], separate: false) == [1, 13])
        #expect(allowed([7, 9], restored: 5) == [9], "a restored prefix holds the first image")
        #expect(allowed([13, 14], restored: 12) == [13, 14], "only text is left")
        #expect(allowed([1, 13], media: []) == [], "no placeholder can be found")
    }

    @Test("each side of a cut gets its own images")
    func items() {
        let split = PrefillMediaSplit(
            ids: Self.ids[5...], start: 5, boundary: 9, mediaTokenIds: [Self.image], items: TwoImagePrompt.spans(Self.ids))
        guard case .items(let head, let tail) = split else {
            Issue.record("expected a split by image, got \(String(describing: split))")
            return
        }
        #expect(head.map(\.frameIndex) == [1])
        #expect(tail.map(\.frameIndex) == [2])
    }

    @Test("the input that ends between two images carries the first one only")
    func boundaryInput() throws {
        let ids = Array(Self.ids.prefix(9))  // images at 2 and 6
        let input = TwoImagePrompt.input(ids, stable: 1, preFinalUser: 5, strip: 8)
        func images(_ boundary: Int, _ items: [MediaItemSpan]) -> [Int]? {
            input.inputForCacheBoundary(tokens: Array(ids.prefix(boundary)), fullPromptTokenIds: ids, items: items)
                .map(TwoImagePrompt.images)
        }
        let items = TwoImagePrompt.spans(ids)
        #expect(images(2, items) == [])
        #expect(images(5, items) == [1])
        #expect(images(7, items) == nil, "inside the second image")
        #expect(images(8, items) == [1, 2])
        #expect(images(5, []) == nil, "the model does not say which pixels belong to which image")
    }
}
