import MLX
@testable import MLXLMCommon

/// A chat with one image in an earlier turn and another in the last message, for models that key the cache per image
/// (``MediaItemPrefixCacheModel``). The pixels of image k all have the value k.
enum TwoImagePrompt {
    static let placeholder = 99

    static func input(_ ids: [Int], stable: Int, preFinalUser: Int?, strip: Int) -> LMInput {
        let pixels = MLXArray([1, 2] as [Float], [2, 1, 1, 1]) * MLXArray.ones([2, 3, 2, 2])
        return LMInput(
            text: .init(tokens: MLXArray(ids.map(Int32.init)).reshaped(1, ids.count), tokenIds: ids),
            image: .init(pixels: pixels, frames: [THW(1, 1, 1), THW(1, 1, 1)]), mediaTokenIds: [placeholder],
            cachePrefixTokenCounts: [stable, strip], cacheStablePrefixTokenCounts: [stable],
            cachePreFinalUserBoundary: preFinalUser)
    }

    /// One image per run of placeholders.
    static func spans(_ ids: [Int]) -> [MediaItemSpan] {
        let starts = ids.indices.filter { ids[$0] == placeholder && ($0 == 0 || ids[$0 - 1] != placeholder) }
        return starts.enumerated().map { index, start in
            let end = ids[start...].firstIndex { $0 != placeholder } ?? ids.endIndex
            return MediaItemSpan(kind: .image, tokenRange: start ..< end, pixelRows: index ..< index + 1, frameIndex: index)
        }
    }

    /// The images a piece of the prompt carries.
    static func images(_ input: LMInput) -> [Int] {
        guard let pixels = input.image?.pixels else { return [] }
        return pixels[0..., 0, 0, 0].asType(.float32).asArray(Float.self).map { Int($0) }
    }
}
