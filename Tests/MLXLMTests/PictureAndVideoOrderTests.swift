import MLX
import Testing

@testable import MLXVLM

/// Qwen2-VL, Qwen2.5-VL and Muse Glimmer encode all pictures first, then all videos. A chat may hold them in any order.
@Suite("Pictures and videos keep their own features", .serialized)
struct PictureAndVideoOrderTests {
    private static let (picture, video) = (8, 9)

    /// The first value of each position after the merge: 0 for text, 1, 2, … for the rows of the features.
    private func merged(_ ids: [Int], rows: Int) async throws -> [Float] {
        try await MLXMetalTestLock.withLock {
            let features = repeated(MLXArray((1 ... rows).map { Float($0) })[0..., .newAxis], count: 4, axis: 1)
            let result = QwenVL.mergeInputIdsWithImageFeatures(
                inputIds: MLXArray(ids)[.newAxis], inputEmbeds: MLXArray.zeros([1, ids.count, 4]),
                imageFeatures: features, imageTokenId: Self.picture, videoTokenId: Self.video)
            return result[0, 0..., 0].asArray(Float.self)
        }
    }

    @Test("A video in an earlier message than a picture") func videoFirst() async throws {
        #expect(try await merged([1, 9, 9, 9, 2, 8, 8, 3], rows: 5) == [0, 3, 4, 5, 0, 1, 2, 0])
    }

    @Test("A picture between two videos") func between() async throws {
        #expect(try await merged([9, 1, 8, 8, 1, 9, 9], rows: 5) == [3, 0, 1, 2, 0, 4, 5])
    }

    @Test("Pictures before videos, and pictures alone, stay as they are") func pictureFirst() async throws {
        #expect(try await merged([1, 8, 8, 2, 9, 9, 9], rows: 5) == [0, 1, 2, 0, 3, 4, 5])
        #expect(try await merged([1, 8, 2, 8], rows: 2) == [0, 1, 0, 2])
    }
}
