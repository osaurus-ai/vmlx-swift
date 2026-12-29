import Foundation
import MLX
import Testing

@testable import MLXVLM

/// Expected values: torch, `interpolate(..., mode="bilinear", align_corners=False, antialias=True)`, as in
/// transformers' Siglip2VisionEmbeddings.
@Suite("LFM2-VL resizes position embeddings as SigLIP 2 does", .serialized)
struct LFM2VLPositionTests {
    @Test(
        "A 4 x 4 grid with two features",
        arguments: [
            (3, 6, [6.788, 8.8, 9.127, 11.691, 12.567, 15.8, 16.97, 20.67, 22.037, 26.14, 26.003, 30.393]),
            (2, 4, [18.84, 22.013, 25.674, 29.694, 34.021, 38.627, 43.49, 48.593, 81.051, 87.468, 94.064, 100.833]),
            (8, 8, [0.0, 1.0, 0.707, 2.049, 2.121, 4.147, 4.121, 6.692, 6.707, 9.684, 9.674, 13.015, 13.023, 16.685]),
        ])
    func resized(height: Int, width: Int, first: [Float]) async throws {
        let (shape, values) = try await MLXMetalTestLock.withLock {
            let grid = pow(MLXArray(0 ..< 32).asType(.float32), 1.5).reshaped(4, 4, 2)
            let result = LFM2VL.resizedPositions(grid, height: height, width: width)
            return (result.shape, result.reshaped(-1).asArray(Float.self))
        }
        #expect(shape == [height * width, 2])
        for (value, expected) in zip(values, first) { #expect(abs(value - expected) < 0.002) }
    }
}
