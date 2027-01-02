import CoreImage
import Foundation
import MLX
import Testing

@testable import MLXVLM

/// What the reference processors get from Pillow or torchvision when they scale a picture: its edges keep their
/// color, and no value leaves the range from black to white.
@Suite("Scaled pictures keep their edges and their range", .serialized)
struct MediaProcessingScalingTests {
    /// A picture of gray columns, without a color space.
    private func columns(_ values: [UInt8], height: Int) -> CIImage {
        var row = Data()
        for value in values { row.append(contentsOf: [value, value, value, 255] as [UInt8]) }
        var picture = Data()
        for _ in 0 ..< height { picture.append(row) }
        return CIImage(
            bitmapData: picture, bytesPerRow: row.count,
            size: CGSize(width: values.count, height: height), format: .RGBA8, colorSpace: nil)
    }

    /// The values of the scaled picture, and their shape.
    private func scaled(
        _ image: CIImage, to size: CGSize, _ method: Method
    ) async throws -> (values: [Float], shape: [Int]) {
        try await MLXMetalTestLock.withLock {
            let result =
                method == .bicubic
                ? MediaProcessing.resampleBicubic(image, to: size) : MediaProcessing.resampleLanczos(image, to: size)
            // An empty picture cannot be rendered.
            guard result.extent.size == size else { return ([], [Int(result.extent.width), Int(result.extent.height)]) }
            let pixels = MediaProcessing.asMLXArrayUnmanaged(result)
            return (pixels.asArray(Float.self), pixels.shape)
        }
    }

    enum Method: CaseIterable, Sendable { case bicubic, lanczos }
    static let sizes = [CGSize(width: 28, height: 20), CGSize(width: 150, height: 90)]

    @Test("A white picture stays white up to its edges", arguments: Method.allCases, sizes)
    func edges(method: Method, size: CGSize) async throws {
        let white = columns(Array(repeating: 255, count: 64), height: 48)
        let (values, shape) = try await scaled(white, to: size, method)
        #expect(shape == [1, 3, Int(size.height), Int(size.width)])
        #expect(values.allSatisfy { abs($0 - 1) < 0.002 }, "from \(values.min() ?? 0) to \(values.max() ?? 0)")
    }

    @Test("Values stay between black and white", arguments: Method.allCases, sizes)
    func range(method: Method, size: CGSize) async throws {
        let stripes = columns((0 ..< 64).map { $0 / 8 % 2 == 0 ? 0 : 255 }, height: 48)
        let (values, _) = try await scaled(stripes, to: size, method)
        let (low, high) = (values.min() ?? -1, values.max() ?? 2)
        #expect(low >= 0 && high <= 1, "from \(low) to \(high)")
        #expect(low < 0.05 && high > 0.95, "the stripes are still there")
    }

    @Test("A part cut out of a picture is scaled alone", arguments: Method.allCases)
    func part(method: Method) async throws {
        let picture = columns((0 ..< 64).map { $0 < 32 ? 0 : 204 }, height: 48)
        let right = picture.cropped(to: CGRect(x: 32, y: 8, width: 32, height: 40))
        let (values, shape) = try await scaled(right, to: CGSize(width: 16, height: 20), method)
        #expect(shape == [1, 3, 20, 16])
        #expect(values.allSatisfy { abs($0 - 0.8) < 0.002 }, "from \(values.min() ?? 0) to \(values.max() ?? 0)")
    }

    @Test("A size fitted by its longest edge keeps its shape")
    func longestEdge() {
        #expect(
            MediaProcessing.fitIn(CGSize(width: 1000, height: 500), longestEdge: 200)
                == CGSize(width: 200, height: 100))
        #expect(
            MediaProcessing.fitIn(CGSize(width: 300, height: 1200), longestEdge: 400)
                == CGSize(width: 100, height: 400))
        #expect(
            MediaProcessing.fitIn(CGSize(width: 30, height: 20), longestEdge: 400) == CGSize(width: 30, height: 20))
    }
}
