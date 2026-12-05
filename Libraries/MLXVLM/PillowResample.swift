// Pillow's resampling of 8-bit images, in pure Swift, so that a processor whose reference resizes
// with PIL (transformers' PIL backend) gets the same bytes on every platform.
//
// Port of Pillow's libImaging/Resample.c (precompute_coeffs, normalize_coeffs_8bpc,
// ImagingResampleHorizontal_8bpc, ImagingResampleVertical_8bpc, ImagingResampleInner) for the
// BICUBIC filter and a box of the whole image (Image.resize without box or reducing_gap), and of
// libImaging/AlphaComposite.c for compositing onto an opaque background.
// Pillow is under the MIT-CMU licence (HPND): Copyright © 1997-2011 by Secret Labs AB,
// Copyright © 1995-2011 by Fredrik Lundh and contributors, Copyright © 2010 by Jeffrey A. Clark
// and contributors.

import Foundation

/// An 8-bit image, row-major, `channels` interleaved bytes per pixel.
public struct PillowImage: Equatable, Sendable {
    public var width: Int
    public var height: Int
    public var channels: Int
    public var bytes: [UInt8]

    public init(width: Int, height: Int, channels: Int, bytes: [UInt8]) {
        precondition(width > 0 && height > 0 && channels > 0, "empty image")
        precondition(bytes.count == width * height * channels, "byte count does not match the size")
        self.width = width
        self.height = height
        self.channels = channels
        self.bytes = bytes
    }
}

public enum PillowResample {
    /// Pillow's PRECISION_BITS for 8-bit resampling: 32 - 8 - 2.
    static let precisionBits = 22

    /// Pillow's bicubic_filter, a = -0.5.
    static func bicubic(_ value: Double) -> Double {
        let a = -0.5
        let x = abs(value)
        if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
        if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
        return 0
    }

    struct Coefficients {
        let kernelSize: Int
        /// (first source index, count) per output index.
        var bounds: [(start: Int, count: Int)]
        /// kernelSize fixed-point weights per output index.
        let weights: [Int32]
    }

    /// precompute_coeffs for a box of the whole input, then normalize_coeffs_8bpc.
    static func coefficients(inSize: Int, outSize: Int) -> Coefficients {
        let support = 2.0  // the bicubic filter's support
        let scale = Double(inSize) / Double(outSize)
        let filterScale = max(scale, 1)
        let scaledSupport = support * filterScale
        let kernelSize = Int(scaledSupport.rounded(.up)) * 2 + 1
        let ss = 1 / filterScale
        var bounds = [(start: Int, count: Int)]()
        bounds.reserveCapacity(outSize)
        var weights = [Int32](repeating: 0, count: outSize * kernelSize)
        var k = [Double](repeating: 0, count: kernelSize)
        let one = Double(1 << precisionBits)
        for out in 0 ..< outSize {
            let center = (Double(out) + 0.5) * scale
            // C's (int) cast truncates toward zero, as Int(Double) does.
            let start = max(0, Int(center - scaledSupport + 0.5))
            let count = min(inSize, Int(center + scaledSupport + 0.5)) - start
            var total = 0.0
            for x in 0 ..< count {
                let w = bicubic((Double(x + start) - center + 0.5) * ss)
                k[x] = w
                total += w
            }
            for x in 0 ..< kernelSize {
                var w = x < count ? k[x] : 0
                if x < count, total != 0 { w /= total }
                weights[out * kernelSize + x] = w < 0 ? Int32(-0.5 + w * one) : Int32(0.5 + w * one)
            }
            bounds.append((start, count))
        }
        return Coefficients(kernelSize: kernelSize, bounds: bounds, weights: weights)
    }

    /// clip8: the accumulator's integer part, saturated to 0...255.
    @inline(__always)
    static func clip8(_ value: Int) -> UInt8 {
        if value >= (1 << precisionBits) << 8 { return 255 }
        if value <= 0 { return 0 }
        return UInt8(truncatingIfNeeded: value >> precisionBits)
    }

    /// `Image.resize((width, height), Image.BICUBIC)` of an 8-bit image with no alpha channel
    /// (Pillow premultiplies alpha first; this does not).
    public static func resizeBicubic(_ image: PillowImage, width: Int, height: Int) -> PillowImage {
        precondition(width > 0 && height > 0, "empty output size")
        let needHorizontal = width != image.width
        let needVertical = height != image.height
        if !needHorizontal, !needVertical { return image }

        let horizontal = coefficients(inSize: image.width, outSize: width)
        var vertical = coefficients(inSize: image.height, outSize: height)
        // Source rows the vertical pass reads; the horizontal pass computes only those.
        let firstRow = vertical.bounds[0].start
        let lastRow = vertical.bounds[height - 1].start + vertical.bounds[height - 1].count

        var current = image
        if needHorizontal {
            for i in vertical.bounds.indices { vertical.bounds[i].start -= firstRow }
            current = resampleHorizontal(
                image, rows: firstRow ..< lastRow, width: width, coefficients: horizontal)
        }
        if needVertical {
            current = resampleVertical(current, height: height, coefficients: vertical)
        }
        return current
    }

    static func resampleHorizontal(
        _ image: PillowImage, rows: Range<Int>, width: Int, coefficients c: Coefficients
    ) -> PillowImage {
        let channels = image.channels
        var out = [UInt8](repeating: 0, count: rows.count * width * channels)
        let half = 1 << (precisionBits - 1)
        image.bytes.withUnsafeBufferPointer { src in
            c.weights.withUnsafeBufferPointer { weights in
                out.withUnsafeMutableBufferPointer { dst in
                    for (y, sourceRow) in rows.enumerated() {
                        let rowBase = sourceRow * image.width * channels
                        for x in 0 ..< width {
                            let (start, count) = c.bounds[x]
                            let k = x * c.kernelSize
                            for channel in 0 ..< channels {
                                var sum = half
                                for i in 0 ..< count {
                                    sum += Int(src[rowBase + (start + i) * channels + channel])
                                        * Int(weights[k + i])
                                }
                                dst[(y * width + x) * channels + channel] = clip8(sum)
                            }
                        }
                    }
                }
            }
        }
        return PillowImage(width: width, height: rows.count, channels: channels, bytes: out)
    }

    static func resampleVertical(_ image: PillowImage, height: Int, coefficients c: Coefficients)
        -> PillowImage
    {
        let channels = image.channels
        let rowLength = image.width * channels
        var out = [UInt8](repeating: 0, count: height * rowLength)
        let half = 1 << (precisionBits - 1)
        image.bytes.withUnsafeBufferPointer { src in
            c.weights.withUnsafeBufferPointer { weights in
                out.withUnsafeMutableBufferPointer { dst in
                    for y in 0 ..< height {
                        let (start, count) = c.bounds[y]
                        let k = y * c.kernelSize
                        for offset in 0 ..< rowLength {
                            var sum = half
                            for i in 0 ..< count {
                                sum += Int(src[(start + i) * rowLength + offset]) * Int(weights[k + i])
                            }
                            dst[y * rowLength + offset] = clip8(sum)
                        }
                    }
                }
            }
        }
        return PillowImage(width: image.width, height: height, channels: channels, bytes: out)
    }

    /// `Image.alpha_composite(Image.new("RGBA", size, background), rgba).convert("RGB")`: an RGBA
    /// image over an opaque colour, in Pillow's integer arithmetic.
    public static func compositeOverOpaque(
        _ image: PillowImage, background: (UInt8, UInt8, UInt8) = (255, 255, 255)
    ) -> PillowImage {
        precondition(image.channels == 4, "compositing needs RGBA")
        let bits: UInt32 = 7  // AlphaComposite.c's PRECISION_BITS
        @inline(__always) func shiftForDiv255(_ a: UInt32) -> UInt32 { ((a >> 8) + a) >> 8 }
        let dst = [UInt32(background.0), UInt32(background.1), UInt32(background.2)]
        var out = [UInt8](repeating: 0, count: image.width * image.height * 3)
        for p in 0 ..< image.width * image.height {
            let a = UInt32(image.bytes[p * 4 + 3])
            for c in 0 ..< 3 {
                if a == 0 {
                    out[p * 3 + c] = UInt8(dst[c])
                    continue
                }
                // The destination is opaque: dst.a = 255.
                let blend = 255 * (255 - a)
                let outa255 = a * 255 + blend
                let coef1 = a * 255 * 255 * (1 << bits) / outa255
                let coef2 = 255 * (1 << bits) - coef1
                let tmp = UInt32(image.bytes[p * 4 + c]) * coef1 + dst[c] * coef2
                out[p * 3 + c] = UInt8(truncatingIfNeeded: shiftForDiv255(tmp + (0x80 << bits)) >> bits)
            }
        }
        return PillowImage(width: image.width, height: image.height, channels: 3, bytes: out)
    }
}
