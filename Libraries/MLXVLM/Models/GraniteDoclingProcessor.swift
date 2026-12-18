// The Granite Docling v2 processor: page tiling and prompt expansion.
//
// Port of mlx-vlm 0.8.2 `processing_granite_docling.py` (GraniteDoclingImageProcessor on the PIL
// backend, GraniteDoclingProcessor). Resizing is Pillow's bicubic, reproduced byte for byte by
// `PillowResample`, so this processor needs no Apple framework and also runs on Linux. There,
// pass each page as `UserInput.Image.array` (height, width, channels) uint8; on Apple platforms
// URLs and CIImages are decoded too.

import Foundation
import MLX
import MLXLMCommon

#if canImport(CoreGraphics) && canImport(ImageIO)
    import CoreGraphics
    import ImageIO
#endif
#if canImport(CoreImage)
    import CoreImage
#endif

// MARK: - Configuration

public struct GraniteDoclingProcessorConfiguration: Codable, Sendable {
    public struct Size: Codable, Sendable {
        public var height: Int
        public var width: Int
    }

    /// Tile size.
    public var size: Size
    public var cropToPatches: Bool
    public var minPatches: Int
    public var maxPatches: Int
    /// Tile limit of the dense-page grid (0: no dense grid).
    public var denseMaxPatches: Int
    public var denseMaxScale: Double
    public var denseMinAspect: Double
    public var denseMaxAspect: Double
    /// Default connector path for prompts this processor builds; `UserInput.additionalContext`
    /// can override it per request with `"fine_route": Bool`.
    public var fineRoute: Bool
    public var imageMean: [Double]
    public var imageStd: [Double]
    public var rescaleFactor: Double
    /// PIL resampling filter; only 3 (BICUBIC), the checkpoints' setting, is implemented.
    public var resample: Int
    /// Image tokens per coarse tile.
    public var imageSeqLen: Int

    enum CodingKeys: String, CodingKey {
        case size
        case cropToPatches = "crop_to_patches"
        case minPatches = "min_patches"
        case maxPatches = "max_patches"
        case denseMaxPatches = "dense_max_patches"
        case denseMaxScale = "dense_max_scale"
        case denseMinAspect = "dense_min_aspect"
        case denseMaxAspect = "dense_max_aspect"
        case fineRoute = "fine_route"
        case imageMean = "image_mean"
        case imageStd = "image_std"
        case rescaleFactor = "rescale_factor"
        case resample
        case imageSeqLen = "image_seq_len"
        case imageProcessor = "image_processor"
    }

    public init(from decoder: Decoder) throws {
        let root = try decoder.container(keyedBy: CodingKeys.self)
        // processor_config.json nests the image settings under "image_processor".
        let c = root.contains(.imageProcessor)
            ? try root.nestedContainer(keyedBy: CodingKeys.self, forKey: .imageProcessor) : root
        size = try c.decodeIfPresent(Size.self, forKey: .size) ?? Size(height: 512, width: 512)
        cropToPatches = try c.decodeIfPresent(Bool.self, forKey: .cropToPatches) ?? true
        minPatches = try c.decodeIfPresent(Int.self, forKey: .minPatches) ?? 1
        maxPatches = try c.decodeIfPresent(Int.self, forKey: .maxPatches) ?? 32
        denseMaxPatches = try c.decodeIfPresent(Int.self, forKey: .denseMaxPatches) ?? 0
        denseMaxScale = try c.decodeIfPresent(Double.self, forKey: .denseMaxScale) ?? 0
        denseMinAspect = try c.decodeIfPresent(Double.self, forKey: .denseMinAspect) ?? 0
        denseMaxAspect = try c.decodeIfPresent(Double.self, forKey: .denseMaxAspect) ?? 0
        fineRoute = try c.decodeIfPresent(Bool.self, forKey: .fineRoute) ?? false
        imageMean =
            try c.decodeIfPresent([Double].self, forKey: .imageMean)
            ?? [0.48145466, 0.4578275, 0.40821073]
        imageStd =
            try c.decodeIfPresent([Double].self, forKey: .imageStd)
            ?? [0.26862954, 0.26130258, 0.27577711]
        rescaleFactor = try c.decodeIfPresent(Double.self, forKey: .rescaleFactor) ?? 1 / 255
        resample = try c.decodeIfPresent(Int.self, forKey: .resample) ?? 3
        imageSeqLen =
            try root.decodeIfPresent(Int.self, forKey: .imageSeqLen)
            ?? c.decodeIfPresent(Int.self, forKey: .imageSeqLen) ?? 64
        guard resample == 3 else {
            throw DecodingError.dataCorruptedError(
                forKey: .resample, in: c,
                debugDescription: "only BICUBIC (3) resampling is implemented, got \(resample)")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var root = encoder.container(keyedBy: CodingKeys.self)
        try root.encode(imageSeqLen, forKey: .imageSeqLen)
        var c = root.nestedContainer(keyedBy: CodingKeys.self, forKey: .imageProcessor)
        try c.encode(size, forKey: .size)
        try c.encode(cropToPatches, forKey: .cropToPatches)
        try c.encode(minPatches, forKey: .minPatches)
        try c.encode(maxPatches, forKey: .maxPatches)
        try c.encode(denseMaxPatches, forKey: .denseMaxPatches)
        try c.encode(denseMaxScale, forKey: .denseMaxScale)
        try c.encode(denseMinAspect, forKey: .denseMinAspect)
        try c.encode(denseMaxAspect, forKey: .denseMaxAspect)
        try c.encode(fineRoute, forKey: .fineRoute)
        try c.encode(imageMean, forKey: .imageMean)
        try c.encode(imageStd, forKey: .imageStd)
        try c.encode(rescaleFactor, forKey: .rescaleFactor)
        try c.encode(resample, forKey: .resample)
    }
}

// MARK: - Image processor

/// Tiling and normalisation of Granite Docling pages, usable without a tokenizer (for callers
/// that build their own `LMInput`).
public struct GraniteDoclingImageProcessor: Sendable {
    public let config: GraniteDoclingProcessorConfiguration

    public init(_ config: GraniteDoclingProcessorConfiguration) {
        self.config = config
    }

    /// Candidate grids for the tile limits, smallest first; the checkpoints have row and column
    /// markers for positions 1 through 16.
    static func grids(minimum: Int, maximum: Int) -> [(rows: Int, cols: Int)] {
        let sides = 1 ... max(1, min(16, maximum))
        var grids = [(rows: Int, cols: Int)]()
        for cols in sides {
            for rows in sides where (minimum ... max(minimum, maximum)).contains(rows * cols) {
                grids.append((rows, cols))
            }
        }
        // A stable sort, as Python's sorted.
        return grids.enumerated().sorted {
            ($0.element.rows * $0.element.cols, $0.offset) < ($1.element.rows * $1.element.cols, $1.offset)
        }.map(\.element)
    }

    func closestGrid(height: Int, width: Int, minimum: Int, maximum: Int) -> (rows: Int, cols: Int) {
        var best = (rows: 1, cols: 1)
        var distance = Double.infinity
        let tileArea = config.size.height * config.size.width
        let aspect = Double(width) / Double(height)
        for grid in Self.grids(minimum: minimum, maximum: maximum) {
            let delta = abs(aspect - Double(grid.cols) / Double(grid.rows))
            if delta < distance
                || (delta == distance && 2 * width * height > grid.rows * grid.cols * tileArea)
            {
                best = grid
                distance = delta
            }
        }
        return best
    }

    /// Rows and columns of tiles for a page of this size.
    public func tileGrid(height: Int, width: Int) -> (rows: Int, cols: Int) {
        guard config.cropToPatches, config.maxPatches > 1 else { return (1, 1) }
        let grid = closestGrid(
            height: height, width: width, minimum: config.minPatches, maximum: config.maxPatches)
        let scale = config.denseMaxScale
        let lower = config.denseMinAspect
        let upper = config.denseMaxAspect
        let aspect = Double(width) / Double(height)
        if config.denseMaxPatches != 0,
            scale > 0 || lower > 0,
            lower <= 0 || aspect > lower,
            upper <= 0 || aspect <= upper,
            scale <= 0 || Double(grid.cols * config.size.width) / Double(width) < scale
        {
            return closestGrid(
                height: height, width: width, minimum: config.minPatches,
                maximum: config.denseMaxPatches)
        }
        return grid
    }

    /// Tiles of a page: the grid, plus the whole page as a global tile when there is more than one.
    public static func tileCount(rows: Int, cols: Int) -> Int {
        rows * cols + (rows * cols > 1 ? 1 : 0)
    }

    /// The tiles of one RGB page, in prompt order, as 8-bit images.
    public func tiles(of page: PillowImage) -> [PillowImage] {
        precondition(page.channels == 3, "pages are RGB")
        let (rows, cols) = tileGrid(height: page.height, width: page.width)
        let (h, w) = (config.size.height, config.size.width)
        let canvas = PillowResample.resizeBicubic(page, width: cols * w, height: rows * h)
        var tiles = [PillowImage]()
        for row in 0 ..< rows {
            for col in 0 ..< cols {
                var bytes = [UInt8]()
                bytes.reserveCapacity(h * w * 3)
                for y in row * h ..< (row + 1) * h {
                    let start = (y * canvas.width + col * w) * 3
                    bytes.append(contentsOf: canvas.bytes[start ..< start + w * 3])
                }
                tiles.append(PillowImage(width: w, height: h, channels: 3, bytes: bytes))
            }
        }
        if rows * cols > 1 {
            tiles.append(PillowResample.resizeBicubic(page, width: w, height: h))
        }
        return tiles
    }

    /// Rescaled and normalised tiles of every page, (tiles, height, width, 3) float32, and the
    /// grid of each page.
    public func pixelValues(pages: [PillowImage]) -> (pixels: MLXArray, grids: [THW]) {
        // The reference rescales in float64 and rounds to float32, then normalises in float32;
        // a table of all 256 values per channel does the same arithmetic once.
        var table = [Float](repeating: 0, count: 3 * 256)
        for channel in 0 ..< 3 {
            let mean = Float(config.imageMean[channel])
            let std = Float(config.imageStd[channel])
            for value in 0 ..< 256 {
                table[channel * 256 + value] =
                    (Float(Double(value) * config.rescaleFactor) - mean) / std
            }
        }
        var values = [Float]()
        var grids = [THW]()
        var count = 0
        for page in pages {
            let (rows, cols) = tileGrid(height: page.height, width: page.width)
            grids.append(THW(1, rows, cols))
            for tile in tiles(of: page) {
                values.reserveCapacity(values.count + tile.bytes.count)
                for (i, byte) in tile.bytes.enumerated() {
                    values.append(table[(i % 3) * 256 + Int(byte)])
                }
                count += 1
            }
        }
        let pixels = MLXArray(values, [count, config.size.height, config.size.width, 3])
        return (pixels, grids)
    }

    /// The prompt text of one page: a marker and image tokens per tile, a newline per row, and
    /// the global tile.
    public func pagePrompt(rows: Int, cols: Int, fine: Bool) -> String {
        let marker = GraniteDoclingProcessor.fakeImageToken
        let tokens = String(
            repeating: GraniteDoclingProcessor.imageToken,
            count: config.imageSeqLen * (fine ? 4 : 1))
        var prompt = ""
        for row in 0 ..< rows {
            for col in 0 ..< cols {
                prompt += "\(marker)<row_\(row + 1)_col_\(col + 1)>\(tokens)"
            }
            prompt += "\n"
        }
        if rows * cols > 1 {
            prompt += "\n\(marker)\(GraniteDoclingProcessor.globalImageTag)\(tokens)\(marker)"
        }
        return prompt
    }

    // MARK: Pages from UserInput images

    /// An RGB page from a `UserInput` image: transparent pixels are composited onto white, as the
    /// reference does with PIL, and grey pages are expanded to RGB.
    public static func page(from image: UserInput.Image) throws -> PillowImage {
        switch image {
        case .array(let array):
            return try page(from: array)
        case .url(let url):
            #if canImport(CoreGraphics) && canImport(ImageIO)
                guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
                    let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil)
                else { throw GraniteDoclingError.invalidImage("cannot decode \(url.path)") }
                return try page(from: cgImage)
            #else
                throw GraniteDoclingError.invalidImage(
                    "no image decoder on this platform; pass the page as .array (height, width, channels) uint8")
            #endif
        #if canImport(CoreImage)
            case .ciImage(let ciImage):
                let context = CIContext(options: [.workingColorSpace: NSNull()])
                guard let cgImage = context.createCGImage(ciImage, from: ciImage.extent)
                else { throw GraniteDoclingError.invalidImage("cannot render the CIImage") }
                return try page(from: cgImage)
        #endif
        }
    }

    /// From (height, width, channels) pixels, 1, 3 or 4 channels: uint8, or floats in 0...1.
    static func page(from array: MLXArray) throws -> PillowImage {
        guard array.ndim == 3, [1, 3, 4].contains(array.dim(2)) else {
            throw GraniteDoclingError.invalidImage(
                "expected (height, width, 1, 3 or 4 channels) pixels, got \(array.shape)")
        }
        var bytes = array
        if array.dtype != .uint8 {
            bytes = clip(round(array.asType(.float32) * 255), min: 0, max: 255).asType(.uint8)
        }
        let image = PillowImage(
            width: array.dim(1), height: array.dim(0), channels: array.dim(2),
            bytes: bytes.asArray(UInt8.self))
        return rgb(image)
    }

    static func rgb(_ image: PillowImage) -> PillowImage {
        switch image.channels {
        case 4:
            return PillowResample.compositeOverOpaque(image)
        case 1:
            return PillowImage(
                width: image.width, height: image.height, channels: 3,
                bytes: image.bytes.flatMap { [$0, $0, $0] })
        default:
            return image
        }
    }

    #if canImport(CoreGraphics)
        /// The stored bytes of an 8-bit RGB or grey image, without colour management (as PIL reads
        /// them); other images are drawn into sRGB.
        static func page(from image: CGImage) throws -> PillowImage {
            if let raw = rawBytes(image) { return rgb(raw) }
            let (width, height) = (image.width, image.height)
            var bytes = [UInt8](repeating: 0, count: width * height * 4)
            let drawn = bytes.withUnsafeMutableBytes { buffer -> Bool in
                guard let space = CGColorSpace(name: CGColorSpace.sRGB),
                    let context = CGContext(
                        data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
                        bytesPerRow: width * 4, space: space,
                        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
                else { return false }
                context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
                return true
            }
            guard drawn else { throw GraniteDoclingError.invalidImage("cannot draw the image") }
            for p in 0 ..< width * height {
                let a = Int(bytes[p * 4 + 3])
                guard a != 0, a != 255 else { continue }
                for c in 0 ..< 3 {
                    bytes[p * 4 + c] = UInt8(min(255, (Int(bytes[p * 4 + c]) * 255 + a / 2) / a))
                }
            }
            return rgb(PillowImage(width: width, height: height, channels: 4, bytes: bytes))
        }

        static func rawBytes(_ image: CGImage) -> PillowImage? {
            guard image.bitsPerComponent == 8,
                !image.bitmapInfo.contains(.floatComponents),
                let model = image.colorSpace?.model, model == .rgb || model == .monochrome,
                let data = image.dataProvider?.data as Data?
            else { return nil }
            let colorChannels = model == .rgb ? 3 : 1
            let pixelBytes = image.bitsPerPixel / 8
            let alpha = image.alphaInfo
            let hasAlpha = [.first, .last, .premultipliedFirst, .premultipliedLast].contains(alpha)
            let alphaFirst = [.first, .premultipliedFirst, .noneSkipFirst].contains(alpha)
            let premultiplied = alpha == .premultipliedFirst || alpha == .premultipliedLast
            let little = image.byteOrderInfo == .order32Little || image.byteOrderInfo == .order16Little
            let skip = alpha == .noneSkipFirst || alpha == .noneSkipLast
            guard pixelBytes == colorChannels + (hasAlpha || skip ? 1 : 0) else { return nil }
            let (width, height) = (image.width, image.height)
            let channels = hasAlpha ? colorChannels + 1 : colorChannels
            var out = [UInt8](repeating: 0, count: width * height * channels)
            data.withUnsafeBytes { (src: UnsafeRawBufferPointer) in
                for y in 0 ..< height {
                    for x in 0 ..< width {
                        let base = y * image.bytesPerRow + x * pixelBytes
                        var pixel = (0 ..< pixelBytes).map { src[base + $0] }
                        if little { pixel.reverse() }
                        let a: UInt8 = hasAlpha ? (alphaFirst ? pixel[0] : pixel[pixelBytes - 1]) : 255
                        let color = alphaFirst && (hasAlpha || skip) ? Array(pixel[1...]) : pixel
                        let o = (y * width + x) * channels
                        for c in 0 ..< colorChannels {
                            var v = color[c]
                            if premultiplied, a != 0, a != 255 {
                                v = UInt8(min(255, (Int(v) * 255 + Int(a) / 2) / Int(a)))
                            }
                            out[o + c] = v
                        }
                        if hasAlpha { out[o + colorChannels] = a }
                    }
                }
            }
            let image = PillowImage(width: width, height: height, channels: channels, bytes: out)
            if channels == 2 {  // grey + alpha: composite as RGBA
                let rgba = (0 ..< width * height).flatMap { p -> [UInt8] in
                    [out[p * 2], out[p * 2], out[p * 2], out[p * 2 + 1]]
                }
                return PillowImage(width: width, height: height, channels: 4, bytes: rgba)
            }
            return image
        }
    #endif
}

// MARK: - Processor

/// Messages with the images first, then the text: the order the checkpoints were trained with.
public struct GraniteDoclingMessageGenerator: MessageGenerator {
    public init() {}

    public func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var dict = defaultMessageDict(for: message)
        dict["content"] =
            message.images.map { _ in ["type": "image"] }
            + [["type": "text", "text": message.content]]
        return dict
    }
}

public struct GraniteDoclingProcessor: UserInputProcessor {
    public static let imageToken = "<image>"
    public static let fakeImageToken = "<fake_token_around_image>"
    public static let globalImageTag = "<global-img>"

    public let config: GraniteDoclingProcessorConfiguration
    public let imageProcessor: GraniteDoclingImageProcessor
    private let tokenizer: any Tokenizer

    public init(_ config: GraniteDoclingProcessorConfiguration, tokenizer: any Tokenizer) {
        self.config = config
        self.imageProcessor = GraniteDoclingImageProcessor(config)
        self.tokenizer = tokenizer
    }

    public func prepare(input: UserInput) async throws -> LMInput {
        guard input.videos.isEmpty else {
            throw GraniteDoclingError.unsupported("video input")
        }
        let messages = GraniteDoclingMessageGenerator().generate(from: input)
        let templateTokens = try tokenizer.applyChatTemplate(
            messages: messages, tools: input.tools, additionalContext: input.additionalContext)
        if input.images.isEmpty {
            let tokens = MLXArray(templateTokens).expandedDimensions(axis: 0)
            return LMInput(
                text: .init(tokens: tokens, mask: ones(like: tokens)),
                cacheScopeSalt: cacheScopeSalt(from: input.additionalContext))
        }
        let fine = (input.additionalContext?["fine_route"] as? Bool) ?? config.fineRoute
        let pages = try input.images.map(GraniteDoclingImageProcessor.page(from:))
        let (pixels, grids) = imageProcessor.pixelValues(pages: pages)

        // The template renders one image token per page; each becomes the page's expansion.
        let text = tokenizer.decode(tokenIds: templateTokens, skipSpecialTokens: false)
        let parts = text.components(separatedBy: Self.imageToken)
        guard parts.count - 1 == pages.count else {
            throw GraniteDoclingError.invalidPrompt(
                "\(parts.count - 1) image placeholders for \(pages.count) pages")
        }
        var prompt = parts[0]
        for (grid, part) in zip(grids, parts.dropFirst()) {
            prompt += imageProcessor.pagePrompt(rows: grid.h, cols: grid.w, fine: fine) + part
        }
        let tokens = MLXArray(tokenizer.encode(text: prompt)).expandedDimensions(axis: 0)
        return LMInput(
            text: .init(tokens: tokens, mask: ones(like: tokens)),
            image: .init(pixels: pixels, frames: grids),
            mediaTokenIds: MediaTokenIds.resolve(
                tokenizer: tokenizer, tokens: [Self.imageToken, Self.fakeImageToken]),
            cacheScopeSalt: cacheScopeSalt(from: input.additionalContext))
    }
}
