import Testing

@testable import MLXVLM

/// The expected sizes come from `smart_resize` in transformers main (2026-12-29): `qwen2_vl/image_processing_qwen2_vl.py`
/// for images and `qwen3_vl/video_processing_qwen3_vl.py` for video.
@Suite("Qwen-VL sizes are rounded as in the reference")
struct QwenVLSizeRoundingTests {
    @Test(
        "A side halfway between two multiples of the factor goes to the even one",
        arguments: [
            // Qwen3-VL: patch 16 x merge 2. 720 / 32 = 22.5 becomes 22, not 23.
            (32, (720, 1280), (704, 1280)), (32, (1280, 720), (1280, 704)), (32, (336, 336), (320, 320)),
            (32, (1050, 1680), (1056, 1664)), (32, (3024, 4032), (3008, 4032)), (32, (1964, 3024), (1952, 3008)),
            // Qwen2-VL: patch 14 x merge 2.
            (28, (70, 980), (56, 980)),
            // Not halfway.
            (32, (480, 640), (480, 640)), (32, (1080, 1920), (1088, 1920)), (28, (1080, 1920), (1092, 1932)),
        ])
    func halves(factor: Int, side: (Int, Int), expected: (Int, Int)) throws {
        let size = try QwenVL.targetSize(
            height: side.0, width: side.1, factor: factor, minPixels: 3136, maxPixels: 16_777_216)
        #expect(size == expected)
    }

    @Test("A thin image over the pixel limit keeps one block instead of being refused")
    func thinImageOverTheLimit() throws {
        let wide = try QwenVL.targetSize(height: 40, width: 7900, factor: 32, minPixels: 1024, maxPixels: 131_072)
        #expect(wide == (32, 5056))
        let tall = try QwenVL.targetSize(height: 7900, width: 40, factor: 32, minPixels: 1024, maxPixels: 131_072)
        #expect(tall == (5056, 32))
    }

    // Qwen3VLProcessor exists only where CoreImage and AVFoundation do, so not on Linux.
    #if canImport(CoreImage) && canImport(AVFoundation)
        @Test("Video frames are rounded the same way", arguments: [((720, 1280), (704, 1280)), ((336, 400), (320, 384))])
        func videoHalves(side: (Int, Int), expected: (Int, Int)) throws {
            let size = try Qwen3VLProcessor.videoTargetSize(
                frameCount: 4, height: side.0, width: side.1, temporalFactor: 2, factor: 32,
                minPixels: 4096, maxPixels: 25_165_824)
            #expect(size == expected)
        }

        @Test("The pixel limit of a video counts the frame that fills the last pair", arguments: [9, 10])
        func oddFrameCount(frames: Int) throws {
            let size = try Qwen3VLProcessor.videoTargetSize(
                frameCount: frames, height: 1080, width: 1920, temporalFactor: 2, factor: 32,
                minPixels: 4096, maxPixels: 2_000_000)
            #expect(size == (320, 576))
        }
    #endif
}
