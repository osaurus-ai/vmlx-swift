// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import XCTest
@testable import vMLXFluxKit

final class TiledVAEDecodeTests: XCTestCase {
    func testTiledDecode2DMatchesSinglePassExactlyOnLinearUpsample() throws {
        try Device.withDefaultDevice(.cpu) {
            // 128x128 latent -> 1024x1024 output at scale=8, forced through tiling via env override.
            let prev = ProcessInfo.processInfo.environment["VMLX_TILED_VAE"]
            setenv("VMLX_TILED_VAE", "1", 1)
            defer {
                if let prev { setenv("VMLX_TILED_VAE", prev, 1) } else { unsetenv("VMLX_TILED_VAE") }
            }

            let lh = 80, lw = 80, scale = 4
            let gridY = MLXArray((0 ..< lh).map { Float($0) / Float(lh) }).reshaped([1, 1, lh, 1])
            let gridX = MLXArray((0 ..< lw).map { Float($0) / Float(lw) }).reshaped([1, 1, 1, lw])
            let latent = concatenated([
                broadcast(gridY, to: [1, 1, lh, lw]),
                broadcast(gridX, to: [1, 1, lh, lw]),
                broadcast((gridY + gridX) * 0.5, to: [1, 1, lh, lw]),
            ], axis: 1)

            func decode(_ tile: MLXArray) -> MLXArray {
                let b = tile.dim(0), c = tile.dim(1), h = tile.dim(2), w = tile.dim(3)
                let repY = repeated(tile.expandedDimensions(axis: 3), count: scale, axis: 3)
                    .reshaped([b, c, h * scale, w])
                return repeated(repY.expandedDimensions(axis: 4), count: scale, axis: 4)
                    .reshaped([b, c, h * scale, w * scale])
            }

            let reference = decode(latent)
            let tiled = TiledVAEDecode.decode2D(
                latent, spatialScale: scale, tileLatentSize: 32, overlapLatent: 8, decodeTile: decode)
            MLX.eval(reference, tiled)

            XCTAssertEqual(tiled.shape, reference.shape)
            let maxDiff = MLX.max(MLX.abs(tiled - reference)).item(Float.self)
            XCTAssertLessThan(maxDiff, 1e-4, "Tiled VAE blend introduced seam error: \(maxDiff)")
        }
    }
}
