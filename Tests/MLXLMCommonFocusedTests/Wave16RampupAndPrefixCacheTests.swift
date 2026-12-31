// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

final class Wave16RampupAndPrefixCacheTests: XCTestCase {

    func testSnappedSpeculativeWidthNeverProducesOffLadderRung() {
        let naxChooser = DFlash2WidthChooser(
            widths: [1, 4, 8, 12, 16], costs: DFlash2WidthCostTable())
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 2), 4)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 3), 4)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 4), 4)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 5), 8)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 7), 8)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 8), 8)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 9), 12)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 11), 12)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 13), 16)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 16), 16)
        XCTAssertEqual(naxChooser.snappedSpeculativeWidth(for: 24), 16)

        let m3Chooser = DFlash2WidthChooser(
            widths: [1, 4, 8, 12], costs: DFlash2WidthCostTable())
        XCTAssertEqual(m3Chooser.snappedSpeculativeWidth(for: 2), 4)
        XCTAssertEqual(m3Chooser.snappedSpeculativeWidth(for: 6), 8)
        XCTAssertEqual(m3Chooser.snappedSpeculativeWidth(for: 10), 12)
        XCTAssertEqual(m3Chooser.snappedSpeculativeWidth(for: 16), 12)
    }

    func testDFlash2WarmupIsPrewarmedTracksSeededState() {
        final class DummyTarget {}
        let target = DummyTarget()
        XCTAssertFalse(DFlash2Warmup.isPrewarmed(model: target))
        let tracksClock = ProcessInfo.processInfo.environment["VMLX_DFLASH2_TRACKS_CLOCK"] != "0"
        let table = DFlash2WidthCostTable.shared(
            for: target, widths: [1, 4, 8, 12, 16], tracksClock: tracksClock)
        table.seedPrewarmed(arSeconds: 0.01, widthSeconds: [4: 0.013, 8: 0.016])
        XCTAssertTrue(DFlash2Warmup.isPrewarmed(model: target))
    }

    func testProposalHeadCacheProjectSubsetMatchesFullProjection() {
        guard HostPhysicalMemory.bytes >= 32 * 1024 * 1024 * 1024 else { return }

        final class MockHeadTarget: Module {
            @ModuleInfo(key: "lm_head") var lmHead: QuantizedLinear
            override init() {
                // Vocab >= 100,000, groupSize 64, 8-bit affine to trigger DFlash2ProposalHeadCache.
                let w = MLXRandom.normal([100_096, 64]).asType(.bfloat16)
                self._lmHead.wrappedValue = QuantizedLinear(
                    weight: w, bias: nil, groupSize: 64, bits: 8, mode: .affine)
                super.init()
            }
        }

        let target = MockHeadTarget()
        let x = MLXRandom.normal([1, 4, 64]).asType(.bfloat16)
        guard let full = DFlash2ProposalHeadCache.project(hidden: x, target: target),
            let subset = DFlash2ProposalHeadCache.projectSubset(
                hidden: x, target: target, prefixCount: 64_000, suffixStart: 99_968)
        else {
            XCTFail("Expected DFlash2ProposalHeadCache full and subset projections to succeed")
            return
        }
        let expected = concatenated(
            [full[0..., 0..., 0 ..< 64_000], full[0..., 0..., 99_968 ..< 100_096]],
            axis: -1)
        MLX.eval(subset, expected)
        XCTAssertEqual(subset.shape, expected.shape)
        let maxDiff = MLX.max(abs(subset.asType(.float32) - expected.asType(.float32))).item(Float.self)
        // The two paths may use different kernels, so they may round differently: allow one bfloat16 step
        // (2^-7) at the largest logit. A wrong row differs by about as much as the logits themselves.
        let peak = MLX.max(abs(expected.asType(.float32))).item(Float.self)
        XCTAssertLessThanOrEqual(
            maxDiff, peak / 128, "Subset projection diverged from full proposal head: maxDiff=\(maxDiff), peak=\(peak)")
    }
}
