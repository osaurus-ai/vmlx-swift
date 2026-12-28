// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

final class Q6MultiRowAndFlatVerifyTests: XCTestCase {

    private func relativeError(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
        let scale = abs(b.asType(.float32)).max().item(Float.self)
        return diff / max(scale, 1e-6)
    }

    private func makeQ6Layer(
        n: Int, k: Int, groupSize: Int, scaleDType: DType
    ) -> (layer: QuantizedLinear, dequantFP32: MLXArray) {
        let w = (MLXRandom.normal([n, k]) * 0.04).asType(.bfloat16)
        let (q, s0, b0) = MLX.quantized(w, groupSize: groupSize, bits: 6)
        let s = s0.asType(scaleDType)
        let b = b0!.asType(scaleDType)
        let layer = QuantizedLinear(
            weight: q, bias: nil, scales: s, biases: b,
            groupSize: groupSize, bits: 6, mode: .affine)
        let deq = MLX.dequantized(
            q, scales: s.asType(.float32), biases: b.asType(.float32),
            groupSize: groupSize, bits: 6, mode: .affine)
        return (layer, deq)
    }

    func testQ6MultiRowMatmulMatchesDequantizedReference() throws {
        try FocusedMLXTestSupport.withLock {
            guard Device.defaultDevice().deviceType == .gpu else {
                throw XCTSkip("requires Metal GPU")
            }
            MLXRandom.seed(4206)
            for groupSize in [64, 128] {
                for scaleDType: DType in [.float16, .bfloat16] {
                    for (n, k) in [(512, 512), (2048, 512), (1024, 2048)] {
                        let (layer, deq) = makeQ6Layer(
                            n: n, k: k, groupSize: groupSize, scaleDType: scaleDType)
                        for rows in [2, 3, 4] {
                            let x = MLXRandom.normal([1, rows, k]).asType(.bfloat16)
                            let actual = try XCTUnwrap(
                                PrefillQMMNAX.q6MultiRowMatmul(
                                    x, weight: layer.weight, scales: layer.scales,
                                    biases: layer.biases!, groupSize: groupSize),
                                "q6MultiRowMatmul returned nil for gs=\(groupSize) \(scaleDType) (\(n),\(k)) rows=\(rows)")
                            let ref = matmul(x.asType(.float32), deq.transposed()).asType(.bfloat16)
                            eval(actual, ref)
                            XCTAssertEqual(actual.shape, [1, rows, n])
                            XCTAssertEqual(actual.dtype, .bfloat16)
                            let err = relativeError(actual, ref)
                            XCTAssertLessThan(
                                err, 0.015,
                                "q6MultiRowMatmul mismatch gs=\(groupSize) \(scaleDType) (\(n),\(k)) rows=\(rows): relErr=\(err)")
                        }
                    }
                }
            }
        }
    }

    func testQ6MultiRowDualMatchesDequantizedReference() throws {
        try FocusedMLXTestSupport.withLock {
            guard Device.defaultDevice().deviceType == .gpu else {
                throw XCTSkip("requires Metal GPU")
            }
            MLXRandom.seed(4207)
            let k = 2048
            let (first, deq0) = makeQ6Layer(n: 1536, k: k, groupSize: 64, scaleDType: .float16)
            let (second, deq1) = makeQ6Layer(n: 512, k: k, groupSize: 64, scaleDType: .float16)
            for rows in [2, 3, 4] {
                let x = MLXRandom.normal([1, rows, k]).asType(.bfloat16)
                let (y0, y1) = try XCTUnwrap(
                    PrefillQMMNAX.q6MultiRowDual(x, first: first, second: second),
                    "q6MultiRowDual returned nil for rows=\(rows)")
                let ref0 = matmul(x.asType(.float32), deq0.transposed()).asType(.bfloat16)
                let ref1 = matmul(x.asType(.float32), deq1.transposed()).asType(.bfloat16)
                eval(y0, y1, ref0, ref1)
                XCTAssertEqual(y0.shape, [1, rows, 1536])
                XCTAssertEqual(y1.shape, [1, rows, 512])
                XCTAssertLessThan(relativeError(y0, ref0), 0.015)
                XCTAssertLessThan(relativeError(y1, ref1), 0.015)
            }
        }
    }

    func testQ6MultiRowGateUpSwiGLUMatchesDequantizedReference() throws {
        try FocusedMLXTestSupport.withLock {
            guard Device.defaultDevice().deviceType == .gpu else {
                throw XCTSkip("requires Metal GPU")
            }
            MLXRandom.seed(4208)
            let k = 2048
            let n = 512
            let (gate, deqG) = makeQ6Layer(n: n, k: k, groupSize: 64, scaleDType: .float16)
            let (up, deqU) = makeQ6Layer(n: n, k: k, groupSize: 64, scaleDType: .float16)
            for rows in [2, 3, 4, 8] {
                let x = MLXRandom.normal([1, rows, k]).asType(.bfloat16)
                let actual = try XCTUnwrap(
                    PrefillQMMNAX.q6MultiRowGateUpSwiGLU(x, gate: gate, up: up),
                    "q6MultiRowGateUpSwiGLU returned nil for rows=\(rows)")
                let gRef = matmul(x.asType(.float32), deqG.transposed())
                let uRef = matmul(x.asType(.float32), deqU.transposed())
                let ref = (silu(gRef) * uRef).asType(.bfloat16)
                eval(actual, ref)
                XCTAssertEqual(actual.shape, [1, rows, n])
                XCTAssertEqual(actual.dtype, .bfloat16)
                XCTAssertLessThan(relativeError(actual, ref), 0.015)
            }
        }
    }

    func testQ6MultiRowRespectsRowExactVerificationScope() throws {
        try FocusedMLXTestSupport.withLock {
            guard Device.defaultDevice().deviceType == .gpu else {
                throw XCTSkip("requires Metal GPU")
            }
            let (layer, _) = makeQ6Layer(n: 512, k: 512, groupSize: 64, scaleDType: .float16)
            let x = MLXRandom.normal([1, 4, 512]).asType(.bfloat16)
            func project() -> MLXArray? {
                PrefillQMMNAX.q6MultiRowMatmul(
                    x, weight: layer.weight, scales: layer.scales,
                    biases: layer.biases!, groupSize: 64)
            }
            // Control: the kernel takes this input, so the nil below comes from the scope.
            XCTAssertNotNil(project())
            // The scope is opened with the token shape [1, rows], as the models do.
            let inside = FlashVerificationScope.withVerification(inputShape: [1, 4], operation: project)
            XCTAssertNil(inside, "q6MultiRowMatmul must stand down under row-exact FlashVerificationScope")
        }
    }
}
