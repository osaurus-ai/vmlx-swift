import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

/// `RowExactDenseGEMV`: a multi-row `x @ wᵀ` over a dense weight whose every row equals, bit for bit, MLX's own
/// one-row call (`gemv`), which is what a native-MTP verify row must reproduce. MLX runs two or more rows through
/// other kernels (`gemv_wide`, gemm) with another reduction order. On the GPU, at the shapes of Granite Docling v2
/// 500M's text model: its projections (gemv's `bm 4` tile) and its tied-embedding logits (`bm 8`).
@Suite("Row-exact multi-row dense gemv", .serialized)
struct RowExactDenseGEMVTests {
    /// MLX's one-row call per row (what a decode step runs), concatenated.
    static func oneRow(_ x: MLXArray, _ w: MLXArray) -> MLXArray {
        concatenated((0 ..< x.dim(0)).map { matmul(x[$0 ..< ($0 + 1)], w.T) }, axis: 0)
    }

    static func operands(k: Int, n: Int, rows: Int, dtype: DType, seed: UInt64) -> (MLXArray, MLXArray) {
        let w = (MLXRandom.normal([n, k], key: MLXRandom.key(seed)) * 0.05).asType(dtype)
        let x = (MLXRandom.normal([rows, k], key: MLXRandom.key(seed + 1)) * 0.5).asType(dtype)
        eval(w, x)
        return (x, w)
    }

    /// (K, N): q / o (1024 x 1024), k / v (256 x 1024), gate / up (2048 x 1024), down (1024 x 2048), logits
    /// (133800 x 1024); and N = 1030, not a multiple of 4, where the last tile is moved back to end at row N.
    @Test("Every row equals MLX's one-row gemv bit for bit, for 2 to 8 rows",
          arguments: [(1024, 1024), (1024, 256), (1024, 2048), (2048, 1024), (1024, 133_800), (1024, 1030)])
    func rowsAreOneRowCalls(k: Int, n: Int) {
        for dtype in [DType.bfloat16, .float16] {
            for rows in 2 ... 8 {
                let (x, w) = Self.operands(k: k, n: n, rows: rows, dtype: dtype, seed: UInt64(k + n + rows))
                #expect(RowExactDenseGEMV.supports(rows: rows, k: k, n: n, dtype: dtype))
                let got = RowExactDenseGEMV.launchUnchecked(x, weight: w)
                let want = Self.oneRow(x, w)
                eval(got, want)
                #expect(got.shape == [rows, n])
                let equal = all(got.asType(.float32) .== want.asType(.float32)).item(Bool.self)
                let worst = abs(got.asType(.float32) - want.asType(.float32)).max().item(Float.self)
                #expect(equal, "\(dtype) K \(k) N \(n), \(rows) rows: differs by up to \(worst)")
            }
        }
    }

    @Test("project admits a shape only when it matches the caller's reference, and remembers the verdict")
    func admission() {
        let (x, w) = Self.operands(k: 1024, n: 512, rows: 3, dtype: .bfloat16, seed: 11)
        // A reference the kernel cannot match: refused, and refused again without a new probe.
        #expect(RowExactDenseGEMV.project(x, weight: w, reference: { Self.oneRow($0, w) + 1 }) == nil)
        #expect(RowExactDenseGEMV.verdict(dtype: .bfloat16, k: 1024, n: 512, rows: 3) == false)
        var probes = 0
        #expect(RowExactDenseGEMV.project(x, weight: w, reference: { probes += 1; return Self.oneRow($0, w) }) == nil)
        #expect(probes == 0, "a refused shape is not probed again")
        // The true reference at another shape: admitted, and the result equals the one-row calls.
        let (x4, w4) = Self.operands(k: 1024, n: 512, rows: 4, dtype: .bfloat16, seed: 12)
        let y = RowExactDenseGEMV.project(x4, weight: w4, reference: { Self.oneRow($0, w4) })
        #expect(RowExactDenseGEMV.verdict(dtype: .bfloat16, k: 1024, n: 512, rows: 4) == true)
        if let y {
            #expect(all(y.asType(.float32) .== Self.oneRow(x4, w4).asType(.float32)).item(Bool.self))
        } else {
            Issue.record("the true reference was not admitted")
        }
    }

    @Test("Shapes gemv does not run as one tile column are left to the caller")
    func unsupported() {
        #expect(!RowExactDenseGEMV.supports(rows: 1, k: 1024, n: 1024, dtype: .bfloat16), "one row is gemv itself")
        #expect(!RowExactDenseGEMV.supports(rows: 9, k: 1024, n: 1024, dtype: .bfloat16))
        #expect(!RowExactDenseGEMV.supports(rows: 4, k: 64, n: 1024, dtype: .bfloat16), "K <= 64: another tile")
        #expect(!RowExactDenseGEMV.supports(rows: 4, k: 16384, n: 1024, dtype: .bfloat16), "K >= 16 N: bn 8")
        #expect(!RowExactDenseGEMV.supports(rows: 4, k: 1000, n: 1024, dtype: .bfloat16), "K not a multiple of 128")
        #expect(!RowExactDenseGEMV.supports(rows: 4, k: 1024, n: 2, dtype: .bfloat16), "N < 4: tm 1")
        #expect(!RowExactDenseGEMV.supports(rows: 4, k: 1024, n: 1024, dtype: .float32))
        Device.withDefaultDevice(.cpu) {
            #expect(!RowExactDenseGEMV.supports(rows: 4, k: 1024, n: 1024, dtype: .bfloat16),
                    "a custom Metal kernel runs only on the GPU")
        }
    }
}
