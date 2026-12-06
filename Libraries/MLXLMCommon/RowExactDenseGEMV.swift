import Foundation
import MLX

/// Multi-row dense `x @ wᵀ` that is bitwise equal, row by row, to MLX's one-row `gemv`.
///
/// Native-MTP verification needs every verify row to reproduce its decode step bit for bit. For two or more rows
/// MLX runs `gemv_wide` (its own K split) or a gemm, another reduction order, so the row-exact callers ran the
/// one-row call once per row. That is exact, but each row streams the whole weight matrix again: a 4-row verify
/// of a dense bfloat16 model reads its weights four times, and costs more than the drafts it accepts.
///
/// This kernel keeps MLX's `GEMVKernel::run` (kernels/gemv.h) for the tile `gemv` picks for one row of a
/// contiguous `[N, K]` weight with `K > 64` and `K < 16 N`: `BN = 1`, `SM = 1`, `SN = 32`, `TM = TN = 4`, `BM` 8 when
/// `N >= 4096` and 4 otherwise, so no threadgroup reduction. Its statements are transcribed as they are (the
/// `load_unsafe` loads, `result[tm] += inter[tn] * v_coeff[tn]`, the `simd_shuffle_down` reduction, the clamp
/// of the last tile's rows), but all `ROWS` rows run in one thread: each weight tile is loaded once per k-block
/// for every row, and each row's accumulation keeps the one-row statement order.
///
/// Every (dtype, K, N, rows) shape is admitted once per process only after its output on a random probe equals
/// the caller's exact reference bit for bit; otherwise the caller keeps its own path.
/// `VMLX_ROW_EXACT_DENSE_GEMV=0` disables it (an A/B switch).
public enum RowExactDenseGEMV {
    static let enabled = ProcessInfo.processInfo.environment["VMLX_ROW_EXACT_DENSE_GEMV"] != "0"
    /// The most rows one launch serves (a native-MTP verify of depth 7 at most).
    public static let maxRows = 8

    struct VerdictKey: Hashable {
        let dtype: DType
        let k: Int
        let n: Int
        let rows: Int
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var verdicts: [VerdictKey: Bool] = [:]

    static let header = """
        // ---- MLX kernels/gemv.h, GEMVKernel::run with BN = 1, SM = 1, SN = 32, contiguous, no axpby; the
        // statements are MLX's, with a row index added to the vector, the accumulators and the output ----
        template <typename T, int BM, int TM, int TN, int ROWS>
        METAL_FUNC void rx_gemv_rows(
            const device T* mat,
            const device T* in_vec,
            device T* out_vec,
            const int in_vec_size,
            const int out_vec_size,
            const int matrix_ld,
            uint tid_x,
            uint simd_gid,
            uint simd_lid) {
          typedef float AccT;
          constexpr int SN = 32;
          constexpr int blockM = BM * TM;
          constexpr int blockN = SN * TN;

          thread AccT result[ROWS][TM];
          thread T inter[TN];
          thread AccT v_coeff[ROWS][TN];
          for (int r = 0; r < ROWS; r++) {
            for (int tm = 0; tm < TM; tm++) {
              result[r][tm] = 0;
            }
          }

          const int thrN = int(simd_lid);
          const int simdM = int(simd_gid);
          int bm = simdM * TM;
          int bn = thrN * TN;

          int out_row = tid_x * blockM + bm;
          if (out_row >= out_vec_size)
            return;
          out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;
          mat += size_t(out_row) * matrix_ld;

          const int n_iter = in_vec_size / blockN;
          for (int i = 0; i < n_iter; ++i) {
            for (int r = 0; r < ROWS; r++) {
              for (int tn = 0; tn < TN; tn++) {
                v_coeff[r][tn] = static_cast<AccT>(in_vec[r * in_vec_size + bn + tn]);
              }
            }
            int mat_offset = 0;
            for (int tm = 0; tm < TM; tm++) {
              for (int tn = 0; tn < TN; tn++) {
                inter[tn] = static_cast<T>(mat[mat_offset + bn + tn]);
              }
              for (int r = 0; r < ROWS; r++) {
                for (int tn = 0; tn < TN; tn++) {
                  result[r][tm] += inter[tn] * v_coeff[r][tn];
                }
              }
              mat_offset += matrix_ld;
            }
            bn += blockN;
          }

          for (int r = 0; r < ROWS; r++) {
            for (int tm = 0; tm < TM; tm++) {
              for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
                result[r][tm] += simd_shuffle_down(result[r][tm], sn);
              }
            }
          }

          if (thrN == 0) {
            for (int r = 0; r < ROWS; r++) {
              for (int tm = 0; tm < TM; tm++) {
                out_vec[r * out_vec_size + out_row + tm] = static_cast<T>(result[r][tm]);
              }
            }
          }
        }
        """

    // METAL-ONLY: case 2. Metal kernel; `supports` admits it only on a Metal GPU, and elsewhere the caller keeps its
    // per-row path.
    private static let kernel = MLXFast.metalKernel(
        name: "vmlx_row_exact_dense_gemv_rows",
        inputNames: ["x", "w"],
        outputNames: ["out"],
        source: """
            rx_gemv_rows<T, BM, 4, 4, ROWS>(
                w, x, out,
                int(x_shape[x_ndim - 1]), int(w_shape[0]), int(x_shape[x_ndim - 1]),
                threadgroup_position_in_grid.x,
                simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
            """,
        header: header,
        ensureRowContiguous: true)

    /// `gemv`'s `bm` for one row of an `[N, K]` weight.
    static func blockRows(n: Int) -> Int { n >= 4096 ? 8 : 4 }

    /// Whether this kernel is MLX's one-row tile for the shape (else the caller keeps its own path). A custom Metal
    /// kernel runs only on the GPU.
    // METAL-ONLY: case 1. Guards the Metal kernel; other devices keep the caller's per-row path.
    public static func supports(rows: Int, k: Int, n: Int, dtype: DType) -> Bool {
        enabled && (2 ... maxRows).contains(rows) && (dtype == .bfloat16 || dtype == .float16)
            && k > 64 && k < 16 * n && k % 128 == 0 && n >= 4 && Device.defaultDevice().deviceType == .gpu
    }

    /// The kernel's output with no admission check (tests and diagnosis only).
    static func launchUnchecked(_ input: MLXArray, weight: MLXArray) -> MLXArray {
        launch(input, weight: weight)
    }

    private static func launch(_ input: MLXArray, weight: MLXArray) -> MLXArray {
        let (rows, n) = (input.dim(0), weight.dim(0))
        let bm = blockRows(n: n)
        let groups = (n + 4 * bm - 1) / (4 * bm)
        // MLX's dispatch: threadgroups of (32, bn = 1, bm), one per 4 * bm output rows.
        return kernel(
            [input, weight],
            template: [("T", input.dtype), ("BM", bm), ("ROWS", rows)],
            grid: (32 * groups, 1, bm), threadGroup: (32, 1, bm),
            outputShapes: [[rows, n]], outputDTypes: [input.dtype])[0]
    }

    /// The admission verdict for a shape, if it has been probed (tests and diagnosis).
    static func verdict(dtype: DType, k: Int, n: Int, rows: Int) -> Bool? {
        lock.lock()
        defer { lock.unlock() }
        return verdicts[VerdictKey(dtype: dtype, k: k, n: n, rows: rows)]
    }

    /// `input` [rows, K] against a dense [N, K] weight; nil when unsupported or not admitted bitwise against
    /// `reference` (the caller's exact one-row-call result).
    public static func project(_ input: MLXArray, weight: MLXArray, reference: (MLXArray) -> MLXArray)
        -> MLXArray?
    {
        guard input.ndim == 2, weight.ndim == 2, input.dtype == weight.dtype, input.dim(1) == weight.dim(1),
            !CompiledDecodeTrace.isActive
        else { return nil }
        let (rows, k, n) = (input.dim(0), input.dim(1), weight.dim(0))
        guard supports(rows: rows, k: k, n: n, dtype: input.dtype) else { return nil }
        let key = VerdictKey(dtype: input.dtype, k: k, n: n, rows: rows)
        lock.lock()
        let known = verdicts[key]
        lock.unlock()
        if let known { return known ? launch(input, weight: weight) : nil }
        let probe = (MLXRandom.normal([rows, k]) * 0.5).asType(input.dtype)
        let got = launch(probe, weight: weight)
        let want = reference(probe)
        let equal =
            got.shape == want.shape
            && all(got.asType(.float32) .== want.asType(.float32)).item(Bool.self)
        lock.lock()
        verdicts[key] = equal
        lock.unlock()
        RuntimeDiagnostics.write(
            Data("[RowExactDenseGEMV] K=\(k) N=\(n) rows=\(rows) dtype=\(input.dtype) admitted=\(equal)\n".utf8))
        return equal ? launch(input, weight: weight) : nil
    }
}
