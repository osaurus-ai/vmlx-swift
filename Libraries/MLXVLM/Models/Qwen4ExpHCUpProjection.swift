import MLX

/// HC up projection only. Keep the original single-row GEMV and prefill path;
/// small verify slabs use independent GEMVs instead of row-count-dependent GEMM.
/// Supports any dense BF16 HC up-projection shape `[hcCount * hiddenSize, hcLowrank]`.
enum Qwen4ExpHCUpProjection {
    static func project(_ input: MLXArray, weight: MLXArray) -> MLXArray? {
        guard input.ndim == 3, input.dim(0) == 1,
            (2...8).contains(input.dim(1)),
            input.dtype == .bfloat16, weight.dtype == .bfloat16,
            weight.ndim == 2, weight.dim(1) == input.dim(2)
        else { return nil }
        let rows = input.dim(1)
        let outDim = weight.dim(0)
        let inDim = weight.dim(1)
        return matmul(
            broadcast(weight, to: [rows, outDim, inDim]),
            input.reshaped(rows, inDim, 1)
        ).reshaped(1, rows, outDim)
    }
}
