import Foundation
import MLX
import Testing

@testable import MLXLLM

/// With `n_group > 1` the router keeps the `topk_group` best groups and takes the experts from
/// those. A group counts by its two best experts (transformers `torch.topk(..., 2)`, mlx-lm
/// `mx.topk(scores, 2)`).
@Suite("Nemotron-H expert group ranking", .serialized)
struct NemotronGroupRankingTests {

    private static func select(
        _ logits: [[Float]], bias: [Float], topK: Int, groups: Int, keep: Int
    ) async throws -> (experts: [[Int]], weights: [[Float]]) {
        try await MLXMetalTestLock.withLock {
            let gates = MLXArray(logits.flatMap { $0 }, [1, logits.count, bias.count])
            let (indices, scores) = groupExpertSelect(
                gates: gates, eSCB: MLXArray(bias), topK: topK, nGroup: groups, topkGroup: keep,
                routedScalingFactor: 1, normTopkProb: false)
            MLX.eval(indices, scores)
            let flat = indices.asType(.int32).asArray(Int32.self).map(Int.init)
            let values = scores.asArray(Float.self)
            return (
                logits.indices.map { Array(flat[($0 * topK) ..< (($0 + 1) * topK)]) },
                logits.indices.map { Array(values[($0 * topK) ..< (($0 + 1) * topK)]) }
            )
        }
    }

    private static func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

    /// The same choice, written out in plain Swift.
    private static func expected(
        _ logits: [Float], bias: [Float], topK: Int, groups: Int, keep: Int
    ) -> Set<Int> {
        let size = logits.count / groups
        var scores = zip(logits, bias).map { sigmoid($0) + $1 }
        let ranking = (0 ..< groups).sorted { a, b in
            let best = { (group: Int) in
                scores[(group * size) ..< ((group + 1) * size)].sorted(by: >).prefix(2).reduce(0, +)
            }
            return best(a) > best(b)
        }
        for group in ranking.dropFirst(keep) {
            for expert in (group * size) ..< ((group + 1) * size) { scores[expert] = 0 }
        }
        return Set(scores.indices.sorted { scores[$0] > scores[$1] }.prefix(topK))
    }

    @Test("the group with the best pair wins, even if it also holds the worst experts")
    func bestPairWins() async throws {
        let uneven: [Float] = [3, 2, -4, -4]
        let even: [Float] = [0.1, 0, 0.05, 0]
        let (experts, weights) = try await Self.select(
            [uneven + even, even + uneven], bias: [Float](repeating: 0, count: 8),
            topK: 2, groups: 2, keep: 1)
        #expect(Set(experts[0]) == [0, 1])
        #expect(Set(experts[1]) == [4, 5])
        for row in weights {
            let sorted = row.sorted(by: >)
            #expect(abs(sorted[0] - Self.sigmoid(3)) < 1e-6)
            #expect(abs(sorted[1] - Self.sigmoid(2)) < 1e-6)
        }
    }

    @Test("the choice equals the rule written out, with a correction bias")
    func followsTheRule() async throws {
        let count = 32
        let bias = (0 ..< count).map { Float(($0 * 7) % 5) * 0.05 }
        let logits = (0 ..< 24).map { row in
            (0 ..< count).map { 3 * sin(Float(row * 37 + $0 * 11 + 1) * 0.731) }
        }
        let (experts, _) = try await Self.select(logits, bias: bias, topK: 4, groups: 8, keep: 3)
        for (row, chosen) in experts.enumerated() {
            #expect(
                Set(chosen) == Self.expected(logits[row], bias: bias, topK: 4, groups: 8, keep: 3),
                "token \(row)")
        }
    }
}
