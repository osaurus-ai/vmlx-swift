import Foundation
import MLX
import MLXLMCommon
import MLXRandom
import Testing

@testable import MLXLLM

/// `ssmUpdate` computes a single token with a Metal kernel whose 32 threads share the state values of a channel. The
/// expected values come from the recurrence itself: state = exp(-exp(A) dt) state + dt x B, y = state · C + x D.
@Suite("State-space step for every state size", .serialized)
struct SSMStateSizeTests {
    static let heads = 4
    static let groups = 2
    static let width = 8

    static func random(_ shape: [Int], _ seed: UInt64) -> MLXArray {
        MLXRandom.normal(shape, key: MLXRandom.key(seed))
    }

    @Test("One token gives the recurrence's output and state", arguments: [4, 16, 32, 48, 128])
    func stepMatchesTheRecurrence(stateSize: Int) throws {
        try MLXMetalTestLock.withLock {
            let (heads, groups, width) = (Self.heads, Self.groups, Self.width)
            let x = Self.random([1, 1, heads, width], 1)
            let aLog = Self.random([heads], 2)
            let b = Self.random([1, 1, groups, stateSize], 3)
            let c = Self.random([1, 1, groups, stateSize], 4)
            let d = Self.random([heads], 5)
            let dt = Self.random([1, 1, heads], 6)
            let dtBias = Self.random([heads], 7)
            let state = Self.random([1, heads, width, stateSize], 8)

            let (y, next) = ssmUpdate(
                hiddenStates: x, ALog: aLog, B: b, C: c, D: d, dt: dt, dtBias: dtBias, state: state,
                timeStepLimit: (0, 100))
            #expect(y.shape == [1, 1, heads, width])
            #expect(next.shape == state.shape)
            let gotY = y.asArray(Float.self)
            let gotState = next.asType(.float32).asArray(Float.self)

            let (xs, a, bs, cs) = (
                x.asArray(Float.self), aLog.asArray(Float.self), b.asArray(Float.self), c.asArray(Float.self)
            )
            let (ds, dts, bias, old) = (
                d.asArray(Float.self), dt.asArray(Float.self), dtBias.asArray(Float.self),
                state.asArray(Float.self)
            )
            var worstY: Float = 0
            var worstState: Float = 0
            for head in 0 ..< heads {
                let group = head / (heads / groups)
                let step = log(1 + exp(dts[head] + bias[head]))
                let decay = exp(-exp(a[head]) * step)
                for channel in 0 ..< width {
                    let input = xs[head * width + channel]
                    var sum = input * ds[head]
                    for index in 0 ..< stateSize {
                        let position = (head * width + channel) * stateSize + index
                        let added = step * input * bs[group * stateSize + index]
                        let value = decay * old[position] + added
                        sum += value * cs[group * stateSize + index]
                        // From the M5 on, Metal multiplies FP32 matrices in TF32: each factor is cut to 11 significant
                        // bits, so their product is off by up to 2^-9 of itself. What exceeds that is an error.
                        let rounding = abs(added) / 512
                        worstState = max(worstState, abs(value - gotState[position]) - rounding)
                    }
                    worstY = max(worstY, abs(sum - gotY[head * width + channel]))
                }
            }
            // NaN must fail, too, so the comparison asks for "small" and not for "not large".
            #expect(gotY.allSatisfy { $0.isFinite } && gotState.allSatisfy { $0.isFinite })
            #expect(worstY < 1e-3, "largest error of the output: \(worstY)")
            #expect(worstState < 1e-4, "largest error of the state beyond TF32 rounding: \(worstState)")
        }
    }
}
