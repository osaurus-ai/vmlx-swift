import Foundation
import MLX
import MLXNN
import MLXRandom
@testable import MLXLMCommon
import Testing

/// LaneQMM's matmuls, the Metal 4 (NAX) ones and the Metal 3 ones alike, are custom Metal kernels, which MLX
/// launches only on the GPU: on a CPU stream, and on Linux, which has no Metal, a launch is a fatal error.
/// Native MTP, DFlash2, Uno and the batch engine install them on every target and drafter they start, on any
/// device. Off the GPU the NAX probe answers false without launching anything, and an install leaves the
/// model as it is.
@Suite("LaneQMM off the GPU", .serialized)
struct LaneQMMOffGPUTests {
    /// One 4-bit affine projection with bf16 scales: a layer both lane installs would take.
    final class Toy: Module {
        @ModuleInfo var proj: QuantizedLinear

        override init() {
            let weight = (MLXRandom.normal([64, 128]) * 0.05).asType(.bfloat16)
            _proj.wrappedValue = QuantizedLinear(weight: weight, bias: nil, groupSize: 64, bits: 4)
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray { proj(x) }
    }

    enum Role: String, CaseIterable { case target, drafter }

    private static func install(_ model: Module, as role: Role) {
        switch role {
        case .target: LaneQMM.installForSpeculativeOrBatchedTarget(model)
        case .drafter: LaneQMM.installForDFlash2Drafter(model)
        }
    }

    @Test("The NAX probe answers false on the CPU")
    func probeOnTheCPU() {
        Device.withDefaultDevice(.cpu) {
            #expect(!LaneQMM.available())
        }
    }

    /// Four rows: the Metal 3 wrapper takes 2...16 bf16 rows, the NAX one up to its lane maximum.
    @Test("An install on the CPU leaves the layer and its output as they were", arguments: Role.allCases)
    func installOnTheCPU(_ role: Role) {
        Device.withDefaultDevice(.cpu) {
            MLXRandom.seed(318)
            let model = Toy()
            let x = MLXRandom.normal([1, 4, 128]).asType(.bfloat16)
            let before = model(x)
            eval(before)
            Self.install(model, as: role)
            #expect(type(of: model.proj) == QuantizedLinear.self, "no lane wrapper off the GPU")
            let after = model(x)
            #expect(after.shape == before.shape)
            #expect(abs(after.asType(.float32) - before.asType(.float32)).max().item(Float.self) == 0)
        }
    }

    #if !os(Linux)
        /// The CPU attempt must not mark the model as done: the same model started on the GPU later still
        /// gets its lane layers.
        @Test("A refused CPU install does not keep a later GPU install away", arguments: Role.allCases)
        func gpuAfterCPU(_ role: Role) {
            MLXRandom.seed(319)
            let model = Toy()
            Device.withDefaultDevice(.cpu) { Self.install(model, as: role) }
            #expect(type(of: model.proj) == QuantizedLinear.self)
            Device.withDefaultDevice(.gpu) { Self.install(model, as: role) }
            #expect(type(of: model.proj) != QuantizedLinear.self, "the GPU start installs a lane layer")
        }
    #endif
}
