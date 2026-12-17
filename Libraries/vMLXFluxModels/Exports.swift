// Umbrella file for VMLXFluxModels. Re-exports the per-model public
// types so `import vMLXFluxModels` gives callers everything at once.
//
// Registration is done via `_register` statics inside each model file.
// This file just touches each type so the static initializer runs.

import Foundation
import MLXLMCommon

/// Force-register every model in the registry. Call from app launch or
/// the FluxEngine init to ensure all models are discoverable via
/// `ModelRegistry.lookup(_:)` before the first `load()` call.
public enum VMLXFluxModels {
    public static func registerAll() {
        PrefillQMMNAX.installQuantizedLinearHook()
        _ = Flux1Schnell._register
        _ = Flux1Dev._register
        _ = Flux1Kontext._register
        _ = Flux1Fill._register
        _ = Flux3Klein._register
        _ = Flux2Klein._register
        _ = Flux2KleinEdit._register
        _ = ZImage._register
        _ = QwenImage._register
        _ = QwenImageEdit._register
        _ = QwenImage21._register
        _ = FIBO._register
        _ = Ideogram4._register
        _ = Ideogram46._register
        _ = SeedVR2._register
    }
}
