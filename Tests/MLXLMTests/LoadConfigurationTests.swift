// Copyright © 2026 Jinho Jang. All rights reserved.
//
// Tests for `LoadConfiguration`, `JangPressPolicy`, `ResidentCap`,
// `LoadBundleFacts`, and `JangPressStatus`.
//
// These cover the typed surface that osaurus / JANG Studio wire to
// settings — they don't load any real model. Real-bundle integration
// is exercised by `JangPressActivationTests` plus the bench harnesses.

import Foundation
import MLX
import Testing
@testable import MLXLMCommon

// These tests temporarily mutate process-global environment variables. Keep
// the suite serialized so JANGPRESS=70/off/banana cases cannot race each
// other and produce order-dependent policy results.
@Suite("LoadConfiguration", .serialized)
struct LoadConfigurationTests {

    // MARK: - ResidentCap.resolve

    @Test("ResidentCap.unlimited resolves to nil")
    func residentCapUnlimited() {
        #expect(ResidentCap.unlimited.resolve(physicalMemory: 1024) == nil)
        #expect(ResidentCap.unlimited.applyAsCacheLimitInt(physicalMemory: 1024) == nil)
    }

    @Test("ResidentCap.fraction returns fraction × physical")
    func residentCapFraction() {
        let physical: UInt64 = 128 * 1024 * 1024 * 1024
        let expected: UInt64 = 64 * 1024 * 1024 * 1024
        #expect(ResidentCap.fraction(0.5).resolve(physicalMemory: physical) == expected)
    }

    @Test("ResidentCap.fraction clamps to [0.0, 1.0]")
    func residentCapFractionClamps() {
        let high = ResidentCap.fraction(1.5).resolve(physicalMemory: 100)
        #expect(high == 100)

        let low = ResidentCap.fraction(-0.5).resolve(physicalMemory: 100)
        #expect(low == 0)
    }

    @Test("ResidentCap.absolute returns exact bytes")
    func residentCapAbsolute() {
        let cap = ResidentCap.absolute(42).resolve(physicalMemory: 999_999)
        #expect(cap == 42)
    }

    // MARK: - LoadConfiguration default + off

    @Test("LoadConfiguration.default retains memory caps and canonical mmap")
    func defaultConfig() {
        let cfg = LoadConfiguration.default
        #expect(cfg.maxResidentBytes == .fraction(0.70))
        #expect(cfg.memoryLimit == .fraction(0.70))
        #expect(cfg.useMmapSafetensors == false)
        #expect(cfg.deepseekV4ActivationQAT == nil)
    }

    @Test("LoadConfiguration.off uses unlimited caps and materialized weights")
    func offConfig() {
        let cfg = LoadConfiguration.off
        #expect(cfg.maxResidentBytes == .unlimited)
        #expect(cfg.memoryLimit == .unlimited)
        #expect(cfg.useMmapSafetensors == false)
        #expect(cfg.deepseekV4ActivationQAT == false)
    }

    @Test("DSV4 activation QAT defaults off and accepts only explicit opt-in env values")
    func dsv4ActivationQATEnvironmentDefaultIsOptIn() {
        #expect(withEnvironmentValue("VMLX_DSV4_OFFICIAL_ACTIVATION_QAT", nil) {
            DeepseekV4ActivationQAT.environmentDefault == false
        })
        #expect(withEnvironmentValue("VMLX_DSV4_OFFICIAL_ACTIVATION_QAT", "0") {
            DeepseekV4ActivationQAT.environmentDefault == false
        })
        #expect(withEnvironmentValue("VMLX_DSV4_OFFICIAL_ACTIVATION_QAT", "1") {
            DeepseekV4ActivationQAT.environmentDefault == true
        })
        #expect(withEnvironmentValue("VMLX_DSV4_OFFICIAL_ACTIVATION_QAT", "yes") {
            DeepseekV4ActivationQAT.environmentDefault == true
        })
    }

    @Test("DSV4 activation QAT explicit per-load request overrides the process fallback")
    func dsv4ActivationQATPerLoadOverride() async {
        let explicitlyOn = await DeepseekV4ActivationQAT.withExplicitRequest(true) {
            DeepseekV4ActivationQAT.enabledForCurrentLoad
        }
        let explicitlyOff = await DeepseekV4ActivationQAT.withExplicitRequest(false) {
            DeepseekV4ActivationQAT.enabledForCurrentLoad
        }

        #expect(explicitlyOn)
        #expect(!explicitlyOff)
    }

    @Test("JANGTQ load keeps raw tensors and dtype policy independent of storage")
    func jangtqLoadDoesNotSkipWholeModelBFloat16Conversion() throws {
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let source = try String(
            contentsOf: repository.appendingPathComponent("Libraries/MLXLMCommon/Load.swift"),
            encoding: .utf8)

        #expect(!source.contains("let mmapSafetensorsActive"))
        #expect(source.contains("let preserveJANGAffineDtypes = !isJANGTQNative"))
        #expect(source.contains("(!isJANGTQNative || autoJANGTQMmapBFloat16)"))
        #expect(source.contains("func requiresJANGTQMmapBFloat16(_ modelDirectory: URL) -> Bool"))
        #expect(source.contains("modelType == \"nemotron_h\""))
        #expect(source.contains("modelType == \"qwen3_5_moe\""))
        #expect(source.contains("modelType == \"qwen3_5_moe_text\""))
        #expect(source.contains("layerTypes.contains(\"linear_attention\")"))
        #expect(source.contains("return isJANGTQNative ? isJANGTQParameterKey(key) : false"))
        #expect(source.contains("key.hasSuffix(\".tq_packed\") || key.hasSuffix(\".tq_norms\")"))
        #expect(!source.contains("if !isJANGTQNative {\n        convertToBFloat16(model: model)\n    }"))
    }

    // MARK: - MemoryStatus

    @Test("MemoryStatus.snapshot reports plausible values")
    func memoryStatusSnapshot() {
        let s = MemoryStatus.snapshot()
        // memoryLimit defaults to ~1.5 × recommendedMaxWorkingSetBytes
        // before any load has set it; should be > 0.
        #expect(s.memoryLimit > 0)
        // cacheLimit defaults to memoryLimit; should be > 0.
        #expect(s.cacheLimit > 0)
        // physical memory > 0 (sysctl always succeeds on darwin).
        #expect(s.physicalMemory > 0)
        // RSS > 0 once we're running (test process IS allocated).
        #expect(s.currentRSS > 0)
    }

    @Test("MemoryStatus reflects recently-set memoryLimit")
    func memoryStatusReflectsSet() {
        let prior = MLX.Memory.memoryLimit
        defer { MLX.Memory.memoryLimit = prior }

        let target = 4 * 1024 * 1024 * 1024  // 4 GB
        MLX.Memory.memoryLimit = target

        let s = MemoryStatus.snapshot()
        #expect(s.memoryLimit == target)
    }

    @Test(
        "Unlimited total budget resets stale limits; finite budgets remain explicit",
        arguments: [
            ResidentCap.fraction(0.60), .absolute(32 << 30),
            .absolute(1 << 20), .absolute(96 << 30),
        ])
    func unlimitedTotalBudgetTransition(finite: ResidentCap) throws {
        let priorMemoryLimit = MLX.Memory.memoryLimit
        let priorCacheLimit = MLX.Memory.cacheLimit
        defer {
            MLX.Memory.memoryLimit = priorMemoryLimit
            MLX.Memory.cacheLimit = priorCacheLimit
        }
        let physical: UInt64 = 128 << 30
        let recommended = 80 << 30
        // The backend constructor uses min(0.95 * RAM, 1.5 * working set).
        // Supplying facts exercises that existing default without allocations.
        let expectedNative = Int(min(0.95 * Double(physical), 1.5 * Double(recommended)))
        let requestedFinite = try #require(finite.resolve(physicalMemory: physical))
        let expectedFinite = max(1 << 30, min(Int(requestedFinite), recommended))
        MLX.Memory.cacheLimit = 64 << 20

        applyLoadProcessMemoryLimit(
            finite, physicalMemory: physical, recommendedWorkingSetBytes: recommended)
        #expect(MemoryStatus.snapshot().memoryLimit == expectedFinite)
        let restored = applyLoadProcessMemoryLimit(
            .unlimited, physicalMemory: physical, recommendedWorkingSetBytes: recommended)
        #expect(restored == expectedNative)
        #expect(MemoryStatus.snapshot().memoryLimit == expectedNative)
        #expect(MLX.Memory.cacheLimit == 64 << 20)

        // Returning from No Automatic Limits must apply the selected cap too.
        applyLoadProcessMemoryLimit(
            finite, physicalMemory: physical, recommendedWorkingSetBytes: recommended)
        #expect(MemoryStatus.snapshot().memoryLimit == expectedFinite)
        #expect(MLX.Memory.cacheLimit == 64 << 20)
    }

    @Test("Unlimited total budget uses the native physical-memory ceiling")
    func unlimitedTotalBudgetUsesNativePhysicalCeiling() {
        let priorMemoryLimit = MLX.Memory.memoryLimit
        defer { MLX.Memory.memoryLimit = priorMemoryLimit }
        let physical: UInt64 = 128 << 30
        let recommended = 112 << 30
        let expectedNative = Int(min(0.95 * Double(physical), 1.5 * Double(recommended)))
        MLX.Memory.memoryLimit = 64 << 30
        let restored = applyLoadProcessMemoryLimit(
            .unlimited, physicalMemory: physical, recommendedWorkingSetBytes: recommended)
        #expect(restored == expectedNative)
        #expect(MemoryStatus.snapshot().memoryLimit == expectedNative)
    }

    @Test("Decision loader applies Strict to unlimited to finite against the real allocator")
    func decisionLoaderClearsStaleTotalLimit() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("decision-limit-transition-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"model_type":"llama"}"#.utf8)
            .write(to: directory.appendingPathComponent("config.json"))

        let priorMemoryLimit = MLX.Memory.memoryLimit
        let priorCacheLimit = MLX.Memory.cacheLimit
        defer {
            MLX.Memory.memoryLimit = priorMemoryLimit
            MLX.Memory.cacheLimit = priorCacheLimit
        }
        let physical = HostPhysicalMemory.bytes
        let recommended = try #require(MLX.GPU.maxRecommendedWorkingSetBytes())
        let expectedNative = Int(min(0.95 * Double(physical), 1.5 * Double(recommended)))
        let expectedStrict = max(1 << 30, min(Int(Double(physical) * 0.60), recommended))
        var strict = LoadConfiguration(
            maxResidentBytes: .absolute(64 << 20), memoryLimit: .fraction(0.60))
        strict.keepModelInMemory = false
        MLX.Memory.cacheLimit = 32 << 20
        let strictResources = DecisionLoadResources(directory: directory, configuration: strict)
        #expect(MemoryStatus.snapshot().memoryLimit == expectedStrict)
        #expect(MLX.Memory.cacheLimit == 64 << 20)
        #expect(strictResources.previousAllocatorCacheLimit == 32 << 20)
        // The owner restores only the load-time pool, matching its contract.
        MLX.Memory.cacheLimit = try #require(strictResources.previousAllocatorCacheLimit)

        var unlimited = LoadConfiguration.off
        unlimited.keepModelInMemory = false
        let unlimitedResources = DecisionLoadResources(
            directory: directory, configuration: unlimited)
        #expect(MemoryStatus.snapshot().memoryLimit == expectedNative)
        #expect(MLX.Memory.cacheLimit == 32 << 20)
        #expect(unlimitedResources.previousAllocatorCacheLimit == nil)

        var finite = LoadConfiguration(
            maxResidentBytes: .unlimited, memoryLimit: .absolute(2 << 30))
        finite.keepModelInMemory = false
        let finiteResources = DecisionLoadResources(directory: directory, configuration: finite)
        #expect(MemoryStatus.snapshot().memoryLimit == max(1 << 30, min(2 << 30, recommended)))
        #expect(MLX.Memory.cacheLimit == 32 << 20)
        #expect(finiteResources.previousAllocatorCacheLimit == nil)
        withExtendedLifetime((strictResources, unlimitedResources, finiteResources)) {}
    }

    @Test("Resident-pool policy clears stale process-wide MLX limits",
          arguments: ["deepseek_v4", "glm5_next", "glm5_next_text"])
    func residentPoolPolicyClearsStaleProcessLimits(modelType: String) {
        let priorMemoryLimit = MLX.Memory.memoryLimit
        let priorCacheLimit = MLX.Memory.cacheLimit
        defer {
            MLX.Memory.memoryLimit = priorMemoryLimit
            MLX.Memory.cacheLimit = priorCacheLimit
        }

        let gib = UInt64(1 << 30)
        let facts = LoadBundleFacts(
            totalSafetensorsBytes: 95 * gib,
            isRouted: true,
            physicalMemory: 128 * gib,
            modelType: modelType,
            weightFormat: "affine",
            hasJangConfig: true,
            numRoutedExperts: 256,
            topK: 8)
        #expect(facts.requiresUncappedResidentPools)
        #expect(facts.resolveMLXMemoryLimit(requested: .fraction(0.7)) == .unlimited)
        MLX.Memory.memoryLimit = Int(128 * gib * 7 / 10)
        MLX.Memory.cacheLimit = 128 << 20

        let restored = applyResidentPoolProcessMemoryLimitsIfNeeded(
            facts: facts,
            recommendedWorkingSetBytes: Int(80 * gib))

        #expect(restored == Int(120 * gib))
        #expect(MLX.Memory.memoryLimit == restored)
        #expect(MLX.Memory.cacheLimit == restored)
    }

    @Test("A capped model does not reset process-wide MLX limits")
    func cappedModelDoesNotResetProcessLimits() {
        let priorMemoryLimit = MLX.Memory.memoryLimit
        let priorCacheLimit = MLX.Memory.cacheLimit
        defer {
            MLX.Memory.memoryLimit = priorMemoryLimit
            MLX.Memory.cacheLimit = priorCacheLimit
        }

        let gib = UInt64(1 << 30)
        let facts = LoadBundleFacts(
            totalSafetensorsBytes: 8 * gib,
            isRouted: false,
            physicalMemory: 128 * gib,
            modelType: "llama")
        MLX.Memory.memoryLimit = Int(64 * gib)
        MLX.Memory.cacheLimit = Int(2 * gib)

        let restored = applyResidentPoolProcessMemoryLimitsIfNeeded(
            facts: facts,
            recommendedWorkingSetBytes: Int(80 * gib))

        #expect(restored == nil)
        #expect(MLX.Memory.memoryLimit == Int(64 * gib))
        #expect(MLX.Memory.cacheLimit == Int(2 * gib))
    }

    @Test("Resident policy respects a supplied allocator maximum without throttling total memory")
    func residentPolicyKeepsExplicitAllocatorMaximum() {
        let priorMemoryLimit = MLX.Memory.memoryLimit
        let priorCacheLimit = MLX.Memory.cacheLimit
        defer {
            MLX.Memory.memoryLimit = priorMemoryLimit
            MLX.Memory.cacheLimit = priorCacheLimit
        }
        let gib = UInt64(1 << 30)
        let facts = LoadBundleFacts(
            totalSafetensorsBytes: 95 * gib, isRouted: true,
            physicalMemory: 128 * gib, modelType: "glm5_next",
            weightFormat: "affine", hasJangConfig: true,
            numRoutedExperts: 256, topK: 8)
        let restored = applyResidentPoolProcessMemoryLimitsIfNeeded(
            facts: facts, allocatorCacheLimit: 128 << 20,
            recommendedWorkingSetBytes: Int(80 * gib))
        #expect(restored == Int(120 * gib))
        #expect(MLX.Memory.memoryLimit == restored)
        #expect(MLX.Memory.cacheLimit == 128 << 20)
    }

    // MARK: - LoadBundleFacts.inspect

    @Test("inspect counts safetensors byte total")
    func inspectCountsBytes() throws {
        let dir = try Self.makeBundle(files: [
            ("model-00001-of-00002.safetensors", Data(count: 1024)),
            ("model-00002-of-00002.safetensors", Data(count: 2048)),
            // Non-safetensors should not count.
            ("tokenizer.json", Data(count: 99)),
        ])
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(facts.totalSafetensorsBytes == 1024 + 2048)
    }

    @Test("inspect detects num_local_experts → routed")
    func inspectDetectsRouted() throws {
        let cfg = ["num_local_experts": 8, "hidden_size": 4096] as [String: Any]
        let dir = try Self.makeBundle(files: [
            ("config.json",
             try JSONSerialization.data(withJSONObject: cfg)),
        ])
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(facts.isRouted == true)
    }

    @Test("inspect detects nested text_config.num_experts → routed")
    func inspectDetectsNestedRouted() throws {
        let cfg = [
            "text_config": ["num_experts": 32, "hidden_size": 4096] as [String: Any]
        ] as [String: Any]
        let dir = try Self.makeBundle(files: [
            ("config.json",
             try JSONSerialization.data(withJSONObject: cfg)),
        ])
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(facts.isRouted == true)
    }

    @Test("inspect treats dense config as not routed")
    func inspectDense() throws {
        let cfg = ["hidden_size": 4096] as [String: Any]
        let dir = try Self.makeBundle(files: [
            ("config.json",
             try JSONSerialization.data(withJSONObject: cfg)),
        ])
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(facts.isRouted == false)
    }

    @Test("plain DSV4 affine JANG resolves mmap requests to resident weights")
    func plainDSV4AffineJANGRequiresResidentSafetensors() throws {
        let cfg = [
            "model_type": "deepseek_v4",
            "weight_format": "affine",
            "num_hidden_layers": 43,
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048,
        ] as [String: Any]
        let jang = [
            "weight_format": "affine"
        ] as [String: Any]
        let dir = try Self.makeBundle(files: [
            ("config.json", try JSONSerialization.data(withJSONObject: cfg)),
            ("jang_config.json", try JSONSerialization.data(withJSONObject: jang)),
            ("model-00001-of-00001.safetensors", Data(count: 1024)),
        ])
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(facts.modelType == "deepseek_v4")
        #expect(facts.weightFormat == "affine")
        #expect(facts.hasJangConfig)
        #expect(!facts.hasJangTQRuntime)
        #expect(facts.isPlainDeepseekV4AffineJANG)
        #expect(facts.requiresResidentSafetensors)
        #expect(!facts.resolveMmapSafetensors(requested: true))
        #expect(!facts.resolveMmapSafetensors(requested: false))
        #expect(facts.resolveMLXMemoryLimit(requested: .default) == .unlimited)
        #expect(
            facts.resolveMLXMemoryLimit(requested: .absolute(8 * 1024 * 1024 * 1024))
                == .unlimited)
        #expect(facts.resolveMLXAllocatorCacheLimit(requested: .default) == .unlimited)
        #expect(
            facts.resolveMLXAllocatorCacheLimit(requested: .absolute(128 * 1024 * 1024))
                == .unlimited)
    }

    @Test("complete pre-stacked affine DSV4 index permits mmap without restoring cap")
    func prestackedDSV4AffineJANGPermitsMmap() throws {
        let dir = try Self.makeDeepseekV4AffineBundle(
            layout: "prestacked_affine",
            indexData: try Self.deepseekV4AffinePrestackedIndex())
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(facts.routedExpertLayout == "prestacked_affine")
        #expect(facts.hasPrestackedAffineRoutedExperts)
        #expect(facts.isPlainDeepseekV4AffineJANG)
        #expect(!facts.requiresResidentSafetensors)
        // File-backed mmap safetensors ownership is retired globally (`resolveMmapSafetensors` always returns false).
        #expect(!facts.resolveMmapSafetensors(requested: true))
        #expect(!facts.resolveMmapSafetensors(requested: false))
        #expect(facts.resolveMLXMemoryLimit(requested: .default) == .unlimited)
        #expect(facts.resolveMLXAllocatorCacheLimit(requested: .default) == .unlimited)
    }

    @Test("pre-stacked affine declaration without an index fails closed")
    func prestackedDSV4AffineMarkerOnlyFailsClosed() throws {
        let dir = try Self.makeDeepseekV4AffineBundle(
            layout: "prestacked_affine", indexData: nil)
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(!facts.hasPrestackedAffineRoutedExperts)
        #expect(facts.requiresResidentSafetensors)
        #expect(!facts.resolveMmapSafetensors(requested: true))
    }

    @Test("complete pre-stacked affine index without a declaration fails closed")
    func prestackedDSV4AffineIndexOnlyFailsClosed() throws {
        let dir = try Self.makeDeepseekV4AffineBundle(
            layout: nil,
            indexData: try Self.deepseekV4AffinePrestackedIndex())
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(!facts.hasPrestackedAffineRoutedExperts)
        #expect(facts.requiresResidentSafetensors)
        #expect(!facts.resolveMmapSafetensors(requested: true))
    }

    @Test("incomplete pre-stacked affine DSV4 index fails closed")
    func incompletePrestackedDSV4AffineIndexFailsClosed() throws {
        let missing = "layers.42.mlp.switch_mlp.up_proj.biases"
        let dir = try Self.makeDeepseekV4AffineBundle(
            layout: "prestacked_affine",
            indexData: try Self.deepseekV4AffinePrestackedIndex(
                omitting: missing))
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(!facts.hasPrestackedAffineRoutedExperts)
        #expect(facts.requiresResidentSafetensors)
        #expect(!facts.resolveMmapSafetensors(requested: true))
    }

    @Test("mixed pre-stacked and split affine DSV4 index fails closed")
    func mixedPrestackedDSV4AffineIndexFailsClosed() throws {
        let dir = try Self.makeDeepseekV4AffineBundle(
            layout: "prestacked_affine",
            indexData: try Self.deepseekV4AffinePrestackedIndex(
                includeSplitExpert: true))
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(!facts.hasPrestackedAffineRoutedExperts)
        #expect(facts.requiresResidentSafetensors)
        #expect(!facts.resolveMmapSafetensors(requested: true))
    }

    @Test("DSV4 JANGTQ is not blocked by the affine-JANG guard")
    func dsv4JANGTQIsNotBlockedByAffineGuard() throws {
        let cfg = [
            "model_type": "deepseek_v4",
            "weight_format": "mxtq",
            "n_routed_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048,
        ] as [String: Any]
        let dir = try Self.makeBundle(files: [
            ("config.json", try JSONSerialization.data(withJSONObject: cfg)),
            ("jang_config.json", Data("{}".utf8)),
            ("jangtq_runtime.safetensors", Data(count: 16)),
            ("model-00001-of-00001.safetensors", Data(count: 1024)),
        ])
        defer { try? FileManager.default.removeItem(at: dir) }

        let facts = LoadBundleFacts.inspect(bundleURL: dir)
        #expect(facts.hasJangTQRuntime)
        #expect(!facts.isPlainDeepseekV4AffineJANG)
        #expect(!facts.requiresResidentSafetensors)
        // File-backed mmap safetensors ownership is retired globally (`resolveMmapSafetensors` always returns false).
        #expect(!facts.resolveMmapSafetensors(requested: true))
        #expect(facts.resolveMLXMemoryLimit(requested: .default) == .default)
        #expect(facts.resolveMLXAllocatorCacheLimit(requested: .default) == .default)
    }

    @Test("inspect on missing dir returns zeroed facts")
    func inspectMissingDir() {
        let facts = LoadBundleFacts.inspect(
            bundleURL: URL(fileURLWithPath: "/nonexistent/\(UUID().uuidString)"))
        #expect(facts.totalSafetensorsBytes == 0)
        #expect(facts.isRouted == false)
        // physicalMemory is always populated from ProcessInfo.
        #expect(facts.physicalMemory > 0)
    }

    @Test(
        "mmap dtype preservation is limited to Gemma 4 JANG affine",
        arguments: [
            ("gemma4_unified", "jang_affine", true),
            ("gemma4_unified", "mxfp8", false),
            ("qwen3_5", "jang_affine", false),
        ])
    func gemma4JANGAffineMmapDtypePolicy(
        modelType: String,
        weightFormat: String,
        expected: Bool
    ) throws {
        let config = [
            "model_type": modelType,
            "weight_format": weightFormat,
        ]
        let dir = try Self.makeBundle(files: [
            ("config.json", try JSONSerialization.data(withJSONObject: config))
        ])
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(shouldPreserveGemma4JANGAffineMmapDtypes(modelDirectory: dir) == expected)
    }

    @Test("Qwen4Exp affine mmap preserves checkpoint quantization metadata")
    func qwen4ExpAffineMmapDtypePolicy() throws {
        let valid = try Self.makeBundle(files: [
            ("config.json", try JSONSerialization.data(withJSONObject: [
                "model_type": "qwen4_exp",
                "text_config": ["model_type": "qwen4_exp_text", "dtype": "bfloat16"],
                "quantization": ["group_size": 64, "bits": 8],
            ] as [String: Any]))
        ])
        let dense = try Self.makeBundle(files: [
            ("config.json", try JSONSerialization.data(withJSONObject: [
                "model_type": "qwen4_exp",
                "text_config": ["model_type": "qwen4_exp_text", "dtype": "bfloat16"],
            ] as [String: Any]))
        ])
        defer {
            try? FileManager.default.removeItem(at: valid)
            try? FileManager.default.removeItem(at: dense)
        }

        #expect(shouldPreserveQwen4ExpJANGAffineMmapDtypes(modelDirectory: valid))
        #expect(!shouldPreserveQwen4ExpJANGAffineMmapDtypes(modelDirectory: dense))
    }


    @Test("mmap dtype preservation requires validated pre-stacked affine DSV4")
    func dsv4PrestackedAffineMmapDtypePolicy() throws {
        let valid = try Self.makeDeepseekV4AffineBundle(
            layout: "prestacked_affine",
            indexData: try Self.deepseekV4AffinePrestackedIndex())
        let split = try Self.makeDeepseekV4AffineBundle(
            layout: nil,
            indexData: nil)
        let mixed = try Self.makeDeepseekV4AffineBundle(
            layout: "prestacked_affine",
            indexData: try Self.deepseekV4AffinePrestackedIndex(
                includeSplitExpert: true))
        defer {
            try? FileManager.default.removeItem(at: valid)
            try? FileManager.default.removeItem(at: split)
            try? FileManager.default.removeItem(at: mixed)
        }

        #expect(shouldPreserveDeepseekV4PrestackedAffineMmapDtypes(
            modelDirectory: valid))
        #expect(!shouldPreserveDeepseekV4PrestackedAffineMmapDtypes(
            modelDirectory: split))
        #expect(!shouldPreserveDeepseekV4PrestackedAffineMmapDtypes(
            modelDirectory: mixed))
    }

    // MARK: - Helpers

    /// Create a temp bundle directory pre-populated with the given
    /// (filename, bytes) entries. Caller must remove on cleanup.
    static func makeBundle(files: [(String, Data)]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("LoadConfigurationTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: dir, withIntermediateDirectories: true)
        for (name, data) in files {
            try data.write(to: dir.appendingPathComponent(name))
        }
        return dir
    }

    static func makeDeepseekV4AffineBundle(
        layout: String?,
        indexData: Data?
    ) throws -> URL {
        var config =
            [
                "model_type": "deepseek_v4",
                "weight_format": "affine",
                "num_hidden_layers": 43,
                "n_routed_experts": 256,
                "num_experts_per_tok": 6,
                "moe_intermediate_size": 2048,
            ] as [String: Any]
        var jang = ["weight_format": "affine"] as [String: Any]
        if let layout {
            config["routed_expert_layout"] = layout
            jang["routed_expert_layout"] = layout
        }

        var files = [
            ("config.json", try JSONSerialization.data(withJSONObject: config)),
            ("jang_config.json", try JSONSerialization.data(withJSONObject: jang)),
            ("model-00001-of-00001.safetensors", Data(count: 1024)),
        ]
        if let indexData {
            files.append(("model.safetensors.index.json", indexData))
        }
        return try makeBundle(files: files)
    }

    static func deepseekV4AffinePrestackedIndex(
        omitting omittedKey: String? = nil,
        includeSplitExpert: Bool = false
    ) throws -> Data {
        let shard = "model-00001-of-00001.safetensors"
        var weightMap = [String: String]()
        for layer in 0 ..< 43 {
            for projection in ["gate_proj", "down_proj", "up_proj"] {
                for suffix in ["weight", "scales", "biases"] {
                    let key =
                        "layers.\(layer).mlp.switch_mlp.\(projection).\(suffix)"
                    if key != omittedKey {
                        weightMap[key] = shard
                    }
                }
            }
        }
        if includeSplitExpert {
            weightMap["layers.0.ffn.experts.0.w1.weight"] = shard
        }
        return try JSONSerialization.data(withJSONObject: [
            "metadata": ["rebundled_layout": "prestacked-switch_mlp-affine"],
            "weight_map": weightMap,
        ])
    }
}

extension LoadBundleFacts {
    /// Tiny non-routed bundle that never trips the auto threshold.
    fileprivate static let tiny = LoadBundleFacts(
        totalSafetensorsBytes: 1024,
        isRouted: false,
        physicalMemory: 128 * 1024 * 1024 * 1024)
}

/// Run `block` with `name` set to `value` in the process environment,
/// restoring the prior value on return. Pass `value: nil` to assert
/// the variable is unset for the duration of the block.
@discardableResult
private func withEnvironmentValue<R>(
    _ name: String, _ value: String?, _ block: () -> R
) -> R {
    let prior = ProcessInfo.processInfo.environment[name]
    if let value {
        setenv(name, value, 1)
    } else {
        unsetenv(name)
    }
    defer {
        if let prior {
            setenv(name, prior, 1)
        } else {
            unsetenv(name)
        }
    }
    return block()
}

/// The Qwen4Exp n-gram table is read from SSD on demand; residency, materialization and the JANGH scheduling
/// allowance must size against the GPU-resident weights only (Allosaurus: 32.5 GB of an 88 GB bundle).
@Suite("Load facts separate SSD-resident n-gram tables")
struct LoadBundleFactsNGramTests {
    @Test("n-gram embedding shards are excluded from GPU-resident weight bytes")
    func ngramBytesExcluded() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("facts-ngram-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(#"{"model_type":"qwen4_exp"}"#.utf8).write(to: root.appendingPathComponent("config.json"))
        let header: [String: Any] = [
            "language_model.layers.0.ple.ngram_embedding.shards.0.weight":
                ["dtype": "U32", "shape": [1000], "data_offsets": [0, 4000]],
            "language_model.layers.0.ple.key_proj.weight": ["dtype": "F16", "shape": [500], "data_offsets": [4000, 5000]],
            "language_model.layers.0.mlp.gate.weight": ["dtype": "F16", "shape": [1000], "data_offsets": [5000, 7000]],
        ]
        let bytes = try JSONSerialization.data(withJSONObject: header)
        var length = UInt64(bytes.count).littleEndian
        var file = withUnsafeBytes(of: &length) { Data($0) }
        file.append(bytes)
        file.append(Data(count: 7000))
        try file.write(to: root.appendingPathComponent("model.safetensors"))

        let facts = LoadBundleFacts.inspect(bundleURL: root)
        #expect(facts.ssdResidentTableBytes == 4000)
        #expect(facts.totalSafetensorsBytes == UInt64(file.count))
        #expect(facts.gpuResidentWeightBytes == UInt64(file.count) - 4000)
    }

    @Test("invalid n-gram offsets cannot trap or subtract absent payload bytes",
        arguments: [[-1, 4], [Int.min, Int.max], [0, Int.max], [4, 3], [0, 17]])
    func invalidNGramOffsetsAreNotSubtracted(offsets: [Int]) throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("facts-ngram-invalid-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        // A valid sibling cannot establish that a malformed shard has a
        // trustworthy layout. Keep the entire shard in the resident estimate.
        let header: [String: Any] = [
            "language_model.layers.0.ple.ngram_embedding.shards.0.weight":
                ["dtype": "U32", "shape": [1], "data_offsets": offsets],
            "language_model.layers.0.ple.ngram_embedding.shards.1.weight":
                ["dtype": "U32", "shape": [1], "data_offsets": [12, 16]],
        ]
        let bytes = try JSONSerialization.data(withJSONObject: header)
        var length = UInt64(bytes.count).littleEndian
        var file = withUnsafeBytes(of: &length) { Data($0) }
        file.append(bytes)
        file.append(Data(count: 16))
        try file.write(to: root.appendingPathComponent("model.safetensors"))
        let facts = LoadBundleFacts.inspect(bundleURL: root)
        #expect(facts.ssdResidentTableBytes == 0)
        #expect(facts.gpuResidentWeightBytes == UInt64(file.count))
    }

    @Test("truncated n-gram payload remains in the conservative resident estimate")
    func truncatedNGramPayloadIsNotSubtracted() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("facts-ngram-short-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let header: [String: Any] = [
            "language_model.layers.0.ple.ngram_embedding.shards.0.weight":
                ["dtype": "U32", "shape": [4], "data_offsets": [0, 16]],
        ]
        let bytes = try JSONSerialization.data(withJSONObject: header)
        var length = UInt64(bytes.count).littleEndian
        var file = withUnsafeBytes(of: &length) { Data($0) }
        file.append(bytes)
        file.append(Data(count: 15))
        try file.write(to: root.appendingPathComponent("model.safetensors"))
        let facts = LoadBundleFacts.inspect(bundleURL: root)
        #expect(facts.ssdResidentTableBytes == 0)
        #expect(facts.gpuResidentWeightBytes == UInt64(file.count))
    }

    @Test("overlapping SSD table spans never reduce the resident estimate",
        arguments: [[[0, 64], [0, 64]], [[0, 48], [32, 64]]])
    func overlappingNGramSpansAreNotSubtracted(spans: [[Int]]) throws {
        let header: [String: Any] = [
            "model.layers.0.ple.ngram_embedding.first":
                ["dtype": "U8", "shape": [spans[0][1] - spans[0][0]], "data_offsets": spans[0]],
            "model.layers.1.ple.ngram_embedding.second":
                ["dtype": "U8", "shape": [spans[1][1] - spans[1][0]], "data_offsets": spans[1]],
        ]
        try assertInvalidTableSpansAreConservative(header)
    }

    @Test("an SSD descriptor cannot discount bytes aliased by compute weights")
    func computeAliasIsNotSubtracted() throws {
        try assertInvalidTableSpansAreConservative([
            "model.layers.0.ple.ngram_embedding.table":
                ["dtype": "U8", "shape": [64], "data_offsets": [0, 64]],
            "model.layers.0.mlp.weight":
                ["dtype": "U8", "shape": [64], "data_offsets": [0, 64]],
        ])
    }

    private func assertInvalidTableSpansAreConservative(_ header: [String: Any]) throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("facts-ngram-overlap-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let bytes = try JSONSerialization.data(withJSONObject: header)
        var length = UInt64(bytes.count).littleEndian
        var file = withUnsafeBytes(of: &length) { Data($0) }
        file.append(bytes)
        file.append(Data(count: 64))
        try file.write(to: root.appendingPathComponent("model.safetensors"))
        let facts = LoadBundleFacts.inspect(bundleURL: root)
        #expect(facts.ssdResidentTableBytes == 0)
        #expect(facts.gpuResidentWeightBytes == UInt64(file.count))
    }

    @Test("impossible SSD totals retain the full resident estimate",
        arguments: [UInt64(10), UInt64(11), UInt64.max])
    func invalidSSDTotalIsConservative(ssdBytes: UInt64) {
        var facts = LoadBundleFacts(totalSafetensorsBytes: 10, isRouted: false, physicalMemory: 100)
        facts.ssdResidentTableBytes = ssdBytes
        #expect(facts.gpuResidentWeightBytes == 10)
    }

    @Test("malformed compute descriptors cannot validate an SSD discount")
    func malformedComputeSpanIsConservative() throws {
        try assertInvalidTableSpansAreConservative([
            "model.layers.0.ple.ngram_embedding.table":
                ["dtype": "U8", "shape": [16], "data_offsets": [0, 16]],
            "model.layers.0.mlp.weight":
                ["dtype": "U8", "shape": [65], "data_offsets": [-1, 64]],
        ])
    }

    @Test("an unreadable sibling shard prevents a partial bundle discount")
    func unreadableSiblingKeepsEveryByteResident() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("facts-ngram-sibling-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let header = try JSONSerialization.data(withJSONObject: [
            "model.layers.0.ple.ngram_embedding.table":
                ["dtype": "U8", "shape": [64], "data_offsets": [0, 64]],
        ])
        var length = UInt64(header.count).littleEndian
        var shard = withUnsafeBytes(of: &length) { Data($0) }
        shard.append(header)
        shard.append(Data(count: 64))
        try shard.write(to: root.appendingPathComponent("model-00001-of-00002.safetensors"))
        try Data(count: 16).write(to: root.appendingPathComponent("model-00002-of-00002.safetensors"))
        let facts = LoadBundleFacts.inspect(bundleURL: root)
        #expect(facts.totalSafetensorsBytes == UInt64(shard.count + 16))
        #expect(facts.ssdResidentTableBytes == 0)
        #expect(facts.gpuResidentWeightBytes == UInt64(shard.count + 16))
    }

    @Test("bundles without an n-gram table keep every byte as weights")
    func noNGramTable() {
        var facts = LoadBundleFacts(totalSafetensorsBytes: 10, isRouted: false, physicalMemory: 100)
        #expect(facts.gpuResidentWeightBytes == 10)
        facts.ssdResidentTableBytes = 20
        #expect(facts.gpuResidentWeightBytes == 10)
    }
}
