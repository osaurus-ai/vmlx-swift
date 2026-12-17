// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Cmlx
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite("VMLX server runtime settings")
struct VMLXServerRuntimeSettingsTests {
    // Swift Testing can run outside the XCTest bundle that contains the Metal
    // resource. Explicit test-only path keeps the fixture independent of that runner.
    private static let metalFixture: Void = {
        if let path = ProcessInfo.processInfo.environment["VMLX_TEST_METALLIB_PATH"] {
            precondition(FileManager.default.isReadableFile(atPath: path))
            precondition(mlx_metal_set_metallib_path(path) == 0)
        }
    }()

    init() { _ = Self.metalFixture }

    @Test("explicit allocator maxima survive resident-family performance policy")
    func explicitAllocatorMaximumSurvivesResidentPolicy() {
        let gib = UInt64(1 << 30)
        for modelType in ["deepseek_v4", "glm5_next", "glm5_next_text"] {
            let facts = LoadBundleFacts(
                totalSafetensorsBytes: 95 * gib, isRouted: true,
                physicalMemory: 128 * gib, modelType: modelType,
                weightFormat: "affine", hasJangConfig: true,
                numRoutedExperts: 256, topK: 8)
            #expect(facts.requiresUncappedResidentPools)
            var settings = VMLXServerRuntimeSettings()
            let automatic = settings.resolvedMemorySafetyPlan(bundleFacts: facts)
            #expect(automatic.loadConfiguration.maxResidentBytes == .unlimited)
            settings.memorySafety.customAllocatorCacheBytes = 128 << 20
            let explicit = settings.resolvedMemorySafetyPlan(bundleFacts: facts)
            #expect(explicit.loadConfiguration.maxResidentBytes == .absolute(128 << 20))
            // The freed-buffer maximum does not throttle total MLX allocation.
            #expect(
                explicit.loadConfiguration.memoryLimit == automatic.loadConfiguration.memoryLimit)
        }
    }

    @Test("native MTP defaults to the family default on initialization and missing-mode decode")
    func sharedMTPDefaultsToFamilyDefaultAndPreservesExplicitChoices() throws {
        #expect(VMLXServerMTPSettings().mode == .familyDefault)
        #expect(
            try JSONDecoder().decode(VMLXServerMTPSettings.self, from: Data("{}".utf8)).mode
                == .familyDefault
        )
        for settings in [
            VMLXServerMTPSettings(mode: .off), .init(mode: .auto), .init(mode: .familyDefault),
            .init(mode: .forceOn, explicitDepth: 3),
        ] {
            #expect(
                try JSONDecoder().decode(
                    VMLXServerMTPSettings.self, from: JSONEncoder().encode(settings)) == settings)
        }
    }

    @Test("stored Off remains Off across schema migration")
    func mtpOffSurvivesSchemaMigration() {
        var legacy = VMLXServerRuntimeSettings(mtp: .init(mode: .off), schemaVersion: 4)
        legacy.migrateToCurrentSchema()
        #expect(legacy.mtp.mode == .off)
        #expect(legacy.schemaVersion == VMLXServerRuntimeSettings.contractVersion)
        var chosen = VMLXServerRuntimeSettings(mtp: .init(mode: .off), schemaVersion: 5)
        chosen.migrateToCurrentSchema()
        #expect(chosen.mtp.mode == .off)
        var explicitOn = VMLXServerRuntimeSettings(mtp: .init(mode: .auto), schemaVersion: 4)
        explicitOn.migrateToCurrentSchema()
        #expect(explicitOn.mtp.mode == .auto)
    }

    @Test("the family default launches Flash-Next only; explicit Adaptive keeps its contract")
    func familyDefaultLaunchesFlashNextOnly() {
        let flash = MTPBundleStatus(
            bundleHasMTP: true, configuredLayers: 1, tensorCount: 57, mode: .preservedEnabled,
            nativeMTPTuning: nil, measuredFamilyAutoDepth: 3)
        let flashConfig = Data(
            #"{"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}}"#.utf8)
        let defaults = VMLXServerRuntimeSettings()
        let flashLaunch = defaults.resolvedMTPLaunch(
            configData: flashConfig, jangConfig: nil, status: flash)
        #expect(flashLaunch.launchMode == .speculative)
        #expect(flashLaunch.recommendation?.depth == 3)

        let other = MTPBundleStatus(
            bundleHasMTP: true, configuredLayers: 1, tensorCount: 15, mode: .preservedEnabled)
        let otherConfig = Data(#"{"model_type": "qwen3_5"}"#.utf8)
        #expect(
            defaults.resolvedMTPLaunch(configData: otherConfig, jangConfig: nil, status: other)
                .launchMode == .off)

        var off = VMLXServerRuntimeSettings()
        off.mtp.mode = .off
        #expect(
            off.resolvedMTPLaunch(configData: flashConfig, jangConfig: nil, status: flash)
                .launchMode == .off)
    }

    @Test("known headless bundles do not advertise native-MTP activation")
    func familyDefaultExplainsAbsentHeadWithoutCreatingOne() {
        let settings = VMLXServerRuntimeSettings()
        let config = Data(#"{"model_type":"llama"}"#.utf8)
        let status = MTPBundleStatus()
        let launch = settings.resolvedMTPLaunch(configData: config, jangConfig: nil, status: status)
        #expect(launch.launchMode == .off)
        #expect(launch.recommendation == nil)
        #expect(launch.reason == "This bundle has no native MTP head or tensors.")
        #expect(settings.resolvedMTPDraftStrategy(configData: config, jangConfig: nil, status: status) == nil)
    }

    @Test("partial native-head evidence is distinct from an available opt-in", arguments: [
        "missing-tensors", "missing-layers", "incomplete-topology",
    ])
    func familyDefaultExplainsIncompleteHead(_ kind: String) {
        let status = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: kind == "missing-layers" ? 0 : 1,
            tensorCount: kind == "missing-tensors" ? 0 : 57,
            mode: .preservedEnabled,
            incompleteTopologyReason: kind == "incomplete-topology" ? "Missing fusion projection" : nil)
        let launch = VMLXServerRuntimeSettings().resolvedMTPLaunch(
            configData: nil, jangConfig: nil, status: status)
        #expect(launch.launchMode == .off)
        #expect(launch.recommendation == nil)
        #expect(launch.reason == "This bundle has incomplete native MTP head/tensor evidence.")
    }

    @Test("unknown and complete head evidence retain the family-default opt-in policy")
    func familyDefaultDoesNotInventMissingEvidence() {
        let complete = MTPBundleStatus(
            bundleHasMTP: true, configuredLayers: 1, tensorCount: 57, mode: .preservedEnabled)
        for status in [complete, nil] as [MTPBundleStatus?] {
            let launch = VMLXServerRuntimeSettings().resolvedMTPLaunch(
                configData: nil, jangConfig: nil, status: status)
            #expect(launch.launchMode == .off)
            #expect(launch.reason.contains("choose On (Adaptive)"))
        }
    }

    @Test("headless reason does not override explicit Off or unavailable explicit On")
    func explicitHeadlessModesKeepTheirPolicy() {
        for mode in [VMLXMTPServerMode.off, .forceOn] {
            var settings = VMLXServerRuntimeSettings()
            settings.mtp.mode = mode
            let launch = settings.resolvedMTPLaunch(
                configData: nil, jangConfig: nil, status: MTPBundleStatus())
            if mode == .off {
                #expect(launch.launchMode == .off)
                #expect(launch.reason == "MTP disabled by server settings.")
            } else {
                #expect(launch.launchMode == .blocked)
                #expect(launch.recommendation == nil)
            }
        }
    }

    @Test("Inkling detects a complete inline drafter and honors explicit Off")
    func inlineInklingDrafterDiscovery() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config = Data(
            #"{"model_type":"inkling2_loop","jangt":{"code":"v2_halfbits"},"mtp_config":{"num_hidden_layers":1}}"#
                .utf8)
        let legacy = Data(#"{"model_type":"inkling2_loop","mtp_config":{"num_hidden_layers":1}}"#.utf8)
        let shard = root.appendingPathComponent("model.safetensors")
        let names = [
            "fuse_weight", "mask_embed", "norm.weight", "markov_head.dflare_norm.weight",
            "markov_head.markov_w1.weight", "markov_head.rnn_proj.weight", "markov_head.rnn_proj.bias",
            "markov_head.hidden_out.weight", "markov_head.hidden_out.bias",
            "layers.0.dflare_norm.weight", "layers.0.input_layernorm.weight",
            "layers.0.post_attention_layernorm.weight",
            "layers.0.mlp.gate_proj.weight", "layers.0.mlp.up_proj.weight", "layers.0.mlp.down_proj.weight",
            "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight", "layers.0.self_attn.o_proj.weight",
            "layers.0.self_attn.k_proj_ctx.weight", "layers.0.self_attn.v_proj_ctx.weight",
            "layers.0.self_attn.q_norm.weight", "layers.0.self_attn.k_norm.weight",
            "layers.0.self_attn.k_norm_ctx.weight",
        ].map { "mtp_drafter.\($0)" }
        func writeShard(_ tensorNames: [String]) throws {
            let header = Dictionary(uniqueKeysWithValues: tensorNames.enumerated().map { index, name in
                (name, ["dtype": "BF16", "shape": [1], "data_offsets": [index * 2, (index + 1) * 2]] as [String: Any])
            })
            let data = try JSONSerialization.data(withJSONObject: header)
            var size = UInt64(data.count).littleEndian
            var file = withUnsafeBytes(of: &size) { Data($0) }
            file.append(data)
            file.append(Data(count: tensorNames.count * 2))
            try file.write(to: shard)
        }

        var settings = VMLXServerRuntimeSettings()
        try writeShard(names)
        #expect(settings.bundledDSparkDrafter(configData: legacy, bundleDirectory: root, environment: [:]) == nil)
        #expect(settings.bundledDSparkDrafter(configData: config, bundleDirectory: root, environment: [:]) == root)
        #expect(settings.resolvedMTPDraftStrategy(
            configData: config, jangConfig: nil, status: nil, bundleDirectory: root)?.usesDSpark == true)
        settings.mtp.mode = .off
        #expect(settings.bundledDSparkDrafter(configData: config, bundleDirectory: root, environment: [:]) == nil)
        settings.mtp.mode = .auto
        try writeShard(Array(names.dropLast()))
        #expect(settings.bundledDSparkDrafter(configData: config, bundleDirectory: root, environment: [:]) == nil)
    }

    @Test("a bundled dflash2 drafter is used unless speculation is switched off")
    func bundledDFlash2DrafterDiscovery() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("bundled-dflash2-\(UUID().uuidString)")
        let drafter = root.appendingPathComponent("dflash2")
        try FileManager.default.createDirectory(at: drafter, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let drafterConfig = #"""
            {"architectures": ["DFlash2DraftModel"], "vocab_size": 248320, "hidden_size":5120, "num_target_layers": 64, "num_hidden_layers":1, "num_attention_heads":40, "num_key_value_heads":8, "head_dim":128, "intermediate_size":64,
             "dflash_config": {"block_size": 8, "target_layer_ids": [5, 19, 33, 47, 61],
             "mask_token_id": 248070, "selector_rank": 256, "selector_top_k": 16, "conv_kernel_size": 2, "conv_group_size":16}}
            """#
        try Data(drafterConfig.utf8).write(to: drafter.appendingPathComponent("config.json"))
        let shapes = try DFlash2ArtifactMetadata.requiredShapes(
            configData: Data(drafterConfig.utf8))
        var offset = 0
        var header: [String: Any] = [:]
        for (name, shape) in shapes {
            let end = offset + shape.reduce(2, *)
            header[name] = ["dtype": "BF16", "shape": shape, "data_offsets": [offset, end]]
            offset = end
        }
        let bytes = try JSONSerialization.data(withJSONObject: header)
        var length = UInt64(bytes.count).littleEndian
        var file = withUnsafeBytes(of: &length) { Data($0) }
        file.append(bytes)
        let url = drafter.appendingPathComponent("model.safetensors")
        try file.write(to: url)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: UInt64(file.count + offset))
        try handle.close()
        let targetConfig = Data(
            #"{"model_type": "qwen3_5", "text_config": {"vocab_size": 248320, "hidden_size":5120, "num_hidden_layers": 64}}"#
                .utf8)
        guard VMLXDFlash2DrafterInfo.read(at: drafter) != nil else {
            Issue.record(
                "fixture is not recognised as a DFlash 2 drafter; update it to the reader's discriminator"
            )
            return
        }
        let defaults = VMLXServerRuntimeSettings()
        #expect(
            defaults.resolvedDFlash2Selection(configData: targetConfig, bundleDirectory: root)
                != nil)
        #expect(defaults.resolvedMTPDraftStrategy(
            configData: targetConfig, jangConfig: nil, status: MTPBundleStatus(), bundleDirectory: root
        )?.usesDFlash2 == true, "The native-head explanation cannot disable a valid independent drafter")
        var off = defaults
        off.mtp.mode = .off
        #expect(
            off.resolvedDFlash2Selection(configData: targetConfig, bundleDirectory: root) == nil)
        #expect(
            defaults.resolvedDFlash2Selection(configData: targetConfig, bundleDirectory: nil) == nil
        )
        // Weights decide: a fitting drafter folder is used whatever jang_config.json stamps.
        try Data(#"{"speculative": {"method": "dflash2", "default": false}}"#.utf8)
            .write(to: root.appendingPathComponent("jang_config.json"))
        #expect(
            defaults.resolvedDFlash2Selection(configData: targetConfig, bundleDirectory: root)
                != nil)
    }

    @Test("selection capability shares the launch policy across architecture aliases")
    func selectionCapabilityMatchesLaunchPolicy() {
        for type in ["qwen4_exp", "qwen3_5", "qwen3_5_moe", "qwen3_6_moe_text", "qwen35", "nemotron_h"] {
            for config in [
                "{\"model_type\":\"\(type)\"}",
                "{\"model_type\":\"vlm\",\"text_config\":{\"model_type\":\"\(type)\"}}",
            ] {
                #expect(NativeMTPAutoDecodePolicy.supportsModel(configData: Data(config.utf8)))
            }
        }
        for config in ["{}", "bad", #"{"model_type":"glm5_next","name":"qwen4_exp"}"#] {
            #expect(!NativeMTPAutoDecodePolicy.supportsModel(configData: Data(config.utf8)))
        }
    }

    @Test("explicit Off prevents native MTP launch without changing capability")
    func explicitOffPreventsNativeMTPLaunch() {
        for type in ["qwen4_exp", "qwen3_5"] {
            let config = Data("{\"model_type\":\"\(type)\",\"mtp_num_hidden_layers\":1}".utf8)
            let status = MTPBundleStatus(
                bundleHasMTP: true, configuredLayers: 1, tensorCount: 57,
                mode: .preservedEnabled, measuredFamilyAutoDepth: 3)
            // The shipped default is `.familyDefault` (on for Flash-Next); Off must still switch it off.
            var settings = VMLXServerRuntimeSettings()
            settings.mtp.mode = .off
            var base = LoadConfiguration.default
            base.nativeMTP = true
            #expect(settings.resolvedMTPLaunch(
                configData: config, jangConfig: nil, status: status).launchMode == .off)
            #expect(settings.resolvedMTPDraftStrategy(
                configData: config, jangConfig: nil, status: status) == nil)
            #expect(!settings.resolvedLoadConfiguration(
                base: base, configData: config, jangConfig: nil, status: status).nativeMTP)
            #expect(status.bundleHasMTP)
        }
    }

    @Test("defaults preserve engine and bundle sampling decisions")
    func defaultsPreserveEngineAndBundleSamplingDecisions() {
        let settings = VMLXServerRuntimeSettings()

        #expect(settings.network.host == "127.0.0.1")
        #expect(settings.concurrency.continuousBatching)
        #expect(settings.cache.prefix.enabled)
        #expect(!settings.cache.pagedKV.enabled)
        #expect(settings.cache.blockDisk.enabled)
        #expect(settings.cache.legacyDisk.enabled == false)
        #expect(settings.cache.liveKVCodec == .engineSelected)
        #expect(settings.cache.enableSSMReDerive)
        #expect(settings.cache.defaultMaxKVSize == nil)
        #expect(settings.cache.longPromptMultiplier == 2.0)
        #expect(settings.cache.defaultKVMode == .affine(bits: 8, groupSize: 64))
        #expect(settings.generation.temperature == nil)
        #expect(settings.generation.topP == nil)
        #expect(settings.generation.topK == nil)
        #expect(settings.generation.minP == nil)
        #expect(settings.generation.repetitionPenalty == nil)
        #expect(settings.mtp.mode == .familyDefault)
        #expect(settings.mtp.keepDraftCacheSeparate)
        #expect(settings.mtp.acceptedTokensOnlyEnterBaseCache)
        #expect(settings.effectivePerformance.deepseekV4ActivationQAT == false)
    }

    @Test("Osaurus production preset preserves memory and MTP resolution")
    func osaurusProductionPresetPreservesMemoryAndMTPResolution() {
        let settings = VMLXServerRuntimeSettings()

        let resolved = settings.resolvedLoadConfiguration(
            base: .osaurusProduction,
            configData: nil,
            jangConfig: nil,
            status: nil)

        #expect(resolved.maxResidentBytes == .default)
        #expect(resolved.memoryLimit == .default)
        #expect(!resolved.useMmapSafetensors)
        #expect(!resolved.nativeMTP)
        #expect(resolved.deepseekV4ActivationQAT == false)
    }

    @Test("DSV4 activation QAT setting reaches the resolved load configuration")
    func dsv4ActivationQATSettingReachesLoadConfiguration() {
        var settings = VMLXServerRuntimeSettings()
        settings.performance = VMLXServerPerformanceSettings(
            deepseekV4ActivationQAT: true)

        let resolved = settings.resolvedLoadConfiguration(
            base: .osaurusProduction,
            configData: nil,
            jangConfig: nil,
            status: nil)

        #expect(resolved.deepseekV4ActivationQAT == true)

        let memoryPlan = settings.resolvedMemorySafetyPlan(
            baseLoadConfiguration: .osaurusProduction)
        #expect(memoryPlan.loadConfiguration.deepseekV4ActivationQAT == true)
    }

    @Test("old performance JSON defaults DSV4 activation QAT off")
    func oldPerformanceJSONDefaultsDSV4ActivationQATOff() throws {
        let data = Data(
            #"{"tiedHeadCodec":"fp16_passthrough","compiledDecode":false}"#.utf8)
        let decoded = try JSONDecoder().decode(
            VMLXServerPerformanceSettings.self, from: data)

        #expect(decoded.deepseekV4ActivationQAT == false)
    }

    @Test("tool parser settings resolve into model configuration overrides")
    func toolParserSettingsResolveIntoModelConfigurationOverrides() {
        var settings = VMLXServerRuntimeSettings()
        settings.tools.toolParserOverride = "qwen3_6"
        settings.tools.reasoningParserOverride = "off"

        let base = ModelConfiguration(
            directory: URL(fileURLWithPath: "/tmp/qwen36"),
            toolCallFormat: .json,
            reasoningParserName: "qwen3_6")

        let resolved = settings.resolvedModelConfiguration(base: base)

        #expect(resolved.toolCallFormat == .xmlFunction)
        #expect(resolved.reasoningParserName == "none")
    }

    @Test("local load configuration entrypoint preserves caller model configuration")
    func localLoadConfigurationEntrypointPreservesCallerModelConfiguration() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: repoRoot.appending(path: "Libraries/MLXLMCommon/ModelFactory.swift"),
            encoding: .utf8)

        #expect(source.contains("configuration: ModelConfiguration,"))
        #expect(source.contains("loadConfiguration: LoadConfiguration"))
        #expect(source.contains("try await $0.load("))
        #expect(source.contains("configuration: configuration"))
    }

    @Test("paged cache rejects legacy disk cache conflict")
    func pagedCacheRejectsLegacyDiskCacheConflict() {
        var settings = VMLXServerRuntimeSettings()
        settings.cache.pagedKV.enabled = true
        settings.cache.legacyDisk.enabled = true

        let issues = settings.validationIssues()
        #expect(issues.contains {
            $0.severity == .error && $0.field == "cache.legacyDisk.enabled"
        })
    }

    @Test("bundle generation config applies before server overrides")
    func bundleGenerationConfigAppliesBeforeServerOverrides() {
        var settings = VMLXServerRuntimeSettings()
        settings.generation.temperature = 0.2
        settings.generation.topK = 17

        let bundle = GenerationConfigFile(
            maxNewTokens: 99,
            temperature: 0.7,
            topP: 0.85,
            topK: 40,
            minP: 0.05,
            repetitionPenalty: 1.08,
            doSample: true)
        let fallback = GenerateParameters(
            maxTokens: 11,
            temperature: 0.6,
            topP: 1.0,
            topK: 0,
            minP: 0.0,
            repetitionPenalty: nil)

        let params = settings.resolvedGenerateParameters(
            generationConfig: bundle,
            fallback: fallback)

        #expect(params.maxTokens == 99)
        #expect(params.temperature == 0.2)
        #expect(params.topP == 0.85)
        #expect(params.topK == 17)
        #expect(params.minP == 0.05)
        #expect(params.repetitionPenalty == 1.08)
    }

    @Test("bundle top-k reaches speculative sampler probabilities")
    func bundleTopKReachesSpeculativeSamplerProbabilities() {
        FocusedMLXTestSupport.withLock {
            let settings = VMLXServerRuntimeSettings()
            let bundle = GenerationConfigFile(
                temperature: 1.0,
                topP: 1.0,
                topK: 2,
                minP: 0.0,
                doSample: true)
            let params = settings.resolvedGenerateParameters(generationConfig: bundle)
            let sampler = SpeculativeSamplingController(parameters: params)
            let logits =
                MLXArray([0.0 as Float, 4.0 as Float, 3.0 as Float, 1.0 as Float])[.newAxis, .ellipsis]

            let probabilities = sampler.probabilities(logits: logits)[0].asArray(Float.self)

            #expect(abs(probabilities[0]) < 1e-6)
            #expect(probabilities[1] > 0)
            #expect(probabilities[2] > 0)
            #expect(abs(probabilities[3]) < 1e-6)
            #expect(abs(probabilities.reduce(0, +) - 1) < 1e-5)
        }
    }

    @Test("nil server sampling fields do not add fake guards")
    func nilServerSamplingFieldsDoNotAddFakeGuards() {
        let settings = VMLXServerRuntimeSettings()
        let bundle = GenerationConfigFile(doSample: false)
        let fallback = GenerateParameters(
            maxTokens: 32,
            temperature: 0.6,
            topP: 1.0,
            topK: 0,
            minP: 0.0,
            repetitionPenalty: nil)

        let params = settings.resolvedGenerateParameters(
            generationConfig: bundle,
            fallback: fallback)

        #expect(params.maxTokens == 32)
        #expect(params.temperature == 0)
        #expect(params.topP == 1.0)
        #expect(params.topK == 0)
        #expect(params.minP == 0.0)
        #expect(params.repetitionPenalty == nil)
    }

    @Test("VLM JANG load uses quantization container, not deprecated alias")
    func vlmJangLoadUsesQuantizationContainer() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let source = try String(
            contentsOf: repoRoot.appending(path: "Libraries/MLXVLM/VLMModelFactory.swift"),
            encoding: .utf8)

        #expect(source.contains("baseConfig.quantizationContainer?.quantization"))
        #expect(!source.contains("baseConfig.quantization : nil"))
    }

    @Test("MTP auto helper requires bundle tuning file")
    func mtpAutoHelperRequiresBundleTuningFile() {
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.mode = .auto
        let missingTuning = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 4,
            tensorCount: 31,
            mode: .preservedEnabled)
        let tuned = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 4,
            tensorCount: 31,
            mode: .preservedEnabled,
            nativeMTPTuning: NativeMTPTuning(
                bestDepth: 3,
                validated: true,
                outputEquivalent: true,
                artifact: "docs/internal/release-gates/qwen-depth3/result.json",
                baselineTokensPerSecond: 24.0,
                bestTokensPerSecond: 36.0,
                speedupVsBaseline: 1.5))

        #expect(settings.effectiveMTPLaunchMode(for: missingTuning) == .off)
        #expect(settings.effectiveMTPLaunchMode(for: tuned) == .speculative)
        #expect(settings.validationIssues(mtpStatus: tuned).isEmpty)
    }

    @Test("server runtime explicit Auto launches tuned native MTP bundles")
    func serverRuntimeExplicitAutoLaunchesTunedNativeMTPBundles() {
        let config = """
        {
          "model_type": "qwen3_vl",
          "text_config": { "model_type": "qwen3_5", "mtp_num_hidden_layers": 1 },
          "quantization": { "mode": "mxfp8", "bits": 8 }
        }
        """.data(using: .utf8)!
        let tuned = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 1,
            tensorCount: 31,
            visionTensorCount: 333,
            mode: .preservedEnabled,
            nativeMTPTuning: NativeMTPTuning(
                bestDepth: 3,
                validated: true,
                outputEquivalent: true,
                artifact: "docs/internal/release-gates/qwen-depth3/result.json",
                baselineTokensPerSecond: 24.0,
                bestTokensPerSecond: 36.0,
                speedupVsBaseline: 1.5,
                quantizationMode: "mxfp8",
                quantizationBits: 8))
        let settings = VMLXServerRuntimeSettings(mtp: .init(mode: .auto))

        let launch = settings.resolvedMTPLaunch(
            configData: config,
            jangConfig: nil,
            status: tuned)
        let loadConfiguration = settings.resolvedLoadConfiguration(
            base: .default,
            configData: config,
            jangConfig: nil,
            status: tuned)

        #expect(settings.mtp.mode == .auto)
        #expect(launch.launchMode == .speculative)
        #expect(loadConfiguration.nativeMTP)
        if case .nativeMTP(depth: let depth, verifierMode: let verifierMode)? = settings.resolvedMTPDraftStrategy(
            configData: config,
            jangConfig: nil,
            status: tuned)
        {
            #expect(depth == 3)
            // A silent artifact must yield NO verifier mode: the iterator picks
            // input_capture_staged itself when staged-capable, and the old
            // "chunk_lazy_repair" filler overrode that and collapsed acceptance.
            #expect(verifierMode == nil)
        } else {
            Issue.record("Default server settings should auto-resolve tuned native MTP")
        }
    }

    @Test("server runtime Auto starts measured Qwen3.8 Flash-Next family at D3")
    func serverRuntimeAutoStartsMeasuredFlashNextAtD3() {
        let config = """
        {
          "model_type": "qwen4_exp",
          "mtp_num_hidden_layers": 1,
          "quantization": { "bits": 4, "group_size": 64 }
        }
        """.data(using: .utf8)!
        let status = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 1,
            tensorCount: 57,
            mode: .preservedEnabled,
            measuredFamilyAutoDepth: 3)
        let settings = VMLXServerRuntimeSettings(mtp: .init(mode: .auto))

        let launch = settings.resolvedMTPLaunch(
            configData: config,
            jangConfig: nil,
            status: status)
        let loadConfiguration = settings.resolvedLoadConfiguration(
            base: .default,
            configData: config,
            jangConfig: nil,
            status: status)

        #expect(settings.mtp.mode == .auto)
        #expect(settings.validationIssues(
            configData: config,
            jangConfig: nil,
            mtpStatus: status).isEmpty)
        #expect(settings.effectiveMTPLaunchMode(for: status) == .speculative)
        #expect(launch.launchMode == .speculative)
        #expect(launch.recommendation?.depth == 3)
        #expect(loadConfiguration.nativeMTP)
        if case .nativeMTP(depth: let depth, verifierMode: let verifierMode)? = settings.resolvedMTPDraftStrategy(
            configData: config,
            jangConfig: nil,
            status: status)
        {
            #expect(depth == 3)
            #expect(verifierMode == nil)
        } else {
            Issue.record("Default server settings should resolve Flash-Next Auto to native MTP D3")
        }
    }

    @Test("server Auto supersedes only the frozen Qwen3.8 4M pre-parity block")
    func serverRuntimeAutoSupersedesLegacyFlashNextQ4Block() {
        let config = """
        {
          "model_type": "qwen4_exp",
          "mtp_num_hidden_layers": 1,
          "quantization": { "bits": 4, "group_size": 64 }
        }
        """.data(using: .utf8)!
        let status = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 1,
            tensorCount: 57,
            mode: .preservedEnabled,
            nativeMTPTuning: NativeMTPTuning(
                validated: true,
                outputEquivalent: false,
                blocked: true,
                artifact: "measured on JANG_4M-aligned (identical tensors), binary commit 447a6a2b",
                baselineTokensPerSecond: 39.1,
                bestTokensPerSecond: 27.1,
                speedupVsBaseline: 0.69,
                quantizationBits: 4,
                modelTypes: ["qwen4_exp", "qwen4_exp_text"],
                note: "MTP net slowdown: verifier cannot use the decode-only fused MoE kernel.",
                reason: "measured slower than AR at all depths"),
            // The legacy exception is keyed to the complete mixed topology,
            // not the marketing label or a bare default bits=4.
            quantizationFingerprint:
                "default=8x64;all=3x32:96,4x32:32,4x64:157,8x64:519;"
                + "mtp=4x64:13;expert=4x64:144;ple=3x32:96,4x32:32,8x64:2",
            measuredFamilyAutoDepth: 3)
        let settings = VMLXServerRuntimeSettings(mtp: .init(mode: .auto))

        #expect(settings.resolvedMTPLaunch(
            configData: config,
            jangConfig: nil,
            status: status).recommendation?.depth == 3)
        #expect(settings.resolvedLoadConfiguration(
            base: .default,
            configData: config,
            jangConfig: nil,
            status: status).nativeMTP)
        if case .nativeMTP(depth: let depth, verifierMode: let verifierMode)? =
            settings.resolvedMTPDraftStrategy(
                configData: config,
                jangConfig: nil,
                status: status)
        {
            #expect(depth == 3)
            #expect(verifierMode == nil)
        } else {
            Issue.record("Legacy 4M sidecar should resolve server Auto to native MTP D3")
        }
    }

    @Test("MTP force-on requires complete tensor evidence and tuning")
    func mtpForceOnRequiresCompleteTensorEvidenceAndTuning() {
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.mode = .forceOn
        let tensorProven = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 4,
            tensorCount: 31,
            mode: .preservedEnabled)
        let tuned = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 4,
            tensorCount: 31,
            mode: .preservedEnabled,
            nativeMTPTuning: NativeMTPTuning(
                bestDepth: 3,
                validated: true,
                outputEquivalent: true,
                artifact: "docs/internal/release-gates/qwen-depth3/result.json",
                baselineTokensPerSecond: 24.0,
                bestTokensPerSecond: 36.0,
                speedupVsBaseline: 1.5))
        let metadataOnly = MTPBundleStatus(
            bundleHasMTP: false,
            configuredLayers: 4,
            tensorCount: 0,
            mode: .metadataOnlyMissingWeights)

        #expect(settings.effectiveMTPLaunchMode(for: metadataOnly) == .blocked)
        #expect(settings.validationIssues(mtpStatus: metadataOnly).contains {
            $0.severity == .error && $0.field == "mtp.mode"
        })
        #expect(settings.effectiveMTPLaunchMode(for: tensorProven) == .blocked)
        #expect(settings.validationIssues(mtpStatus: tensorProven).contains {
            $0.severity == .error && $0.field == "mtp.mode"
        })
        #expect(settings.effectiveMTPLaunchMode(for: tuned) == .speculative)
        #expect(settings.validationIssues(mtpStatus: tuned).isEmpty)
    }

    @Test("MTP cache boundary settings are not optional")
    func mtpCacheBoundarySettingsAreNotOptional() {
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.keepDraftCacheSeparate = false
        settings.mtp.acceptedTokensOnlyEnterBaseCache = false

        let fields = Set(settings.validationIssues().map(\.field))

        #expect(fields.contains("mtp.keepDraftCacheSeparate"))
        #expect(fields.contains("mtp.acceptedTokensOnlyEnterBaseCache"))
    }

    @Test("MTP launch resolution uses config policy and draft limit")
    func mtpLaunchResolutionUsesConfigPolicyAndDraftLimit() {
        let config = """
        {
          "model_type": "qwen3_5_moe",
          "text_config": { "model_type": "qwen3_5_moe_text", "mtp_num_hidden_layers": 1 },
          "quantization": { "mode": "mxfp8", "bits": 8 }
        }
        """.data(using: .utf8)!
        let verified = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 1,
            tensorCount: 31,
            mode: .speculativeVerified,
            nativeMTPTuning: NativeMTPTuning(
                bestDepth: 3,
                validated: true,
                outputEquivalent: true,
                artifact: "docs/internal/release-gates/qwen-depth3/result.json",
                baselineTokensPerSecond: 24.0,
                bestTokensPerSecond: 36.0,
                speedupVsBaseline: 1.5,
                quantizationMode: "mxfp8",
                quantizationBits: 8))
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.mode = .auto
        settings.mtp.draftTokenLimit = 2

        let launch = settings.resolvedMTPLaunch(
            configData: config,
            jangConfig: nil,
            status: verified)

        #expect(launch.launchMode == .speculative)
        #expect(launch.recommendation?.depth == 2)
        #expect(launch.recommendation?.verifierMode == nil)
        #expect(launch.recommendation?.evidence.contains("server_draft_token_limit=2") == true)
        if case .nativeMTP(depth: let depth, verifierMode: let verifierMode)? = settings.resolvedMTPDraftStrategy(
            configData: config,
            jangConfig: nil,
            status: verified)
        {
            #expect(depth == 2)
            // A silent artifact must yield NO verifier mode: the iterator picks
            // input_capture_staged itself when staged-capable, and the old
            // "chunk_lazy_repair" filler overrode that and collapsed acceptance.
            #expect(verifierMode == nil)
        } else {
            Issue.record("Resolved MTP draft strategy did not carry the capped native depth")
        }
    }

    @Test("MXFP8 MTP launch requires quantization-matched tuning")
    func mxfp8MTPLaunchRequiresQuantizationMatchedTuning() {
        let config = """
        {
          "model_type": "qwen3_5_moe",
          "text_config": { "model_type": "qwen3_5_moe_text", "mtp_num_hidden_layers": 1 },
          "quantization": { "mode": "mxfp8", "bits": 8 }
        }
        """.data(using: .utf8)!
        let genericTuning = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 1,
            tensorCount: 31,
            mode: .speculativeVerified,
            nativeMTPTuning: NativeMTPTuning(
                bestDepth: 3,
                validated: true,
                outputEquivalent: true,
                artifact: "docs/internal/release-gates/qwen-depth3/result.json",
                baselineTokensPerSecond: 24.0,
                bestTokensPerSecond: 36.0,
                speedupVsBaseline: 1.5))
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.mode = .forceOn

        let launch = settings.resolvedMTPLaunch(
            configData: config,
            jangConfig: nil,
            status: genericTuning)

        #expect(launch.launchMode == .blocked)
        #expect(launch.recommendation == nil)
        #expect(launch.reason.contains("quantization_mode=mxfp8"))
        #expect(settings.validationIssues(
            configData: config,
            jangConfig: nil,
            mtpStatus: genericTuning).contains {
                $0.severity == .error
                    && $0.field == "mtp.mode"
                    && $0.message.contains("quantization_mode=mxfp8")
            })
    }

    @Test("tensor-proven Qwen MTP auto-launch resolves D3 load and draft settings")
    func tensorProvenQwenMTPAutoLaunchResolvesD3LoadAndDraftSettings() {
        let config = """
        {
          "model_type": "qwen3_vl",
          "text_config": { "model_type": "qwen3_5_moe_text", "mtp_num_hidden_layers": 1 },
          "quantization": { "mode": "mxfp4", "bits": 4 }
        }
        """.data(using: .utf8)!
        let preserved = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 1,
            tensorCount: 42,
            visionTensorCount: 333,
            mode: .preservedEnabled,
            nativeMTPTuning: NativeMTPTuning(
                bestDepth: 3,
                validated: true,
                outputEquivalent: true,
                artifact: "docs/internal/release-gates/qwen-depth3/result.json",
                baselineTokensPerSecond: 24.0,
                bestTokensPerSecond: 36.0,
                speedupVsBaseline: 1.5))
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.mode = .auto

        let candidate = NativeMTPAutoDecodePolicy.recommendation(
            configData: config,
            jangConfig: nil,
            status: preserved,
            requireVerifiedRuntime: false)
        let launch = settings.resolvedMTPLaunch(
            configData: config,
            jangConfig: nil,
            status: preserved)
        let loadConfiguration = settings.resolvedLoadConfiguration(
            base: .off,
            configData: config,
            jangConfig: nil,
            status: preserved)

        #expect(candidate?.depth == 3)
        #expect(candidate?.verifierMode == nil)
        #expect(settings.effectiveMTPLaunchMode(for: preserved) == .speculative)
        #expect(launch.launchMode == .speculative)
        #expect(loadConfiguration.nativeMTP)
        if case .nativeMTP(depth: let depth, verifierMode: let verifierMode)? = settings.resolvedMTPDraftStrategy(
            configData: config,
            jangConfig: nil,
            status: preserved)
        {
            #expect(depth == 3)
            // A silent artifact must yield NO verifier mode: the iterator picks
            // input_capture_staged itself when staged-capable, and the old
            // "chunk_lazy_repair" filler overrode that and collapsed acceptance.
            #expect(verifierMode == nil)
        } else {
            Issue.record("Tensor-proven Qwen MTP should resolve a native-MTP draft strategy")
        }
        #expect(settings.validationIssues(
            configData: config,
            jangConfig: nil,
            mtpStatus: preserved).isEmpty)
    }

    @Test("MTP launch resolution blocks unsupported verified profiles")
    func mtpLaunchResolutionBlocksUnsupportedVerifiedProfiles() {
        let config = """
        {
          "model_type": "qwen3_5_moe",
          "text_config": { "model_type": "qwen3_5_moe_text", "mtp_num_hidden_layers": 1 },
          "quantization": { "mode": "affine", "bits": 2 }
        }
        """.data(using: .utf8)!
        let verified = MTPBundleStatus(
            bundleHasMTP: true,
            configuredLayers: 1,
            tensorCount: 44,
            mode: .speculativeVerified)
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.mode = .forceOn

        let launch = settings.resolvedMTPLaunch(
            configData: config,
            jangConfig: JangConfig(
                quantization: JangQuantization(
                    method: "jang",
                    profile: "JANG_2K",
                    targetBits: 2,
                    actualBits: 2,
                    bitWidthsUsed: [2, 3, 6, 8]),
                sourceModel: JangSourceModel(architecture: "qwen3_5_moe"),
                architecture: JangArchitecture(hasMoE: true)),
            status: verified)

        #expect(settings.effectiveMTPLaunchMode(for: verified) == .blocked)
        #expect(launch.launchMode == .blocked)
        #expect(launch.recommendation == nil)
        #expect(settings.validationIssues(
            configData: config,
            jangConfig: JangConfig(
                quantization: JangQuantization(
                    method: "jang",
                    profile: "JANG_2K",
                    targetBits: 2,
                    actualBits: 2,
                    bitWidthsUsed: [2, 3, 6, 8]),
                sourceModel: JangSourceModel(architecture: "qwen3_5_moe"),
                architecture: JangArchitecture(hasMoE: true)),
            mtpStatus: verified).contains {
                $0.severity == .error && $0.field == "mtp.mode"
            })
        if settings.resolvedMTPDraftStrategy(
            configData: config,
            jangConfig: nil,
            status: verified) != nil {
            Issue.record("Unsupported verified JANG_2K profile should not resolve a native-MTP draft strategy")
        }
    }

    @Test("invalid sampling and sleep values report issues instead of clamping")
    func invalidSamplingAndSleepValuesReportIssuesInsteadOfClamping() {
        var settings = VMLXServerRuntimeSettings()
        settings.power.lightSleepAfterSeconds = 30
        settings.power.deepSleepAfterSeconds = 10
        settings.generation.temperature = -1
        settings.generation.topP = 1.5
        settings.generation.repetitionPenalty = 0
        settings.mtp.draftTokenLimit = 0

        let fields = Set(settings.validationIssues().map(\.field))
        #expect(fields.contains("power.deepSleepAfterSeconds"))
        #expect(fields.contains("generation.temperature"))
        #expect(fields.contains("generation.topP"))
        #expect(fields.contains("generation.repetitionPenalty"))
        #expect(fields.contains("mtp.draftTokenLimit"))
    }

    @Test("nonpositive sleep timers report issues instead of clamping")
    func nonpositiveSleepTimersReportIssuesInsteadOfClamping() {
        var settings = VMLXServerRuntimeSettings()
        settings.power.lightSleepAfterSeconds = -1
        settings.power.deepSleepAfterSeconds = 0

        let fields = Set(settings.validationIssues().map(\.field))

        #expect(fields.contains("power.lightSleepAfterSeconds"))
        #expect(fields.contains("power.deepSleepAfterSeconds"))
    }

    @Test("request validation rejects multimodal force-off lanes")
    func requestValidationRejectsMultimodalForceOffLanes() throws {
        var settings = VMLXServerRuntimeSettings()
        settings.multimodal.vlmMode = .forceOff
        let snapshot = ModelRuntimeCapabilitySnapshot(
            configuration: ModelConfiguration(directory: URL(fileURLWithPath: "/tmp/private/omni")),
            capabilities: JangCapabilities(
                supportsText: true,
                supportsVision: true,
                supportsVideo: true,
                supportsAudio: true,
                family: "nemotron_h_omni",
                modality: "omni"))
        let request = ModelRuntimeCapabilityRequest(
            modalities: [.text, .vision, .video, .audio])

        let result = settings.validateRequest(request, capabilitySnapshot: snapshot)

        #expect(!result.allowed)
        #expect(result.issues.map(\.code) == [
            "server_modality_disabled",
            "server_modality_disabled",
            "server_modality_disabled",
        ])
        #expect(result.issues.map(\.modality) == [.vision, .video, .audio])
        #expect(result.issues.first?.redactedLogFields["field"] == "multimodal.vlmMode")
        let encoded = String(decoding: try JSONEncoder().encode(result), as: UTF8.self)
        #expect(!encoded.contains("/tmp/private"))
        #expect(!encoded.contains("omni"))
    }

    @Test("request validation rejects disabled audio and video lanes")
    func requestValidationRejectsDisabledAudioAndVideoLanes() {
        var settings = VMLXServerRuntimeSettings()
        settings.multimodal.enableVideo = false
        settings.multimodal.enableAudio = false
        let request = ModelRuntimeCapabilityRequest(
            modalities: [.text, .vision, .video, .audio])

        let result = settings.validateRequest(request)

        #expect(!result.allowed)
        #expect(result.issues.map(\.code) == [
            "server_modality_disabled",
            "server_modality_disabled",
        ])
        #expect(result.issues.map(\.modality) == [.video, .audio])
        #expect(result.issues.map { $0.redactedLogFields["field"] ?? "" } == [
            "multimodal.enableVideo",
            "multimodal.enableAudio",
        ])
    }

    @Test("request validation rejects native MTP when server mode is off")
    func requestValidationRejectsNativeMTPWhenServerModeIsOff() {
        var settings = VMLXServerRuntimeSettings()
        settings.mtp.mode = .off
        let request = ModelRuntimeCapabilityRequest(
            modalities: [.text, .nativeMTP])

        let result = settings.validateRequest(request)

        #expect(!result.allowed)
        #expect(result.issues.map(\.code) == ["server_modality_disabled"])
        #expect(result.issues.first?.modality == .nativeMTP)
        #expect(result.issues.first?.redactedLogFields["field"] == "mtp.mode")
    }

    @Test("invalid server numeric settings report issues instead of clamping")
    func invalidServerNumericSettingsReportIssuesInsteadOfClamping() {
        var settings = VMLXServerRuntimeSettings()
        settings.network.host = " "
        settings.network.port = 0
        settings.network.rateLimitRequestsPerMinute = -1
        settings.network.timeoutSeconds = 0
        settings.concurrency.maxConcurrentSequences = 0
        settings.concurrency.prefillBatchSize = -8
        settings.concurrency.prefillStepSize = 0
        settings.concurrency.completionBatchSize = -1
        settings.cache.prefix.memoryLimitMB = 0
        settings.cache.prefix.memoryPercent = 150
        settings.cache.prefix.ttlMinutes = -5

        let fields = Set(settings.validationIssues().map(\.field))
        #expect(fields.contains("network.host"))
        #expect(fields.contains("network.port"))
        #expect(fields.contains("network.rateLimitRequestsPerMinute"))
        #expect(fields.contains("network.timeoutSeconds"))
        #expect(fields.contains("concurrency.maxConcurrentSequences"))
        #expect(fields.contains("concurrency.prefillBatchSize"))
        #expect(fields.contains("concurrency.prefillStepSize"))
        #expect(fields.contains("concurrency.completionBatchSize"))
        #expect(fields.contains("cache.prefix.memoryLimitMB"))
        #expect(fields.contains("cache.prefix.memoryPercent"))
        #expect(fields.contains("cache.prefix.ttlMinutes"))
    }

    @Test("server cache settings build concrete coordinator config")
    func serverCacheSettingsBuildConcreteCoordinatorConfig() {
        var settings = VMLXServerRuntimeSettings()
        settings.cache.pagedKV.enabled = true
        settings.cache.pagedKV.blockSize = 128
        settings.cache.pagedKV.maxBlocks = 2048
        settings.cache.blockDisk.enabled = true
        settings.cache.blockDisk.maxSizeGB = 42
        settings.cache.blockDisk.directory = "/tmp/vmlx-block-l2"
        settings.cache.liveKVCodec = .turboQuant
        settings.cache.turboQuantKeyBits = 4
        settings.cache.turboQuantValueBits = 4
        settings.cache.defaultMaxKVSize = 8192
        settings.cache.longPromptMultiplier = 1.5
        settings.cache.enableSSMReDerive = true

        let config = settings.cacheCoordinatorConfig(
            modelKey: "test-model",
            ssmMaxEntries: 77)

        #expect(config.usePagedCache)
        #expect(config.enableDiskCache)
        #expect(config.pagedBlockSize == 128)
        #expect(config.maxCacheBlocks == 2048)
        #expect(config.diskCacheMaxGB == 42)
        #expect(config.diskCacheDir?.path == "/tmp/vmlx-block-l2")
        #expect(config.ssmMaxEntries == 77)
        #expect(config.enableSSMReDerive)
        #expect(config.modelKey == "test-model")
        if case .turboQuant(let keyBits, let valueBits) = config.defaultKVMode {
            #expect(keyBits == 4)
            #expect(valueBits == 4)
        } else {
            Issue.record("TurboQuant KV settings did not reach CacheCoordinatorConfig")
        }
        #expect(config.defaultMaxKVSize == 8192)
        #expect(config.longPromptMultiplier == 1.5)
    }

    @Test("media cache salt is required when cache reuse is enabled")
    func mediaCacheSaltIsRequiredWhenCacheReuseIsEnabled() {
        var settings = VMLXServerRuntimeSettings()
        settings.multimodal.requireMediaSaltForCache = false

        #expect(settings.validationIssues().contains {
            $0.severity == .error && $0.field == "multimodal.requireMediaSaltForCache"
        })

        settings.cache.prefix.enabled = false
        settings.cache.pagedKV.enabled = false
        settings.cache.blockDisk.enabled = false
        settings.cache.legacyDisk.enabled = false

        #expect(!settings.validationIssues().contains {
            $0.field == "multimodal.requireMediaSaltForCache"
        })
    }

    @Test("turboquant KV requires explicit bit widths")
    func turboQuantKVRequiresExplicitBitWidths() {
        var settings = VMLXServerRuntimeSettings()
        settings.cache.liveKVCodec = .turboQuant

        #expect(settings.validationIssues().contains {
            $0.severity == .error && $0.field == "cache.liveKVCodec"
        })
        if case .none = settings.cacheCoordinatorConfig().defaultKVMode {
            // Expected: do not silently choose hidden TQ bit widths.
        } else {
            Issue.record("TurboQuant KV mode should not be inferred without bit widths")
        }
    }

    @Test("engine-selected cache codec defaults to INT8 KV and keeps TurboQuant KV off")
    func engineSelectedCacheCodecKeepsTurboQuantKVOffByDefault() {
        var settings = VMLXServerRuntimeSettings()
        settings.cache.liveKVCodec = .engineSelected

        #expect(settings.cacheCoordinatorConfig().defaultKVMode == .affine(bits: 8, groupSize: 64))

        settings.cache.liveKVCodec = .int8
        #expect(settings.cacheCoordinatorConfig().defaultKVMode == .affine(bits: 8, groupSize: 64))

        settings.cache.liveKVCodec = .native
        #expect(settings.cacheCoordinatorConfig().defaultKVMode == .none)
    }

    @Test("automatic runtime cache policy covers downloaded architecture families")
    func automaticRuntimeCachePolicyCoversDownloadedArchitectureFamilies() {
        let rows: [(modelType: String, tool: ToolCallFormat?, reasoning: String)] = [
            ("qwen3_6", .xmlFunction, "think_xml"),
            ("bailing_hybrid", .glm4, "think_xml"),
            ("zaya", .zayaXml, "think_xml"),
            ("deepseek_v4_flash", .dsml, "think_xml"),
            ("gemma4", .gemma4, "harmony"),
            ("hy3", .hunyuan, "hy_v3"),
            ("nemotron_h", .nemotron, "think_xml"),
        ]
        let settings = VMLXServerRuntimeSettings()
        let config = settings.cacheCoordinatorConfig(
            modelKey: "matrix|reasoning=auto|tools=auto",
            diskCacheDirectory: URL(fileURLWithPath: "/tmp/vmlx-auto-matrix"),
            ssmMaxEntries: 64)
        let resolvedPolicy = config.resolveKVPolicy(
            kvMode: .none,
            maxKVSize: nil,
            promptTokenCount: 32_768)

        #expect(settings.concurrency.continuousBatching)
        #expect(!config.usePagedCache)
        #expect(config.enableDiskCache)
        #expect(config.enableSSMReDerive)
        #expect(config.modelKey == "matrix|reasoning=auto|tools=auto")
        #expect(resolvedPolicy.maxKVSize == nil)
        #expect(resolvedPolicy.kvMode == .affine(bits: 8, groupSize: 64))

        for row in rows {
            #expect(ToolCallFormat.infer(from: row.modelType) == row.tool)
            #expect(reasoningStampFromModelType(row.modelType) == row.reasoning)
        }
    }

    @Test("prefix cache off disables coordinator reuse tiers")
    func prefixCacheOffDisablesCoordinatorReuseTiers() {
        var settings = VMLXServerRuntimeSettings()
        settings.cache.prefix.enabled = false
        settings.cache.pagedKV.enabled = true
        settings.cache.blockDisk.enabled = true
        settings.cache.legacyDisk.enabled = true

        let config = settings.cacheCoordinatorConfig()

        #expect(!config.usePagedCache)
        #expect(!config.enableDiskCache)
    }

    @Test("explicit paged cache opt-in still enables coordinator paged tier")
    func explicitPagedCacheOptInStillEnablesCoordinatorPagedTier() {
        var settings = VMLXServerRuntimeSettings()
        settings.cache.pagedKV.enabled = true

        let config = settings.cacheCoordinatorConfig()

        #expect(config.usePagedCache)
        #expect(config.enableDiskCache)
    }

    @Test("parser overrides validate known aliases")
    func parserOverridesValidateKnownAliases() {
        var valid = VMLXServerRuntimeSettings()
        valid.tools.toolParserOverride = "qwen3_6"
        valid.tools.reasoningParserOverride = "qwen3_6"
        #expect(valid.validationIssues().isEmpty)

        valid.tools.toolParserOverride = "auto"
        valid.tools.reasoningParserOverride = "none"
        #expect(valid.validationIssues().isEmpty)

        var invalid = VMLXServerRuntimeSettings()
        invalid.tools.toolParserOverride = "not-a-tool-parser"
        invalid.tools.reasoningParserOverride = "not-a-reasoning-parser"
        let fields = Set(invalid.validationIssues().map(\.field))

        #expect(fields.contains("tools.toolParserOverride"))
        #expect(fields.contains("tools.reasoningParserOverride"))
    }
}

@Suite("Runtime MoE top-k override focused contracts")
struct RuntimeMoETopKOverrideFocusedTests {
    @Test("explicit MoE top-k override only lowers routed expert count")
    func overrideOnlyLowersRoutedExpertCount() {
        let lowered = RuntimeMoETopKOverride.resolve(
            currentTopK: 8,
            modelType: "hy_v3",
            field: "num_experts_per_tok",
            environment: ["VMLX_MOE_TOPK_OVERRIDE": "4"])
        #expect(lowered.effectiveTopK == 4)
        #expect(lowered.applied)

        let neverRaises = RuntimeMoETopKOverride.resolve(
            currentTopK: 1,
            modelType: "zaya",
            field: "moe_router_topk",
            environment: ["VMLX_MOE_TOPK_OVERRIDE": "4"])
        #expect(neverRaises.effectiveTopK == 1)
        #expect(!neverRaises.applied)
        #expect(neverRaises.reason == .requestedTopKAboveCurrent)
    }

    @Test("MoE top-k override scopes cache keys and ignores invalid values")
    func overrideScopesCacheKeys() {
        #expect(RuntimeMoETopKOverride.cacheScopedModelKey(
            "hy3",
            environment: ["VMLX_MOE_TOPK_OVERRIDE": "4"]) == "hy3|moeTopK=4")
        #expect(RuntimeMoETopKOverride.cacheScopedModelKey(
            "hy3",
            environment: ["VMLINUX_MOE_TOPK_OVERRIDE": "2"]) == "hy3|moeTopK=2")
        #expect(RuntimeMoETopKOverride.cacheScopedModelKey(
            "hy3",
            environment: ["VMLX_MOE_TOPK_OVERRIDE": "0"]) == "hy3")
    }
}
