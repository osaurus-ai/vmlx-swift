// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import Testing
import VMLXJinja

@testable import MLXLMCommon
@testable import MLXVLM

struct Qwen4MoeSupportTests {

    @Test("VMLXJinja parses statement keywords as identifiers and default(v, true) handles none")
    func jinjaParsesCallIdentifierAndFalsyDefault() throws {
        let templateSource = """
        {%- macro render_content(content) -%}
            {%- if content is string -%}
                {{- content -}}
            {%- elif content is iterable and content is not mapping -%}
                {%- for item in content -%}
                    {%- if item.get('type') == 'text' -%}
                        {{- item.get('text', '') | default('', true) -}}
                    {%- elif item.get('type') in ('image', 'image_url') -%}
                        {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
                    {%- elif item.get('type') in ('video', 'video_url') -%}
                        {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
        {%- endmacro -%}
        {%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
        {%- for message in messages + [none] -%}
            {%- if message is none or message.get('role') != 'tool' -%}
                {%- if not order.unresolved -%}
                    {%- set order.pending = order.pending | sort(attribute='position') -%}
                {%- endif -%}
                {%- for item in order.pending -%}
                    {%- set order.messages = order.messages + [item.message] -%}
                {%- endfor -%}
                {%- set order.pending = [] -%}
                {%- set order.unresolved = false -%}
                {%- if message is not none -%}
                    {%- if message.get('role') == 'assistant' -%}
                        {%- set order.call_ids = [] -%}
                        {%- for call in message.get('tool_calls') or [] -%}
                            {%- if call is mapping and call.get('id') is not none -%}
                                {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                            {%- endif -%}
                        {%- endfor -%}
                    {%- endif -%}
                    {%- set order.messages = order.messages + [message] -%}
                {%- endif -%}
            {%- else -%}
                {%- set cid = message.get('tool_call_id') -%}
                {%- set match = namespace(position=none) -%}
                {%- for call_id in order.call_ids -%}
                    {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                        {%- set match.position = loop.index0 -%}
                    {%- endif -%}
                {%- endfor -%}
                {%- if match.position is none -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
                {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
            {%- endif -%}
        {%- endfor -%}
        {%- for m in order.messages -%}
            {{- m.get('role') ~ ':' ~ render_content(m.get('content')) ~ '|' -}}
        {%- endfor -%}
        """
        let template = try Template(templateSource)
        let messages: Value = .array([
            .object([
                "role": .string("user"),
                "content": .array([
                    .object(["type": .string("text"), "text": .null]),
                    .object(["type": .string("text"), "text": .string("hello")]),
                    .object(["type": .string("video_url")]),
                ]),
            ]),
            .object([
                "role": .string("assistant"),
                "content": .string(""),
                "tool_calls": .array([
                    .object(["id": .string("c1")]),
                    .object(["id": .string("c2")]),
                ]),
            ]),
            .object(["role": .string("tool"), "tool_call_id": .string("c2"), "content": .string("second")]),
            .object(["role": .string("tool"), "tool_call_id": .string("c1"), "content": .string("first")]),
        ])
        let rendered = try template.render(["messages": messages])
        #expect(rendered == "user:hello<|vision_start|><|video_pad|><|vision_end|>|assistant:|tool:first|tool:second|")
    }

    @Test("Qwen4MoeEffortPolicy maps low/high/xhigh/off without enable_thinking conflicts")
    func qwen4EffortPolicyAndAntiConflict() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-effort-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let config = """
        {
          "model_type": "qwen4_moe",
          "text_config": { "model_type": "qwen4_moe_text" }
        }
        """
        try Data(config.utf8).write(to: dir.appendingPathComponent("config.json"))

        let cap = ReasoningCapability.forModel(at: dir)
        #expect(cap.templateKey == "reasoning_effort")
        #expect(cap.efforts == ["low", "high", "xhigh"])
        #expect(cap.defaultLevel == 2) // "high" (1=low, 2=high, 3=xhigh)
        #expect(cap.offEffort == "off")
        #expect(cap.canDisableReasoning)

        let offCtx = try #require(cap.applying(level: 0, to: ["enable_thinking": true]))
        #expect(offCtx["reasoning_effort"] as? String == "off")
        #expect(offCtx["enable_thinking"] == nil)

        let xhighCtx = try #require(cap.applying(level: 3, to: ["enable_thinking": false]))
        #expect(xhighCtx["reasoning_effort"] as? String == "xhigh")
        #expect(xhighCtx["enable_thinking"] == nil)
    }

    @Test("JANGHConfigurationPartition admits qwen4_moe versioned JANGHT sidecar")
    func janghPartitionAdmitsQwen4MoeSidecar() throws {
        let configJSON = """
        {
          "model_type": "qwen4_moe",
          "quantization": {
            "bits": 8,
            "group_size": 64,
            "mode": "affine",
            "model.layers.0.mlp.switch_mlp.gate_proj": { "mode": "jangtq2", "bits": 2, "rotation": "hadamard32" },
            "model.layers.0.mlp.switch_mlp.up_proj": { "mode": "jangtq2", "bits": 2, "rotation": "hadamard32" },
            "model.layers.0.mlp.switch_mlp.down_proj": { "mode": "jangtq2", "bits": 2, "rotation": "hadamard32" }
          },
          "jangtq": {
            "version": 2,
            "packing": "lsb-bitstream",
            "scale_dtype": "float16",
            "codebook_family": "odd-cubic",
            "rotation": "hadamard32",
            "codebooks": {
              "2": { "alpha": 1.0, "beta": 0.0, "levels": [-1.5, -0.5, 0.5, 1.5] }
            }
          }
        }
        """
        let sidecarJSON = """
        {
          "format": "jangtq2",
          "format_version": 2,
          "architecture": "qwen4_moe",
          "chat": { "default_sampling_mode": "thinking" }
        }
        """
        let partition = try JANGHConfigurationPartition(
            configuration: Data(configJSON.utf8),
            sidecar: Data(sidecarJSON.utf8))
        #expect(partition.modelType == "qwen4_moe")
        #expect(partition.customModules.contains("model.layers.0.mlp.switch_mlp.down_proj"))
    }

    @Test("DFlash2DrafterInfo accepts null num_target_layers while enforcing deepest layer bound")
    func dflash2DrafterAllowsNullTargetLayerCount() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen4-dflash2-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let drafterConfig = """
        {
          "architectures": ["DFlash2DraftModel"],
          "model_type": "qwen3",
          "block_size": 8,
          "hidden_size": 16,
          "intermediate_size": 32,
          "num_hidden_layers": 1,
          "num_attention_heads": 2,
          "num_key_value_heads": 2,
          "head_dim": 8,
          "rms_norm_eps": 1e-6,
          "num_target_layers": null,
          "vocab_size": 32,
          "dflash_config": {
            "block_size": 8,
            "num_target_layers": null,
            "mask_token_id": 31,
            "conv_kernel_size": 2,
            "conv_group_size": 4,
            "selector_rank": 4,
            "selector_top_k": 4,
            "target_layer_ids": [19, 23, 27, 31, 35]
          }
        }
        """
        let configData = Data(drafterConfig.utf8)
        try configData.write(to: dir.appendingPathComponent("config.json"))
        let required = try DFlash2ArtifactMetadata.requiredShapes(configData: configData)
        var headerObj: [String: Any] = [:]
        var offset = 0
        for (name, shape) in required.sorted(by: { $0.key < $1.key }) {
            let byteCount = shape.reduce(1, *) * 2
            headerObj[name] = [
                "dtype": "BF16",
                "shape": shape,
                "data_offsets": [offset, offset + byteCount],
            ]
            offset += byteCount
        }
        let stHeader = try JSONSerialization.data(withJSONObject: headerObj)
        var stLen = UInt64(stHeader.count).littleEndian
        var stFile = withUnsafeBytes(of: &stLen) { Data($0) }
        stFile.append(stHeader)
        stFile.append(Data(count: offset))
        try stFile.write(to: dir.appendingPathComponent("model.safetensors"))

        let info = try #require(VMLXDFlash2DrafterInfo.read(at: dir))
        #expect(info.targetLayerCountDeclared == false)
        #expect(info.blockSize == 8)
        #expect(info.targetLayerIDs == [19, 23, 27, 31, 35])

        let matchingTarget = Data("""
        {"model_type":"qwen4_moe","text_config":{"hidden_size":16,"num_hidden_layers":40,"vocab_size":32}}
        """.utf8)
        #expect(info.mismatchReason(configData: matchingTarget) == nil)

        let shallowTarget = Data("""
        {"model_type":"qwen4_moe","text_config":{"hidden_size":16,"num_hidden_layers":30,"vocab_size":32}}
        """.utf8)
        #expect(info.mismatchReason(configData: shallowTarget) != nil)
    }

    @Test("SSDTableMetadata counts both JANG and raw HF PLE n-gram tensor markers")
    func ssdTableMetadataRecognizesBothPLEMarkers() {
        #expect(SSDTableMetadata.isSSDResidentTensor("language_model.layers.1.ple.ngram_embedding.shards.0.weight"))
        #expect(SSDTableMetadata.isSSDResidentTensor("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"))
        #expect(!SSDTableMetadata.isSSDResidentTensor("language_model.layers.1.mlp.gate.weight"))
    }

    @Test("PLE floatToBFloat16Bits is bit-exact with MLX float32->bfloat16 cast")
    func pleFloatToBFloat16BitExact() {
        let samples: [Float] = [
            0.0, -0.0, 1.0, -1.0, 0.125, 3.1415927, -42.5,
            Float(bitPattern: 0x3F80_8000),  // exact tie-to-even (even LSB -> down)
            Float(bitPattern: 0x3F81_8000),  // exact tie-to-even (odd LSB -> up)
            Float(bitPattern: 0x3F80_8001),  // just above half -> up
            1e-30, -1e20,
        ]
        let cpuBits = samples.map(Qwen4ExpNGramTable.floatToBFloat16Bits)
        let gpuBits = MLXArray(samples).asType(.bfloat16).view(dtype: .uint16).asArray(UInt16.self)
        #expect(cpuBits == gpuBits)
    }

    @Test("LaneQMM float16 scales match quantized reference for q8/g64 packed and direct modes")
    func laneQMMFloat16ScalesParity() throws {
        guard Device.defaultDevice().deviceType == .gpu, LaneQMM.available() else { return }
        MLXRandom.seed(42)
        let w = (MLXRandom.normal([128, 256]) * 0.1).asType(.float16)
        let (q, s, bOpt) = MLX.quantized(w, groupSize: 64, bits: 8)
        let b = try #require(bOpt)
        #expect(s.dtype == .float16)
        #expect(b.dtype == .float16)

        let x = (MLXRandom.normal([8, 256]) * 0.25).asType(.bfloat16)
        let ref = matmul(
            x.asType(.float32),
            dequantized(q, scales: s, biases: b, groupSize: 64, bits: 8).asType(.float32).T
        ).asType(.bfloat16)

        let sbt = LaneQMM.packScales(s, b)
        #expect(sbt.dtype == .float16)
        let yPacked = LaneQMM.laneMatmul(x, weight: q, sbt: sbt, bits: 8, group: 64, tiled: false)
        let yDirect = LaneQMM.laneMatmul(
            x, weight: q, scales: s, biases: b, scaleGroup: 64, bits: 8, group: 64, tiled: false)

        let packedDiff = abs(yPacked.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        let directDiff = abs(yDirect.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
        #expect(packedDiff < 0.05)
        #expect(directDiff < 0.05)
    }

    @Test("Multi-row HCCombine, HCCombineNorm, and GDNQKNorm match unfused reference at S=8")
    func multiRowHCAndGDNParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(7)
        let rows = 8
        let streams = 4
        let hidden = 128

        let residual = MLXRandom.normal([1, rows, streams * hidden]).asType(.bfloat16)
        let block = MLXRandom.normal([1, rows, hidden]).asType(.bfloat16)
        let inject = MLXRandom.normal([1, rows, streams]).asType(.bfloat16)
        let weight = (MLXRandom.normal([streams * hidden]) * 0.2 + 1.0).asType(.bfloat16)

        // Reference HC combine
        let refCombined = (residual + (expandedDimensions(block, axis: -2) * expandedDimensions(inject, axis: -1))
            .reshaped(residual.shape)).asType(.bfloat16)
        let fastCombined = try #require(
            Qwen4ExpHCCombine.call(residual: residual, block: block, injection: inject, enabled: true))
        let combineDiff = abs(fastCombined.asType(.float32) - refCombined.asType(.float32)).max().item(Float.self)
        #expect(combineDiff == 0)

        // Reference HC combine + grouped RMSNorm
        let refNormed = MLXFast.rmsNorm(
            refCombined.reshaped(1, rows, streams, hidden), weight: .mlxNone, eps: 1e-6
        ).reshaped(residual.shape) * weight
        let combineNorm = Qwen4ExpHCCombineNorm(hiddenSize: hidden, eps: 1e-6)
        if let fused = combineNorm(residual: residual, block: block, injection: inject, weight: weight) {
            let resDiff = abs(fused.residual.asType(.float32) - refCombined.asType(.float32)).max().item(Float.self)
            let normDiff = abs(fused.normalized.asType(.float32) - refNormed.asType(.float32)).max().item(Float.self)
            #expect(resDiff == 0)
            #expect(normDiff < 1e-2)
        }

        // Multi-row GDN Q/K RMSNorm + scale
        let heads = 4
        let headDim = 64
        let convOut = MLXRandom.normal([1, rows, 2 * heads * headDim + 128]).asType(.bfloat16)
        let gdnNorm = Qwen4ExpGDNQKNorm(heads: heads, headDimension: headDim)
        let fastQK = try #require(gdnNorm(convOut))
        let split = MLX.split(convOut, indices: [heads * headDim, 2 * heads * headDim], axis: -1)
        let invScale = pow(Float(headDim), -0.5)
        let refQ = MLXArray(pow(invScale, 2), dtype: .bfloat16)
            * MLXFast.rmsNorm(split[0].reshaped(1, rows, heads, headDim), weight: .mlxNone, eps: 1e-6)
        let refK = MLXArray(invScale, dtype: .bfloat16)
            * MLXFast.rmsNorm(split[1].reshaped(1, rows, heads, headDim), weight: .mlxNone, eps: 1e-6)
        let qDiff = abs(fastQK[0..., 0..., ..<heads, 0...].asType(.float32) - refQ.asType(.float32)).max().item(Float.self)
        let kDiff = abs(fastQK[0..., 0..., heads..., 0...].asType(.float32) - refK.asType(.float32)).max().item(Float.self)
        #expect(qDiff < 1e-2)
        #expect(kDiff < 1e-2)
    }

    @Test("QSA sparse KV gather matches dense masked SDPA and QSAKVCache trim rewinds in O(1)")
    func qsaSparseGatherAndTrimParity() throws {
        guard Device.defaultDevice().deviceType == .gpu else { return }
        MLXRandom.seed(99)
        let keyLen = 2503
        let compressRatio = 4
        let blockTopK = 512
        let numBlocks = keyLen / compressRatio
        let headDim = 64

        let idxQuery = MLXRandom.normal([1, 4, 1, headDim]).asType(.bfloat16)
        let pooledKeys = MLXRandom.normal([1, 1, numBlocks, headDim]).asType(.bfloat16)

        let sel = try #require(
            Qwen4ExpQSA.select(
                query: idxQuery, pooledKeys: pooledKeys,
                pastLen: keyLen - 1, compressRatio: compressRatio,
                blockTopK: blockTopK, keyLen: keyLen, useSparseGather: true))
        guard case .indices(let indices) = sel else {
            Issue.record("Expected compact .indices selection for S=1 decode above budget")
            return
        }
        #expect(indices.dim(0) == blockTopK * compressRatio + (keyLen % compressRatio))

        let mask = try #require(
            Qwen4ExpQSA.selectedTokenMask(
                query: idxQuery, pooledKeys: pooledKeys,
                pastLen: keyLen - 1, compressRatio: compressRatio,
                blockTopK: blockTopK, keyLen: keyLen))

        let q = MLXRandom.normal([1, 4, 1, headDim]).asType(.bfloat16)
        let k = MLXRandom.normal([1, 2, keyLen, headDim]).asType(.bfloat16)
        let v = MLXRandom.normal([1, 2, keyLen, headDim]).asType(.bfloat16)
        let scale = pow(Float(headDim), -0.5)

        let denseOut = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .array(mask))
        let sparseOut = MLXFast.scaledDotProductAttention(
            queries: q, keys: k[0..., 0..., indices, 0...], values: v[0..., 0..., indices, 0...],
            scale: scale, mask: .none)

        let diff = abs(denseOut.asType(.float32) - sparseOut.asType(.float32)).max().item(Float.self)
        #expect(diff < 2e-2)

        // QSAKVCache O(1) trim preserves derivedPooledBlocks storage and rewinds block count.
        let cache = QSAKVCache()
        _ = cache.update(
            keys: MLXArray.zeros([1, 2, 20, 16], dtype: .bfloat16),
            values: MLXArray.zeros([1, 2, 20, 16], dtype: .bfloat16))
        cache.appendDerivedPooledBlocks(MLXArray.ones([1, 5, 16], dtype: .bfloat16), compressRatio: 4)
        #expect(cache.derivedPooledBlockCount == 5)
        cache.trim(5) // offset 20 -> 15 -> 3 complete blocks
        #expect(cache.derivedPooledBlockCount == 3)
        #expect(cache.derivedPooledBlocks != nil)
    }
}
