// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXLMCommon

/// Regression coverage for osaurus#3326: concurrent requests requesting Native MTP
/// on a `BatchEngine` with `maxBatchSize > 1` must never fail with cancellation;
/// when another request owns the engine, the second request falls back cleanly to
/// ordinary batched autoregressive decode (matching DFlash 2 and dSpark).
final class NativeMTPBusyEngineFallbackTests: XCTestCase {
    func testBatchEngineSourceServesBusyNativeMTPAutoregressively() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let sourceURL = root.appendingPathComponent(
            "Libraries/MLXLMCommon/BatchEngine/BatchEngine.swift")
        let text = try String(contentsOf: sourceURL, encoding: .utf8)
        XCTAssertFalse(
            text.contains("Rejected BatchEngine.generate native MTP request"),
            "Busy native-MTP requests must not be cancelled in BatchEngine.generate")
        XCTAssertTrue(
            text.contains("BatchEngine.generate native MTP request decodes autoregressively"),
            "Busy native-MTP requests must log and fall back to batched AR decode")
    }

    func testOverlappingNativeMTPRequestsCompleteWithoutCancellation() async throws {
        try await MLXMetalTestLock.withLock {
            let model = SlowNativeMTPBusyFixtureModel()
            let tokenizer = TestTokenizer(vocabularySize: 16)
            let config = ModelConfiguration(id: "native-mtp-busy-fixture")
            let processor = BusyFixtureInputProcessor(tokenizer: tokenizer, configuration: config)
            let context = ModelContext(
                configuration: config, model: model, processor: processor, tokenizer: tokenizer)
            let engine = BatchEngine(context: context, maxBatchSize: 4)
            defer { Task { await engine.shutdown() } }

            func makeParams() -> GenerateParameters {
                var p = GenerateParameters(maxTokens: 6, temperature: 0)
                p.draftStrategy = .nativeMTP(depth: 2)
                return p
            }

            let stream1 = await engine.generate(
                input: LMInput(text: .init(tokens: MLXArray([Int32(1), 2, 3]))),
                parameters: makeParams())
            async let s1 = Self.collect(stream1)
            // Brief yield so request 1 claims the exclusive solo path before 2 and 3 arrive.
            try await Task.sleep(nanoseconds: 5_000_000)
            let stream2 = await engine.generate(
                input: LMInput(text: .init(tokens: MLXArray([Int32(1), 2, 4]))),
                parameters: makeParams())
            let stream3 = await engine.generate(
                input: LMInput(text: .init(tokens: MLXArray([Int32(1), 2, 5]))),
                parameters: makeParams())
            async let s2 = Self.collect(stream2)
            async let s3 = Self.collect(stream3)

            let results = await [s1, s2, s3]
            for (idx, res) in results.enumerated() {
                XCTAssertNotNil(res.info, "Request \(idx) must emit completion info")
                XCTAssertNotEqual(
                    res.info?.stopReason, .cancelled,
                    "Request \(idx) must not be cancelled when native MTP solo path is busy")
                XCTAssertEqual(
                    res.info?.generationTokenCount, 6,
                    "Request \(idx) must generate all requested tokens")
                XCTAssertNil(res.info?.generationFailure)
            }
        }
    }

    private static func collect(_ stream: AsyncStream<Generation>) async -> (
        text: String, info: GenerateCompletionInfo?
    ) {
        var text = ""
        var info: GenerateCompletionInfo?
        for await event in stream {
            switch event {
            case .chunk(let c): text += c
            case .info(let i): info = i
            default: break
            }
        }
        return (text, info)
    }
}

private struct BusyFixtureInputProcessor: UserInputProcessor {
    let tokenizer: any Tokenizer
    let configuration: ModelConfiguration
    func prepare(input: UserInput) async throws -> LMInput {
        LMInput(text: .init(tokens: MLXArray([Int32(1), 2, 3])))
    }
}

private final class SlowNativeMTPBusyFixtureModel: Module, LanguageModel, NativeMTPModel,
    KVCacheDimensionProvider, @unchecked Sendable
{
    var kvHeads: [Int] { [1] }
    var nativeMTPAvailable: Bool { true }

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        usleep(4_000)
        let batch = input.dim(0)
        let seq = input.dim(1)
        if let cache {
            for layer in cache {
                let k = MLXArray.zeros([batch, 1, seq, 4])
                let v = MLXArray.zeros([batch, 1, seq, 4])
                _ = layer.update(keys: k, values: v)
            }
        }
        var scores = Array(repeating: Float(-10), count: 16)
        scores[6] = 10
        let row = MLXArray(scores).reshaped(1, 1, 16)
        return MLX.broadcast(row, to: [batch, seq, 16])
    }

    func makeNativeMTPCache() -> [KVCache] {
        [KVCacheSimple()]
    }

    func nativeBackboneForward(_ inputs: MLXArray, cache: [KVCache]?) -> NativeMTPForwardResult {
        let logits = self(inputs, cache: cache)
        let hidden = MLXArray.zeros([inputs.dim(0), inputs.dim(1), 4])
        return NativeMTPForwardResult(logits: logits, hiddenStates: hidden)
    }

    func nativeMTPForward(
        hiddenStates: MLXArray,
        nextTokenIds: MLXArray,
        cache: [KVCache]?
    ) -> NativeMTPForwardResult {
        let logits = self(nextTokenIds, cache: cache)
        let hidden = MLXArray.zeros([nextTokenIds.dim(0), nextTokenIds.dim(1), 4])
        return NativeMTPForwardResult(logits: logits, hiddenStates: hidden)
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [KVCacheSimple()] }
}
