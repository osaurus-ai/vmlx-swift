import Foundation
import MLX
import MLXNN
import XCTest
@testable import MLXLMCommon
@testable import MLXVLM

final class Wave8BLongContextAndChunk64Tests: XCTestCase {
    func testGDNChunk64MatchesSerialKernelAcrossLengthsAndGQA() throws {
        try MLXMetalTestLock.withLock {
            for (t, hk, hv, dk, dv) in [
                (64, 4, 8, 64, 64),
                (128, 4, 12, 128, 128),
                (197, 4, 8, 64, 64),
                (512, 2, 6, 128, 128),
            ] {
                MLXRandom.seed(UInt64(t * 17 + hv))
                let rawQ = MLXRandom.normal([1, t, hk, dk]) * 0.25
                let rawK = MLXRandom.normal([1, t, hk, dk]) * 0.25
                // Match real GDN L2-normalized key/query scaling (~1/sqrt(Dk)).
                let q = (MLXFast.rmsNorm(rawQ, weight: MLXArray.mlxNone, eps: 1e-6)
                    * (1.0 / Float(dk))).asType(.bfloat16)
                let k = (MLXFast.rmsNorm(rawK, weight: MLXArray.mlxNone, eps: 1e-6)
                    * (1.0 / sqrt(Float(dk)))).asType(.bfloat16)
                let v = (MLXRandom.normal([1, t, hv, dv]) * 0.5).asType(.bfloat16)
                let a = (MLXRandom.normal([1, t, hv]) * 0.5 - 0.5).asType(.bfloat16)
                let b = (MLXRandom.normal([1, t, hv]) * 0.5).asType(.bfloat16)
                let aLog = (MLXRandom.normal([hv]) * 0.3 - 1.0).asType(.float32)
                let dtBias = (MLXRandom.normal([hv]) * 0.2).asType(.bfloat16)
                let initState = (MLXRandom.normal([1, hv, dv, dk]) * 0.1).asType(.float32)

                guard let result = Qwen35CausalPrefillMask.testCompareGDNChunk64(
                    q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias, state: initState)
                else {
                    XCTFail("Chunk-64 WY GDN prefill declined T=\(t)")
                    return
                }
                MLX.eval(
                    result.chunked.0, result.chunked.1,
                    result.serial.0, result.serial.1)

                XCTAssertEqual(result.chunked.0.shape, result.serial.0.shape)
                XCTAssertEqual(result.chunked.0.dtype, result.serial.0.dtype)
                XCTAssertEqual(result.chunked.1.shape, result.serial.1.shape)
                XCTAssertEqual(result.chunked.1.dtype, .float32)

                let yDiff = MLX.abs(
                    result.chunked.0.asType(.float32) - result.serial.0.asType(.float32)
                ).max().item(Float.self)
                let sDiff = MLX.abs(result.chunked.1 - result.serial.1).max().item(Float.self)
                XCTAssertLessThan(
                    yDiff, 2e-2,
                    "GDN Chunk-64 y mismatch for T=\(t) Hk=\(hk) Hv=\(hv): maxDiff=\(yDiff)")
                XCTAssertLessThan(
                    sDiff, 2e-3,
                    "GDN Chunk-64 state mismatch for T=\(t) Hk=\(hk) Hv=\(hv): maxDiff=\(sDiff)")
            }
        }
    }

    func testKVCacheSimpleAndQSAFollowReserveAndGeometricGrowth() throws {
        try MLXMetalTestLock.withLock {
            // 1. reserveRows pre-allocates full target capacity on first chunk (1 growth total).
            let reservedQSA = QSAKVCache()
            reservedQSA.reserveRows(until: 4096)
            for _ in 0 ..< 8 {
                let rawIdx = MLXArray.zeros([1, 512, 16], dtype: .bfloat16)
                _ = reservedQSA.updateIndexerKeys(rawIdx)
                let kv = MLXArray.zeros([1, 2, 512, 16], dtype: .bfloat16)
                _ = reservedQSA.update(keys: kv, values: kv)
            }
            XCTAssertEqual(reservedQSA.offset, 4096)
            XCTAssertEqual(
                reservedQSA.indexerStorageGrowths, 1,
                "reserveRows(until: 4096) must allocate indexer storage in a single growth")

            // 2. Geometric growth without reserveRows grows logarithmically, not every 256 tokens.
            let geomQSA = QSAKVCache()
            for _ in 0 ..< 16 {
                let rawIdx = MLXArray.zeros([1, 256, 16], dtype: .bfloat16)
                _ = geomQSA.updateIndexerKeys(rawIdx)
                let kv = MLXArray.zeros([1, 2, 256, 16], dtype: .bfloat16)
                _ = geomQSA.update(keys: kv, values: kv)
            }
            XCTAssertEqual(geomQSA.offset, 4096)
            XCTAssertLessThanOrEqual(
                geomQSA.indexerStorageGrowths, 6,
                "geometric growth should take <= 6 allocations for 4096 tokens (not 16)")
        }
    }

    func testDFlash2PromptLookupMatchesAndHandlesLargePromptsFast() {
        var prompt = Array(0 ..< 80_000)
        // Repeat a recognizable 8-token suffix near the end of the trailing 32K window.
        let pattern = [90_001, 90_002, 90_003, 90_004, 90_005, 90_006, 90_007, 90_008]
        prompt.append(contentsOf: pattern)
        prompt.append(contentsOf: [1, 2, 3, 4])
        prompt.append(contentsOf: pattern.prefix(4))

        let t0 = CFAbsoluteTimeGetCurrent()
        let lookup = DFlash2PromptLookup(minMatch: 4, initialTokens: prompt)
        let elapsed = CFAbsoluteTimeGetCurrent() - t0
        let proposal = lookup.propose(maxLength: 4)
        XCTAssertEqual(proposal.tokens, Array(pattern.dropFirst(4)))
        XCTAssertEqual(proposal.matchLength, 4)
        XCTAssertLessThan(elapsed, 1.0, "80K prompt lookup init should stay well under 1s")
    }

    func testRecommendedPrefillStepSizePromotesDefaultAndPreservesExplicit() {
        final class Fake2048Model: Module, LanguageModel {
            var recommendedPrefillStepSize: Int? { 2048 }
            func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
                .tokens(input.text)
            }
            func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray { inputs }
            func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
        }

        let model = Fake2048Model()

        // Default GenerateParameters() promotes to model.recommendedPrefillStepSize.
        var implicit = GenerateParameters()
        XCTAssertEqual(implicit.prefillStepSize, 512)
        XCTAssertFalse(implicit.hasExplicitPrefillStepSize)
        implicit.applyRecommendedPrefillStepSize(for: model)
        XCTAssertEqual(implicit.prefillStepSize, 2048)

        // Explicit prefillStepSize: 512 is preserved verbatim.
        var explicit512 = GenerateParameters(prefillStepSize: 512)
        XCTAssertTrue(explicit512.hasExplicitPrefillStepSize)
        explicit512.applyRecommendedPrefillStepSize(for: model)
        XCTAssertEqual(explicit512.prefillStepSize, 512)

        // Post-init mutation is also preserved.
        var mutated = GenerateParameters()
        mutated.prefillStepSize = 256
        XCTAssertTrue(mutated.hasExplicitPrefillStepSize)
        mutated.applyRecommendedPrefillStepSize(for: model)
        XCTAssertEqual(mutated.prefillStepSize, 256)
    }
}
