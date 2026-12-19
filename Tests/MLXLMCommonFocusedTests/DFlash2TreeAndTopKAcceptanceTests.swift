// Copyright 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Draft trees (DFlash2Tree.swift), the tree GatedDelta kernel, and the batched top-K speculative
// acceptance (SpeculativeTopKAcceptance.swift).

import Foundation
import MLX
import XCTest

@testable import MLXLMCommon
@testable import MLXVLM

final class DFlash2TreeAndTopKAcceptanceTests: XCTestCase {

    // MARK: cost table target lifetime

    func testWidthCostsPersistForTheSameLivingTarget() {
        let target = NSObject()
        let table = DFlash2WidthCostTable.shared(for: target, widths: [1, 5, 8, 16])
        table.observe(width: 5, seconds: 0.1)
        table.observe(width: 5, seconds: 0.2)
        let reused = DFlash2WidthCostTable.shared(for: target, widths: [1, 5, 8, 16])
        XCTAssertTrue(table === reused)
        XCTAssertEqual(reused.cost(of: 5), 0.2)
        withExtendedLifetime(target) {}
    }

    func testWidthCostsDoNotRetainOrLeakAcrossUnloadedTargets() {
        final class Target {}
        weak var releasedTarget: Target?
        // Repeated lifetimes exercise allocator address reuse without requiring a particular
        // allocation address. Every newly loaded target must start with a cold cost table.
        for generation in 0 ..< 1_000 {
            autoreleasepool {
                let target = Target()
                releasedTarget = target
                let table = DFlash2WidthCostTable.shared(for: target, widths: [1, 5, 8, 16])
                XCTAssertNil(table.cost(of: 5), "inherited costs at generation \(generation)")
                table.observe(width: 5, seconds: 1)
                table.observe(width: 5, seconds: 1)
                XCTAssertEqual(table.cost(of: 5), 1)
                withExtendedLifetime(target) {}
            }
            XCTAssertNil(releasedTarget, "cost table retained model at generation \(generation)")
        }
    }

    // MARK: top-K distribution == the controller's full-vocabulary filter

    /// Host reference of `SpeculativeSamplingController.probabilities` (full vocab: temperature,
    /// top-p by ascending cumulative mass, min-p, top-k, renormalize).
    private func referenceDistribution(
        logits: [Float], temperature: Float, topP: Float, topK: Int, minP: Float
    ) -> [Int: Double] {
        let x = logits.map { Double($0) / Double(temperature) }
        let m = x.max()!
        let lse = m + log(x.reduce(0) { $0 + exp($1 - m) })
        let lp = x.map { $0 - lse }
        let ascending = lp.indices.sorted { lp[$0] < lp[$1] }
        var keep = Set(lp.indices)
        if topP > 0 && topP < 1 {
            var cumulative = 0.0
            for i in ascending {
                cumulative += exp(lp[i])
                if !(cumulative > 1 - Double(topP)) { keep.remove(i) }
            }
        }
        if minP > 0 {
            let threshold = lp.max()! + log(Double(minP))
            keep = keep.filter { lp[$0] >= threshold }
        }
        let topSet = Set(lp.indices.sorted { lp[$0] > lp[$1] }.prefix(topK))
        keep = keep.intersection(topSet)
        let total = keep.reduce(0) { $0 + exp(lp[$1]) }
        return Dictionary(uniqueKeysWithValues: keep.map { ($0, exp(lp[$0]) / total) })
    }

    func testTopKDistributionMatchesFullVocabularyFilter() throws {
        try FocusedMLXTestSupport.withLock {
            MLXRandom.seed(7)
            for (temperature, topP, topK, minP) in [
                (Float(1.0), Float(0.95), 20, Float(0)), (0.7, 0.8, 16, 0), (1.3, 1.0, 40, 0.05),
            ] {
                let logits = MLXRandom.normal([3, 2_000]) * 3
                let filter = try XCTUnwrap(
                    SpeculativeTopKAcceptance.Filter(
                        temperature: temperature, topP: topP, topK: topK, minP: minP))
                let (ids, lps) = SpeculativeTopKAcceptance.topK(logits: logits, filter: filter)
                let idRows = ids.asArray(Int32.self)
                let lpRows = lps.asArray(Float.self)
                let host = logits.asArray(Float.self)
                let k = ids.dim(1)
                for r in 0 ..< 3 {
                    let ours = SpeculativeTopKAcceptance.distribution(
                        ids: idRows[(r * k) ..< (r * k + k)], logprobs: lpRows[(r * k) ..< (r * k + k)],
                        filter: filter)
                    let reference = referenceDistribution(
                        logits: Array(host[(r * 2_000) ..< (r * 2_000 + 2_000)]),
                        temperature: temperature, topP: topP, topK: topK, minP: minP)
                    XCTAssertEqual(Set(ours.map(\.id)), Set(reference.keys), "kept set row \(r)")
                    for entry in ours {
                        XCTAssertEqual(entry.p, reference[entry.id]!, accuracy: 1e-4)
                    }
                    // The controller's (top-K fast path) vector agrees too.
                    let controller = SpeculativeSamplingController(
                        parameters: GenerateParameters(
                            temperature: temperature, topP: topP, topK: topK, minP: minP))
                    let vector = controller.probabilities(logits: logits[r ..< (r + 1)])
                        .asArray(Float.self)
                    for (id, p) in reference {
                        XCTAssertEqual(Double(vector[id]), p, accuracy: 1e-4)
                    }
                    XCTAssertEqual(
                        vector.enumerated().filter { $0.element > 0 }.count, reference.count)
                }
            }
        }
    }

    // MARK: acceptance is lossless (empirical)

    func testChainAcceptanceEmitsTargetDistribution() {
        let p: [(id: Int, p: Double)] = [(1, 0.5), (2, 0.3), (3, 0.2)]
        let q: [Int: Double] = [1: 0.2, 2: 0.6, 3: 0.2]
        var rng = SpeculativeHostRNG(seed: 11)
        var counts: [Int: Int] = [:]
        let trials = 60_000
        for _ in 0 ..< trials {
            // Draft sampled from q.
            var u = rng.uniform()
            var draft = 3
            for id in [1, 2, 3] {
                u -= q[id]!
                if u < 0 { draft = id; break }
            }
            let decision = SpeculativeTopKAcceptance.acceptChain(
                drafts: [draft], p: [p, [(9, 1.0)]], qAtKept: [p.map { q[$0.id]! }],
                qAtDraft: [q[draft]!], rng: &rng)
            counts[decision.tokenIds[0], default: 0] += 1
        }
        for entry in p {
            XCTAssertEqual(Double(counts[entry.id] ?? 0) / Double(trials), entry.p, accuracy: 0.01)
        }
    }

    func testTreeSampledAcceptanceEmitsTargetDistribution() {
        // Root (row 0) with three deterministic children: tokens 1, 2, 3 (draft order).
        let plan = DFlash2TreePlan(tokens: [0, 1, 2, 3], parents: [-1, 0, 0, 0])
        let p: [(id: Int, p: Double)] = [(1, 0.1), (2, 0.25), (3, 0.15), (4, 0.5)]
        let leaf: [(id: Int, p: Double)] = [(7, 1.0)]
        var rng = SpeculativeHostRNG(seed: 5)
        var counts: [Int: Int] = [:]
        let trials = 60_000
        for _ in 0 ..< trials {
            let path = DFlash2TreeAcceptance.sampledPath(
                plan: plan, distributions: [p, leaf, leaf, leaf], rng: &rng)
            let first = path.rows.count > 1 ? plan.tokens[path.rows[1]] : path.bonus
            counts[first, default: 0] += 1
        }
        for entry in p {
            XCTAssertEqual(Double(counts[entry.id] ?? 0) / Double(trials), entry.p, accuracy: 0.01)
        }
    }

    // MARK: tree plan geometry

    func testPlanMaskPositionsAndConvWindows() {
        // row 0 anchor; 1,2 children of 0; 3 child of 1; 4 child of 2.
        let plan = DFlash2TreePlan(tokens: [10, 11, 12, 13, 14], parents: [-1, 0, 0, 1, 2])
        XCTAssertEqual(plan.depths, [0, 1, 1, 2, 2])
        XCTAssertEqual(plan.paths[4], [0, 2, 4])
        let mask = plan.attentionMask(prefix: 2, dtype: .float32).reshaped(5, 7).asArray(Float.self)
        func visible(_ r: Int, _ c: Int) -> Bool { mask[r * 7 + c] == 0 }
        XCTAssertTrue(visible(4, 0) && visible(4, 1))  // prefix
        XCTAssertTrue(visible(4, 2 + 0) && visible(4, 2 + 2) && visible(4, 2 + 4))
        XCTAssertFalse(visible(4, 2 + 1) || visible(4, 2 + 3))
        XCTAssertEqual(
            plan.positionIds(start: 100)[0].reshaped(-1).asArray(Int32.self), [100, 101, 101, 102, 102])
        // nKeep 3: row 4's window = [conv state rows 1, 2] + path rows (0, 2, 4) shifted by 3, last 4.
        XCTAssertEqual(
            plan.convWindows(nKeep: 3)[4].asArray(Int32.self), [2, 3, 5, 7])
        XCTAssertEqual(plan.children[0], [1, 2])
    }

    func testBestFirstOnConfidentLatticeIsAChain() {
        let K = 4
        let L = 5
        let lattice = DFlash2Lattice(
            candidates: (0 ..< L).map { d in (0 ..< K).map { 100 * d + $0 } },
            unary: (0 ..< L).map { _ in [10, 0, 0, 0] },
            rootEdges: [Float](repeating: 0, count: K),
            edges: (0 ..< (L - 1)).map { _ in (0 ..< K).map { _ in [Float](repeating: 0, count: K) } })
        let tree = DFlash2TreeSearch.bestFirst(lattice: lattice, maxNodes: L, temperature: 0)
        XCTAssertEqual(tree.tokens, [0, 100, 200, 300, 400])
        XCTAssertEqual(tree.parents, [-1, 0, 1, 2, 3])
    }

    func testGreedyPathFollowsArgmaxThroughBranches() {
        let plan = DFlash2TreePlan(tokens: [0, 5, 6, 7, 8], parents: [-1, 0, 0, 2, 2])
        // root argmax 6 → row 2; row 2 argmax 8 → row 4; row 4 argmax 9 (no child) → bonus 9.
        let result = DFlash2TreeAcceptance.greedyPath(plan: plan, argmax: [6, 0, 8, 0, 9])
        XCTAssertEqual(result.rows, [0, 2, 4])
        XCTAssertEqual(result.bonus, 9)
    }

    // MARK: tree GatedDelta kernel

    /// A chain-shaped tree reproduces the production chain kernel bit for bit, and a branching
    /// tree's row r equals the chain kernel run over r's root path (its last output).
    func testTreeKernelMatchesChainKernelAlongEveryPath() throws {
        try FocusedMLXTestSupport.withLock {
            MLXRandom.seed(3)
            // The adaptive ladder can select 32 rows, beyond the old 16-row workspace.
            for W in [7, 16, 32] {
                let Hk = 2, Hv = 4, Dk = 64, Dv = 32
                let q = (MLXRandom.normal([1, W, Hk, Dk]) * 0.1).asType(.bfloat16)
                let k = (MLXRandom.normal([1, W, Hk, Dk]) * 0.1).asType(.bfloat16)
                let v = MLXRandom.normal([1, W, Hv, Dv]).asType(.bfloat16)
                let g = MLXRandom.uniform(low: 0.5, high: 0.99, [1, W, Hv])
                let b = MLXRandom.normal([1, W, Hv]).asType(.bfloat16)
                let state = MLXRandom.normal([1, Hv, Dv, Dk]) * 0.1

                let chainParents = Array(-1 ..< (W - 1))
                let treeY = Qwen35DFlash2TreeKernelProbe.tree(
                    q: q, k: k, v: v, g: g, b: b, state: state, parents: chainParents)
                let (chainY, _) = Qwen35DFlash2TreeKernelProbe.chain(
                    q: q, k: k, v: v, g: g, b: b, state: state)
                XCTAssertEqual(
                    treeY.asType(.float32).asArray(Float.self), chainY.asType(.float32).asArray(Float.self))

                let parents = [-1] + (1 ..< W).map { ($0 - 1) / 2 }
                let plan = DFlash2TreePlan(tokens: Array(0 ..< W), parents: parents)
                let branching = Qwen35DFlash2TreeKernelProbe.tree(
                    q: q, k: k, v: v, g: g, b: b, state: state, parents: parents)
                for row in 0 ..< W {
                    let index = MLXArray(plan.paths[row].map(Int32.init))
                    func rows(_ x: MLXArray) -> MLXArray { take(x, index, axis: 1) }
                    let (pathY, _) = Qwen35DFlash2TreeKernelProbe.chain(
                        q: rows(q), k: rows(k), v: rows(v), g: rows(g), b: rows(b), state: state)
                    let expected = pathY[0..., (plan.paths[row].count - 1)..., 0..., 0...]
                    XCTAssertEqual(
                        branching[0..., row ..< (row + 1), 0..., 0...].asType(.float32).asArray(Float.self),
                        expected.asType(.float32).asArray(Float.self), "width \(W), row \(row)")
                }
            }
        }
    }

    // MARK: KV compaction

    func testCompactTreeWindowKeepsPathRowsContiguously() {
        let cache = KVCacheSimple()
        let k = MLXArray(0 ..< 8).asType(.float32).reshaped(1, 1, 8, 1)
        _ = cache.update(keys: k, values: k * 10)
        // Window = last 5 rows (positions 3…7); keep window rows [0, 2, 4] → positions 3, 5, 7.
        XCTAssertTrue(cache.compactTreeWindow(window: 5, keptRows: [0, 2, 4]))
        XCTAssertEqual(cache.offset, 6)
        let (keys, values) = cache.readKV()!
        XCTAssertEqual(keys.reshaped(-1).asArray(Float.self), [0, 1, 2, 3, 5, 7])
        XCTAssertEqual(values.reshaped(-1).asArray(Float.self), [0, 10, 20, 30, 50, 70])
    }

    // MARK: lane matmul — direct 8-bit kernel

    /// `main8` / `main8_tiled` read 8-bit codes straight from device memory; they must give the
    /// widening bytes kernel's bits exactly (same matmul2d descriptor, same epilogue).
    func testLaneDirect8MatchesBytesKernelBitwise() throws {
        try FocusedMLXTestSupport.withLock {
            guard LaneQMM.available() else { throw XCTSkip("no Metal-4 tensor ops") }
            MLXRandom.seed(21)
            let n = 256, k = 1024
            let w = (MLXRandom.normal([n, k]) * 0.05).asType(.bfloat16)
            let (q, s, b) = MLX.quantized(w, groupSize: 64, bits: 8)
            let sbt = LaneQMM.packScales(s.asType(.bfloat16), b!.asType(.bfloat16))
            let tiledQ = LaneQMM.tileWeight(q, bits: 8)
            defer { LaneQMM.direct8Enabled = true }
            for rows in [1, 5, 16, 33] {
                let x = MLXRandom.normal([rows, k]).asType(.bfloat16)
                for (weight, tiled) in [(q, false), (tiledQ, true)] {
                    LaneQMM.direct8Enabled = false
                    let reference = LaneQMM.laneMatmul(
                        x, weight: weight, sbt: sbt, bits: 8, tiled: tiled)
                    LaneQMM.direct8Enabled = true
                    let direct = LaneQMM.laneMatmul(
                        x, weight: weight, sbt: sbt, bits: 8, tiled: tiled)
                    XCTAssertEqual(
                        direct.asType(.float32).asArray(Float.self),
                        reference.asType(.float32).asArray(Float.self),
                        "rows \(rows) tiled \(tiled)")
                }
                let dense = matmul(
                    x.asType(.float32),
                    dequantized(q, scales: s, biases: b, groupSize: 64, bits: 8).asType(.float32).T)
                let direct = LaneQMM.laneMatmul(x, weight: q, sbt: sbt, bits: 8, tiled: false)
                XCTAssertTrue(
                    allClose(direct.asType(.float32), dense, rtol: 0.02, atol: 0.05).item(Bool.self))
            }
        }
    }

    func testRotatingKVCacheUpdateRingInPlaceMatchesConcatAcrossWrapAround() throws {
        try FocusedMLXTestSupport.withLock {
            MLXRandom.seed(77)
            for keep in [0, 4] {
                let ringCache = RotatingKVCache(maxSize: 32, keep: keep, step: 16)
                let refCache = RotatingKVCache(maxSize: 32, keep: keep, step: 16)
                for stepLen in [12, 15, 9, 14, 11, 16, 7] {
                    let k = MLXRandom.normal([1, 2, stepLen, 128]).asType(.bfloat16)
                    let v = MLXRandom.normal([1, 2, stepLen, 128]).asType(.bfloat16)
                    ringCache.updateRingInPlace(keys: k, values: v)
                    _ = refCache.update(keys: k, values: v)
                    refCache.compactToWindow()

                    XCTAssertEqual(ringCache.offset, refCache.offset, "keep=\(keep) step=\(stepLen)")
                    let ringOrd = try XCTUnwrap(ringCache.temporallyOrderedKV())
                    let refOrd = try XCTUnwrap(refCache.temporallyOrderedKV())
                    let checkLen = min(32, ringCache.offset)
                    let rK = ringOrd.keys[0..., 0..., (ringOrd.keys.dim(2) - checkLen)..., 0...]
                    let eK = refOrd.keys[0..., 0..., (refOrd.keys.dim(2) - checkLen)..., 0...]
                    let rV = ringOrd.values[0..., 0..., (ringOrd.values.dim(2) - checkLen)..., 0...]
                    let eV = refOrd.values[0..., 0..., (refOrd.values.dim(2) - checkLen)..., 0...]
                    XCTAssertEqual(rK.asType(.float32).asArray(Float.self), eK.asType(.float32).asArray(Float.self))
                    XCTAssertEqual(rV.asType(.float32).asArray(Float.self), eV.asType(.float32).asArray(Float.self))

                    if Device.defaultDevice().deviceType == .gpu {
                        let q = MLXRandom.normal([1, 16, 8, 128]).asType(.bfloat16)
                        let pk = MLXRandom.normal([1, 2, 8, 128]).asType(.bfloat16)
                        let pv = MLXRandom.normal([1, 2, 8, 128]).asType(.bfloat16)
                        let rv = try XCTUnwrap(ringCache.rawRingView())
                        let ev = try XCTUnwrap(refCache.rawRingView())
                        let outRing = try XCTUnwrap(DFlash2Kernels.ringBlockAttention(
                            queries: q, contextKeys: rv.keys, contextValues: rv.values,
                            proposalKeys: pk, proposalValues: pv,
                            keepCount: rv.keepCount, ringStart: rv.ringStart,
                            ringCapacity: rv.ringCapacity, contextLength: rv.contextLength,
                            scale: pow(128.0, -0.5), isCausal: false, slidingWindow: 32))
                        let outRef = try XCTUnwrap(DFlash2Kernels.ringBlockAttention(
                            queries: q, contextKeys: ev.keys, contextValues: ev.values,
                            proposalKeys: pk, proposalValues: pv,
                            keepCount: ev.keepCount, ringStart: ev.ringStart,
                            ringCapacity: ev.ringCapacity, contextLength: ev.contextLength,
                            scale: pow(128.0, -0.5), isCausal: false, slidingWindow: 32))
                        MLX.eval(outRing, outRef)
                        XCTAssertTrue(
                            allClose(outRing.asType(.float32), outRef.asType(.float32), rtol: 1e-3, atol: 1e-3)
                                .item(Bool.self))
                    }
                }
            }
        }
    }

    func testProactiveTreeWidthSelectionBalancesConfidenceAndCost() {
        let costs = DFlash2WidthCostTable()
        costs.seedPrewarmed(
            arSeconds: 0.013,
            widthSeconds: [4: 0.0138, 8: 0.0160, 12: 0.0195, 16: 0.0225])
        var chooser = DFlash2WidthChooser(
            widths: [1, 4, 8, 12, 16], costs: costs, initial: 12,
            boundsCostsByWiderRungs: true, lazyExploration: true,
            proactiveTree: true, initialTemperature: 1.0)

        let K = 8, L = 15
        let confident = DFlash2Lattice(
            candidates: (0 ..< L).map { d in (0 ..< K).map { 10 + d * K + $0 } },
            unary: (0 ..< L).map { _ in [Float(12), 0, 0, 0, 0, 0, 0, 0] },
            rootEdges: [Float](repeating: 0, count: K),
            edges: (0 ..< (L - 1)).map { _ in (0 ..< K).map { _ in [Float](repeating: 0, count: K) } })
        let confTree = DFlash2TreeSearch.bestFirstWithDepths(
            lattice: confident, maxNodes: 15, temperature: 1.0)
        let confExp = DFlash2TreeSearch.proactiveExpectedDrafts(
            scores: confTree.scores, depths: confTree.depths,
            candidateWidths: [4, 8, 12, 16], trainedDepth: 7)
        XCTAssertEqual(chooser.selectProactiveWidth(expectedDraftsByWidth: confExp), 16)

        // Typical T=1.0 prose/thinking fork: 3 plausible next words carry >99% of depth-1 mass
        // while depth >= 2 is diffuse across K=16, so w=4 captures almost all expected accepts
        // and beats wider rungs (w=8, 12, 16) on expected tokens/sec.
        let K16 = 16
        let uncertain = DFlash2Lattice(
            candidates: (0 ..< L).map { d in (0 ..< K16).map { 10 + d * K16 + $0 } },
            unary: (0 ..< L).map { d in
                d == 0
                    ? ([Float(4.0), 3.5, 3.0] + [Float](repeating: -6.0, count: K16 - 3))
                    : [Float](repeating: 0, count: K16)
            },
            rootEdges: [Float](repeating: 0, count: K16),
            edges: (0 ..< (L - 1)).map { _ in (0 ..< K16).map { _ in [Float](repeating: 0, count: K16) } })
        let uncTree = DFlash2TreeSearch.bestFirstWithDepths(
            lattice: uncertain, maxNodes: 15, temperature: 1.0)
        let uncExp = DFlash2TreeSearch.proactiveExpectedDrafts(
            scores: uncTree.scores, depths: uncTree.depths,
            candidateWidths: [4, 8, 12, 16], trainedDepth: 7)
        XCTAssertEqual(chooser.selectProactiveWidth(expectedDraftsByWidth: uncExp), 4)
    }

    func testWaveDLatticeEdgesTopK0ExactSupportAndLongContextNoARStall() throws {
        MLXRandom.seed(4242)

        // 1. Single-dispatch fused DFlash2Kernels.latticeEdges matches reference matmul
        let V = 256
        let R = 256
        let L = 7
        let K = 16
        let predW = MLXRandom.normal([V, R]).asType(.bfloat16)
        let succW = MLXRandom.normal([V, R]).asType(.bfloat16)
        let proj = MLXRandom.normal([L, R]).asType(.bfloat16)
        let cands = MLXRandom.randInt(low: 0, high: V, [L, K]).asType(.int32)
        let anchor = MLXArray([Int32(19)])
        eval(predW, succW, proj, cands, anchor)

        let fused = try XCTUnwrap(
            DFlash2Kernels.latticeEdges(
                predecessorWeight: predW,
                successorWeight: succW,
                projected: proj,
                candidates: cands,
                anchorId: anchor))
        let refAnchor = predW[19].asType(.float32).reshaped(1, R)
        let refSucc0 = succW[cands[0]].asType(.float32)  // [K, R]
        let refRoot = (refAnchor * proj[0].asType(.float32).reshaped(1, R) * refSucc0).sum(axis: -1)
        let refPred = predW[cands[..<(L - 1)]].asType(.float32)  // [L-1, K, R]
        let refSucc = succW[cands[1...]].asType(.float32)  // [L-1, K, R]
        let refLeft = refPred * proj[1...].asType(.float32).expandedDimensions(axis: 1)
        let refEdges = matmul(refLeft, refSucc.swappedAxes(-1, -2))
        eval(fused.rootEdges, fused.edges!, refRoot, refEdges)
        let rootDiff = abs(fused.rootEdges - refRoot).max().item(Float.self)
        let edgeDiff = abs(fused.edges! - refEdges).max().item(Float.self)
        XCTAssertLessThan(rootDiff, 5e-2, "latticeEdges root diff=\(rootDiff)")
        XCTAssertLessThan(edgeDiff, 5e-2, "latticeEdges edge diff=\(edgeDiff)")

        // 2. SpeculativeTopKAcceptance topK == 0 exact support & unsaturated fallback
        let filter = try XCTUnwrap(
            SpeculativeTopKAcceptance.Filter(temperature: 0.8, topP: 0.90, topK: 0, minP: 0))
        XCTAssertTrue(filter.isUnboundedTopK)
        // Peaked logits: top-128 easily covers >= 90% mass -> exactDistribution succeeds & matches fullVocabDistribution.
        var peakedArr = [Float](repeating: -6.0, count: 512)
        peakedArr[5] = 4.0
        peakedArr[17] = 3.2
        peakedArr[99] = 2.5
        let peaked = MLXArray(peakedArr).reshaped(1, 512)
        let (pIds, pLps) = SpeculativeTopKAcceptance.topK(logits: peaked, filter: filter)
        eval(pIds, pLps)
        let pExact = try XCTUnwrap(
            SpeculativeTopKAcceptance.exactDistribution(
                ids: pIds.asArray(Int32.self)[...], logprobs: pLps.asArray(Float.self)[...],
                filter: filter))
        let pFull = SpeculativeTopKAcceptance.fullVocabDistribution(rowLogits: peaked[0], filter: filter)
        XCTAssertEqual(pExact.map(\.id), pFull.map(\.id))
        for (a, b) in zip(pExact, pFull) {
            XCTAssertEqual(a.p, b.p, accuracy: 1e-5)
        }
        // Uniform logits over 512 tokens: top-128 holds only 25% < 90% -> exactDistribution returns nil.
        let uniform = MLXArray([Float](repeating: 0.0, count: 512)).reshaped(1, 512)
        let (uIds, uLps) = SpeculativeTopKAcceptance.topK(logits: uniform, filter: filter)
        eval(uIds, uLps)
        XCTAssertNil(
            SpeculativeTopKAcceptance.exactDistribution(
                ids: uIds.asArray(Int32.self)[...], logprobs: uLps.asArray(Float.self)[...],
                filter: filter))

        // 3. Long-context bucket transition does not force an AR (width == 1) burst for tree targets
        let costs = DFlash2WidthCostTable()
        for _ in 0 ..< 2 {
            costs.observe(width: 1, seconds: 0.020, bucket: 0)
            costs.observe(width: 12, seconds: 0.032, bucket: 0)
        }
        var chooser = DFlash2WidthChooser(
            widths: [1, 4, 8, 12, 16], costs: costs, initial: 12,
            boundsCostsByWiderRungs: true, lazyExploration: true, saturatesStepUp: true)
        chooser.setCostBucket(3)  // 32K-64K unmeasured bucket
        XCTAssertGreaterThan(chooser.width, 1, "tree-capable target must not drop to AR on new context bucket")
        chooser.setCostBucket(4)  // 64K-100K unmeasured bucket
        XCTAssertGreaterThan(chooser.width, 1, "tree-capable target must not drop to AR at 64K-100K")
    }
}
