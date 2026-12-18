// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLX
import MLXNN

// MARK: - Public Types (Part 1: Next-Token Probe)

/// Semantic token classes resolved per model family by the engine so callers
/// never hard-code family-specific vocabulary token IDs.
public enum TokenClass: Hashable, Sendable {
    /// Token(s) that open a native tool-call envelope for the model's `ToolCallFormat`.
    case toolCallStart
    /// Token(s) that open a native reasoning channel for the model's `ReasoningParser`.
    case reasoningStart
    /// End-of-turn / EOS token(s) from the tokenizer and `ModelConfiguration`.
    case endOfTurn
    /// Explicit caller-supplied vocabulary token IDs.
    case tokens([Int])
}

/// Configuration for a read-only next-token probability probe.
public struct NextTokenProbe: Sendable, Equatable {
    /// Number of highest-probability tokens to return (must be `>= 1`).
    public var topK: Int
    /// Token classes whose total log-probability (`logSumExp`) should be reported.
    public var classes: [TokenClass]
    /// When `true`, throws ``ProbabilityProbeError/activeReasoningEnvelope(tag:)``
    /// if the prepared prompt tail opens an unclosed reasoning channel.
    public var rejectActiveReasoningEnvelope: Bool

    public init(
        topK: Int = 16,
        classes: [TokenClass] = [.toolCallStart, .reasoningStart, .endOfTurn],
        rejectActiveReasoningEnvelope: Bool = false
    ) {
        self.topK = topK
        self.classes = classes
        self.rejectActiveReasoningEnvelope = rejectActiveReasoningEnvelope
    }
}

/// Provenance of the reported probability distribution.
public struct ProbeSource: Sendable, Equatable {
    /// Always `true`: probabilities are computed from raw model logits before
    /// temperature, top-p, top-k, min-p, or penalty processors.
    public let rawLogits: Bool
    /// Model identifier from `ModelConfiguration`.
    public let modelID: String
    /// Concise quantization description inferred from resident model layers.
    public let quantization: String?
    /// Active tool-call format resolved for the model, if any.
    public let toolCallFormat: ToolCallFormat?
    /// Active reasoning parser capability stamp, if any.
    public let reasoningParserName: String?

    public init(
        rawLogits: Bool = true,
        modelID: String,
        quantization: String?,
        toolCallFormat: ToolCallFormat?,
        reasoningParserName: String?
    ) {
        self.rawLogits = rawLogits
        self.modelID = modelID
        self.quantization = quantization
        self.toolCallFormat = toolCallFormat
        self.reasoningParserName = reasoningParserName
    }
}

/// A single vocabulary entry in ``NextTokenResult/top``.
public struct NextTokenEntry: Sendable, Equatable {
    public let tokenID: Int
    public let text: String
    public let logprob: Float

    public init(tokenID: Int, text: String, logprob: Float) {
        self.tokenID = tokenID
        self.text = text
        self.logprob = logprob
    }
}

/// Result of ``probeNextToken(input:context:parameters:probe:cacheCoordinator:)``.
public struct NextTokenResult: Sendable, Equatable {
    /// Top-k next tokens ordered descending by raw log-probability.
    public let top: [NextTokenEntry]
    /// Total log-probability (`logSumExp`) for each requested ``TokenClass``.
    /// `-Float.infinity` when a class resolves to no valid vocabulary token IDs.
    public let classLogprob: [TokenClass: Float]
    /// Concrete vocabulary token IDs resolved by the engine for each requested ``TokenClass``.
    public let resolvedClassTokens: [TokenClass: [Int]]
    /// Provenance (raw logits flag, model ID, quantization, active parsers).
    public let source: ProbeSource
    /// Number of prompt tokens restored from `cacheCoordinator` (0 when cold or no coordinator).
    public let cacheHitTokens: Int
    /// Number of prompt tokens evaluated during this probe (`1` on a warm `N - 1` cache hit).
    public let prefillTokens: Int
    /// Number of forward passes executed during this probe.
    public let forwardSteps: Int
    /// `true` when the prompt tail opens an unclosed reasoning channel (e.g. `<think>`).
    public let promptOpensReasoningEnvelope: Bool

    public init(
        top: [NextTokenEntry],
        classLogprob: [TokenClass: Float],
        resolvedClassTokens: [TokenClass: [Int]],
        source: ProbeSource,
        cacheHitTokens: Int,
        prefillTokens: Int,
        forwardSteps: Int,
        promptOpensReasoningEnvelope: Bool
    ) {
        self.top = top
        self.classLogprob = classLogprob
        self.resolvedClassTokens = resolvedClassTokens
        self.source = source
        self.cacheHitTokens = cacheHitTokens
        self.prefillTokens = prefillTokens
        self.forwardSteps = forwardSteps
        self.promptOpensReasoningEnvelope = promptOpensReasoningEnvelope
    }
}

/// Typed errors returned by probability probe APIs (never silent fallbacks).
public enum ProbabilityProbeError: Error, LocalizedError, Sendable, Equatable {
    case emptyPrompt
    case invalidTopK(Int)
    case activeReasoningEnvelope(tag: String)
    case invalidLogits(String)
    case emptyCandidates
    case tooManyCandidates(count: Int, max: Int)
    case unsupportedToolSlotFormat(ToolCallFormat)
    case emptyCandidateTokenization(candidate: String)
    case invalidToolSlot(String)

    public var errorDescription: String? {
        switch self {
        case .emptyPrompt:
            return "Probability probe requires a non-empty prepared prompt."
        case .invalidTopK(let k):
            return "NextTokenProbe.topK must be >= 1 (got \(k))."
        case .activeReasoningEnvelope(let tag):
            return "Prompt opens an active reasoning envelope ('\(tag)'); select the model's native non-reasoning mode for this probe."
        case .invalidLogits(let detail):
            return "Model produced invalid raw logits during probability probe: \(detail)"
        case .emptyCandidates:
            return "Choice probe requires at least one candidate string."
        case .tooManyCandidates(let count, let max):
            return "Choice probe received \(count) candidates, exceeding the limit of \(max)."
        case .unsupportedToolSlotFormat(let format):
            return "Choice probe tool-argument slot is not supported for tool call format '\(format.rawValue)'."
        case .emptyCandidateTokenization(let candidate):
            return "Choice probe candidate '\(candidate)' tokenized to zero tokens."
        case .invalidToolSlot(let detail):
            return "Invalid choice probe tool slot: \(detail)"
        }
    }
}

// MARK: - Part 1 Entry Points

/// Read-only probe of the model's raw next-token log-probability distribution.
///
/// - Uses the exact prepared `LMInput` an ordinary request would use (same template,
///   tools, and optional `CacheCoordinator` prefix).
/// - Runs request-local autoregressive prefill with speculative decoding disabled.
/// - Computes exact FP32 `logSoftmax` from raw model logits before any sampler or
///   penalty processor.
/// - Never mutates caller state, never loads/unloads models, and leaves any following
///   generation byte-identical to generating without the probe.
/// - Works with every tokenizer family the engine can decode (no BPE ByteLevel limit).
public func probeNextToken(
    input: LMInput,
    context: ModelContext,
    parameters: GenerateParameters = GenerateParameters(),
    probe: NextTokenProbe = NextTokenProbe(),
    cacheCoordinator: CacheCoordinator? = nil
) throws -> NextTokenResult {
    guard probe.topK >= 1 else {
        throw ProbabilityProbeError.invalidTopK(probe.topK)
    }

    let promptTokenIds = extractProbePromptTokenIds(from: input)
    guard !promptTokenIds.isEmpty else {
        throw ProbabilityProbeError.emptyPrompt
    }

    // Detect whether the prompt tail opens an unclosed reasoning channel.
    let promptTailText = decodePromptTailText(
        promptTokenIds: promptTokenIds, tokenizer: context.tokenizer)
    let activeReasoningTag = detectActiveReasoningTail(
        promptTailText: promptTailText,
        configuration: context.configuration)
    if probe.rejectActiveReasoningEnvelope, let tag = activeReasoningTag {
        throw ProbabilityProbeError.activeReasoningEnvelope(tag: tag)
    }

    // Request-local parameters: speculative decoding strictly disabled for the probe.
    var probeParameters = parameters
    probeParameters.draftStrategy = nil
    if probeParameters.kvMode == .none, let coordinator = cacheCoordinator,
        coordinator.config.defaultKVMode != .none
    {
        probeParameters.kvMode = coordinator.config.defaultKVMode
    }

    // Run read-only prefix restore + prefill to obtain raw last-token logits.
    let evalResult = try evaluatePromptLastTokenLogits(
        input: input,
        promptTokenIds: promptTokenIds,
        model: context.model,
        parameters: probeParameters,
        cacheCoordinator: cacheCoordinator)

    let logProbsF32 = try rawLogProbabilities(from: evalResult.rawLogits)
    let vocabSize = logProbsF32.dim(0)
    let k = Swift.min(probe.topK, vocabSize)

    // Extract exact top-k using O(V) partition then sort top-k descending.
    let topEntries: [NextTokenEntry]
    if k == vocabSize {
        let lpHost = logProbsF32.asArray(Float.self)
        let sorted = lpHost.enumerated().sorted {
            $0.element != $1.element ? $0.element > $1.element : $0.offset < $1.offset
        }
        topEntries = sorted.map { idx, lp in
            NextTokenEntry(
                tokenID: idx,
                text: context.tokenizer.decode(tokenIds: [idx]),
                logprob: lp)
        }
    } else {
        let topIdxArr = argPartition(-logProbsF32, kth: k - 1, axis: -1)[0 ..< k]
        let topValArr = logProbsF32[topIdxArr]
        MLX.eval(topIdxArr, topValArr)
        let ids = topIdxArr.asArray(Int32.self).map(Int.init)
        let vals = topValArr.asArray(Float.self)
        let paired = zip(ids, vals).sorted {
            $0.1 != $1.1 ? $0.1 > $1.1 : $0.0 < $1.0
        }
        topEntries = paired.map { id, lp in
            NextTokenEntry(
                tokenID: id,
                text: context.tokenizer.decode(tokenIds: [id]),
                logprob: lp)
        }
    }

    // Resolve each requested TokenClass per model family and aggregate via logSumExp.
    var resolvedClassTokens: [TokenClass: [Int]] = [:]
    var classLogprob: [TokenClass: Float] = [:]
    var uniqueClassTokenIds: Set<Int> = []
    for tokenClass in probe.classes {
        let resolved = resolveTokenClass(
            tokenClass,
            configuration: context.configuration,
            tokenizer: context.tokenizer,
            vocabSize: vocabSize)
        resolvedClassTokens[tokenClass] = resolved
        for id in resolved { uniqueClassTokenIds.insert(id) }
    }

    // Gather all needed class logprobs in a single small GPU->CPU transfer.
    var logprobById: [Int: Float] = [:]
    if !uniqueClassTokenIds.isEmpty {
        let sortedIds = uniqueClassTokenIds.sorted()
        let gatherIdx = MLXArray(sortedIds.map(Int32.init))
        let gathered = logProbsF32[gatherIdx]
        MLX.eval(gathered)
        let values = gathered.asArray(Float.self)
        for (id, lp) in zip(sortedIds, values) {
            logprobById[id] = lp
        }
    }

    for tokenClass in probe.classes {
        let ids = resolvedClassTokens[tokenClass] ?? []
        let vals = ids.compactMap { logprobById[$0] }
        classLogprob[tokenClass] = stableLogSumExp(vals)
    }

    let source = ProbeSource(
        rawLogits: true,
        modelID: context.configuration.name,
        quantization: inferModelQuantizationSummary(context.model),
        toolCallFormat: context.configuration.toolCallFormat,
        reasoningParserName: context.configuration.reasoningParserName)

    return NextTokenResult(
        top: topEntries,
        classLogprob: classLogprob,
        resolvedClassTokens: resolvedClassTokens,
        source: source,
        cacheHitTokens: evalResult.cacheHitTokens,
        prefillTokens: evalResult.prefillTokens,
        forwardSteps: evalResult.forwardSteps,
        promptOpensReasoningEnvelope: activeReasoningTag != nil)
}

// MARK: - Internal Engine Helpers

internal struct PromptLogitsEvaluation {
    let rawLogits: MLXArray
    let cache: [KVCache]
    let cacheHitTokens: Int
    let prefillTokens: Int
    let forwardSteps: Int
}

internal func extractProbePromptTokenIds(from input: LMInput) -> [Int] {
    if let cached = input.text.tokenIds {
        return cached
    }
    let flat = input.text.tokens.reshaped(-1)
    if flat.size == 0 { return [] }
    MLX.eval(flat)
    return flat.asArray(Int32.self).map(Int.init)
}

internal func decodePromptTailText(promptTokenIds: [Int], tokenizer: any Tokenizer) -> String {
    let tailCount = Swift.min(promptTokenIds.count, 16)
    guard tailCount > 0 else { return "" }
    return tokenizer.decode(tokenIds: Array(promptTokenIds.suffix(tailCount)))
}

internal func detectActiveReasoningTail(
    promptTailText: String,
    configuration: ModelConfiguration
) -> String? {
    guard !promptTailText.isEmpty else { return nil }
    let trimmed = promptTailText.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return nil }

    let candidates: [String]
    if let parser = ReasoningParser.fromCapabilityName(configuration.reasoningParserName) {
        candidates = [parser.startTag] + parser.startTagAliases
    } else {
        candidates = ["<think>", "<|thought>", "<thought>", "<|channel>thought"]
    }
    for tag in candidates where !tag.isEmpty {
        if trimmed.hasSuffix(tag) {
            return tag
        }
    }
    return nil
}

/// Evaluate the prepared prompt to obtain the raw next-token logits `[1, 1, V]` (or `[V]`)
/// and live `cache` positioned at `promptTokenIds.count`.
///
/// Prefix-cache contract:
/// - Always probes `cacheCoordinator` with `skipExactDiskBoundary: true` so at least 1
///   trailing token remains to produce logits.
/// - When cold (`matched < N - 1`, `N >= 2`, text-only) and `cacheCoordinator != nil`,
///   prefills `0 ..< (N - 1)`, warms that `N - 1` boundary into `cacheCoordinator` if no
///   durable entry already exists (never overwriting or shortening longer entries), then
///   forwards the final token (`N - 1`) in 1 step. Subsequent probes or generations reuse
///   the exact `N - 1` cached prefix in 1 forward step.
internal func evaluatePromptLastTokenLogits(
    input: LMInput,
    promptTokenIds: [Int],
    model: any LanguageModel,
    parameters: GenerateParameters,
    cacheCoordinator: CacheCoordinator?
) throws -> PromptLogitsEvaluation {
    let totalTokens = promptTokenIds.count
    var cache = model.newCache(parameters: parameters)
    var cacheHitTokens = 0
    var inputForPrepare = input

    let saltPlan: CacheBoundarySaltPlan?
    if let coordinator = cacheCoordinator, !input.requiresPostPrepareCacheKey {
        let mediaSalt = computeCacheSalt(for: input, parameters: parameters, model: model)
        let plan = CacheBoundarySaltPlan.make(
            requestSalt: mediaSalt,
            input: input,
            lookupTokenIds: promptTokenIds,
            model: model,
            parameters: parameters)
        saltPlan = plan

        let fetchResult = coordinator.fetch(
            tokens: promptTokenIds,
            mediaSalt: plan.requestSalt,
            skipExactDiskBoundary: true,
            chainId: parameters.cacheChainId,
            mediaIndependentPrefix: plan.mediaIndependentPrefix)

        if case .hit(let matched, let remaining, _, let blocks, let ssmStates, let diskArrays) =
            fetchResult,
            matched > 0, matched < totalTokens, !remaining.isEmpty
        {
            let restored = restoreCacheFromCoordinatorFetch(
                matched: matched,
                blocks: blocks,
                ssmStates: ssmStates,
                diskArrays: diskArrays,
                into: &cache,
                coordinator: coordinator)
            if restored == matched {
                cacheHitTokens = matched
                let tailSlice = input.text.tokens[.ellipsis, matched...]
                let tailMask = input.text.mask?[.ellipsis, matched...]
                inputForPrepare = LMInput(
                    text: .init(tokens: tailSlice, mask: tailMask),
                    image: nil,
                    video: nil,
                    audio: nil)
            } else {
                // Failed/partial restore: reset cleanly and fall back to cold prefill.
                cache = model.newCache(parameters: parameters)
            }
        }
    } else {
        saltPlan = nil
    }

    if let positioned = model as? any RestoredPrefixPositionModel {
        positioned.prepareRestoredPrefixPositions(
            fullInput: input,
            restoredTokenCount: cacheHitTokens)
    }

    let prefillCount = totalTokens - cacheHitTokens
    let windowSize = parameters.prefillStepSize
    var forwardSteps = 0

    // Optional N-1 cache warming on cold text-only prompts: zero extra compute, works on
    // both trimmable and hybrid SSM/rotating models, never overwrites/shortens existing entries.
    if let coordinator = cacheCoordinator,
        let plan = saltPlan,
        coordinator.canPersistBoundaries,
        !input.hasMediaContent,
        !input.requiresPostPrepareCacheKey,
        cacheHitTokens < totalTokens - 1,
        totalTokens >= 2
    {
        let warmBoundary = totalTokens - 1
        let warmTokens = Array(promptTokenIds.prefix(warmBoundary))
        let warmSalt = plan.salt(forBoundary: warmBoundary)
        let alreadyOnDisk = coordinator.hasDurableDiskEntry(tokens: warmTokens, mediaSalt: warmSalt)

        if !alreadyOnDisk {
            let headLen = warmBoundary - cacheHitTokens
            if headLen > 0 {
                let headTokens = inputForPrepare.text.tokens[.ellipsis, 0 ..< headLen]
                let headMask = inputForPrepare.text.mask?[.ellipsis, 0 ..< headLen]
                let headInput = LMInput(text: .init(tokens: headTokens, mask: headMask))
                let headPrepared = try runPreparedForward(
                    input: headInput, model: model, cache: &cache, windowSize: windowSize)
                forwardSteps += Swift.max(1, (headLen + windowSize - 1) / windowSize)
                if case .tokens(let leftover) = headPrepared, leftover.tokens.size > 0 {
                    _ = try runSingleForward(tokens: leftover, model: model, cache: &cache)
                    forwardSteps += 1
                }
                MLX.eval(cache)

                // Store the N-1 boundary snapshot safely if within memory budget.
                if CacheStoreBudget.canStore(cache, ownsSnapshot: false) {
                    let snapshot = cache.map { $0.copy() }
                    let diskKVMode = selectivePromptBoundaryDiskKVMode(
                        cache: snapshot,
                        requested: parameters.kvMode,
                        compressForResidentRAM: coordinator.usesExactBoundaryResidentRAMTier)
                    let diskStoreCache = makeDiskStoreCache(
                        fromPromptBoundary: snapshot,
                        kvBits: parameters.kvBits,
                        kvGroupSize: parameters.kvGroupSize,
                        quantizedKVStart: parameters.quantizedKVStart,
                        kvMode: diskKVMode)
                    let requiresDiskRestore = cacheRequiresDiskBackedCoordinatorRestore(snapshot)
                    let perLayer = requiresDiskRestore ? [] : extractLayerData(from: snapshot)
                    let ssm = coordinator.isHybrid ? extractSSMStates(from: snapshot) : nil
                    coordinator.storeAfterGeneration(
                        promptTokens: warmTokens,
                        perLayerData: perLayer,
                        ssmStates: ssm,
                        cache: diskStoreCache,
                        mediaSalt: warmSalt,
                        chainId: parameters.cacheChainId,
                        isStableRoot: false,
                        isResumeBoundary: true,
                        isPostAnswer: false)
                }

                // Now forward the final single token to produce the exact next-token raw logits.
                let lastSlice = inputForPrepare.text.tokens[.ellipsis, headLen...]
                let lastMask = inputForPrepare.text.mask?[.ellipsis, headLen...]
                let lastOut = try runSingleForward(
                    tokens: .init(tokens: lastSlice, mask: lastMask),
                    model: model,
                    cache: &cache)
                forwardSteps += 1
                return PromptLogitsEvaluation(
                    rawLogits: lastOut.logits,
                    cache: cache,
                    cacheHitTokens: cacheHitTokens,
                    prefillTokens: prefillCount,
                    forwardSteps: forwardSteps)
            }
        }
    }

    // Standard single-pass prepare (warm N-1 hit => 1 forward step, or no coordinator).
    let prepared = try runPreparedForward(
        input: inputForPrepare, model: model, cache: &cache, windowSize: windowSize)
    let rawLogits: MLXArray
    switch prepared {
    case .logits(let output):
        rawLogits = output.logits
        forwardSteps += Swift.max(1, (prefillCount + windowSize - 1) / windowSize)
    case .tokens(let remainder):
        let prepSteps = Swift.max(0, (prefillCount - remainder.tokens.size + windowSize - 1) / windowSize)
        forwardSteps += prepSteps
        let out = try runSingleForward(tokens: remainder, model: model, cache: &cache)
        forwardSteps += 1
        rawLogits = out.logits
    }

    return PromptLogitsEvaluation(
        rawLogits: rawLogits,
        cache: cache,
        cacheHitTokens: cacheHitTokens,
        prefillTokens: prefillCount,
        forwardSteps: forwardSteps)
}

internal func runPreparedForward(
    input: LMInput,
    model: any LanguageModel,
    cache: inout [KVCache],
    windowSize: Int
) throws -> PrepareResult {
    try withError { error in
        let result = try PrefillLastRowLogitsScope.$isActive.withValue(true) {
            try model.prepare(input, cache: cache, windowSize: windowSize)
        }
        try error.check()
        return result
    }
}

internal func runSingleForward(
    tokens: LMInput.Text,
    model: any LanguageModel,
    cache: inout [KVCache]
) throws -> LMOutput {
    try withError { error in
        let inputTokens = tokens.tokens.ndim == 1 ? tokens.tokens[.newAxis] : tokens.tokens
        let output = PrefillLastRowLogitsScope.$isActive.withValue(true) {
            model(
                LMInput.Text(tokens: inputTokens, mask: tokens.mask),
                cache: cache,
                state: nil)
        }
        try error.check()
        return output
    }
}

/// Restores a coordinator fetch result into `cache` without mutating coordinator state.
/// Returns the restored token count (`0` on any mismatch).
private func restoreCacheFromCoordinatorFetch(
    matched: Int,
    blocks: [CacheBlock],
    ssmStates: [MLXArray]?,
    diskArrays: [String: MLXArray]?,
    into cache: inout [KVCache],
    coordinator: CacheCoordinator
) -> Int {
    if let diskArrays, !diskArrays.isEmpty {
        let restored = restoreDiskArraysIntoCache(diskArrays, into: &cache)
        if restored == matched {
            return restored
        }
        return 0
    }
    if !blocks.isEmpty {
        let restored = restorePagedBlocksIntoCache(
            blocks: blocks, ssmStates: ssmStates, into: &cache, coordinator: coordinator)
        if restored == matched {
            return restored
        }
    }
    return 0
}

private func restoreDiskArraysIntoCache(
    _ arrays: [String: MLXArray],
    into cache: inout [KVCache]
) -> Int {
    restoreFromDiskArrays(arrays, into: &cache)
}

private func restorePagedBlocksIntoCache(
    blocks: [CacheBlock],
    ssmStates: [MLXArray]?,
    into cache: inout [KVCache],
    coordinator: CacheCoordinator
) -> Int {
    let restored = restoreLayerData(
        from: blocks,
        into: cache,
        preserveStandardKVStorageDType: coordinator.config.preserveStandardKVStorageDType)
    coordinator.release(blocks: blocks)
    guard restored > 0 else { return 0 }
    if coordinator.isHybrid {
        guard let ssmStates, !ssmStates.isEmpty else { return 0 }
        restoreSSMStates(ssmStates, into: cache)
    }
    return restored
}

/// Computes exact FP32 log-probabilities `[V]` from raw logits `[1, S, V]`, `[S, V]`, or `[V]`.
internal func rawLogProbabilities(from rawLogits: MLXArray) throws -> MLXArray {
    let lastRow: MLXArray
    switch rawLogits.ndim {
    case 3:
        guard rawLogits.dim(0) >= 1, rawLogits.dim(1) >= 1, rawLogits.dim(2) >= 1 else {
            throw ProbabilityProbeError.invalidLogits("empty 3D logits shape \(rawLogits.shape)")
        }
        lastRow = rawLogits[0, rawLogits.dim(1) - 1, 0...]
    case 2:
        guard rawLogits.dim(0) >= 1, rawLogits.dim(1) >= 1 else {
            throw ProbabilityProbeError.invalidLogits("empty 2D logits shape \(rawLogits.shape)")
        }
        lastRow = rawLogits[rawLogits.dim(0) - 1, 0...]
    case 1:
        guard rawLogits.dim(0) >= 1 else {
            throw ProbabilityProbeError.invalidLogits("empty 1D logits shape \(rawLogits.shape)")
        }
        lastRow = rawLogits
    default:
        throw ProbabilityProbeError.invalidLogits("unexpected logits rank \(rawLogits.ndim)")
    }

    let f32 = lastRow.asType(.float32)
    let logProbs = logSoftmax(f32, axis: -1)
    let finiteCheck = isFinite(logProbs).all()
    MLX.eval(logProbs, finiteCheck)
    guard finiteCheck.item(Bool.self) else {
        throw ProbabilityProbeError.invalidLogits("non-finite values in raw logits")
    }
    return logProbs
}

internal func stableLogSumExp(_ values: [Float]) -> Float {
    guard !values.isEmpty else { return -.infinity }
    guard let maxVal = values.max(), maxVal.isFinite else { return -.infinity }
    var sum: Double = 0.0
    for v in values where v.isFinite {
        sum += Foundation.exp(Double(v - maxVal))
    }
    guard sum > 0 else { return -.infinity }
    return maxVal + Float(Foundation.log(sum))
}

// MARK: - Per-Family TokenClass Resolution

/// Resolve a semantic ``TokenClass`` to concrete vocabulary token IDs using the model's
/// own `ToolCallFormat`, `ReasoningParser`, and `Tokenizer`. Works across every tokenizer
/// family without depending on BPE ByteLevel grammar adapters.
public func resolveTokenClass(
    _ tokenClass: TokenClass,
    configuration: ModelConfiguration,
    tokenizer: any Tokenizer,
    vocabSize: Int
) -> [Int] {
    let unkId = tokenizer.unknownTokenId

    func validId(_ id: Int?) -> Int? {
        guard let id, id >= 0, id < vocabSize else { return nil }
        if let unkId, id == unkId { return nil }
        return id
    }

    func resolveMarkers(_ markers: [String]) -> [Int] {
        var ids = Set<Int>()
        for marker in markers where !marker.isEmpty {
            if let direct = validId(tokenizer.convertTokenToId(marker)) {
                ids.insert(direct)
            } else {
                let encoded = tokenizer.encode(text: marker, addSpecialTokens: false)
                if let first = validId(encoded.first) {
                    ids.insert(first)
                }
            }
        }
        return ids.sorted()
    }

    switch tokenClass {
    case .tokens(let rawIds):
        return Array(Set(rawIds.filter { $0 >= 0 && $0 < vocabSize })).sorted()

    case .endOfTurn:
        var ids = Set<Int>()
        if let eos = validId(tokenizer.eosTokenId) {
            ids.insert(eos)
        }
        for eosId in configuration.eosTokenIds {
            if let v = validId(eosId) { ids.insert(v) }
        }
        for tok in configuration.extraEOSTokens where !tok.isEmpty {
            if let direct = validId(tokenizer.convertTokenToId(tok)) {
                ids.insert(direct)
            } else {
                let encoded = tokenizer.encode(text: tok, addSpecialTokens: false)
                if encoded.count == 1, let only = validId(encoded.first) {
                    ids.insert(only)
                }
            }
        }
        return ids.sorted()

    case .reasoningStart:
        let markers: [String]
        if let parser = ReasoningParser.fromCapabilityName(configuration.reasoningParserName) {
            markers = [parser.startTag] + parser.startTagAliases
        } else {
            markers = ["<think>", "<|thought>", "<thought>", "<|channel>thought"]
        }
        return resolveMarkers(markers)

    case .toolCallStart:
        let format = configuration.toolCallFormat ?? .json
        return resolveMarkers(toolCallStartMarkers(for: format))
    }
}

/// Canonical opening markers per ``ToolCallFormat`` for `.toolCallStart` class resolution.
internal func toolCallStartMarkers(for format: ToolCallFormat) -> [String] {
    var markers: [String] = []
    if let startTag = format.createParser().startTag, !startTag.isEmpty {
        markers.append(startTag)
    }
    switch format {
    case .json, .xmlFunction, .mimo, .step, .nemotron:
        markers.append("<tool_call>")
    case .lfm2:
        markers.append("<|tool_call_start|>")
    case .glm4:
        markers.append(contentsOf: ["<tool_call>", "<arg_key>"])
    case .gemma:
        markers.append("<start_function_call>")
    case .gemma4:
        markers.append("<|tool_call>")
    case .kimiK2, .k2Horizon:
        markers.append(contentsOf: ["<|tool_calls_section_begin|>", "<|tool_call_begin|>"])
    case .minimaxM2:
        markers.append(contentsOf: ["<minimax:tool_call>", "<invoke"])
    case .minimaxM3:
        markers.append(contentsOf: ["]<]minimax[>[<tool_call>", "<tool_call>"])
    case .minicpm5:
        markers.append(contentsOf: ["<tool_call>", "<function"])
    case .mistral:
        markers.append("[TOOL_CALLS]")
    case .llama3:
        markers.append("<|python_tag|>")
    case .dsml:
        markers.append("<｜DSML｜tool_calls>")
    case .dsmlV41:
        markers.append("<｜DSML｜ calls>")
    case .zayaXml:
        markers.append("<zyphra_tool_call>")
    case .atem:
        markers.append("<atem:function_calls>")
    case .hunyuan:
        markers.append(contentsOf: ["<tool_calls>", "<tool_call>"])
    case .inkling:
        markers.append(contentsOf: ["<|content_invoke_tool_json|>", "<|message_model|>"])
    case .ernie55:
        markers.append(contentsOf: ["<tool_call>", "<invoke"])
    }
    // Preserve order while deduplicating.
    var seen = Set<String>()
    return markers.filter { seen.insert($0).inserted }
}

internal func inferModelQuantizationSummary(_ model: any LanguageModel) -> String? {
    guard let module = model as? Module else { return nil }
    var bitSet = Set<Int>()
    var groupSet = Set<Int>()
    var modeSet = Set<String>()
    for (_, leaf) in module.leafModules().flattened() {
        if let q = leaf as? QuantizedLinear {
            bitSet.insert(q.bits)
            groupSet.insert(q.groupSize)
            modeSet.insert(q.mode.rawValue)
        } else if let qs = leaf as? QuantizedSwitchLinear {
            bitSet.insert(qs.bits)
            groupSet.insert(qs.groupSize)
            modeSet.insert(qs.mode.rawValue)
        }
    }
    guard !bitSet.isEmpty else { return nil }
    let bitsDesc = bitSet.sorted().map(String.init).joined(separator: ",")
    let gsDesc = groupSet.sorted().map { "g\($0)" }.joined(separator: ",")
    let modeDesc = modeSet.sorted().joined(separator: "+")
    return "\(modeDesc)-\(bitsDesc)bit-\(gsDesc)"
}
