import Foundation
import MLX
import MLXHuggingFace
import MLXNN
import Testing
@preconcurrency import VMLXTokenizers
@testable import MLXLMCommon
@testable import MLXVLM

/// Granite Docling v2's native MTP on a released MLX bundle. It loads the bundle with its `mtp/` heads, decodes
/// each page greedily with plain decoding and with native MTP, and requires the same tokens. The native-MTP
/// verifier reproduces a plain decoding step bit for bit for 2 to 8 verify rows (`NativeMTPDepthPolicy`), so
/// this holds in bfloat16 too. It reports both decode rates, the acceptance, and the number of drafts accepted
/// in each verify cycle.
///
/// `GRANITE_DOCLING_BUNDLE`: the bundle directory. `GRANITE_DOCLING_MTP_PAGES`: page images, separated by ":".
/// Skipped unless both are set. Optional: `GRANITE_DOCLING_MTP_DEPTH` (3), `GRANITE_DOCLING_MTP_TOKENS` (400),
/// `GRANITE_DOCLING_MTP_ROUTES` ("coarse", or "coarse,fine" on the 500M), `GRANITE_DOCLING_FP32=1` (float32),
/// `GRANITE_DOCLING_MTP_FIXED=1` (fixed depth; with `VMLX_NATIVE_MTP_AR_SAFETY=0` and
/// `VMLX_NATIVE_MTP_DISABLE_ADAPTIVE=1` every cycle drafts at that depth, as mlx-vlm does with block size
/// depth + 1), `GRANITE_DOCLING_MTP_TRACE=<file>` (writes the accepted drafts per cycle as JSON).
@Suite("Granite Docling v2 native MTP on a released bundle", .serialized)
struct GraniteDoclingMTPBundleTests {
    static func clock() -> Double { ProcessInfo.processInfo.systemUptime }

    @Test("Native MTP decodes each page exactly as plain greedy decoding")
    func mtpMatchesPlainGreedy() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let bundle = env["GRANITE_DOCLING_BUNDLE"], let pageList = env["GRANITE_DOCLING_MTP_PAGES"]
        else { return }
        let depth = Int(env["GRANITE_DOCLING_MTP_DEPTH"] ?? "") ?? 3
        let budget = Int(env["GRANITE_DOCLING_MTP_TOKENS"] ?? "") ?? 400
        let routes = (env["GRANITE_DOCLING_MTP_ROUTES"] ?? "coarse").split(separator: ",").map(String.init)
        let fixed = env["GRANITE_DOCLING_MTP_FIXED"] == "1"

        let context = try await NativeMTPActivation.$explicitRequestOverride.withValue(true) {
            try await NativeMTPActivation.$manualDepthOverride.withValue(depth) {
                try await VLMModelFactory.shared.load(
                    from: URL(fileURLWithPath: bundle), using: #huggingFaceTokenizerLoader())
            }
        }
        let model = try #require(context.model as? GraniteDocling)
        #expect(model.nativeMTPAvailable, "the bundle's mtp/ heads loaded")
        if env["GRANITE_DOCLING_FP32"] == "1" {
            let upcast = model.parameters().flattened().map { key, value in
                (key, value.dtype == .bfloat16 || value.dtype == .float16 ? value.asType(.float32) : value)
            }
            try model.update(parameters: ModuleParameters.unflattened(upcast), verify: .none)
            eval(model)
        }
        let eos = context.tokenizer.eosTokenId
        var trace: [String: [Int]] = [:]

        for page in pageList.split(separator: ":").map(String.init) {
            for route in routes {
                let name = URL(fileURLWithPath: page).deletingPathExtension().lastPathComponent + "-" + route
                let input = UserInput(
                    chat: [.user("<doclang>", images: [.url(URL(fileURLWithPath: page))])],
                    additionalContext: ["fine_route": route == "fine"])
                let prepared = try await context.processor.prepare(input: input)

                var plain = try TokenIterator(
                    input: prepared, model: model, parameters: GenerateParameters(maxTokens: budget, temperature: 0))
                var expected: [Int] = []
                var start = Self.clock()
                while expected.count < budget, let token = plain.next() {
                    if expected.isEmpty { start = Self.clock() }
                    expected.append(token)
                    if token == eos { break }
                }
                let plainRate = Double(expected.count - 1) / Swift.max(Self.clock() - start, 1e-9)

                var parameters = GenerateParameters(maxTokens: budget, temperature: 0)
                parameters.draftStrategy = .nativeMTP(depth: depth)
                if fixed { parameters.nativeMTPDepthPolicy = .fixed }
                var mtp = try NativeMTPTokenIterator(
                    input: prepared, model: model, parameters: parameters, depth: depth)
                var tokens: [Int] = []
                // Tokens emitted per verify cycle; cycle 0 is the seed. Each refill of `next()` is one step, a verify
                // cycle or one plain-decoding token (the governor's seed steps and pauses), which belongs to no cycle.
                var perCycle: [Int: Int] = [:]
                var plainSteps = 0
                start = Self.clock()
                while tokens.count < budget, let token = mtp.next() {
                    if tokens.isEmpty { start = Self.clock() }
                    tokens.append(token)
                    if mtp.autoregressiveFallbackTokenCount > plainSteps {
                        plainSteps = mtp.autoregressiveFallbackTokenCount
                    } else {
                        perCycle[mtp.verifyCalls, default: 0] += 1
                    }
                    if token == eos { break }
                }
                let mtpRate = Double(tokens.count - 1) / Swift.max(Self.clock() - start, 1e-9)

                let agree = zip(tokens, expected).prefix { $0 == $1 }.count
                #expect(tokens == expected, "\(name): native MTP parts from plain decoding at token \(agree)")
                let accepted = perCycle.keys.sorted().filter { $0 > 0 }.map { perCycle[$0]! - 1 }
                trace[name] = accepted
                let mean = accepted.isEmpty ? 0 : Double(accepted.reduce(0, +)) / Double(accepted.count)
                print(
                    "[GraniteDocling MTP] \(name): \(tokens.count) tokens, agree \(agree); plain "
                        + String(format: "%.1f", plainRate) + " tok/s, native MTP depth \(depth) "
                        + String(format: "%.1f", mtpRate) + " tok/s (x"
                        + String(format: "%.2f", mtpRate / Swift.max(plainRate, 1e-9)) + "); cycles \(mtp.verifyCalls), "
                        + "accepted/cycle " + String(format: "%.2f", mean) + ", full accepts \(mtp.bonusCount), "
                        + "rejections \(mtp.rejectedCount), AR fallback tokens \(mtp.autoregressiveFallbackTokenCount)")
            }
        }
        if let path = env["GRANITE_DOCLING_MTP_TRACE"] {
            try JSONSerialization.data(withJSONObject: trace, options: [.sortedKeys])
                .write(to: URL(fileURLWithPath: path))
        }
    }
}
