// Smoke test CLI for AIguardPII (Chinese PII token classification).
// Usage: swift run AIguardSmoke <model_dir> [text...]

import AIguardPII
import Foundation

@main
struct AIguardSmoke {
    static func main() throws {
        let args = Array(CommandLine.arguments.dropFirst())
        let jsonMode = args.contains("--json")
        let filteredArgs = args.filter { $0 != "--json" }
        guard let dirPath = filteredArgs.first else {
            fputs("Usage: AIguardSmoke [--json] <model_dir> [text...]\n", stderr)
            exit(1)
        }
        let dir = URL(fileURLWithPath: dirPath)
        let loadStart = Date()
        let detector = try AIguardPII(directory: dir)
        let loadMs = Date().timeIntervalSince(loadStart) * 1000
        if !jsonMode {
            print(String(format: "Loaded AIguardPII in %.1f ms (labels=%d)", loadMs, detector.config.numLabels))
        }

        let samples: [String]
        if filteredArgs.count > 1 {
            samples = Array(filteredArgs.dropFirst())
        } else {
            samples = [
                "你好，我叫张三，身份证号是110101199001011234，手机号13800138000。",
                "今天天气很好，我去超市买了苹果、香蕉和牛奶，花了五十块钱，顺便在公园散步了一个小时。",
                "请帮我写一段Python代码，用二分查找在有序数组中查找目标值，并返回其索引。如果没有找到就返回-1。",
                "请查一下我的顺丰快递SF0642806007386，还有EMS单号9895844345593，圆通单号YT530178350300。",
            ]
        }

        if jsonMode {
            var rows: [[String: Any]] = []
            for text in samples {
                let toks = detector.tokenizer.encode(text)
                let spans = detector.detect(text)
                rows.append([
                    "text": text,
                    "token_ids": toks.map(\.id),
                    "offsets": toks.map { [$0.range.lowerBound, $0.range.upperBound] },
                    "entities": spans.map {
                        [
                            "type": $0.type,
                            "text": $0.text,
                            "start": $0.range.lowerBound,
                            "end": $0.range.upperBound,
                            "score": Double($0.score),
                        ]
                    },
                ])
            }
            let data = try JSONSerialization.data(withJSONObject: rows, options: [])
            print(String(decoding: data, as: UTF8.self))
            return
        }

        for text in samples {
            let t0 = Date()
            let spans = detector.detect(text)
            let ms = Date().timeIntervalSince(t0) * 1000
            print(String(format: "\n[%.1f ms] ", ms) + text)
            if spans.isEmpty {
                print("  (no PII detected)")
            } else {
                for s in spans {
                    let scoreStr = String(format: "%.3f", s.score)
                    print("  \(s.type)  \(s.text)  [\(s.range.lowerBound)..<\(s.range.upperBound)]  score=\(scoreStr)")
                }
            }
        }
    }
}
