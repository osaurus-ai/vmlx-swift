import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@testable import MLXVLM

/// Muse Glimmer 1.0 samples its learned position table with `meshgrid(pos_h, pos_w, indexing="xy")`, 1.5
/// (`use_ij_pos_encoding`) with "ij". On a square grid both give the same, so only other shapes can tell them apart.
@Suite("Muse Glimmer position order", .serialized)
struct MuseGlimmerPositionOrderTests {
    /// The position term of each patch over a 4 × 4 table whose cells hold their row and column, 11 to 44.
    private func positions(ij: Bool?, _ grids: [(Int, Int)]) async throws -> [Float] {
        let flag = ij.map { "\"use_ij_pos_encoding\": \($0)," } ?? ""
        let config = try JSONDecoder().decode(
            MuseGlimmerVisionConfiguration.self,
            from: Data(
                """
                {\(flag) "hidden_size": 16, "intermediate_size": 16, "num_attention_heads": 2, "num_hidden_layers": 1,
                 "patch_size": 2, "patch_temporal": 2, "merge_size": 2, "pos_emb_height": 4, "pos_emb_width": 4}
                """.utf8))
        let frames = grids.map { THW(1, $0.0, $0.1) }
        return try await MLXMetalTestLock.withLock {
            let tower = MuseGlimmerVisionModel(config)
            let cells: [Float] = [11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34, 41, 42, 43, 44]
            tower.update(
                parameters: ModuleParameters.unflattened([
                    "patch_embedder.position_embedding_table.weight": repeated(
                        MLXArray(cells)[0..., .newAxis], count: 16, axis: 1)
                ]))
            // The patch projection has no bias, so blank patches leave the position term alone.
            let patches = MLXArray.zeros([frames.map(\.product).reduce(0, +), 2 * 3 * 2 * 2])
            var embedded: MLXArray?
            _ = tower(patches, frames: frames) { stage, h in if stage == "embedder" { embedded = h } }
            return try #require(embedded)[0..., 0].asArray(Float.self)
        }
    }

    // Values of torch.nn.functional.grid_sample(mode="bilinear", padding_mode="zeros", align_corners=False).
    private static let xy: [Float] = [11.5, 13.5, 21.5, 23.5, 31.5, 33.5, 41.5, 43.5]
    private static let ij: [Float] = [16, 17, 18, 19, 36, 37, 38, 39]

    @Test("1.0 reads the table in xy order", arguments: [false, nil]) func first(ij: Bool?) async throws {
        #expect(try await positions(ij: ij, [(2, 4)]) == Self.xy)
    }

    @Test("1.5 reads it in ij order") func second() async throws {
        #expect(try await positions(ij: true, [(2, 4)]) == Self.ij)
    }

    @Test("Each picture is read by its own shape") func severalPictures() async throws {
        #expect(try await positions(ij: false, [(2, 4), (4, 2)]) == Self.xy + Self.ij)
        #expect(try await positions(ij: true, [(2, 4), (4, 2)]) == Self.ij + Self.xy)
    }
}
