// Copyright © 2026 Osaurus AI. All rights reserved.

import Foundation
import MLX

/// A model whose MTP heads ship as a nested drafter: the folder mlx-vlm's MTP splitter writes beside the
/// target (`<bundle>/mtp/`), with a config.json of its own (a `*_mtp` model_type and
/// `text_config.num_mtp_layers`) and safetensors whose names lack the model's MTP prefix. Granite Docling v2
/// ships its heads so. The base load skips that folder, because it has its own config.json; when native MTP
/// is loaded, `loadWeights` merges the drafter's tensors under `nativeMTPNestedDrafterPrefix`.
public protocol NativeMTPNestedDrafterModel {
    /// The drafter's folder within the bundle, or nil when this instance has no heads to fill.
    var nativeMTPNestedDrafterDirectory: String? { get }

    /// The prefix of the drafter's tensors in this model, such as "mtp.".
    var nativeMTPNestedDrafterPrefix: String { get }
}

public enum NativeMTPNestedDrafter {
    /// The folder's config, when it declares a split MTP drafter: a `*_mtp` model_type and a positive
    /// `num_mtp_layers` (in `text_config`, or at the top level).
    static func drafterLayers(in directory: URL) -> Int? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")),
            let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let type = config["model_type"] as? String, type.lowercased().hasSuffix("_mtp")
        else { return nil }
        let text = (config["text_config"] as? [String: Any]) ?? config
        guard let layers = (text["num_mtp_layers"] as? NSNumber)?.intValue, layers > 0 else { return nil }
        return layers
    }

    /// The drafter's safetensors in name order.
    static func shards(in directory: URL) -> [URL] {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil)) ?? []
        return files.filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// The drafter's tensors under the model's names, or nil when the model wants none or the bundle has
    /// no drafter folder. Throws when the folder is a drafter without tensors, or two shards name a tensor
    /// twice.
    public static func load(at modelDirectory: URL, model: any NativeMTPNestedDrafterModel) throws
        -> [String: MLXArray]?
    {
        guard let folder = model.nativeMTPNestedDrafterDirectory else { return nil }
        let directory = modelDirectory.appendingPathComponent(folder, isDirectory: true)
        guard drafterLayers(in: directory) != nil else { return nil }
        let urls = shards(in: directory)
        guard !urls.isEmpty else {
            throw JangLoaderError.invalidConfig("the MTP drafter in \(directory.path) has no safetensors")
        }
        var weights = [String: MLXArray]()
        for url in urls {
            for (name, value) in try MLX.loadArrays(url: url) {
                guard weights.updateValue(value, forKey: model.nativeMTPNestedDrafterPrefix + name) == nil
                else {
                    throw JangLoaderError.invalidConfig("duplicate MTP drafter tensor: \(name)")
                }
            }
        }
        return weights
    }
}
