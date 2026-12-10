// Copyright © 2026 Osaurus AI. All rights reserved.
// SPDX-License-Identifier: MIT

import Foundation
import MLXLMCommon

/// Amazon Ergo JANGHT bundle preparation (`model_type: "ergo"` with JANGT/JANGH routed experts).
struct ErgoJANGHPreparation {
    let configuration: ErgoConfiguration
    let banks: JANGHModelPreparation
    let ordinaryConfiguration: Data

    static func loadIfDeclared(directory: URL, configurationData: Data) throws -> Self? {
        guard let root = try JSONSerialization.jsonObject(with: configurationData) as? [String: Any],
            root["model_type"] as? String == "ergo",
            JANGHModelPreparation.declaresCustomFormat(configuration: configurationData, sidecar: nil)
        else { return nil }

        let config = try JSONDecoder.json5().decode(ErgoConfiguration.self, from: configurationData)
        let banks = try JANGHModelPreparation(
            directory: directory,
            configuration: configurationData,
            sidecar: nil,
            layout: .init(
                modelType: "ergo",
                hiddenSize: config.hiddenSize,
                intermediateSize: config.moeIntermediateSize,
                expertCount: config.numExperts,
                sparseLayers: Set(config.numDenseBlocks ..< config.numHiddenLayers),
                routesPerToken: config.numExpertsPerTok
            ),
            allowsUnalignedResidentRegions: true
        )
        return Self(
            configuration: config,
            banks: banks,
            ordinaryConfiguration: banks.ordinaryConfiguration
        )
    }

    func construct() throws -> ErgoModel {
        let model = ErgoModel(configuration)
        model.installRoutedExperts(try banks.makeRelu2RoutedExperts())
        model.excludedTensorNames = banks.excludedTensorNames
        return model
    }
}
