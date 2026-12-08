// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Loader for the IEEE Vis 2004 contest "Hurricane Isabel" dataset: big-endian float32 files
// named e.g. CLOUDf01.bin on a 500 x 500 x 100 grid (x = longitude fastest), 48 timesteps.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../volume.h"
#include "../types/vectorTypes.h"
#include "../types/vectorField3d.h"

namespace vis
{
    struct IsabelConfig
    {
        std::string dataDir = "./data/isabel/";

        static constexpr int fullWidth  = 500;
        static constexpr int fullHeight = 500;
        static constexpr int fullDepth  = 100;

        /// Timesteps are 1-based.
        static constexpr int totalTimesteps = 48;

        static constexpr float missingValue = 1.0e35f;
        static constexpr float missingThreshold = 1.0e30f;
    };

    enum class IsabelVariable : uint8_t
    {
        Cloud,
        Precip,
        QCloud,
        QGraup,
        QIce,
        QRain,
        QSnow,
        QVapor,
        Pressure,  ///< Pa
        Temperature, ///< °C
        WindW,     ///< Vertical, m/s.
        WindU,     ///< East-west, m/s.
        WindV,     ///< North-south, m/s.
    };

    /// Filename prefix, e.g. "CLOUD".
    [[nodiscard]] std::string isabelVariableName(IsabelVariable var);

    struct IsabelScalarResult
    {
        std::shared_ptr<Volume3D> volume;
        bool success = false;
        std::string error;
        float valueMin = 0.0f;
        float valueMax = 0.0f;
        size_t missingCount = 0;
    };

    struct IsabelVectorResult
    {
        std::shared_ptr<VectorField3D> field;
        bool success = false;
        std::string error;
        float maxMagnitude = 0.0f;
    };

    /// timestep is 1-based; subsample is the downsampling factor (1 = full).
    [[nodiscard]] IsabelScalarResult loadIsabelScalar(
        IsabelVariable var,
        int timestep,
        const IsabelConfig& config = {},
        int subsample = 1);

    /// U, V and W combined into one VectorField3D.
    [[nodiscard]] IsabelVectorResult loadIsabelWind(
        int timestep,
        const IsabelConfig& config = {},
        int subsample = 1);

    /// First data search path (dataPaths.h) holding the Isabel files, with a trailing separator;
    /// empty when none does.
    [[nodiscard]] std::string findIsabelDataDir();
}
