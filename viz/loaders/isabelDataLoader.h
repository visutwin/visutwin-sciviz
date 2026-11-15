//
// Hurricane Isabel dataset loader.
//
// Reads the IEEE Visualization 2004 Contest "Hurricane Isabel" dataset:
//   - Raw big-endian float32 arrays, optionally gzip-compressed (.bin.gz)
//   - Fixed grid: 500 x 500 x 100 (lat x lon x altitude)
//   - 13 scalar/vector variables, 48 timesteps (t=1..48)
//   - Missing data sentinel: 1.0e35f (replaced with 0.0 during load)
//
// File naming convention:
//   {VARIABLEf}{TIMESTEP:02d}.bin    (e.g., CLOUDf01.bin, Uf01.bin)
//   {VARIABLEf}{TIMESTEP:02d}.bin.gz (gzip-compressed variant)
//
// Variables:
//   Scalar: CLOUD, PRECIP, QCLOUD, QGRAUP, QICE, QRAIN, QSNOW, QVAPOR, P, TC, W
//   Vector: U (east-west wind), V (north-south wind)
//   Derived: WIND = sqrt(U^2 + V^2 + W^2)
//
// The grid index is: data[x + 500 * (y + 500 * z)]
// where x varies fastest (longitude), y is latitude, z is altitude.
//
// For the visual demo, this loader also supports loading reduced subsets
// (downsampled or subregion) to keep memory manageable.
//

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
    /// Isabel dataset configuration.
    struct IsabelConfig
    {
        /// Root directory containing the Isabel binary files.
        std::string dataDir = "./data/isabel/";

        /// Full Isabel grid dimensions.
        static constexpr int fullWidth  = 500;
        static constexpr int fullHeight = 500;
        static constexpr int fullDepth  = 100;

        /// Total timesteps (1-indexed: t=1..48).
        static constexpr int totalTimesteps = 48;

        /// Missing data sentinel value.
        static constexpr float missingValue = 1.0e35f;
        static constexpr float missingThreshold = 1.0e30f;
    };

    /// Available Isabel scalar variables.
    enum class IsabelVariable : uint8_t
    {
        Cloud,     ///< CLOUD  — cloud mixing ratio
        Precip,    ///< PRECIP — total precipitation
        QCloud,    ///< QCLOUD — cloud water mixing ratio
        QGraup,    ///< QGRAUP — graupel mixing ratio
        QIce,      ///< QICE   — ice mixing ratio
        QRain,     ///< QRAIN  — rain mixing ratio
        QSnow,     ///< QSNOW  — snow mixing ratio
        QVapor,    ///< QVAPOR — water vapor mixing ratio
        Pressure,  ///< P      — pressure (Pa)
        Temperature, ///< TC   — temperature (°C)
        WindW,     ///< W      — vertical wind (m/s)
        WindU,     ///< U      — east-west wind (m/s)
        WindV,     ///< V      — north-south wind (m/s)
    };

    /// Get the filename prefix for an Isabel variable.
    [[nodiscard]] std::string isabelVariableName(IsabelVariable var);

    /// Result of loading an Isabel scalar variable.
    struct IsabelScalarResult
    {
        std::shared_ptr<Volume3D> volume;
        bool success = false;
        std::string error;
        float valueMin = 0.0f;
        float valueMax = 0.0f;
        size_t missingCount = 0;
    };

    /// Result of loading Isabel wind vectors.
    struct IsabelVectorResult
    {
        std::shared_ptr<VectorField3D> field;
        bool success = false;
        std::string error;
        float maxMagnitude = 0.0f;
    };

    /// Load a single Isabel scalar variable at a given timestep.
    ///
    /// If the full-resolution file is not found, tries to create a synthetic
    /// fallback using the procedural generators (for demo purposes).
    ///
    /// @param var       The scalar variable to load
    /// @param timestep  Timestep (1-based, 1..48)
    /// @param config    Dataset configuration
    /// @param subsample Downsample factor (1=full, 2=half, 4=quarter, etc.)
    [[nodiscard]] IsabelScalarResult loadIsabelScalar(
        IsabelVariable var,
        int timestep,
        const IsabelConfig& config = {},
        int subsample = 1);

    /// Load Isabel wind vector field (U, V, W components) at a given timestep.
    ///
    /// Combines the three scalar wind components into a single VectorField3D.
    [[nodiscard]] IsabelVectorResult loadIsabelWind(
        int timestep,
        const IsabelConfig& config = {},
        int subsample = 1);

    /// The directory holding the Isabel files (CLOUDf01.bin, ...) among the data search paths
    /// (dataPaths.h: VISUTWIN_DATA_PATH and its "isabel" subfolders, then data/isabel), with a
    /// trailing separator; empty when none has them.
    [[nodiscard]] std::string findIsabelDataDir();
}
