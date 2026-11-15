// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
//
#include "isabelDataLoader.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>

#include <spdlog/spdlog.h>

#include "dataPaths.h"

namespace vis
{
    std::string isabelVariableName(IsabelVariable var)
    {
        switch (var) {
            case IsabelVariable::Cloud:       return "CLOUD";
            case IsabelVariable::Precip:      return "PRECIP";
            case IsabelVariable::QCloud:      return "QCLOUD";
            case IsabelVariable::QGraup:      return "QGRAUP";
            case IsabelVariable::QIce:        return "QICE";
            case IsabelVariable::QRain:       return "QRAIN";
            case IsabelVariable::QSnow:       return "QSNOW";
            case IsabelVariable::QVapor:      return "QVAPOR";
            case IsabelVariable::Pressure:    return "P";
            case IsabelVariable::Temperature: return "TC";
            case IsabelVariable::WindW:       return "W";
            case IsabelVariable::WindU:       return "U";
            case IsabelVariable::WindV:       return "V";
        }
        return "UNKNOWN";
    }

    namespace detail_isabel
    {
        /// Byte-swap a 32-bit float from big-endian to host order.
        inline float swapFloat32(float val)
        {
            uint32_t bits;
            std::memcpy(&bits, &val, sizeof(bits));
            bits = ((bits >> 24) & 0x000000FF) |
                   ((bits >> 8)  & 0x0000FF00) |
                   ((bits << 8)  & 0x00FF0000) |
                   ((bits << 24) & 0xFF000000);
            float result;
            std::memcpy(&result, &bits, sizeof(result));
            return result;
        }

        /// Check system endianness.
        inline bool isLittleEndian()
        {
            const uint32_t test = 1;
            return *reinterpret_cast<const uint8_t*>(&test) == 1;
        }

        /// Build filename for a given variable and timestep.
        inline std::string buildFilename(
            const std::string& dataDir,
            IsabelVariable var, int timestep)
        {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s%sf%02d.bin",
                dataDir.c_str(),
                isabelVariableName(var).c_str(),
                timestep);
            return std::string(buf);
        }

        /// Read raw big-endian float32 data from a file.
        /// Returns empty vector on failure.
        [[nodiscard]] inline std::vector<float> readRawFloat32(
            const std::string& path,
            size_t expectedCount)
        {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file.is_open()) {
                return {};
            }

            const auto fileSize = static_cast<size_t>(file.tellg());
            file.seekg(0, std::ios::beg);

            // Raw float32: 4 bytes per value
            const size_t expectedSize = expectedCount * sizeof(float);
            if (fileSize < expectedSize) {
                spdlog::warn("[Isabel] File {} is {} bytes, expected {} — reading what's available",
                    path, fileSize, expectedSize);
            }

            const size_t readCount = std::min(fileSize / sizeof(float), expectedCount);
            std::vector<float> data(readCount);
            file.read(reinterpret_cast<char*>(data.data()),
                      static_cast<std::streamsize>(readCount * sizeof(float)));

            // Byte-swap from big-endian if needed
            if (isLittleEndian()) {
                for (auto& v : data) {
                    v = swapFloat32(v);
                }
            }

            return data;
        }

    } // namespace detail_isabel

    IsabelScalarResult loadIsabelScalar(
        IsabelVariable var,
        int timestep,
        const IsabelConfig& config,
        int subsample)
    {
        IsabelScalarResult result;

        const std::string path = detail_isabel::buildFilename(config.dataDir, var, timestep);
        spdlog::info("[Isabel] Loading {} (timestep {}): {}", isabelVariableName(var), timestep, path);

        const size_t fullCount = static_cast<size_t>(IsabelConfig::fullWidth) *
                                 static_cast<size_t>(IsabelConfig::fullHeight) *
                                 static_cast<size_t>(IsabelConfig::fullDepth);

        auto rawData = detail_isabel::readRawFloat32(path, fullCount);
        if (rawData.empty()) {
            result.error = "Cannot read file: " + path;
            spdlog::warn("[Isabel] {}", result.error);
            return result;
        }

        // Determine source grid dimensions after subsampling.
        const int srcW = IsabelConfig::fullWidth  / std::max(1, subsample);  // longitude
        const int srcH = IsabelConfig::fullHeight / std::max(1, subsample);  // latitude
        const int srcD = IsabelConfig::fullDepth  / std::max(1, subsample);  // altitude

        // Remap axes for engine Y-up convention.
        // Isabel grid: X=longitude, Y=latitude, Z=altitude (thin, 100 voxels).
        // Engine:      X=right,     Y=up,       Z=depth.
        // Mapping:     grid-X → vol dim 0 (engine X),
        //              grid-Z → vol dim 1 (engine Y, up),
        //              grid-Y → vol dim 2 (engine Z, depth).
        const int outW = srcW;   // longitude  → engine X
        const int outH = srcD;   // altitude   → engine Y (up)
        const int outD = srcH;   // latitude   → engine Z (depth)

        auto vol = std::make_shared<Volume3D>();
        vol->dims = {outW, outH, outD};

        // Domain centered at origin.  PVM header spacing: (4.0, 4.0, 3.0).
        constexpr float spacingLon = 4.0f;   // per grid-X voxel
        constexpr float spacingLat = 4.0f;   // per grid-Y voxel
        constexpr float spacingAlt = 3.0f;   // per grid-Z voxel
        const float extX = static_cast<float>(outW) * spacingLon;   // engine X
        const float extY = static_cast<float>(outH) * spacingAlt;   // engine Y (altitude)
        const float extZ = static_cast<float>(outD) * spacingLat;   // engine Z (latitude)
        vol->domain = {
            {-extX * 0.5f, -extY * 0.5f, -extZ * 0.5f},
            { extX * 0.5f,  extY * 0.5f,  extZ * 0.5f}
        };
        vol->spacing = {spacingLon, spacingAlt, spacingLat};

        const size_t outCount = static_cast<size_t>(outW) * static_cast<size_t>(outH) * static_cast<size_t>(outD);
        vol->data.resize(outCount);
        vol->missing.assign(outCount, 0);

        float minVal = std::numeric_limits<float>::max();
        float maxVal = std::numeric_limits<float>::lowest();
        size_t missing = 0;

        // Read source data and remap: src(x,y,z) → vol(x, z, y)
        // where src-x=longitude, src-y=latitude, src-z=altitude.
        for (int sz = 0; sz < srcD; ++sz) {            // source altitude
            const int fullZ = sz * subsample;
            for (int sy = 0; sy < srcH; ++sy) {        // source latitude
                const int fullY = sy * subsample;
                for (int sx = 0; sx < srcW; ++sx) {    // source longitude
                    const int fullX = sx * subsample;

                    const size_t srcIdx = static_cast<size_t>(fullX) +
                        static_cast<size_t>(IsabelConfig::fullWidth) * (
                            static_cast<size_t>(fullY) +
                            static_cast<size_t>(IsabelConfig::fullHeight) * static_cast<size_t>(fullZ));

                    // Remap: vol(sx, sz, sy) — altitude→Y, latitude→Z
                    const size_t dstIdx = vol->index(sx, sz, sy);
                    float val = srcIdx < rawData.size() ? rawData[srcIdx] : NAN;
                    // The sentinel (land, below ground) holds no value: it is marked missing,
                    // not set to 0, which would be a real value inside the data's range.
                    if (std::abs(val) > IsabelConfig::missingThreshold || !std::isfinite(val)) {
                        vol->missing[dstIdx] = 1;
                        val = 0.0f;
                        ++missing;
                    } else {
                        minVal = std::min(minVal, val);
                        maxVal = std::max(maxVal, val);
                    }
                    vol->data[dstIdx] = val;
                }
            }
        }

        if (missing == 0) {
            vol->missing.clear();
        }

        // Normalize to [0, 1]
        if (maxVal > minVal) {
            const float invRange = 1.0f / (maxVal - minVal);
            for (auto& v : vol->data) {
                v = (v - minVal) * invRange;
            }
        }

        vol->touch();

        result.volume = std::move(vol);
        result.success = true;
        result.valueMin = minVal;
        result.valueMax = maxVal;
        result.missingCount = missing;

        spdlog::info("[Isabel] Loaded {}x{}x{} (subsample={}), range=[{:.4f},{:.4f}], missing={}",
            outW, outH, outD, subsample, minVal, maxVal, missing);

        return result;
    }

    IsabelVectorResult loadIsabelWind(
        int timestep,
        const IsabelConfig& config,
        int subsample)
    {
        IsabelVectorResult result;

        spdlog::info("[Isabel] Loading wind vector field (timestep {})", timestep);

        const size_t fullCount = static_cast<size_t>(IsabelConfig::fullWidth) *
                                 static_cast<size_t>(IsabelConfig::fullHeight) *
                                 static_cast<size_t>(IsabelConfig::fullDepth);

        // Load all three components
        const std::string pathU = detail_isabel::buildFilename(config.dataDir, IsabelVariable::WindU, timestep);
        const std::string pathV = detail_isabel::buildFilename(config.dataDir, IsabelVariable::WindV, timestep);
        const std::string pathW = detail_isabel::buildFilename(config.dataDir, IsabelVariable::WindW, timestep);

        auto dataU = detail_isabel::readRawFloat32(pathU, fullCount);
        auto dataV = detail_isabel::readRawFloat32(pathV, fullCount);
        auto dataW = detail_isabel::readRawFloat32(pathW, fullCount);

        if (dataU.empty() || dataV.empty() || dataW.empty()) {
            result.error = "Cannot read one or more wind component files";
            spdlog::warn("[Isabel] {}", result.error);
            return result;
        }

        // Source grid dimensions after subsampling.
        const int srcW = IsabelConfig::fullWidth  / std::max(1, subsample);  // longitude
        const int srcH = IsabelConfig::fullHeight / std::max(1, subsample);  // latitude
        const int srcD = IsabelConfig::fullDepth  / std::max(1, subsample);  // altitude

        // Remap axes for engine Y-up: grid-Z (altitude) → dim 1 (engine Y).
        const int outW = srcW;   // longitude  → engine X
        const int outH = srcD;   // altitude   → engine Y (up)
        const int outD = srcH;   // latitude   → engine Z (depth)

        auto field = std::make_shared<VectorField3D>();
        field->dims = {outW, outH, outD};

        // Domain centered at origin.
        constexpr float spacingLon = 4.0f;
        constexpr float spacingLat = 4.0f;
        constexpr float spacingAlt = 3.0f;
        const float fExtX = static_cast<float>(outW) * spacingLon;
        const float fExtY = static_cast<float>(outH) * spacingAlt;
        const float fExtZ = static_cast<float>(outD) * spacingLat;
        field->domain = {
            {-fExtX * 0.5f, -fExtY * 0.5f, -fExtZ * 0.5f},
            { fExtX * 0.5f,  fExtY * 0.5f,  fExtZ * 0.5f}
        };

        field->resize({outW, outH, outD});

        float maxMag = 0.0f;

        // Read source data and remap: src(x,y,z) → field(x, z, y)
        // Also remap wind vector components: U→X, W→Y (up), V→Z (depth).
        for (int sz = 0; sz < srcD; ++sz) {            // source altitude
            const int fullZ = sz * subsample;
            for (int sy = 0; sy < srcH; ++sy) {        // source latitude
                const int fullY = sy * subsample;
                for (int sx = 0; sx < srcW; ++sx) {    // source longitude
                    const int fullX = sx * subsample;

                    const size_t srcIdx = static_cast<size_t>(fullX) +
                        static_cast<size_t>(IsabelConfig::fullWidth) * (
                            static_cast<size_t>(fullY) +
                            static_cast<size_t>(IsabelConfig::fullHeight) * static_cast<size_t>(fullZ));

                    float u = 0.0f, v = 0.0f, w = 0.0f;

                    if (srcIdx < dataU.size()) {
                        u = dataU[srcIdx];
                        if (std::abs(u) > IsabelConfig::missingThreshold || std::isnan(u)) u = 0.0f;
                    }
                    if (srcIdx < dataV.size()) {
                        v = dataV[srcIdx];
                        if (std::abs(v) > IsabelConfig::missingThreshold || std::isnan(v)) v = 0.0f;
                    }
                    if (srcIdx < dataW.size()) {
                        w = dataW[srcIdx];
                        if (std::abs(w) > IsabelConfig::missingThreshold || std::isnan(w)) w = 0.0f;
                    }

                    // Remap position: vol(sx, sz, sy) and vector: (U, W, V)
                    field->at(sx, sz, sy) = {u, w, v};
                    const float mag = std::sqrt(u * u + v * v + w * w);
                    maxMag = std::max(maxMag, mag);
                }
            }
        }

        ++field->version;

        result.field = std::move(field);
        result.success = true;
        result.maxMagnitude = maxMag;

        spdlog::info("[Isabel] Wind field: {}x{}x{}, max magnitude: {:.2f} m/s",
            outW, outH, outD, maxMag);

        return result;
    }

    std::string findIsabelDataDir()
    {
        const std::string found = findDataFile("isabel", "CLOUDf01.bin");
        if (found.empty()) {
            spdlog::warn("[Isabel] Data not found; set VISUTWIN_DATA_PATH to a directory holding CLOUDf01.bin (or its isabel/)");
            return {};
        }
        const std::string dir = (std::filesystem::path(found).parent_path() / "").string();
        spdlog::info("[Isabel] Found data directory: {}", dir);
        return dir;
    }
}
