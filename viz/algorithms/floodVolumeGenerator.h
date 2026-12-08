// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Heightfield2D + water level -> Volume3D that is +1 where water is (between terrain and water
// level) and -1 elsewhere, with a one-voxel smooth transition; extract water at isovalue 0.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <memory>

#include <spdlog/spdlog.h>

#include "../volume.h"
#include "../types/heightfield2d.h"

namespace vis
{
    struct FloodVolumeParams
    {
        float waterLevel = 30.0f;       ///< Meters.
        int downsampleFactor = 4;       ///< DEM reduction factor for the volume grid.
        int zSlices = 16;
        float zPadding = 2.0f;          ///< Meters above/below the elevation range.
    };

    /// Domain matches the DEM in XY, about its corner (domain.origin), and the padded elevation range in Z.
    inline std::shared_ptr<Volume3D> generateFloodVolume(
        const Heightfield2D& srcHf,
        const FloodVolumeParams& params)
    {
        if (!srcHf.valid()) {
            spdlog::warn("[FloodVolume] Invalid heightfield");
            return nullptr;
        }

        const Heightfield2D hf = (params.downsampleFactor > 1)
            ? srcHf.downsample(params.downsampleFactor)
            : srcHf;

        const int nx = hf.cols;
        const int ny = hf.rows;
        const int nz = std::max(params.zSlices, 2);

        spdlog::info("[FloodVolume] Generating {}x{}x{} volume (downsample={}, waterLevel={:.1f})",
            nx, ny, nz, params.downsampleFactor, params.waterLevel);

        const auto [minElev, maxElev] = hf.elevationRange();
        const float zMin = minElev - params.zPadding;
        const float zMax = std::max(maxElev, params.waterLevel) + params.zPadding;

        auto volume = std::make_shared<Volume3D>();
        volume->dims = {nx, ny, nz};
        // About the source's corner, as the terrain mesh is: map coordinates stay in doubles.
        const auto x0 = static_cast<float>(hf.xllcorner - srcHf.xllcorner);
        const auto y0 = static_cast<float>(hf.yllcorner - srcHf.yllcorner);
        volume->domain = Domain3D{{x0, y0, zMin}, {x0 + static_cast<float>(hf.extentX()), y0 + static_cast<float>(hf.extentY()), zMax}};
        volume->domain.origin = {srcHf.xllcorner, srcHf.yllcorner, 0.0};

        const size_t totalVoxels = static_cast<size_t>(nx) *
                                   static_cast<size_t>(ny) *
                                   static_cast<size_t>(nz);
        volume->data.resize(totalVoxels);

        // Half a voxel height gives a single-voxel-wide smooth boundary.
        const float dz = (zMax - zMin) / static_cast<float>(nz - 1);
        const float smoothHalfWidth = dz * 0.5f;
        const float invSmooth = (smoothHalfWidth > 1.0e-6f) ? (1.0f / smoothHalfWidth) : 1.0f;

        for (int iz = 0; iz < nz; ++iz) {
            const float wz = zMin + static_cast<float>(iz) * dz;

            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    float terrainH = hf.at(ix, iy);
                    if (terrainH == hf.nodata) {
                        terrainH = maxElev + 100.0f;  // NODATA: never flooded
                    }

                    const float aboveTerrain = (wz - terrainH) * invSmooth;

                    const float belowWater = (params.waterLevel - wz) * invSmooth;

                    const float terrainFactor = std::clamp(aboveTerrain, -1.0f, 1.0f);
                    const float waterFactor = std::clamp(belowWater, -1.0f, 1.0f);

                    // Intersection of the two half-spaces (above terrain, below water).
                    const float scalar = std::min(terrainFactor, waterFactor);

                    const size_t idx = volume->index(ix, iy, iz);
                    volume->data[idx] = scalar;
                }
            }
        }

        volume->touch();

        size_t floodedCount = 0;
        for (const float v : volume->data) {
            if (v > 0.0f) ++floodedCount;
        }
        const double floodedPct = 100.0 * static_cast<double>(floodedCount) /
                                  static_cast<double>(totalVoxels);

        spdlog::info("[FloodVolume] Done: {:.1f}% flooded, domain Z=[{:.1f}, {:.1f}], {:.1f} MB",
            floodedPct, zMin, zMax,
            static_cast<double>(totalVoxels * sizeof(float)) / (1024.0 * 1024.0));

        return volume;
    }

}  // namespace vis
