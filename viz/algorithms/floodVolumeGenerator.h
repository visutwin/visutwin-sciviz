//
// Flood volume generator — Heightfield2D + water level → Volume3D.
//
// Constructs a 3D scalar field suitable for GPU marching cubes isosurface
// extraction.  The scalar field encodes:
//   +1.0  where water exists (voxel between terrain and water level)
//   -1.0  where no water exists (underground or above water level)
//
// A smooth transition zone (1 voxel thick) is applied at the water surface
// and terrain boundaries to produce smoother isosurface normals.
//
// The isosurface at isovalue = 0.0 produces the water surface mesh,
// capped by the terrain below and the water level above.
//
// Typical usage:
//   auto volume = generateFloodVolume(heightfield, {.waterLevel = 30.0f});
//   // → feed to GpuMarchingCubes::extract() with isovalue = 0.0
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
        float waterLevel = 30.0f;       ///< Water surface elevation (meters).
        int downsampleFactor = 4;       ///< DEM reduction factor for volume grid.
        int zSlices = 16;               ///< Number of vertical slices in the volume.
        float zPadding = 2.0f;          ///< Meters above/below elevation range.
    };

    /// Generate a Volume3D encoding flood extent from a heightfield and water level.
    ///
    /// The volume's domain matches the DEM extent in XY and spans the elevation
    /// range in Z (with padding).  The returned volume is ready for marching cubes
    /// extraction at isovalue = 0.0.
    inline std::shared_ptr<Volume3D> generateFloodVolume(
        const Heightfield2D& srcHf,
        const FloodVolumeParams& params)
    {
        if (!srcHf.valid()) {
            spdlog::warn("[FloodVolume] Invalid heightfield");
            return nullptr;
        }

        // Downsample for manageable volume size
        const Heightfield2D hf = (params.downsampleFactor > 1)
            ? srcHf.downsample(params.downsampleFactor)
            : srcHf;

        const int nx = hf.cols;
        const int ny = hf.rows;
        const int nz = std::max(params.zSlices, 2);

        spdlog::info("[FloodVolume] Generating {}x{}x{} volume (downsample={}, waterLevel={:.1f})",
            nx, ny, nz, params.downsampleFactor, params.waterLevel);

        // Compute domain
        const auto [minElev, maxElev] = hf.elevationRange();
        const float zMin = minElev - params.zPadding;
        const float zMax = std::max(maxElev, params.waterLevel) + params.zPadding;

        auto volume = std::make_shared<Volume3D>();
        volume->dims = {nx, ny, nz};
        volume->domain = Domain3D{
            {static_cast<float>(hf.xllcorner),
             static_cast<float>(hf.yllcorner),
             zMin},
            {static_cast<float>(hf.xllcorner + hf.extentX()),
             static_cast<float>(hf.yllcorner + hf.extentY()),
             zMax}
        };

        const size_t totalVoxels = static_cast<size_t>(nx) *
                                   static_cast<size_t>(ny) *
                                   static_cast<size_t>(nz);
        volume->data.resize(totalVoxels);

        // Smooth transition half-width (in meters).
        // Using half a voxel height gives single-voxel-wide smooth boundary.
        const float dz = (zMax - zMin) / static_cast<float>(nz - 1);
        const float smoothHalfWidth = dz * 0.5f;
        const float invSmooth = (smoothHalfWidth > 1.0e-6f) ? (1.0f / smoothHalfWidth) : 1.0f;

        // ── Fill volume ──────────────────────────────────────────────

        for (int iz = 0; iz < nz; ++iz) {
            const float wz = zMin + static_cast<float>(iz) * dz;

            for (int iy = 0; iy < ny; ++iy) {
                for (int ix = 0; ix < nx; ++ix) {
                    float terrainH = hf.at(ix, iy);
                    if (terrainH == hf.nodata) {
                        terrainH = maxElev + 100.0f;  // treat NODATA as very high (no flood)
                    }

                    // Signed distance-like field:
                    //   Positive = water present
                    //   Negative = no water
                    //
                    // Water exists where: terrainH <= wz <= waterLevel
                    //
                    // We use smooth clamped transitions at both boundaries:
                    //   1. Terrain boundary: smooth step from terrain_h - smooth to terrain_h + smooth
                    //   2. Water level boundary: smooth step from waterLevel - smooth to waterLevel + smooth

                    // Distance above terrain (positive = above terrain)
                    const float aboveTerrain = (wz - terrainH) * invSmooth;

                    // Distance below water level (positive = below water)
                    const float belowWater = (params.waterLevel - wz) * invSmooth;

                    // Water exists where both are positive
                    // Smooth min gives a C0-continuous field
                    const float terrainFactor = std::clamp(aboveTerrain, -1.0f, 1.0f);
                    const float waterFactor = std::clamp(belowWater, -1.0f, 1.0f);

                    // The intersection of two half-spaces → min of both signed fields
                    const float scalar = std::min(terrainFactor, waterFactor);

                    const size_t idx = volume->index(ix, iy, iz);
                    volume->data[idx] = scalar;
                }
            }
        }

        volume->version = 1;

        // Statistics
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
