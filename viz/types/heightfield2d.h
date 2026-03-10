//
// 2D structured heightfield for DEM (Digital Elevation Model) data.
//
// Stores a regular grid of elevation values with CRS-aware origin.
// Provides bilinear interpolation for elevation queries at arbitrary world
// positions, and box-average downsampling for creating coarser LODs.
//
// Row 0 = southern-most row (Y-up convention).
// Storage: row-major [row * cols + col].
//
// Coordinate system:
//   World X = xllcorner + col * cellsize
//   World Y = yllcorner + row * cellsize
//   World Z = elevation value at (col, row)
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "vectorTypes.h"

namespace vis
{
    struct Heightfield2D
    {
        int cols = 0;
        int rows = 0;
        double xllcorner = 0.0;     ///< Lower-left X in CRS units (e.g., meters for LKS-92).
        double yllcorner = 0.0;     ///< Lower-left Y in CRS units.
        double cellsize = 1.0;      ///< Grid spacing in CRS units.
        float nodata = -9999.0f;    ///< NODATA sentinel value.
        std::vector<float> data;    ///< Row-major: data[row * cols + col], row 0 = south.
        uint64_t version = 0;

        // ── Validity ─────────────────────────────────────────────────

        [[nodiscard]] bool valid() const
        {
            return cols > 0 && rows > 0 &&
                   data.size() == static_cast<size_t>(cols) * static_cast<size_t>(rows);
        }

        // ── Element access ───────────────────────────────────────────

        [[nodiscard]] float at(const int col, const int row) const
        {
            return data[static_cast<size_t>(row) * static_cast<size_t>(cols) +
                         static_cast<size_t>(col)];
        }

        [[nodiscard]] float& at(const int col, const int row)
        {
            return data[static_cast<size_t>(row) * static_cast<size_t>(cols) +
                         static_cast<size_t>(col)];
        }

        // ── World coordinate helpers ─────────────────────────────────

        /// World X of a column index.
        [[nodiscard]] double worldX(const int col) const
        {
            return xllcorner + static_cast<double>(col) * cellsize;
        }

        /// World Y of a row index.
        [[nodiscard]] double worldY(const int row) const
        {
            return yllcorner + static_cast<double>(row) * cellsize;
        }

        /// Total extent in X (meters).
        [[nodiscard]] double extentX() const
        {
            return static_cast<double>(cols - 1) * cellsize;
        }

        /// Total extent in Y (meters).
        [[nodiscard]] double extentY() const
        {
            return static_cast<double>(rows - 1) * cellsize;
        }

        // ── Bilinear interpolation ───────────────────────────────────

        /// Sample elevation at an arbitrary world position via bilinear interpolation.
        /// Returns nodata if the position is outside the grid.
        [[nodiscard]] float sampleBilinear(const double worldXPos, const double worldYPos) const
        {
            if (!valid()) return nodata;

            // World → fractional grid index
            const double fx = (worldXPos - xllcorner) / cellsize;
            const double fy = (worldYPos - yllcorner) / cellsize;

            // Clamp to grid bounds
            const double cfx = std::clamp(fx, 0.0, static_cast<double>(cols - 1));
            const double cfy = std::clamp(fy, 0.0, static_cast<double>(rows - 1));

            const int x0 = std::clamp(static_cast<int>(std::floor(cfx)), 0, cols - 1);
            const int y0 = std::clamp(static_cast<int>(std::floor(cfy)), 0, rows - 1);
            const int x1 = std::min(x0 + 1, cols - 1);
            const int y1 = std::min(y0 + 1, rows - 1);

            const float tx = static_cast<float>(cfx - static_cast<double>(x0));
            const float ty = static_cast<float>(cfy - static_cast<double>(y0));

            const float v00 = at(x0, y0);
            const float v10 = at(x1, y0);
            const float v01 = at(x0, y1);
            const float v11 = at(x1, y1);

            // Skip NODATA cells — fall back to nearest valid
            if (v00 == nodata || v10 == nodata || v01 == nodata || v11 == nodata) {
                // Return nearest non-NODATA value
                const int nearX = (tx < 0.5f) ? x0 : x1;
                const int nearY = (ty < 0.5f) ? y0 : y1;
                const float nearest = at(nearX, nearY);
                return (nearest != nodata) ? nearest : v00;
            }

            const float a = v00 + (v10 - v00) * tx;
            const float b = v01 + (v11 - v01) * tx;
            return a + (b - a) * ty;
        }

        // ── Elevation range ──────────────────────────────────────────

        /// Compute min and max elevation, skipping NODATA values.
        [[nodiscard]] std::pair<float, float> elevationRange() const
        {
            float minE = std::numeric_limits<float>::max();
            float maxE = std::numeric_limits<float>::lowest();

            for (const float v : data) {
                if (v == nodata) continue;
                minE = std::min(minE, v);
                maxE = std::max(maxE, v);
            }

            if (minE > maxE) {
                return {0.0f, 0.0f};
            }
            return {minE, maxE};
        }

        // ── 3D domain ────────────────────────────────────────────────

        /// Compute a 3D bounding box (XY from grid extent, Z from elevation range).
        [[nodiscard]] Domain3D domain3D(const float zPad = 2.0f) const
        {
            const auto [minElev, maxElev] = elevationRange();
            return Domain3D{
                {static_cast<float>(xllcorner),
                 static_cast<float>(yllcorner),
                 minElev - zPad},
                {static_cast<float>(xllcorner + extentX()),
                 static_cast<float>(yllcorner + extentY()),
                 maxElev + zPad}
            };
        }

        // ── Downsampling ─────────────────────────────────────────────

        /// Downsample by an integer factor using box-average filtering.
        /// NODATA cells are excluded from averaging.
        [[nodiscard]] Heightfield2D downsample(const int factor) const
        {
            if (factor <= 1 || !valid()) {
                return *this;
            }

            Heightfield2D result;
            result.cols = (cols + factor - 1) / factor;
            result.rows = (rows + factor - 1) / factor;
            result.xllcorner = xllcorner;
            result.yllcorner = yllcorner;
            result.cellsize = cellsize * static_cast<double>(factor);
            result.nodata = nodata;
            result.data.resize(static_cast<size_t>(result.cols) * static_cast<size_t>(result.rows));
            result.version = version;

            for (int ry = 0; ry < result.rows; ++ry) {
                for (int rx = 0; rx < result.cols; ++rx) {
                    float sum = 0.0f;
                    int count = 0;

                    const int srcY0 = ry * factor;
                    const int srcX0 = rx * factor;
                    const int srcY1 = std::min(srcY0 + factor, rows);
                    const int srcX1 = std::min(srcX0 + factor, cols);

                    for (int sy = srcY0; sy < srcY1; ++sy) {
                        for (int sx = srcX0; sx < srcX1; ++sx) {
                            const float v = at(sx, sy);
                            if (v != nodata) {
                                sum += v;
                                ++count;
                            }
                        }
                    }

                    result.at(rx, ry) = (count > 0) ? (sum / static_cast<float>(count)) : nodata;
                }
            }

            return result;
        }
    };

}  // namespace vis
