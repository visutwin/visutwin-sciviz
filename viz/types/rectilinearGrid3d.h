//
// Rectilinear 3D grids: structured (i,j,k) topology with non-uniform axis spacing.
//
// Unlike VectorField3D which maps a uniform grid to a Domain3D bounding box,
// rectilinear grids store explicit monotonically increasing coordinate arrays
// per axis.  This handles stretched/refined meshes common in CFD simulations.
//
// Sampling uses binary search (O(log N) per axis) to locate the containing cell,
// then standard trilinear interpolation with non-uniform weights.
//
// Coordinate spaces:
//   Index space:  integer (i,j,k) in [0, dimX) x [0, dimY) x [0, dimZ)
//   World space:  xCoords[i], yCoords[j], zCoords[k]
//
// Storage is row-major: x varies fastest, then y, then z.
//   index(i, j, k) = k * (dimY * dimX) + j * dimX + i
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "fieldInterface3d.h"
#include "gridHelpers3d.h"
#include "vectorTypes.h"

namespace vis
{
    /// Rectilinear 3D vector field: non-uniform axis spacing with Vec3f data.
    struct RectilinearVectorField3D : public IVectorField3D
    {
        std::vector<float> xCoords;   ///< Monotonically increasing, size = dimX
        std::vector<float> yCoords;   ///< Monotonically increasing, size = dimY
        std::vector<float> zCoords;   ///< Monotonically increasing, size = dimZ
        std::vector<Vec3f> values;    ///< Row-major (x fastest), size = dimX * dimY * dimZ
        Domain3D domain{};            ///< Cached bounding box from axis extents
        uint64_t version = 0;

        // ── dimensions / validation ──────────────────────────────────────

        [[nodiscard]] Vec3i dims() const
        {
            return {static_cast<int>(xCoords.size()),
                    static_cast<int>(yCoords.size()),
                    static_cast<int>(zCoords.size())};
        }

        [[nodiscard]] bool valid() const
        {
            const auto d = dims();
            return d[0] >= 2 && d[1] >= 2 && d[2] >= 2 &&
                   values.size() == static_cast<size_t>(d[0]) *
                                    static_cast<size_t>(d[1]) *
                                    static_cast<size_t>(d[2]);
        }

        [[nodiscard]] size_t size() const { return values.size(); }

        /// Recompute the cached bounding box from axis extents.
        void updateDomain()
        {
            if (xCoords.empty() || yCoords.empty() || zCoords.empty()) {
                domain = {};
                return;
            }
            domain.min = {xCoords.front(), yCoords.front(), zCoords.front()};
            domain.max = {xCoords.back(), yCoords.back(), zCoords.back()};
        }

        // ── indexing ─────────────────────────────────────────────────────

        [[nodiscard]] size_t index(const int i, const int j, const int k) const
        {
            const auto nx = static_cast<size_t>(xCoords.size());
            const auto ny = static_cast<size_t>(yCoords.size());
            return static_cast<size_t>(k) * (ny * nx) +
                   static_cast<size_t>(j) * nx +
                   static_cast<size_t>(i);
        }

        [[nodiscard]] const Vec3f& at(const int i, const int j, const int k) const
        {
            return values[index(i, j, k)];
        }

        [[nodiscard]] Vec3f& at(const int i, const int j, const int k)
        {
            return values[index(i, j, k)];
        }

        // ── sampling ─────────────────────────────────────────────────────

        [[nodiscard]] Vec3f sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return {0.0f, 0.0f, 0.0f};
            }

            const auto [ix, tx] = findCell(xCoords, worldPos[0]);
            const auto [iy, ty] = findCell(yCoords, worldPos[1]);
            const auto [iz, tz] = findCell(zCoords, worldPos[2]);

            // 8 corner samples
            const Vec3f& v000 = at(ix,     iy,     iz);
            const Vec3f& v100 = at(ix + 1, iy,     iz);
            const Vec3f& v010 = at(ix,     iy + 1, iz);
            const Vec3f& v110 = at(ix + 1, iy + 1, iz);
            const Vec3f& v001 = at(ix,     iy,     iz + 1);
            const Vec3f& v101 = at(ix + 1, iy,     iz + 1);
            const Vec3f& v011 = at(ix,     iy + 1, iz + 1);
            const Vec3f& v111 = at(ix + 1, iy + 1, iz + 1);

            using namespace vecmath;
            // Bilinear on z=0 slab
            const Vec3f a0 = lerpVec(v000, v100, tx);
            const Vec3f b0 = lerpVec(v010, v110, tx);
            const Vec3f c0 = lerpVec(a0, b0, ty);

            // Bilinear on z=1 slab
            const Vec3f a1 = lerpVec(v001, v101, tx);
            const Vec3f b1 = lerpVec(v011, v111, tx);
            const Vec3f c1 = lerpVec(a1, b1, ty);

            // Linear along z
            return lerpVec(c0, c1, tz);
        }

        [[nodiscard]] Vec3f sampleNearest(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return {0.0f, 0.0f, 0.0f};
            }

            const int ix = findNearest(xCoords, worldPos[0]);
            const int iy = findNearest(yCoords, worldPos[1]);
            const int iz = findNearest(zCoords, worldPos[2]);
            return at(ix, iy, iz);
        }

    private:
        /// Binary search on a sorted coordinate array to find the cell index
        /// and interpolation weight.
        /// Returns (i, t) where coords[i] <= value < coords[i+1] and
        /// t = (value - coords[i]) / (coords[i+1] - coords[i]).
        [[nodiscard]] static std::pair<int, float> findCell(
            const std::vector<float>& coords, const float value)
        {
            const int n = static_cast<int>(coords.size());
            if (n < 2) {
                return {0, 0.0f};
            }

            // Clamp to domain
            if (value <= coords.front()) {
                return {0, 0.0f};
            }
            if (value >= coords.back()) {
                return {n - 2, 1.0f};
            }

            // Binary search: find first element > value
            auto it = std::upper_bound(coords.begin(), coords.end(), value);
            int hi = static_cast<int>(std::distance(coords.begin(), it));
            int lo = hi - 1;

            // Safety clamp (should not be needed with the above checks)
            lo = std::clamp(lo, 0, n - 2);
            hi = lo + 1;

            const float span = coords[static_cast<size_t>(hi)] -
                               coords[static_cast<size_t>(lo)];
            const float t = (span > 1.0e-20f)
                ? (value - coords[static_cast<size_t>(lo)]) / span
                : 0.0f;

            return {lo, std::clamp(t, 0.0f, 1.0f)};
        }

        /// Find the nearest coordinate index.
        [[nodiscard]] static int findNearest(
            const std::vector<float>& coords, const float value)
        {
            const int n = static_cast<int>(coords.size());
            if (n == 0) return 0;
            if (value <= coords.front()) return 0;
            if (value >= coords.back()) return n - 1;

            auto it = std::lower_bound(coords.begin(), coords.end(), value);
            if (it == coords.end()) return n - 1;

            const int hi = static_cast<int>(std::distance(coords.begin(), it));
            if (hi == 0) return 0;

            const int lo = hi - 1;
            return (value - coords[static_cast<size_t>(lo)] <=
                    coords[static_cast<size_t>(hi)] - value) ? lo : hi;
        }

    public:
        // ── IVectorField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override
        {
            return sampleTrilinear(worldPos);
        }
    };

    /// Rectilinear 3D scalar field: non-uniform axis spacing with float data.
    struct RectilinearScalarField3D : public IScalarField3D
    {
        std::vector<float> xCoords;
        std::vector<float> yCoords;
        std::vector<float> zCoords;
        std::vector<float> values;
        Domain3D domain{};
        uint64_t version = 0;

        [[nodiscard]] Vec3i dims() const
        {
            return {static_cast<int>(xCoords.size()),
                    static_cast<int>(yCoords.size()),
                    static_cast<int>(zCoords.size())};
        }

        [[nodiscard]] bool valid() const
        {
            const auto d = dims();
            return d[0] >= 2 && d[1] >= 2 && d[2] >= 2 &&
                   values.size() == static_cast<size_t>(d[0]) *
                                    static_cast<size_t>(d[1]) *
                                    static_cast<size_t>(d[2]);
        }

        [[nodiscard]] size_t size() const { return values.size(); }

        void updateDomain()
        {
            if (xCoords.empty() || yCoords.empty() || zCoords.empty()) {
                domain = {};
                return;
            }
            domain.min = {xCoords.front(), yCoords.front(), zCoords.front()};
            domain.max = {xCoords.back(), yCoords.back(), zCoords.back()};
        }

        [[nodiscard]] size_t index(const int i, const int j, const int k) const
        {
            const auto nx = static_cast<size_t>(xCoords.size());
            const auto ny = static_cast<size_t>(yCoords.size());
            return static_cast<size_t>(k) * (ny * nx) +
                   static_cast<size_t>(j) * nx +
                   static_cast<size_t>(i);
        }

        [[nodiscard]] float at(const int i, const int j, const int k) const
        {
            return values[index(i, j, k)];
        }

        [[nodiscard]] float& at(const int i, const int j, const int k)
        {
            return values[index(i, j, k)];
        }

        [[nodiscard]] float sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return 0.0f;
            }

            const auto [ix, tx] = findCell(xCoords, worldPos[0]);
            const auto [iy, ty] = findCell(yCoords, worldPos[1]);
            const auto [iz, tz] = findCell(zCoords, worldPos[2]);

            const float v000 = at(ix,     iy,     iz);
            const float v100 = at(ix + 1, iy,     iz);
            const float v010 = at(ix,     iy + 1, iz);
            const float v110 = at(ix + 1, iy + 1, iz);
            const float v001 = at(ix,     iy,     iz + 1);
            const float v101 = at(ix + 1, iy,     iz + 1);
            const float v011 = at(ix,     iy + 1, iz + 1);
            const float v111 = at(ix + 1, iy + 1, iz + 1);

            using vecmath::lerp;
            const float a0 = lerp(v000, v100, tx);
            const float b0 = lerp(v010, v110, tx);
            const float c0 = lerp(a0, b0, ty);

            const float a1 = lerp(v001, v101, tx);
            const float b1 = lerp(v011, v111, tx);
            const float c1 = lerp(a1, b1, ty);

            return lerp(c0, c1, tz);
        }

        // ── IScalarField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] float sampleAt(const Vec3f& worldPos) const override
        {
            return sampleTrilinear(worldPos);
        }

    private:
        // Reuse the same binary search from RectilinearVectorField3D
        [[nodiscard]] static std::pair<int, float> findCell(
            const std::vector<float>& coords, const float value)
        {
            const int n = static_cast<int>(coords.size());
            if (n < 2) {
                return {0, 0.0f};
            }

            if (value <= coords.front()) return {0, 0.0f};
            if (value >= coords.back()) return {n - 2, 1.0f};

            auto it = std::upper_bound(coords.begin(), coords.end(), value);
            int hi = static_cast<int>(std::distance(coords.begin(), it));
            int lo = hi - 1;
            lo = std::clamp(lo, 0, n - 2);
            hi = lo + 1;

            const float span = coords[static_cast<size_t>(hi)] -
                               coords[static_cast<size_t>(lo)];
            const float t = (span > 1.0e-20f)
                ? (value - coords[static_cast<size_t>(lo)]) / span
                : 0.0f;

            return {lo, std::clamp(t, 0.0f, 1.0f)};
        }
    };

}  // namespace vis
