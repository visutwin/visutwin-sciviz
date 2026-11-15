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
// The vector and the scalar field are one implementation
// (detail_rectilinear::RectilinearGrid3D) over their value type.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

#include "fieldInterface3d.h"
#include "gridHelpers3d.h"
#include "vectorTypes.h"

namespace vis
{
    namespace detail_rectilinear
    {
        /// The cell along one axis holding `value` and the weight within it: (i, t) with
        /// coords[i] <= value <= coords[i+1] and t = (value - coords[i]) / (coords[i+1] - coords[i]).
        /// Values outside the axis clamp to its ends.
        inline std::pair<int, float> findCell(const std::vector<float>& coords, const float value)
        {
            const int n = static_cast<int>(coords.size());
            if (n < 2 || value <= coords.front()) {
                return {0, 0.0f};
            }
            if (value >= coords.back()) {
                return {n - 2, 1.0f};
            }
            // The first coordinate above the value closes the cell.
            const auto above = std::upper_bound(coords.begin(), coords.end(), value);
            const int lo = std::clamp(static_cast<int>(std::distance(coords.begin(), above)) - 1, 0, n - 2);
            const float span = coords[static_cast<size_t>(lo) + 1] - coords[static_cast<size_t>(lo)];
            const float t = span > 1.0e-20f ? (value - coords[static_cast<size_t>(lo)]) / span : 0.0f;
            return {lo, std::clamp(t, 0.0f, 1.0f)};
        }

        /// The index of the coordinate nearest to `value` (clamped to the axis).
        inline int findNearest(const std::vector<float>& coords, const float value)
        {
            const int n = static_cast<int>(coords.size());
            if (n == 0 || value <= coords.front()) {
                return 0;
            }
            if (value >= coords.back()) {
                return n - 1;
            }
            const int hi = static_cast<int>(std::distance(coords.begin(), std::lower_bound(coords.begin(), coords.end(), value)));
            if (hi == 0) {
                return 0;
            }
            const int lo = hi - 1;
            return value - coords[static_cast<size_t>(lo)] <= coords[static_cast<size_t>(hi)] - value ? lo : hi;
        }

        /// A rectilinear grid with a `Value` (float or Vec3f) at every node.
        template <class Value>
        struct RectilinearGrid3D
        {
            std::vector<float> xCoords;   ///< Monotonically increasing, size = dimX
            std::vector<float> yCoords;   ///< Monotonically increasing, size = dimY
            std::vector<float> zCoords;   ///< Monotonically increasing, size = dimZ
            std::vector<Value> values;    ///< Row-major (x fastest), size = dimX * dimY * dimZ
            Domain3D domain{};            ///< Cached bounding box from axis extents
            uint64_t version = 0;

            [[nodiscard]] Vec3i dims() const
            {
                return {static_cast<int>(xCoords.size()), static_cast<int>(yCoords.size()),
                    static_cast<int>(zCoords.size())};
            }

            [[nodiscard]] bool valid() const
            {
                const auto d = dims();
                return d[0] >= 2 && d[1] >= 2 && d[2] >= 2 &&
                       values.size() == static_cast<size_t>(d[0]) * static_cast<size_t>(d[1]) * static_cast<size_t>(d[2]);
            }

            [[nodiscard]] size_t size() const { return values.size(); }

            /// Recompute the cached bounding box from the axis extents.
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
                const auto nx = xCoords.size();
                const auto ny = yCoords.size();
                return static_cast<size_t>(k) * (ny * nx) + static_cast<size_t>(j) * nx + static_cast<size_t>(i);
            }

            [[nodiscard]] const Value& at(const int i, const int j, const int k) const { return values[index(i, j, k)]; }
            [[nodiscard]] Value& at(const int i, const int j, const int k) { return values[index(i, j, k)]; }

            /// Trilinear in the cell holding the point (points outside clamp to the boundary).
            [[nodiscard]] Value sampleTrilinear(const Vec3f& worldPos) const
            {
                if (!valid()) {
                    return vecmath::zeroValue<Value>();
                }
                using vecmath::lerp;
                const auto [ix, tx] = findCell(xCoords, worldPos[0]);
                const auto [iy, ty] = findCell(yCoords, worldPos[1]);
                const auto [iz, tz] = findCell(zCoords, worldPos[2]);
                const Value c0 = lerp(lerp(at(ix, iy, iz), at(ix + 1, iy, iz), tx),
                    lerp(at(ix, iy + 1, iz), at(ix + 1, iy + 1, iz), tx), ty);
                const Value c1 = lerp(lerp(at(ix, iy, iz + 1), at(ix + 1, iy, iz + 1), tx),
                    lerp(at(ix, iy + 1, iz + 1), at(ix + 1, iy + 1, iz + 1), tx), ty);
                return lerp(c0, c1, tz);
            }

            /// The diagonal of the cell holding the point; 0 outside the grid.
            [[nodiscard]] float cellLengthAt(const Vec3f& worldPos) const
            {
                if (!valid() || !domain.contains(worldPos)) {
                    return 0.0f;
                }
                auto width = [](const std::vector<float>& coords, const float value) {
                    const int i = findCell(coords, value).first;
                    return coords[static_cast<size_t>(i) + 1] - coords[static_cast<size_t>(i)];
                };
                const float hx = width(xCoords, worldPos[0]), hy = width(yCoords, worldPos[1]), hz = width(zCoords, worldPos[2]);
                return std::sqrt(hx * hx + hy * hy + hz * hz);
            }

            /// The value at the node nearest to the point.
            [[nodiscard]] Value sampleNearest(const Vec3f& worldPos) const
            {
                if (!valid()) {
                    return vecmath::zeroValue<Value>();
                }
                return at(findNearest(xCoords, worldPos[0]), findNearest(yCoords, worldPos[1]),
                    findNearest(zCoords, worldPos[2]));
            }
        };
    }

    /// Rectilinear 3D vector field: non-uniform axis spacing with Vec3f data.
    struct RectilinearVectorField3D : public IVectorField3D, public detail_rectilinear::RectilinearGrid3D<Vec3f>
    {
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override { return sampleTrilinear(worldPos); }
        [[nodiscard]] float cellLengthAt(const Vec3f& worldPos) const override { return RectilinearGrid3D::cellLengthAt(worldPos); }
    };

    /// Rectilinear 3D scalar field: non-uniform axis spacing with float data.
    struct RectilinearScalarField3D : public IScalarField3D, public detail_rectilinear::RectilinearGrid3D<float>
    {
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] float sampleAt(const Vec3f& worldPos) const override { return sampleTrilinear(worldPos); }
    };
}  // namespace vis
