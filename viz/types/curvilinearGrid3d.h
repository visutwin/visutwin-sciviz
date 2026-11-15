//
// Curvilinear 3D grids: structured (i,j,k) connectivity with explicit vertex positions.
//
// Each vertex at index (i,j,k) has an arbitrary world position stored in the
// positions array.  This is the standard representation for body-fitted meshes
// around complex geometry (airfoils, turbine blades, etc.) in CFD simulations.
//
// Point location (world -> parametric) requires Newton iteration to invert the
// trilinear mapping within each cell.  The initial cell guess uses a simple
// linear mapping from the bounding box, then iteratively walks to neighbors
// if the parametric coordinates fall outside [0,1]^3.
//
// Coordinate spaces:
//   Index space:       integer (i,j,k) in [0, dimX) x [0, dimY) x [0, dimZ)
//   Parametric space:  (u,v,w) in [0,1]^3 within each cell
//   World space:       arbitrary positions stored in positions[]
//
// Storage is row-major: i varies fastest, then j, then k.
//   index(i, j, k) = k * (dimY * dimX) + j * dimX + i
//
// The vector and the scalar field are one implementation
// (detail_curvilinear::CurvilinearGrid3D) over their value type.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "fieldInterface3d.h"
#include "gridHelpers3d.h"
#include "vectorTypes.h"

namespace vis
{
    namespace detail_curvilinear
    {
        /// A curvilinear grid with a `Value` (float or Vec3f) at every vertex.
        template <class Value>
        struct CurvilinearGrid3D
        {
            Vec3i dims{0, 0, 0};
            std::vector<Vec3f> positions;   ///< Vertex world positions, row-major
            std::vector<Value> values;      ///< Field values at each vertex, row-major
            Domain3D domain{};              ///< Cached bounding box of all positions
            uint64_t version = 0;

            [[nodiscard]] bool valid() const
            {
                const auto total = static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[2]);
                return dims[0] >= 2 && dims[1] >= 2 && dims[2] >= 2 && positions.size() == total && values.size() == total;
            }

            [[nodiscard]] size_t size() const { return values.size(); }

            /// Recompute the bounding box from all vertex positions.
            void updateDomain()
            {
                if (positions.empty()) {
                    domain = {};
                    return;
                }
                Vec3f lo = positions[0];
                Vec3f hi = positions[0];
                for (const auto& p : positions) {
                    for (int a = 0; a < 3; ++a) {
                        lo[a] = std::min(lo[a], p[a]);
                        hi[a] = std::max(hi[a], p[a]);
                    }
                }
                domain.min = lo;
                domain.max = hi;
            }

            [[nodiscard]] size_t index(const int i, const int j, const int k) const
            {
                return static_cast<size_t>(k) * (static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[0])) +
                       static_cast<size_t>(j) * static_cast<size_t>(dims[0]) + static_cast<size_t>(i);
            }

            [[nodiscard]] const Vec3f& positionAt(const int i, const int j, const int k) const { return positions[index(i, j, k)]; }
            [[nodiscard]] const Value& valueAt(const int i, const int j, const int k) const { return values[index(i, j, k)]; }
            [[nodiscard]] const Value& at(const int i, const int j, const int k) const { return valueAt(i, j, k); }

            /// The field at a world position: the containing cell is found by Newton iteration
            /// on its trilinear mapping (walking to neighbours), then interpolated. Zero outside
            /// the grid.
            [[nodiscard]] Value sampleTrilinear(const Vec3f& worldPos) const
            {
                int ci = 0, cj = 0, ck = 0;
                float u = 0.5f, v = 0.5f, w = 0.5f;
                if (!locate(worldPos, ci, cj, ck, u, v, w)) {
                    return vecmath::zeroValue<Value>();
                }
                return interpolate(ci, cj, ck, std::clamp(u, 0.0f, 1.0f), std::clamp(v, 0.0f, 1.0f), std::clamp(w, 0.0f, 1.0f), values);
            }

            /// The size of the cell holding a world position: the diagonal of the bounding box
            /// of its eight corners. 0 outside the grid.
            [[nodiscard]] float cellLengthAt(const Vec3f& worldPos) const
            {
                int ci = 0, cj = 0, ck = 0;
                float u = 0.5f, v = 0.5f, w = 0.5f;
                if (!locate(worldPos, ci, cj, ck, u, v, w)) {
                    return 0.0f;
                }
                Vec3f lo = positionAt(ci, cj, ck), hi = lo;
                for (int c = 1; c < 8; ++c) {
                    const Vec3f& p = positionAt(ci + (c & 1), cj + ((c >> 1) & 1), ck + ((c >> 2) & 1));
                    for (size_t a = 0; a < 3; ++a) {
                        lo[a] = std::min(lo[a], p[a]);
                        hi[a] = std::max(hi[a], p[a]);
                    }
                }
                return vecmath::length(vecmath::sub(hi, lo));
            }

        private:
            /// The cell holding a world position and its parametric coordinates in it; false
            /// outside the grid.
            [[nodiscard]] bool locate(const Vec3f& worldPos, int& ci, int& cj, int& ck, float& u, float& v, float& w) const
            {
                if (!valid() || !domain.contains(worldPos)) {
                    return false;
                }

                // First guess: the bounding box mapped linearly onto the index space.
                auto guess = [&](const int axis, const float extent) {
                    const float f = (worldPos[axis] - domain.min[axis]) / std::max(extent, 1.0e-20f) *
                                    static_cast<float>(dims[axis] - 1);
                    return std::clamp(static_cast<int>(std::floor(f)), 0, dims[axis] - 2);
                };
                ci = guess(0, domain.extentX());
                cj = guess(1, domain.extentY());
                ck = guess(2, domain.extentZ());

                constexpr int maxHops = 8;
                constexpr float slack = 0.01f;   // parametric slack on the faces
                for (int hop = 0; hop < maxHops; ++hop) {
                    u = v = w = 0.5f;
                    const bool converged = newtonInCell(ci, cj, ck, worldPos, u, v, w);
                    if (converged && u >= -slack && u <= 1 + slack && v >= -slack && v <= 1 + slack &&
                        w >= -slack && w <= 1 + slack) {
                        return true;
                    }
                    // Walk toward the parametric coordinate that is out of range.
                    bool moved = false;
                    if (u < 0.0f && ci > 0) { --ci; moved = true; }
                    else if (u > 1.0f && ci < dims[0] - 2) { ++ci; moved = true; }
                    if (v < 0.0f && cj > 0) { --cj; moved = true; }
                    else if (v > 1.0f && cj < dims[1] - 2) { ++cj; moved = true; }
                    if (w < 0.0f && ck > 0) { --ck; moved = true; }
                    else if (w > 1.0f && ck < dims[2] - 2) { ++ck; moved = true; }
                    if (!moved) {
                        break;
                    }
                }
                return false;
            }

            /// Newton iteration for (u, v, w) such that cell (ci, cj, ck) maps them to worldPos.
            /// Converged once the residual is within what the positions can resolve: a fraction of
            /// the cell, or a few float steps at the point's magnitude, whichever is larger. (An
            /// absolute tolerance fails far from the origin, where float positions are coarser
            /// than it, and a point there could never be located.)
            [[nodiscard]] bool newtonInCell(const int ci, const int cj, const int ck, const Vec3f& worldPos,
                float& u, float& v, float& w) const
            {
                using namespace vecmath;
                constexpr int maxIter = 10;
                const float cellSize = std::max(length(sub(positionAt(ci + 1, cj + 1, ck + 1), positionAt(ci, cj, ck))), 1.0e-30f);
                const float magnitude = std::max({std::abs(worldPos[0]), std::abs(worldPos[1]), std::abs(worldPos[2])});
                const float tolerance = std::max(1.0e-5f * cellSize, 16.0f * std::numeric_limits<float>::epsilon() * magnitude);
                for (int iter = 0; iter < maxIter; ++iter) {
                    const Vec3f residual = sub(interpolate(ci, cj, ck, u, v, w, positions), worldPos);
                    if (length(residual) <= tolerance) {
                        return true;
                    }
                    const Vec3f delta = solve3x3(cellJacobian(ci, cj, ck, u, v, w), residual);
                    if (delta[0] == 0.0f && delta[1] == 0.0f && delta[2] == 0.0f) {
                        return false;   // a singular Jacobian: a degenerate cell
                    }
                    u -= delta[0];
                    v -= delta[1];
                    w -= delta[2];
                    if (std::max({std::abs(delta[0]), std::abs(delta[1]), std::abs(delta[2])}) < 1.0e-6f) {
                        return true;
                    }
                }
                return false;
            }

            /// d(position)/d(u, v, w) of the cell's trilinear mapping, row i = d(x_i)/d(u, v, w).
            [[nodiscard]] vecmath::Mat3f cellJacobian(const int ci, const int cj, const int ck,
                const float u, const float v, const float w) const
            {
                using namespace vecmath;
                const Vec3f& p000 = positionAt(ci, cj, ck);
                const Vec3f& p100 = positionAt(ci + 1, cj, ck);
                const Vec3f& p010 = positionAt(ci, cj + 1, ck);
                const Vec3f& p110 = positionAt(ci + 1, cj + 1, ck);
                const Vec3f& p001 = positionAt(ci, cj, ck + 1);
                const Vec3f& p101 = positionAt(ci + 1, cj, ck + 1);
                const Vec3f& p011 = positionAt(ci, cj + 1, ck + 1);
                const Vec3f& p111 = positionAt(ci + 1, cj + 1, ck + 1);
                const Vec3f dPdu = add(scale(add(scale(sub(p100, p000), 1.0f - v), scale(sub(p110, p010), v)), 1.0f - w),
                    scale(add(scale(sub(p101, p001), 1.0f - v), scale(sub(p111, p011), v)), w));
                const Vec3f dPdv = add(scale(add(scale(sub(p010, p000), 1.0f - u), scale(sub(p110, p100), u)), 1.0f - w),
                    scale(add(scale(sub(p011, p001), 1.0f - u), scale(sub(p111, p101), u)), w));
                const Vec3f dPdw = add(scale(sub(lerpVec(p001, p101, u), lerpVec(p000, p100, u)), 1.0f - v),
                    scale(sub(lerpVec(p011, p111, u), lerpVec(p010, p110, u)), v));
                Mat3f J{};
                J.m[0] = dPdu[0]; J.m[1] = dPdv[0]; J.m[2] = dPdw[0];
                J.m[3] = dPdu[1]; J.m[4] = dPdv[1]; J.m[5] = dPdw[1];
                J.m[6] = dPdu[2]; J.m[7] = dPdv[2]; J.m[8] = dPdw[2];
                return J;
            }

            /// Trilinear interpolation of per-vertex data (positions or values) in a cell.
            template <class T>
            [[nodiscard]] T interpolate(const int ci, const int cj, const int ck, const float u, const float v,
                const float w, const std::vector<T>& data) const
            {
                using vecmath::lerp;
                auto d = [&](const int i, const int j, const int k) -> const T& { return data[index(ci + i, cj + j, ck + k)]; };
                const T e0 = lerp(lerp(d(0, 0, 0), d(1, 0, 0), u), lerp(d(0, 1, 0), d(1, 1, 0), u), v);
                const T e1 = lerp(lerp(d(0, 0, 1), d(1, 0, 1), u), lerp(d(0, 1, 1), d(1, 1, 1), u), v);
                return lerp(e0, e1, w);
            }
        };
    }

    /// Curvilinear 3D vector field: body-fitted grid with Vec3f data.
    struct CurvilinearVectorField3D : public IVectorField3D, public detail_curvilinear::CurvilinearGrid3D<Vec3f>
    {
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override { return sampleTrilinear(worldPos); }
        [[nodiscard]] float cellLengthAt(const Vec3f& worldPos) const override { return CurvilinearGrid3D::cellLengthAt(worldPos); }
    };

    /// Curvilinear 3D scalar field: body-fitted grid with float data.
    struct CurvilinearScalarField3D : public IScalarField3D, public detail_curvilinear::CurvilinearGrid3D<float>
    {
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] float sampleAt(const Vec3f& worldPos) const override { return sampleTrilinear(worldPos); }
    };
}  // namespace vis
