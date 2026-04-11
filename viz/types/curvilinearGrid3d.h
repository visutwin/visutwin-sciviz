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
    /// Curvilinear 3D vector field: body-fitted grid with Vec3f data.
    struct CurvilinearVectorField3D : public IVectorField3D
    {
        Vec3i dims{0, 0, 0};
        std::vector<Vec3f> positions;   ///< Vertex world positions, row-major
        std::vector<Vec3f> values;      ///< Field values at each vertex, row-major
        Domain3D domain{};              ///< Cached bounding box of all positions
        uint64_t version = 0;

        // ── validation ───────────────────────────────────────────────────

        [[nodiscard]] bool valid() const
        {
            const auto total = static_cast<size_t>(dims[0]) *
                               static_cast<size_t>(dims[1]) *
                               static_cast<size_t>(dims[2]);
            return dims[0] >= 2 && dims[1] >= 2 && dims[2] >= 2 &&
                   positions.size() == total &&
                   values.size() == total;
        }

        [[nodiscard]] size_t size() const { return values.size(); }

        /// Recompute bounding box from all vertex positions.
        void updateDomain()
        {
            if (positions.empty()) {
                domain = {};
                return;
            }
            Vec3f lo = positions[0];
            Vec3f hi = positions[0];
            for (const auto& p : positions) {
                lo[0] = std::min(lo[0], p[0]);
                lo[1] = std::min(lo[1], p[1]);
                lo[2] = std::min(lo[2], p[2]);
                hi[0] = std::max(hi[0], p[0]);
                hi[1] = std::max(hi[1], p[1]);
                hi[2] = std::max(hi[2], p[2]);
            }
            domain.min = lo;
            domain.max = hi;
        }

        // ── indexing ─────────────────────────────────────────────────────

        [[nodiscard]] size_t index(const int i, const int j, const int k) const
        {
            return static_cast<size_t>(k) * (static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[0])) +
                   static_cast<size_t>(j) * static_cast<size_t>(dims[0]) +
                   static_cast<size_t>(i);
        }

        [[nodiscard]] const Vec3f& positionAt(const int i, const int j, const int k) const
        {
            return positions[index(i, j, k)];
        }

        [[nodiscard]] const Vec3f& valueAt(const int i, const int j, const int k) const
        {
            return values[index(i, j, k)];
        }

        // ── sampling ─────────────────────────────────────────────────────

        /// Sample the field at a world position using Newton iteration for
        /// inverse mapping followed by trilinear interpolation.
        [[nodiscard]] Vec3f sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return {0.0f, 0.0f, 0.0f};
            }

            // Quick bounds check
            if (!domain.contains(worldPos)) {
                return {0.0f, 0.0f, 0.0f};
            }

            // Initial cell guess from linear mapping of bounding box to index space
            const float fi = (worldPos[0] - domain.min[0]) /
                             std::max(domain.extentX(), 1.0e-20f) *
                             static_cast<float>(dims[0] - 1);
            const float fj = (worldPos[1] - domain.min[1]) /
                             std::max(domain.extentY(), 1.0e-20f) *
                             static_cast<float>(dims[1] - 1);
            const float fk = (worldPos[2] - domain.min[2]) /
                             std::max(domain.extentZ(), 1.0e-20f) *
                             static_cast<float>(dims[2] - 1);

            int ci = std::clamp(static_cast<int>(std::floor(fi)), 0, dims[0] - 2);
            int cj = std::clamp(static_cast<int>(std::floor(fj)), 0, dims[1] - 2);
            int ck = std::clamp(static_cast<int>(std::floor(fk)), 0, dims[2] - 2);

            // Try Newton iteration with cell walking (max 8 cell hops)
            constexpr int maxHops = 8;
            for (int hop = 0; hop < maxHops; ++hop) {
                float u = 0.5f, v = 0.5f, w = 0.5f;
                const bool converged = newtonInCell(ci, cj, ck, worldPos, u, v, w);

                if (converged && u >= -0.01f && u <= 1.01f &&
                    v >= -0.01f && v <= 1.01f &&
                    w >= -0.01f && w <= 1.01f) {
                    // Clamp to valid range and interpolate
                    u = std::clamp(u, 0.0f, 1.0f);
                    v = std::clamp(v, 0.0f, 1.0f);
                    w = std::clamp(w, 0.0f, 1.0f);
                    return trilinearInterpolate(ci, cj, ck, u, v, w, values);
                }

                // Walk to neighboring cell based on which parametric coord is most out of range
                bool moved = false;
                if (u < 0.0f && ci > 0) { --ci; moved = true; }
                else if (u > 1.0f && ci < dims[0] - 2) { ++ci; moved = true; }
                if (v < 0.0f && cj > 0) { --cj; moved = true; }
                else if (v > 1.0f && cj < dims[1] - 2) { ++cj; moved = true; }
                if (w < 0.0f && ck > 0) { --ck; moved = true; }
                else if (w > 1.0f && ck < dims[2] - 2) { ++ck; moved = true; }

                if (!moved) break;
            }

            // Fallback: return zero if Newton did not converge
            return {0.0f, 0.0f, 0.0f};
        }

        // ── IVectorField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override
        {
            return sampleTrilinear(worldPos);
        }

    private:
        // ── Newton iteration ─────────────────────────────────────────────

        /// Newton iteration to find (u,v,w) in [0,1]^3 such that the trilinear
        /// position mapping of cell (ci,cj,ck) maps to worldPos.
        /// Returns true if converged within tolerance.
        [[nodiscard]] bool newtonInCell(
            const int ci, const int cj, const int ck,
            const Vec3f& worldPos,
            float& u, float& v, float& w) const
        {
            using namespace vecmath;
            constexpr int maxIter = 10;
            constexpr float tol = 1.0e-6f;

            for (int iter = 0; iter < maxIter; ++iter) {
                const Vec3f mapped = trilinearInterpolate(ci, cj, ck, u, v, w, positions);
                const Vec3f residual = sub(mapped, worldPos);

                if (length(residual) < tol) {
                    return true;
                }

                // Compute Jacobian J = d(mapped)/d(u,v,w)
                const vecmath::Mat3f J = cellJacobian(ci, cj, ck, u, v, w);

                // Newton step: delta = J^-1 * residual
                const Vec3f delta = solve3x3(J, residual);

                u -= delta[0];
                v -= delta[1];
                w -= delta[2];
            }

            return false;
        }

        /// Compute the Jacobian of the trilinear position mapping at (u,v,w)
        /// within cell (ci,cj,ck).  Returns d(position)/d(u,v,w) as a 3x3 matrix.
        [[nodiscard]] vecmath::Mat3f cellJacobian(
            const int ci, const int cj, const int ck,
            const float u, const float v, const float w) const
        {
            using namespace vecmath;

            // 8 corner positions of the cell
            const Vec3f& p000 = positionAt(ci,     cj,     ck);
            const Vec3f& p100 = positionAt(ci + 1, cj,     ck);
            const Vec3f& p010 = positionAt(ci,     cj + 1, ck);
            const Vec3f& p110 = positionAt(ci + 1, cj + 1, ck);
            const Vec3f& p001 = positionAt(ci,     cj,     ck + 1);
            const Vec3f& p101 = positionAt(ci + 1, cj,     ck + 1);
            const Vec3f& p011 = positionAt(ci,     cj + 1, ck + 1);
            const Vec3f& p111 = positionAt(ci + 1, cj + 1, ck + 1);

            // dP/du = d/du of trilinear interpolation
            const Vec3f dPdu = add(
                scale(add(
                    scale(sub(p100, p000), 1.0f - v),
                    scale(sub(p110, p010), v)
                ), 1.0f - w),
                scale(add(
                    scale(sub(p101, p001), 1.0f - v),
                    scale(sub(p111, p011), v)
                ), w)
            );

            // dP/dv
            const Vec3f dPdv = add(
                scale(add(
                    scale(sub(p010, p000), 1.0f - u),
                    scale(sub(p110, p100), u)
                ), 1.0f - w),
                scale(add(
                    scale(sub(p011, p001), 1.0f - u),
                    scale(sub(p111, p101), u)
                ), w)
            );

            // dP/dw
            const Vec3f dPdw = add(
                scale(sub(
                    lerpVec(p001, p101, u),
                    lerpVec(p000, p100, u)
                ), 1.0f - v),
                scale(sub(
                    lerpVec(p011, p111, u),
                    lerpVec(p010, p110, u)
                ), v)
            );

            // Row-major: row i = d(x_i)/d(u,v,w)
            Mat3f J{};
            J.m[0] = dPdu[0]; J.m[1] = dPdv[0]; J.m[2] = dPdw[0];
            J.m[3] = dPdu[1]; J.m[4] = dPdv[1]; J.m[5] = dPdw[1];
            J.m[6] = dPdu[2]; J.m[7] = dPdv[2]; J.m[8] = dPdw[2];
            return J;
        }

        // ── Trilinear interpolation within a cell ────────────────────────

        /// Trilinear interpolation of data in cell (ci,cj,ck) at parametric (u,v,w).
        /// Works for both positions and values arrays.
        template <typename T>
        [[nodiscard]] T trilinearInterpolate(
            const int ci, const int cj, const int ck,
            const float u, const float v, const float w,
            const std::vector<T>& data) const
        {
            const size_t nx = static_cast<size_t>(dims[0]);
            const size_t ny = static_cast<size_t>(dims[1]);

            auto idx = [nx, ny](const int i, const int j, const int k) -> size_t {
                return static_cast<size_t>(k) * (ny * nx) +
                       static_cast<size_t>(j) * nx +
                       static_cast<size_t>(i);
            };

            const T& d000 = data[idx(ci,     cj,     ck)];
            const T& d100 = data[idx(ci + 1, cj,     ck)];
            const T& d010 = data[idx(ci,     cj + 1, ck)];
            const T& d110 = data[idx(ci + 1, cj + 1, ck)];
            const T& d001 = data[idx(ci,     cj,     ck + 1)];
            const T& d101 = data[idx(ci + 1, cj,     ck + 1)];
            const T& d011 = data[idx(ci,     cj + 1, ck + 1)];
            const T& d111 = data[idx(ci + 1, cj + 1, ck + 1)];

            return trilinearValue(d000, d100, d010, d110,
                                  d001, d101, d011, d111, u, v, w);
        }

        /// Evaluate trilinear interpolation from 8 corner values.
        template <typename T>
        [[nodiscard]] static T trilinearValue(
            const T& c000, const T& c100, const T& c010, const T& c110,
            const T& c001, const T& c101, const T& c011, const T& c111,
            const float u, const float v, const float w)
        {
            // For Vec3f: component-wise interpolation
            if constexpr (std::is_same_v<T, Vec3f>) {
                using namespace vecmath;
                const Vec3f a0 = lerpVec(c000, c100, u);
                const Vec3f b0 = lerpVec(c010, c110, u);
                const Vec3f e0 = lerpVec(a0, b0, v);

                const Vec3f a1 = lerpVec(c001, c101, u);
                const Vec3f b1 = lerpVec(c011, c111, u);
                const Vec3f e1 = lerpVec(a1, b1, v);

                return lerpVec(e0, e1, w);
            } else {
                // For float
                const float a0 = vecmath::lerp(c000, c100, u);
                const float b0 = vecmath::lerp(c010, c110, u);
                const float e0 = vecmath::lerp(a0, b0, v);

                const float a1 = vecmath::lerp(c001, c101, u);
                const float b1 = vecmath::lerp(c011, c111, u);
                const float e1 = vecmath::lerp(a1, b1, v);

                return vecmath::lerp(e0, e1, w);
            }
        }
    };

    /// Curvilinear 3D scalar field: body-fitted grid with float data.
    struct CurvilinearScalarField3D : public IScalarField3D
    {
        Vec3i dims{0, 0, 0};
        std::vector<Vec3f> positions;
        std::vector<float> values;
        Domain3D domain{};
        uint64_t version = 0;

        [[nodiscard]] bool valid() const
        {
            const auto total = static_cast<size_t>(dims[0]) *
                               static_cast<size_t>(dims[1]) *
                               static_cast<size_t>(dims[2]);
            return dims[0] >= 2 && dims[1] >= 2 && dims[2] >= 2 &&
                   positions.size() == total &&
                   values.size() == total;
        }

        [[nodiscard]] size_t size() const { return values.size(); }

        void updateDomain()
        {
            if (positions.empty()) {
                domain = {};
                return;
            }
            Vec3f lo = positions[0];
            Vec3f hi = positions[0];
            for (const auto& p : positions) {
                lo[0] = std::min(lo[0], p[0]);
                lo[1] = std::min(lo[1], p[1]);
                lo[2] = std::min(lo[2], p[2]);
                hi[0] = std::max(hi[0], p[0]);
                hi[1] = std::max(hi[1], p[1]);
                hi[2] = std::max(hi[2], p[2]);
            }
            domain.min = lo;
            domain.max = hi;
        }

        [[nodiscard]] size_t index(const int i, const int j, const int k) const
        {
            return static_cast<size_t>(k) * (static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[0])) +
                   static_cast<size_t>(j) * static_cast<size_t>(dims[0]) +
                   static_cast<size_t>(i);
        }

        [[nodiscard]] float at(const int i, const int j, const int k) const
        {
            return values[index(i, j, k)];
        }

        /// Sample using Newton iteration + trilinear interpolation.
        /// Delegates to a CurvilinearVectorField3D-style implementation internally.
        [[nodiscard]] float sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return 0.0f;
            }

            if (!domain.contains(worldPos)) {
                return 0.0f;
            }

            const float fi = (worldPos[0] - domain.min[0]) /
                             std::max(domain.extentX(), 1.0e-20f) *
                             static_cast<float>(dims[0] - 1);
            const float fj = (worldPos[1] - domain.min[1]) /
                             std::max(domain.extentY(), 1.0e-20f) *
                             static_cast<float>(dims[1] - 1);
            const float fk = (worldPos[2] - domain.min[2]) /
                             std::max(domain.extentZ(), 1.0e-20f) *
                             static_cast<float>(dims[2] - 1);

            int ci = std::clamp(static_cast<int>(std::floor(fi)), 0, dims[0] - 2);
            int cj = std::clamp(static_cast<int>(std::floor(fj)), 0, dims[1] - 2);
            int ck = std::clamp(static_cast<int>(std::floor(fk)), 0, dims[2] - 2);

            constexpr int maxHops = 8;
            for (int hop = 0; hop < maxHops; ++hop) {
                float u = 0.5f, v = 0.5f, w = 0.5f;
                const bool converged = newtonInCell(ci, cj, ck, worldPos, u, v, w);

                if (converged && u >= -0.01f && u <= 1.01f &&
                    v >= -0.01f && v <= 1.01f &&
                    w >= -0.01f && w <= 1.01f) {
                    u = std::clamp(u, 0.0f, 1.0f);
                    v = std::clamp(v, 0.0f, 1.0f);
                    w = std::clamp(w, 0.0f, 1.0f);
                    return interpolateScalar(ci, cj, ck, u, v, w);
                }

                bool moved = false;
                if (u < 0.0f && ci > 0) { --ci; moved = true; }
                else if (u > 1.0f && ci < dims[0] - 2) { ++ci; moved = true; }
                if (v < 0.0f && cj > 0) { --cj; moved = true; }
                else if (v > 1.0f && cj < dims[1] - 2) { ++cj; moved = true; }
                if (w < 0.0f && ck > 0) { --ck; moved = true; }
                else if (w > 1.0f && ck < dims[2] - 2) { ++ck; moved = true; }

                if (!moved) break;
            }

            return 0.0f;
        }

        // ── IScalarField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] float sampleAt(const Vec3f& worldPos) const override
        {
            return sampleTrilinear(worldPos);
        }

    private:
        [[nodiscard]] bool newtonInCell(
            const int ci, const int cj, const int ck,
            const Vec3f& worldPos,
            float& u, float& v, float& w) const
        {
            using namespace vecmath;
            constexpr int maxIter = 10;
            constexpr float tol = 1.0e-6f;

            for (int iter = 0; iter < maxIter; ++iter) {
                const Vec3f mapped = interpolatePosition(ci, cj, ck, u, v, w);
                const Vec3f residual = sub(mapped, worldPos);
                if (length(residual) < tol) return true;

                const Mat3f J = cellJacobian(ci, cj, ck, u, v, w);
                const Vec3f delta = solve3x3(J, residual);
                u -= delta[0];
                v -= delta[1];
                w -= delta[2];
            }
            return false;
        }

        [[nodiscard]] Vec3f interpolatePosition(
            const int ci, const int cj, const int ck,
            const float u, const float v, const float w) const
        {
            using namespace vecmath;
            const Vec3f& p000 = positions[idx(ci,     cj,     ck)];
            const Vec3f& p100 = positions[idx(ci + 1, cj,     ck)];
            const Vec3f& p010 = positions[idx(ci,     cj + 1, ck)];
            const Vec3f& p110 = positions[idx(ci + 1, cj + 1, ck)];
            const Vec3f& p001 = positions[idx(ci,     cj,     ck + 1)];
            const Vec3f& p101 = positions[idx(ci + 1, cj,     ck + 1)];
            const Vec3f& p011 = positions[idx(ci,     cj + 1, ck + 1)];
            const Vec3f& p111 = positions[idx(ci + 1, cj + 1, ck + 1)];

            const Vec3f a0 = lerpVec(p000, p100, u);
            const Vec3f b0 = lerpVec(p010, p110, u);
            const Vec3f e0 = lerpVec(a0, b0, v);
            const Vec3f a1 = lerpVec(p001, p101, u);
            const Vec3f b1 = lerpVec(p011, p111, u);
            const Vec3f e1 = lerpVec(a1, b1, v);
            return lerpVec(e0, e1, w);
        }

        [[nodiscard]] float interpolateScalar(
            const int ci, const int cj, const int ck,
            const float u, const float v, const float w) const
        {
            using vecmath::lerp;
            const float d000 = values[idx(ci,     cj,     ck)];
            const float d100 = values[idx(ci + 1, cj,     ck)];
            const float d010 = values[idx(ci,     cj + 1, ck)];
            const float d110 = values[idx(ci + 1, cj + 1, ck)];
            const float d001 = values[idx(ci,     cj,     ck + 1)];
            const float d101 = values[idx(ci + 1, cj,     ck + 1)];
            const float d011 = values[idx(ci,     cj + 1, ck + 1)];
            const float d111 = values[idx(ci + 1, cj + 1, ck + 1)];

            const float a0 = lerp(d000, d100, u);
            const float b0 = lerp(d010, d110, u);
            const float e0 = lerp(a0, b0, v);
            const float a1 = lerp(d001, d101, u);
            const float b1 = lerp(d011, d111, u);
            const float e1 = lerp(a1, b1, v);
            return lerp(e0, e1, w);
        }

        [[nodiscard]] vecmath::Mat3f cellJacobian(
            const int ci, const int cj, const int ck,
            const float u, const float v, const float w) const
        {
            using namespace vecmath;
            const Vec3f& p000 = positions[idx(ci,     cj,     ck)];
            const Vec3f& p100 = positions[idx(ci + 1, cj,     ck)];
            const Vec3f& p010 = positions[idx(ci,     cj + 1, ck)];
            const Vec3f& p110 = positions[idx(ci + 1, cj + 1, ck)];
            const Vec3f& p001 = positions[idx(ci,     cj,     ck + 1)];
            const Vec3f& p101 = positions[idx(ci + 1, cj,     ck + 1)];
            const Vec3f& p011 = positions[idx(ci,     cj + 1, ck + 1)];
            const Vec3f& p111 = positions[idx(ci + 1, cj + 1, ck + 1)];

            const Vec3f dPdu = add(
                scale(add(scale(sub(p100, p000), 1.0f - v), scale(sub(p110, p010), v)), 1.0f - w),
                scale(add(scale(sub(p101, p001), 1.0f - v), scale(sub(p111, p011), v)), w));
            const Vec3f dPdv = add(
                scale(add(scale(sub(p010, p000), 1.0f - u), scale(sub(p110, p100), u)), 1.0f - w),
                scale(add(scale(sub(p011, p001), 1.0f - u), scale(sub(p111, p101), u)), w));
            const Vec3f dPdw = add(
                scale(sub(lerpVec(p001, p101, u), lerpVec(p000, p100, u)), 1.0f - v),
                scale(sub(lerpVec(p011, p111, u), lerpVec(p010, p110, u)), v));

            Mat3f J{};
            J.m[0] = dPdu[0]; J.m[1] = dPdv[0]; J.m[2] = dPdw[0];
            J.m[3] = dPdu[1]; J.m[4] = dPdv[1]; J.m[5] = dPdw[1];
            J.m[6] = dPdu[2]; J.m[7] = dPdv[2]; J.m[8] = dPdw[2];
            return J;
        }

        [[nodiscard]] size_t idx(const int i, const int j, const int k) const
        {
            return static_cast<size_t>(k) * (static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[0])) +
                   static_cast<size_t>(j) * static_cast<size_t>(dims[0]) +
                   static_cast<size_t>(i);
        }
    };

}  // namespace vis
