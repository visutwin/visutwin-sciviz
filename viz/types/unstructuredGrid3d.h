//
// Unstructured 3D grids: explicit vertex positions and cell connectivity tables.
//
// Supports tetrahedral (4 vertices) and hexahedral (8 vertices) cells with
// mixed cell types in the same mesh.  Field data is vertex-centered.
//
// Point location uses a uniform grid acceleration structure that is built
// lazily on first sample and invalidated when the version changes.
//
// Tetrahedral cells use exact barycentric interpolation (linear).
// Hexahedral cells use Newton iteration on isoparametric coordinates.
//
// Inspired by VTK's vtkUnstructuredGrid and Inviwo's cell-based data structures.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "fieldInterface3d.h"
#include "gridHelpers3d.h"
#include "vectorTypes.h"

namespace vis
{
    /// Cell types supported by UnstructuredGrid3D.
    enum class CellType : uint8_t
    {
        Tetrahedron = 4,    ///< 4 vertices, linear (barycentric) interpolation
        Hexahedron  = 8,    ///< 8 vertices, trilinear (isoparametric) interpolation
    };

    /// Descriptor for a single cell: its type and offset into the connectivity array.
    struct CellDescriptor
    {
        CellType type;
        uint32_t offset;    ///< Starting index in the connectivity array
    };

    /// Unstructured 3D vector field with explicit connectivity.
    ///
    /// Layout:
    ///   positions[i]     = world position of vertex i
    ///   values[i]        = vector value at vertex i  (vertex-centered)
    ///   cells[c]         = { type, offset }
    ///   connectivity[offset .. offset + numVerts(type)] = vertex indices for cell c
    ///
    struct UnstructuredVectorField3D : public IVectorField3D
    {
        std::vector<Vec3f> positions;           ///< Vertex world positions
        std::vector<Vec3f> values;              ///< Vertex-centered field values
        std::vector<CellDescriptor> cells;      ///< Cell descriptors
        std::vector<uint32_t> connectivity;     ///< Vertex indices per cell
        Domain3D domain{};                      ///< Cached bounding box
        uint64_t version = 0;

        // ── validation ───────────────────────────────────────────────────

        [[nodiscard]] bool valid() const
        {
            return !positions.empty() &&
                   positions.size() == values.size() &&
                   !cells.empty() &&
                   !connectivity.empty();
        }

        [[nodiscard]] size_t vertexCount() const { return positions.size(); }
        [[nodiscard]] size_t cellCount() const { return cells.size(); }

        /// Recompute bounding box from vertex positions.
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

        // ── spatial acceleration ─────────────────────────────────────────

        /// Build the uniform grid acceleration structure for point location.
        /// Must be called after modifying geometry, before sampling.
        void buildLocator()
        {
            locator_.build(*this);
            locatorVersion_ = version;
        }

        // ── sampling ─────────────────────────────────────────────────────

        /// Sample the field at a world position.
        /// Automatically builds the locator on first call or when version changes.
        [[nodiscard]] Vec3f sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return {0.0f, 0.0f, 0.0f};
            }

            if (!domain.contains(worldPos)) {
                return {0.0f, 0.0f, 0.0f};
            }

            // Lazy locator build
            if (locatorVersion_ != version) {
                locator_.build(*this);
                locatorVersion_ = version;
            }

            // Find containing cell
            const auto cellIdx = locator_.findCell(*this, worldPos);
            if (!cellIdx.has_value()) {
                return {0.0f, 0.0f, 0.0f};
            }

            return interpolateInCell(cellIdx.value(), worldPos);
        }

        // ── IVectorField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override
        {
            return sampleTrilinear(worldPos);
        }

    private:
        // ── Cell interpolation ───────────────────────────────────────────

        /// Interpolate the field value at worldPos within the specified cell.
        [[nodiscard]] Vec3f interpolateInCell(
            const uint32_t cellIdx, const Vec3f& worldPos) const
        {
            const auto& cell = cells[cellIdx];

            switch (cell.type) {
                case CellType::Tetrahedron:
                    return interpolateTet(cell.offset, worldPos);
                case CellType::Hexahedron:
                    return interpolateHex(cell.offset, worldPos);
                default:
                    return {0.0f, 0.0f, 0.0f};
            }
        }

        /// Barycentric interpolation within a tetrahedron.
        [[nodiscard]] Vec3f interpolateTet(
            const uint32_t offset, const Vec3f& worldPos) const
        {
            using namespace vecmath;

            const uint32_t i0 = connectivity[offset];
            const uint32_t i1 = connectivity[offset + 1];
            const uint32_t i2 = connectivity[offset + 2];
            const uint32_t i3 = connectivity[offset + 3];

            const Vec3f& v0 = positions[i0];
            const Vec3f& v1 = positions[i1];
            const Vec3f& v2 = positions[i2];
            const Vec3f& v3 = positions[i3];

            // Compute barycentric coordinates
            const Vec3f e1 = sub(v1, v0);
            const Vec3f e2 = sub(v2, v0);
            const Vec3f e3 = sub(v3, v0);
            const Vec3f ep = sub(worldPos, v0);

            const float det = dot(e1, cross(e2, e3));
            if (std::abs(det) < 1.0e-12f) {
                return {0.0f, 0.0f, 0.0f};  // degenerate tet
            }
            const float invDet = 1.0f / det;

            const float b1 = dot(ep, cross(e2, e3)) * invDet;
            const float b2 = dot(e1, cross(ep, e3)) * invDet;
            const float b3 = dot(e1, cross(e2, ep)) * invDet;
            const float b0 = 1.0f - b1 - b2 - b3;

            // Interpolate values
            const Vec3f& f0 = values[i0];
            const Vec3f& f1 = values[i1];
            const Vec3f& f2 = values[i2];
            const Vec3f& f3 = values[i3];

            return {
                b0 * f0[0] + b1 * f1[0] + b2 * f2[0] + b3 * f3[0],
                b0 * f0[1] + b1 * f1[1] + b2 * f2[1] + b3 * f3[1],
                b0 * f0[2] + b1 * f1[2] + b2 * f2[2] + b3 * f3[2]
            };
        }

        /// Isoparametric interpolation within a hexahedron.
        /// Uses Newton iteration to find parametric coordinates (r,s,t) in [-1,1]^3.
        [[nodiscard]] Vec3f interpolateHex(
            const uint32_t offset, const Vec3f& worldPos) const
        {
            using namespace vecmath;

            // Get 8 vertex positions (VTK hexahedron ordering)
            Vec3f verts[8];
            for (int i = 0; i < 8; ++i) {
                verts[i] = positions[connectivity[offset + i]];
            }

            // Newton iteration to find (r,s,t) in [-1,1]^3
            float r = 0.0f, s = 0.0f, t = 0.0f;

            constexpr int maxIter = 10;
            constexpr float tol = 1.0e-6f;

            for (int iter = 0; iter < maxIter; ++iter) {
                const Vec3f mapped = hexTrilinear(verts, r, s, t);
                const Vec3f residual = sub(mapped, worldPos);
                if (length(residual) < tol) break;

                const Mat3f J = hexJacobian(verts, r, s, t);
                const Vec3f delta = solve3x3(J, residual);
                r -= delta[0];
                s -= delta[1];
                t -= delta[2];
            }

            // Clamp to valid range
            r = std::clamp(r, -1.0f, 1.0f);
            s = std::clamp(s, -1.0f, 1.0f);
            t = std::clamp(t, -1.0f, 1.0f);

            // Interpolate field values using shape functions
            Vec3f vals[8];
            for (int i = 0; i < 8; ++i) {
                vals[i] = values[connectivity[offset + i]];
            }
            return hexTrilinear(vals, r, s, t);
        }

        /// Trilinear shape functions for a hexahedron at parametric (r,s,t) in [-1,1]^3.
        /// Shape functions: N_i = (1/8)(1 + r_i*r)(1 + s_i*s)(1 + t_i*t)
        template <typename T>
        [[nodiscard]] static T hexTrilinear(const T verts[8],
                                             const float r, const float s, const float t)
        {
            // Standard hexahedron node order: (-,-,-), (+,-,-), (+,+,-), (-,+,-),
            //                                  (-,-,+), (+,-,+), (+,+,+), (-,+,+)
            const float weights[8] = {
                (1 - r) * (1 - s) * (1 - t),  // node 0: (-,-,-)
                (1 + r) * (1 - s) * (1 - t),  // node 1: (+,-,-)
                (1 + r) * (1 + s) * (1 - t),  // node 2: (+,+,-)
                (1 - r) * (1 + s) * (1 - t),  // node 3: (-,+,-)
                (1 - r) * (1 - s) * (1 + t),  // node 4: (-,-,+)
                (1 + r) * (1 - s) * (1 + t),  // node 5: (+,-,+)
                (1 + r) * (1 + s) * (1 + t),  // node 6: (+,+,+)
                (1 - r) * (1 + s) * (1 + t),  // node 7: (-,+,+)
            };

            if constexpr (std::is_same_v<T, Vec3f>) {
                Vec3f result{0.0f, 0.0f, 0.0f};
                for (int i = 0; i < 8; ++i) {
                    const float w = weights[i] * 0.125f;
                    result[0] += w * verts[i][0];
                    result[1] += w * verts[i][1];
                    result[2] += w * verts[i][2];
                }
                return result;
            } else {
                float result = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    result += weights[i] * 0.125f * verts[i];
                }
                return result;
            }
        }

        /// Jacobian of the hexahedral trilinear mapping at (r,s,t).
        [[nodiscard]] static vecmath::Mat3f hexJacobian(
            const Vec3f verts[8], const float r, const float s, const float t)
        {
            // dN/dr, dN/ds, dN/dt for each shape function
            const float dNdr[8] = {
                -(1 - s) * (1 - t),  (1 - s) * (1 - t),
                 (1 + s) * (1 - t), -(1 + s) * (1 - t),
                -(1 - s) * (1 + t),  (1 - s) * (1 + t),
                 (1 + s) * (1 + t), -(1 + s) * (1 + t),
            };
            const float dNds[8] = {
                -(1 - r) * (1 - t), -(1 + r) * (1 - t),
                 (1 + r) * (1 - t),  (1 - r) * (1 - t),
                -(1 - r) * (1 + t), -(1 + r) * (1 + t),
                 (1 + r) * (1 + t),  (1 - r) * (1 + t),
            };
            const float dNdt[8] = {
                -(1 - r) * (1 - s), -(1 + r) * (1 - s),
                -(1 + r) * (1 + s), -(1 - r) * (1 + s),
                 (1 - r) * (1 - s),  (1 + r) * (1 - s),
                 (1 + r) * (1 + s),  (1 - r) * (1 + s),
            };

            vecmath::Mat3f J{};
            for (int i = 0; i < 8; ++i) {
                const float dr = dNdr[i] * 0.125f;
                const float ds = dNds[i] * 0.125f;
                const float dt = dNdt[i] * 0.125f;
                J.m[0] += dr * verts[i][0];  J.m[1] += ds * verts[i][0];  J.m[2] += dt * verts[i][0];
                J.m[3] += dr * verts[i][1];  J.m[4] += ds * verts[i][1];  J.m[5] += dt * verts[i][1];
                J.m[6] += dr * verts[i][2];  J.m[7] += ds * verts[i][2];  J.m[8] += dt * verts[i][2];
            }
            return J;
        }

        // ── Uniform grid cell locator ────────────────────────────────────

        struct CellLocator
        {
            Vec3i gridDims{0, 0, 0};
            Domain3D gridDomain{};
            Vec3f cellSize{0.0f, 0.0f, 0.0f};
            std::vector<std::vector<uint32_t>> buckets;

            void build(const UnstructuredVectorField3D& grid)
            {
                if (grid.cells.empty() || grid.positions.empty()) {
                    gridDims = {0, 0, 0};
                    buckets.clear();
                    return;
                }

                gridDomain = grid.domain;

                // Slightly expand domain to avoid boundary issues
                const float pad = 1.0e-5f;
                gridDomain.min[0] -= pad;
                gridDomain.min[1] -= pad;
                gridDomain.min[2] -= pad;
                gridDomain.max[0] += pad;
                gridDomain.max[1] += pad;
                gridDomain.max[2] += pad;

                // Resolution: ~cbrt(numCells), clamped to [4, 128]
                const int res = std::clamp(
                    static_cast<int>(std::ceil(std::cbrt(static_cast<double>(grid.cells.size())))),
                    4, 128);
                gridDims = {res, res, res};

                cellSize = {
                    gridDomain.extentX() / static_cast<float>(res),
                    gridDomain.extentY() / static_cast<float>(res),
                    gridDomain.extentZ() / static_cast<float>(res),
                };

                const size_t totalBuckets = static_cast<size_t>(res) *
                                            static_cast<size_t>(res) *
                                            static_cast<size_t>(res);
                buckets.assign(totalBuckets, {});

                // Insert each cell into overlapping buckets
                for (uint32_t c = 0; c < static_cast<uint32_t>(grid.cells.size()); ++c) {
                    const auto& cell = grid.cells[c];
                    const int numVerts = static_cast<int>(cell.type);

                    // Compute cell bounding box
                    Vec3f lo = grid.positions[grid.connectivity[cell.offset]];
                    Vec3f hi = lo;
                    for (int v = 1; v < numVerts; ++v) {
                        const Vec3f& p = grid.positions[grid.connectivity[cell.offset + v]];
                        lo[0] = std::min(lo[0], p[0]);
                        lo[1] = std::min(lo[1], p[1]);
                        lo[2] = std::min(lo[2], p[2]);
                        hi[0] = std::max(hi[0], p[0]);
                        hi[1] = std::max(hi[1], p[1]);
                        hi[2] = std::max(hi[2], p[2]);
                    }

                    // Map cell bbox to grid bucket range
                    const int iLo = bucketIndex(lo[0], gridDomain.min[0], cellSize[0], res);
                    const int jLo = bucketIndex(lo[1], gridDomain.min[1], cellSize[1], res);
                    const int kLo = bucketIndex(lo[2], gridDomain.min[2], cellSize[2], res);
                    const int iHi = bucketIndex(hi[0], gridDomain.min[0], cellSize[0], res);
                    const int jHi = bucketIndex(hi[1], gridDomain.min[1], cellSize[1], res);
                    const int kHi = bucketIndex(hi[2], gridDomain.min[2], cellSize[2], res);

                    for (int k = kLo; k <= kHi; ++k) {
                        for (int j = jLo; j <= jHi; ++j) {
                            for (int i = iLo; i <= iHi; ++i) {
                                const size_t flatIdx =
                                    static_cast<size_t>(k) * static_cast<size_t>(res) *
                                    static_cast<size_t>(res) +
                                    static_cast<size_t>(j) * static_cast<size_t>(res) +
                                    static_cast<size_t>(i);
                                buckets[flatIdx].push_back(c);
                            }
                        }
                    }
                }
            }

            /// Find the cell containing worldPos, or nullopt if none.
            [[nodiscard]] std::optional<uint32_t> findCell(
                const UnstructuredVectorField3D& grid,
                const Vec3f& worldPos) const
            {
                if (buckets.empty()) return std::nullopt;

                const int res = gridDims[0];
                const int bi = bucketIndex(worldPos[0], gridDomain.min[0], cellSize[0], res);
                const int bj = bucketIndex(worldPos[1], gridDomain.min[1], cellSize[1], res);
                const int bk = bucketIndex(worldPos[2], gridDomain.min[2], cellSize[2], res);

                const size_t flatIdx =
                    static_cast<size_t>(bk) * static_cast<size_t>(res) *
                    static_cast<size_t>(res) +
                    static_cast<size_t>(bj) * static_cast<size_t>(res) +
                    static_cast<size_t>(bi);

                if (flatIdx >= buckets.size()) return std::nullopt;

                for (const uint32_t cellIdx : buckets[flatIdx]) {
                    if (containsPoint(grid, cellIdx, worldPos)) {
                        return cellIdx;
                    }
                }

                return std::nullopt;
            }

        private:
            [[nodiscard]] static int bucketIndex(
                const float value, const float domainMin,
                const float cellSize, const int res)
            {
                if (cellSize < 1.0e-20f) return 0;
                return std::clamp(
                    static_cast<int>((value - domainMin) / cellSize),
                    0, res - 1);
            }

            /// Test if a cell contains the given world point.
            [[nodiscard]] static bool containsPoint(
                const UnstructuredVectorField3D& grid,
                const uint32_t cellIdx,
                const Vec3f& worldPos)
            {
                const auto& cell = grid.cells[cellIdx];

                switch (cell.type) {
                    case CellType::Tetrahedron:
                        return containsTet(grid, cell.offset, worldPos);
                    case CellType::Hexahedron:
                        return containsHex(grid, cell.offset, worldPos);
                    default:
                        return false;
                }
            }

            /// Tetrahedron containment via barycentric coordinates.
            [[nodiscard]] static bool containsTet(
                const UnstructuredVectorField3D& grid,
                const uint32_t offset,
                const Vec3f& worldPos)
            {
                using namespace vecmath;
                constexpr float eps = -1.0e-6f;

                const Vec3f& v0 = grid.positions[grid.connectivity[offset]];
                const Vec3f& v1 = grid.positions[grid.connectivity[offset + 1]];
                const Vec3f& v2 = grid.positions[grid.connectivity[offset + 2]];
                const Vec3f& v3 = grid.positions[grid.connectivity[offset + 3]];

                const Vec3f e1 = sub(v1, v0);
                const Vec3f e2 = sub(v2, v0);
                const Vec3f e3 = sub(v3, v0);
                const Vec3f ep = sub(worldPos, v0);

                const float det = dot(e1, cross(e2, e3));
                if (std::abs(det) < 1.0e-12f) return false;
                const float invDet = 1.0f / det;

                const float b1 = dot(ep, cross(e2, e3)) * invDet;
                const float b2 = dot(e1, cross(ep, e3)) * invDet;
                const float b3 = dot(e1, cross(e2, ep)) * invDet;
                const float b0 = 1.0f - b1 - b2 - b3;

                return b0 >= eps && b1 >= eps && b2 >= eps && b3 >= eps;
            }

            /// Hexahedron containment via Newton iteration on isoparametric coords.
            [[nodiscard]] static bool containsHex(
                const UnstructuredVectorField3D& grid,
                const uint32_t offset,
                const Vec3f& worldPos)
            {
                using namespace vecmath;

                Vec3f verts[8];
                for (int i = 0; i < 8; ++i) {
                    verts[i] = grid.positions[grid.connectivity[offset + i]];
                }

                // Quick bounding box check
                Vec3f lo = verts[0], hi = verts[0];
                for (int i = 1; i < 8; ++i) {
                    lo[0] = std::min(lo[0], verts[i][0]);
                    lo[1] = std::min(lo[1], verts[i][1]);
                    lo[2] = std::min(lo[2], verts[i][2]);
                    hi[0] = std::max(hi[0], verts[i][0]);
                    hi[1] = std::max(hi[1], verts[i][1]);
                    hi[2] = std::max(hi[2], verts[i][2]);
                }
                constexpr float pad = 1.0e-6f;
                if (worldPos[0] < lo[0] - pad || worldPos[0] > hi[0] + pad ||
                    worldPos[1] < lo[1] - pad || worldPos[1] > hi[1] + pad ||
                    worldPos[2] < lo[2] - pad || worldPos[2] > hi[2] + pad) {
                    return false;
                }

                // Newton iteration
                float r = 0.0f, s = 0.0f, t = 0.0f;
                constexpr int maxIter = 10;
                constexpr float tol = 1.0e-6f;

                for (int iter = 0; iter < maxIter; ++iter) {
                    const Vec3f mapped = hexTrilinearPos(verts, r, s, t);
                    const Vec3f residual = sub(mapped, worldPos);
                    if (length(residual) < tol) break;

                    const Mat3f J = hexJacobianPos(verts, r, s, t);
                    const Vec3f delta = solve3x3(J, residual);
                    r -= delta[0];
                    s -= delta[1];
                    t -= delta[2];
                }

                constexpr float margin = 1.0f + 1.0e-4f;
                return r >= -margin && r <= margin &&
                       s >= -margin && s <= margin &&
                       t >= -margin && t <= margin;
            }

            /// Trilinear position interpolation for hex containment test.
            [[nodiscard]] static Vec3f hexTrilinearPos(
                const Vec3f verts[8], const float r, const float s, const float t)
            {
                const float w[8] = {
                    (1 - r) * (1 - s) * (1 - t),
                    (1 + r) * (1 - s) * (1 - t),
                    (1 + r) * (1 + s) * (1 - t),
                    (1 - r) * (1 + s) * (1 - t),
                    (1 - r) * (1 - s) * (1 + t),
                    (1 + r) * (1 - s) * (1 + t),
                    (1 + r) * (1 + s) * (1 + t),
                    (1 - r) * (1 + s) * (1 + t),
                };
                Vec3f result{0.0f, 0.0f, 0.0f};
                for (int i = 0; i < 8; ++i) {
                    const float wi = w[i] * 0.125f;
                    result[0] += wi * verts[i][0];
                    result[1] += wi * verts[i][1];
                    result[2] += wi * verts[i][2];
                }
                return result;
            }

            /// Jacobian for hex containment test.
            [[nodiscard]] static vecmath::Mat3f hexJacobianPos(
                const Vec3f verts[8], const float r, const float s, const float t)
            {
                const float dNdr[8] = {
                    -(1 - s) * (1 - t),  (1 - s) * (1 - t),
                     (1 + s) * (1 - t), -(1 + s) * (1 - t),
                    -(1 - s) * (1 + t),  (1 - s) * (1 + t),
                     (1 + s) * (1 + t), -(1 + s) * (1 + t),
                };
                const float dNds[8] = {
                    -(1 - r) * (1 - t), -(1 + r) * (1 - t),
                     (1 + r) * (1 - t),  (1 - r) * (1 - t),
                    -(1 - r) * (1 + t), -(1 + r) * (1 + t),
                     (1 + r) * (1 + t),  (1 - r) * (1 + t),
                };
                const float dNdt[8] = {
                    -(1 - r) * (1 - s), -(1 + r) * (1 - s),
                    -(1 + r) * (1 + s), -(1 - r) * (1 + s),
                     (1 - r) * (1 - s),  (1 + r) * (1 - s),
                     (1 + r) * (1 + s),  (1 - r) * (1 + s),
                };

                vecmath::Mat3f J{};
                for (int i = 0; i < 8; ++i) {
                    const float dr = dNdr[i] * 0.125f;
                    const float ds = dNds[i] * 0.125f;
                    const float dt = dNdt[i] * 0.125f;
                    J.m[0] += dr * verts[i][0]; J.m[1] += ds * verts[i][0]; J.m[2] += dt * verts[i][0];
                    J.m[3] += dr * verts[i][1]; J.m[4] += ds * verts[i][1]; J.m[5] += dt * verts[i][1];
                    J.m[6] += dr * verts[i][2]; J.m[7] += ds * verts[i][2]; J.m[8] += dt * verts[i][2];
                }
                return J;
            }
        };

        mutable CellLocator locator_;
        mutable uint64_t locatorVersion_ = 0;
    };

    /// Unstructured 3D scalar field with explicit connectivity.
    struct UnstructuredScalarField3D : public IScalarField3D
    {
        std::vector<Vec3f> positions;
        std::vector<float> values;
        std::vector<CellDescriptor> cells;
        std::vector<uint32_t> connectivity;
        Domain3D domain{};
        uint64_t version = 0;

        [[nodiscard]] bool valid() const
        {
            return !positions.empty() &&
                   positions.size() == values.size() &&
                   !cells.empty() &&
                   !connectivity.empty();
        }

        [[nodiscard]] size_t vertexCount() const { return positions.size(); }
        [[nodiscard]] size_t cellCount() const { return cells.size(); }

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

        void buildLocator()
        {
            locator_.build(*this);
            locatorVersion_ = version;
        }

        [[nodiscard]] float sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) return 0.0f;
            if (!domain.contains(worldPos)) return 0.0f;

            if (locatorVersion_ != version) {
                locator_.build(*this);
                locatorVersion_ = version;
            }

            const auto cellIdx = locator_.findCell(*this, worldPos);
            if (!cellIdx.has_value()) return 0.0f;

            return interpolateInCell(cellIdx.value(), worldPos);
        }

        // ── IScalarField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] float sampleAt(const Vec3f& worldPos) const override
        {
            return sampleTrilinear(worldPos);
        }

    private:
        [[nodiscard]] float interpolateInCell(
            const uint32_t cellIdx, const Vec3f& worldPos) const
        {
            const auto& cell = cells[cellIdx];
            switch (cell.type) {
                case CellType::Tetrahedron:
                    return interpolateTet(cell.offset, worldPos);
                case CellType::Hexahedron:
                    return interpolateHex(cell.offset, worldPos);
                default:
                    return 0.0f;
            }
        }

        [[nodiscard]] float interpolateTet(
            const uint32_t offset, const Vec3f& worldPos) const
        {
            using namespace vecmath;
            const uint32_t i0 = connectivity[offset];
            const uint32_t i1 = connectivity[offset + 1];
            const uint32_t i2 = connectivity[offset + 2];
            const uint32_t i3 = connectivity[offset + 3];

            const Vec3f e1 = sub(positions[i1], positions[i0]);
            const Vec3f e2 = sub(positions[i2], positions[i0]);
            const Vec3f e3 = sub(positions[i3], positions[i0]);
            const Vec3f ep = sub(worldPos, positions[i0]);

            const float det = dot(e1, cross(e2, e3));
            if (std::abs(det) < 1.0e-12f) return 0.0f;
            const float invDet = 1.0f / det;

            const float b1 = dot(ep, cross(e2, e3)) * invDet;
            const float b2 = dot(e1, cross(ep, e3)) * invDet;
            const float b3 = dot(e1, cross(e2, ep)) * invDet;
            const float b0 = 1.0f - b1 - b2 - b3;

            return b0 * values[i0] + b1 * values[i1] + b2 * values[i2] + b3 * values[i3];
        }

        /// The isoparametric coordinates (r, s, t in [-1, 1] inside) of a point in a hexahedron,
        /// by Newton iteration from the centre. Shared by interpolation and the locator's
        /// containment test so the two agree.
        static void hexParametric(const Vec3f verts[8], const Vec3f& worldPos, float& r, float& s, float& t)
        {
            using namespace vecmath;

            r = 0.0f;
            s = 0.0f;
            t = 0.0f;
            constexpr int maxIter = 10;
            constexpr float tol = 1.0e-6f;

            for (int iter = 0; iter < maxIter; ++iter) {
                // Compute mapped position using shape functions
                const float w[8] = {
                    (1-r)*(1-s)*(1-t), (1+r)*(1-s)*(1-t),
                    (1+r)*(1+s)*(1-t), (1-r)*(1+s)*(1-t),
                    (1-r)*(1-s)*(1+t), (1+r)*(1-s)*(1+t),
                    (1+r)*(1+s)*(1+t), (1-r)*(1+s)*(1+t),
                };
                Vec3f mapped{0.0f, 0.0f, 0.0f};
                for (int i = 0; i < 8; ++i) {
                    const float wi = w[i] * 0.125f;
                    mapped[0] += wi * verts[i][0];
                    mapped[1] += wi * verts[i][1];
                    mapped[2] += wi * verts[i][2];
                }

                const Vec3f residual = sub(mapped, worldPos);
                if (length(residual) < tol) break;

                // Jacobian
                const float dNdr[8] = {
                    -(1-s)*(1-t),  (1-s)*(1-t),  (1+s)*(1-t), -(1+s)*(1-t),
                    -(1-s)*(1+t),  (1-s)*(1+t),  (1+s)*(1+t), -(1+s)*(1+t),
                };
                const float dNds[8] = {
                    -(1-r)*(1-t), -(1+r)*(1-t),  (1+r)*(1-t),  (1-r)*(1-t),
                    -(1-r)*(1+t), -(1+r)*(1+t),  (1+r)*(1+t),  (1-r)*(1+t),
                };
                const float dNdt[8] = {
                    -(1-r)*(1-s), -(1+r)*(1-s), -(1+r)*(1+s), -(1-r)*(1+s),
                     (1-r)*(1-s),  (1+r)*(1-s),  (1+r)*(1+s),  (1-r)*(1+s),
                };

                Mat3f J{};
                for (int i = 0; i < 8; ++i) {
                    const float dr = dNdr[i] * 0.125f;
                    const float ds = dNds[i] * 0.125f;
                    const float dt = dNdt[i] * 0.125f;
                    J.m[0] += dr*verts[i][0]; J.m[1] += ds*verts[i][0]; J.m[2] += dt*verts[i][0];
                    J.m[3] += dr*verts[i][1]; J.m[4] += ds*verts[i][1]; J.m[5] += dt*verts[i][1];
                    J.m[6] += dr*verts[i][2]; J.m[7] += ds*verts[i][2]; J.m[8] += dt*verts[i][2];
                }

                const Vec3f delta = solve3x3(J, residual);
                r -= delta[0];
                s -= delta[1];
                t -= delta[2];
            }
        }

        [[nodiscard]] float interpolateHex(
            const uint32_t offset, const Vec3f& worldPos) const
        {
            Vec3f verts[8];
            for (int i = 0; i < 8; ++i) {
                verts[i] = positions[connectivity[offset + i]];
            }

            float r, s, t;
            hexParametric(verts, worldPos, r, s, t);

            r = std::clamp(r, -1.0f, 1.0f);
            s = std::clamp(s, -1.0f, 1.0f);
            t = std::clamp(t, -1.0f, 1.0f);

            // Interpolate scalar value
            const float w[8] = {
                (1-r)*(1-s)*(1-t), (1+r)*(1-s)*(1-t),
                (1+r)*(1+s)*(1-t), (1-r)*(1+s)*(1-t),
                (1-r)*(1-s)*(1+t), (1+r)*(1-s)*(1+t),
                (1+r)*(1+s)*(1+t), (1-r)*(1+s)*(1+t),
            };
            float result = 0.0f;
            for (int i = 0; i < 8; ++i) {
                result += w[i] * 0.125f * values[connectivity[offset + i]];
            }
            return result;
        }

        // Reuse the same locator structure from UnstructuredVectorField3D.
        // Templated to avoid coupling the two types.
        struct ScalarCellLocator
        {
            Vec3i gridDims{0, 0, 0};
            Domain3D gridDomain{};
            Vec3f cellSize{0.0f, 0.0f, 0.0f};
            std::vector<std::vector<uint32_t>> buckets;

            void build(const UnstructuredScalarField3D& grid)
            {
                if (grid.cells.empty() || grid.positions.empty()) {
                    gridDims = {0, 0, 0};
                    buckets.clear();
                    return;
                }

                gridDomain = grid.domain;
                const float pad = 1.0e-5f;
                gridDomain.min[0] -= pad; gridDomain.min[1] -= pad; gridDomain.min[2] -= pad;
                gridDomain.max[0] += pad; gridDomain.max[1] += pad; gridDomain.max[2] += pad;

                const int res = std::clamp(
                    static_cast<int>(std::ceil(std::cbrt(static_cast<double>(grid.cells.size())))),
                    4, 128);
                gridDims = {res, res, res};
                cellSize = {
                    gridDomain.extentX() / static_cast<float>(res),
                    gridDomain.extentY() / static_cast<float>(res),
                    gridDomain.extentZ() / static_cast<float>(res),
                };

                const size_t total = static_cast<size_t>(res) * static_cast<size_t>(res) * static_cast<size_t>(res);
                buckets.assign(total, {});

                for (uint32_t c = 0; c < static_cast<uint32_t>(grid.cells.size()); ++c) {
                    const auto& cell = grid.cells[c];
                    const int numVerts = static_cast<int>(cell.type);
                    Vec3f lo = grid.positions[grid.connectivity[cell.offset]];
                    Vec3f hi = lo;
                    for (int v = 1; v < numVerts; ++v) {
                        const Vec3f& p = grid.positions[grid.connectivity[cell.offset + v]];
                        lo[0] = std::min(lo[0], p[0]); lo[1] = std::min(lo[1], p[1]); lo[2] = std::min(lo[2], p[2]);
                        hi[0] = std::max(hi[0], p[0]); hi[1] = std::max(hi[1], p[1]); hi[2] = std::max(hi[2], p[2]);
                    }

                    const int iLo = bIdx(lo[0], gridDomain.min[0], cellSize[0], res);
                    const int jLo = bIdx(lo[1], gridDomain.min[1], cellSize[1], res);
                    const int kLo = bIdx(lo[2], gridDomain.min[2], cellSize[2], res);
                    const int iHi = bIdx(hi[0], gridDomain.min[0], cellSize[0], res);
                    const int jHi = bIdx(hi[1], gridDomain.min[1], cellSize[1], res);
                    const int kHi = bIdx(hi[2], gridDomain.min[2], cellSize[2], res);

                    for (int k = kLo; k <= kHi; ++k)
                        for (int j = jLo; j <= jHi; ++j)
                            for (int i = iLo; i <= iHi; ++i)
                                buckets[static_cast<size_t>(k)*res*res + static_cast<size_t>(j)*res + i].push_back(c);
                }
            }

            [[nodiscard]] std::optional<uint32_t> findCell(
                const UnstructuredScalarField3D& grid,
                const Vec3f& worldPos) const
            {
                if (buckets.empty()) return std::nullopt;
                const int res = gridDims[0];
                const int bi = bIdx(worldPos[0], gridDomain.min[0], cellSize[0], res);
                const int bj = bIdx(worldPos[1], gridDomain.min[1], cellSize[1], res);
                const int bk = bIdx(worldPos[2], gridDomain.min[2], cellSize[2], res);

                const size_t flatIdx = static_cast<size_t>(bk)*res*res + static_cast<size_t>(bj)*res + bi;
                if (flatIdx >= buckets.size()) return std::nullopt;

                for (const uint32_t cellIdx : buckets[flatIdx]) {
                    if (containsPoint(grid, cellIdx, worldPos))
                        return cellIdx;
                }
                return std::nullopt;
            }

        private:
            [[nodiscard]] static int bIdx(float value, float domainMin, float cs, int res)
            {
                if (cs < 1.0e-20f) return 0;
                return std::clamp(static_cast<int>((value - domainMin) / cs), 0, res - 1);
            }

            [[nodiscard]] static bool containsPoint(
                const UnstructuredScalarField3D& grid,
                uint32_t cellIdx, const Vec3f& worldPos)
            {
                using namespace vecmath;
                const auto& cell = grid.cells[cellIdx];
                if (cell.type == CellType::Tetrahedron) {
                    constexpr float eps = -1.0e-6f;
                    const Vec3f& v0 = grid.positions[grid.connectivity[cell.offset]];
                    const Vec3f& v1 = grid.positions[grid.connectivity[cell.offset+1]];
                    const Vec3f& v2 = grid.positions[grid.connectivity[cell.offset+2]];
                    const Vec3f& v3 = grid.positions[grid.connectivity[cell.offset+3]];
                    const Vec3f e1 = sub(v1,v0), e2 = sub(v2,v0), e3 = sub(v3,v0), ep = sub(worldPos,v0);
                    const float det = dot(e1, cross(e2, e3));
                    if (std::abs(det) < 1.0e-12f) return false;
                    const float invDet = 1.0f / det;
                    const float b1 = dot(ep, cross(e2, e3)) * invDet;
                    const float b2 = dot(e1, cross(ep, e3)) * invDet;
                    const float b3 = dot(e1, cross(e2, ep)) * invDet;
                    const float b0 = 1.0f - b1 - b2 - b3;
                    return b0 >= eps && b1 >= eps && b2 >= eps && b3 >= eps;
                }
                if (cell.type != CellType::Hexahedron) return false;

                // Hexahedron: bounding box first, then the isoparametric coordinates must lie
                // in [-1, 1] (with the same margin as UnstructuredVectorField3D's locator).
                Vec3f verts[8];
                for (int i = 0; i < 8; ++i) {
                    verts[i] = grid.positions[grid.connectivity[cell.offset + i]];
                }
                Vec3f lo = verts[0], hi = verts[0];
                for (int i = 1; i < 8; ++i) {
                    for (int a = 0; a < 3; ++a) {
                        lo[a] = std::min(lo[a], verts[i][a]);
                        hi[a] = std::max(hi[a], verts[i][a]);
                    }
                }
                constexpr float pad = 1.0e-6f;
                for (int a = 0; a < 3; ++a) {
                    if (worldPos[a] < lo[a] - pad || worldPos[a] > hi[a] + pad) return false;
                }

                float r, s, t;
                UnstructuredScalarField3D::hexParametric(verts, worldPos, r, s, t);
                constexpr float margin = 1.0f + 1.0e-4f;
                return r >= -margin && r <= margin &&
                       s >= -margin && s <= margin &&
                       t >= -margin && t <= margin;
            }
        };

        mutable ScalarCellLocator locator_;
        mutable uint64_t locatorVersion_ = 0;
    };

}  // namespace vis
