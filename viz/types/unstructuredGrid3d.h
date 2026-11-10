//
// Unstructured 3D grids: explicit vertex positions and cell connectivity tables.
//
// Supports tetrahedral (4 vertices) and hexahedral (8 vertices) cells with
// mixed cell types in the same mesh.  Field data is vertex-centered.
//
// Point location uses a uniform grid acceleration structure that is built
// lazily on first sample and rebuilt when the version changes.
//
// Tetrahedral cells use exact barycentric interpolation (linear).
// Hexahedral cells use Newton iteration on isoparametric coordinates.
//
// The vector and the scalar field are one implementation (detail_unstructured::UnstructuredGrid3D)
// over their value type: the geometry, the locator, the containment tests and the
// interpolation weights do not depend on what the vertices carry.
//
// Inspired by VTK's vtkUnstructuredGrid and Inviwo's cell-based data structures.
//

#pragma once

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include "fieldInterface3d.h"
#include "gridHelpers3d.h"
#include "vectorTypes.h"

namespace vis
{
    /// Cell types supported by the unstructured grids.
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

    namespace detail_unstructured
    {
        using vecmath::addWeighted;
        using vecmath::zeroValue;

        // ── Hexahedron geometry ────────────────────────────────────────────

        /// The 8 trilinear shape functions at parametric (r, s, t) in [-1, 1]^3, VTK node order:
        /// (-,-,-), (+,-,-), (+,+,-), (-,+,-), (-,-,+), (+,-,+), (+,+,+), (-,+,+).
        inline void hexWeights(const float r, const float s, const float t, float w[8])
        {
            w[0] = 0.125f * (1 - r) * (1 - s) * (1 - t);
            w[1] = 0.125f * (1 + r) * (1 - s) * (1 - t);
            w[2] = 0.125f * (1 + r) * (1 + s) * (1 - t);
            w[3] = 0.125f * (1 - r) * (1 + s) * (1 - t);
            w[4] = 0.125f * (1 - r) * (1 - s) * (1 + t);
            w[5] = 0.125f * (1 + r) * (1 - s) * (1 + t);
            w[6] = 0.125f * (1 + r) * (1 + s) * (1 + t);
            w[7] = 0.125f * (1 - r) * (1 + s) * (1 + t);
        }

        /// Jacobian of the hexahedral trilinear mapping at (r, s, t).
        inline vecmath::Mat3f hexJacobian(const Vec3f verts[8], const float r, const float s, const float t)
        {
            const float dNdr[8] = {
                -(1 - s) * (1 - t),  (1 - s) * (1 - t),  (1 + s) * (1 - t), -(1 + s) * (1 - t),
                -(1 - s) * (1 + t),  (1 - s) * (1 + t),  (1 + s) * (1 + t), -(1 + s) * (1 + t),
            };
            const float dNds[8] = {
                -(1 - r) * (1 - t), -(1 + r) * (1 - t),  (1 + r) * (1 - t),  (1 - r) * (1 - t),
                -(1 - r) * (1 + t), -(1 + r) * (1 + t),  (1 + r) * (1 + t),  (1 - r) * (1 + t),
            };
            const float dNdt[8] = {
                -(1 - r) * (1 - s), -(1 + r) * (1 - s), -(1 + r) * (1 + s), -(1 - r) * (1 + s),
                 (1 - r) * (1 - s),  (1 + r) * (1 - s),  (1 + r) * (1 + s),  (1 - r) * (1 + s),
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

        /// The parametric coordinates (r, s, t) of a point in a hexahedron, by Newton iteration
        /// from its centre: in [-1, 1]^3 when the point is inside.
        inline void hexParametric(const Vec3f verts[8], const Vec3f& worldPos, float& r, float& s, float& t)
        {
            using namespace vecmath;
            r = s = t = 0.0f;
            constexpr int maxIter = 10;
            constexpr float tol = 1.0e-6f;
            for (int iter = 0; iter < maxIter; ++iter) {
                float w[8];
                hexWeights(r, s, t, w);
                Vec3f mapped{0.0f, 0.0f, 0.0f};
                for (int i = 0; i < 8; ++i) {
                    addWeighted(mapped, w[i], verts[i]);
                }
                const Vec3f residual = sub(mapped, worldPos);
                if (length(residual) < tol) {
                    break;
                }
                const Vec3f delta = solve3x3(hexJacobian(verts, r, s, t), residual);
                r -= delta[0];
                s -= delta[1];
                t -= delta[2];
            }
        }

        /// The barycentric coordinates of a point in a tetrahedron; false for a degenerate one.
        inline bool tetBarycentric(const Vec3f& v0, const Vec3f& v1, const Vec3f& v2, const Vec3f& v3,
            const Vec3f& worldPos, float b[4])
        {
            using namespace vecmath;
            const Vec3f e1 = sub(v1, v0);
            const Vec3f e2 = sub(v2, v0);
            const Vec3f e3 = sub(v3, v0);
            const Vec3f ep = sub(worldPos, v0);
            const float det = dot(e1, cross(e2, e3));
            if (std::abs(det) < 1.0e-12f) {
                return false;
            }
            const float invDet = 1.0f / det;
            b[1] = dot(ep, cross(e2, e3)) * invDet;
            b[2] = dot(e1, cross(ep, e3)) * invDet;
            b[3] = dot(e1, cross(e2, ep)) * invDet;
            b[0] = 1.0f - b[1] - b[2] - b[3];
            return true;
        }

        /// An unstructured grid of tetrahedra and hexahedra with a `Value` (float or Vec3f) at
        /// every vertex.
        ///
        /// Layout:
        ///   positions[i]     = world position of vertex i
        ///   values[i]        = field value at vertex i  (vertex-centered)
        ///   cells[c]         = { type, offset }
        ///   connectivity[offset .. offset + numVerts(type)] = vertex indices for cell c
        template <class Value>
        struct UnstructuredGrid3D
        {
            std::vector<Vec3f> positions;           ///< Vertex world positions
            std::vector<Value> values;              ///< Vertex-centered field values
            std::vector<CellDescriptor> cells;      ///< Cell descriptors
            std::vector<uint32_t> connectivity;     ///< Vertex indices per cell
            Domain3D domain{};                      ///< Cached bounding box
            /// Bumped when the geometry changes, so the locator is rebuilt on the next sample.
            uint64_t version = 0;

            [[nodiscard]] bool valid() const
            {
                return !positions.empty() && positions.size() == values.size() && !cells.empty() &&
                       !connectivity.empty();
            }

            [[nodiscard]] size_t vertexCount() const { return positions.size(); }
            [[nodiscard]] size_t cellCount() const { return cells.size(); }

            /// Recompute the bounding box from the vertex positions.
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

            /// Build the point-location structure now (sampling builds it when it is missing or
            /// the version changed).
            void buildLocator() const
            {
                const std::lock_guard lock(cache_.mutex);
                cache_.locator.build(*this);
                cache_.ready.store(version + 1, std::memory_order_release);
            }

            /// The field at a world position; zero outside every cell.
            [[nodiscard]] Value sampleTrilinear(const Vec3f& worldPos) const
            {
                if (!valid() || !domain.contains(worldPos)) {
                    return zeroValue<Value>();
                }
                // Built on first use (whatever the version, 0 included) and after a change, by
                // whichever thread samples first; the rest wait for it, then read it unlocked.
                const uint64_t wanted = version + 1;
                if (cache_.ready.load(std::memory_order_acquire) != wanted) {
                    const std::lock_guard lock(cache_.mutex);
                    if (cache_.ready.load(std::memory_order_relaxed) != wanted) {
                        cache_.locator.build(*this);
                        cache_.ready.store(wanted, std::memory_order_release);
                    }
                }
                const auto cellIdx = cache_.locator.findCell(*this, worldPos);
                return cellIdx ? interpolateInCell(*cellIdx, worldPos) : zeroValue<Value>();
            }

            /// Whether the cell contains the point (barycentric for a tetrahedron, parametric for
            /// a hexahedron, after its bounding box), with a small tolerance on the faces.
            [[nodiscard]] bool cellContains(const uint32_t cellIdx, const Vec3f& worldPos) const
            {
                const auto& cell = cells[cellIdx];
                if (cell.type == CellType::Tetrahedron) {
                    constexpr float eps = -1.0e-6f;
                    float b[4];
                    if (!tetBarycentric(positions[connectivity[cell.offset]], positions[connectivity[cell.offset + 1]],
                            positions[connectivity[cell.offset + 2]], positions[connectivity[cell.offset + 3]],
                            worldPos, b)) {
                        return false;
                    }
                    return b[0] >= eps && b[1] >= eps && b[2] >= eps && b[3] >= eps;
                }
                if (cell.type != CellType::Hexahedron) {
                    return false;
                }
                Vec3f verts[8];
                for (int i = 0; i < 8; ++i) {
                    verts[i] = positions[connectivity[cell.offset + i]];
                }
                constexpr float pad = 1.0e-6f;
                for (int a = 0; a < 3; ++a) {
                    float lo = verts[0][a], hi = verts[0][a];
                    for (int i = 1; i < 8; ++i) {
                        lo = std::min(lo, verts[i][a]);
                        hi = std::max(hi, verts[i][a]);
                    }
                    if (worldPos[a] < lo - pad || worldPos[a] > hi + pad) {
                        return false;
                    }
                }
                float r, s, t;
                hexParametric(verts, worldPos, r, s, t);
                constexpr float margin = 1.0f + 1.0e-4f;
                return r >= -margin && r <= margin && s >= -margin && s <= margin && t >= -margin && t <= margin;
            }

        private:
            [[nodiscard]] Value interpolateInCell(const uint32_t cellIdx, const Vec3f& worldPos) const
            {
                const auto& cell = cells[cellIdx];
                Value result = zeroValue<Value>();
                if (cell.type == CellType::Tetrahedron) {
                    const uint32_t* idx = &connectivity[cell.offset];
                    float b[4];
                    if (!tetBarycentric(positions[idx[0]], positions[idx[1]], positions[idx[2]], positions[idx[3]],
                            worldPos, b)) {
                        return result;   // degenerate tetrahedron
                    }
                    for (int i = 0; i < 4; ++i) {
                        addWeighted(result, b[i], values[idx[i]]);
                    }
                } else if (cell.type == CellType::Hexahedron) {
                    Vec3f verts[8];
                    for (int i = 0; i < 8; ++i) {
                        verts[i] = positions[connectivity[cell.offset + i]];
                    }
                    float r, s, t;
                    hexParametric(verts, worldPos, r, s, t);
                    float w[8];
                    hexWeights(std::clamp(r, -1.0f, 1.0f), std::clamp(s, -1.0f, 1.0f), std::clamp(t, -1.0f, 1.0f), w);
                    for (int i = 0; i < 8; ++i) {
                        addWeighted(result, w[i], values[connectivity[cell.offset + i]]);
                    }
                }
                return result;
            }

            /// A uniform grid of buckets over the domain, each listing the cells whose bounding
            /// box overlaps it.
            struct CellLocator
            {
                int res = 0;
                Domain3D gridDomain{};
                Vec3f cellSize{0.0f, 0.0f, 0.0f};
                std::vector<std::vector<uint32_t>> buckets;

                void build(const UnstructuredGrid3D& grid)
                {
                    buckets.clear();
                    res = 0;
                    if (grid.cells.empty() || grid.positions.empty()) {
                        return;
                    }
                    gridDomain = grid.domain;
                    constexpr float pad = 1.0e-5f;   // keeps points on the boundary inside
                    for (int a = 0; a < 3; ++a) {
                        gridDomain.min[a] -= pad;
                        gridDomain.max[a] += pad;
                    }
                    // About one cell per bucket: cbrt(cells), clamped to [4, 128] a side.
                    res = std::clamp(static_cast<int>(std::ceil(std::cbrt(static_cast<double>(grid.cells.size())))), 4, 128);
                    cellSize = {gridDomain.extentX() / static_cast<float>(res), gridDomain.extentY() / static_cast<float>(res),
                        gridDomain.extentZ() / static_cast<float>(res)};
                    buckets.assign(static_cast<size_t>(res) * res * res, {});

                    for (uint32_t c = 0; c < static_cast<uint32_t>(grid.cells.size()); ++c) {
                        const auto& cell = grid.cells[c];
                        const int numVerts = static_cast<int>(cell.type);
                        Vec3f lo = grid.positions[grid.connectivity[cell.offset]];
                        Vec3f hi = lo;
                        for (int v = 1; v < numVerts; ++v) {
                            const Vec3f& p = grid.positions[grid.connectivity[cell.offset + v]];
                            for (int a = 0; a < 3; ++a) {
                                lo[a] = std::min(lo[a], p[a]);
                                hi[a] = std::max(hi[a], p[a]);
                            }
                        }
                        const int iLo = index(lo[0], 0), jLo = index(lo[1], 1), kLo = index(lo[2], 2);
                        const int iHi = index(hi[0], 0), jHi = index(hi[1], 1), kHi = index(hi[2], 2);
                        for (int k = kLo; k <= kHi; ++k) {
                            for (int j = jLo; j <= jHi; ++j) {
                                for (int i = iLo; i <= iHi; ++i) {
                                    buckets[flat(i, j, k)].push_back(c);
                                }
                            }
                        }
                    }
                }

                /// The cell containing the point, or none.
                [[nodiscard]] std::optional<uint32_t> findCell(const UnstructuredGrid3D& grid, const Vec3f& worldPos) const
                {
                    if (buckets.empty()) {
                        return std::nullopt;
                    }
                    for (const uint32_t cellIdx : buckets[flat(index(worldPos[0], 0), index(worldPos[1], 1), index(worldPos[2], 2))]) {
                        if (grid.cellContains(cellIdx, worldPos)) {
                            return cellIdx;
                        }
                    }
                    return std::nullopt;
                }

            private:
                [[nodiscard]] int index(const float value, const int axis) const
                {
                    if (cellSize[axis] < 1.0e-20f) {
                        return 0;
                    }
                    return std::clamp(static_cast<int>((value - gridDomain.min[axis]) / cellSize[axis]), 0, res - 1);
                }

                [[nodiscard]] size_t flat(const int i, const int j, const int k) const
                {
                    return (static_cast<size_t>(k) * res + static_cast<size_t>(j)) * res + static_cast<size_t>(i);
                }
            };

            // The locator is a cache, built on demand from const sampling, safely from several
            // threads at once (parallel FTLE, tracers). A copy of the grid copies the locator;
            // the lock and the stamp are its own.
            struct LocatorCache
            {
                CellLocator locator;
                /// version + 1 of the geometry the locator was built for; 0 for none.
                std::atomic<uint64_t> ready{0};
                std::mutex mutex;

                LocatorCache() = default;
                LocatorCache(const LocatorCache& other) : locator(other.locator), ready(other.ready.load()) {}
                LocatorCache& operator=(const LocatorCache& other)
                {
                    if (this != &other) {
                        locator = other.locator;
                        ready.store(other.ready.load());
                    }
                    return *this;
                }
            };
            mutable LocatorCache cache_;
        };
    }

    /// Unstructured 3D vector field: a Vec3f at every vertex of tetrahedra and hexahedra.
    struct UnstructuredVectorField3D : public IVectorField3D, public detail_unstructured::UnstructuredGrid3D<Vec3f>
    {
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override { return sampleTrilinear(worldPos); }
    };

    /// Unstructured 3D scalar field: a float at every vertex of tetrahedra and hexahedra.
    struct UnstructuredScalarField3D : public IScalarField3D, public detail_unstructured::UnstructuredGrid3D<float>
    {
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] float sampleAt(const Vec3f& worldPos) const override { return sampleTrilinear(worldPos); }
    };
}
