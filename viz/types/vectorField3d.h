//
// 3D vector field on a structured grid with trilinear sampling.
// Inspired by Inviwo VolumeRAM + SpatialSampler architecture.
//

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "fieldInterface3d.h"
#include "vectorTypes.h"

namespace vis
{
    /// Structured 3D vector field storing Vec3f velocity values on a regular grid.
    /// Grid indices map to world coordinates via the domain bounding box.
    ///
    /// Coordinate spaces (simplified Inviwo model):
    ///   Index space:  integer voxel indices [0, dimX) x [0, dimY) x [0, dimZ)
    ///   Data space:   normalized [0, 1]^3
    ///   World space:  domain.min .. domain.max
    ///
    /// Storage is row-major: x varies fastest, then y, then z.
    ///   index(x, y, z) = z * (dimY * dimX) + y * dimX + x
    struct VectorField3D : public IVectorField3D
    {
        Vec3i dims{0, 0, 0};
        Domain3D domain{};
        std::vector<Vec3f> values{};
        /// What the vectors measure ("velocity") and the unit they are in ("m/s"); either may be
        /// empty. Carried, never interpreted (see Volume3D::quantity).
        std::string quantity;
        std::string unit;
        /// What the box's three axes are called and the unit of distance along each; any may be
        /// empty (see Volume3D::axisNames).
        std::array<std::string, 3> axisNames;
        std::array<std::string, 3> axisUnits;
        /// Identifies the contents for caches (traced lines, a GPU texture). touch() stamps a value
        /// no field in the process has had, so a cache keyed on it never mistakes one field for
        /// another; 0 means "never stamped". Call touch() after changing dims, domain or values.
        uint64_t version = 0;

        /// A version no vector field in the process has had yet.
        [[nodiscard]] static uint64_t nextVersion()
        {
            static std::atomic<uint64_t> counter{0};
            return counter.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        /// Marks the contents as changed.
        void touch() { version = nextVersion(); }

        // ── validation ──────────────────────────────────────────────────

        [[nodiscard]] bool valid() const
        {
            return dims[0] > 0 && dims[1] > 0 && dims[2] > 0 &&
                   values.size() == static_cast<size_t>(dims[0]) *
                                    static_cast<size_t>(dims[1]) *
                                    static_cast<size_t>(dims[2]);
        }

        [[nodiscard]] size_t size() const { return values.size(); }

        // ── resize / clear ──────────────────────────────────────────────

        void resize(const Vec3i newDims)
        {
            dims = newDims;
            const auto w = static_cast<size_t>(std::max(0, dims[0]));
            const auto h = static_cast<size_t>(std::max(0, dims[1]));
            const auto d = static_cast<size_t>(std::max(0, dims[2]));
            values.assign(w * h * d, Vec3f{0.0f, 0.0f, 0.0f});
            touch();
        }

        // ── bounds / indexing ───────────────────────────────────────────

        [[nodiscard]] bool inBounds(const int x, const int y, const int z) const
        {
            return x >= 0 && y >= 0 && z >= 0 &&
                   x < dims[0] && y < dims[1] && z < dims[2];
        }

        [[nodiscard]] size_t index(const int x, const int y, const int z) const
        {
            return static_cast<size_t>(z) * (static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[0])) +
                   static_cast<size_t>(y) * static_cast<size_t>(dims[0]) +
                   static_cast<size_t>(x);
        }

        [[nodiscard]] const Vec3f& at(const int x, const int y, const int z) const
        {
            return values[index(x, y, z)];
        }

        [[nodiscard]] Vec3f& at(const int x, const int y, const int z)
        {
            return values[index(x, y, z)];
        }

        // ── nearest-neighbor sampling ───────────────────────────────────

        [[nodiscard]] Vec3f sampleNearest(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return {0.0f, 0.0f, 0.0f};
            }

            const float u = toUnit(worldPos[0], domain.min[0], domain.extentX());
            const float v = toUnit(worldPos[1], domain.min[1], domain.extentY());
            const float w = toUnit(worldPos[2], domain.min[2], domain.extentZ());

            const int x = std::clamp(static_cast<int>(std::round(u * static_cast<float>(dims[0] - 1))),
                                     0, dims[0] - 1);
            const int y = std::clamp(static_cast<int>(std::round(v * static_cast<float>(dims[1] - 1))),
                                     0, dims[1] - 1);
            const int z = std::clamp(static_cast<int>(std::round(w * static_cast<float>(dims[2] - 1))),
                                     0, dims[2] - 1);
            return at(x, y, z);
        }

        // ── trilinear interpolation sampling ────────────────────────────
        // Mirrors Inviwo's interpolation.h trilinear pattern:
        //   bilinear on z=0 slab, bilinear on z=1 slab, linear along z.

        [[nodiscard]] Vec3f sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return {0.0f, 0.0f, 0.0f};
            }

            const float u = toUnit(worldPos[0], domain.min[0], domain.extentX());
            const float v = toUnit(worldPos[1], domain.min[1], domain.extentY());
            const float w = toUnit(worldPos[2], domain.min[2], domain.extentZ());

            const float fx = u * static_cast<float>(dims[0] - 1);
            const float fy = v * static_cast<float>(dims[1] - 1);
            const float fz = w * static_cast<float>(dims[2] - 1);

            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, dims[0] - 1);
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, dims[1] - 1);
            const int z0 = std::clamp(static_cast<int>(std::floor(fz)), 0, dims[2] - 1);
            const int x1 = std::clamp(x0 + 1, 0, dims[0] - 1);
            const int y1 = std::clamp(y0 + 1, 0, dims[1] - 1);
            const int z1 = std::clamp(z0 + 1, 0, dims[2] - 1);

            const float tx = fx - static_cast<float>(x0);
            const float ty = fy - static_cast<float>(y0);
            const float tz = fz - static_cast<float>(z0);

            // 8 corner samples
            const Vec3f& v000 = at(x0, y0, z0);
            const Vec3f& v100 = at(x1, y0, z0);
            const Vec3f& v010 = at(x0, y1, z0);
            const Vec3f& v110 = at(x1, y1, z0);
            const Vec3f& v001 = at(x0, y0, z1);
            const Vec3f& v101 = at(x1, y0, z1);
            const Vec3f& v011 = at(x0, y1, z1);
            const Vec3f& v111 = at(x1, y1, z1);

            // bilinear on z=0 slab
            const Vec3f a0 = lerpVec(v000, v100, tx);
            const Vec3f b0 = lerpVec(v010, v110, tx);
            const Vec3f c0 = lerpVec(a0, b0, ty);

            // bilinear on z=1 slab
            const Vec3f a1 = lerpVec(v001, v101, tx);
            const Vec3f b1 = lerpVec(v011, v111, tx);
            const Vec3f c1 = lerpVec(a1, b1, ty);

            // linear along z
            return lerpVec(c0, c1, tz);
        }

        // ── scalar field sampling ───────────────────────────────────────
        // Computes the velocity magnitude at a world position (trilinear).

        [[nodiscard]] float sampleMagnitude(const Vec3f& worldPos) const
        {
            const Vec3f v = sampleTrilinear(worldPos);
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }

        // ── derived field: vorticity (curl) ─────────────────────────────
        // Central-difference approximation of curl(V), inspired by Inviwo's
        // Lorenz system curl output.

        [[nodiscard]] Vec3f sampleCurl(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return {0.0f, 0.0f, 0.0f};
            }

            const float hx = domain.extentX() / static_cast<float>(std::max(1, dims[0] - 1));
            const float hy = domain.extentY() / static_cast<float>(std::max(1, dims[1] - 1));
            const float hz = domain.extentZ() / static_cast<float>(std::max(1, dims[2] - 1));

            const Vec3f vxp = sampleTrilinear({worldPos[0] + hx, worldPos[1], worldPos[2]});
            const Vec3f vxm = sampleTrilinear({worldPos[0] - hx, worldPos[1], worldPos[2]});
            const Vec3f vyp = sampleTrilinear({worldPos[0], worldPos[1] + hy, worldPos[2]});
            const Vec3f vym = sampleTrilinear({worldPos[0], worldPos[1] - hy, worldPos[2]});
            const Vec3f vzp = sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] + hz});
            const Vec3f vzm = sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] - hz});

            const float inv2hx = 1.0f / (2.0f * hx);
            const float inv2hy = 1.0f / (2.0f * hy);
            const float inv2hz = 1.0f / (2.0f * hz);

            // curl = (dVz/dy - dVy/dz, dVx/dz - dVz/dx, dVy/dx - dVx/dy)
            return {
                (vyp[2] - vym[2]) * inv2hy - (vzp[1] - vzm[1]) * inv2hz,
                (vzp[0] - vzm[0]) * inv2hz - (vxp[2] - vxm[2]) * inv2hx,
                (vxp[1] - vxm[1]) * inv2hx - (vyp[0] - vym[0]) * inv2hy,
            };
        }

        // ── derived field: divergence ───────────────────────────────────

        [[nodiscard]] float sampleDivergence(const Vec3f& worldPos) const
        {
            if (!valid()) {
                return 0.0f;
            }

            const float hx = domain.extentX() / static_cast<float>(std::max(1, dims[0] - 1));
            const float hy = domain.extentY() / static_cast<float>(std::max(1, dims[1] - 1));
            const float hz = domain.extentZ() / static_cast<float>(std::max(1, dims[2] - 1));

            const Vec3f vxp = sampleTrilinear({worldPos[0] + hx, worldPos[1], worldPos[2]});
            const Vec3f vxm = sampleTrilinear({worldPos[0] - hx, worldPos[1], worldPos[2]});
            const Vec3f vyp = sampleTrilinear({worldPos[0], worldPos[1] + hy, worldPos[2]});
            const Vec3f vym = sampleTrilinear({worldPos[0], worldPos[1] - hy, worldPos[2]});
            const Vec3f vzp = sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] + hz});
            const Vec3f vzm = sampleTrilinear({worldPos[0], worldPos[1], worldPos[2] - hz});

            return (vxp[0] - vxm[0]) / (2.0f * hx) +
                   (vyp[1] - vym[1]) / (2.0f * hy) +
                   (vzp[2] - vzm[2]) / (2.0f * hz);
        }

        // ── IVectorField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override
        {
            return sampleTrilinear(worldPos);
        }
        /// Every cell is the same box: its diagonal, inside the domain.
        [[nodiscard]] float cellLengthAt(const Vec3f& worldPos) const override
        {
            if (!valid() || !domain.contains(worldPos)) {
                return 0.0f;
            }
            const float hx = domain.extentX() / static_cast<float>(std::max(dims[0] - 1, 1));
            const float hy = domain.extentY() / static_cast<float>(std::max(dims[1] - 1, 1));
            const float hz = domain.extentZ() / static_cast<float>(std::max(dims[2] - 1, 1));
            return std::sqrt(hx * hx + hy * hy + hz * hz);
        }

    private:
        [[nodiscard]] static float toUnit(const float world, const float domainMin, const float extent)
        {
            const float span = std::max(extent, 1.0e-20f);
            return std::clamp((world - domainMin) / span, 0.0f, 1.0f);
        }

        [[nodiscard]] static float lerp(const float a, const float b, const float t)
        {
            return a + (b - a) * t;
        }

        [[nodiscard]] static Vec3f lerpVec(const Vec3f& a, const Vec3f& b, const float t)
        {
            return {lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)};
        }
    };

    /// Analytic 3D vector field that evaluates a function at any world position
    /// without storing a discrete grid. Useful for procedural fields (tornado,
    /// Lorenz, ABC flow) where on-demand evaluation avoids large memory
    /// allocations. Implements the same sampling interface as VectorField3D.
    ///
    /// Inspired by Inviwo's analytic field generators that compute velocities
    /// directly on the GPU/CPU without intermediate volume storage.
    struct AnalyticVectorField3D : public IVectorField3D
    {
        using SampleFn = Vec3f(*)(const Vec3f& pos, float time, const void* userData);

        Domain3D domain{};
        SampleFn sampleFn = nullptr;
        const void* userData = nullptr;
        float time = 0.0f;

        [[nodiscard]] bool valid() const { return sampleFn != nullptr; }

        [[nodiscard]] Vec3f sample(const Vec3f& worldPos) const
        {
            if (!sampleFn) {
                return {0.0f, 0.0f, 0.0f};
            }
            return sampleFn(worldPos, time, userData);
        }

        [[nodiscard]] float sampleMagnitude(const Vec3f& worldPos) const
        {
            const Vec3f v = sample(worldPos);
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }

        /// Discretize the analytic field onto a structured grid.
        [[nodiscard]] VectorField3D discretize(const Vec3i& dims) const
        {
            VectorField3D field;
            field.dims = dims;
            field.domain = domain;
            field.resize(dims);

            for (int z = 0; z < dims[2]; ++z) {
                const float w = (dims[2] > 1) ? static_cast<float>(z) / static_cast<float>(dims[2] - 1) : 0.5f;
                const float wz = domain.min[2] + w * domain.extentZ();

                for (int y = 0; y < dims[1]; ++y) {
                    const float v = (dims[1] > 1) ? static_cast<float>(y) / static_cast<float>(dims[1] - 1) : 0.5f;
                    const float wy = domain.min[1] + v * domain.extentY();

                    for (int x = 0; x < dims[0]; ++x) {
                        const float u = (dims[0] > 1) ? static_cast<float>(x) / static_cast<float>(dims[0] - 1) : 0.5f;
                        const float wx = domain.min[0] + u * domain.extentX();

                        field.at(x, y, z) = sample({wx, wy, wz});
                    }
                }
            }

            return field;
        }

        // ── IVectorField3D ──────────────────────────────────────────────
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override
        {
            return sample(worldPos);
        }
    };
}
