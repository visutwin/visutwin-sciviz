// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// 3D vector field on a structured grid with trilinear sampling, plus an analytic (procedural) field.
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
    /// Vec3f samples on a regular grid over `domain`, x fastest then y then z; sampled trilinearly
    /// in world space.
    struct VectorField3D : public IVectorField3D
    {
        Vec3i dims{0, 0, 0};
        Domain3D domain{};
        std::vector<Vec3f> values{};
        /// E.g. "velocity", "m/s"; either may be empty. Carried, never interpreted.
        std::string quantity;
        std::string unit;
        /// Axis names and distance units; any may be empty (see Volume3D::axisNames).
        std::array<std::string, 3> axisNames;
        std::array<std::string, 3> axisUnits;
        /// Cache key for derived data: touch() stamps a process-unique value (0 = never stamped).
        /// Call touch() after changing dims, domain or values.
        uint64_t version = 0;

        // Exported even under hidden inline visibility: one counter per process, not per DSO.
#if defined(__GNUC__)
        [[gnu::visibility("default")]]
#endif
        [[nodiscard]] static uint64_t nextVersion()
        {
            static std::atomic<uint64_t> counter{0};
            return counter.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        void touch() { version = nextVersion(); }

        [[nodiscard]] bool valid() const
        {
            return dims[0] > 0 && dims[1] > 0 && dims[2] > 0 &&
                   values.size() == static_cast<size_t>(dims[0]) *
                                    static_cast<size_t>(dims[1]) *
                                    static_cast<size_t>(dims[2]);
        }

        [[nodiscard]] size_t size() const { return values.size(); }

        void resize(const Vec3i newDims)
        {
            dims = newDims;
            const auto w = static_cast<size_t>(std::max(0, dims[0]));
            const auto h = static_cast<size_t>(std::max(0, dims[1]));
            const auto d = static_cast<size_t>(std::max(0, dims[2]));
            values.assign(w * h * d, Vec3f{0.0f, 0.0f, 0.0f});
            touch();
        }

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

        [[nodiscard]] Vec3f sampleNearest(const Vec3f& worldPos) const
        {
            if (!valid() || isNan(worldPos)) {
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

        // Bilinear on each z slab, then linear along z (as Inviwo's interpolation.h).
        [[nodiscard]] Vec3f sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid() || isNan(worldPos)) {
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

            const Vec3f& v000 = at(x0, y0, z0);
            const Vec3f& v100 = at(x1, y0, z0);
            const Vec3f& v010 = at(x0, y1, z0);
            const Vec3f& v110 = at(x1, y1, z0);
            const Vec3f& v001 = at(x0, y0, z1);
            const Vec3f& v101 = at(x1, y0, z1);
            const Vec3f& v011 = at(x0, y1, z1);
            const Vec3f& v111 = at(x1, y1, z1);

            const Vec3f a0 = lerpVec(v000, v100, tx);
            const Vec3f b0 = lerpVec(v010, v110, tx);
            const Vec3f c0 = lerpVec(a0, b0, ty);

            const Vec3f a1 = lerpVec(v001, v101, tx);
            const Vec3f b1 = lerpVec(v011, v111, tx);
            const Vec3f c1 = lerpVec(a1, b1, ty);

            return lerpVec(c0, c1, tz);
        }

        [[nodiscard]] float sampleMagnitude(const Vec3f& worldPos) const
        {
            const Vec3f v = sampleTrilinear(worldPos);
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }

        // Central-difference curl.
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

        // IVectorField3D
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
        // A NaN coordinate survives toUnit's clamp, and casting it to int is UB.
        [[nodiscard]] static bool isNan(const Vec3f& p)
        {
            return std::isnan(p[0]) || std::isnan(p[1]) || std::isnan(p[2]);
        }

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

    /// Vector field evaluated from a function at any world position, with no stored grid
    /// (procedural fields: tornado, Lorenz, ABC flow).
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

        // IVectorField3D
        [[nodiscard]] bool isValid() const override { return valid(); }
        [[nodiscard]] const Domain3D& bounds() const override { return domain; }
        [[nodiscard]] Vec3f sampleAt(const Vec3f& worldPos) const override
        {
            return sample(worldPos);
        }
    };
}
