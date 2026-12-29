// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 24.08.2025.
//

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dataFlow.h"
#include "types/fieldInterface3d.h"
#include "types/vectorTypes.h"

namespace vis
{
    struct VolumeDetail;

    /// Float scalar volume on a structured 3D grid (inspired by Inviwo VolumeRAMPrecision<float>).
    struct Volume3D : public IScalarField3D
    {
        Vec3i dims{128, 128, 128};
        Vec3f spacing{1.0f, 1.0f, 1.0f};
        Domain3D domain{{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        std::vector<float> data;
        /// 1 per missing sample; empty when all are present. Sampling and isosurfaces skip them.
        std::vector<uint8_t> missing;
        /// Display metadata only; changing it needs no touch().
        std::string quantity;
        std::string unit;
        /// Axis names and distance units, used by volumeAxes titles.
        std::array<std::string, 3> axisNames;
        std::array<std::string, 3> axisUnits;
        /// Process-unique cache key for the contents; 0 means "never stamped".
        /// Call touch() after changing dims, domain or data (resize() does it).
        uint64_t version = 0;
        /// Set when this is the overview of a volume too large for memory (volumeDetail.h), which
        /// VolumeRender, Slice and Isosurface then draw in this one's box. touch() lets go of it, place() does not.
        std::shared_ptr<const VolumeDetail> detail;

        // Exported even under hidden inline visibility: one counter per process, not per DSO.
#if defined(__GNUC__)
        [[gnu::visibility("default")]]
#endif
        [[nodiscard]] static uint64_t nextVersion()
        {
            static std::atomic<uint64_t> counter{0};
            return counter.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        /// Marks the contents as changed.
        void touch()
        {
            version = nextVersion();
            detail.reset();
        }

        /// Moves the samples to another box.
        void place(const Domain3D& box)
        {
            domain = box;
            for (size_t a = 0; a < 3; ++a) spacing[a] = (box.max[a] - box.min[a]) / static_cast<float>(std::max(dims[a] - 1, 1));
            version = nextVersion();
        }

        [[nodiscard]] bool valid() const
        {
            return dims[0] > 0 && dims[1] > 0 && dims[2] > 0 &&
                   data.size() == static_cast<size_t>(dims[0]) *
                                  static_cast<size_t>(dims[1]) *
                                  static_cast<size_t>(dims[2]);
        }

        [[nodiscard]] size_t index(const int x, const int y, const int z) const
        {
            return static_cast<size_t>(z) * (static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[0])) +
                   static_cast<size_t>(y) * static_cast<size_t>(dims[0]) +
                   static_cast<size_t>(x);
        }

        [[nodiscard]] float at(const int x, const int y, const int z) const
        {
            return data[index(x, y, z)];
        }

        [[nodiscard]] float& at(const int x, const int y, const int z)
        {
            return data[index(x, y, z)];
        }

        void resize(const Vec3i newDims)
        {
            dims = newDims;
            const auto w = static_cast<size_t>(std::max(0, dims[0]));
            const auto h = static_cast<size_t>(std::max(0, dims[1]));
            const auto d = static_cast<size_t>(std::max(0, dims[2]));
            data.assign(w * h * d, 0.0f);
            missing.clear();
            touch();
        }

        [[nodiscard]] bool hasMissing() const { return !missing.empty(); }
        [[nodiscard]] bool isMissing(const size_t i) const { return !missing.empty() && missing[i] != 0; }

        /// Marks samples for which isMissing(value) holds; returns the count. Data is left as is.
        template <class Predicate>
        size_t markMissing(Predicate&& isMissingValue)
        {
            missing.assign(data.size(), 0);
            size_t count = 0;
            for (size_t i = 0; i < data.size(); ++i) {
                if (isMissingValue(data[i])) {
                    missing[i] = 1;
                    ++count;
                }
            }
            if (count == 0) {
                missing.clear();
            }
            touch();
            return count;
        }

        /// Marks the samples equal to `sentinel`, and the non-finite ones.
        size_t markMissing(const float sentinel)
        {
            return markMissing([sentinel](const float v) { return v == sentinel || !std::isfinite(v); });
        }

        /// The smallest and largest present value; {0, 0} when there is none.
        [[nodiscard]] std::pair<float, float> valueRange() const
        {
            return hasMissing()
                ? rangeOf(data, [gaps = missing.data()](const size_t i) { return gaps[i] == 0; })
                : rangeOf(data, [](size_t) { return true; });
        }

        /// Trilinear interpolation at a world position.
        [[nodiscard]] float sampleTrilinear(const Vec3f& worldPos) const
        {
            // A NaN coordinate survives the clamp below, and casting it is UB.
            if (!valid() || std::isnan(worldPos[0]) || std::isnan(worldPos[1]) || std::isnan(worldPos[2])) {
                return 0.0f;
            }

            auto toUnit = [](const float world, const float domainMin, const float extent) {
                const float span = std::max(extent, 1.0e-20f);
                return std::clamp((world - domainMin) / span, 0.0f, 1.0f);
            };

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

            if (hasMissing()) {
                // Renormalise over present corners; 0 when none is present.
                float sum = 0.0f, weightSum = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    const int x = c & 1 ? x1 : x0, y = c & 2 ? y1 : y0, z = c & 4 ? z1 : z0;
                    const size_t i = index(x, y, z);
                    if (missing[i]) {
                        continue;
                    }
                    const float w = (c & 1 ? tx : 1 - tx) * (c & 2 ? ty : 1 - ty) * (c & 4 ? tz : 1 - tz);
                    sum += w * data[i];
                    weightSum += w;
                }
                return weightSum > 1.0e-12f ? sum / weightSum : 0.0f;
            }

            auto lerp = [](const float a, const float b, const float t) { return a + (b - a) * t; };

            const float a0 = lerp(at(x0, y0, z0), at(x1, y0, z0), tx);
            const float b0 = lerp(at(x0, y1, z0), at(x1, y1, z0), tx);
            const float c0 = lerp(a0, b0, ty);

            const float a1 = lerp(at(x0, y0, z1), at(x1, y0, z1), tx);
            const float b1 = lerp(at(x0, y1, z1), at(x1, y1, z1), tx);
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
        /// The range of the finite values for whose index present(i) holds; {0, 0} when there is none.
        /// Compared as integers in the floats' order, and in two loops a block: compilers vectorize
        /// that, but neither a float minimum nor the two loops in one.
        template <class Present>
        [[nodiscard]] static std::pair<float, float> rangeOf(const std::vector<float>& values, const Present present)
        {
            constexpr size_t kBlock = 256;
            constexpr int32_t kInfinity = 0x7f800000, kMagnitude = 0x7fffffff;
            constexpr int32_t kMost = std::numeric_limits<int32_t>::max(), kLeast = std::numeric_limits<int32_t>::min();
            const auto flip = [](const int32_t bits) { return bits ^ ((bits >> 31) & kMagnitude); };   // its own inverse
            int32_t lo = kMost, hi = kLeast;
            std::array<int32_t, kBlock> low, high;
            const float* const v = values.data();
            for (size_t begin = 0; begin < values.size(); begin += kBlock) {
                const size_t count = std::min(kBlock, values.size() - begin);
                for (size_t k = 0; k < count; ++k) {
                    const auto bits = std::bit_cast<int32_t>(v[begin + k]);
                    const bool finite = (bits & kMagnitude) < kInfinity;
                    const bool counts = present(begin + k) ? finite : false;
                    low[k] = counts ? flip(bits) : kMost;
                    high[k] = counts ? flip(bits) : kLeast;
                }
                for (size_t k = 0; k < count; ++k) {
                    lo = std::min(lo, low[k]);
                    hi = std::max(hi, high[k]);
                }
            }
            return lo <= hi ? std::pair{std::bit_cast<float>(flip(lo)), std::bit_cast<float>(flip(hi))} : std::pair{0.0f, 0.0f};
        }
    };

    class StructuredGridSource final : public DataflowNode
    {
    public:
        std::span<const PortDesc> inputPorts() const override { return {}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext&) override
        {
            if (outIdx != 0) {
                return {};
            }

            auto vol = std::make_shared<Volume3D>();
            vol->dims = dims_;
            vol->spacing = spacing_;

            const auto x = static_cast<size_t>(dims_[0]);
            const auto y = static_cast<size_t>(dims_[1]);
            const auto z = static_cast<size_t>(dims_[2]);
            vol->data.resize(x * y * z, 0.0f);
            vol->touch();
            return AnyData::make(vol);
        }

        void setDims(const Vec3i& dims)
        {
            dims_ = dims;
            ++pv_;
        }

        void setSpacing(const Vec3f& spacing)
        {
            spacing_ = spacing;
            ++pv_;
        }

    private:
        PortDesc out_[1]{{"field", type_id<Volume3D>()}};
        Vec3i dims_{128, 128, 128};
        Vec3f spacing_{1.0f, 1.0f, 1.0f};
        uint64_t pv_ = 1;
    };
}  // namespace vis
