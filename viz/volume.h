//
// Created by Arnis Lektauers on 24.08.2025.
//

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "dataFlow.h"
#include "types/fieldInterface3d.h"
#include "types/vectorTypes.h"

namespace vis
{
    /// Scalar volume on a structured 3D grid.
    /// Stores a single float per voxel with optional spacing and domain.
    /// Inspired by Inviwo VolumeRAMPrecision<float>.
    struct Volume3D : public IScalarField3D
    {
        Vec3i dims{128, 128, 128};
        Vec3f spacing{1.0f, 1.0f, 1.0f};
        Domain3D domain{{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        std::vector<float> data;
        /// Samples that hold no value (land in an atmosphere model, outside a scan): 1 where
        /// missing, one entry per sample; empty when every sample is present. Sampling leaves
        /// them out, and the isosurface extractors skip the cells that touch them, so a surface
        /// ends at a gap instead of bending toward a made-up value. See markMissing().
        std::vector<uint8_t> missing;
        /// What the samples measure ("temperature") and the unit they are in ("K"); either may be
        /// empty. Carried, never interpreted: readers fill them where a file says, a legend or an
        /// axis shows them. Changing them alone needs no touch(), the samples being as they were.
        std::string quantity;
        std::string unit;
        /// What the box's three axes are called ("x", "depth") and the unit of distance along each
        /// ("Angstrom", "km"); any may be empty. Carried like quantity and unit: a reader fills
        /// them where a file says, the volume's axes (volumeAxes) title themselves with them.
        std::array<std::string, 3> axisNames;
        std::array<std::string, 3> axisUnits;
        /// Identifies the contents for caches (a GPU texture, an extracted surface): no two
        /// volumes of the process are ever given the same value, so a cache keyed on it cannot
        /// mistake one volume for another. 0 means "never stamped" and matches nothing. Call
        /// touch() after changing dims, domain or data; resize() does it.
        uint64_t version = 0;

        /// A version no volume in the process has had yet.
        [[nodiscard]] static uint64_t nextVersion()
        {
            static std::atomic<uint64_t> counter{0};
            return counter.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        /// Marks the contents as changed.
        void touch() { version = nextVersion(); }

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

        // ── Missing values ───────────────────────────────────────────────

        [[nodiscard]] bool hasMissing() const { return !missing.empty(); }
        [[nodiscard]] bool isMissing(const size_t i) const { return !missing.empty() && missing[i] != 0; }

        /// Marks every sample `isMissing(value)` says holds nothing (a sentinel, a NaN), and
        /// returns how many. Their data is left as it is; the mask is dropped when none is.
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
            float lo = std::numeric_limits<float>::infinity();
            float hi = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < data.size(); ++i) {
                if (!isMissing(i) && std::isfinite(data[i])) {
                    lo = std::min(lo, data[i]);
                    hi = std::max(hi, data[i]);
                }
            }
            return lo <= hi ? std::pair{lo, hi} : std::pair{0.0f, 0.0f};
        }

        /// Trilinear interpolation at a world position.
        [[nodiscard]] float sampleTrilinear(const Vec3f& worldPos) const
        {
            if (!valid()) {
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
                // The present corners only, their trilinear weights renormalised: a sample next
                // to a gap takes its neighbours' values, and one with no present corner is 0.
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
    };

    class StructuredGridSource final : public DataflowNode
    {
    public:
        std::span<const PortDesc> inputPorts() const override { return {in_, 0}; }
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
        PortDesc in_[0]{};
        PortDesc out_[1]{{"field", type_id<Volume3D>()}};
        Vec3i dims_{128, 128, 128};
        Vec3f spacing_{1.0f, 1.0f, 1.0f};
        uint64_t pv_ = 1;
    };
}  // namespace vis
