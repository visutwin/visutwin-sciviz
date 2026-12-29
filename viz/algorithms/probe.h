// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Probing a field: its value at a point, or along a line with the least, largest and mean of it.
// A point outside the box, on a missing sample or where the field is not a number has no value.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../types/vectorField3d.h"
#include "../types/vectorTypes.h"
#include "../volume.h"
#include "glyphGenerator3d.h"

namespace vis
{
    struct ProbeSample
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        float distance = 0.0f;              ///< Along the line, from its start.
        float value = 0.0f;                 ///< The scalar, or the vector's length; 0 where not valid.
        Vec3f vector{0.0f, 0.0f, 0.0f};     ///< Of a vector field; zero for a volume.
        bool valid = false;
    };

    struct ProbeProfile
    {
        std::vector<ProbeSample> samples;
        size_t validCount = 0;
        float min = 0.0f, max = 0.0f, mean = 0.0f;   ///< Over the valid samples; 0 with none.
        float length = 0.0f;
    };

    namespace detail_probe
    {
        /// Each axis as a fraction of the box; false outside it (a little past the faces is on them).
        inline bool inside(const Domain3D& d, const Vec3f& p, Vec3f& unit)
        {
            for (size_t a = 0; a < 3; ++a) {
                const float extent = d.max[a] - d.min[a];
                if (!std::isfinite(p[a]) || !(extent > 0.0f)) {
                    return false;
                }
                const float u = (p[a] - d.min[a]) / extent;
                if (u < -1.0e-5f || u > 1.0f + 1.0e-5f) {
                    return false;
                }
                unit[a] = std::clamp(u, 0.0f, 1.0f);
            }
            return true;
        }
    }

    [[nodiscard]] inline ProbeSample probeAt(const Volume3D& volume, const Vec3f& position)
    {
        ProbeSample s;
        s.position = position;
        Vec3f unit;
        if (!volume.valid() || !detail_probe::inside(volume.domain, position, unit)) {
            return s;
        }
        // The nearest sample decides: one that is missing has no value to give around it.
        const auto nearest = [&](const size_t a) {
            return static_cast<int>(std::lround(unit[a] * static_cast<float>(volume.dims[a] - 1)));
        };
        if (volume.isMissing(volume.index(nearest(0), nearest(1), nearest(2)))) {
            return s;
        }
        const float value = volume.sampleTrilinear(position);
        if (std::isfinite(value)) {
            s.value = value;
            s.valid = true;
        }
        return s;
    }

    [[nodiscard]] inline ProbeSample probeAt(const VectorField3D& field, const Vec3f& position)
    {
        ProbeSample s;
        s.position = position;
        Vec3f unit;
        if (!field.valid() || !detail_probe::inside(field.domain, position, unit)) {
            return s;
        }
        const Vec3f v = field.sampleTrilinear(position);
        const float length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        if (std::isfinite(length)) {
            s.vector = v;
            s.value = length;
            s.valid = true;
        }
        return s;
    }

    /// The least, largest and mean of the samples.
    inline void summarize(ProbeProfile& profile)
    {
        profile.validCount = 0;
        profile.min = profile.max = profile.mean = 0.0f;
        double sum = 0.0;
        for (const ProbeSample& s : profile.samples) {
            if (!s.valid) continue;
            profile.min = profile.validCount == 0 ? s.value : std::min(profile.min, s.value);
            profile.max = profile.validCount == 0 ? s.value : std::max(profile.max, s.value);
            sum += s.value;
            ++profile.validCount;
        }
        if (profile.validCount > 0) {
            profile.mean = static_cast<float>(sum / static_cast<double>(profile.validCount));
        }
    }

    /// `count` places evenly from `from` to `to`, both ends included, with no values yet; of 1, `from`.
    [[nodiscard]] inline ProbeProfile probePlaces(const Vec3f& from, const Vec3f& to, const int count)
    {
        ProbeProfile profile;
        if (count <= 1) {
            profile.samples.resize(1);
            profile.samples[0].position = from;
            return profile;
        }
        const Vec3f along{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
        const float length = std::sqrt(along[0] * along[0] + along[1] * along[1] + along[2] * along[2]);
        profile.length = std::isfinite(length) ? length : 0.0f;
        profile.samples.resize(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(count - 1);
            ProbeSample& s = profile.samples[static_cast<size_t>(i)];
            s.position = {from[0] + along[0] * t, from[1] + along[1] * t, from[2] + along[2] * t};
            s.distance = profile.length * t;
        }
        return profile;
    }

    /// `count` samples evenly from `from` to `to`, both ends included (at least 2).
    template <class Field>
    [[nodiscard]] ProbeProfile probeLine(const Field& field, const Vec3f& from, const Vec3f& to, const int count)
    {
        ProbeProfile profile = probePlaces(from, to, std::max(count, 2));
        for (ProbeSample& s : profile.samples) {
            const float distance = s.distance;
            s = probeAt(field, s.position);
            s.distance = distance;
        }
        summarize(profile);
        return profile;
    }

    /// `alpha` of the way from one volume's samples to another's at the same places: a value where both have one.
    inline void blendProfile(ProbeProfile& profile, const ProbeProfile& next, const float alpha)
    {
        for (size_t i = 0; i < profile.samples.size(); ++i) {
            ProbeSample& s = profile.samples[i];
            s.valid = s.valid && i < next.samples.size() && next.samples[i].valid;
            s.value = s.valid ? s.value + (next.samples[i].value - s.value) * alpha : 0.0f;
        }
        summarize(profile);
    }

    /// What marks a probe: a ball at `from`, and for a line a rod to another ball at `to`.
    [[nodiscard]] inline GlyphTemplate probeMarker(const Vec3f& from, const Vec3f& to, const bool line, const float radius)
    {
        GlyphTemplate marker;
        const GlyphTemplate ball = sphereGlyphTemplate(2);
        const auto addBall = [&](const Vec3f& centre) {
            const auto base = static_cast<uint32_t>(marker.positions.size());
            for (size_t i = 0; i < ball.positions.size(); ++i) {
                const Vec3f& p = ball.positions[i];
                marker.positions.push_back({centre[0] + p[0] * radius, centre[1] + p[1] * radius, centre[2] + p[2] * radius});
                marker.normals.push_back(ball.normals[i]);
            }
            for (const uint32_t index : ball.indices) {
                marker.indices.push_back(base + index);
            }
        };
        addBall(from);
        if (!line) {
            return marker;
        }
        addBall(to);

        Vec3f axis{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
        const float length = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
        if (!(length > 1.0e-12f)) {
            return marker;
        }
        for (float& c : axis) c /= length;
        // Two directions across the rod.
        const Vec3f helper = std::abs(axis[0]) < 0.9f ? Vec3f{1.0f, 0.0f, 0.0f} : Vec3f{0.0f, 1.0f, 0.0f};
        Vec3f u{axis[1] * helper[2] - axis[2] * helper[1], axis[2] * helper[0] - axis[0] * helper[2], axis[0] * helper[1] - axis[1] * helper[0]};
        const float uLength = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        for (float& c : u) c /= uLength;
        const Vec3f v{axis[1] * u[2] - axis[2] * u[1], axis[2] * u[0] - axis[0] * u[2], axis[0] * u[1] - axis[1] * u[0]};

        constexpr int kSegments = 12;
        const float rod = 0.4f * radius;
        const auto base = static_cast<uint32_t>(marker.positions.size());
        for (int i = 0; i < kSegments; ++i) {
            const float angle = 6.28318530718f * static_cast<float>(i) / kSegments;
            const float c = std::cos(angle), s = std::sin(angle);
            const Vec3f normal{u[0] * c + v[0] * s, u[1] * c + v[1] * s, u[2] * c + v[2] * s};
            marker.positions.push_back({from[0] + normal[0] * rod, from[1] + normal[1] * rod, from[2] + normal[2] * rod});
            marker.positions.push_back({to[0] + normal[0] * rod, to[1] + normal[1] * rod, to[2] + normal[2] * rod});
            marker.normals.push_back(normal);
            marker.normals.push_back(normal);
        }
        for (uint32_t i = 0; i < kSegments; ++i) {
            const uint32_t a = base + 2 * i, b = base + 2 * ((i + 1) % kSegments);
            marker.indices.insert(marker.indices.end(), {a, b, a + 1, b, b + 1, a + 1});
        }
        return marker;
    }
}
