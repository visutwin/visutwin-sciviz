// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Per-point scalars over traced polylines, and their mapping to [0, 1] for colour/width ramps.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "fieldInterface3d.h"
#include "lineSet3d.h"

// The channels returned live in the set, not in the temporaries passed beside it; GCC 14's
// -Wdangling-reference cannot tell.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14
#define VIS_NO_DANGLING [[gnu::no_dangling]]
#else
#define VIS_NO_DANGLING
#endif

namespace vis
{
    /// Picks the scalar at one point of a polyline; gets the whole line so a selector can
    /// use neighbouring points.
    using LineScalarFn = std::function<float(const Polyline3D& line, size_t index)>;

    namespace lineScalars
    {
        inline LineScalarFn speed()
        {
            return [](const Polyline3D& line, const size_t index) {
                return line.vertices[index].speed;
            };
        }

    /// Angular rotation rate about `axis` through `origin`: tangential speed / distance from axis.
        inline LineScalarFn angularRate(const Vec3f& origin = {0.0f, 0.0f, 0.0f},
                                        const Vec3f& axis = {0.0f, 1.0f, 0.0f})
        {
            return [origin, axis](const Polyline3D& line, const size_t index) {
                const auto& vertex = line.vertices[index];

                const float dx = vertex.position[0] - origin[0];
                const float dy = vertex.position[1] - origin[1];
                const float dz = vertex.position[2] - origin[2];
                const float along = dx * axis[0] + dy * axis[1] + dz * axis[2];
                const float rx = dx - along * axis[0];
                const float ry = dy - along * axis[1];
                const float rz = dz - along * axis[2];
                const float radius = std::sqrt(rx * rx + ry * ry + rz * rz);
                if (radius < 1.0e-6f) {
                    return 0.0f;
                }

                const float ax = axis[1] * rz - axis[2] * ry;
                const float ay = axis[2] * rx - axis[0] * rz;
                const float az = axis[0] * ry - axis[1] * rx;
                const float tangential =
                    (vertex.velocity[0] * ax + vertex.velocity[1] * ay + vertex.velocity[2] * az) / radius;

                return std::abs(tangential) / radius;
            };
        }

    /// Distance from the plane through `origin` perpendicular to `axis`.
        inline LineScalarFn axialDistance(const Vec3f& origin = {0.0f, 0.0f, 0.0f},
                                          const Vec3f& axis = {0.0f, 1.0f, 0.0f})
        {
            return [origin, axis](const Polyline3D& line, const size_t index) {
                const auto& p = line.vertices[index].position;
                return std::abs((p[0] - origin[0]) * axis[0]
                              + (p[1] - origin[1]) * axis[1]
                              + (p[2] - origin[2]) * axis[2]);
            };
        }

        /// Signed, unwrapped angle (radians) turned about `axis` since the line's start.
        /// Prefix sums are cached per line, so a front-to-back sweep is linear. Assumes no
        /// single step turns more than half a revolution.
        inline LineScalarFn windingAngle(const Vec3f& origin = {0.0f, 0.0f, 0.0f},
                                         const Vec3f& axis = {0.0f, 1.0f, 0.0f})
        {
            struct Cache
            {
                const Polyline3D* line = nullptr;
                std::vector<float> turned;
            };
            auto cache = std::make_shared<Cache>();

            // Sense is fixed: angle = atan2(e2, e1) with e2 = e1 x axis; for +y that is atan2(z, x).
            // Consumers (e.g. a shader rotating by it) must turn the same way.
            Vec3f n = axis;
            const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            n = len > 1.0e-12f ? Vec3f{n[0] / len, n[1] / len, n[2] / len} : Vec3f{0.0f, 1.0f, 0.0f};

            // Seed from the axis the normal leans on least, so the frame never degenerates.
            const Vec3f pick = std::abs(n[0]) < 0.9f ? Vec3f{1.0f, 0.0f, 0.0f} : Vec3f{0.0f, 0.0f, 1.0f};
            const float along = pick[0] * n[0] + pick[1] * n[1] + pick[2] * n[2];
            Vec3f e1{pick[0] - along * n[0], pick[1] - along * n[1], pick[2] - along * n[2]};
            const float e1len = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
            e1 = {e1[0] / e1len, e1[1] / e1len, e1[2] / e1len};
            const Vec3f e2{e1[1] * n[2] - e1[2] * n[1],
                           e1[2] * n[0] - e1[0] * n[2],
                           e1[0] * n[1] - e1[1] * n[0]};

            return [cache, origin, e1, e2](const Polyline3D& line, const size_t index) {
                if (cache->line != &line) {
                    constexpr float pi = 3.14159265358979f;
                    cache->turned.assign(line.size(), 0.0f);

                    float accumulated = 0.0f;
                    float previous = 0.0f;
                    for (size_t i = 0; i < line.size(); ++i) {
                        const auto& p = line.vertices[i].position;
                        const float dx = p[0] - origin[0];
                        const float dy = p[1] - origin[1];
                        const float dz = p[2] - origin[2];
                        const float angle = std::atan2(dx * e2[0] + dy * e2[1] + dz * e2[2],
                                                       dx * e1[0] + dy * e1[1] + dz * e1[2]);
                        if (i > 0) {
                            float step = angle - previous;
                            while (step >  pi) step -= 2.0f * pi;
                            while (step < -pi) step += 2.0f * pi;
                            accumulated += step;
                        }
                        previous = angle;
                        cache->turned[i] = accumulated;
                    }
                    cache->line = &line;
                }
                return index < cache->turned.size() ? cache->turned[index] : 0.0f;
            };
        }

        /// 0 at the first point to 1 at the last.
        inline LineScalarFn arcFraction()
        {
            return [](const Polyline3D& line, const size_t index) {
                return line.size() < 2
                    ? 0.0f
                    : static_cast<float>(index) / static_cast<float>(line.size() - 1);
            };
        }
    }

    /// How a raw scalar becomes the [0, 1] a ramp is indexed by.
    struct ScalarMapping
    {
        float low = 0.0f;
        float span = 1.0f;
        bool logarithmic = false;
        float floorValue = 1.0e-12f;

        [[nodiscard]] float transform(const float value) const
        {
            return logarithmic ? std::log10(std::max(value, floorValue)) : value;
        }

        [[nodiscard]] float normalize(const float value) const
        {
            return std::clamp((transform(value) - low) / span, 0.0f, 1.0f);
        }
    };

    struct ScalarRangeParams
    {
        /// Explicit range; leave equal to take it from the data (set it to share a legend).
        float scalarMin = 0.0f;
        float scalarMax = 0.0f;

        /// Ramp over log10 of the scalar, for quantities spanning many decades.
        bool logScalar = false;

        /// Fraction trimmed from each end when the range comes from the data, so a few
        /// outliers don't squash everything else into one colour. Zero uses true min/max.
        float clipFraction = 0.02f;
    };

    /// Resolves the range a set of lines spans under one scalar, sampling every `stride`th point.
    inline ScalarMapping resolveScalarMapping(const LineSet3D& set,
                                              const LineScalarFn& scalar,
                                              const ScalarRangeParams& range,
                                              const int stride = 1)
    {
        ScalarMapping mapping;
        mapping.logarithmic = range.logScalar;

        const auto step = static_cast<size_t>(std::max(stride, 1));
        float low = range.scalarMin;
        float high = range.scalarMax;

        if (high <= low) {
            std::vector<float> samples;
            samples.reserve(set.totalVertexCount() / step + 1);
            for (const auto& polyline : set.lines) {
                for (size_t i = 0; i < polyline.size(); i += step) {
                    samples.push_back(scalar(polyline, i));
                }
            }
            if (samples.empty()) {
                return mapping;
            }

            const float clip = std::clamp(range.clipFraction, 0.0f, 0.49f);
            const size_t last = samples.size() - 1;
            const auto lowIndex = static_cast<size_t>(static_cast<float>(last) * clip);
            const auto highIndex = static_cast<size_t>(static_cast<float>(last) * (1.0f - clip));

            std::nth_element(samples.begin(), samples.begin() + lowIndex, samples.end());
            low = samples[lowIndex];
            std::nth_element(samples.begin() + lowIndex, samples.begin() + highIndex, samples.end());
            high = samples[highIndex];
        }

        // The floor only guards log(0) (rates are zero on the axis); the clip sets the ramp width.
        if (mapping.logarithmic) {
            mapping.floorValue = std::max(high, 1.0e-30f) * 1.0e-6f;
            low = std::max(low, mapping.floorValue);
        }

        mapping.low = mapping.transform(low);
        mapping.span = std::max(mapping.transform(std::max(high, low)) - mapping.low, 1.0e-6f);
        return mapping;
    }

    /// Evaluates `scalar` at every vertex and stores it as channel `name`, replacing any existing one.
    VIS_NO_DANGLING inline const LineChannel& computeChannel(LineSet3D& set, std::string name, const LineScalarFn& scalar,
                                             std::string unit = {})
    {
        LineChannel channel;
        channel.name = name;
        channel.unit = std::move(unit);
        channel.values.reserve(set.totalVertexCount());
        for (const auto& line : set.lines) {
            for (size_t i = 0; i < line.vertices.size(); ++i) {
                channel.values.push_back(scalar(line, i));
            }
        }
        set.setChannel(std::move(channel));
        return *set.channel(name);
    }

    /// Samples a scalar field at every vertex into channel `name`. The field must be in the
    /// lines' coordinates; out-of-box behaviour is the field's own (Volume3D clamps).
    VIS_NO_DANGLING inline const LineChannel& sampleChannel(LineSet3D& set, std::string name, const IScalarField3D& field,
                                            std::string unit = {})
    {
        return computeChannel(set, std::move(name),
            [&field](const Polyline3D& line, const size_t index) { return field.sampleAt(line.vertices[index].position); },
            std::move(unit));
    }
}
