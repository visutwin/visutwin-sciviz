//
// Per-point scalars over a traced polyline, and the range mapping that turns
// one into the [0, 1] a colour ramp or a width ramp is indexed by.
//
// Both line representations need this. Wide lines colour and widen per point;
// tubes colour per ring. Neither is the natural owner, so it lives with the
// line types they share.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

#include "lineSet3d.h"

namespace vis
{
    /// Picks the scalar at one point of a polyline. Taking the whole line rather
    /// than the vertex lets a selector use neighbouring points — curvature, or
    /// the rotation rate of a swirling field.
    using LineScalarFn = std::function<float(const Polyline3D& line, size_t index)>;

    /// Ready-made scalar selectors.
    namespace lineScalars
    {
        /// Speed as recorded by the tracer.
        inline LineScalarFn speed()
        {
            return [](const Polyline3D& line, const size_t index) {
                return line.vertices[index].speed;
            };
        }

        /// Angular rotation rate about `axis` through `origin`: the tangential part
        /// of the velocity divided by the distance from the axis. Two points can
        /// share a speed and still rotate at very different rates, which is what
        /// separates a tight inner core from a slow outer swirl.
        inline LineScalarFn angularRate(const Vec3f& origin = {0.0f, 0.0f, 0.0f},
                                        const Vec3f& axis = {0.0f, 1.0f, 0.0f})
        {
            return [origin, axis](const Polyline3D& line, const size_t index) {
                const auto& vertex = line.vertices[index];

                // Split the offset from the axis into its axial and radial parts.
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

                // The azimuthal direction is the axis crossed with the radial one.
                const float ax = axis[1] * rz - axis[2] * ry;
                const float ay = axis[2] * rx - axis[0] * rz;
                const float az = axis[0] * ry - axis[1] * rx;
                const float tangential =
                    (vertex.velocity[0] * ax + vertex.velocity[1] * ay + vertex.velocity[2] * az) / radius;

                return std::abs(tangential) / radius;
            };
        }

        /// Position along the line, from 0 at the first point to 1 at the last.
        /// Useful for fading a trajectory into its own tail.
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

    /// How the range a mapping covers is chosen.
    struct ScalarRangeParams
    {
        /// Explicit range. Leave them equal to take the range from the set, which
        /// is what you want unless several sets must share a legend.
        float scalarMin = 0.0f;
        float scalarMax = 0.0f;

        /// Spread the ramp over the logarithm of the scalar instead of the scalar.
        /// A quantity concentrated near a singularity — angular rate in a vortex
        /// core, speed near a blowup — covers many decades, and a linear ramp puts
        /// all but a handful of points in the bottom bin.
        bool logScalar = false;

        /// Fraction trimmed from each end when the range is taken from the set.
        /// A handful of points at the extremes is enough to stretch a min-to-max
        /// range so wide that everything else lands in one colour, and a traced
        /// field almost always has them: one trajectory that strayed far enough
        /// out for the rate to collapse. Trimming a few percent puts the ramp
        /// across the bulk instead. Zero uses the true minimum and maximum.
        float clipFraction = 0.02f;
    };

    /// Resolve the range a set of lines spans under one scalar, sampling every
    /// `stride`th point.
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

        // A logarithm needs a positive argument, and a rate can be exactly zero on
        // the axis. The floor only guards that; the clip above is what actually
        // decides how wide the ramp is.
        if (mapping.logarithmic) {
            mapping.floorValue = std::max(high, 1.0e-30f) * 1.0e-6f;
            low = std::max(low, mapping.floorValue);
        }

        mapping.low = mapping.transform(low);
        mapping.span = std::max(mapping.transform(std::max(high, low)) - mapping.low, 1.0e-6f);
        return mapping;
    }
}
