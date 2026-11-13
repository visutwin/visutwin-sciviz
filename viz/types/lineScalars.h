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
#include <memory>
#include <vector>

#include "fieldInterface3d.h"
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

        /// Distance from the plane through `origin` perpendicular to `axis`.
        ///
        /// For a column standing on its dividing plane this is how far along the
        /// axis the fluid has escaped, which is a different question from how
        /// fast it is going: colour by this and the picture separates the disc
        /// where fluid arrives from the column it leaves along.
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

        /// Total angle the point has turned about `axis` since the start of its
        /// line, in radians, signed and unwrapped — so a trajectory that has gone
        /// round three times reads 6*pi, not zero.
        ///
        /// This is an accumulation, not a property of one vertex, so it cannot be
        /// evaluated from the vertex alone: every step from the seed contributes.
        /// The prefix sums for one line are built on first touch and kept until
        /// the caller moves to another, which makes a front-to-back sweep linear
        /// and a random probe no worse than one rebuild.
        ///
        /// Unwrapping is by principal value per step, which is right exactly while
        /// no single step turns more than half a revolution. A tracer stepping
        /// that coarsely has already lost the trajectory, so the assumption costs
        /// nothing here.
        inline LineScalarFn windingAngle(const Vec3f& origin = {0.0f, 0.0f, 0.0f},
                                         const Vec3f& axis = {0.0f, 1.0f, 0.0f})
        {
            struct Cache
            {
                const Polyline3D* line = nullptr;
                std::vector<float> turned;
            };
            auto cache = std::make_shared<Cache>();

            // A frame in the plane the turning happens in. Built once: the axis is
            // fixed, so the basis is too.
            //
            // The SENSE matters and is fixed here: the angle is atan2 of the second
            // basis vector against the first, with the second taken as the first
            // crossed INTO the axis. For the +y axis that makes the frame (x, z),
            // so the angle is atan2(z, x) and a positive step turns x toward z.
            // Anything that consumes this — a shader rotating the same points by a
            // multiple of it — has to turn the same way, and there is no way to
            // recover the intended sense from the accumulated number alone.
            Vec3f n = axis;
            const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            n = len > 1.0e-12f ? Vec3f{n[0] / len, n[1] / len, n[2] / len} : Vec3f{0.0f, 1.0f, 0.0f};

            // Start from whichever axis the normal leans on least, so the two are
            // never near-parallel and the frame never degenerates.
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

    // ── Channels ───────────────────────────────────────────────────────

    /// Works a scalar out at every vertex of the set and keeps it as the channel `name`
    /// (replacing one of that name). Returns it.
    inline const LineChannel& computeChannel(LineSet3D& set, std::string name, const LineScalarFn& scalar,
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

    /// Samples a scalar field at every vertex of the set and keeps it as the channel `name`:
    /// temperature along streamlines, pressure along pathlines. The field is sampled where the
    /// vertices are, so it must be in the coordinates the lines were traced in, and what it
    /// gives outside its own box is the field's affair (a Volume3D clamps to its edge).
    inline const LineChannel& sampleChannel(LineSet3D& set, std::string name, const IScalarField3D& field,
                                            std::string unit = {})
    {
        return computeChannel(set, std::move(name),
            [&field](const Polyline3D& line, const size_t index) { return field.sampleAt(line.vertices[index].position); },
            std::move(unit));
    }
}
