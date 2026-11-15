// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Hyperstreamlines of a symmetric tensor field (TensorField3D): lines that follow one of the
// tensor's eigenvector fields (the major one, say: the direction of greatest stress, or of
// fastest diffusion), drawn as tubes whose cross-section is an ellipse along the other two
// eigenvectors, as wide each way as that eigenvalue is large. One line shows the whole tensor
// along it: where it runs, the direction followed; its colour, that eigenvalue; its
// cross-section, the other two.
//
// An eigenvector has no sign, so the tracer keeps the one that agrees with the way the line is
// going (within a Runge-Kutta step as from one step to the next), and the cross-section's axes
// are kept from turning over between vertices. A line ends at a degenerate point, where the
// eigenvalue followed meets another and the direction is not defined.
//
// After Delmarcelle and Hesselink, "Visualizing second-order tensor fields with hyperstreamlines"
// (1993), and VTK's vtkHyperStreamline; no VTK code is included.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "../data/colormaps.h"
#include "../generators/tubeMeshGenerator.h"   // TubeMesh, TubeVertex
#include "../types/gridHelpers3d.h"
#include "../types/lineEnd.h"
#include "../types/seedSet3d.h"
#include "../types/tensorField3d.h"
#include "integralLineTracer3d.h"   // TraceDirection3D

namespace vis
{
    /// Which eigenvector field a hyperstreamline follows (eigenvalues in descending order).
    enum class TensorEigenvector
    {
        Major = 0,
        Medium = 1,
        Minor = 2
    };

    struct HyperStreamlineParams
    {
        TensorEigenvector along = TensorEigenvector::Major;
        int steps = 200;
        float stepSize = 0.01f;     ///< The length of a step (an eigenvector is a unit vector).
        TraceDirection3D direction = TraceDirection3D::Bidirectional;
        /// A line ends where the eigenvalue it follows comes within this fraction of the
        /// tensor's size (its largest eigenvalue, in magnitude) of another: a degenerate point.
        float minSeparation = 1.0e-3f;
        /// And where the tensor's size falls below this: no tensor to follow.
        float minMagnitude = 1.0e-12f;
        size_t minPoints = 2;
    };

    struct HyperStreamVertex
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f direction{0.0f, 0.0f, 0.0f};  ///< The eigenvector followed, a unit vector, the way the line runs.
        float eigenvalue = 0.0f;            ///< Its eigenvalue.
        /// The other two eigenvectors (in descending order of their eigenvalues) and those
        /// eigenvalues: the cross-section. axes[0] x axes[1] is along `direction`.
        std::array<Vec3f, 2> axes{Vec3f{0.0f, 0.0f, 0.0f}, Vec3f{0.0f, 0.0f, 0.0f}};
        std::array<float, 2> crossEigenvalues{0.0f, 0.0f};
        float distance = 0.0f;              ///< Along the line, from its first vertex.
    };

    struct HyperStreamline
    {
        std::vector<HyperStreamVertex> vertices;
        size_t seedIndex = 0;
        size_t seedVertex = 0;
        /// Why it ends at its first vertex and at its last (as Polyline3D's). A degenerate
        /// point, or a vanishing tensor, is LineEnd::SlowSample: nothing there to follow.
        LineEnd endBackward = LineEnd::NotTraced;
        LineEnd endForward = LineEnd::NotTraced;
    };

    struct HyperStreamlineSet
    {
        std::vector<HyperStreamline> lines;

        [[nodiscard]] bool empty() const { return lines.empty(); }
        [[nodiscard]] size_t size() const { return lines.size(); }
    };

    class HyperStreamlineTracer3D
    {
    public:
        [[nodiscard]] HyperStreamline trace(const TensorField3D& field, const Vec3f& seed, const HyperStreamlineParams& params,
            const size_t seedIndex = 0) const
        {
            HyperStreamline line;
            line.seedIndex = seedIndex;
            if (!field.valid() || field.dims[0] < 2 || field.dims[1] < 2 || field.dims[2] < 2) {
                return line;
            }
            const bool forward = params.direction != TraceDirection3D::Backward;
            const bool backward = params.direction != TraceDirection3D::Forward;
            std::vector<HyperStreamVertex> ahead, behind;
            if (forward) ahead = oneWay(field, seed, params, +1.0f, line.endForward);
            if (backward) behind = oneWay(field, seed, params, -1.0f, line.endBackward);
            // The backward half runs the other way: turned round, so the whole line runs one way.
            // Turning the direction and the first axis over keeps axes[0] x axes[1] along it.
            std::reverse(behind.begin(), behind.end());
            for (auto& v : behind) {
                v.direction = vecmath::scale(v.direction, -1.0f);
                v.axes[0] = vecmath::scale(v.axes[0], -1.0f);
            }
            if (!behind.empty() && !ahead.empty()) {
                behind.pop_back();   // the seed, once
            }
            line.seedVertex = behind.size();
            if (ahead.empty() && !behind.empty()) {
                line.seedVertex = behind.size() - 1;
            }
            line.vertices = std::move(behind);
            line.vertices.insert(line.vertices.end(), ahead.begin(), ahead.end());
            // The cross-section's axes carried on from the first vertex, so none turns over
            // along the line.
            for (size_t i = 1; i < line.vertices.size(); ++i) {
                follow(line.vertices[i], line.vertices[i - 1]);
                line.vertices[i].distance = line.vertices[i - 1].distance +
                    vecmath::length(vecmath::sub(line.vertices[i].position, line.vertices[i - 1].position));
            }
            if (!line.vertices.empty()) {
                line.vertices.front().distance = 0.0f;
            }
            return line;
        }

        /// A line from each seed (those of fewer than params.minPoints vertices left out).
        [[nodiscard]] HyperStreamlineSet trace(const TensorField3D& field, const SeedSet3D& seeds,
            const HyperStreamlineParams& params) const
        {
            HyperStreamlineSet out;
            for (size_t i = 0; i < seeds.positions.size(); ++i) {
                Vec3f seed = seeds.positions[i];
                if (seeds.space == SeedSpace3D::Data) {
                    for (size_t a = 0; a < 3; ++a) {
                        seed[a] = field.domain.min[a] + std::clamp(seed[a], 0.0f, 1.0f) * (field.domain.max[a] - field.domain.min[a]);
                    }
                }
                HyperStreamline line = trace(field, seed, params, i);
                if (line.vertices.size() >= params.minPoints) {
                    out.lines.push_back(std::move(line));
                }
            }
            return out;
        }

    private:
        /// The tensor at a place as a vertex: the eigenvector followed turned to agree with
        /// `toward`. False at a degenerate point or where the tensor vanishes.
        [[nodiscard]] static bool vertexAt(const TensorField3D& field, const Vec3f& position, const HyperStreamlineParams& params,
            const Vec3f& toward, HyperStreamVertex& out)
        {
            using namespace vecmath;
            const TensorEigen e = tensor::eigendecompose(field.sampleTrilinear(position));
            const auto along = static_cast<size_t>(params.along);
            const size_t a = along == 0 ? 1 : 0, b = along == 2 ? 1 : 2;
            const float size = std::max({std::abs(e.eigenvalues[0]), std::abs(e.eigenvalues[1]), std::abs(e.eigenvalues[2])});
            if (!(size > params.minMagnitude)) {
                return false;
            }
            const float apart = std::min(std::abs(e.eigenvalues[along] - e.eigenvalues[a]), std::abs(e.eigenvalues[along] - e.eigenvalues[b]));
            if (!(apart > params.minSeparation * size)) {
                return false;
            }
            out.position = position;
            out.direction = dot(e.eigenvectors[along], toward) < 0.0f ? scale(e.eigenvectors[along], -1.0f) : e.eigenvectors[along];
            out.eigenvalue = e.eigenvalues[along];
            out.crossEigenvalues = {e.eigenvalues[a], e.eigenvalues[b]};
            out.axes[0] = e.eigenvectors[a];
            // Right-handed about the direction.
            out.axes[1] = cross(out.direction, out.axes[0]);
            return true;
        }

        /// Keeps a vertex's first axis from turning over against the vertex before. Where the
        /// two cross eigenvalues are all but equal the axes could be any pair across the line:
        /// there the ones before are carried on.
        static void follow(HyperStreamVertex& v, const HyperStreamVertex& before)
        {
            using namespace vecmath;
            const float size = std::max(std::abs(v.crossEigenvalues[0]), std::abs(v.crossEigenvalues[1]));
            if (std::abs(v.crossEigenvalues[0] - v.crossEigenvalues[1]) <= 1.0e-4f * size) {
                const Vec3f carried = sub(before.axes[0], scale(v.direction, dot(before.axes[0], v.direction)));
                if (length(carried) > 1.0e-6f) {
                    v.axes[0] = vecmath::normalize(carried);
                }
            } else if (dot(v.axes[0], before.axes[0]) < 0.0f) {
                v.axes[0] = scale(v.axes[0], -1.0f);
            }
            v.axes[1] = cross(v.direction, v.axes[0]);
        }

        [[nodiscard]] static std::vector<HyperStreamVertex> oneWay(const TensorField3D& field, const Vec3f& seed,
            const HyperStreamlineParams& params, const float sign, LineEnd& end)
        {
            using namespace vecmath;
            std::vector<HyperStreamVertex> out;
            if (!field.domain.contains(seed)) {
                end = LineEnd::SeedOutside;
                return out;
            }
            HyperStreamVertex at;
            // At the seed either way will do: forward takes the eigenvector as it comes.
            if (!vertexAt(field, seed, params, {0.0f, 0.0f, 0.0f}, at)) {
                end = LineEnd::SlowSample;
                return out;
            }
            if (sign < 0.0f) {
                at.direction = scale(at.direction, -1.0f);
                at.axes[1] = cross(at.direction, at.axes[0]);
            }
            out.push_back(at);
            const float h = std::max(params.stepSize, 1.0e-8f);
            end = LineEnd::StepLimit;
            for (int i = 0; i < std::max(params.steps, 1); ++i) {
                // Classical Runge-Kutta, each slope the eigenvector that agrees with the one before.
                const Vec3f k1 = at.direction;
                HyperStreamVertex probe;
                bool defined = true, left = false;
                auto slope = [&](const Vec3f& position, const Vec3f& toward) {
                    if (!field.domain.contains(position)) {
                        left = true;
                        return toward;
                    }
                    if (!vertexAt(field, position, params, toward, probe)) {
                        defined = false;
                        return toward;
                    }
                    return probe.direction;
                };
                const Vec3f k2 = slope(add(at.position, scale(k1, 0.5f * h)), k1);
                const Vec3f k3 = slope(add(at.position, scale(k2, 0.5f * h)), k2);
                const Vec3f k4 = slope(add(at.position, scale(k3, h)), k3);
                const Vec3f next = add(at.position, scale(add(add(k1, k4), scale(add(k2, k3), 2.0f)), h / 6.0f));
                if (left || !field.domain.contains(next)) {
                    end = LineEnd::LeftDomain;
                    break;
                }
                HyperStreamVertex arrived;
                if (!defined || !vertexAt(field, next, params, sub(next, at.position), arrived)) {
                    end = LineEnd::SlowSample;
                    break;
                }
                out.push_back(arrived);
                at = arrived;
            }
            return out;
        }
    };

    struct HyperStreamTubeParams
    {
        /// The half-width the largest cross eigenvalue of the set (in magnitude) is drawn with;
        /// the others in proportion.
        float radius = 0.05f;
        /// How the others follow: a half-width is `radius` times (the eigenvalue's share of the
        /// largest) to this power. 1 draws widths in proportion to the eigenvalues; less than 1
        /// evens them out (0.5: the square root, so an eigenvalue a hundredth of the largest
        /// still gets a tenth of the radius), for a field whose eigenvalues span a wide range
        /// and would otherwise leave all but its largest tubes threads. An ellipse's
        /// proportions are evened out with it: they then show which eigenvalue is larger, not by
        /// how much.
        float widthExponent = 1.0f;
        /// The same for the colours: the eigenvalue followed is placed across the transfer
        /// function at (its way from valueMin to valueMax) to this power, so with less than 1
        /// the low end of a wide range is spread over more of the colours. hyperStreamColors()
        /// gives the transfer function this comes to over the values themselves, for a legend.
        float colorExponent = 1.0f;
        /// No half-width is drawn smaller than this fraction of `radius`: a tube whose cross
        /// eigenvalue passes through zero keeps a thread of itself.
        float minRadiusFraction = 0.02f;
        int segments = 12;      ///< Round the cross-section.
        bool capEnds = true;
        /// The colours of the eigenvalue followed, across valueMin to valueMax (the set's own
        /// range when valueMax is not above valueMin); viridis when it has no stops.
        TransferFunction1D transferFn;
        float valueMin = 0.0f, valueMax = 0.0f;
    };

    /// The transfer function a colour exponent comes to over the values themselves: the colour
    /// at a place p (0 to 1 across the value range) is `colors` at p to the power `exponent`.
    /// What a legend must show for tubes coloured with HyperStreamTubeParams::colorExponent: its
    /// values run evenly along the bar, the colours bunched as the tubes' are. Stops are placed
    /// where the colours change fastest, toward the low end.
    [[nodiscard]] inline TransferFunction1D hyperStreamColors(const TransferFunction1D& colors, const float exponent, const int stops = 256)
    {
        const float e = std::clamp(exponent, 0.01f, 1.0f);
        if (e == 1.0f) {
            return colors;
        }
        std::vector<TFStop> placed;
        placed.reserve(static_cast<size_t>(std::max(stops, 2)));
        for (int i = 0; i < std::max(stops, 2); ++i) {
            // Evenly along the colours: at p = u^(1 / e), where p^e = u.
            const float u = static_cast<float>(i) / static_cast<float>(std::max(stops, 2) - 1);
            placed.push_back({std::pow(u, 1.0f / e), colors.sample(u)});
        }
        return TransferFunction1D(std::move(placed), colors.name());
    }

    /// The tubes of a set of hyperstreamlines, as a mesh the tube bridge draws. A vertex's uv is
    /// (the way along its line, the way round its ring), each 0 to 1; its uv1.x is the eigenvalue
    /// followed there.
    [[nodiscard]] inline TubeMesh hyperStreamTubes(const HyperStreamlineSet& set, const HyperStreamTubeParams& params = HyperStreamTubeParams{})
    {
        using namespace vecmath;
        TubeMesh mesh;
        float largest = 0.0f;
        float lo = std::numeric_limits<float>::infinity(), hi = -std::numeric_limits<float>::infinity();
        for (const auto& line : set.lines) {
            for (const auto& v : line.vertices) {
                largest = std::max({largest, std::abs(v.crossEigenvalues[0]), std::abs(v.crossEigenvalues[1])});
                lo = std::min(lo, v.eigenvalue);
                hi = std::max(hi, v.eigenvalue);
            }
        }
        if (params.valueMax > params.valueMin) {
            lo = params.valueMin;
            hi = params.valueMax;
        }
        const int segments = std::max(params.segments, 3);
        const float least = std::max(params.minRadiusFraction, 0.0f) * params.radius;
        const float exponent = std::clamp(params.widthExponent, 0.01f, 1.0f);
        const float colorExponent = std::clamp(params.colorExponent, 0.01f, 1.0f);
        auto halfWidth = [&](const float eigenvalue) {
            if (!(largest > 0.0f)) {
                return params.radius;
            }
            const float share = std::abs(eigenvalue) / largest;
            return params.radius * (exponent == 1.0f ? share : std::pow(share, exponent));
        };
        constexpr float tau = 6.28318530717958647692f;
        for (const auto& line : set.lines) {
            if (line.vertices.size() < 2) {
                continue;
            }
            const auto base = static_cast<uint32_t>(mesh.vertices.size());
            const float total = std::max(line.vertices.back().distance, 1.0e-30f);
            for (const auto& v : line.vertices) {
                const float r0 = std::max(halfWidth(v.crossEigenvalues[0]), least);
                const float r1 = std::max(halfWidth(v.crossEigenvalues[1]), least);
                const float across = hi > lo ? std::clamp((v.eigenvalue - lo) / (hi - lo), 0.0f, 1.0f) : 0.5f;
                const float t = colorExponent == 1.0f ? across : std::pow(across, colorExponent);
                const Vec4f color = params.transferFn.stopCount() > 0 ? params.transferFn.sample(t) : colormaps::viridis(t);
                for (int k = 0; k <= segments; ++k) {
                    const float angle = tau * static_cast<float>(k % segments) / static_cast<float>(segments);
                    const float c = std::cos(angle), s = std::sin(angle);
                    TubeVertex out;
                    out.position = add(v.position, add(scale(v.axes[0], r0 * c), scale(v.axes[1], r1 * s)));
                    // An ellipse's normal: its implicit function's gradient.
                    out.normal = vecmath::normalize(add(scale(v.axes[0], c / std::max(r0, 1.0e-30f)), scale(v.axes[1], s / std::max(r1, 1.0e-30f))));
                    out.uv = {v.distance / total, static_cast<float>(k) / static_cast<float>(segments)};
                    out.color = color;
                    out.uv1 = {v.eigenvalue, 0.0f};
                    mesh.vertices.push_back(out);
                }
            }
            const auto ring = static_cast<uint32_t>(segments + 1);
            for (uint32_t i = 0; i + 1 < line.vertices.size(); ++i) {
                for (uint32_t k = 0; k < static_cast<uint32_t>(segments); ++k) {
                    const uint32_t a = base + i * ring + k, b = a + 1, c = a + ring, d = c + 1;
                    mesh.indices.insert(mesh.indices.end(), {a, b, c, b, d, c});
                }
            }
            if (params.capEnds) {
                for (const bool last : {false, true}) {
                    const HyperStreamVertex& v = last ? line.vertices.back() : line.vertices.front();
                    const uint32_t first = base + (last ? static_cast<uint32_t>(line.vertices.size() - 1) * ring : 0u);
                    const auto centre = static_cast<uint32_t>(mesh.vertices.size());
                    const Vec3f normal = last ? v.direction : scale(v.direction, -1.0f);
                    TubeVertex out = mesh.vertices[first];
                    out.position = v.position;
                    out.normal = normal;
                    out.uv = {last ? 1.0f : 0.0f, 0.5f};
                    mesh.vertices.push_back(out);
                    // The cap's own ring, for its own normal.
                    for (uint32_t k = 0; k <= static_cast<uint32_t>(segments); ++k) {
                        TubeVertex rim = mesh.vertices[first + k];
                        rim.normal = normal;
                        mesh.vertices.push_back(rim);
                    }
                    for (uint32_t k = 0; k < static_cast<uint32_t>(segments); ++k) {
                        const uint32_t a = centre + 1 + k, b = a + 1;
                        if (last) {
                            mesh.indices.insert(mesh.indices.end(), {centre, a, b});
                        } else {
                            mesh.indices.insert(mesh.indices.end(), {centre, b, a});
                        }
                    }
                }
            }
        }
        return mesh;
    }
}
