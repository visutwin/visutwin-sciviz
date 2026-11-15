// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
#include "hyperstreamlines3d.h"

namespace vis
{
    HyperStreamline HyperStreamlineTracer3D::trace(const TensorField3D& field, const Vec3f& seed, const HyperStreamlineParams& params,
        const size_t seedIndex) const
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

    HyperStreamlineSet HyperStreamlineTracer3D::trace(const TensorField3D& field, const SeedSet3D& seeds,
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

    bool HyperStreamlineTracer3D::vertexAt(const TensorField3D& field, const Vec3f& position, const HyperStreamlineParams& params,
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

    void HyperStreamlineTracer3D::follow(HyperStreamVertex& v, const HyperStreamVertex& before)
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

    std::vector<HyperStreamVertex> HyperStreamlineTracer3D::oneWay(const TensorField3D& field, const Vec3f& seed,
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

    TransferFunction1D hyperStreamColors(const TransferFunction1D& colors, const float exponent, const int stops)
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

    TubeMesh hyperStreamTubes(const HyperStreamlineSet& set, const HyperStreamTubeParams& params)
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
