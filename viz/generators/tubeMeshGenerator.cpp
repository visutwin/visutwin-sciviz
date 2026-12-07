// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "tubeMeshGenerator.h"

namespace vis
{
    Vec4f heatTransferFunction(const float t)
    {
        const float v = std::clamp(t, 0.0f, 1.0f);
        float r, g, b;
        if (v < 0.25f) {
            const float s = v / 0.25f;
            r = 0.0f; g = s; b = 1.0f;
        } else if (v < 0.5f) {
            const float s = (v - 0.25f) / 0.25f;
            r = 0.0f; g = 1.0f; b = 1.0f - s;
        } else if (v < 0.75f) {
            const float s = (v - 0.5f) / 0.25f;
            r = s; g = 1.0f; b = 0.0f;
        } else {
            const float s = (v - 0.75f) / 0.25f;
            r = 1.0f; g = 1.0f - s; b = 0.0f;
        }
        return {r, g, b, 1.0f};
    }

    TubeMesh TubeMeshGenerator::generate(const LineSet3D& lineSet, const TubeMeshParams& params) const
    {
        TubeMesh mesh;
        if (lineSet.empty()) {
            return mesh;
        }

        size_t totalVerts = 0;
        size_t totalTris = 0;
        const int segs = std::max(3, params.segments);
        for (const auto& line : lineSet.lines) {
            if (line.size() < 2) continue;
            const size_t rings = line.size();
            totalVerts += rings * static_cast<size_t>(segs);
            totalTris += (rings - 1) * static_cast<size_t>(segs) * 2;
            if (params.capEnds) {
                totalVerts += 2; // center vertices for caps
                totalTris += static_cast<size_t>(segs) * 2;
            }
        }
        mesh.vertices.reserve(totalVerts);
        mesh.indices.reserve(totalTris * 3);

        // Range spans the whole set so lines share one colour scale.
        const ScalarMapping mapping = params.scalarFn
            ? resolveScalarMapping(lineSet, params.scalarFn, params.scalarRange)
            : ScalarMapping{};

        size_t lineIdx = 0;
        for (const auto& line : lineSet.lines) {
            if (line.size() < 2) { ++lineIdx; continue; }
            appendTube(mesh, line, params, segs, lineIdx, mapping);
            ++lineIdx;
        }

        return mesh;
    }

    TubeMesh TubeMeshGenerator::generate(const Polyline3D& line, const TubeMeshParams& params) const
    {
        TubeMesh mesh;
        if (line.size() < 2) {
            return mesh;
        }
        const int segs = std::max(3, params.segments);
        LineSet3D single;
        single.lines.push_back(line);
        const ScalarMapping mapping = params.scalarFn
            ? resolveScalarMapping(single, params.scalarFn, params.scalarRange)
            : ScalarMapping{};
        appendTube(mesh, line, params, segs, line.seedIndex, mapping);
        return mesh;
    }

    void TubeMeshGenerator::appendTube(TubeMesh& mesh, const Polyline3D& line,
                    const TubeMeshParams& params, const int segs,
                    const size_t lineIndex, const ScalarMapping& mapping) const
    {
        const auto& verts = line.vertices;
        const size_t n = verts.size();
        if (n < 2) return;

        const float speedRange = std::max(params.speedMax - params.speedMin, 1.0e-8f);
        const uint32_t baseIndex = static_cast<uint32_t>(mesh.vertices.size());

        // A line colour function overrides the scalar ramp.
        const bool useFlatColor = (params.lineColorFn != nullptr);
        const Vec4f flatColor = useFlatColor
            ? params.lineColorFn(lineIndex)
            : Vec4f{1.0f, 1.0f, 1.0f, 1.0f};

        // Parallel-transport frames avoid twisting. Zero-length tangents (coincident points)
        // are carried over from the nearest real one rather than normalized to a fake kink.
        constexpr float kMinTangent = 1.0e-12f;
        std::vector<Vec3f> tangents(n);
        std::vector<bool> degenerate(n, false);
        for (size_t i = 0; i < n; ++i) {
            Vec3f raw;
            if (i == 0) {
                raw = sub(verts[1].position, verts[0].position);
            } else if (i == n - 1) {
                raw = sub(verts[n - 1].position, verts[n - 2].position);
            } else {
                raw = sub(verts[i + 1].position, verts[i - 1].position);
            }
            if (length(raw) > kMinTangent) {
                tangents[i] = normalize(raw);
            } else {
                degenerate[i] = true;
            }
        }

        // A line degenerate end to end keeps the {0,1,0} default.
        bool anyValid = false;
        for (size_t i = 0; i < n; ++i) {
            if (!degenerate[i]) { anyValid = true; continue; }
            if (i > 0) tangents[i] = tangents[i - 1];
        }
        if (anyValid && degenerate[0]) {
            size_t first = 0;
            while (first < n && degenerate[first]) ++first;
            for (size_t i = 0; i < first; ++i) {
                tangents[i] = tangents[first];
            }
        } else if (!anyValid) {
            for (size_t i = 0; i < n; ++i) {
                tangents[i] = Vec3f{0.0f, 1.0f, 0.0f};
            }
        }

        Vec3f prevNormal = findPerpendicular(tangents[0]);
        Vec3f prevBinormal = normalize(cross(tangents[0], prevNormal));

        for (size_t i = 0; i < n; ++i) {
            Vec3f ringNormal, ringBinormal;

            if (i == 0) {
                ringNormal = prevNormal;
                ringBinormal = prevBinormal;
            } else {
                // Parallel transport: rotate previous frame to align with new tangent
                parallelTransport(prevNormal, prevBinormal, tangents[i - 1], tangents[i],
                                  ringNormal, ringBinormal);
                prevNormal = ringNormal;
                prevBinormal = ringBinormal;
            }

            const float v = static_cast<float>(i) / static_cast<float>(n - 1);
            const float t = params.scalarFn
                ? mapping.normalize(params.scalarFn(line, i))
                : std::clamp((verts[i].speed - params.speedMin) / speedRange, 0.0f, 1.0f);
            const Vec4f color = useFlatColor ? flatColor : params.sampleColor(t);
            const float aux = params.auxScalarFn ? params.auxScalarFn(line, i) : 0.0f;

            // Taper toward the nearer end; sqrt falloff rounds the tip instead of a needle.
            float ringRadius = params.radius;
            if (params.radiusScalarGain != 1.0f) {
                ringRadius *= 1.0f + (params.radiusScalarGain - 1.0f) * t;
            }
            if (params.endTaper > 0.0f) {
                const float fromEnd = std::min(v, 1.0f - v) / std::min(params.endTaper, 0.5f);
                ringRadius *= std::sqrt(std::clamp(fromEnd, 0.0f, 1.0f));
            }

            for (int s = 0; s < segs; ++s) {
                const float angle = 2.0f * 3.14159265358979f * static_cast<float>(s) / static_cast<float>(segs);
                const float cosA = std::cos(angle);
                const float sinA = std::sin(angle);

                const Vec3f circleDir = add(scale(ringNormal, cosA), scale(ringBinormal, sinA));
                const Vec3f pos = add(verts[i].position, scale(circleDir, ringRadius));
                const Vec3f norm = normalize(circleDir);
                const float u = static_cast<float>(s) / static_cast<float>(segs);

                mesh.vertices.push_back(TubeVertex{
                    .position = pos,
                    .normal = norm,
                    .uv = {u, v},
                    .color = color,
                    .uv1 = {aux, ringRadius}
                });
            }
        }

        for (size_t i = 0; i < n - 1; ++i) {
            const uint32_t ringA = baseIndex + static_cast<uint32_t>(i) * static_cast<uint32_t>(segs);
            const uint32_t ringB = ringA + static_cast<uint32_t>(segs);

            for (int s = 0; s < segs; ++s) {
                const uint32_t s0 = static_cast<uint32_t>(s);
                const uint32_t s1 = static_cast<uint32_t>((s + 1) % segs);

                mesh.indices.push_back(ringA + s0);
                mesh.indices.push_back(ringB + s0);
                mesh.indices.push_back(ringA + s1);

                mesh.indices.push_back(ringA + s1);
                mesh.indices.push_back(ringB + s0);
                mesh.indices.push_back(ringB + s1);
            }
        }

        // Cap ends. A tapered tube already closes at a point.
        if (params.capEnds && params.endTaper <= 0.0f) {
            {
                const uint32_t centerIdx = static_cast<uint32_t>(mesh.vertices.size());
                const float speedNorm = std::clamp((verts[0].speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                const Vec4f color = useFlatColor ? flatColor : params.sampleColor(speedNorm);
                const Vec3f capNormal = scale(tangents[0], -1.0f);

                mesh.vertices.push_back(TubeVertex{
                    .position = verts[0].position,
                    .normal = capNormal,
                    .uv = {0.5f, 0.0f},
                    .color = color,
                    .uv1 = {params.auxScalarFn ? params.auxScalarFn(line, 0) : 0.0f, 0.0f}
                });

                const uint32_t firstRing = baseIndex;
                for (int s = 0; s < segs; ++s) {
                    const uint32_t s0 = static_cast<uint32_t>(s);
                    const uint32_t s1 = static_cast<uint32_t>((s + 1) % segs);
                    mesh.indices.push_back(centerIdx);
                    mesh.indices.push_back(firstRing + s1);
                    mesh.indices.push_back(firstRing + s0);
                }
            }

            {
                const uint32_t centerIdx = static_cast<uint32_t>(mesh.vertices.size());
                const float speedNorm = std::clamp((verts[n - 1].speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                const Vec4f color = useFlatColor ? flatColor : params.sampleColor(speedNorm);
                const Vec3f capNormal = tangents[n - 1];

                mesh.vertices.push_back(TubeVertex{
                    .position = verts[n - 1].position,
                    .normal = capNormal,
                    .uv = {0.5f, 1.0f},
                    .color = color,
                    .uv1 = {params.auxScalarFn ? params.auxScalarFn(line, n - 1) : 0.0f, 0.0f}
                });

                const uint32_t lastRing = baseIndex + static_cast<uint32_t>(n - 1) * static_cast<uint32_t>(segs);
                for (int s = 0; s < segs; ++s) {
                    const uint32_t s0 = static_cast<uint32_t>(s);
                    const uint32_t s1 = static_cast<uint32_t>((s + 1) % segs);
                    mesh.indices.push_back(centerIdx);
                    mesh.indices.push_back(lastRing + s0);
                    mesh.indices.push_back(lastRing + s1);
                }
            }
        }
    }

    Vec3f TubeMeshGenerator::sub(const Vec3f& a, const Vec3f& b)
    {
        return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    }

    Vec3f TubeMeshGenerator::add(const Vec3f& a, const Vec3f& b)
    {
        return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    }

    Vec3f TubeMeshGenerator::scale(const Vec3f& v, const float s)
    {
        return {v[0] * s, v[1] * s, v[2] * s};
    }

    float TubeMeshGenerator::dot(const Vec3f& a, const Vec3f& b)
    {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    Vec3f TubeMeshGenerator::cross(const Vec3f& a, const Vec3f& b)
    {
        return {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    }

    float TubeMeshGenerator::length(const Vec3f& v)
    {
        return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    }

    Vec3f TubeMeshGenerator::normalize(const Vec3f& v)
    {
        const float l = length(v);
        if (l < 1.0e-10f) {
            return {0.0f, 1.0f, 0.0f};
        }
        return scale(v, 1.0f / l);
    }

    Vec3f TubeMeshGenerator::findPerpendicular(const Vec3f& tangent)
    {
        const float ax = std::abs(tangent[0]);
        const float ay = std::abs(tangent[1]);
        const float az = std::abs(tangent[2]);

        Vec3f up;
        if (ax <= ay && ax <= az) {
            up = {1.0f, 0.0f, 0.0f};
        } else if (ay <= az) {
            up = {0.0f, 1.0f, 0.0f};
        } else {
            up = {0.0f, 0.0f, 1.0f};
        }

        Vec3f perp = normalize(cross(tangent, up));
        return perp;
    }

    void TubeMeshGenerator::parallelTransport(const Vec3f& prevNormal, const Vec3f& prevBinormal,
                                   const Vec3f& prevTangent, const Vec3f& currTangent,
                                   Vec3f& outNormal, Vec3f& outBinormal)
    {
        const Vec3f rotAxis = cross(prevTangent, currTangent);
        const float sinAngle = length(rotAxis);
        const float cosAngle = dot(prevTangent, currTangent);

        if (sinAngle < 1.0e-6f) {
            // Tangents are nearly parallel — no rotation needed
            outNormal = prevNormal;
            outBinormal = prevBinormal;
            return;
        }

        // Rodrigues' rotation formula
        const Vec3f axis = scale(rotAxis, 1.0f / sinAngle);
        outNormal = rotateRodrigues(prevNormal, axis, cosAngle, sinAngle);
        outBinormal = rotateRodrigues(prevBinormal, axis, cosAngle, sinAngle);

        // Re-orthogonalize to prevent drift
        outBinormal = normalize(cross(currTangent, outNormal));
        outNormal = normalize(cross(outBinormal, currTangent));
    }

    Vec3f TubeMeshGenerator::rotateRodrigues(const Vec3f& v, const Vec3f& axis,
                                                const float cosAngle, const float sinAngle)
    {
        const float k = dot(axis, v);
        const Vec3f c = cross(axis, v);
        return add(add(scale(v, cosAngle), scale(c, sinAngle)),
                   scale(axis, k * (1.0f - cosAngle)));
    }
}
