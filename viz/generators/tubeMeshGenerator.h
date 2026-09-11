//
// Tube mesh generator: converts 3D polylines into cylindrical tube geometry.
// Produces indexed triangle meshes with positions, normals, UVs, and per-vertex
// colors (for velocity-mapped coloring via transfer functions).
//
// Inspired by Inviwo TubeRendering / StreamRibbon processors.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../data/transferFunction.h"
#include "../types/lineSet3d.h"
#include "../types/lineScalars.h"
#include "../types/vectorTypes.h"

namespace vis
{
    /// Per-vertex data for a generated tube mesh.
    struct TubeVertex
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f normal{0.0f, 0.0f, 0.0f};
        Vec2f uv{0.0f, 0.0f};
        Vec4f color{1.0f, 1.0f, 1.0f, 1.0f}; // RGBA vertex color

        /// A second channel a custom shader can read, carried through to the
        /// engine's uv1 attribute. The first component is whatever `auxScalarFn`
        /// returned at this ring; the second is the ring's radius.
        ///
        /// The radius is always written, because it is what lets a shader undo
        /// the sweep: the centre of the ring is `position - uv1.y * normal`, the
        /// normal being the outward direction the point was offset along. A
        /// shader that has to move the curve rather than the surface — bending a
        /// trajectory without shearing the tube drawn around it — needs the two
        /// apart, and this is the only place they can still be separated.
        Vec2f uv1{0.0f, 0.0f};
    };

    /// A complete tube mesh ready for GPU upload.
    struct TubeMesh
    {
        std::vector<TubeVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty() || indices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    /// Legacy transfer function type: maps a normalized scalar [0,1] to RGBA.
    /// Kept for backward compatibility.  Prefer TransferFunction1D for new code.
    using TransferFunction = Vec4f(*)(float t);

    /// Per-line color function: maps a line's seed/line index to a single RGBA.
    /// When set on TubeMeshParams::lineColorFn, overrides per-vertex speed-based
    /// coloring with a flat color per line. Useful for per-neuron or
    /// per-streamline palette visualizations (pastel rainbow, cell-type coloring,
    /// etc.).
    using LineColorFunction = Vec4f(*)(size_t lineIndex);

    /// Legacy: simplified Viridis approximation (function pointer form).
    inline Vec4f defaultTransferFunction(const float t)
    {
        const float v = std::clamp(t, 0.0f, 1.0f);
        const float r = std::clamp(0.267f + v * (0.993f - 0.267f), 0.0f, 1.0f);
        const float g = std::clamp(0.005f + v * (0.983f - 0.005f), 0.0f, 1.0f);
        const float b = std::clamp(0.329f + (1.0f - v) * (0.753f - 0.329f), 0.0f, 1.0f);
        return {r, g, b, 1.0f};
    }

    /// Legacy: heat colormap (function pointer form).
    inline Vec4f heatTransferFunction(const float t)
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

    struct TubeMeshParams
    {
        float radius = 0.02f;
        int segments = 8;          // circumferential segments per ring
        bool capEnds = true;       // add flat caps at start/end

        /// Transfer function for mapping normalized speed to vertex color.
        /// If `transferFn` has stops, it is used.  Otherwise, falls back to
        /// the legacy `colorFn` function pointer.
        TransferFunction1D transferFn;

        /// Legacy function pointer (backward compatible).
        /// Used only when `transferFn` has no stops.
        TransferFunction colorFn = &defaultTransferFunction;

        /// Optional per-line color override. When non-null, each line is given
        /// a single flat color from this function (indexed by the line's seed
        /// index), and speed-based coloring via `transferFn`/`colorFn` is
        /// bypassed. Leave null for the default speed ramp.
        LineColorFunction lineColorFn = nullptr;

        float speedMin = 0.0f;     // for normalizing speed → [0,1]
        float speedMax = 1.0f;

        /// Colour by something other than speed. When set, this scalar is
        /// evaluated at every point, its range resolved across the whole line set
        /// under `scalarRange`, and the normalized result fed to the transfer
        /// function in place of normalized speed. Angular rotation rate is the
        /// motivating case: two points of a vortex can share a speed and still be
        /// turning at completely different rates.
        LineScalarFn scalarFn = nullptr;
        ScalarRangeParams scalarRange{};

        /// A second per-point scalar, written to each vertex's `uv1.x` raw —
        /// no range resolution, no normalization, no ramp. It is not a colour
        /// source but a quantity a custom shader needs at full precision, so
        /// mapping it to [0, 1] here would throw away exactly what it is for.
        LineScalarFn auxScalarFn = nullptr;

        /// Shrink the radius to nothing over this fraction of the line at each
        /// end, so a tube ends in a point rather than a cut-off cylinder. Zero
        /// keeps the full radius all the way to the tip. Tapered ends need no
        /// caps, and `capEnds` is ignored while this is positive.
        float endTaper = 0.0f;

        /// Radius at the widest point, as a multiple of `radius`, when the scalar
        /// is at the top of its range. One keeps every tube the same thickness.
        float radiusScalarGain = 1.0f;

        /// Sample the active transfer function at parameter t ∈ [0,1].
        [[nodiscard]] Vec4f sampleColor(float t) const
        {
            if (transferFn.stopCount() > 0) {
                return transferFn.sample(t);
            }
            return colorFn ? colorFn(t) : Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
    };

    class TubeMeshGenerator
    {
    public:
        /// Generate tube meshes for all lines in a LineSet3D.
        [[nodiscard]] TubeMesh generate(const LineSet3D& lineSet, const TubeMeshParams& params) const
        {
            TubeMesh mesh;
            if (lineSet.empty()) {
                return mesh;
            }

            // Pre-estimate capacity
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

            // The scalar range spans the whole set, so one line's extremes do not
            // give it a different colour scale from its neighbours.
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

        /// Generate a tube mesh for a single polyline.
        [[nodiscard]] TubeMesh generate(const Polyline3D& line, const TubeMeshParams& params) const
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

    private:
        void appendTube(TubeMesh& mesh, const Polyline3D& line,
                        const TubeMeshParams& params, const int segs,
                        const size_t lineIndex, const ScalarMapping& mapping) const
        {
            const auto& verts = line.vertices;
            const size_t n = verts.size();
            if (n < 2) return;

            const float speedRange = std::max(params.speedMax - params.speedMin, 1.0e-8f);
            const uint32_t baseIndex = static_cast<uint32_t>(mesh.vertices.size());

            // Flat per-line color overrides the speed ramp when a line color
            // function is provided (pastel/per-neuron palette mode).
            const bool useFlatColor = (params.lineColorFn != nullptr);
            const Vec4f flatColor = useFlatColor
                ? params.lineColorFn(lineIndex)
                : Vec4f{1.0f, 1.0f, 1.0f, 1.0f};

            // Compute per-ring tangent and a stable reference frame
            // using parallel transport to avoid twisting.
            //
            // Coincident consecutive points give a zero-length difference. A
            // blind normalize() would turn those into the {0,1,0} fallback,
            // injecting a fake right-angle kink into the frame. Instead, mark
            // degenerate tangents and carry the nearest real one across them,
            // which keeps the tube straight through the duplicate span.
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

            // Forward-fill from the last good tangent, then back-fill any
            // leading run. A line that is degenerate end to end keeps the
            // {0,1,0} default — it collapses to a point either way.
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

            // Build initial reference frame at the first ring
            Vec3f prevNormal = findPerpendicular(tangents[0]);
            Vec3f prevBinormal = normalize(cross(tangents[0], prevNormal));

            // Generate ring vertices with parallel transport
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

                // Taper towards whichever end is nearer. Radius proportional to the
                // square root of the distance from the tip rounds the very end
                // instead of drawing it out into a needle.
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

                    // Point on circle: center + radius * (cos * normal + sin * binormal)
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

            // Generate triangle indices connecting adjacent rings
            for (size_t i = 0; i < n - 1; ++i) {
                const uint32_t ringA = baseIndex + static_cast<uint32_t>(i) * static_cast<uint32_t>(segs);
                const uint32_t ringB = ringA + static_cast<uint32_t>(segs);

                for (int s = 0; s < segs; ++s) {
                    const uint32_t s0 = static_cast<uint32_t>(s);
                    const uint32_t s1 = static_cast<uint32_t>((s + 1) % segs);

                    // Two triangles per quad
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
                // Start cap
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

                // End cap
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

        // ── Math helpers ───────────────────────────────────────────────

        [[nodiscard]] static Vec3f sub(const Vec3f& a, const Vec3f& b)
        {
            return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        }

        [[nodiscard]] static Vec3f add(const Vec3f& a, const Vec3f& b)
        {
            return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
        }

        [[nodiscard]] static Vec3f scale(const Vec3f& v, const float s)
        {
            return {v[0] * s, v[1] * s, v[2] * s};
        }

        [[nodiscard]] static float dot(const Vec3f& a, const Vec3f& b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        [[nodiscard]] static Vec3f cross(const Vec3f& a, const Vec3f& b)
        {
            return {
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]
            };
        }

        [[nodiscard]] static float length(const Vec3f& v)
        {
            return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }

        [[nodiscard]] static Vec3f normalize(const Vec3f& v)
        {
            const float l = length(v);
            if (l < 1.0e-10f) {
                return {0.0f, 1.0f, 0.0f};
            }
            return scale(v, 1.0f / l);
        }

        /// Find a vector perpendicular to the given tangent.
        [[nodiscard]] static Vec3f findPerpendicular(const Vec3f& tangent)
        {
            // Choose the axis least aligned with tangent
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

        /// Parallel transport: rotate a reference frame from one tangent to the next.
        /// This prevents the tube from twisting as the curve bends.
        static void parallelTransport(const Vec3f& prevNormal, const Vec3f& prevBinormal,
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

        /// Rodrigues' rotation: rotate v around axis by angle (given cos/sin).
        [[nodiscard]] static Vec3f rotateRodrigues(const Vec3f& v, const Vec3f& axis,
                                                    const float cosAngle, const float sinAngle)
        {
            const float k = dot(axis, v);
            const Vec3f c = cross(axis, v);
            return add(add(scale(v, cosAngle), scale(c, sinAngle)),
                       scale(axis, k * (1.0f - cosAngle)));
        }
    };
}
