// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Polylines to indexed tube meshes (positions, normals, UVs, per-vertex colours).
// Inspired by Inviwo's TubeRendering / StreamRibbon processors.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../data/colormaps.h"
#include "../data/transferFunction.h"
#include "../types/lineSet3d.h"
#include "../types/lineScalars.h"
#include "../types/vectorTypes.h"

namespace vis
{
    struct TubeVertex
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f normal{0.0f, 0.0f, 0.0f};
        Vec2f uv{0.0f, 0.0f};
        Vec4f color{1.0f, 1.0f, 1.0f, 1.0f};

        /// uv1 = (auxScalarFn value, ring radius). The radius lets a shader recover the ring centre
        /// (`position - uv1.y * normal`) to bend the curve without shearing the tube.
        Vec2f uv1{0.0f, 0.0f};
    };

    struct TubeMesh
    {
        std::vector<TubeVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty() || indices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    /// Legacy normalized-scalar-to-RGBA function; prefer TransferFunction1D.
    using TransferFunction = Vec4f(*)(float t);

    /// Per-line colour from the line's seed index (see TubeMeshParams::lineColorFn).
    using LineColorFunction = Vec4f(*)(size_t lineIndex);

    inline Vec4f defaultTransferFunction(const float t)
    {
        return colormaps::viridis(t);
    }

    Vec4f heatTransferFunction(const float t);

    struct TubeMeshParams
    {
        float radius = 0.02f;
        int segments = 8;          // circumferential segments per ring
        bool capEnds = true;       // add flat caps at start/end

        /// Maps normalized speed to colour; falls back to `colorFn` when it has no stops.
        TransferFunction1D transferFn;

        /// Legacy; used only when `transferFn` has no stops.
        TransferFunction colorFn = &defaultTransferFunction;

        /// When set, one flat colour per line (by seed index), bypassing the speed ramp.
        LineColorFunction lineColorFn = nullptr;

        float speedMin = 0.0f;     // normalizes speed to [0,1]
        float speedMax = 1.0f;

        /// Colour by this scalar instead of speed (range resolved over the whole set via
        /// `scalarRange`), e.g. angular rotation rate.
        LineScalarFn scalarFn = nullptr;
        ScalarRangeParams scalarRange{};

        /// Per-point scalar written raw to `uv1.x` (not normalized) for custom shaders that need
        /// full precision.
        LineScalarFn auxScalarFn = nullptr;

        /// Fraction of the line over which each end tapers to a point; when > 0, `capEnds` is ignored.
        float endTaper = 0.0f;

        /// Widest radius, as a multiple of `radius`, at the top of the scalar range; 1 = uniform.
        float radiusScalarGain = 1.0f;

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
        [[nodiscard]] TubeMesh generate(const LineSet3D& lineSet, const TubeMeshParams& params) const;

        [[nodiscard]] TubeMesh generate(const Polyline3D& line, const TubeMeshParams& params) const;

    private:
        void appendTube(TubeMesh& mesh, const Polyline3D& line,
                        const TubeMeshParams& params, const int segs,
                        const size_t lineIndex, const ScalarMapping& mapping) const;

        [[nodiscard]] static Vec3f sub(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static Vec3f add(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static Vec3f scale(const Vec3f& v, const float s);

        [[nodiscard]] static float dot(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static Vec3f cross(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static float length(const Vec3f& v);

        [[nodiscard]] static Vec3f normalize(const Vec3f& v);

        [[nodiscard]] static Vec3f findPerpendicular(const Vec3f& tangent);

        /// Parallel transport of the reference frame, so the tube does not twist.
        static void parallelTransport(const Vec3f& prevNormal, const Vec3f& prevBinormal,
                                       const Vec3f& prevTangent, const Vec3f& currTangent,
                                       Vec3f& outNormal, Vec3f& outBinormal);

        [[nodiscard]] static Vec3f rotateRodrigues(const Vec3f& v, const Vec3f& axis,
                                                    const float cosAngle, const float sinAngle);
    };
}
