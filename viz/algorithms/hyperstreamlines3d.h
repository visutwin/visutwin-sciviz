// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Hyperstreamlines of a symmetric tensor field: lines along one eigenvector field, drawn as tubes
// with an elliptical cross-section scaled by the other two eigenvalues. Eigenvector sign is chosen
// to agree with the line's direction; lines stop at degenerate points.
// After Delmarcelle and Hesselink, "Visualizing second-order tensor fields with hyperstreamlines" (1993).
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
        float stepSize = 0.01f;
        TraceDirection3D direction = TraceDirection3D::Bidirectional;
        /// Line ends where the followed eigenvalue is within this fraction of the tensor's
        /// magnitude of another (a degenerate point).
        float minSeparation = 1.0e-3f;
        /// Line ends where the tensor's magnitude falls below this.
        float minMagnitude = 1.0e-12f;
        size_t minPoints = 2;
    };

    struct HyperStreamVertex
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f direction{0.0f, 0.0f, 0.0f};  ///< Unit eigenvector followed, oriented along the line.
        float eigenvalue = 0.0f;
        /// Cross-section: the other two eigenvectors (descending), axes[0] x axes[1] along `direction`.
        std::array<Vec3f, 2> axes{Vec3f{0.0f, 0.0f, 0.0f}, Vec3f{0.0f, 0.0f, 0.0f}};
        std::array<float, 2> crossEigenvalues{0.0f, 0.0f};
        float distance = 0.0f;              ///< Arc length from the first vertex.
    };

    struct HyperStreamline
    {
        std::vector<HyperStreamVertex> vertices;
        size_t seedIndex = 0;
        size_t seedVertex = 0;
        /// Degenerate points and vanishing tensors end as LineEnd::SlowSample.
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
            const size_t seedIndex = 0) const;

        /// Lines shorter than params.minPoints are dropped.
        [[nodiscard]] HyperStreamlineSet trace(const TensorField3D& field, const SeedSet3D& seeds,
            const HyperStreamlineParams& params) const;

    private:
        /// Vertex at `position`, eigenvector sign-aligned with `toward`; false at a degenerate
        /// point or where the tensor vanishes.
        [[nodiscard]] static bool vertexAt(const TensorField3D& field, const Vec3f& position, const HyperStreamlineParams& params,
            const Vec3f& toward, HyperStreamVertex& out);

        /// Keeps the cross-section axes from flipping between vertices; when the two cross
        /// eigenvalues are nearly equal the previous axes are carried on.
        static void follow(HyperStreamVertex& v, const HyperStreamVertex& before);

        [[nodiscard]] static std::vector<HyperStreamVertex> oneWay(const TensorField3D& field, const Vec3f& seed,
            const HyperStreamlineParams& params, const float sign, LineEnd& end);
    };

    struct HyperStreamTubeParams
    {
        /// Half-width drawn for the set's largest cross eigenvalue (in magnitude).
        float radius = 0.05f;
        /// Half-width = radius * (eigenvalue / largest)^widthExponent; < 1 evens out a wide
        /// eigenvalue range (ellipse proportions then show order, not ratio).
        float widthExponent = 1.0f;
        /// Same for colour: values are mapped at t^colorExponent (see hyperStreamColors()).
        float colorExponent = 1.0f;
        /// Floor on half-width, so a tube whose cross eigenvalue crosses zero stays visible.
        float minRadiusFraction = 0.02f;
        int segments = 12;
        bool capEnds = true;
        /// Range defaults to the set's own when valueMax <= valueMin; viridis when empty.
        TransferFunction1D transferFn;
        float valueMin = 0.0f, valueMax = 0.0f;
    };

    /// The transfer function `colors` at p^exponent, sampled over the values themselves: what a legend
    /// must show for tubes drawn with HyperStreamTubeParams::colorExponent.
    [[nodiscard]] TransferFunction1D hyperStreamColors(const TransferFunction1D& colors, const float exponent, const int stops = 256);

    /// Tube mesh for the tube bridge: uv = (along line, around ring) in [0,1]; uv1.x = eigenvalue.
    [[nodiscard]] TubeMesh hyperStreamTubes(const HyperStreamlineSet& set, const HyperStreamTubeParams& params = HyperStreamTubeParams{});
}
