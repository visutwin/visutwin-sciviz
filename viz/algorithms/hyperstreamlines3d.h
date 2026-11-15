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
            const size_t seedIndex = 0) const;

        /// A line from each seed (those of fewer than params.minPoints vertices left out).
        [[nodiscard]] HyperStreamlineSet trace(const TensorField3D& field, const SeedSet3D& seeds,
            const HyperStreamlineParams& params) const;

    private:
        /// The tensor at a place as a vertex: the eigenvector followed turned to agree with
        /// `toward`. False at a degenerate point or where the tensor vanishes.
        [[nodiscard]] static bool vertexAt(const TensorField3D& field, const Vec3f& position, const HyperStreamlineParams& params,
            const Vec3f& toward, HyperStreamVertex& out);

        /// Keeps a vertex's first axis from turning over against the vertex before. Where the
        /// two cross eigenvalues are all but equal the axes could be any pair across the line:
        /// there the ones before are carried on.
        static void follow(HyperStreamVertex& v, const HyperStreamVertex& before);

        [[nodiscard]] static std::vector<HyperStreamVertex> oneWay(const TensorField3D& field, const Vec3f& seed,
            const HyperStreamlineParams& params, const float sign, LineEnd& end);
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
    [[nodiscard]] TransferFunction1D hyperStreamColors(const TransferFunction1D& colors, const float exponent, const int stops = 256);

    /// The tubes of a set of hyperstreamlines, as a mesh the tube bridge draws. A vertex's uv is
    /// (the way along its line, the way round its ring), each 0 to 1; its uv1.x is the eigenvalue
    /// followed there.
    [[nodiscard]] TubeMesh hyperStreamTubes(const HyperStreamlineSet& set, const HyperStreamTubeParams& params = HyperStreamTubeParams{});
}
