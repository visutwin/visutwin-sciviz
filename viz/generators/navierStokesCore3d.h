// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Analytic model of the self-similar Navier-Stokes blowup core (Section 2.1 of OpenAI's
// Navier-Stokes writeup, September 2026): reproduces the geometry and tau scaling, not the
// paper's profile solution. Divergence-free by construction. Core axis is +Y (the paper's z).
//

#pragma once

#include <algorithm>
#include <cmath>

#include "../types/vectorField3d.h"

namespace vis
{
    namespace fieldGenerators3d
    {
        struct NavierStokesCoreParams
        {
            /// Time remaining before the singularity (tau = 1 - t, > 0); all lengths and speeds scale with it.
            float tau = 0.30f;

            /// Anisotropy exponent, exaggerated from the paper's h < 1/100 so the collapse is
            /// visible. Must stay below 1/6: kinetic energy goes as tau^(1/2-3h) and must vanish.
            /// Clamped below 1/2.
            float h = 0.12f;

            /// Peak swirl speed before tau scaling. Only its ratio to `strain` shapes a
            /// trajectory (turns per core height); chosen for legibility, not derived.
            float circulation = 6.0f;

            /// Strength of the meridional cell (inward spiral plus axial outflow).
            float strain = 0.5f;

            /// Radial reach of the meridional cell, in core radii. The inflow extends well past
            /// the swirl, so distant fluid travels almost radially before it is wound in.
            float meridionalWidth = 2.5f;

            /// Axial reach of the meridional cell, in core heights. Too low and trajectories
            /// splay back outward past the turnover, flaring the column ends.
            float axialReach = 1.3f;

            /// Axial extent of the swirl, in core heights.
            float swirlHeightFactor = 1.9f;

            /// Swirl cutoff radius, in core radii. Outside it there is only inflow, so distant
            /// trajectories run almost straight in.
            float swirlOuterRadius = 4.0f;

            /// Scales the whole field; changes traversal speed, never trajectory shape.
            float amplitude = 1.0f;
        };

        /// The core's shape and speed at one instant, all derived from tau.
        struct NavierStokesCoreScales
        {
            float radialExtent = 0.0f;   ///< tau^(1/2)
            float axialExtent = 0.0f;    ///< tau^(1/2-h)
            float slenderness = 0.0f;    ///< radial / axial, which is tau^h
            float swirlSpeed = 0.0f;     ///< tau^(-1/2-h)
            float radialSpeed = 0.0f;    ///< tau^(-1/2)
        };

        inline NavierStokesCoreScales navierStokesCoreScales(const NavierStokesCoreParams& params)
        {
            const float tau = std::max(params.tau, 1.0e-6f);
            const float h = std::clamp(params.h, 0.0f, 0.49f);

            NavierStokesCoreScales scales;
            scales.radialExtent = std::pow(tau, 0.5f);
            scales.axialExtent = std::pow(tau, 0.5f - h);
            scales.slenderness = scales.radialExtent / scales.axialExtent;
            scales.swirlSpeed = std::pow(tau, -0.5f - h);
            scales.radialSpeed = std::pow(tau, -0.5f);
            return scales;
        }

        /**
         * Samples the core field at a world position.
         *
         * Meridional flow comes from a Stokes stream function psi = S r^2 H(z) W(r), so it is
         * divergence-free whatever H and W are; the swirl is purely azimuthal and adds no divergence.
         */
        inline Vec3f navierStokesCoreField(const Vec3f& pos, const float /*time*/, const void* userData)
        {
            const auto* supplied = static_cast<const NavierStokesCoreParams*>(userData);
            const NavierStokesCoreParams p = supplied ? *supplied : NavierStokesCoreParams{};
            const NavierStokesCoreScales s = navierStokesCoreScales(p);

            const float h = std::clamp(p.h, 0.0f, 0.49f);
            const float lr = s.radialExtent;
            const float lz = s.axialExtent;

            // Cylindrical coordinates about +Y: height is y, radial plane is (x, z).
            const float z = pos[1];
            const float px = pos[0];
            const float pz = pos[2];
            const float r2 = px * px + pz * pz;
            const float r = std::sqrt(r2);

            // Meridional cell: inward spiral plus axial stretching.
            const float reach = std::max(p.axialReach, 0.05f);
            const float lzr = reach * lz;

            // Dividing out lr/lz puts the radial speed on tau^(-1/2) and the axial on tau^(-1/2-h);
            // the reach multiplies back in so stretching the cell does not slow the inflow.
            const float strain = reach * p.strain * s.radialSpeed / std::max(s.slenderness, 1.0e-6f);

            const float zn = z / lzr;
            const float axialShape = std::exp(-0.5f * zn * zn);
            const float hOfZ = zn * axialShape;
            const float dHdz = (1.0f - zn * zn) * axialShape / lzr;

            const float lw = std::max(p.meridionalWidth, 0.05f) * lr;
            const float radialEnvelope = std::exp(-0.5f * r2 / (lw * lw));

            const float ur = -strain * r * dHdz * radialEnvelope;
            const float uz = strain * hOfZ * radialEnvelope * (2.0f - r2 / (lw * lw));

            // Swirl: the bracket vanishes as r^2, cancelling the 1/r near the axis.
            const float swirlHeight = std::max(p.swirlHeightFactor, 0.05f) * lz;
            const float zs = z / swirlHeight;
            const float swirlAxial = std::exp(-0.5f * zs * zs);

            const float core = 1.0f - std::exp(-0.5f * r2 / (lr * lr));
            const float outerDecay = std::pow(1.0f + r2 / (lr * lr), -h);

            // Fourth power so the swirl is not already fading inside the profile it cuts off.
            const float cutRadius = std::max(p.swirlOuterRadius, 0.1f) * lr;
            const float rc2 = r2 / (cutRadius * cutRadius);
            const float outerCutoff = std::exp(-rc2 * rc2);

            // r / max(r^2, eps) instead of 1/r: finite on the axis where the naive quotient is 0/0.
            const float invR = r / std::max(r2, 1.0e-12f);
            const float uTheta =
                p.circulation * s.swirlSpeed * lr * invR * core * outerDecay * outerCutoff * swirlAxial;

            // Azimuthal unit for axis +Y is (ez, 0, -ex); the swirl is zero on the axis, so the degenerate direction is harmless.
            const float ex = r > 1.0e-9f ? px / r : 0.0f;
            const float ez = r > 1.0e-9f ? pz / r : 0.0f;

            return {
                p.amplitude * (ur * ex + uTheta * ez),
                p.amplitude * uz,
                p.amplitude * (ur * ez - uTheta * ex)
            };
        }

        inline AnalyticVectorField3D makeNavierStokesCore(const Domain3D& domain,
                                                          const NavierStokesCoreParams* params = nullptr)
        {
            AnalyticVectorField3D field;
            field.domain = domain;
            field.sampleFn = &navierStokesCoreField;
            field.userData = params;
            field.time = 0.0f;
            return field;
        }
    }
}
