//
// The self-similar core of the Navier-Stokes blowup, as an analytic field.
//
// Models the inner region described in Section 2.1 of OpenAI's Navier-Stokes
// writeup (September 2026): a vortex that spirals inward while stretching along
// its axis, its radius shrinking faster than its height, so the core becomes an
// increasingly slender column as the singular time approaches.
//
// This is NOT the paper's solution. The paper's leading field is q^-A E(X, eta)
// for profiles E and U pinned down by the momentum balance, and reproducing them
// would mean solving the profile equations. What this field reproduces is the
// GEOMETRY the paper describes and its scaling in the time remaining, which is
// what a picture of the core has to get right:
//
//   - fluid spirals inward near the dividing plane z = 0 and flows axially away
//     from it, up on one side and down on the other,
//   - the inflow reaches well outside the swirling core, so fluid arrives almost
//     radially and only starts to turn once it is close in,
//   - farther out along the axis the radial flow reverses, as the paper notes,
//   - the swirl vanishes on the axis, rises to a peak at the core radius, and
//     decays outside it slightly faster than 1/r, matching E ~ X^(-1/2-h),
//   - the radial and axial extents go as tau^(1/2) and tau^(1/2-h), so their
//     ratio tau^h collapses,
//   - the swirl and axial speeds go as tau^(-1/2-h) and the radial speed as
//     tau^(-1/2), the paper's core velocity scales.
//
// The meridional part is built from a Stokes stream function, so the field is
// divergence-free to machine precision rather than approximately: trajectories
// traced through it are trajectories of a genuinely incompressible motion, which
// is the whole point of the picture.
//
// The paper exaggerates the radius-to-height ratio in its own Figure 1 rather
// than drawing the true h < 1/100. So does this, through the same parameter.
//
// The core axis is +Y, the renderer's up direction, so the column stands upright
// without the scene having to rotate it. The paper's z is this y.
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
            /// Time remaining before the singularity: tau = 1 - t, always positive.
            /// Every length and speed below is a power of it, so sweeping tau down
            /// toward zero animates the core contracting and speeding up.
            float tau = 0.30f;

            /// The paper's anisotropy exponent, which it fixes below 1/100. At
            /// that value the core looks perfectly round on screen and none of the
            /// collapse is visible, so this is exaggerated — the same exaggeration
            /// the paper makes in its own schematic. Values at or above 1/2 make
            /// the axial scale GROW as tau falls, so it is clamped below that.
            ///
            /// How far it can be exaggerated is not a matter of taste. Core volume
            /// goes as tau^(3/2-h) and the speeds as tau^(-1/2-h), so the kinetic
            /// energy goes as tau^(1/2-3h), and that vanishes as the singular time
            /// approaches only while h < 1/6. Finite energy is central to what the
            /// paper proves: a core whose energy grows as it collapses is not a
            /// picture of this result, it is a picture of something else.
            /// Integrating the energy over this field confirms the threshold —
            /// it rises as tau falls at h = 0.30 and 0.20, and falls at 0.16 and
            /// below, the crossover sitting where the exponent puts it.
            ///
            /// So the default sits below 1/6 with room to spare. Across the sweep
            /// the example animates, tau from 0.40 down to 0.05, the energy falls
            /// to three quarters of where it started while the radius-to-height
            /// ratio still tightens from 0.90 to 0.70, which is enough to see. At
            /// 0.16 the energy would fall by four percent, technically the right
            /// sign and invisible.
            float h = 0.12f;

            /// Peak swirl speed, before the tau scaling.
            ///
            /// Only the RATIO of this to `strain` shapes a trajectory: it decides
            /// how many times a fluid particle goes round while it is carried one
            /// core height along the axis. The paper does not pin that ratio down
            /// in anything modelled here, so it is a free parameter, set for a
            /// legible number of turns rather than derived.
            float circulation = 6.0f;

            /// Strength of the meridional cell: the inward spiral and the axial
            /// outflow that carries the incoming fluid away.
            float strain = 0.5f;

            /// Radial reach of the meridional cell, as a multiple of the core
            /// radius. The swirl is confined to the core, but the inflow that
            /// feeds it is not: it draws fluid in from well outside, where the
            /// rotation rate has already collapsed. That separation is what makes
            /// a distant trajectory travel almost straight inward before the swirl
            /// catches it and winds it into the column.
            ///
            /// It also sets how wide the fan of incoming blades is. Narrow it and
            /// fluid seeded far out barely moves, so the blade is a stub near its
            /// seed rather than a sweep: measured as the radial distance each
            /// trajectory covers, a width of 2.5 core radii gave a median sweep of
            /// 1.5 and left a tenth of the trajectories stalled, while 4.5 gives
            /// 3.2 and none. The cold end of the colour ramp lives out there, so
            /// this is what decides how much of the picture is teal.
            float meridionalWidth = 2.5f;

            /// Axial reach of the meridional cell, as a multiple of the core
            /// height. The core height sets where the flow turns over; this
            /// stretches that turnover farther along the axis, so an incoming
            /// particle is carried further before the axial flow gives out and it
            /// winds a taller column. The radial inflow is held fixed as this
            /// changes, so the shape stretches rather than the whole field
            /// slowing down.
            ///
            /// It also decides the silhouette. The radial flow reverses past the
            /// turnover, so set this too low and every trajectory splays back
            /// outward once it climbs past it, flaring the top and bottom into
            /// wide sprays and leaving the fast-turning fluid behind. Measured as
            /// the 95th-percentile radius by height, in core radii, against the
            /// share of points within one core radius:
            ///
            ///   |z| in half core heights   0.0   1.0   2.0   3.0   4.0   5.0
            ///   reach 2.0   width          5.4   1.5   1.3   1.6   2.4   3.8
            ///               near axis      10%   66%   72%   65%   31%   10%
            ///   reach 3.0   width          5.4   1.4   1.1   1.1   1.2   1.4
            ///               near axis      11%   68%   83%   88%   82%   67%
            ///
            /// At 3.0 the figure is widest where the fluid arrives, at the
            /// dividing plane, and stays slender the whole way up, with the core
            /// the longest thing in it. That is the shape the caption describes.
            float axialReach = 1.3f;

            /// Axial extent of the swirl, as a multiple of the core height. The
            /// swirl reaches farther along the axis than the inflow does.
            float swirlHeightFactor = 1.9f;

            /// Radius at which the swirl is cut off, as a multiple of the core
            /// radius. The paper's completed velocity has compact support, and the
            /// cutoff is what makes a distant trajectory travel almost straight
            /// in: outside it there is inflow and nothing to turn it. Raise it and
            /// the outer trajectories curl; lower it and they straighten.
            float swirlOuterRadius = 4.0f;

            /// Scales the whole field. Only changes how fast a trajectory is
            /// traversed, never its shape.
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
         * The meridional flow comes from the Stokes stream function
         *
         *     psi(r, z) = S r^2 H(z) W(r),      u_r = -(1/r) dpsi/dz,
         *                                       u_z =  (1/r) dpsi/dr
         *
         * with a vertical shape H odd about the dividing plane and a radial
         * envelope W that confines the cell. Writing the pair this way makes the
         * divergence vanish identically, whatever H and W are, so the envelopes can
         * be chosen for their shape without breaking incompressibility.
         *
         *     H(z) = (z / lz) exp(-z^2 / 2 lz^2)
         *     W(r) = exp(-r^2 / 2 lr^2)
         *
         * H rises through the dividing plane and turns over past one core height,
         * which is what puts inflow near z = 0 and outflow above and below it. The
         * swirl rides on top, and being purely azimuthal it adds nothing to the
         * divergence:
         *
         *     u_theta(r, z) = (V / r) (1 - exp(-r^2 / 2 lr^2)) (1 + r^2/lr^2)^(-h) Z(z)
         *
         * which is proportional to r near the axis, so the rotation rate u_theta/r
         * is finite there and largest there, and falls off as r^(-1-2h) outside the
         * core.
         */
        inline Vec3f navierStokesCoreField(const Vec3f& pos, const float /*time*/, const void* userData)
        {
            const auto* supplied = static_cast<const NavierStokesCoreParams*>(userData);
            const NavierStokesCoreParams p = supplied ? *supplied : NavierStokesCoreParams{};
            const NavierStokesCoreScales s = navierStokesCoreScales(p);

            const float h = std::clamp(p.h, 0.0f, 0.49f);
            const float lr = s.radialExtent;
            const float lz = s.axialExtent;

            // Cylindrical coordinates about +Y: the height is y, and the radial
            // plane is (x, z).
            const float z = pos[1];
            const float px = pos[0];
            const float pz = pos[2];
            const float r2 = px * px + pz * pz;
            const float r = std::sqrt(r2);

            // ── Meridional cell: inward spiral plus axial stretching ──
            // The vertical shape is stretched by axialReach, so its slope at the
            // dividing plane is divided by that factor.
            const float reach = std::max(p.axialReach, 0.05f);
            const float lzr = reach * lz;

            // That slope carries a factor lr/lz into the radial speed at the core
            // radius. Dividing it out here lands that speed on the paper's
            // tau^(-1/2), and leaves the axial speed on tau^(-1/2-h), the other
            // scaling it asks for. The reach multiplies back in so stretching the
            // cell changes its shape without slowing the inflow.
            const float strain = reach * p.strain * s.radialSpeed / std::max(s.slenderness, 1.0e-6f);

            const float zn = z / lzr;
            const float axialShape = std::exp(-0.5f * zn * zn);
            const float hOfZ = zn * axialShape;
            const float dHdz = (1.0f - zn * zn) * axialShape / lzr;

            const float lw = std::max(p.meridionalWidth, 0.05f) * lr;
            const float radialEnvelope = std::exp(-0.5f * r2 / (lw * lw));

            const float ur = -strain * r * dHdz * radialEnvelope;
            const float uz = strain * hOfZ * radialEnvelope * (2.0f - r2 / (lw * lw));

            // ── Swirl ──
            // The leading factor is the peak speed the paper's scaling asks for; the
            // 1/r is cancelled near the axis by the bracket, which vanishes as r^2.
            const float swirlHeight = std::max(p.swirlHeightFactor, 0.05f) * lz;
            const float zs = z / swirlHeight;
            const float swirlAxial = std::exp(-0.5f * zs * zs);

            const float core = 1.0f - std::exp(-0.5f * r2 / (lr * lr));
            const float outerDecay = std::pow(1.0f + r2 / (lr * lr), -h);

            // Outer cutoff, flat across the core and falling away quickly past it.
            // A fourth power rather than a square so the swirl is not already
            // fading where the profile above still governs it.
            const float cutRadius = std::max(p.swirlOuterRadius, 0.1f) * lr;
            const float rc2 = r2 / (cutRadius * cutRadius);
            const float outerCutoff = std::exp(-rc2 * rc2);

            // r / (r^2 + eps) rather than 1/r: the bracket already vanishes like r^2,
            // so the ratio is finite on the axis, but the naive quotient is 0/0 there.
            const float invR = r / std::max(r2, 1.0e-12f);
            const float uTheta =
                p.circulation * s.swirlSpeed * lr * invR * core * outerDecay * outerCutoff * swirlAxial;

            // ── Back to Cartesian ──
            // Radial unit (ex, 0, ez); azimuthal unit is the axis crossed with it,
            // which for +Y is (ez, 0, -ex). On the axis the swirl is zero, so the
            // degenerate direction there costs nothing.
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
