// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Navier-Stokes blowup core scene: core field -> ring seeds -> RK4 trajectories -> StreamlineScene,
// coloured by rotation rate (log ramp) or axial escape. The field is traced once; because it is
// self-similar, every other tau is that trace turned and stretched in the vertex stage.
//
//   auto scene = vis::buildNavierStokesScene(engine.get(), device, params);
//   scene->setTau(tau);            // free: no retrace, no re-sweep
//   ... every frame:  scene->update();
//

#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>

#include "streamlineScene.h"
#include "../data/lineColorRamps.h"
#include "../algorithms/integralLineTracer3d.h"
#include "../generators/navierStokesCore3d.h"
#include "../types/seedSet3d.h"

#include "framework/engine.h"

namespace vis
{
    /// Field, seeding and trace parameters; drawing settings live in the base.
    struct NavierStokesSceneParams : StreamlineSceneParams
    {
        fieldGenerators3d::NavierStokesCoreParams coreParams{};

    /// Tubes by default; wide lines are built too so L can swap representation.
        NavierStokesSceneParams();

        // Seeding radii are in core radii, heights in core heights, so seeds follow the core.
        // Seeds stay off the dividing plane: it is invariant, so a seed on it never rises.
        int ringCount = 5;
        int seedsPerRing = 13;
        float seedRadiusMin = 1.5f;
        float seedRadiusMax = 5.0f;

        // Thin, even-count stack of sheets straddling the plane: inflow is strongest near it,
        // and no sheet lands exactly on the plane.
        int heightLayers = 4;
        float seedHeightMin = -0.20f;
        float seedHeightMax = 0.20f;

        /// Colour-ramp anchor radii in core radii (outer = coldest). Place them where the
        /// regions are, not at data extremes, so incoming blades clamp to one colour.
        float colorRadiusOuter = 2.5f;
        float colorRadiusInner = 0.6f;

        /// Tube radius in core radii, so the gauge holds as the core contracts.
        float tubeRadiusInCoreRadii = 0.026f;

        /// Colour by axial distance escaped instead of rotation rate.
        bool colorByAxialEscape = false;

        /// Axial ramp anchors in core heights; inner sits just past the seed sheets.
        float colorAxialInner = 0.25f;
        float colorAxialOuter = 2.6f;

        /// Height spread of the outermost ring relative to the innermost.
        float seedHeightOuterScale = 1.0f;

        /// Rotation between successive rings, in turns; avoids visible spokes.
        float ringTwist = 0.618f;

        // Trace domain in core radii/heights; trajectories leaving it stop.
        float domainRadius = 9.0f;
        float domainHeight = 7.0f;

        /// Integration step in core advective times (= tau), so trajectories keep
        /// their shape at every tau.
        float traceStepInCoreTimes = 0.0133f;

        // Forward only; longer traces just fan out at the ends.
        // `stepSize` is overwritten from `traceStepInCoreTimes`.
        IntegralLineTrace3DParams traceParams{
            .steps = 600,
            .stepSize = 0.004f,
            .direction = TraceDirection3D::Forward,
            .scheme = TraceIntegrationScheme3D::RK4,
            .normalizeSamples = false,
            .minVelocity = 1.0e-5f
        };
    };

    // The field is self-similar: in core units (R = r/tau^(1/2), Z = z/tau^(1/2-h), time in tau)
    // only the swirl remembers tau, dtheta/ds = tau^(-h) G(R, Z). So any tau is the reference
    // trace with theta += (curl - 1) * winding, and in core radii z stretched by curl.
    /// One instant of the collapse, relative to the instant the geometry holds.
    struct NavierStokesCollapse
    {
        float tau = 0.0f;
        float referenceTau = 0.0f;

        /// (tau/tauRef)^(-h): extra winding per unit angle, and axial stretch in core radii.
        float curl = 1.0f;

        /// Core radius relative to the reference, (tau/tauRef)^(1/2); the camera divides it out.
        float radiusFraction = 1.0f;

        /// Core speed relative to the reference, (tau/tauRef)^(-1/2-h).
        float speedFactor = 1.0f;

        /// Core kinetic energy relative to the reference, (tau/tauRef)^(1/2-3h);
        /// vanishes with tau only while h < 1/6.
        float energyFraction = 1.0f;
    };

    NavierStokesCollapse navierStokesCollapse(const float tau, const float referenceTau,
                                                     const float h);

    /// Angle each point has turned through since its seed. Core axis is +Y.
    LineScalarFn navierStokesWinding();

    /// Apply the collapse to traced lines on the CPU, matching the shader. Used for
    /// wide lines and for re-baking tubes so the depth prepass sees the drawn shape.
    LineSet3D navierStokesLinesAt(const LineSet3D& reference, const float curl);

    /// Collapse as an override of the `forward-vertex-local` hook (Slang) for the tube
    /// material; the shadow pass shares it.
    /// Inputs: uv1.x = accumulated winding angle, uv1.y = sweep radius, curl = displacement BIAS.
    /// Gotcha: borrows the displacement bias (displacement is off for this material); use the
    /// typed setter — the string setParameter form does not reach the shader, and the scale
    /// setter dirties the shader. Engine Slang matrices are row-major: `M * v` is `mul(v, M)`.
    const char* navierStokesCollapseVertexChunk();

    /// Rotation rate about the core axis (+Y).
    LineScalarFn navierStokesRotationRate();

    /// Rotation rate on the dividing plane at a radius in core radii. The colour range is
    /// pinned to this, not to traced quantiles, so colours do not shift during the collapse.
    float coreRotationRateAt(const float radiusInCoreRadii,
                                    const fieldGenerators3d::NavierStokesCoreParams& coreParams);

    /// Tube settings: rotation rate through the vortex ramp, tapered ends.
    TubeMeshParams navierStokesTubeParams();

    WideLineStyle navierStokesWideLineStyle();

    /// Axial-escape colouring for both representations; linear, unlike the log rate ramp.
    void applyAxialEscapeColoring(TubeMeshParams& tube, WideLineStyle& wide);

    /// Trace the core field and return the trajectories, in field coordinates
    /// (before the entity transform).
    LineSet3D traceNavierStokesCore(const NavierStokesSceneParams& params,
                                           const fieldGenerators3d::NavierStokesCoreParams* coreParams);

    /// Everything for a frame that needs no graphics device (trajectories and swept tubes),
    /// so the expensive half can run off the device thread.
    struct NavierStokesCoreFrame
    {
        fieldGenerators3d::NavierStokesCoreParams coreParams{};
        NavierStokesSceneParams params{};   ///< with the tau-derived values resolved
        LineSet3D lines;
        TubeMesh tubeMesh;                  ///< empty when tubes were not asked for

        /// Collapse already baked into this geometry; 1 for a fresh trace. Composes
        /// multiplicatively with the vertex stage's residual curl.
        float bakedCurl = 1.0f;

        [[nodiscard]] bool valid() const { return !lines.empty(); }
    };

    /// Resolve tau-dependent drawing params and sweep tubes. `axialStretch` is the
    /// stretch already folded into the lines (1 for a fresh trace). Colour anchors
    /// are in core units so colours survive the collapse.
    void sweepNavierStokesFrame(NavierStokesCoreFrame& frame,
                                       const NavierStokesSceneParams& params,
                                       const float axialStretch = 1.0f);

    /// Trace and sweep on the calling thread (no graphics device). Runs once;
    /// `params.coreParams.tau` becomes the reference tau.
    NavierStokesCoreFrame prepareNavierStokesFrame(const NavierStokesSceneParams& params);

    /// Fold a collapse into the geometry (a full sweep) so passes that bypass the tube
    /// vertex stage, like the depth prepass and AO, see the drawn shape. Do it when tau
    /// settles, not per frame. `residualCurl` is what the vertex stage supplies on top of
    /// `lines`; `totalCurl` is relative to the original trace.
    NavierStokesCoreFrame rebakeNavierStokesFrame(const NavierStokesSceneParams& params,
                                                         const LineSet3D& lines,
                                                         const float residualCurl,
                                                         const float totalCurl);

    class NavierStokesScene;

    std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        NavierStokesCoreFrame frame);

    /// Trajectories plus requested representations. Owns a stable copy of the core
    /// params because the field samples them through a pointer.
    class NavierStokesScene
    {
    public:
        [[nodiscard]] StreamlineScene* scene() const { return _scene.get(); }
        [[nodiscard]] const fieldGenerators3d::NavierStokesCoreParams& coreParams() const { return *_coreParams; }
        [[nodiscard]] fieldGenerators3d::NavierStokesCoreScales scales() const
        {
            return fieldGenerators3d::navierStokesCoreScales(*_coreParams);
        }

        /// The tau the field was traced at; colour and tube gauge stay anchored to it.
        [[nodiscard]] float referenceTau() const { return _coreParams->tau; }

        [[nodiscard]] const NavierStokesCollapse& collapse() const { return _collapse; }

        /// Part of the collapse supplied by the vertex stage rather than the mesh.
        [[nodiscard]] float residualCurl() const
        {
            return _collapse.curl / std::max(_bakedCurl, 1.0e-6f);
        }

        /// Costs one uniform write (no retrace or re-sweep). Wide lines are rebuilt on
        /// the CPU in `update`, and only while they are on screen.
        void setTau(const float tau)
        {
            _collapse = navierStokesCollapse(tau, _coreParams->tau, _coreParams->h);

            if (auto* material = _scene->tubeMaterial()) {
                material->setDisplacementBias(residualCurl());
            }
            _wideLinesStale = true;
        }

        /// True while the vertex stage moves the mesh, so passes bypassing it (depth
        /// prepass, AO) see the wrong shape. Hold tau at the reference or re-bake.
        [[nodiscard]] bool geometryIsStale() const
        {
            return std::abs(residualCurl() - 1.0f) > 1.0e-4f;
        }

        /// Half column height and swept radius, in field units. Measured once from the
        /// traced points; the collapse only stretches the height.
        [[nodiscard]] std::pair<float, float> tracedExtent() const
        {
            return {_baseExtent.first * residualCurl(), _baseExtent.second};
        }

        /// Bring anything deferred up to date. Cheap when nothing changed.
        void update()
        {
            if (_wideLinesStale &&
                _scene->representation() == LineRepresentation::WideLines) {
                _scene->rebuildWideLines(navierStokesLinesAt(_scene->lines(), residualCurl()));
                _wideLinesStale = false;
            }
            _scene->update();
        }

    private:
        friend std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
            visutwin::canvas::Engine*, std::shared_ptr<visutwin::canvas::GraphicsDevice>,
            NavierStokesCoreFrame);

        std::unique_ptr<fieldGenerators3d::NavierStokesCoreParams> _coreParams;
        std::unique_ptr<StreamlineScene> _scene;
        /// Half-height and radius of the stored geometry, before the collapse.
        static std::pair<float, float> measureExtent(const LineSet3D& lines,
                                                     const float quantile = 0.97f)
        {
            std::vector<float> heights;
            std::vector<float> radii;
            for (const auto& line : lines.lines) {
                for (size_t i = 0; i < line.size(); i += 4) {
                    const auto& p = line.vertices[i].position;
                    heights.push_back(std::abs(p[1]));
                    radii.push_back(std::sqrt(p[0] * p[0] + p[2] * p[2]));
                }
            }
            if (heights.empty()) {
                return {0.0f, 0.0f};
            }

            // High quantile: a few trajectories ride the axis far past the rest.
            const auto pick = [quantile](std::vector<float>& values) {
                const auto index = static_cast<size_t>(
                    static_cast<float>(values.size() - 1) * std::clamp(quantile, 0.0f, 1.0f));
                std::nth_element(values.begin(), values.begin() + index, values.end());
                return values[index];
            };
            return {pick(heights), pick(radii)};
        }

        NavierStokesCollapse _collapse{};
        std::pair<float, float> _baseExtent{0.0f, 0.0f};
        float _bakedCurl = 1.0f;
        bool _wideLinesStale = true;
    };

    /// Upload a prepared frame and attach it to the scene. Must run on the thread
    /// that owns the graphics device.
    std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        NavierStokesCoreFrame frame);

    /// Trace the core once and build whichever representations the params ask for,
    /// all on the calling thread. Returns null when the trace yields nothing.
    std::unique_ptr<NavierStokesScene> buildNavierStokesScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        const NavierStokesSceneParams& params = NavierStokesSceneParams{});
}
