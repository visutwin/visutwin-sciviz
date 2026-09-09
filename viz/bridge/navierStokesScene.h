//
// Navier-Stokes blowup core visualization scene.
//
//   Core field -> ring seeds -> RK4 trajectories -> StreamlineScene
//
// Draws the picture the OpenAI writeup puts at the head of its Navier-Stokes
// post: a snapshot of local incompressible motion, trajectories spiralling
// inward and stretching along the axis, coloured by how fast the fluid is
// turning rather than how fast it is moving. Orange is faster angular rotation,
// teal slower, and because the rate falls off steeply with radius the ramp has
// to be logarithmic to show anything but the core.
//
// Seeds are placed on rings whose radii and heights are measured in core radii
// and core heights, so lowering tau contracts the seeding along with the core
// and the picture stays framed as the singularity approaches.
//
// Usage:
//   auto scene = vis::buildNavierStokesScene(engine.get(), device, params);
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
    /// Parameters controlling the core visualization: the field, the seeding and
    /// the trace here, everything about drawing the result in the base.
    struct NavierStokesSceneParams : StreamlineSceneParams
    {
        fieldGenerators3d::NavierStokesCoreParams coreParams{};

        /// Tubes carry the figure by default: shaded, tapered, and read as solid
        /// objects. The wide lines are built too, so L can swap to the cheap
        /// representation of the same trajectories.
        NavierStokesSceneParams();

        // ── Seeding ──
        // Radii are in core radii, heights in core heights, so the seed cloud
        // follows the core as it contracts.
        // Seeds sit out where the flow is still nearly radial, in two thin sheets
        // just off the dividing plane. The plane itself is invariant — the axial
        // velocity vanishes on it — so a seed placed exactly there would circle
        // forever without ever rising into the column.
        int ringCount = 5;
        int seedsPerRing = 13;
        float seedRadiusMin = 1.5f;
        float seedRadiusMax = 5.0f;

        // A thin stack of sheets, close to the dividing plane and straddling it.
        //
        // Close, because the radial inflow is strongest there and falls away with
        // height: a seed released a full core height up is carried along the axis
        // before it can spiral in, and never reaches the fast-turning core at all.
        // Measured over the traced points, seeding at one core height put nothing
        // inside one core radius; at a fifth of one, an eighth of the samples get
        // there.
        //
        // Several sheets rather than one each side, because the plane is
        // impermeable — fluid above only rises, fluid below only sinks — and two
        // lone families read as two separate objects meeting at a waist. A spread
        // of entry heights fills the column continuously without changing the
        // physics that separates them. The count is even so no sheet lands on the
        // plane itself, where a trajectory would circle in it forever.
        int heightLayers = 4;
        float seedHeightMin = -0.20f;
        float seedHeightMax = 0.20f;

        /// Radii, in core radii, that anchor the two ends of the colour ramp: the
        /// outer one is the coldest colour and the inner one the warmest.
        ///
        /// Set these to where the picture's three regions actually are, not to the
        /// extremes of the data. Everything outside the outer radius clamps to the
        /// cold end, which is what makes the incoming blades read as one colour
        /// along their length rather than fading through blue as they approach.
        /// Anchor it out at the seeding radius instead and the ramp spends most of
        /// its range on the approach, leaving the blades blue and the distinction
        /// the caption draws invisible.
        float colorRadiusOuter = 2.5f;
        float colorRadiusInner = 0.6f;

        /// Tube radius, as a fraction of the core radius. Held in core units so a
        /// tube keeps its gauge relative to the structure as tau falls; a radius
        /// fixed in world units would thin away to nothing as the core contracts.
        float tubeRadiusInCoreRadii = 0.026f;

        /// How much of the height spread the OUTERMOST ring gets, as a fraction
        /// of what the innermost gets. The inflow that feeds the core arrives
        /// along the dividing plane, so the blades belong in a thin band at the
        /// equator; only fluid already inside the column is spread through its
        /// height. Give every ring the same spread and the fan smears over the
        /// whole column instead of fanning out of its middle.
        float seedHeightOuterScale = 1.0f;

        /// Rotation between successive rings, in turns. An irrational-ish value
        /// keeps rings from stacking into visible spokes.
        float ringTwist = 0.618f;

        // ── Trace domain ──
        // Also in core radii and core heights. Trajectories that leave it stop.
        float domainRadius = 9.0f;
        float domainHeight = 7.0f;

        /// Integration step, in units of the core's own advective time. That time
        /// is the core radius over the radial speed, which for this field is
        /// exactly tau: the core evolves on the timescale of the time it has left.
        /// Stepping in those units keeps a trajectory the same shape at every tau.
        /// A step fixed in absolute time would wind the same trajectory tighter
        /// and tighter as the collapse accelerates, until the picture is a solid
        /// shell of overlapping tubes.
        float traceStepInCoreTimes = 0.0133f;

        // Forward only, and just long enough. A trajectory has to travel in from
        // the outer seeding radius, get caught by the swirl, and wind its way up
        // or down the column; past that it is carried back out and fans away at
        // the ends, which buys nothing and hides the column behind it. Measured
        // over the traced points, six hundred steps reaches the same innermost
        // radius as eighteen hundred, with a third of the samples inside one core
        // radius instead of a ninth, and no fan-out at all. Tracing backwards as
        // well would only add the mirror of a journey the picture already shows.
        // `stepSize` here is overwritten from `traceStepInCoreTimes`.
        IntegralLineTrace3DParams traceParams{
            .steps = 600,
            .stepSize = 0.004f,
            .direction = TraceDirection3D::Forward,
            .scheme = TraceIntegrationScheme3D::RK4,
            .normalizeSamples = false,
            .minVelocity = 1.0e-5f
        };
    };

    /// The core axis is +Y, matching the field generator, so this is the scalar
    /// the caption is about: how fast the fluid is turning, not how fast it moves.
    inline LineScalarFn navierStokesRotationRate()
    {
        return lineScalars::angularRate({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    }

    /// Rotation rate on the dividing plane at a radius given in core radii.
    ///
    /// The colour range is pinned to this rather than taken from whatever was
    /// traced. Two reasons. A quantile of the traced points is a property of the
    /// seeding, so the same radius could come out teal in one frame and blue in
    /// the next; and during the collapse the range would be re-derived every
    /// frame, so a trajectory would change colour while standing still. Anchored
    /// to the field, colour means one radius and keeps meaning it.
    inline float coreRotationRateAt(const float radiusInCoreRadii,
                                    const fieldGenerators3d::NavierStokesCoreParams& coreParams)
    {
        const float lr = fieldGenerators3d::navierStokesCoreScales(coreParams).radialExtent;
        const float r = std::max(radiusInCoreRadii, 1.0e-4f) * lr;

        // On the +X axis the azimuthal direction is -Z, so the swirl is the third
        // component and the rate is that over the radius.
        const Vec3f v = fieldGenerators3d::navierStokesCoreField({r, 0.0f, 0.0f}, 0.0f, &coreParams);
        return std::abs(v[2]) / r;
    }

    /// Tube settings for the figure: rotation rate through the vortex ramp, and a
    /// taper so each trajectory ends in a point rather than a cut-off cylinder.
    inline TubeMeshParams navierStokesTubeParams()
    {
        TubeMeshParams tube;
        tube.radius = 0.014f;
        tube.segments = 10;
        tube.capEnds = false;
        tube.endTaper = 0.14f;
        tube.transferFn = colorRamps::vortexRate();
        tube.scalarFn = navierStokesRotationRate();
        tube.scalarRange.logScalar = true;
        return tube;
    }

    /// The wide-line equivalent, for the cheaper representation of the same thing.
    inline WideLineStyle navierStokesWideLineStyle()
    {
        return WideLineStyle{
            .minWidth = 1.0f,
            .maxWidth = 5.5f,
            .cap = visutwin::canvas::LineCap::Round,
            .join = visutwin::canvas::LineJoin::Round,
            .range = {.logScalar = true},
            .pointStride = 2,
            .colorMap = lineColorMaps::vortexRate(),
            .scalar = navierStokesRotationRate()
        };
    }

    inline NavierStokesSceneParams::NavierStokesSceneParams()
    {
        tubeParams = navierStokesTubeParams();
        wideLineStyle = navierStokesWideLineStyle();
        materialParams.metalness = 0.0f;
        materialParams.gloss = 0.82f;
        buildTubes = true;
        buildWideLines = true;
        initialRepresentation = LineRepresentation::Tubes;
        scale = 6.0f;
    }

    /// Trace the core field and return the trajectories, in field coordinates
    /// (before the entity transform).
    inline LineSet3D traceNavierStokesCore(const NavierStokesSceneParams& params,
                                           const fieldGenerators3d::NavierStokesCoreParams* coreParams)
    {
        using namespace fieldGenerators3d;

        const NavierStokesCoreScales scales = navierStokesCoreScales(*coreParams);
        const float lr = scales.radialExtent;
        const float lz = scales.axialExtent;

        const Domain3D domain{
            {-params.domainRadius * lr, -params.domainHeight * lz, -params.domainRadius * lr},
            { params.domainRadius * lr,  params.domainHeight * lz,  params.domainRadius * lr}
        };

        const AnalyticVectorField3D field = makeNavierStokesCore(domain, coreParams);

        // ── Ring seeds ──
        SeedSet3D seeds;
        seeds.space = SeedSpace3D::World;

        const int rings = std::max(params.ringCount, 1);
        const int perRing = std::max(params.seedsPerRing, 1);
        const int layers = std::max(params.heightLayers, 1);
        seeds.positions.reserve(static_cast<size_t>(rings) * perRing * layers);

        constexpr float twoPi = 2.0f * std::numbers::pi_v<float>;
        int ringIndex = 0;

        for (int layer = 0; layer < layers; ++layer) {
            const float ht = layers == 1
                ? 0.5f
                : static_cast<float>(layer) / static_cast<float>(layers - 1);
            const float heightOffset =
                (params.seedHeightMin + (params.seedHeightMax - params.seedHeightMin) * ht) * lz;

            for (int ring = 0; ring < rings; ++ring) {
                // Spread the rings geometrically: the rotation rate falls off like
                // a power of the radius, so equal steps in radius would crowd every
                // seed into the slow outside.
                const float rt = rings == 1
                    ? 0.0f
                    : static_cast<float>(ring) / static_cast<float>(rings - 1);
                const float radius = lr * params.seedRadiusMin
                    * std::pow(params.seedRadiusMax / std::max(params.seedRadiusMin, 1.0e-3f), rt);

                // Squeeze the height spread towards the plane as the ring widens.
                const float heightScale =
                    1.0f + (std::clamp(params.seedHeightOuterScale, 0.0f, 1.0f) - 1.0f) * rt;
                float z = heightOffset * heightScale;

                // The dividing plane is invariant: the axial velocity vanishes on
                // it, so a seed placed there circles in it forever and draws a
                // flat disc instead of a trajectory. An odd layer count over a
                // symmetric range puts one sheet exactly there, and the squeeze
                // above pulls the outer rings towards it, so nudge anything that
                // lands on it rather than relying on the caller to avoid it.
                const float minOffset = 0.03f * lz;
                if (std::abs(z) < minOffset) {
                    z = minOffset;
                }

                const float phase = twoPi * params.ringTwist * static_cast<float>(ringIndex++);
                for (int i = 0; i < perRing; ++i) {
                    const float angle = phase + twoPi * static_cast<float>(i) / static_cast<float>(perRing);
                    seeds.positions.push_back({radius * std::cos(angle), z, radius * std::sin(angle)});
                }
            }
        }

        IntegralLineTrace3DParams traceParams = params.traceParams;
        traceParams.stepSize = params.traceStepInCoreTimes * std::max(coreParams->tau, 1.0e-6f);

        IntegralLineTracer3D tracer;
        LineSet3D lines = tracer.trace(field, seeds, traceParams);

        size_t totalVerts = 0;
        for (const auto& line : lines.lines) {
            totalVerts += line.size();
        }
        // Debug rather than info: the collapse animation retraces every frame, and
        // a line per frame buries everything else.
        spdlog::debug("[NavierStokes] tau={:.3f} h={:.3f}  core radius {:.4f}, height {:.4f}, ratio {:.3f}",
            coreParams->tau, coreParams->h, lr, lz, scales.slenderness);
        spdlog::debug("[NavierStokes] Seeds: {}, trajectories: {}, vertices: {}, maxSpeed: {:.3f}",
            seeds.positions.size(), lines.lines.size(), totalVerts, lines.maxSpeed());

        return lines;
    }

    /**
     * Everything a frame of the core needs that can be computed without a
     * graphics device: the trajectories, and the tube mesh swept from them.
     *
     * The split exists so the expensive half can run somewhere other than the
     * thread that owns the device. Tracing and sweeping are most of the cost of a
     * frame and touch no GPU resource; only the upload does.
     */
    struct NavierStokesCoreFrame
    {
        fieldGenerators3d::NavierStokesCoreParams coreParams{};
        NavierStokesSceneParams params{};   ///< with the tau-derived values resolved
        LineSet3D lines;
        TubeMesh tubeMesh;                  ///< empty when tubes were not asked for

        [[nodiscard]] bool valid() const { return !lines.empty(); }
    };

    /// Trace the core and sweep its tubes on the calling thread. Touches no
    /// graphics device, so a worker can run this while the main thread draws.
    inline NavierStokesCoreFrame prepareNavierStokesFrame(const NavierStokesSceneParams& params)
    {
        NavierStokesCoreFrame frame;
        frame.coreParams = params.coreParams;
        frame.params = params;

        // The field reads its parameters through a pointer, so it has to be the
        // frame's own copy: the caller's may be gone by the time this returns.
        frame.lines = traceNavierStokesCore(params, &frame.coreParams);
        if (!frame.valid()) {
            return frame;
        }

        const auto scales = fieldGenerators3d::navierStokesCoreScales(frame.coreParams);
        frame.params.tubeParams.radius = params.tubeRadiusInCoreRadii * scales.radialExtent;

        const float rateOuter = coreRotationRateAt(params.colorRadiusOuter, frame.coreParams);
        const float rateInner = coreRotationRateAt(params.colorRadiusInner, frame.coreParams);
        frame.params.tubeParams.scalarRange.scalarMin = rateOuter;
        frame.params.tubeParams.scalarRange.scalarMax = rateInner;
        frame.params.wideLineStyle.range.scalarMin = rateOuter;
        frame.params.wideLineStyle.range.scalarMax = rateInner;

        if (frame.params.buildTubes) {
            frame.tubeMesh = generateStreamlineTubeMesh(frame.lines, frame.params);
        }
        return frame;
    }

    class NavierStokesScene;

    inline std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        NavierStokesCoreFrame frame);

    /**
     * The core scene: the trajectories plus whichever representations were asked
     * for, and the core parameters they were traced from.
     *
     * The field samples its parameters through a pointer, so the scene owns a
     * stable copy of them rather than letting a caller's temporary go out from
     * under the tracer.
     */
    class NavierStokesScene
    {
    public:
        [[nodiscard]] StreamlineScene* scene() const { return _scene.get(); }
        [[nodiscard]] const fieldGenerators3d::NavierStokesCoreParams& coreParams() const { return *_coreParams; }
        [[nodiscard]] fieldGenerators3d::NavierStokesCoreScales scales() const
        {
            return fieldGenerators3d::navierStokesCoreScales(*_coreParams);
        }

        /// Extent the trajectories actually occupy, in field units: half the
        /// column's height, and the radius of the disc they sweep. Measured from
        /// the traced points rather than predicted from the scales, because how
        /// far a particle rides the axial flow past the turnover depends on the
        /// trace length as much as on the field.
        [[nodiscard]] std::pair<float, float> tracedExtent(const float quantile = 0.97f) const
        {
            std::vector<float> heights;
            std::vector<float> radii;
            for (const auto& line : _scene->lines().lines) {
                for (size_t i = 0; i < line.size(); i += 4) {
                    const auto& p = line.vertices[i].position;
                    heights.push_back(std::abs(p[1]));
                    radii.push_back(std::sqrt(p[0] * p[0] + p[2] * p[2]));
                }
            }
            if (heights.empty()) {
                return {0.0f, 0.0f};
            }

            // A handful of trajectories ride the axis much further than the rest.
            // Framing on the outright maximum shrinks the structure to the middle
            // of the screen to make room for them, so take a high quantile of each.
            const auto pick = [quantile](std::vector<float>& values) {
                const auto index = static_cast<size_t>(
                    static_cast<float>(values.size() - 1) * std::clamp(quantile, 0.0f, 1.0f));
                std::nth_element(values.begin(), values.begin() + index, values.end());
                return values[index];
            };
            return {pick(heights), pick(radii)};
        }

    private:
        friend std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
            visutwin::canvas::Engine*, std::shared_ptr<visutwin::canvas::GraphicsDevice>,
            NavierStokesCoreFrame);

        std::unique_ptr<fieldGenerators3d::NavierStokesCoreParams> _coreParams;
        std::unique_ptr<StreamlineScene> _scene;
    };

    /// Upload a prepared frame and attach it to the scene. Must run on the thread
    /// that owns the graphics device.
    inline std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        NavierStokesCoreFrame frame)
    {
        if (!frame.valid()) {
            spdlog::warn("[NavierStokes] No trajectories to upload");
            return nullptr;
        }

        auto owned = std::unique_ptr<NavierStokesScene>(new NavierStokesScene());
        owned->_coreParams =
            std::make_unique<fieldGenerators3d::NavierStokesCoreParams>(frame.coreParams);
        owned->_scene = buildStreamlineScene(engine, std::move(device),
            std::move(frame.lines), std::move(frame.tubeMesh), frame.params);
        if (!owned->_scene) {
            return nullptr;
        }
        return owned;
    }

    /// Trace the core once and build whichever representations the params ask for,
    /// all on the calling thread. Returns null when the trace yields nothing.
    inline std::unique_ptr<NavierStokesScene> buildNavierStokesScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        const NavierStokesSceneParams& params = NavierStokesSceneParams{})
    {
        spdlog::info("[NavierStokes] Generating blowup core visualization...");
        return uploadNavierStokesFrame(engine, std::move(device), prepareNavierStokesFrame(params));
    }
}
