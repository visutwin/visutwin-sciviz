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
// to be logarithmic to show anything but the core. Colouring by how far the
// fluid has escaped along the axis instead is the other way to read the same
// figure, and the one that separates the two halves of the motion by eye.
//
// Seeds are placed on rings whose radii and heights are measured in core radii
// and core heights, so lowering tau contracts the seeding along with the core
// and the picture stays framed as the singularity approaches.
//
// THE FIELD IS TRACED ONCE. Every other instant of it is that trace under a
// turn and a stretch, because the field is exactly self-similar; the collapse
// is therefore a uniform the vertex stage reads, not a reason to integrate the
// field again. `NavierStokesCollapse` below derives the whole of it from tau,
// and the long comment there says why the two numbers are enough.
//
// What that leaves is a picture with no size of its own. The core radius is
// divided out — it is what the camera would be zooming by — so the figure keeps
// its scale on screen while the column grows slender inside it, and the radius
// the picture cannot show is a number to read off instead.
//
// Usage:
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

        /// Colour the tubes by how far along the axis the fluid has escaped,
        /// rather than by how fast it is turning. Teal where it arrives, in the
        /// disc around the dividing plane, warm where it leaves along the column.
        ///
        /// Both answer the caption. Rotation rate says where the fast-turning core
        /// is; this says which half of the motion a trajectory is in, so the
        /// inward spiral and the axial escape separate by colour instead of having
        /// to be read out of the shape.
        bool colorByAxialEscape = false;

        /// Axial distances, in core heights, anchoring the two ends of the axial
        /// ramp. The inner one is where the warm end starts, so it belongs just
        /// off the dividing plane rather than at zero: seeds straddle the plane
        /// within a fifth of a core height, and starting the ramp below that would
        /// colour the arriving fluid as though it had already left.
        float colorAxialInner = 0.25f;
        float colorAxialOuter = 2.6f;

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

    // ── The collapse, as a transform ────────────────────────────────────
    //
    // Tracing the field again at every tau is not wrong, only wasteful: the field
    // is exactly self-similar, so one trace determines them all.
    //
    // Write the motion in the core's own units, R = r / tau^(1/2) and
    // Z = z / tau^(1/2-h), and measure time in units of tau, which is the core's
    // advective time. In those variables the meridional motion loses every trace
    // of tau — dR/ds and dZ/ds are the same functions at every instant — and the
    // only thing left that remembers it is how fast the fluid turns:
    //
    //     dtheta/ds = tau^(-h) * G(R, Z)
    //
    // So a trajectory at one tau is a trajectory at any other, wound more or less
    // tightly. Against a trace at a reference tau, with `curl` = (tau/tauRef)^(-h),
    // the trajectory at tau is
    //
    //     theta -> theta + (curl - 1) * winding,      Z -> Z,      R -> R,
    //
    // where `winding` is the angle that point had already turned through. Measured
    // in core radii — the frame a camera holding the core at constant size works
    // in — the axial coordinate then carries the whole of the remaining change:
    // z / tau^(1/2) grows by exactly `curl`. Two numbers, both the same one.
    //
    // Checked against independent traces from tau = 0.3 down to 1e-6, where curl
    // reaches 4.5: the transformed reference and the fresh trace agree to five
    // parts in a hundred thousand of the figure's own size, which is the
    // integrator's noise and not a difference in shape.

    /// One instant of the collapse, relative to the instant the geometry holds.
    struct NavierStokesCollapse
    {
        float tau = 0.0f;
        float referenceTau = 0.0f;

        /// (tau/tauRef)^(-h). Extra winding per unit of accumulated angle, and,
        /// in core radii, the factor the column stretches along its axis by.
        /// One when nothing has to move.
        float curl = 1.0f;

        /// Core radius as a fraction of the reference, (tau/tauRef)^(1/2). This is
        /// the number the figure cannot show, because the camera divides it out.
        float radiusFraction = 1.0f;

        /// Core speeds against the reference, (tau/tauRef)^(-1/2-h). Rises without
        /// bound as tau falls, which is the whole claim.
        float speedFactor = 1.0f;

        /// Kinetic energy in the core against the reference. Volume goes as
        /// tau^(3/2-h) and speed squared as tau^(-1-2h), so this is
        /// (tau/tauRef)^(1/2-3h) — which vanishes with tau only while h < 1/6.
        /// That is the other half of the claim, and the reason h is not free.
        float energyFraction = 1.0f;
    };

    inline NavierStokesCollapse navierStokesCollapse(const float tau, const float referenceTau,
                                                     const float h)
    {
        const float safeTau = std::max(tau, 1.0e-12f);
        const float safeRef = std::max(referenceTau, 1.0e-12f);
        const float clampedH = std::clamp(h, 0.0f, 0.49f);
        const float ratio = safeTau / safeRef;

        NavierStokesCollapse collapse;
        collapse.tau = safeTau;
        collapse.referenceTau = safeRef;
        collapse.curl = std::pow(ratio, -clampedH);
        collapse.radiusFraction = std::sqrt(ratio);
        collapse.speedFactor = std::pow(ratio, -0.5f - clampedH);
        collapse.energyFraction = std::pow(ratio, 0.5f - 3.0f * clampedH);
        return collapse;
    }

    /// The angle each point has turned through since its seed, which is what the
    /// transform above scales. The core axis is +Y, matching the field generator.
    inline LineScalarFn navierStokesWinding()
    {
        return lineScalars::windingAngle({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    }

    /// Apply the collapse to traced lines on the CPU, in the same convention the
    /// shader below uses.
    ///
    /// The tubes do this on the GPU and never need it. Two things still do: the
    /// wide lines, which are built from the points rather than swept from them and
    /// have no vertex stage of their own to put it in, and re-baking the tubes
    /// when tau settles, which folds the transform back into the geometry so that
    /// everything reading the mesh — the depth prepass most of all — sees the
    /// shape that is actually on screen.
    inline LineSet3D navierStokesLinesAt(const LineSet3D& reference, const float curl)
    {
        LineSet3D moved = reference;
        auto winding = navierStokesWinding();

        for (size_t l = 0; l < moved.lines.size(); ++l) {
            const auto& source = reference.lines[l];
            auto& line = moved.lines[l];
            for (size_t i = 0; i < line.size(); ++i) {
                const float angle = (curl - 1.0f) * winding(source, i);
                const float ca = std::cos(angle);
                const float sa = std::sin(angle);

                auto& p = line.vertices[i].position;
                const float x = p[0], z = p[2];
                p = {x * ca - z * sa, p[1] * curl, x * sa + z * ca};

                // The velocity turns with the point and grows with it. Only its
                // direction is read downstream — the speed colouring is anchored
                // to the field, not to the trace — so the tau scaling in front is
                // left off and the rotation is all that matters.
                auto& v = line.vertices[i].velocity;
                const float vx = v[0], vz = v[2];
                v = {vx * ca - vz * sa, v[1] * curl, vx * sa + vz * ca};
            }
        }
        return moved;
    }

    /// The vertex stage that does the collapse, as an override of the engine's
    /// `forward-vertex` chunk for the tube material alone.
    ///
    /// Inputs it needs beyond the standard ones:
    ///   uv1.x  the angle this ring's trajectory had turned through
    ///   uv1.y  the radius the ring was swept at
    ///   curl   arrives as the material's displacement BIAS
    ///
    /// The uniform is a borrowed one. The engine has no general per-material
    /// scalar, and displacement is off for this material, so its bias is a float
    /// that reaches the vertex stage and nothing else wants. The cost of borrowing
    /// it is that turning displacement on for this material would silently mean
    /// something else.
    ///
    /// Bias rather than scale, for two reasons. The scale's typed setter also
    /// raises the material's shader-dirty flag, which would invite a recompile on
    /// a value that changes every frame; and setting either through the string
    /// parameter form — `setParameter("material_displacementScale", ...)` — was
    /// measured NOT to reach the shader at all, while the typed setter does. So
    /// this writes it the typed way and reads `.z`.
    ///
    /// Only the plain vertex path is written here. This material draws one
    /// non-instanced, unskinned mesh, and a chunk that covered the other paths
    /// would be four copies of the engine's own file to keep in step for branches
    /// that cannot be reached.
    inline const char* navierStokesCollapseVertexChunkMsl()
    {
        return R"MSL(
vertex RasterizerData VT_VERTEX_ENTRY(VertexData v [[stage_in]],
                                      constant SceneData &scene [[buffer(1)]],
                                      constant ModelData &model [[buffer(2)]],
                                      constant MaterialData &material [[buffer(3)]])
{
    RasterizerData rd;

    const float curl = max(material.detailDisplacementParams.z, 1.0e-6);
    const float angle = (curl - 1.0) * v.uv1.x;
    const float ca = cos(angle);
    const float sa = sin(angle);

    // The core axis is +y, so the turning happens in the xz plane. Columns, and
    // the same sense the winding was accumulated in: x turns toward z.
    const float3x3 turn = float3x3(float3(ca, 0.0, sa),
                                   float3(0.0, 1.0, 0.0),
                                   float3(-sa, 0.0, ca));

    // Split the trajectory from the tube drawn around it. uv1.y is the radius the
    // ring was swept at and the normal is the direction it was swept along, so the
    // trajectory point is one step back along the normal.
    //
    // Only the trajectory is stretched. The tube is a gauge for seeing the curve,
    // not part of the flow, and stretching it would flatten a tube lying in the
    // dividing plane into a ribbon while leaving one standing along the axis
    // round — an anisotropy in the drawing, reading as one in the field.
    //
    // What the split does NOT correct is the cross-section's aim: it stays
    // perpendicular to the curve as traced, and the stretch tilts the curve out
    // from under it. That widens an oblique tube by one over the cosine of the
    // tilt, which at the curl of four this figure reaches is at most about a
    // tenth, and nothing at the two places the eye checks — along the column and
    // in the plane — where the curve tilts not at all.
    const float3 offset = v.uv1.y * v.normal;
    float3 curve = turn * (v.position - offset);
    curve.y *= curl;

    const float3 localNormal = turn * v.normal;
    const float3 localPos = curve + v.uv1.y * localNormal;

    float4 world = model.modelMatrix * float4(localPos, 1.0);
    float4 clip = scene.projViewMatrix * world;
    clip.z = 0.5 * (clip.z + clip.w);

    rd.position = clip;
    rd.worldPos = world.xyz;
    rd.worldNormal = normalize((model.normalMatrix * float4(localNormal, 0.0)).xyz);
    const float3 tangentWorld = normalize((model.normalMatrix * float4(turn * v.tangent.xyz, 0.0)).xyz);
    rd.worldTangent = float4(tangentWorld, v.tangent.w);
    rd.uv0 = v.uv0;
    rd.uv1 = v.uv1;

#if VT_FEATURE_VERTEX_COLORS
    rd.vertexColor = float4(pow(max(v.color.rgb, float3(0.0)), float3(2.2)), v.color.a);
#endif
#if VT_FEATURE_POINT_SIZE
    rd.pointSize = 3.0;
#endif
    return rd;
}
)MSL";
    }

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

        // Every ring carries the angle its trajectory had turned through, which
        // is what the vertex stage scales to put the figure at another tau.
        // Without it the tubes draw one instant and nothing else.
        tube.auxScalarFn = navierStokesWinding();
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

    /// The axial-escape colouring, for both representations: linear in distance
    /// from the dividing plane, so the ramp reads as a height rather than as a
    /// rate. The rate ramp has to be logarithmic because a rate near a singularity
    /// covers decades; a distance does not, and taking its logarithm would only
    /// crowd the column's whole length into the warm end.
    inline void applyAxialEscapeColoring(TubeMeshParams& tube, WideLineStyle& wide)
    {
        tube.scalarFn = lineScalars::axialDistance({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
        tube.scalarRange.logScalar = false;
        tube.transferFn = colorRamps::axialEscape();

        wide.scalar = tube.scalarFn;
        wide.range.logScalar = false;
        wide.colorMap = lineColorMaps::axialEscape();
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

        /// How much collapse this geometry already carries, against the trace it
        /// came from. One for a fresh trace. A re-baked frame carries the curl it
        /// was baked at, and the vertex stage then only has to supply the rest —
        /// the two compose exactly, because a turn of (a - 1) followed by one of
        /// (b - 1) on the already-turned angle is a turn of (ab - 1).
        float bakedCurl = 1.0f;

        [[nodiscard]] bool valid() const { return !lines.empty(); }
    };

    /// Resolve everything about drawing a frame that depends on the core's own
    /// scales, and sweep the tubes. `axialStretch` is how far the lines have
    /// already been stretched along the axis relative to the traced geometry —
    /// one for a fresh trace, `curl` for lines a collapse has been folded into.
    ///
    /// Both colourings are anchored to the field rather than taken from the
    /// points, and both anchors are quoted in core units: a radius in core radii
    /// for the rate, a height in core heights for the axial escape. That is what
    /// makes colour survive the collapse. The camera holds the core at a constant
    /// size, so a place on screen is a fixed number of core radii out whatever tau
    /// is, and anchoring there means a trajectory keeps its colour while it moves
    /// instead of drifting through the ramp as the range is re-derived under it.
    inline void sweepNavierStokesFrame(NavierStokesCoreFrame& frame,
                                       const NavierStokesSceneParams& params,
                                       const float axialStretch = 1.0f)
    {
        const auto scales = fieldGenerators3d::navierStokesCoreScales(frame.coreParams);
        frame.params.tubeParams.radius = params.tubeRadiusInCoreRadii * scales.radialExtent;

        if (params.colorByAxialEscape) {
            applyAxialEscapeColoring(frame.params.tubeParams, frame.params.wideLineStyle);

            const float inner = params.colorAxialInner * scales.axialExtent * axialStretch;
            const float outer = params.colorAxialOuter * scales.axialExtent * axialStretch;
            frame.params.tubeParams.scalarRange.scalarMin = inner;
            frame.params.tubeParams.scalarRange.scalarMax = outer;
            frame.params.wideLineStyle.range.scalarMin = inner;
            frame.params.wideLineStyle.range.scalarMax = outer;
        } else {
            const float rateOuter = coreRotationRateAt(params.colorRadiusOuter, frame.coreParams);
            const float rateInner = coreRotationRateAt(params.colorRadiusInner, frame.coreParams);
            frame.params.tubeParams.scalarRange.scalarMin = rateOuter;
            frame.params.tubeParams.scalarRange.scalarMax = rateInner;
            frame.params.wideLineStyle.range.scalarMin = rateOuter;
            frame.params.wideLineStyle.range.scalarMax = rateInner;
        }

        if (frame.params.buildTubes) {
            frame.tubeMesh = generateStreamlineTubeMesh(frame.lines, frame.params);
        }
    }

    /// Trace the core and sweep its tubes on the calling thread. Touches no
    /// graphics device, so a worker can run this while the main thread draws.
    ///
    /// This is the expensive path and, now that the collapse is a transform, the
    /// one that runs once. `params.coreParams.tau` becomes the reference tau the
    /// scene twists away from.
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
        sweepNavierStokesFrame(frame, params);
        return frame;
    }

    /// Fold a collapse back into the geometry: transform the reference lines by
    /// `curl` and sweep them, so the mesh holds the shape being drawn and the
    /// vertex stage has nothing left to do.
    ///
    /// Costs a full sweep, which is why it is not what the collapse runs on. What
    /// it buys is everything that reads the mesh WITHOUT going through the tube
    /// material's own vertex stage — the depth prepass above all, and through it
    /// ambient occlusion — seeing the same shape the forward pass draws. Worth
    /// paying once when tau settles; not worth paying per frame.
    /// `residualCurl` is what the vertex stage is currently supplying on top of
    /// `lines`; `totalCurl` is where the result then stands against the original
    /// trace, and is what the colour anchors are measured against.
    inline NavierStokesCoreFrame rebakeNavierStokesFrame(const NavierStokesSceneParams& params,
                                                         const LineSet3D& lines,
                                                         const float residualCurl,
                                                         const float totalCurl)
    {
        NavierStokesCoreFrame frame;
        frame.coreParams = params.coreParams;   ///< still the original trace: the
        frame.params = params;                  ///  sweep anchors colour to it
        frame.bakedCurl = totalCurl;
        frame.lines = navierStokesLinesAt(lines, residualCurl);
        if (!frame.valid()) {
            return frame;
        }
        sweepNavierStokesFrame(frame, params, totalCurl);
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

        /// The tau the field was traced at. Everything the scene draws is this one
        /// trace, moved; colour and tube gauge stay anchored to it whatever tau is
        /// on screen.
        [[nodiscard]] float referenceTau() const { return _coreParams->tau; }

        /// Where the figure currently stands, against that trace.
        [[nodiscard]] const NavierStokesCollapse& collapse() const { return _collapse; }

        /// The part of the collapse the vertex stage is supplying, as opposed to
        /// the part already folded into the mesh. One when the two agree.
        [[nodiscard]] float residualCurl() const
        {
            return _collapse.curl / std::max(_bakedCurl, 1.0e-6f);
        }

        /// Put the figure at another tau.
        ///
        /// Costs one uniform write. The trajectories are not retraced and the tube
        /// mesh is not re-swept, because the field is self-similar and the mesh
        /// already holds, per vertex, the one thing that changes: the angle its
        /// trajectory had turned through.
        ///
        /// The wide lines are the exception. They are expanded from the points in
        /// a shader that knows nothing of this, so they are rebuilt on the CPU —
        /// but only while they are the representation on screen, which is why the
        /// work is deferred to `update` rather than done here.
        void setTau(const float tau)
        {
            _collapse = navierStokesCollapse(tau, _coreParams->tau, _coreParams->h);

            if (auto* material = _scene->tubeMaterial()) {
                material->setDisplacementBias(residualCurl());
            }
            _wideLinesStale = true;
        }

        /// True while the mesh on the GPU is not the shape on screen, because the
        /// vertex stage is moving it.
        ///
        /// Anything that reads the geometry WITHOUT that vertex stage is looking at
        /// the wrong shape while this holds. The depth prepass is the one that
        /// matters: it draws casters through the engine's shared depth-only
        /// program, not the material's own, so ambient occlusion built on it
        /// belongs to the traced figure rather than the drawn one. A caller that
        /// wants occlusion should either hold tau at the reference or re-bake.
        [[nodiscard]] bool geometryIsStale() const
        {
            return std::abs(residualCurl() - 1.0f) > 1.0e-4f;
        }

        /// Extent the figure occupies, in field units: half the column's height,
        /// and the radius of the disc it sweeps. Measured from the traced points
        /// rather than predicted from the scales, because how far a particle rides
        /// the axial flow past the turnover depends on the trace length as much as
        /// on the field.
        ///
        /// Measured once; the collapse is applied to the answer rather than
        /// re-measured through it, because a camera asks this every frame and the
        /// measurement is a pass over every traced point. It leaves the swept
        /// radius alone and stretches the column, so only the height moves.
        /// Turning changes neither: it carries points around the axis, not away
        /// from it.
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

        NavierStokesCollapse _collapse{};
        std::pair<float, float> _baseExtent{0.0f, 0.0f};
        float _bakedCurl = 1.0f;
        bool _wideLinesStale = true;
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

        // The tubes get their own vertex stage, so tau becomes a uniform rather
        // than a reason to trace the field again. Metal only: the chunk is written
        // in MSL, and the engine's Vulkan vertex stage is a family of prebuilt
        // modules rather than composed source, so there is nothing to override
        // there. On any other backend the figure still draws, at its traced tau.
        if (auto* material = owned->_scene->tubeMaterial()) {
            material->setShaderChunk("forward-vertex", navierStokesCollapseVertexChunkMsl());
        }
        owned->_bakedCurl = std::max(frame.bakedCurl, 1.0e-6f);
        owned->_baseExtent = NavierStokesScene::measureExtent(owned->_scene->lines());

        // Starts at the tau the geometry stands for, which after a re-bake is not
        // the tau the caller is looking at. Whoever adopts a frame sets tau again.
        owned->setTau(frame.coreParams.tau);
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
