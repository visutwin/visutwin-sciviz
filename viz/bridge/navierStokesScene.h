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

    NavierStokesCollapse navierStokesCollapse(const float tau, const float referenceTau,
                                                     const float h);

    /// The angle each point has turned through since its seed, which is what the
    /// transform above scales. The core axis is +Y, matching the field generator.
    LineScalarFn navierStokesWinding();

    /// Apply the collapse to traced lines on the CPU, in the same convention the
    /// shader below uses.
    ///
    /// The tubes do this on the GPU and never need it. Two things still do: the
    /// wide lines, which are built from the points rather than swept from them and
    /// have no vertex stage of their own to put it in, and re-baking the tubes
    /// when tau settles, which folds the transform back into the geometry so that
    /// everything reading the mesh — the depth prepass most of all — sees the
    /// shape that is actually on screen.
    LineSet3D navierStokesLinesAt(const LineSet3D& reference, const float curl);

    /// The collapse, as an override of the engine's local-space vertex hook
    /// (`forward-vertex-local`, Slang) for the tube material alone. The hook sees each vertex
    /// in the mesh's own space before the model transform, on both backends, and the shadow
    /// pass shares it, so the tubes' shadows collapse with them.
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
    /// Matrices in the engine's Slang are read row-major: a constructor's rows are the
    /// columns the MSL wrote, and `M * v` is spelled `mul(v, M)`.
    const char* navierStokesCollapseVertexChunk();

    /// The core axis is +Y, matching the field generator, so this is the scalar
    /// the caption is about: how fast the fluid is turning, not how fast it moves.
    LineScalarFn navierStokesRotationRate();

    /// Rotation rate on the dividing plane at a radius given in core radii.
    ///
    /// The colour range is pinned to this rather than taken from whatever was
    /// traced. Two reasons. A quantile of the traced points is a property of the
    /// seeding, so the same radius could come out teal in one frame and blue in
    /// the next; and during the collapse the range would be re-derived every
    /// frame, so a trajectory would change colour while standing still. Anchored
    /// to the field, colour means one radius and keeps meaning it.
    float coreRotationRateAt(const float radiusInCoreRadii,
                                    const fieldGenerators3d::NavierStokesCoreParams& coreParams);

    /// Tube settings for the figure: rotation rate through the vortex ramp, and a
    /// taper so each trajectory ends in a point rather than a cut-off cylinder.
    TubeMeshParams navierStokesTubeParams();

    /// The wide-line equivalent, for the cheaper representation of the same thing.
    WideLineStyle navierStokesWideLineStyle();

    /// The axial-escape colouring, for both representations: linear in distance
    /// from the dividing plane, so the ramp reads as a height rather than as a
    /// rate. The rate ramp has to be logarithmic because a rate near a singularity
    /// covers decades; a distance does not, and taking its logarithm would only
    /// crowd the column's whole length into the warm end.
    void applyAxialEscapeColoring(TubeMeshParams& tube, WideLineStyle& wide);

    /// Trace the core field and return the trajectories, in field coordinates
    /// (before the entity transform).
    LineSet3D traceNavierStokesCore(const NavierStokesSceneParams& params,
                                           const fieldGenerators3d::NavierStokesCoreParams* coreParams);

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
    void sweepNavierStokesFrame(NavierStokesCoreFrame& frame,
                                       const NavierStokesSceneParams& params,
                                       const float axialStretch = 1.0f);

    /// Trace the core and sweep its tubes on the calling thread. Touches no
    /// graphics device, so a worker can run this while the main thread draws.
    ///
    /// This is the expensive path and, now that the collapse is a transform, the
    /// one that runs once. `params.coreParams.tau` becomes the reference tau the
    /// scene twists away from.
    NavierStokesCoreFrame prepareNavierStokesFrame(const NavierStokesSceneParams& params);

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
    NavierStokesCoreFrame rebakeNavierStokesFrame(const NavierStokesSceneParams& params,
                                                         const LineSet3D& lines,
                                                         const float residualCurl,
                                                         const float totalCurl);

    class NavierStokesScene;

    std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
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
