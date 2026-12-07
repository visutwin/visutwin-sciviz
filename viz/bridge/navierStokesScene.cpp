// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "navierStokesScene.h"


namespace vis
{
    NavierStokesCollapse navierStokesCollapse(const float tau, const float referenceTau,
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

    LineScalarFn navierStokesWinding()
    {
        return lineScalars::windingAngle({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    }

    LineSet3D navierStokesLinesAt(const LineSet3D& reference, const float curl)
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

                // Only the direction is used downstream (colour is anchored to the field), so tau scaling is omitted.
                auto& v = line.vertices[i].velocity;
                const float vx = v[0], vz = v[2];
                v = {vx * ca - vz * sa, v[1] * curl, vx * sa + vz * ca};
            }
        }
        return moved;
    }

    const char* navierStokesCollapseVertexChunk()
    {
        return R"SLANG(
void forwardLocalVertex(inout float3 position, inout float3 normal, inout float4 tangent, float2 uv0, float2 uv1)
{
    const float curl = max(material.detailDisplacementParams.z, 1.0e-6);
    const float angle = (curl - 1.0) * uv1.x;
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
    const float3 offset = uv1.y * normal;
    float3 curve = mul(position - offset, turn);
    curve.y *= curl;

    const float3 localNormal = mul(normal, turn);
    position = curve + uv1.y * localNormal;
    normal = localNormal;
    tangent = float4(mul(tangent.xyz, turn), tangent.w);
}
)SLANG";
    }

    LineScalarFn navierStokesRotationRate()
    {
        return lineScalars::angularRate({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
    }

    float coreRotationRateAt(const float radiusInCoreRadii,
                                    const fieldGenerators3d::NavierStokesCoreParams& coreParams)
    {
        const float lr = fieldGenerators3d::navierStokesCoreScales(coreParams).radialExtent;
        const float r = std::max(radiusInCoreRadii, 1.0e-4f) * lr;

        // On +X the azimuthal direction is -Z.
        const Vec3f v = fieldGenerators3d::navierStokesCoreField({r, 0.0f, 0.0f}, 0.0f, &coreParams);
        return std::abs(v[2]) / r;
    }

    TubeMeshParams navierStokesTubeParams()
    {
        TubeMeshParams tube;
        tube.radius = 0.014f;
        tube.segments = 10;
        tube.capEnds = false;
        tube.endTaper = 0.14f;
        tube.transferFn = colorRamps::vortexRate();
        tube.scalarFn = navierStokesRotationRate();
        tube.scalarRange.logScalar = true;

        // Per-ring winding angle, scaled by the vertex stage to show other tau values.
        tube.auxScalarFn = navierStokesWinding();
        return tube;
    }

    WideLineStyle navierStokesWideLineStyle()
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

    void applyAxialEscapeColoring(TubeMeshParams& tube, WideLineStyle& wide)
    {
        tube.scalarFn = lineScalars::axialDistance({0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
        tube.scalarRange.logScalar = false;
        tube.transferFn = colorRamps::axialEscape();

        wide.scalar = tube.scalarFn;
        wide.range.logScalar = false;
        wide.colorMap = lineColorMaps::axialEscape();
    }

    NavierStokesSceneParams::NavierStokesSceneParams()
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

    LineSet3D traceNavierStokesCore(const NavierStokesSceneParams& params,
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
                // Geometric spacing: rotation rate falls off as a power of radius.
                const float rt = rings == 1
                    ? 0.0f
                    : static_cast<float>(ring) / static_cast<float>(rings - 1);
                const float radius = lr * params.seedRadiusMin
                    * std::pow(params.seedRadiusMax / std::max(params.seedRadiusMin, 1.0e-3f), rt);

                // Squeeze the height spread towards the plane as the ring widens.
                const float heightScale =
                    1.0f + (std::clamp(params.seedHeightOuterScale, 0.0f, 1.0f) - 1.0f) * rt;
                float z = heightOffset * heightScale;

                // The dividing plane is invariant (zero axial velocity): a seed on it draws a flat disc, so nudge it off.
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
        // Debug level: the collapse animation retraces every frame.
        spdlog::debug("[NavierStokes] tau={:.3f} h={:.3f}  core radius {:.4f}, height {:.4f}, ratio {:.3f}",
            coreParams->tau, coreParams->h, lr, lz, scales.slenderness);
        spdlog::debug("[NavierStokes] Seeds: {}, trajectories: {}, vertices: {}, maxSpeed: {:.3f}",
            seeds.positions.size(), lines.lines.size(), totalVerts, lines.maxSpeed());

        return lines;
    }

    void sweepNavierStokesFrame(NavierStokesCoreFrame& frame,
                                       const NavierStokesSceneParams& params,
                                       const float axialStretch)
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

    NavierStokesCoreFrame prepareNavierStokesFrame(const NavierStokesSceneParams& params)
    {
        NavierStokesCoreFrame frame;
        frame.coreParams = params.coreParams;
        frame.params = params;

        // The field holds a pointer to its parameters, so it must point at the frame's own copy.
        frame.lines = traceNavierStokesCore(params, &frame.coreParams);
        if (!frame.valid()) {
            return frame;
        }
        sweepNavierStokesFrame(frame, params);
        return frame;
    }

    NavierStokesCoreFrame rebakeNavierStokesFrame(const NavierStokesSceneParams& params,
                                                         const LineSet3D& lines,
                                                         const float residualCurl,
                                                         const float totalCurl)
    {
        NavierStokesCoreFrame frame;
        frame.coreParams = params.coreParams;   // the original trace; the sweep anchors colour to it
        frame.params = params;
        frame.bakedCurl = totalCurl;
        frame.lines = navierStokesLinesAt(lines, residualCurl);
        if (!frame.valid()) {
            return frame;
        }
        sweepNavierStokesFrame(frame, params, totalCurl);
        return frame;
    }

    std::unique_ptr<NavierStokesScene> uploadNavierStokesFrame(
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

        // Local-space vertex hook makes tau a uniform instead of a retrace.
        if (auto* material = owned->_scene->tubeMaterial()) {
            material->setShaderChunk("forward-vertex-local", navierStokesCollapseVertexChunk());
        }
        owned->_bakedCurl = std::max(frame.bakedCurl, 1.0e-6f);
        owned->_baseExtent = NavierStokesScene::measureExtent(owned->_scene->lines());

        // After a re-bake this is the baked tau, not the caller's; whoever adopts the frame sets tau.
        owned->setTau(frame.coreParams.tau);
        return owned;
    }

    std::unique_ptr<NavierStokesScene> buildNavierStokesScene(
        visutwin::canvas::Engine* engine,
        std::shared_ptr<visutwin::canvas::GraphicsDevice> device,
        const NavierStokesSceneParams& params)
    {
        spdlog::info("[NavierStokes] Generating blowup core visualization...");
        return uploadNavierStokesFrame(engine, std::move(device), prepareNavierStokesFrame(params));
    }
}
