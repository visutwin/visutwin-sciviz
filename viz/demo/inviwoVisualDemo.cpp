//
// Hurricane Isabel Multi-Modal Visual Demo — Implementation
//
// SDL3 + Metal GPU-rendered interactive application.
// Follows the tornado-example.cpp pattern: SDL window → Metal layer →
// Engine init → scene setup → main loop.
//
// Five visualization modes, switchable at runtime via keyboard (1-5):
//
// Mode 1: Tornado streamtubes (velocity-colored via turbo TF)
//         + thermal plume isosurface (translucent)
//
// Mode 2: Tangle algebraic isosurface (dual-layer at two isovalues)
//
// Mode 3: Nucleon electron density (multi-shell isosurfaces)
//         + sensor glyphs (colored spheres at probe locations)
//
// Mode 4: Metaball + tangle combined (static multi-volume showcase)
//
// Mode 5: Temporal navigation — Isabel cloud density over 48 timesteps
//         with playback, interpolation, and temporal statistics
//
// If real Isabel data files are found (PVM or raw binary), they replace the
// procedural generators for Mode 1 (cloud density instead of thermal plume).
//

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#define MTK_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION

#include "inviwoVisualDemo.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include <QuartzCore/QuartzCore.hpp>

#include "extras/script/cameraControls.h"
#include "framework/engine.h"
#include "core/log.h"

// Engine includes
#include "framework/appOptions.h"
#include "platform/input/keyboard.h"
#include "platform/input/mouse.h"
#include "platform/input/touchDevice.h"
#include "framework/constants.h"
#include "framework/entity.h"
#include "framework/assets/asset.h"
#include "framework/components/camera/cameraComponentSystem.h"
#include "framework/components/animation/animationComponentSystem.h"
#include "framework/components/light/lightComponentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/components/render/renderComponentSystem.h"
#include "framework/components/script/scriptComponentSystem.h"
#include "platform/graphics/graphicsDeviceCreate.h"
#include "platform/graphics/metal/metalGraphicsDevice.h"
#include "core/shape/boundingBox.h"
#include "scene/materials/standardMaterial.h"

// Viz pipeline
#include "../algorithms/integralLineTracer3d.h"
#include "../algorithms/flyingEdges3d.h"
#include "../algorithms/marchingCubes.h"
#include "../bridge/isosurfaceMeshBridge.h"
#include "../bridge/sensorGlyphBridge.h"
#include "../bridge/tubeMeshBridge.h"
#include "../data/transferFunction.h"
#include "../data/transferFunctionPresets.h"
#include "../generators/tubeMeshGenerator.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../generators/volumeGenerators3d.h"
#include "../loaders/pvmLoader.h"
#include "../loaders/isabelDataLoader.h"
#include "../nodes/sensorDataNode.h"
#include "../nodes/temporalSourceNode.h"
#include "../nodes/pathLines3dNode.h"
#include "../nodes/streakLines3dNode.h"
#include "../nodes/ftleNode.h"
#include "../algorithms/pathlineTracer3d.h"
#include "../algorithms/streaklineTracer3d.h"
#include "../algorithms/ftleComputer3d.h"
#include "../algorithms/cuttingPlane3d.h"
#include "../algorithms/contourExtractor3d.h"
#include "../algorithms/fieldProbe3d.h"
#include "../nodes/cuttingPlaneNode.h"
#include "../nodes/probeNode.h"
#include "../nodes/particleSystemNode.h"
#include "../nodes/glyphFieldNode.h"
#include "../bridge/sliceMeshBridge.h"
#include "../bridge/particleBridge.h"
#include "../bridge/glyphFieldBridge.h"
#include "../algorithms/gpuMarchingCubes.h"
#include "../algorithms/particleSystem3d.h"
#include "../algorithms/glyphGenerator3d.h"
#include "../types/tensorField3d.h"
#include "../types/timeVaryingSampler3d.h"
#include "../temporal/timestepCache.h"
#include "../temporal/temporalInterpolator.h"
#include "../temporal/temporalStatistics.h"
#include "../temporal/timelineState.h"
#include "../types/vectorTypes.h"
#include "../volume.h"
#include "overlay/imguiOverlay.h"
#define IMGUI_IMPL_METAL_CPP
#include <imgui.h>
#include <implot.h>
#include "../networkEvaluator.h"
#include "../properties/property.h"
#include "../properties/propertySerializer.h"
#include "../factory/nodeFactory.h"
#include "../factory/builtinModules.h"

namespace vis
{
    using namespace visutwin::canvas;

    // ── Constants ────────────────────────────────────────────────────────

    constexpr int WINDOW_WIDTH = 1280;
    constexpr int WINDOW_HEIGHT = 900;

    static const std::string rootPath = "/Users/arnis/dev/visutwin/visutwin-engine";
    static const std::string canvasPath = "/Users/arnis/dev/visutwin/visutwin-canvas";
    static const std::string examplesAssetsPath = "/Users/arnis/dev/visutwin/visutwin-playcanvas-examples/assets";

    // ── Globals (owned resources kept alive for the scene graph) ─────────

    // The engine stores raw pointers to Mesh/Material in MeshInstance.
    // We keep shared_ptr ownership here to prevent dangling pointers.
    static std::vector<TubeMeshBridgeResult> s_tubeResources;
    static std::vector<IsosurfaceBridgeResult> s_isoResources;
    static std::vector<SensorGlyphResult> s_glyphResources;
    static std::vector<IsosurfaceBridgeResult> s_mode5Resources;  // Mode 5 temporal
    static std::shared_ptr<visutwin::canvas::StandardMaterial> s_groundMaterial;  // legacy, kept for compat

    // ── Helper: compute entity AABB ─────────────────────────────────────

    static BoundingBox calcEntityAABB(Entity* entity)
    {
        BoundingBox bbox;
        bbox.setCenter(0, 0, 0);
        bbox.setHalfExtents(0, 0, 0);

        if (!entity) return bbox;

        bool hasAny = false;
        for (auto* rc : entity->findComponents<RenderComponent>()) {
            if (!rc || !rc->entity()) continue;
            auto* owner = rc->entity();
            if (owner != entity && !owner->isDescendantOf(entity)) continue;
            for (auto* mi : rc->meshInstances()) {
                if (!mi) continue;
                bbox.add(mi->aabb());
                hasAny = true;
            }
        }

        if (!hasAny) {
            bbox.setCenter(entity->position());
            bbox.setHalfExtents(0.5f, 0.5f, 0.5f);
        }
        return bbox;
    }

    // ── Helper: create entity with mesh instances ───────────────────────

    static Entity* createEntityWithMeshInstance(
        Engine* engine,
        Mesh* mesh,
        Material* material,
        const Vector3& position = {},
        float scale = 1.0f)
    {
        auto* entity = new Entity();
        entity->setEngine(engine);

        auto renderComponent = std::make_unique<RenderComponent>(nullptr, entity);
        auto* renderComp = renderComponent.get();

        auto mi = std::make_unique<MeshInstance>(mesh, material, entity);
        mi->setCastShadows(true);
        renderComp->addMeshInstance(std::move(mi));
        entity->addComponentInstance(std::move(renderComponent), componentTypeID<RenderComponent>());

        entity->setLocalPosition(position.getX(), position.getY(), position.getZ());
        entity->setLocalScale(scale, scale, scale);

        return entity;
    }

    // ── Helper: spherical cap mesh (top portion of a sphere) ──────────
    //
    // Creates a sphere cap as an engine Mesh directly (bypasses IsosurfaceMesh).
    // thetaMax controls how much of the sphere to emit:
    //   PI/6  = 30° cap (small, gentle curve)
    //   PI/4  = 45° cap
    //   PI/2  = hemisphere
    //   PI    = full sphere
    static std::shared_ptr<Mesh> createSphericalCapMesh(
        GraphicsDevice* device,
        float radius,
        int latBands,
        int lonBands,
        float thetaMax = 3.14159265f * 0.5f)  // hemisphere by default
    {
        constexpr float PI_F = 3.14159265f;
        constexpr int floatsPerVertex = 14;

        std::vector<float> interleaved;
        std::vector<uint32_t> indices;

        Vector3 minB(1e30f, 1e30f, 1e30f);
        Vector3 maxB(-1e30f, -1e30f, -1e30f);

        for (int lat = 0; lat <= latBands; ++lat) {
            const float theta = static_cast<float>(lat) * thetaMax / static_cast<float>(latBands);
            const float sinT = std::sin(theta);
            const float cosT = std::cos(theta);

            for (int lon = 0; lon <= lonBands; ++lon) {
                const float phi = static_cast<float>(lon) * 2.0f * PI_F / static_cast<float>(lonBands);
                const float sinP = std::sin(phi);
                const float cosP = std::cos(phi);

                const float nx = cosP * sinT;
                const float ny = cosT;
                const float nz = sinP * sinT;
                const float px = nx * radius;
                const float py = ny * radius;
                const float pz = nz * radius;
                const float u = static_cast<float>(lon) / static_cast<float>(lonBands);
                const float v = static_cast<float>(lat) / static_cast<float>(latBands);

                // Tangent: derivative w.r.t. phi
                const float tx = -sinP;
                const float ty = 0.0f;
                const float tz = cosP;

                minB = Vector3(std::min(minB.getX(), px), std::min(minB.getY(), py), std::min(minB.getZ(), pz));
                maxB = Vector3(std::max(maxB.getX(), px), std::max(maxB.getY(), py), std::max(maxB.getZ(), pz));

                interleaved.insert(interleaved.end(), {
                    px, py, pz,
                    nx, ny, nz,
                    u, v,
                    tx, ty, tz, 1.0f,
                    u, v
                });
            }
        }

        for (int lat = 0; lat < latBands; ++lat) {
            for (int lon = 0; lon < lonBands; ++lon) {
                const auto first  = static_cast<uint32_t>(lat * (lonBands + 1) + lon);
                const auto second = first + static_cast<uint32_t>(lonBands + 1);
                indices.push_back(first);
                indices.push_back(second);
                indices.push_back(first + 1u);
                indices.push_back(first + 1u);
                indices.push_back(second);
                indices.push_back(second + 1u);
            }
        }

        const int vertexCount = static_cast<int>(interleaved.size() / floatsPerVertex);
        const int indexCount  = static_cast<int>(indices.size());

        std::vector<uint8_t> vbBytes(interleaved.size() * sizeof(float));
        std::memcpy(vbBytes.data(), interleaved.data(), vbBytes.size());
        VertexBufferOptions vbOpts;
        vbOpts.data = std::move(vbBytes);
        auto vfmt = std::make_shared<VertexFormat>(floatsPerVertex * static_cast<int>(sizeof(float)), true, false);
        auto vb = device->createVertexBuffer(vfmt, vertexCount, vbOpts);

        std::vector<uint8_t> ibBytes(indices.size() * sizeof(uint32_t));
        std::memcpy(ibBytes.data(), indices.data(), ibBytes.size());
        auto ib = device->createIndexBuffer(INDEXFORMAT_UINT32, indexCount, ibBytes);

        auto mesh = std::make_shared<Mesh>();
        mesh->setVertexBuffer(vb);
        mesh->setIndexBuffer(ib, 0);

        Primitive prim;
        prim.type = PRIMITIVE_TRIANGLES;
        prim.base = 0;
        prim.baseVertex = 0;
        prim.count = indexCount;
        prim.indexed = true;
        mesh->setPrimitive(prim, 0);

        const auto center = (minB + maxB) * 0.5f;
        const auto half   = (maxB - minB) * 0.5f;
        BoundingBox bounds;
        bounds.setCenter(center);
        bounds.setHalfExtents(half);
        mesh->setAabb(bounds);

        return mesh;
    }

    // Persistent storage for ground mesh resources
    static std::shared_ptr<Mesh> s_groundMesh;
    static std::shared_ptr<StandardMaterial> s_groundMat;

    // ── Mode builders ───────────────────────────────────────────────────

    /// Mode 1: Isabel cloud isosurface (if data available) OR tornado streamtubes + plume.
    ///
    /// When Isabel data is loaded, Mode 1 shows only the hurricane cloud density
    /// isosurface — no procedural tornado geometry. When Isabel is unavailable,
    /// falls back to the original tornado streamtubes + thermal plume.
    static Entity* buildMode1(GraphicsDevice* device, Engine* engine,
                              std::shared_ptr<Volume3D> isabelVolume = nullptr)
    {
        const bool useIsabel = isabelVolume && isabelVolume->valid();

        auto* root = new Entity();
        root->setEngine(engine);

        if (useIsabel) {
            // ── Isabel cloud density — multiple isosurface layers ────────
            spdlog::info("[Mode1] Building Isabel cloud isosurfaces...");

            // Remap PVM volume axes for engine Y-up convention.
            // PVM loads Isabel as dims {500, 500, 100} = (lon, lat, alt).
            // Engine Y is up, so remap: grid-Z (altitude) → dim 1 (Y up).
            // New dims: {lon, alt, lat} = {500, 100, 500}.
            {
                const int w = isabelVolume->dims[0];  // longitude
                const int h = isabelVolume->dims[1];  // latitude
                const int d = isabelVolume->dims[2];  // altitude

                std::vector<float> remapped(isabelVolume->data.size());
                const Vec3i newDims = {w, d, h};  // (lon, alt, lat)

                for (int sz = 0; sz < d; ++sz) {
                    for (int sy = 0; sy < h; ++sy) {
                        for (int sx = 0; sx < w; ++sx) {
                            const size_t srcIdx = isabelVolume->index(sx, sy, sz);
                            // dst index: x=sx, y=sz (alt→up), z=sy (lat→depth)
                            const size_t dstIdx =
                                static_cast<size_t>(sy) * (static_cast<size_t>(newDims[1]) * static_cast<size_t>(newDims[0])) +
                                static_cast<size_t>(sz) * static_cast<size_t>(newDims[0]) +
                                static_cast<size_t>(sx);
                            remapped[dstIdx] = isabelVolume->data[srcIdx];
                        }
                    }
                }

                isabelVolume->data = std::move(remapped);
                isabelVolume->dims = newDims;

                // Rebuild domain with swapped extents
                const float spX = isabelVolume->spacing[0];  // 4.0
                const float spY = isabelVolume->spacing[2];  // 3.0 (was Z, now Y)
                const float spZ = isabelVolume->spacing[1];  // 4.0 (was Y, now Z)
                const float extX = static_cast<float>(newDims[0]) * spX;
                const float extY = static_cast<float>(newDims[1]) * spY;
                const float extZ = static_cast<float>(newDims[2]) * spZ;
                isabelVolume->domain = {
                    {-extX * 0.5f, -extY * 0.5f, -extZ * 0.5f},
                    { extX * 0.5f,  extY * 0.5f,  extZ * 0.5f}
                };
                isabelVolume->spacing = {spX, spY, spZ};

                spdlog::info("[Mode1] Remapped axes (Y-up): dims {}x{}x{}, "
                    "domain [{:.0f},{:.0f},{:.0f}]-[{:.0f},{:.0f},{:.0f}]",
                    newDims[0], newDims[1], newDims[2],
                    isabelVolume->domain.min[0], isabelVolume->domain.min[1],
                    isabelVolume->domain.min[2],
                    isabelVolume->domain.max[0], isabelVolume->domain.max[1],
                    isabelVolume->domain.max[2]);
            }

            // Normalize the volume domain to a reasonable visualization scale.
            // Rescale so the longest domain axis maps to ±10 units.
            {
                const float maxExtent = std::max({
                    isabelVolume->domain.extentX(),
                    isabelVolume->domain.extentY(),
                    isabelVolume->domain.extentZ()
                });
                if (maxExtent > 1.0e-6f) {
                    const float targetSize = 20.0f; // full width of longest axis
                    const float scale = targetSize / maxExtent;
                    isabelVolume->domain.min[0] *= scale;
                    isabelVolume->domain.min[1] *= scale;
                    isabelVolume->domain.min[2] *= scale;
                    isabelVolume->domain.max[0] *= scale;
                    isabelVolume->domain.max[1] *= scale;
                    isabelVolume->domain.max[2] *= scale;
                    spdlog::info("[Mode1] Rescaled domain by {:.4f} → "
                        "[{:.1f},{:.1f},{:.1f}]-[{:.1f},{:.1f},{:.1f}]",
                        scale,
                        isabelVolume->domain.min[0], isabelVolume->domain.min[1],
                        isabelVolume->domain.min[2],
                        isabelVolume->domain.max[0], isabelVolume->domain.max[1],
                        isabelVolume->domain.max[2]);
                }
            }

            auto [vMin, vMax] = volumeGenerators3d::valueRange(*isabelVolume);
            spdlog::info("[Mode1] Isabel cloud volume: {}x{}x{}, range [{:.4f},{:.4f}]",
                isabelVolume->dims[0], isabelVolume->dims[1], isabelVolume->dims[2],
                vMin, vMax);

            // Extract multiple isosurface layers to reveal the full cloud
            // structure. Lower thresholds = outer wispy edges, higher = dense core.
            struct IsoLayer {
                float threshold;   // fraction of value range
                Color  color;
            };
            const IsoLayer layers[] = {
                { 0.02f, Color(0.85f, 0.90f, 1.0f, 0.15f) },  // outer haze
                { 0.05f, Color(0.88f, 0.93f, 1.0f, 0.25f) },  // light cloud
                { 0.10f, Color(0.90f, 0.95f, 1.0f, 0.40f) },  // mid cloud
                { 0.20f, Color(0.95f, 0.97f, 1.0f, 0.60f) },  // dense cloud
                { 0.40f, Color(1.00f, 1.00f, 1.0f, 0.80f) },  // core
            };

            const float range = vMax - vMin;
            int totalTris = 0;
            const int numLayers = static_cast<int>(sizeof(layers) / sizeof(layers[0]));

            // Try GPU Marching Cubes first
            GpuMarchingCubes gpuMC(device);
            const bool useGpu = gpuMC.isAvailable();

            if (useGpu) {
                // ── GPU batch path: extract all layers in one call ──────
                spdlog::info("[Mode1] Using GPU Marching Cubes (batch extraction)");

                std::vector<MarchingCubesParams> paramsList;
                std::vector<IsosurfaceMaterialParams> matParamsList;

                for (const auto& layer : layers) {
                    MarchingCubesParams mcParams;
                    mcParams.isovalue = vMin + range * layer.threshold;
                    mcParams.computeNormals = true;
                    paramsList.push_back(mcParams);

                    IsosurfaceMaterialParams isoMatParams;
                    isoMatParams.baseColor = layer.color;
                    isoMatParams.metalness = 0.0f;
                    isoMatParams.gloss = 0.2f;
                    isoMatParams.twoSidedLighting = true;
                    matParamsList.push_back(isoMatParams);
                }

                auto batchResults = gpuMC.extractBatch(*isabelVolume, paramsList, matParamsList);

                for (int i = 0; i < numLayers && i < static_cast<int>(batchResults.size()); ++i) {
                    auto& isoResult = batchResults[i];
                    int layerTris = 0;

                    if (isoResult.mesh && isoResult.vertexBuffer) {
                        layerTris = isoResult.vertexBuffer->numVertices() / 3;
                        auto* isoEntity = createEntityWithMeshInstance(
                            engine, isoResult.mesh.get(), isoResult.material.get(),
                            {0, 0, 0}, 1.0f);
                        root->addChild(isoEntity);
                        totalTris += layerTris;
                    }

                    spdlog::info("[Mode1]   layer {:.0f}%: iso={:.4f}, {} tris (GPU)",
                        layers[i].threshold * 100.0f, paramsList[i].isovalue, layerTris);

                    s_isoResources.push_back(std::move(isoResult));
                }
            } else {
                // ── CPU fallback: per-layer sequential extraction ───────
                spdlog::info("[Mode1] GPU MC unavailable, using CPU fallback");

                for (const auto& layer : layers) {
                    const float isoValue = vMin + range * layer.threshold;

                    IsosurfaceMaterialParams isoMatParams;
                    isoMatParams.baseColor = layer.color;
                    isoMatParams.metalness = 0.0f;
                    isoMatParams.gloss = 0.2f;
                    isoMatParams.twoSidedLighting = true;

                    MarchingCubesParams mcParams;
                    mcParams.isovalue = isoValue;
                    mcParams.computeNormals = true;

                    // Flying Edges is ~3× faster than classic MC on
                    // Isabel-sized volumes (≥256³) because it
                    // deduplicates vertices and allocates the output
                    // exactly once. Output is identical topology
                    // (same triangle adjacency, same world positions).
                    const auto feStart = std::chrono::high_resolution_clock::now();
                    const auto isoMesh = FlyingEdges::extract(*isabelVolume, mcParams);
                    const auto feEnd = std::chrono::high_resolution_clock::now();
                    const double feMs = std::chrono::duration<double, std::milli>(
                        feEnd - feStart).count();

                    int layerTris = 0;
                    IsosurfaceBridgeResult isoResult;

                    if (!isoMesh.empty()) {
                        isoResult = createIsosurfaceMesh(device, isoMesh, isoMatParams);
                        layerTris = static_cast<int>(isoMesh.triangleCount());
                        spdlog::info("[Mode1]   FE: {} verts, {} tris, {:.1f} ms",
                            isoMesh.vertexCount(), layerTris, feMs);
                    }

                    if (isoResult.mesh) {
                        auto* isoEntity = createEntityWithMeshInstance(
                            engine, isoResult.mesh.get(), isoResult.material.get(),
                            {0, 0, 0}, 1.0f);
                        root->addChild(isoEntity);
                        s_isoResources.push_back(std::move(isoResult));
                        totalTris += layerTris;
                    }
                    spdlog::info("[Mode1]   layer {:.0f}%: iso={:.4f}, {} tris",
                        layer.threshold * 100.0f, isoValue, layerTris);
                }
            }

            spdlog::info("[Mode1] Isabel cloud: {} layers, {} total tris ({})",
                numLayers, totalTris, useGpu ? "GPU batch" : "CPU");
        } else {
            // ── Fallback: tornado streamtubes + thermal plume ────────────
            spdlog::info("[Mode1] Building tornado streamtubes + thermal plume...");

            // 1. Tornado vector field + streamlines
            const Domain3D seedDomain{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            const Domain3D traceDomain{{-3.0f, -3.0f, -3.0f}, {3.0f, 3.0f, 3.0f}};

            fieldGenerators3d::TornadoParams tp;
            const auto field = fieldGenerators3d::makeTornado(traceDomain, 0.0f, &tp);

            SeedSet3D seeds;
            seeds.space = SeedSpace3D::World;
            auto halton = [](int i, int base) -> float {
                float r = 0.0f, f = 1.0f;
                while (i > 0) { f /= static_cast<float>(base); r += f * static_cast<float>(i % base); i /= base; }
                return r;
            };
            for (int i = 1; i <= 200; ++i) {
                seeds.positions.push_back({
                    seedDomain.min[0] + halton(i, 2) * seedDomain.extentX(),
                    seedDomain.min[1] + halton(i, 3) * seedDomain.extentY(),
                    seedDomain.min[2] + halton(i, 5) * seedDomain.extentZ()
                });
            }

            IntegralLineTracer3D tracer;
            IntegralLineTrace3DParams traceParams;
            traceParams.steps = 1000;
            traceParams.stepSize = 0.004f;
            traceParams.direction = TraceDirection3D::Bidirectional;
            traceParams.scheme = TraceIntegrationScheme3D::RK4;
            traceParams.minPoints = 4;

            const LineSet3D lines = tracer.trace(field, seeds, traceParams);
            spdlog::info("[Mode1] Streamlines: {}, max speed: {:.3f}", lines.size(), lines.maxSpeed());

            // Generate tube mesh with turbo colormap
            TubeMeshParams tubeParams;
            tubeParams.radius = 0.012f;
            tubeParams.segments = 12;
            tubeParams.capEnds = false;
            tubeParams.transferFn = presets::plasma();
            tubeParams.speedMin = 0.0f;
            tubeParams.speedMax = std::max(lines.maxSpeed(), 0.001f);

            TubeMeshGenerator tubeGen;
            const TubeMesh tubeMesh = tubeGen.generate(lines, tubeParams);

            if (!tubeMesh.empty()) {
                TubeMaterialParams matParams;
                matParams.metalness = 0.25f;
                matParams.gloss = 0.85f;
                auto bridgeResult = createEngineMesh(device, tubeMesh, matParams);

                if (bridgeResult.mesh) {
                    auto* tubeEntity = createEntityWithMeshInstance(
                        engine, bridgeResult.mesh.get(), bridgeResult.material.get(),
                        {0, 0, 0}, 10.0f);
                    root->addChild(tubeEntity);
                    s_tubeResources.push_back(std::move(bridgeResult));
                    spdlog::info("[Mode1] Tube mesh: {} verts, {} tris",
                        tubeMesh.vertexCount(), tubeMesh.triangleCount());
                }
            }

            // 2. Thermal plume isosurface — higher resolution, multi-layer
            const Vec3i plumeDims = {96, 128, 96};
            const Domain3D plumeDomain{{-1.5f, -1.0f, -1.5f}, {1.5f, 2.0f, 1.5f}};
            volumeGenerators3d::GaussianPlumeParams pp;
            pp.coreRadius = 0.2f;
            pp.turbulence = 4.0f;
            pp.turbAmplitude = 0.15f;

            auto plumeVolume = volumeGenerators3d::makeGaussianPlume(plumeDims, plumeDomain, 0.0f, pp);
            auto [pMin, pMax] = volumeGenerators3d::valueRange(*plumeVolume);

            // Outer shell — translucent warm glow
            {
                MarchingCubesParams mc;
                mc.isovalue = pMax * 0.12f;
                mc.computeNormals = true;
                const auto iso = MarchingCubes::extract(*plumeVolume, mc);
                if (!iso.empty()) {
                    IsosurfaceMaterialParams mat;
                    mat.baseColor = Color(1.0f, 0.5f, 0.15f, 0.25f);
                    mat.metalness = 0.0f;
                    mat.gloss = 0.3f;
                    mat.twoSidedLighting = true;
                    auto result = createIsosurfaceMesh(device, iso, mat);
                    if (result.mesh) {
                        auto* entity = createEntityWithMeshInstance(
                            engine, result.mesh.get(), result.material.get(),
                            {0, 0, 0}, 10.0f);
                        root->addChild(entity);
                        s_isoResources.push_back(std::move(result));
                    }
                }
            }

            // Core — opaque hot center
            MarchingCubesParams mcParams;
            mcParams.isovalue = pMax * 0.35f;
            mcParams.computeNormals = true;
            const auto plumeIso = MarchingCubes::extract(*plumeVolume, mcParams);

            if (!plumeIso.empty()) {
                IsosurfaceMaterialParams isoMatParams;
                isoMatParams.baseColor = Color(1.0f, 0.35f, 0.05f, 0.85f);  // deep orange
                isoMatParams.metalness = 0.15f;
                isoMatParams.gloss = 0.65f;
                isoMatParams.twoSidedLighting = true;

                auto isoResult = createIsosurfaceMesh(device, plumeIso, isoMatParams);
                if (isoResult.mesh) {
                    auto* isoEntity = createEntityWithMeshInstance(
                        engine, isoResult.mesh.get(), isoResult.material.get(),
                        {0, 0, 0}, 10.0f);
                    root->addChild(isoEntity);
                    s_isoResources.push_back(std::move(isoResult));
                    spdlog::info("[Mode1] Plume isosurface: {} tris", plumeIso.triangleCount());
                }
            }
        }

        return root;
    }

    /// Mode 2: Tangle algebraic isosurface (dual layer)
    static Entity* buildMode2(GraphicsDevice* device, Engine* engine)
    {
        spdlog::info("[Mode2] Building tangle algebraic isosurface...");

        auto* root = new Entity();
        root->setEngine(engine);

        const Vec3i dims = {80, 80, 80};
        const Domain3D domain{{-2.5f, -2.5f, -2.5f}, {2.5f, 2.5f, 2.5f}};
        auto tangleVol = volumeGenerators3d::makeTangle(dims, domain);

        // Outer surface (iso=0.50)
        {
            MarchingCubesParams mc;
            mc.isovalue = 0.50f;
            mc.computeNormals = true;
            const auto iso = MarchingCubes::extract(*tangleVol, mc);

            if (!iso.empty()) {
                IsosurfaceMaterialParams mat;
                mat.baseColor = Color(0.3f, 0.6f, 0.9f, 1.0f);  // steel blue
                mat.metalness = 0.2f;
                mat.gloss = 0.7f;
                mat.twoSidedLighting = true;

                auto result = createIsosurfaceMesh(device, iso, mat);
                if (result.mesh) {
                    auto* entity = createEntityWithMeshInstance(
                        engine, result.mesh.get(), result.material.get(),
                        {0, 0, 0}, 4.0f);
                    root->addChild(entity);
                    s_isoResources.push_back(std::move(result));
                    spdlog::info("[Mode2] Outer tangle: {} tris", iso.triangleCount());
                }
            }
        }

        // Inner surface (iso=0.45)
        {
            MarchingCubesParams mc;
            mc.isovalue = 0.45f;
            mc.computeNormals = true;
            const auto iso = MarchingCubes::extract(*tangleVol, mc);

            if (!iso.empty()) {
                IsosurfaceMaterialParams mat;
                mat.baseColor = Color(0.9f, 0.4f, 0.2f, 1.0f);  // warm orange
                mat.metalness = 0.1f;
                mat.gloss = 0.5f;
                mat.twoSidedLighting = true;

                auto result = createIsosurfaceMesh(device, iso, mat);
                if (result.mesh) {
                    auto* entity = createEntityWithMeshInstance(
                        engine, result.mesh.get(), result.material.get(),
                        {0, 0, 0}, 4.0f);
                    root->addChild(entity);
                    s_isoResources.push_back(std::move(result));
                    spdlog::info("[Mode2] Inner tangle: {} tris", iso.triangleCount());
                }
            }
        }

        return root;
    }

    /// Mode 3: Nucleon electron density + sensor glyphs
    static Entity* buildMode3(GraphicsDevice* device, Engine* engine)
    {
        spdlog::info("[Mode3] Building nucleon + sensor glyphs...");

        auto* root = new Entity();
        root->setEngine(engine);

        // Nucleon volume
        const Vec3i dims = {64, 64, 64};
        const Domain3D domain{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        volumeGenerators3d::NucleonParams np;
        np.shellCount = 3;
        np.shellSpacing = 0.3f;
        np.shellThickness = 0.06f;
        np.coreRadius = 0.08f;

        auto nucleonVol = volumeGenerators3d::makeNucleon(dims, domain, np);
        auto [nMin, nMax] = volumeGenerators3d::valueRange(*nucleonVol);

        // Multi-shell isosurfaces
        struct ShellConfig {
            float isoFraction;
            Color color;
        };
        const ShellConfig shells[] = {
            {0.15f, Color(0.2f, 0.5f, 0.9f, 0.5f)},   // outer: translucent blue
            {0.40f, Color(0.2f, 0.8f, 0.4f, 0.7f)},   // middle: green
            {0.70f, Color(0.9f, 0.3f, 0.2f, 1.0f)},   // core: red
        };

        for (const auto& shell : shells) {
            MarchingCubesParams mc;
            mc.isovalue = nMax * shell.isoFraction;
            mc.computeNormals = true;
            const auto iso = MarchingCubes::extract(*nucleonVol, mc);

            if (!iso.empty()) {
                IsosurfaceMaterialParams mat;
                mat.baseColor = shell.color;
                mat.metalness = 0.0f;
                mat.gloss = 0.6f;
                mat.twoSidedLighting = true;

                auto result = createIsosurfaceMesh(device, iso, mat);
                if (result.mesh) {
                    auto* entity = createEntityWithMeshInstance(
                        engine, result.mesh.get(), result.material.get(),
                        {0, 0, 0}, 10.0f);
                    root->addChild(entity);
                    s_isoResources.push_back(std::move(result));
                }
            }
        }

        // Sensor glyphs
        SensorDataSourceNode sensorNode;

        SensorDescriptor tempProbe;
        tempProbe.id = "T-01";
        tempProbe.label = "Core Temp";
        tempProbe.unit = "eV";
        tempProbe.type = SensorType::Scalar;
        tempProbe.position = {0.0f, 0.0f, 0.0f};
        for (int t = 0; t < 50; ++t) {
            const double ts = static_cast<double>(t) * 0.1;
            tempProbe.timeSeries.addSample(ts, {
                static_cast<float>(100.0 + 20.0 * std::sin(ts * 0.5)),
                0.0f, 0.0f, 0.0f
            });
        }
        sensorNode.addSensor(std::move(tempProbe));

        SensorDescriptor densityProbe;
        densityProbe.id = "D-01";
        densityProbe.label = "Shell Density";
        densityProbe.unit = "g/cm3";
        densityProbe.type = SensorType::Scalar;
        densityProbe.position = {0.3f, 0.0f, 0.0f};
        for (int t = 0; t < 50; ++t) {
            const double ts = static_cast<double>(t) * 0.1;
            densityProbe.timeSeries.addSample(ts, {
                static_cast<float>(0.6 + 0.1 * std::cos(ts * 0.3)),
                0.0f, 0.0f, 0.0f
            });
        }
        sensorNode.addSensor(std::move(densityProbe));

        SensorDescriptor gradProbe;
        gradProbe.id = "G-01";
        gradProbe.label = "Gradient";
        gradProbe.unit = "1/m";
        gradProbe.type = SensorType::Vector;
        gradProbe.position = {0.5f, 0.3f, 0.0f};
        for (int t = 0; t < 50; ++t) {
            const double ts = static_cast<double>(t) * 0.1;
            const float angle = static_cast<float>(ts * 0.2);
            gradProbe.timeSeries.addSample(ts, {
                std::cos(angle) * 0.8f,
                std::sin(angle) * 0.5f,
                0.1f, 0.0f
            });
        }
        sensorNode.addSensor(std::move(gradProbe));

        EvalContext ctx{1, 0.0};
        auto sensorData = sensorNode.evaluate(0, ctx);
        if (sensorData.is<SensorDataSet>()) {
            auto sensorSet = sensorData.get<SensorDataSet>();

            SensorGlyphParams glyphParams;
            glyphParams.glyphType = SensorGlyphType::Sphere;
            glyphParams.glyphScale = 0.08f;
            glyphParams.transferFn = presets::turbo();
            glyphParams.valueMin = 0.0f;
            glyphParams.valueMax = 120.0f;
            glyphParams.sphereSubdivisions = 2;
            glyphParams.metalness = 0.1f;
            glyphParams.gloss = 0.8f;

            auto glyphs = createSensorGlyphs(*sensorSet, 0.0, glyphParams, device);

            for (size_t i = 0; i < sensorSet->sensors.size(); ++i) {
                if (i >= glyphs.meshes.size() || !glyphs.meshes[i]) continue;

                const auto& pos = sensorSet->sensors[i].position;
                auto* entity = createEntityWithMeshInstance(
                    engine, glyphs.meshes[i].get(), glyphs.materials[i].get(),
                    Vector3(pos[0] * 10.0f, pos[1] * 10.0f, pos[2] * 10.0f),
                    10.0f);
                root->addChild(entity);
            }

            s_glyphResources.push_back(std::move(glyphs));
            spdlog::info("[Mode3] Sensor glyphs: {} probes", sensorSet->sensors.size());
        }

        return root;
    }

    /// Mode 4: Metaball + tangle combined (static multi-volume showcase)
    static Entity* buildMode4(GraphicsDevice* device, Engine* engine)
    {
        spdlog::info("[Mode4] Building metaball + volume showcase...");

        auto* root = new Entity();
        root->setEngine(engine);

        // Metaballs isosurface — complex cluster with many balls
        {
            const Vec3i dims = {128, 128, 128};
            const Domain3D domain{{-0.2f, -0.2f, -0.2f}, {1.2f, 1.2f, 1.2f}};

            volumeGenerators3d::MetaballParams mp;
            mp.balls = {
                // Central cluster
                {{0.50f, 0.50f, 0.50f}, 0.22f, 1.2f},
                {{0.35f, 0.45f, 0.55f}, 0.18f, 1.0f},
                {{0.65f, 0.55f, 0.45f}, 0.19f, 1.0f},
                {{0.50f, 0.70f, 0.50f}, 0.16f, 0.9f},
                {{0.50f, 0.30f, 0.50f}, 0.17f, 0.9f},
                // Arms reaching outward
                {{0.20f, 0.60f, 0.40f}, 0.13f, 0.8f},
                {{0.80f, 0.40f, 0.60f}, 0.14f, 0.8f},
                {{0.40f, 0.50f, 0.80f}, 0.12f, 0.7f},
                {{0.60f, 0.50f, 0.20f}, 0.12f, 0.7f},
                // Satellite blobs
                {{0.15f, 0.75f, 0.65f}, 0.10f, 0.6f},
                {{0.85f, 0.25f, 0.35f}, 0.11f, 0.6f},
                {{0.30f, 0.20f, 0.75f}, 0.09f, 0.5f},
                {{0.70f, 0.80f, 0.25f}, 0.10f, 0.5f},
                // Small detail blobs
                {{0.25f, 0.35f, 0.30f}, 0.08f, 0.5f},
                {{0.75f, 0.65f, 0.70f}, 0.08f, 0.5f},
                {{0.45f, 0.85f, 0.35f}, 0.07f, 0.4f},
                {{0.55f, 0.15f, 0.65f}, 0.07f, 0.4f},
            };
            auto metaVol = volumeGenerators3d::makeMetaballs(dims, domain, mp);
            auto [mMin, mMax] = volumeGenerators3d::valueRange(*metaVol);

            MarchingCubesParams mc;
            mc.isovalue = mMax * 0.25f;
            mc.computeNormals = true;
            const auto iso = MarchingCubes::extract(*metaVol, mc);

            if (!iso.empty()) {
                IsosurfaceMaterialParams mat;
                mat.baseColor = Color(0.85f, 0.55f, 0.20f, 1.0f);  // warm copper
                mat.metalness = 0.7f;
                mat.gloss = 0.92f;
                mat.twoSidedLighting = true;

                auto result = createIsosurfaceMesh(device, iso, mat);
                if (result.mesh) {
                    auto* entity = createEntityWithMeshInstance(
                        engine, result.mesh.get(), result.material.get(),
                        {-8.0f, 0.0f, 0.0f}, 14.0f);
                    root->addChild(entity);
                    s_isoResources.push_back(std::move(result));
                    spdlog::info("[Mode4] Metaballs: {} tris", iso.triangleCount());
                }
            }
        }

        // Nucleon — higher detail with more shells
        {
            const Vec3i dims = {80, 80, 80};
            const Domain3D domain{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            volumeGenerators3d::NucleonParams np;
            np.shellCount = 4;
            np.shellSpacing = 0.22f;
            np.shellThickness = 0.06f;
            np.coreRadius = 0.10f;
            np.coreStrength = 1.2f;
            np.shellStrength = 0.7f;

            auto nucleonVol = volumeGenerators3d::makeNucleon(dims, domain, np);
            auto [nMin, nMax] = volumeGenerators3d::valueRange(*nucleonVol);

            MarchingCubesParams mc;
            mc.isovalue = nMax * 0.25f;
            mc.computeNormals = true;
            const auto iso = MarchingCubes::extract(*nucleonVol, mc);

            if (!iso.empty()) {
                IsosurfaceMaterialParams mat;
                mat.baseColor = Color(0.25f, 0.65f, 0.90f, 1.0f);  // sky blue
                mat.metalness = 0.5f;
                mat.gloss = 0.88f;
                mat.twoSidedLighting = true;

                auto result = createIsosurfaceMesh(device, iso, mat);
                if (result.mesh) {
                    auto* entity = createEntityWithMeshInstance(
                        engine, result.mesh.get(), result.material.get(),
                        {8.0f, 0.0f, 0.0f}, 10.0f);
                    root->addChild(entity);
                    s_isoResources.push_back(std::move(result));
                    spdlog::info("[Mode4] Nucleon: {} tris", iso.triangleCount());
                }
            }
        }

        return root;
    }

    /// Isosurface layer descriptors for Mode 5 temporal visualization.
    /// Uses 3 nested translucent layers (like Mode 1) so the shape is readable.
    struct Mode5Layer {
        float threshold;   ///< Fraction of value range.
        Color  color;
    };
    static constexpr int kMode5LayerCount = 3;
    static const Mode5Layer kMode5Layers[kMode5LayerCount] = {
        { 0.05f, Color(0.85f, 0.92f, 1.0f, 0.20f) },  // outer cloud
        { 0.15f, Color(0.90f, 0.95f, 1.0f, 0.45f) },  // mid cloud
        { 0.35f, Color(1.00f, 1.00f, 1.0f, 0.75f) },  // dense core
    };

    /// Mode 5: Temporal navigation — Isabel cloud density over 48 timesteps.
    ///
    /// Builds multiple nested isosurface layers from the initial timestep.
    /// The main loop calls rebuildMode5() whenever the displayed timestep changes.
    static Entity* buildMode5(GraphicsDevice* device, Engine* engine,
                              const std::shared_ptr<Volume3D>& initialVolume)
    {
        spdlog::info("[Mode5] Building temporal navigation mode...");

        auto* root = new Entity();
        root->setEngine(engine);

        if (!initialVolume || !initialVolume->valid()) {
            spdlog::warn("[Mode5] No initial volume — mode will be empty");
            return root;
        }

        auto [vMin, vMax] = volumeGenerators3d::valueRange(*initialVolume);
        const float range = std::max(vMax - vMin, 1.0e-6f);
        int totalTris = 0;

        for (int li = 0; li < kMode5LayerCount; ++li) {
            const float isoVal = vMin + range * kMode5Layers[li].threshold;

            MarchingCubesParams mc;
            mc.isovalue = isoVal;
            mc.computeNormals = true;
            const auto iso = MarchingCubes::extract(*initialVolume, mc);

            if (!iso.empty()) {
                IsosurfaceMaterialParams mat;
                mat.baseColor = kMode5Layers[li].color;
                mat.metalness = 0.0f;
                mat.gloss = 0.3f;
                mat.twoSidedLighting = true;

                auto result = createIsosurfaceMesh(device, iso, mat);
                if (result.mesh) {
                    auto* entity = createEntityWithMeshInstance(
                        engine, result.mesh.get(), result.material.get());
                    root->addChild(entity);
                    s_mode5Resources.push_back(std::move(result));
                    totalTris += static_cast<int>(iso.triangleCount());
                }
            }
        }

        spdlog::info("[Mode5] Initial: {} layers, {} total tris (timestep 0)",
            kMode5LayerCount, totalTris);
        return root;
    }

    /// Rebuild Mode 5 isosurface layers from a new volume.
    /// Tears down old children and GPU resources, re-extracts via marching cubes.
    static void rebuildMode5(GraphicsDevice* device, Engine* engine,
                             Entity* modeRoot, const Volume3D& volume,
                             float /*isovalue*/)
    {
        if (!modeRoot) return;

        // Remove old children. removeChild hands back the owning pointer, so
        // letting it fall out of scope is what frees the node.
        while (!modeRoot->children().empty()) {
            const auto owned = modeRoot->removeChild(modeRoot->children().back().get());
        }
        s_mode5Resources.clear();

        auto [vMin, vMax] = volumeGenerators3d::valueRange(volume);
        const float range = std::max(vMax - vMin, 1.0e-6f);

        for (int li = 0; li < kMode5LayerCount; ++li) {
            const float isoVal = vMin + range * kMode5Layers[li].threshold;

            MarchingCubesParams mc;
            mc.isovalue = isoVal;
            mc.computeNormals = true;
            const auto iso = MarchingCubes::extract(volume, mc);

            if (!iso.empty()) {
                IsosurfaceMaterialParams mat;
                mat.baseColor = kMode5Layers[li].color;
                mat.metalness = 0.0f;
                mat.gloss = 0.3f;
                mat.twoSidedLighting = true;

                auto result = createIsosurfaceMesh(device, iso, mat);
                if (result.mesh) {
                    auto* entity = createEntityWithMeshInstance(
                        engine, result.mesh.get(), result.material.get());
                    modeRoot->addChild(entity);
                    s_mode5Resources.push_back(std::move(result));
                }
            }
        }
    }

    // ── Main ─────────────────────────────────────────────────────────────

    int runInviwoVisualDemo()
    {
        log::init();
        log::set_level_debug();

        spdlog::info("*** VisuTwin Inviwo Visual Demo Started ***");

        // ── SDL setup ──────────────────────────────────────────────────

        SDL_SetHint(SDL_HINT_RENDER_DRIVER, "metal");
        SDL_Init(SDL_INIT_VIDEO);

        auto* window = SDL_CreateWindow(
            "VisuTwin — Hurricane Isabel Multi-Modal Visualization",
            WINDOW_WIDTH, WINDOW_HEIGHT,
            SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_RESIZABLE
        );
        if (!window) {
            std::cerr << "SDL Window Creation Failed" << std::endl;
            SDL_Quit();
            return -1;
        }

        auto* sdlRenderer = SDL_CreateRenderer(window, nullptr);
        if (!sdlRenderer) {
            std::cerr << "SDL Renderer Creation Failed" << std::endl;
            SDL_DestroyWindow(window);
            SDL_Quit();
            return -1;
        }
        SDL_SetRenderVSync(sdlRenderer, SDL_RENDERER_VSYNC_ADAPTIVE);

        auto* swapchain = static_cast<CA::MetalLayer*>(SDL_GetRenderMetalLayer(sdlRenderer));
        if (!swapchain) {
            std::cerr << "Unable to get render Metal layer" << std::endl;
            SDL_DestroyRenderer(sdlRenderer);
            SDL_DestroyWindow(window);
            SDL_Quit();
            return -1;
        }

        auto device = createGraphicsDevice(
            GraphicsDeviceOptions{.swapChain = swapchain, .window = window}
        );
        if (!device) {
            std::cerr << "Unable to create graphics device" << std::endl;
            SDL_DestroyRenderer(sdlRenderer);
            SDL_DestroyWindow(window);
            SDL_Quit();
            return -1;
        }

        // ── Engine setup ───────────────────────────────────────────────

        AppOptions createOptions;
        auto graphicsDevice = std::shared_ptr<GraphicsDevice>(std::move(device));
        createOptions.graphicsDevice = graphicsDevice;
        // CameraControls reads the engine's input devices; the loop below feeds them.
        createOptions.keyboard = std::make_shared<Keyboard>();
        createOptions.mouse = std::make_shared<Mouse>();
        createOptions.touch = std::make_shared<TouchDevice>();
        createOptions.registerComponentSystem<RenderComponentSystem>();
        createOptions.registerComponentSystem<CameraComponentSystem>();
        createOptions.registerComponentSystem<AnimationComponentSystem>();
        createOptions.registerComponentSystem<LightComponentSystem>();
        createOptions.registerComponentSystem<ScriptComponentSystem>();

        auto engine = std::make_shared<Engine>(window);
        engine->init(createOptions);
        engine->setCanvasFillMode(FillMode::FILLMODE_FILL_WINDOW);
        engine->setCanvasResolution(ResolutionMode::RESOLUTION_AUTO);
        engine->start();

        auto scene = engine->scene();
        scene->setAmbientLight(0.45f, 0.45f, 0.50f);
        scene->setDebugNormalMapsEnabled(false);
        scene->setExposure(1.4f);
        scene->setToneMapping(TONEMAP_NEUTRAL);

        // Environment
        static const auto helipad = std::make_unique<Asset>(
            "helipad-env-atlas",
            AssetType::TEXTURE,
            examplesAssetsPath + "/cubemaps/table-mountain-env-atlas.png",
            AssetData{
                .type = TextureType::TEXTURETYPE_RGBP,
                .mipmaps = false
            }
        );

        scene->setSkyboxMip(2);
        scene->setSkyboxIntensity(0.3f);
        const auto helipadResource = helipad->resource();
        if (helipadResource) {
            // Use env atlas for PBR lighting only (reflections/IBL),
            // not as the visible skybox — the camera clear color provides the sky.
            scene->setEnvAtlas(std::get<Texture*>(*helipadResource));
        }

        // ── Lights ─────────────────────────────────────────────────────

        auto* keyLight = new Entity();
        keyLight->setEngine(engine.get());
        auto* keyLightComp = static_cast<LightComponent*>(keyLight->addComponent<LightComponent>());
        if (keyLightComp) {
            keyLightComp->setCastShadows(true);
            keyLightComp->setShadowResolution(1024);
            keyLightComp->setShadowDistance(50.0f);
            keyLightComp->setShadowBias(0.005f);
        }
        keyLight->setLocalEulerAngles(55, 40, 0);
        engine->root()->addChild(keyLight);

        auto* fillLight = new Entity();
        fillLight->setEngine(engine.get());
        auto* fillLightComp = static_cast<LightComponent*>(fillLight->addComponent<LightComponent>());
        fillLight->setLocalEulerAngles(30, -120, 0);
        if (fillLightComp) {
            fillLightComp->setIntensity(0.7f);
            fillLightComp->setColor(Color(0.8f, 0.85f, 1.0f, 1.0f));
        }
        engine->root()->addChild(fillLight);

        // Rim/back light — lifts dark edges
        auto* rimLight = new Entity();
        rimLight->setEngine(engine.get());
        auto* rimLightComp = static_cast<LightComponent*>(rimLight->addComponent<LightComponent>());
        rimLight->setLocalEulerAngles(-20, 180, 0);
        if (rimLightComp) {
            rimLightComp->setIntensity(0.5f);
            rimLightComp->setColor(Color(0.9f, 0.85f, 0.8f, 1.0f));
        }
        engine->root()->addChild(rimLight);

        // ── Earth ground (receives shadows, Mode 1 only) ─────────────
        Entity* earthEntity = nullptr;
        {
            earthEntity = new Entity();
            earthEntity->setEngine(engine.get());
            auto* earthRender = static_cast<RenderComponent*>(
                earthEntity->addComponent<RenderComponent>());
            if (earthRender) {
                auto earthMat = std::make_shared<StandardMaterial>();
                earthMat->setDiffuse(Color(0.12f, 0.30f, 0.10f, 1.0f));
                earthMat->setSpecular(Color(0.05f, 0.05f, 0.05f, 1.0f));
                earthMat->setMetalness(0.0f);
                earthMat->setGloss(0.08f);
                s_groundMaterial = earthMat;

                earthRender->setMaterial(earthMat.get());
                earthRender->setType("sphere");
                earthRender->setCastShadows(false);
                earthRender->setReceiveShadows(true);
            }
            // Top of sphere at Y = -255 + 250 = -5 (storm ~5 units above)
            earthEntity->setLocalPosition(0, -255.0f, 0);
            earthEntity->setLocalScale(500, 500, 500);
            engine->root()->addChild(earthEntity);
        }

        // ── Try loading real data ──────────────────────────────────────

        std::shared_ptr<Volume3D> isabelCloudVolume;

        // Attempt to find PVM or Isabel data
        {
            const std::string pvmPath = findPvmFile("Isabel-Cloud.pvm");
            if (!pvmPath.empty()) {
                auto pvmResult = loadPvm(pvmPath);
                if (pvmResult.success) {
                    isabelCloudVolume = pvmResult.volume;
                    spdlog::info("[Data] Loaded Isabel-Cloud.pvm: {}x{}x{} ({})",
                        isabelCloudVolume->dims[0], isabelCloudVolume->dims[1], isabelCloudVolume->dims[2],
                        pvmResult.header.wasCompressed ? "DDS-decompressed" : "uncompressed");
                }
            }

            if (!isabelCloudVolume) {
                const std::string isabelDir = findIsabelDataDir();
                if (!isabelDir.empty()) {
                    spdlog::info("[Data] Isabel binary data directory found: {}", isabelDir);
                    // Could load raw Isabel .bin files here as additional data source
                } else {
                    spdlog::info("[Data] No real data found — using procedural generators for all modes");
                }
            }
        }

        // ── Temporal navigation setup ────────────────────────────────────

        std::shared_ptr<TimestepCache<Volume3D>> temporalCache;
        TimelineState timeline;
        timeline.totalTimesteps = IsabelConfig::totalTimesteps;  // 48

        {
            const std::string isabelDir = findIsabelDataDir();
            if (!isabelDir.empty()) {
                IsabelConfig isabelCfg;
                isabelCfg.dataDir = isabelDir;
                constexpr int subsample = 4;  // 125×125×25 ≈ 1.5 MB/timestep

                TimestepCacheConfig cacheConfig;
                cacheConfig.capacity = 12;
                cacheConfig.totalTimesteps = IsabelConfig::totalTimesteps;
                cacheConfig.prefetchAhead = 3;
                cacheConfig.prefetchBehind = 1;

                auto loader = [isabelCfg, subsample](int timestepIndex) -> std::shared_ptr<Volume3D> {
                    auto result = loadIsabelScalar(
                        IsabelVariable::Cloud, timestepIndex + 1, isabelCfg, subsample);
                    if (result.success && result.volume) {
                        auto& vol = result.volume;
                        const float maxExtent = std::max({
                            vol->domain.extentX(),
                            vol->domain.extentY(),
                            vol->domain.extentZ()
                        });
                        if (maxExtent > 1.0e-6f) {
                            const float scale = 20.0f / maxExtent;
                            vol->domain.min[0] *= scale;
                            vol->domain.min[1] *= scale;
                            vol->domain.min[2] *= scale;
                            vol->domain.max[0] *= scale;
                            vol->domain.max[1] *= scale;
                            vol->domain.max[2] *= scale;
                        }
                        return vol;
                    }
                    return nullptr;
                };

                temporalCache = std::make_shared<TimestepCache<Volume3D>>(loader, cacheConfig);

                // Preload first timestep synchronously for initial display
                temporalCache->requestTimestep(0);
                temporalCache->waitForReady(0, std::chrono::milliseconds(5000));

                // Kick off prefetch for the first few timesteps so animation
                // has data available as soon as Mode 5 starts playing.
                for (int t = 1; t <= std::min(cacheConfig.capacity - 1,
                                               cacheConfig.totalTimesteps - 1); ++t) {
                    temporalCache->requestTimestep(t);
                }

                const auto budget = calculateMemoryBudget({125, 125, 25}, 1, cacheConfig.capacity);
                spdlog::info("[Temporal] Cache: {} slots × {:.1f} MB = {:.1f} MB total",
                    cacheConfig.capacity, budget.totalMB / cacheConfig.capacity, budget.totalMB);
            } else {
                spdlog::info("[Temporal] No Isabel binary data — Mode 5 will use procedural fallback");
            }
        }

        // ── Build all 5 modes ──────────────────────────────────────────

        spdlog::info("");
        spdlog::info("Building visualization modes...");

        Entity* modes[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        modes[0] = buildMode1(graphicsDevice.get(), engine.get(), isabelCloudVolume);
        modes[1] = buildMode2(graphicsDevice.get(), engine.get());
        modes[2] = buildMode3(graphicsDevice.get(), engine.get());
        modes[3] = buildMode4(graphicsDevice.get(), engine.get());

        // Mode 5: temporal — use first cached timestep or procedural fallback
        {
            std::shared_ptr<Volume3D> initialVol;
            if (temporalCache) {
                initialVol = temporalCache->getTimestep(0);
            }
            if (!initialVol) {
                // Procedural fallback: flat cloud layer (Y-up, thin in Y)
                const Vec3i dims = {80, 20, 80};
                const Domain3D domain{{-10.0f, -1.5f, -10.0f}, {10.0f, 1.5f, 10.0f}};
                initialVol = volumeGenerators3d::makeCloudLayer(dims, domain, 0.0f);
                timeline.totalTimesteps = 100;  // virtual timesteps for procedural
            }
            modes[4] = buildMode5(graphicsDevice.get(), engine.get(), initialVol);
        }

        // Add all modes to the scene, then disable inactive ones.
        // NOTE: setEnabled(false) must be called AFTER addChild so that
        // the hierarchy state propagates correctly to child entities.
        int currentMode = 0;
        for (int i = 0; i < 5; ++i) {
            if (modes[i]) {
                modes[i]->setEngine(engine.get());
                engine->root()->addChild(modes[i]);
                if (i != currentMode) {
                    modes[i]->setEnabled(false);
                }
            }
        }

        // ── Camera ─────────────────────────────────────────────────────

        auto* camera = new Entity();
        camera->setEngine(engine.get());
        auto* cameraComp = static_cast<CameraComponent*>(camera->addComponent<CameraComponent>());
        camera->addComponent<ScriptComponent>();
        engine->root()->addChild(camera);

        // Compute initial orbit from Mode 1's actual geometry AABB
        const auto initBbox = calcEntityAABB(modes[currentMode]);
        const float sceneRadius = std::max(initBbox.halfExtents().length(), 1.0f);
        const float initOrbitDist = std::max(sceneRadius * 2.5f, 30.0f);

        // Set far clip large enough to see the entire scene
        if (cameraComp && cameraComp->camera()) {
            cameraComp->camera()->setFarClip(std::max(initOrbitDist * 10.0f, 5000.0f));
            cameraComp->camera()->setClearColor(Color(0.53f, 0.72f, 0.92f, 1.0f));
        }

        // Position the camera looking at the scene center
        const auto center = initBbox.center();
        camera->setPosition(center.getX(), center.getY() + sceneRadius * 0.3f, center.getZ() + initOrbitDist);

        auto* cameraControls = camera->script()->create<CameraControls>();
        cameraControls->setFocusPoint(center);
        cameraControls->setEnableFly(false);

        // Scale movement speeds proportionally to scene size
        const float speedScale = std::max(sceneRadius / 10.0f, 1.0f);
        cameraControls->setMoveSpeed(40.0f * speedScale);
        cameraControls->setMoveFastSpeed(80.0f * speedScale);
        cameraControls->setMoveSlowSpeed(10.0f * speedScale);
        cameraControls->setOrbitDistance(initOrbitDist);
        cameraControls->setAutoFarClip(true, 10.0f, 5000.0f);
        cameraControls->storeResetState();

        spdlog::info("[Camera] Scene radius: {:.1f}, orbit dist: {:.1f}, far clip: {:.0f}",
            sceneRadius, initOrbitDist, std::max(initOrbitDist * 10.0f, 5000.0f));

        // ── Mode switching (defined after camera so we can auto-focus) ──

        auto switchMode = [&](int newMode) {
            if (newMode == currentMode || newMode < 0 || newMode > 4) return;
            if (modes[currentMode]) modes[currentMode]->setEnabled(false);
            currentMode = newMode;
            if (modes[currentMode]) modes[currentMode]->setEnabled(true);

            // Ground sphere only visible in Mode 1
            if (earthEntity) earthEntity->setEnabled(currentMode == 0);

            // Auto-focus camera on the new mode's geometry
            if (modes[currentMode] && cameraControls) {
                const auto bbox = calcEntityAABB(modes[currentMode]);
                const float radius = std::max(bbox.halfExtents().length(), 1.0f);
                const float orbitDist = std::max(radius * 2.5f, 10.0f);
                cameraControls->focus(bbox.center(), orbitDist);

                // Adjust far clip and move speeds for the new scene scale
                if (cameraComp && cameraComp->camera()) {
                    cameraComp->camera()->setFarClip(std::max(orbitDist * 10.0f, 5000.0f));
                }
                const float sp = std::max(radius / 10.0f, 1.0f);
                cameraControls->setMoveSpeed(40.0f * sp);
                cameraControls->setMoveFastSpeed(80.0f * sp);
                cameraControls->setMoveSlowSpeed(10.0f * sp);
            }

            const char* names[] = {
                "Tornado + Plume", "Tangle Isosurface",
                "Nucleon + Sensors", "Metaball Gallery", "Temporal Navigation"
            };
            spdlog::info("Switched to Mode {} ({})", newMode + 1, names[newMode]);
        };

        if (cameraComp) {
            auto taa = cameraComp->taa();
            taa.enabled = true;
            taa.highQuality = true;
            taa.jitter = 0.7f;
            cameraComp->setTaa(taa);

            auto ssao = cameraComp->ssao();
            ssao.enabled = true;
            ssao.blurEnabled = true;
            ssao.radius = 30.0f;
            ssao.samples = 12;
            ssao.intensity = 0.25f;
            ssao.power = 4.0f;
            cameraComp->setSsao(ssao);

            auto& rendering = cameraComp->rendering();
            // Bloom intensity compounds across mip levels after the additive-upsample fix
            // (visutwin-canvas ac18485). A pre-fix 0.3 was equivalent to ~N×0.3 now, which
            // washed the scene into a foggy haze. Match the PlayCanvas reference default.
            rendering.bloomIntensity = 0.03f;
            cameraComp->setRendering(rendering);
        }

        // ── Transfer function preset cycling ───────────────────────────

        const auto tfNames = presets::names();
        int currentTfIndex = 7; // Start with turbo

        spdlog::info("");
        spdlog::info("=== VisuTwin Inviwo Visual Demo Ready ===");
        spdlog::info("Controls:");
        spdlog::info("  1-5       Switch visualization mode");
        spdlog::info("  C         Cycle transfer function preset");
        spdlog::info("  T         Toggle TAA");
        spdlog::info("  N         Toggle normal debug");
        spdlog::info("  F         Focus camera   R  Reset camera");
        spdlog::info("  ESC       Quit");
        spdlog::info("");
        spdlog::info("Mode 5 (Temporal Navigation) controls:");
        spdlog::info("  SPACE     Play/pause");
        spdlog::info("  LEFT/RIGHT  Step backward/forward");
        spdlog::info("  [/]       Decrease/increase speed");
        spdlog::info("  HOME/END  Jump to start/end");
        spdlog::info("  L         Toggle looping");
        spdlog::info("  I         Cycle interpolation (nearest/linear/catmull-rom)");
        spdlog::info("  S         Toggle temporal statistics overlay");
        spdlog::info("  G         Cycle statistic type");
        spdlog::info("  +/-       Adjust isovalue");
        spdlog::info("");
        spdlog::info("Current mode: 1 (Tornado + Plume), TF: {}", tfNames[currentTfIndex]);

        // ── ImGui overlay ─────────────────────────────────────────────

        auto* metalDevice = static_cast<MetalGraphicsDevice*>(graphicsDevice.get());
        ImGuiOverlay imguiOverlay;
        imguiOverlay.init(metalDevice, window);

        bool showOverlay = true;

        // Mode names for HUD display
        const char* modeNames[] = {
            "Tornado + Plume", "Tangle Isosurface",
            "Nucleon + Sensors", "Metaball Gallery", "Temporal Navigation"
        };

        // Register "postrender" callback to render ImGui after all 3D passes
        // but before the frame is presented.
        engine->on("postrender", [&]() {
            // Update window dimensions + view-projection for 3D label projection
            int ww = 0, wh = 0;
            SDL_GetWindowSize(window, &ww, &wh);
            imguiOverlay.setWindowSize(ww, wh);

            if (cameraComp && cameraComp->camera()) {
                const Matrix4 view = camera->worldTransform().inverse();
                const Matrix4& proj = cameraComp->camera()->projectionMatrix();
                imguiOverlay.setViewProjection(proj * view);
            }

            imguiOverlay.beginFrame();

            if (!showOverlay) {
                imguiOverlay.endFrame();
                imguiOverlay.renderToGPU();
                return;
            }

            // ── Status bar (top-right) ───────────────────────────────
            {
                const float panelW = 280.0f;
                ImGui::SetNextWindowPos(
                    ImVec2(static_cast<float>(ww) - panelW - 16.0f, 16.0f),
                    ImGuiCond_Always);
                ImGui::SetNextWindowSize(ImVec2(panelW, 0.0f));
                ImGui::Begin("##StatusPanel", nullptr,
                    ImGuiWindowFlags_NoTitleBar |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_AlwaysAutoResize);

                ImGui::TextColored(ImVec4(0.22f, 0.74f, 0.97f, 1.0f), "VisuTwin Canvas");
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.6f), "v0.1");

                ImGui::Separator();

                ImGui::Text("Mode %d: %s", currentMode + 1, modeNames[currentMode]);
                ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.8f),
                    "TF: %s", tfNames[currentTfIndex].c_str());

                // Frame time (smoothed via ImGui's own delta)
                const float imDt = ImGui::GetIO().DeltaTime;
                static float smoothDt = 0.016f;
                smoothDt = smoothDt * 0.95f + imDt * 0.05f;
                ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.8f),
                    "%.1f FPS (%.2f ms)", 1.0f / smoothDt, smoothDt * 1000.0f);

                ImGui::End();
            }

            // ── Mode 5: Temporal control panel (bottom) ──────────────
            if (currentMode == 4) {
                const float barH = 60.0f;
                ImGui::SetNextWindowPos(
                    ImVec2(16.0f, static_cast<float>(wh) - barH - 16.0f),
                    ImGuiCond_Always);
                ImGui::SetNextWindowSize(
                    ImVec2(static_cast<float>(ww) - 32.0f, barH));
                ImGui::Begin("##TimelineBar", nullptr,
                    ImGuiWindowFlags_NoTitleBar |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoSavedSettings);

                // Play/pause + timeline scrubber
                if (ImGui::Button(timeline.playing ? "||" : ">", ImVec2(28, 28))) {
                    timeline.togglePlayback();
                }
                ImGui::SameLine();

                float scrubTime = static_cast<float>(timeline.currentTime);
                ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 220.0f);
                if (ImGui::SliderFloat("##timeline", &scrubTime, 0.0f,
                        static_cast<float>(timeline.totalTimesteps - 1), "t = %.1f")) {
                    timeline.currentTime = scrubTime;
                    timeline.playing = false;
                }
                ImGui::SameLine();

                ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.8f),
                    "Speed: %.1fx  %s  %s",
                    timeline.playbackSpeed,
                    timeline.looping ? "Loop" : "Once",
                    timeline.interpMode == TemporalInterpolation::Nearest ? "Near" :
                    timeline.interpMode == TemporalInterpolation::Linear ? "Lerp" : "CR");

                ImGui::End();
            }

            // ── Keyboard shortcut hint (bottom-left) ─────────────────
            {
                ImGui::SetNextWindowPos(ImVec2(16.0f, static_cast<float>(wh) - 30.0f),
                    ImGuiCond_Always);
                ImGui::SetNextWindowBgAlpha(0.0f);
                ImGui::Begin("##Hints", nullptr,
                    ImGuiWindowFlags_NoTitleBar |
                    ImGuiWindowFlags_NoResize |
                    ImGuiWindowFlags_AlwaysAutoResize |
                    ImGuiWindowFlags_NoMove |
                    ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoSavedSettings |
                    ImGuiWindowFlags_NoFocusOnAppearing |
                    ImGuiWindowFlags_NoBringToFrontOnFocus |
                    ImGuiWindowFlags_NoNav);
                ImGui::TextColored(ImVec4(0.58f, 0.64f, 0.72f, 0.35f),
                    "1-5: Mode  C: TF  T: TAA  F: Focus  R: Reset");
                ImGui::End();
            }

            imguiOverlay.endFrame();
            imguiOverlay.renderToGPU();
        });

        // ── Main loop ──────────────────────────────────────────────────

        bool running = true;
        uint64_t frameCounter = 0;
        const uint64_t perfFreq = SDL_GetPerformanceFrequency();
        uint64_t prevCounter = SDL_GetPerformanceCounter();

        while (running) {
            // Wait for the frame slot and the display BEFORE polling input, so the frame
            // shows input as fresh as it can be.
            engine->waitForNextFrame();
            SDL_Event event;
            while (SDL_PollEvent(&event)) {
                // Forward events to ImGui first
                imguiOverlay.processEvent(event);
                // The engine's devices drive CameraControls (orbit, pan, wheel and touch zoom);
                // a drag that starts on the panel must not also move the camera.
                engine->handleInputEvent(event);
                if (cameraControls) {
                    cameraControls->setInputBlocked(imguiOverlay.wantCaptureMouse());
                }

                // Skip camera/mode events if ImGui is consuming input
                if (imguiOverlay.wantCaptureKeyboard() &&
                    (event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_KEY_UP)) {
                    continue;
                }
                if (imguiOverlay.wantCaptureMouse() &&
                    (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                     event.type == SDL_EVENT_MOUSE_BUTTON_UP ||
                     event.type == SDL_EVENT_MOUSE_MOTION ||
                     event.type == SDL_EVENT_MOUSE_WHEEL)) {
                    continue;
                }

                if (event.type == SDL_EVENT_QUIT) {
                    running = false;
                } else if (event.type == SDL_EVENT_KEY_DOWN) {
                    const auto key = event.key.key;

                    if (key == SDLK_ESCAPE) {
                        running = false;
                    } else if (key == SDLK_1) {
                        switchMode(0);
                    } else if (key == SDLK_2) {
                        switchMode(1);
                    } else if (key == SDLK_3) {
                        switchMode(2);
                    } else if (key == SDLK_4) {
                        switchMode(3);
                    } else if (key == SDLK_5) {
                        switchMode(4);
                    } else if (key == SDLK_SPACE && currentMode == 4) {
                        timeline.togglePlayback();
                        spdlog::info("[Mode5] {}", timeline.statusString());
                    } else if (key == SDLK_RIGHT && currentMode == 4) {
                        timeline.stepForward();
                        spdlog::info("[Mode5] Step → t={}", timeline.currentTime);
                    } else if (key == SDLK_LEFT && currentMode == 4) {
                        timeline.stepBackward();
                        spdlog::info("[Mode5] Step ← t={}", timeline.currentTime);
                    } else if (key == SDLK_RIGHTBRACKET && currentMode == 4) {
                        timeline.increaseSpeed();
                        spdlog::info("[Mode5] Speed: {}x", timeline.playbackSpeed);
                    } else if (key == SDLK_LEFTBRACKET && currentMode == 4) {
                        timeline.decreaseSpeed();
                        spdlog::info("[Mode5] Speed: {}x", timeline.playbackSpeed);
                    } else if (key == SDLK_HOME && currentMode == 4) {
                        timeline.jumpToStart();
                        spdlog::info("[Mode5] Jump to start");
                    } else if (key == SDLK_END && currentMode == 4) {
                        timeline.jumpToEnd();
                        spdlog::info("[Mode5] Jump to end");
                    } else if (key == SDLK_L && currentMode == 4) {
                        timeline.looping = !timeline.looping;
                        spdlog::info("[Mode5] Loop: {}", timeline.looping ? "ON" : "OFF");
                    } else if (key == SDLK_I && currentMode == 4) {
                        timeline.cycleInterpolation();
                        spdlog::info("[Mode5] Interpolation: {}",
                            timeline.interpMode == TemporalInterpolation::Nearest ? "Nearest" :
                            timeline.interpMode == TemporalInterpolation::Linear ? "Linear" : "Catmull-Rom");
                    } else if (key == SDLK_S && currentMode == 4) {
                        timeline.showStats = !timeline.showStats;
                        if (timeline.showStats) {
                            spdlog::info("[Mode5] Stats: {} (window={})",
                                temporalStatName(timeline.statType), timeline.statsWindowSize);
                        } else {
                            spdlog::info("[Mode5] Stats: OFF");
                        }
                    } else if (key == SDLK_G && currentMode == 4) {
                        timeline.cycleStatType();
                        spdlog::info("[Mode5] Stat type: {}", temporalStatName(timeline.statType));
                    } else if (key == SDLK_H) {
                        showOverlay = !showOverlay;
                        spdlog::info("Overlay: {}", showOverlay ? "ON" : "OFF");
                    } else if (key == SDLK_C) {
                        // Cycle TF preset
                        currentTfIndex = (currentTfIndex + 1) % static_cast<int>(tfNames.size());
                        spdlog::info("Transfer function: {}", tfNames[currentTfIndex]);
                    } else if (key == SDLK_T && cameraComp) {
                        auto taa = cameraComp->taa();
                        taa.enabled = !taa.enabled;
                        cameraComp->setTaa(taa);
                        spdlog::info("TAA: {}", taa.enabled ? "ON" : "OFF");
                    } else if (key == SDLK_N) {
                        const bool enabled = !scene->debugNormalMapsEnabled();
                        scene->setDebugNormalMapsEnabled(enabled);
                        spdlog::info("Normal debug: {}", enabled ? "ON" : "OFF");
                    } else if (key == SDLK_F && cameraControls) {
                        if (modes[currentMode]) {
                            const auto bbox = calcEntityAABB(modes[currentMode]);
                            const float radius = std::max(bbox.halfExtents().length(), 1.0f);
                            const float orbitDist = std::max(radius * 2.5f, 8.0f);
                            cameraControls->focus(bbox.center(), orbitDist);
                            if (cameraComp && cameraComp->camera()) {
                                cameraComp->camera()->setFarClip(std::max(orbitDist * 10.0f, 5000.0f));
                            }
                        }
                    } else if (key == SDLK_R && cameraControls) {
                        cameraControls->reset();
                    }
                }
            }

            const uint64_t nowCounter = SDL_GetPerformanceCounter();
            const double dtSeconds = static_cast<double>(nowCounter - prevCounter) / static_cast<double>(perfFreq);
            prevCounter = nowCounter;

            // ── Mode 5: temporal update ──────────────────────────────
            if (currentMode == 4) {
                static int lastDisplayedStep = -1;
                static bool lastShowStats = false;
                static TemporalStatType lastStatType = TemporalStatType::Mean;

                timeline.update(dtSeconds);
                const int currentStep = std::clamp(
                    static_cast<int>(std::floor(timeline.currentTime)),
                    0, timeline.totalTimesteps - 1);

                // For data-backed paths, rebuild only when the integer step
                // changes.  For the procedural fallback, rebuild every frame
                // while playing so the continuous-time spiral rotation is smooth.
                const bool isProceduralPath = !temporalCache;
                const bool stepChanged =
                    (currentStep != lastDisplayedStep) ||
                    (timeline.showStats != lastShowStats) ||
                    (timeline.showStats && timeline.statType != lastStatType);
                const bool needsRebuild =
                    stepChanged || (isProceduralPath && timeline.playing);

                if (needsRebuild && modes[4]) {
                    std::shared_ptr<Volume3D> displayVol;

                    if (timeline.showStats && temporalCache) {
                        // Compute temporal statistic
                        TemporalStatisticsComputer computer(temporalCache.get());
                        auto result = computer.compute(
                            timeline.statType, currentStep, timeline.statsWindowSize);
                        displayVol = result.volume;
                        if (displayVol) {
                            spdlog::info("[Mode5] Stats {} @ t={}: {:.1f} ms ({} samples)",
                                temporalStatName(timeline.statType),
                                currentStep + 1, result.computeTimeMs, result.actualSamples);
                        }
                    } else if (temporalCache) {
                        // Interpolated volume
                        TemporalInterpolator<Volume3D> interp(
                            temporalCache.get(), timeline.totalTimesteps);
                        interp.setMode(timeline.interpMode);
                        displayVol = interp.interpolate(timeline.currentTime);

                        // Drive prefetching
                        temporalCache->updatePrefetch(
                            currentStep,
                            timeline.playing ? timeline.direction : 0,
                            frameCounter);
                    } else {
                        // Procedural fallback: regenerate cloud at continuous time
                        // so the spiral rotation is smooth frame-to-frame.
                        const Vec3i dims = {80, 20, 80};
                        const Domain3D domain{{-10.0f, -1.5f, -10.0f},
                                              {10.0f, 1.5f, 10.0f}};
                        const float t = static_cast<float>(timeline.currentTime) * 0.1f;
                        displayVol = volumeGenerators3d::makeCloudLayer(
                            dims, domain, t);
                    }

                    if (displayVol && displayVol->valid()) {
                        rebuildMode5(graphicsDevice.get(), engine.get(),
                                     modes[4], *displayVol, 0.0f);
                    }

                    lastDisplayedStep = currentStep;
                    lastShowStats = timeline.showStats;
                    lastStatType = timeline.statType;
                }
            }

            engine->update(static_cast<float>(dtSeconds));
            engine->render();
            ++frameCounter;
        }

        // ── Cleanup ────────────────────────────────────────────────────

        // Correct destruction order to avoid SIGSEGV on exit:
        //  1. Engine — destroys entity tree, components, MeshInstances
        //     (raw pointers to Mesh/Material, but shared_ptrs stay in static vecs)
        //  2. Static resource vectors — release shared_ptr<VertexBuffer/IndexBuffer/
        //     Mesh/Material>.  VertexBuffer dtor accesses _device, so device must
        //     still be alive here.
        //  3. GraphicsDevice — safe now that no buffers reference it.
        // Shut down ImGui before engine destruction
        imguiOverlay.shutdown();

        // Shut down temporal cache thread before destroying engine
        if (temporalCache) {
            temporalCache->shutdown();
        }

        engine.reset();
        s_tubeResources.clear();
        s_isoResources.clear();
        s_glyphResources.clear();
        s_mode5Resources.clear();
        temporalCache.reset();
        graphicsDevice.reset();

        if (sdlRenderer) SDL_DestroyRenderer(sdlRenderer);
        if (window) SDL_DestroyWindow(window);
        SDL_Quit();

        spdlog::info("*** VisuTwin Inviwo Visual Demo Finished ***");
        return 0;
    }

} // namespace vis
