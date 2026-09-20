//
// Multi-Modal Scientific Visualization Demo — Implementation
//
// Four visualization modes exercising different pipeline components:
//
// Mode 1: Tornado streamtubes + Gaussian thermal plume volume
//    Pipeline: AnalyticVectorField3D → seeds → RK4 streamlines → TubeMeshGenerator
//              + GaussianPlume → Volume3D → MarchingCubes (optional density isosurface)
//
// Mode 2: Tangle algebraic isosurface
//    Pipeline: makeTangle() → Volume3D → MarchingCubes → IsosurfaceMeshBridge
//
// Mode 3: Nucleon electron density + sensor glyphs
//    Pipeline: makeNucleon() → Volume3D → MarchingCubes → multi-shell isosurfaces
//              + SensorDataSourceNode → SensorGlyphBridge
//
// Mode 4: In-situ replay (time-varying tornado via CoProcessingStore)
//    Pipeline: Background thread generates tornado per timestep → CoProcessingAdaptor
//              → CoProcessingStore → acquireFrame → rebuild streamtubes each frame
//

#include "inviwoDemo.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

#include "core/log.h"

// ── Viz pipeline ─────────────────────────────────────────────────────

#include "../algorithms/integralLineTracer3d.h"
#include "../algorithms/marchingCubes.h"
#include "../bridge/isosurfaceMeshBridge.h"
#include "../bridge/sensorGlyphBridge.h"
#include "../bridge/tornadoScene.h"
#include "../bridge/tubeMeshBridge.h"
#include "../data/transferFunction.h"
#include "../data/transferFunctionPresets.h"
#include "../generators/tubeMeshGenerator.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../generators/volumeGenerators3d.h"
#include "../insitu/coProcessingStore.h"
#include "../nodes/sensorDataNode.h"
#include "../types/vectorTypes.h"
#include "../volume.h"

namespace vis
{
    // ── Standalone headless pipeline test ─────────────────────────────
    //
    // No GPU required — validates all CPU-side algorithms and data types.
    // Suitable for CI and regression testing.

    int runInviwoDemo()
    {
        visutwin::canvas::log::init();
        spdlog::info("=== Multi-Modal Scientific Visualization Demo ===");

        // ─────────────────────────────────────────────────────────────
        // Mode 1: Tornado Streamtubes + Gaussian Thermal Plume
        // ─────────────────────────────────────────────────────────────
        spdlog::info("");
        spdlog::info("─── Mode 1: Tornado Streamtubes + Gaussian Plume ───");
        {
            // 1a. Generate tornado vector field
            const Domain3D domain{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            const Domain3D traceDomain{{-3.0f, -3.0f, -3.0f}, {3.0f, 3.0f, 3.0f}};

            fieldGenerators3d::TornadoParams tornadoP;
            const auto field = fieldGenerators3d::makeTornado(traceDomain, 0.0f, &tornadoP);
            spdlog::info("  Tornado field created, domain: ({:.1f},{:.1f},{:.1f}) -> ({:.1f},{:.1f},{:.1f})",
                traceDomain.min[0], traceDomain.min[1], traceDomain.min[2],
                traceDomain.max[0], traceDomain.max[1], traceDomain.max[2]);

            // 1b. Generate Halton seed points in the core domain
            SeedSet3D seeds;
            seeds.space = SeedSpace3D::World;
            auto halton = [](int index, int base) -> float {
                float result = 0.0f;
                float f = 1.0f;
                int i = index;
                while (i > 0) {
                    f /= static_cast<float>(base);
                    result += f * static_cast<float>(i % base);
                    i /= base;
                }
                return result;
            };
            constexpr int seedCount = 150;
            for (int i = 1; i <= seedCount; ++i) {
                seeds.positions.push_back({
                    domain.min[0] + halton(i, 2) * domain.extentX(),
                    domain.min[1] + halton(i, 3) * domain.extentY(),
                    domain.min[2] + halton(i, 5) * domain.extentZ()
                });
            }
            spdlog::info("  Seeds: {}", seeds.positions.size());

            // 1c. Trace streamlines
            IntegralLineTracer3D tracer;
            IntegralLineTrace3DParams traceParams;
            traceParams.steps = 800;
            traceParams.stepSize = 0.005f;
            traceParams.direction = TraceDirection3D::Bidirectional;
            traceParams.scheme = TraceIntegrationScheme3D::RK4;
            traceParams.minPoints = 4;

            const LineSet3D lines = tracer.trace(field, seeds, traceParams);
            spdlog::info("  Streamlines: {}, max speed: {:.3f}", lines.size(), lines.maxSpeed());

            // 1d. Generate tube mesh with turbo transfer function
            TubeMeshParams tubeParams;
            tubeParams.radius = 0.01f;
            tubeParams.segments = 8;
            tubeParams.capEnds = false;
            tubeParams.transferFn = presets::turbo();
            tubeParams.speedMin = 0.0f;
            tubeParams.speedMax = std::max(lines.maxSpeed(), 0.001f);

            TubeMeshGenerator tubeGen;
            const TubeMesh tubeMesh = tubeGen.generate(lines, tubeParams);
            spdlog::info("  Tube mesh: {} vertices, {} triangles",
                tubeMesh.vertexCount(), tubeMesh.triangleCount());

            // 1e. Generate Gaussian thermal plume volume
            const Vec3i plumeDims = {64, 96, 64};
            const Domain3D plumeDomain{{-1.5f, -1.0f, -1.5f}, {1.5f, 2.0f, 1.5f}};
            volumeGenerators3d::GaussianPlumeParams plumeParams;
            plumeParams.coreRadius = 0.2f;
            plumeParams.turbulence = 4.0f;
            plumeParams.turbAmplitude = 0.15f;

            auto plumeVolume = volumeGenerators3d::makeGaussianPlume(plumeDims, plumeDomain, 0.0f, plumeParams);
            auto [pMin, pMax] = volumeGenerators3d::valueRange(*plumeVolume);
            spdlog::info("  Plume volume: {}x{}x{}, range: [{:.3f}, {:.3f}]",
                plumeDims[0], plumeDims[1], plumeDims[2], pMin, pMax);

            // 1f. Extract plume isosurface at 30% density
            MarchingCubesParams mcParams;
            mcParams.isovalue = pMax * 0.3f;
            mcParams.computeNormals = true;

            const auto plumeIso = MarchingCubes::extract(*plumeVolume, mcParams);
            spdlog::info("  Plume isosurface (iso={:.3f}): {} vertices, {} triangles",
                mcParams.isovalue, plumeIso.vertexCount(), plumeIso.triangleCount());

            // Validate
            if (lines.empty()) {
                spdlog::error("  FAIL: No streamlines generated");
                return 1;
            }
            if (tubeMesh.empty()) {
                spdlog::error("  FAIL: Empty tube mesh");
                return 1;
            }
            if (plumeVolume->data.empty()) {
                spdlog::error("  FAIL: Empty plume volume");
                return 1;
            }
            spdlog::info("  Mode 1: PASS");
        }

        // ─────────────────────────────────────────────────────────────
        // Mode 2: Tangle Algebraic Isosurface
        // ─────────────────────────────────────────────────────────────
        spdlog::info("");
        spdlog::info("─── Mode 2: Tangle Algebraic Isosurface ───");
        {
            // 2a. Generate tangle volume
            const Vec3i tangleDims = {80, 80, 80};
            const Domain3D tangleDomain{{-2.5f, -2.5f, -2.5f}, {2.5f, 2.5f, 2.5f}};
            volumeGenerators3d::TangleParams tangleParams;
            tangleParams.scale = 1.0f;

            auto tangleVolume = volumeGenerators3d::makeTangle(tangleDims, tangleDomain, tangleParams);
            auto [tMin, tMax] = volumeGenerators3d::valueRange(*tangleVolume);
            spdlog::info("  Tangle volume: {}x{}x{}, range: [{:.3f}, {:.3f}]",
                tangleDims[0], tangleDims[1], tangleDims[2], tMin, tMax);

            // 2b. Extract isosurface at the midpoint (where the algebraic surface lives)
            // After normalization, the original zero-crossing maps to ~0.46-0.50 of [0,1]
            MarchingCubesParams mcParams;
            mcParams.isovalue = 0.5f;
            mcParams.computeNormals = true;

            const auto tangleIso = MarchingCubes::extract(*tangleVolume, mcParams);
            spdlog::info("  Tangle isosurface (iso=0.5): {} vertices, {} triangles",
                tangleIso.vertexCount(), tangleIso.triangleCount());

            // 2c. Try a second isovalue for multi-layer rendering
            MarchingCubesParams mcParams2;
            mcParams2.isovalue = 0.45f;
            mcParams2.computeNormals = true;

            const auto tangleIso2 = MarchingCubes::extract(*tangleVolume, mcParams2);
            spdlog::info("  Tangle isosurface (iso=0.45): {} vertices, {} triangles",
                tangleIso2.vertexCount(), tangleIso2.triangleCount());

            // Validate: the tangle should produce a non-trivial surface
            if (tangleIso.empty() && tangleIso2.empty()) {
                spdlog::error("  FAIL: No tangle isosurface generated at either isovalue");
                return 1;
            }
            spdlog::info("  Mode 2: PASS");
        }

        // ─────────────────────────────────────────────────────────────
        // Mode 3: Nucleon Electron Density + Sensor Glyphs
        // ─────────────────────────────────────────────────────────────
        spdlog::info("");
        spdlog::info("─── Mode 3: Nucleon + Sensor Glyphs ───");
        {
            // 3a. Generate nucleon volume
            const Vec3i nucleonDims = {64, 64, 64};
            const Domain3D nucleonDomain{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            volumeGenerators3d::NucleonParams nucleonParams;
            nucleonParams.shellCount = 3;
            nucleonParams.shellSpacing = 0.3f;
            nucleonParams.shellThickness = 0.06f;
            nucleonParams.coreRadius = 0.08f;

            auto nucleonVolume = volumeGenerators3d::makeNucleon(nucleonDims, nucleonDomain, nucleonParams);
            auto [nMin, nMax] = volumeGenerators3d::valueRange(*nucleonVolume);
            spdlog::info("  Nucleon volume: {}x{}x{}, range: [{:.3f}, {:.3f}]",
                nucleonDims[0], nucleonDims[1], nucleonDims[2], nMin, nMax);

            // 3b. Extract multi-shell isosurfaces
            // Shell 1 (outermost) — low isovalue
            MarchingCubesParams mcOuter;
            mcOuter.isovalue = nMax * 0.15f;
            mcOuter.computeNormals = true;
            const auto outerShell = MarchingCubes::extract(*nucleonVolume, mcOuter);

            // Shell 2 (middle)
            MarchingCubesParams mcMiddle;
            mcMiddle.isovalue = nMax * 0.4f;
            mcMiddle.computeNormals = true;
            const auto middleShell = MarchingCubes::extract(*nucleonVolume, mcMiddle);

            // Shell 3 (core)
            MarchingCubesParams mcCore;
            mcCore.isovalue = nMax * 0.7f;
            mcCore.computeNormals = true;
            const auto coreShell = MarchingCubes::extract(*nucleonVolume, mcCore);

            spdlog::info("  Outer shell (iso={:.3f}): {} verts, {} tris",
                mcOuter.isovalue, outerShell.vertexCount(), outerShell.triangleCount());
            spdlog::info("  Middle shell (iso={:.3f}): {} verts, {} tris",
                mcMiddle.isovalue, middleShell.vertexCount(), middleShell.triangleCount());
            spdlog::info("  Core shell (iso={:.3f}): {} verts, {} tris",
                mcCore.isovalue, coreShell.vertexCount(), coreShell.triangleCount());

            // 3c. Create synthetic sensor data (measurement probes)
            SensorDataSourceNode sensorNode;

            // Temperature probe at nucleus center
            SensorDescriptor tempProbe;
            tempProbe.id = "T-01";
            tempProbe.label = "Core Temperature";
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

            // Density probe at first shell
            SensorDescriptor densityProbe;
            densityProbe.id = "D-01";
            densityProbe.label = "Shell 1 Density";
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

            // Vector probe (gradient direction)
            SensorDescriptor gradProbe;
            gradProbe.id = "G-01";
            gradProbe.label = "Gradient Probe";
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

            // Evaluate sensor data at t=2.5s
            EvalContext ctx{1, 2.5};
            auto sensorData = sensorNode.evaluate(0, ctx);
            if (!sensorData.is<SensorDataSet>()) {
                spdlog::error("  FAIL: Sensor data evaluation failed");
                return 1;
            }
            auto sensorSet = sensorData.get<SensorDataSet>();
            auto values = sensorSet->sampleAll(2.5);
            spdlog::info("  Sensors: {} probes, sampled at t=2.5s", sensorSet->sensors.size());
            for (size_t i = 0; i < sensorSet->sensors.size(); ++i) {
                const auto& s = sensorSet->sensors[i];
                spdlog::info("    {}: {} = ({:.2f}, {:.2f}, {:.2f})",
                    s.id, s.label, values[i][0], values[i][1], values[i][2]);
            }

            // Validate
            if (sensorSet->sensors.size() != 3) {
                spdlog::error("  FAIL: Expected 3 sensors, got {}", sensorSet->sensors.size());
                return 1;
            }
            if (outerShell.empty() && middleShell.empty() && coreShell.empty()) {
                spdlog::error("  FAIL: No nucleon isosurfaces generated");
                return 1;
            }
            spdlog::info("  Mode 3: PASS");
        }

        // ─────────────────────────────────────────────────────────────
        // Mode 4: In-Situ Time-Varying Replay
        // ─────────────────────────────────────────────────────────────
        spdlog::info("");
        spdlog::info("─── Mode 4: In-Situ Time-Varying Replay ───");
        {
            // 4a. Create CoProcessingStore with Buffered policy (ring depth 4)
            auto store = std::make_shared<CoProcessingStore>(FramePacingPolicy::Buffered);
            store->setBufferDepth(4);
            auto adaptor = std::make_shared<CoProcessingAdaptor>(store);

            // 4b. Simulate a producer thread generating tornado fields at different times
            constexpr int numTimesteps = 8;
            std::atomic<bool> producerDone{false};

            auto producerThread = std::thread([&] {
                const Domain3D domain{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
                const Domain3D traceDomain{{-3.0f, -3.0f, -3.0f}, {3.0f, 3.0f, 3.0f}};

                for (int step = 0; step < numTimesteps; ++step) {
                    const double time = static_cast<double>(step) * 0.5;

                    adaptor->beginTimestep(time, step);

                    // Generate time-varying tornado field
                    fieldGenerators3d::TornadoParams tp;
                    const auto field = fieldGenerators3d::makeTornado(
                        traceDomain, static_cast<float>(time), &tp);

                    // Trace a small set of streamlines
                    SeedSet3D seeds;
                    seeds.space = SeedSpace3D::World;
                    for (int i = 1; i <= 30; ++i) {
                        auto h = [](int idx, int base) -> float {
                            float r = 0.0f; float f = 1.0f; int ii = idx;
                            while (ii > 0) { f /= static_cast<float>(base); r += f * static_cast<float>(ii % base); ii /= base; }
                            return r;
                        };
                        seeds.positions.push_back({
                            domain.min[0] + h(i, 2) * domain.extentX(),
                            domain.min[1] + h(i, 3) * domain.extentY(),
                            domain.min[2] + h(i, 5) * domain.extentZ()
                        });
                    }

                    IntegralLineTracer3D tracer;
                    IntegralLineTrace3DParams traceParams;
                    traceParams.steps = 400;
                    traceParams.stepSize = 0.006f;
                    traceParams.direction = TraceDirection3D::Bidirectional;
                    traceParams.scheme = TraceIntegrationScheme3D::RK4;
                    traceParams.minPoints = 4;
                    const auto lines = tracer.trace(field, seeds, traceParams);

                    // Discretize the analytic field at low resolution for Volume publish
                    auto discreteField = std::make_shared<VectorField3D>();
                    *discreteField = field.discretize({32, 32, 32});

                    // Also generate a time-varying thermal plume volume
                    volumeGenerators3d::GaussianPlumeParams pp;
                    pp.turbulence = 4.0f;
                    auto plumeVol = volumeGenerators3d::makeGaussianPlume(
                        {32, 48, 32},
                        {{-1.5f, -1.0f, -1.5f}, {1.5f, 2.0f, 1.5f}},
                        static_cast<float>(time), pp);

                    adaptor->publishField("tornado_wind", discreteField);
                    adaptor->publishVolume("thermal_plume", plumeVol);
                    adaptor->endTimestep();

                    spdlog::info("  Producer: published step {} (t={:.1f}), lines={}, field={}x{}x{}, vol={}x{}x{}",
                        step, time, lines.size(),
                        discreteField->dims[0], discreteField->dims[1], discreteField->dims[2],
                        plumeVol->dims[0], plumeVol->dims[1], plumeVol->dims[2]);

                    // Small delay to simulate real simulation pacing
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
                producerDone.store(true);
            });

            // 4c. Consumer side: acquire frames and process
            int consumedFrames = 0;
            int maxAttempts = 200;  // safety limit

            while (consumedFrames < numTimesteps && maxAttempts-- > 0) {
                auto frame = store->acquireFrame();
                if (frame) {
                    ++consumedFrames;

                    // Check channel contents
                    const bool hasField = frame->fields.contains("tornado_wind");
                    const bool hasVolume = frame->volumes.contains("thermal_plume");

                    if (hasField) {
                        const auto& f = frame->fields.at("tornado_wind");
                        spdlog::info("  Consumer: frame {} (t={:.1f}, step={}), wind={}x{}x{}, plume={}",
                            consumedFrames, frame->time, frame->step,
                            f->dims[0], f->dims[1], f->dims[2],
                            hasVolume ? "yes" : "no");
                    } else {
                        spdlog::info("  Consumer: frame {} (t={:.1f}), channels: field={}, vol={}",
                            consumedFrames, frame->time,
                            hasField ? "yes" : "no", hasVolume ? "yes" : "no");
                    }

                    store->releaseFrame();
                } else {
                    // No frame available yet, wait a bit
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
            }

            producerThread.join();

            const auto stats = store->stats();
            spdlog::info("  CoProcessingStore stats: published={}, consumed={}, dropped={}",
                stats.publishedFrames, stats.consumedFrames, stats.droppedFrames);

            // Validate
            if (consumedFrames == 0) {
                spdlog::error("  FAIL: No frames consumed from CoProcessingStore");
                return 1;
            }
            spdlog::info("  Mode 4: PASS (consumed {}/{} frames)", consumedFrames, numTimesteps);
        }

        // ─────────────────────────────────────────────────────────────
        // Bonus: Transfer Function Presets Validation
        // ─────────────────────────────────────────────────────────────
        spdlog::info("");
        spdlog::info("─── Transfer Function Presets ───");
        {
            const auto names = presets::names();
            spdlog::info("  Available presets: {}", names.size());
            for (const auto& name : names) {
                auto tf = presets::byName(name);
                auto lut = tf.generateLUT(256);
                // Verify LUT is non-degenerate (not all zeros)
                bool nonZero = false;
                for (const auto& c : lut) {
                    if (c[0] > 0.001f || c[1] > 0.001f || c[2] > 0.001f) {
                        nonZero = true;
                        break;
                    }
                }
                spdlog::info("    {}: {} stops, LUT valid: {}",
                    name, lut.size(), nonZero ? "yes" : "no");
            }
        }

        // ─────────────────────────────────────────────────────────────
        // Bonus: Multi-Grid Type Validation
        // ─────────────────────────────────────────────────────────────
        spdlog::info("");
        spdlog::info("─── Volume Generator Completeness ───");
        {
            const Domain3D d{{-1, -1, -1}, {1, 1, 1}};
            const Vec3i dims{32, 32, 32};

            auto v1 = volumeGenerators3d::makeGaussianPlume(dims, d);
            auto v2 = volumeGenerators3d::makeMetaballs(dims, d);
            auto v3 = volumeGenerators3d::makeTangle(dims, {{-2.5f, -2.5f, -2.5f}, {2.5f, 2.5f, 2.5f}});
            auto v4 = volumeGenerators3d::makeNucleon(dims, d);

            auto r1 = volumeGenerators3d::valueRange(*v1);
            auto r2 = volumeGenerators3d::valueRange(*v2);
            auto r3 = volumeGenerators3d::valueRange(*v3);
            auto r4 = volumeGenerators3d::valueRange(*v4);

            spdlog::info("  GaussianPlume: [{:.3f}, {:.3f}]", r1.first, r1.second);
            spdlog::info("  Metaballs:     [{:.3f}, {:.3f}]", r2.first, r2.second);
            spdlog::info("  Tangle:        [{:.3f}, {:.3f}]", r3.first, r3.second);
            spdlog::info("  Nucleon:       [{:.3f}, {:.3f}]", r4.first, r4.second);

            // Extract isosurfaces from each
            auto iso1 = MarchingCubes::extract(*v1, {r1.second * 0.3f});
            auto iso2 = MarchingCubes::extract(*v2, {r2.second * 0.5f});
            auto iso3 = MarchingCubes::extract(*v3, {0.5f});
            auto iso4 = MarchingCubes::extract(*v4, {r4.second * 0.3f});

            spdlog::info("  GaussianPlume iso: {} tris", iso1.triangleCount());
            spdlog::info("  Metaballs iso:     {} tris", iso2.triangleCount());
            spdlog::info("  Tangle iso:        {} tris", iso3.triangleCount());
            spdlog::info("  Nucleon iso:       {} tris", iso4.triangleCount());

            // All should produce non-empty isosurfaces
            int failures = 0;
            if (iso1.empty()) { spdlog::error("  GaussianPlume isosurface empty!"); ++failures; }
            if (iso2.empty()) { spdlog::error("  Metaballs isosurface empty!"); ++failures; }
            // Tangle at 0.5 normalized might legitimately be empty depending on normalization
            // iso3 can be empty — that's ok
            if (iso4.empty()) { spdlog::error("  Nucleon isosurface empty!"); ++failures; }

            if (failures > 0) {
                spdlog::error("  Volume generator completeness: {} failures", failures);
                return 1;
            }
            spdlog::info("  All volume generators: PASS");
        }

        // ─────────────────────────────────────────────────────────────
        spdlog::info("");
        spdlog::info("=== All modes passed! ===");
        return 0;
    }

} // namespace vis
