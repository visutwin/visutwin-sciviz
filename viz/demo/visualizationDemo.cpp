#include "visualizationDemo.h"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "../algorithms/integralLineTracer3d.h"
#include "../dataFlow.h"
#include "../generators/tubeMeshGenerator.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../loaders/flywireFieldLoader.h"
#include "../nodes/nodes.h"
#include "../types/seedSet3d.h"
#include "../types/types.h"
#include "core/log.h"

// This checkout's root (CMake), for the data under data/.
#ifndef VISUTWIN_VIZ_SOURCE_DIR
#define VISUTWIN_VIZ_SOURCE_DIR "."
#endif

namespace vis
{
    class VectorFieldGenerator2DNode final : public DataflowNode
    {
    public:
        enum class Preset
        {
            Vortex,
            Saddle,
            Wave
        };

        std::span<const PortDesc> inputPorts() const override { return {in_, 0}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext&) override
        {
            if (outIdx != 0) {
                return {};
            }

            auto field = std::make_shared<VectorField2D>();
            field->domain = domain_;
            field->resize(dims_);

            for (int y = 0; y < dims_[1]; ++y) {
                for (int x = 0; x < dims_[0]; ++x) {
                    const float u = (dims_[0] > 1) ? static_cast<float>(x) / static_cast<float>(dims_[0] - 1) : 0.0f;
                    const float v = (dims_[1] > 1) ? static_cast<float>(y) / static_cast<float>(dims_[1] - 1) : 0.0f;
                    const float wx = domain_.min[0] + u * domain_.width();
                    const float wy = domain_.min[1] + v * domain_.height();
                    field->at(x, y) = samplePreset(wx, wy, preset_);
                }
            }

            return AnyData::make(field);
        }

        void setDims(const Vec2i dims) { dims_ = {std::max(2, dims[0]), std::max(2, dims[1])}; }
        void setDomain(const Domain2D& domain) { domain_ = domain; }
        void setPreset(const Preset preset) { preset_ = preset; }

    private:
        static Vec2f samplePreset(float x, float y, Preset preset)
        {
            switch (preset) {
                case Preset::Saddle:
                    return {x, -y};
                case Preset::Wave:
                    return {std::cos(x + 2.0f * y), std::sin(x - 2.0f * y)};
                case Preset::Vortex:
                default: {
                    const float r2 = x * x + y * y;
                    const float k = 1.0f / (0.2f + r2);
                    return {-y * k, x * k};
                }
            }
        }

        Vec2i dims_{256, 256};
        Domain2D domain_{{-2.0f, -2.0f}, {2.0f, 2.0f}};
        Preset preset_ = Preset::Wave;

        PortDesc in_[0]{};
        PortDesc out_[1]{{"vectorField", type_id<VectorField2D>()}};
    };

    int runVisualizationDemo()
    {
        visutwin::canvas::log::init();

        EvalContext ctx{};
        ctx.frame = 1;
        ctx.timeSeconds = 0.0;

        auto fieldNode = std::make_shared<VectorFieldGenerator2DNode>();
        fieldNode->setDims({256, 256});
        fieldNode->setDomain({{-2.0f, -2.0f}, {2.0f, 2.0f}});
        fieldNode->setPreset(VectorFieldGenerator2DNode::Preset::Wave);

        auto seedNode = std::make_shared<SeedPointGenerator2DNode>(fieldNode);
        seedNode->setMode(SeedGenerator2DMode::Halton);
        seedNode->setCount(180);
        seedNode->setOutputSpace(SeedSpace2D::World);

        auto streamNode = std::make_shared<StreamLines2DNode>(fieldNode, seedNode);
        IntegralLineTrace2DParams traceParams;
        traceParams.steps = 80;
        traceParams.stepSize = 0.012f;
        traceParams.direction = TraceDirection2D::Bidirectional;
        traceParams.scheme = TraceIntegrationScheme2D::RK4;
        traceParams.normalizeSamples = false;
        streamNode->setTraceParams(traceParams);

        const AnyData fieldAny = fieldNode->evaluate(0, ctx);
        const AnyData seedAny = seedNode->evaluate(0, ctx);
        const AnyData linesAny = streamNode->evaluate(0, ctx);

        if (!fieldAny.is<VectorField2D>() || !seedAny.is<SeedSet2D>() || !linesAny.is<LineSet2D>()) {
            std::cerr << "[VisualizationDemo] Pipeline evaluation failed.\n";
            return 1;
        }

        const auto field = fieldAny.get<VectorField2D>();
        const auto seeds = seedAny.get<SeedSet2D>();
        const auto lines = linesAny.get<LineSet2D>();
        std::cout << "[VisualizationDemo] Vector field dims: " << field->dims[0] << "x" << field->dims[1] << "\n";
        std::cout << "[VisualizationDemo] Seeds: " << seeds->size() << "\n";
        std::cout << "[VisualizationDemo] Stream lines: " << lines->size()
                  << ", vertices: " << lines->totalVertexCount()
                  << ", max speed: " << lines->maxSpeed() << "\n";

        // ── Full 3D pipeline: tornado field → seeds → streamlines → tube mesh ──
        std::cout << "\n[VisualizationDemo] ── 3D Pipeline ──\n";
        {
            // 1. Create tornado vector field via dataflow node
            auto fieldNode3d = std::make_shared<VectorFieldGenerator3DNode>();
            const Domain3D domain3d{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
            fieldNode3d->setDomain(domain3d);
            fieldNode3d->setPreset(VectorFieldPreset3D::Tornado);

            // 2. Seed points (Halton, 200 seeds)
            auto seedNode3d = std::make_shared<SeedPointGenerator3DNode>();
            seedNode3d->setMode(SeedGenerator3DMode::Halton);
            seedNode3d->setCount(200);
            seedNode3d->setOutputSpace(SeedSpace3D::World);
            seedNode3d->setDomain(domain3d);

            // 3. Trace streamlines (RK4, bidirectional)
            auto streamNode3d = std::make_shared<StreamLines3DNode>(fieldNode3d, seedNode3d);
            IntegralLineTrace3DParams traceParams3d;
            traceParams3d.steps = 300;
            traceParams3d.stepSize = 0.008f;
            traceParams3d.direction = TraceDirection3D::Bidirectional;
            traceParams3d.scheme = TraceIntegrationScheme3D::RK4;
            traceParams3d.normalizeSamples = false;
            traceParams3d.minPoints = 4;
            streamNode3d->setTraceParams(traceParams3d);

            // Evaluate pipeline
            const AnyData linesAny3d = streamNode3d->evaluate(0, ctx);
            if (!linesAny3d.is<LineSet3D>()) {
                std::cerr << "[VisualizationDemo] 3D pipeline evaluation failed.\n";
                return 1;
            }
            const auto lines3d = linesAny3d.get<LineSet3D>();
            std::cout << "[VisualizationDemo] Tornado streamlines: " << lines3d->size()
                      << ", vertices: " << lines3d->totalVertexCount()
                      << ", max speed: " << lines3d->maxSpeed() << "\n";

            // 4. Generate tube meshes
            TubeMeshParams tubeParams;
            tubeParams.radius = 0.012f;
            tubeParams.segments = 8;
            tubeParams.capEnds = true;
            tubeParams.colorFn = &heatTransferFunction;
            tubeParams.speedMin = 0.0f;
            tubeParams.speedMax = lines3d->maxSpeed();

            TubeMeshGenerator tubeGen;
            const TubeMesh tubeMesh = tubeGen.generate(*lines3d, tubeParams);
            std::cout << "[VisualizationDemo] Tube mesh: "
                      << tubeMesh.vertexCount() << " vertices, "
                      << tubeMesh.triangleCount() << " triangles\n";

            // Verify tube mesh geometry
            if (!tubeMesh.empty()) {
                const auto& v0 = tubeMesh.vertices[0];
                std::cout << "[VisualizationDemo] First vertex: pos=("
                          << v0.position[0] << "," << v0.position[1] << "," << v0.position[2]
                          << "), color=(" << v0.color[0] << "," << v0.color[1] << ","
                          << v0.color[2] << "," << v0.color[3] << ")\n";
            }

            // ── Bridge data layout verification ──
            // The tubeMeshBridge.h header converts TubeMesh → engine Mesh/MeshInstance
            // with an 18-float (72 byte) interleaved vertex layout including vertex colors.
            // Layout: pos(3) + normal(3) + uv0(2) + tangent(4) + uv1(2) + color(4) = 18 floats
            // The actual createEngineMesh() requires a live GraphicsDevice; it is exercised
            // via the main engine target, not this standalone demo.
            std::cout << "\n[VisualizationDemo] ── Bridge Data Layout ──\n";
            {
                constexpr int floatsPerVertex = 18;
                constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float));
                static_assert(bytesPerVertex == 72, "Vertex stride must be 72 bytes");
                static_assert(sizeof(TubeVertex) == 14 * sizeof(float),
                    "TubeVertex: pos(3) + normal(3) + uv(2) + color(4) + uv1(2) = 14 floats");

                std::cout << "[VisualizationDemo] Interleaved vertex: " << floatsPerVertex
                          << " floats, " << bytesPerVertex << " bytes/vertex\n";

                constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
                std::cout << "[VisualizationDemo] Vertex color variant bit: 0x"
                          << std::hex << VERTEX_COLORS_BIT << std::dec << "\n";

                const auto& v0 = tubeMesh.vertices[0];
                std::cout << "[VisualizationDemo] Packing v0: pos("
                          << v0.position[0] << "," << v0.position[1] << "," << v0.position[2]
                          << ") normal(" << v0.normal[0] << "," << v0.normal[1] << "," << v0.normal[2]
                          << ") uv(" << v0.uv[0] << "," << v0.uv[1]
                          << ") color(" << v0.color[0] << "," << v0.color[1] << ","
                          << v0.color[2] << "," << v0.color[3] << ")\n";

                std::cout << "[VisualizationDemo] Bridge data layout: OK\n";
            }
        }

        // ── Test other field presets (Lorenz, ABC Flow) ──
        std::cout << "\n[VisualizationDemo] ── Field Presets ──\n";
        {
            // Lorenz attractor
            fieldGenerators3d::LorenzParams lorenzParams;
            const AnalyticVectorField3D lorenz = fieldGenerators3d::makeLorenz(
                {{-30.0f, -30.0f, -5.0f}, {30.0f, 30.0f, 55.0f}}, &lorenzParams);
            const Vec3f ls = lorenz.sample({1.0f, 1.0f, 25.0f});
            std::cout << "[VisualizationDemo] Lorenz at (1,1,25): ("
                      << ls[0] << "," << ls[1] << "," << ls[2] << ")\n";

            // ABC flow
            const AnalyticVectorField3D abc = fieldGenerators3d::makeABCFlow(
                {{0.0f, 0.0f, 0.0f}, {6.283f, 6.283f, 6.283f}});
            const Vec3f as = abc.sample({1.0f, 2.0f, 3.0f});
            std::cout << "[VisualizationDemo] ABC flow at (1,2,3): ("
                      << as[0] << "," << as[1] << "," << as[2] << ")\n";
        }

        // ── FlyWire smoke test (headless) ──
        // Verifies the .vf3 loader + tracer produce non-trivial streamlines
        // when the preprocessed central-complex field is available.
        // Skipped silently if the data file isn't present.
        std::cout << "\n[VisualizationDemo] ── FlyWire Smoke Test ──\n";
        {
            const std::string candidates[] = {
                "data/flywire/whole_brain_256.vf3",
                "../data/flywire/whole_brain_256.vf3",
                VISUTWIN_VIZ_SOURCE_DIR "/data/flywire/whole_brain_256.vf3",
                "data/flywire/cx_field_128.vf3",
                "../data/flywire/cx_field_128.vf3",
                VISUTWIN_VIZ_SOURCE_DIR "/data/flywire/cx_field_128.vf3",
            };
            std::string fieldPath{};
            for (const auto& p : candidates) {
                std::ifstream f(p);
                if (f.good()) { fieldPath = p; break; }
            }

            if (fieldPath.empty()) {
                std::cout << "[VisualizationDemo] No .vf3 file found — "
                             "run tools/flywire/synapses_to_field.py to generate one. Skipped.\n";
            } else {
                auto loadResult = loadFlyWireField(fieldPath);
                if (!loadResult.success || !loadResult.field) {
                    std::cerr << "[VisualizationDemo] FlyWire load failed: "
                              << loadResult.error << "\n";
                    return 1;
                }
                const auto& field = *loadResult.field;
                std::cout << "[VisualizationDemo] FlyWire field: "
                          << field.dims[0] << "x" << field.dims[1] << "x" << field.dims[2]
                          << ", domain=(" << field.domain.min[0] << "," << field.domain.min[1]
                          << "," << field.domain.min[2] << ")→(" << field.domain.max[0]
                          << "," << field.domain.max[1] << "," << field.domain.max[2] << ")\n";

                // Sample a few points to confirm the field has actual content
                float sumMag = 0.0f;
                int sampleCount = 0;
                for (float t = -0.6f; t <= 0.6f; t += 0.3f) {
                    const Vec3f s{t, t * 0.5f, t * 0.7f};
                    sumMag += field.sampleMagnitude(s);
                    ++sampleCount;
                }
                const float avgMag = sumMag / static_cast<float>(sampleCount);
                std::cout << "[VisualizationDemo] FlyWire avg ‖V‖ at "
                          << sampleCount << " probe points: " << avgMag << "\n";

                // Trace a small set of streamlines to verify integration works
                SeedSet3D seeds;
                seeds.space = SeedSpace3D::World;
                for (int i = 0; i < 27; ++i) {
                    const float u = ((i % 3) - 1) * 0.5f;
                    const float v = (((i / 3) % 3) - 1) * 0.5f;
                    const float w = ((i / 9) - 1) * 0.5f;
                    seeds.positions.push_back({u, v, w});
                }
                IntegralLineTrace3DParams tp;
                tp.steps = 400;
                tp.stepSize = 0.005f;
                tp.direction = TraceDirection3D::Bidirectional;
                tp.scheme = TraceIntegrationScheme3D::RK4;
                tp.normalizeSamples = true;
                tp.minPoints = 4;

                IntegralLineTracer3D tracer;
                const LineSet3D lines = tracer.trace(field, seeds, tp);
                std::cout << "[VisualizationDemo] FlyWire streamlines: "
                          << lines.size() << " lines, "
                          << lines.totalVertexCount() << " vertices, "
                          << "max speed: " << lines.maxSpeed() << "\n";

                if (lines.empty() || lines.totalVertexCount() < 100) {
                    std::cerr << "[VisualizationDemo] FlyWire pipeline produced "
                                 "implausibly few vertices — field may be all zeros\n";
                    return 1;
                }
                std::cout << "[VisualizationDemo] FlyWire pipeline: OK\n";
            }
        }

        return 0;
    }
}
