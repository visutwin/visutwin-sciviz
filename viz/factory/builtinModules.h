//
// Built-in visualization modules.
//
// Each module registers its node types, data types, and converters
// with the NodeFactory.  Modules are loaded via VizModuleRegistry.
//
// Modules:
//   - FlowModule       Integral lines, particles, seeds
//   - VolumeModule      Isosurfaces, cutting planes, probes, temporal
//   - GlyphModule       Arrow, tensor, hedgehog glyphs
//   - GeneratorModule   Procedural field generators
//   - SensorModule      Digital twin sensor data
//   - BaseModule        Core types shared across modules
//

#pragma once

#include "nodeFactory.h"

// ── Node includes ────────────────────────────────────────────────────────

// Flow
#include "../nodes/streamLines2dNode.h"
#include "../nodes/streamLines3dNode.h"
#include "../nodes/pathLines3dNode.h"
#include "../nodes/streakLines3dNode.h"
#include "../nodes/seedPointGenerator2dNode.h"
#include "../nodes/seedPointGenerator3dNode.h"
#include "../nodes/particleSystemNode.h"

// Volume
#include "../nodes/cuttingPlaneNode.h"
#include "../nodes/ftleNode.h"
#include "../nodes/probeNode.h"
#include "../nodes/temporalSourceNode.h"

// Glyph
#include "../nodes/glyphFieldNode.h"

// Generator
#include "../nodes/vectorFieldGenerator3dNode.h"

// Sensor
#include "../nodes/sensorDataNode.h"

// ── Type includes (for registration + converters) ────────────────────────

#include "../types/vectorField3d.h"
#include "../types/vectorField2d.h"
#include "../types/seedSet2d.h"
#include "../types/seedSet3d.h"
#include "../types/lineSet2d.h"
#include "../types/lineSet3d.h"
#include "../types/tensorField3d.h"
#include "../volume.h"
#include "../algorithms/glyphGenerator3d.h"
#include "../data/transferFunction.h"

namespace vis
{

// ═══════════════════════════════════════════════════════════════════════════
// BaseModule — Core data types shared across all modules
// ═══════════════════════════════════════════════════════════════════════════

class BaseModule final : public VizModule
{
public:
    [[nodiscard]] std::string name() const override { return "Base"; }
    [[nodiscard]] std::string description() const override
    {
        return "Core data types and utility nodes";
    }

    void registerAll(NodeFactory& factory) const override
    {
        // ── Core nodes ───────────────────────────────────────────
        factory.registerNode<FieldDataNode>(
            "FieldData", "Field Data Source", "Base",
            "Simple field data source (demo)");

        factory.registerNode<ColorMapperNode>(
            "ColorMapper", "Color Mapper", "Base",
            "Maps scalar field to colors via colormap");

        // ── Data types ───────────────────────────────────────────
        factory.registerDataType<Field>("Field", "Scalar");
        factory.registerDataType<ColorBuffer>("ColorBuffer", "Color");
        factory.registerDataType<TransferFunction1D>(
            "TransferFunction1D", "Utility");
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// FlowModule — Integral line tracing, particles, seeds
// ═══════════════════════════════════════════════════════════════════════════

class FlowModule final : public VizModule
{
public:
    [[nodiscard]] std::string name() const override { return "Flow"; }
    [[nodiscard]] std::string description() const override
    {
        return "Streamlines, pathlines, streaklines, particles, and seed generation";
    }

    void registerAll(NodeFactory& factory) const override
    {
        // ── Nodes ────────────────────────────────────────────────

        // 3D integral lines
        factory.registerNode<StreamLines3DNode>(
            "StreamLines3D", "3D Stream Lines", "Flow",
            "Trace streamlines through a 3D velocity field");

        factory.registerNode<PathLines3DNode>(
            "PathLines3D", "3D Path Lines", "Flow",
            "Trace pathlines through a time-varying 3D velocity field");

        factory.registerNode<StreakLines3DNode>(
            "StreakLines3D", "3D Streak Lines", "Flow",
            "Trace streaklines through a time-varying 3D velocity field");

        // 2D integral lines
        factory.registerNode<StreamLines2DNode>(
            "StreamLines2D", "2D Stream Lines", "Flow",
            "Trace streamlines through a 2D velocity field");

        // Seed point generators
        factory.registerNode<SeedPointGenerator3DNode>(
            "SeedGenerator3D", "3D Seed Generator", "Flow",
            "Generate seed points (grid, random, Halton) in 3D");

        factory.registerNode<SeedPointGenerator2DNode>(
            "SeedGenerator2D", "2D Seed Generator", "Flow",
            "Generate seed points (grid, random, Halton) in 2D");

        // Particles
        factory.registerNode<ParticleSystemNode>(
            "ParticleSystem", "Particle System", "Flow",
            "GPU-accelerated particle advection with age-based coloring");

        // ── Data types ───────────────────────────────────────────
        factory.registerDataType<VectorField3D>("VectorField3D", "Field");
        factory.registerDataType<VectorField2D>("VectorField2D", "Field");
        factory.registerDataType<AnalyticVectorField3D>(
            "AnalyticVectorField3D", "Field");
        factory.registerDataType<SeedSet3D>("SeedSet3D", "Geometry");
        factory.registerDataType<SeedSet2D>("SeedSet2D", "Geometry");
        factory.registerDataType<LineSet3D>("LineSet3D", "Geometry");
        factory.registerDataType<LineSet2D>("LineSet2D", "Geometry");
        factory.registerDataType<ParticleRenderData>(
            "ParticleRenderData", "Geometry");

        // ── Converters ───────────────────────────────────────────

        // VectorField3D → AnalyticVectorField3D (wrap discrete as analytic).
        // Uses the aliasing shared_ptr constructor: the returned pointer
        // shares ownership with a Wrapper that holds both the analytic
        // field and the source VectorField3D (keeping it alive).
        factory.registerConverter<VectorField3D, AnalyticVectorField3D>(
            [](std::shared_ptr<VectorField3D> field)
                -> std::shared_ptr<AnalyticVectorField3D>
            {
                if (!field || !field->valid()) return nullptr;

                // Wrapper keeps the source alive and provides a static
                // sample function compatible with the raw function pointer.
                struct Wrapper {
                    AnalyticVectorField3D analytic;
                    std::shared_ptr<VectorField3D> source;

                    static Vec3f sampleFn(const Vec3f& pos, float /*time*/,
                                          const void* userData)
                    {
                        const auto* src =
                            static_cast<const VectorField3D*>(userData);
                        return src->sampleTrilinear(pos);
                    }
                };

                auto wrapper = std::make_shared<Wrapper>();
                wrapper->source = field;
                wrapper->analytic.domain = field->domain;
                wrapper->analytic.time = 0.0f;
                wrapper->analytic.sampleFn = &Wrapper::sampleFn;
                wrapper->analytic.userData = field.get();

                // Aliasing constructor: shared ownership with wrapper,
                // but points to the analytic member.
                return {wrapper, &wrapper->analytic};
            },
            "Discrete -> analytic (trilinear interpolation)");
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// VolumeModule — Isosurfaces, cutting planes, probes, temporal
// ═══════════════════════════════════════════════════════════════════════════

class VolumeModule final : public VizModule
{
public:
    [[nodiscard]] std::string name() const override { return "Volume"; }
    [[nodiscard]] std::string description() const override
    {
        return "Volume slicing, isosurface extraction, field probing, and temporal navigation";
    }

    void registerAll(NodeFactory& factory) const override
    {
        // ── Nodes ────────────────────────────────────────────────
        factory.registerNode<CuttingPlaneNode>(
            "CuttingPlane", "Cutting Plane", "Volume",
            "Slice a volume with an arbitrary plane + contour extraction");

        factory.registerNode<FTLENode>(
            "FTLE", "FTLE (Lagrangian Coherent Structures)", "Volume",
            "Compute Finite-Time Lyapunov Exponent field from velocity data");

        factory.registerNode<ProbeNode>(
            "Probe", "Field Probe", "Volume",
            "Sample scalar/vector fields at points, lines, or multiple locations");

        // TemporalVolumeSourceNode requires constructor args, so use a custom creator
        factory.registerNode(
            "TemporalVolumeSource",
            "Temporal Volume Source",
            "Volume",
            []() -> std::shared_ptr<DataflowNode> {
                // Cannot default-construct: requires a TimestepCache.
                // Return nullptr; user must configure after creation.
                return nullptr;
            },
            "Time-interpolated volume source (requires TimestepCache)");

        // ── Data types ───────────────────────────────────────────
        factory.registerDataType<Volume3D>("Volume3D", "Scalar");
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// GlyphModule — Arrow, tensor, hedgehog glyphs
// ═══════════════════════════════════════════════════════════════════════════

class GlyphModule final : public VizModule
{
public:
    [[nodiscard]] std::string name() const override { return "Glyph"; }
    [[nodiscard]] std::string description() const override
    {
        return "Arrow glyphs, tensor ellipsoids, and hedgehog plots for field visualization";
    }

    void registerAll(NodeFactory& factory) const override
    {
        // ── Nodes ────────────────────────────────────────────────
        factory.registerNode<ArrowGlyphNode>(
            "ArrowGlyph", "Arrow Glyphs", "Glyph",
            "Vector field → batched arrow glyph mesh (instanced rendering)");

        factory.registerNode<TensorGlyphNode>(
            "TensorGlyph", "Tensor Glyphs", "Glyph",
            "Tensor field → ellipsoid glyph mesh (eigendecomposition)");

        factory.registerNode<HedgehogNode>(
            "Hedgehog", "Hedgehog Plot", "Glyph",
            "Vector field → line-segment hedgehog plot");

        // ── Data types ───────────────────────────────────────────
        factory.registerDataType<TensorField3D>("TensorField3D", "Field");
        factory.registerDataType<GlyphMesh>("GlyphMesh", "Geometry");
        factory.registerDataType<GlyphLineMesh>("GlyphLineMesh", "Geometry");
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// GeneratorModule — Procedural field generators
// ═══════════════════════════════════════════════════════════════════════════

class GeneratorModule final : public VizModule
{
public:
    [[nodiscard]] std::string name() const override { return "Generator"; }
    [[nodiscard]] std::string description() const override
    {
        return "Procedural vector field generators (tornado, Lorenz, ABC flow, vortex)";
    }

    void registerAll(NodeFactory& factory) const override
    {
        factory.registerNode<VectorFieldGenerator3DNode>(
            "VectorFieldGenerator3D", "3D Vector Field Generator", "Generator",
            "Procedural fields: tornado, Lorenz, ABC flow, vortex");
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// SensorModule — Digital twin sensor data
// ═══════════════════════════════════════════════════════════════════════════

class SensorModule final : public VizModule
{
public:
    [[nodiscard]] std::string name() const override { return "Sensor"; }
    [[nodiscard]] std::string description() const override
    {
        return "Digital twin sensor data sources and overlays";
    }

    void registerAll(NodeFactory& factory) const override
    {
        factory.registerNode<SensorDataSourceNode>(
            "SensorDataSource", "Sensor Data Source", "Sensor",
            "Timestamped sensor readings (temperature, pressure, wind, etc.)");

        // ── Data types ───────────────────────────────────────────
        factory.registerDataType<SensorDataSet>("SensorDataSet", "Sensor");
    }
};

// ═══════════════════════════════════════════════════════════════════════════
// VizModuleRegistry::registerBuiltinModules() — implementation
// ═══════════════════════════════════════════════════════════════════════════

inline void VizModuleRegistry::registerBuiltinModules()
{
    registerModule<BaseModule>();
    registerModule<FlowModule>();
    registerModule<VolumeModule>();
    registerModule<GlyphModule>();
    registerModule<GeneratorModule>();
    registerModule<SensorModule>();
}

} // namespace vis
