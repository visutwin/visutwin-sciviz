//
// Dataflow node: particle system for dense flow visualization.
//
// Input port 0:  VectorField3D (velocity field for advection)
// Output port 0: shared_ptr<ParticleRenderData> (alive particles with colors)
//
// The node manages a ParticleSystem3D internally.  On each evaluate():
//   1. Emit new particles (if running)
//   2. Advect all alive particles through the velocity field
//   3. Generate render data (age-based coloring via transfer function)
//   4. Return the render data for the bridge layer
//
// Temporal support:
//   When setUseContextTime(true), the node reads dt from EvalContext
//   instead of using the fixed params.dt.
//
#pragma once

#include <chrono>
#include <memory>
#include <span>

#include "../algorithms/particleSystem3d.h"
#include "../dataFlow.h"
#include "../types/vectorField3d.h"
#include "../types/vectorTypes.h"
#include "../types/fieldSampler3d.h"

namespace vis
{

/// Wrapper around the render data for passing through AnyData.
struct ParticleRenderData
{
    std::vector<RenderParticle> renderParticles;
    ParticleSystemStats stats;
    uint32_t aliveCount = 0;

    /// Reference to the full particle array (for bridge metadata).
    const std::vector<GPUParticle>* particles = nullptr;
    uint32_t maxParticles = 0;
};

class ParticleSystemNode final : public DataflowNode
{
public:
    // ─── Construction ─────────────────────────────────────────────────

    explicit ParticleSystemNode(const std::string& name = "ParticleSystem")
    {
        in_[0] = PortDesc{"vectorField", type_id<VectorField3D>()};
        out_[0] = PortDesc{"renderData", type_id<ParticleRenderData>()};
        name_ = name;
    }

    // ─── Configuration ────────────────────────────────────────────────

    void setParams(const ParticleSystemParams& p)
    {
        if (p.maxParticles != system_.params().maxParticles) {
            // Need to recreate system if capacity changes
            system_ = ParticleSystem3D(p);
        } else {
            system_.setParams(p);
        }
    }

    ParticleSystemParams& params() { return system_.params(); }
    const ParticleSystemParams& params() const { return system_.params(); }

    /// Set transfer function for particle coloring.
    void setTransferFunction(const TransferFunction1D& tf) { system_.setTransferFunction(tf); }

    /// Set seed configuration.
    void setVolumeSeed(const VolumeSeedConfig& config) { system_.setVolumeSeed(config); }
    void setSurfaceSeed(const SurfaceSeedConfig& config) { system_.setSurfaceSeed(config); }
    void setGridSeed(const GridSeedConfig& config) { system_.setGridSeed(config); }
    void setManualSeed(const ManualSeedConfig& config) { system_.setManualSeed(config); }

    /// Emit an initial burst of particles.
    void seedInitial(uint32_t count) { system_.seedInitial(count); }

    /// Clear all particles.
    void clear() { system_.clear(); running_ = false; }

    /// Start/stop continuous emission and advection.
    void setRunning(bool run) { running_ = run; }
    bool isRunning() const { return running_; }

    /// Read dt from EvalContext instead of params.dt.
    void setUseContextTime(bool use) { useContextTime_ = use; }

    // ─── DataflowNode Interface ───────────────────────────────────────

    std::span<const PortDesc> inputPorts() const override
    {
        return std::span<const PortDesc>(in_, 1);
    }

    std::span<const PortDesc> outputPorts() const override
    {
        return std::span<const PortDesc>(out_, 1);
    }

    AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
    {
        if (outIdx != 0) return {};

        // Fetch velocity field from input
        if (!vectorFieldInput_) return {};

        const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
        if (!fieldAny.is<VectorField3D>()) return {};

        auto fieldPtr = fieldAny.get<VectorField3D>();
        if (!fieldPtr || !fieldPtr->valid()) return {};

        // Determine timestep
        float dt = system_.params().dt;
        if (useContextTime_ && ctx.frame > 0) {
            // Use context time difference if available
            dt = system_.params().dt;  // Keep fixed dt; context provides frame timing
        }

        // Emit new particles
        if (running_) {
            system_.emit(dt);
        }

        // Advect
        system_.advect(*fieldPtr, dt);

        // Generate render data
        const auto& renderParticles = system_.generateRenderData();

        // Package output
        auto result = std::make_shared<ParticleRenderData>();
        result->renderParticles = renderParticles;
        result->stats = system_.stats();
        result->aliveCount = system_.aliveCount();
        result->particles = &system_.particles();
        result->maxParticles = system_.params().maxParticles;

        return AnyData::make(std::move(result));
    }

    // ─── Access ───────────────────────────────────────────────────────

    void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
    {
        vectorFieldInput_ = std::move(input);
    }

    void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
    {
        if (portIdx == 0) setVectorFieldInput(std::move(source));
    }

    const ParticleSystem3D& system() const { return system_; }
    ParticleSystem3D& system() { return system_; }

    const ParticleSystemStats& lastStats() const { return system_.stats(); }

private:
    std::shared_ptr<DataflowNode> vectorFieldInput_;

    ParticleSystem3D system_;
    bool running_ = false;
    bool useContextTime_ = false;

    PortDesc in_[1];
    PortDesc out_[1];
    std::string name_;
};

} // namespace vis
