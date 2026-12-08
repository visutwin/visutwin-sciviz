// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Dataflow node running a ParticleSystem3D: advects particles through the input VectorField3D and
// outputs ParticleRenderData each evaluate(). setUseContextTime takes timing from EvalContext.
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

struct ParticleRenderData
{
    std::vector<RenderParticle> renderParticles;
    ParticleSystemStats stats;
    uint32_t aliveCount = 0;

    /// The full particle array, for bridge metadata.
    const std::vector<GPUParticle>* particles = nullptr;
    uint32_t maxParticles = 0;
};

class ParticleSystemNode final : public DataflowNode
{
public:
    explicit ParticleSystemNode(const std::string& name = "ParticleSystem")
    {
        in_[0] = PortDesc{"vectorField", type_id<VectorField3D>()};
        out_[0] = PortDesc{"renderData", type_id<ParticleRenderData>()};
        name_ = name;
    }

    void setParams(const ParticleSystemParams& p)
    {
        if (p.maxParticles != system_.params().maxParticles) {
            // Capacity changes require recreating the system.
            system_ = ParticleSystem3D(p);
        } else {
            system_.setParams(p);
        }
    }

    ParticleSystemParams& params() { return system_.params(); }
    const ParticleSystemParams& params() const { return system_.params(); }

    void setTransferFunction(const TransferFunction1D& tf) { system_.setTransferFunction(tf); }

    void setVolumeSeed(const VolumeSeedConfig& config) { system_.setVolumeSeed(config); }
    void setSurfaceSeed(const SurfaceSeedConfig& config) { system_.setSurfaceSeed(config); }
    void setGridSeed(const GridSeedConfig& config) { system_.setGridSeed(config); }
    void setManualSeed(const ManualSeedConfig& config) { system_.setManualSeed(config); }

    void seedInitial(uint32_t count) { system_.seedInitial(count); }

    void clear() { system_.clear(); running_ = false; }

    /// Start/stop continuous emission and advection.
    void setRunning(bool run) { running_ = run; }
    bool isRunning() const { return running_; }

    /// Read dt from EvalContext instead of params.dt.
    void setUseContextTime(bool use) { useContextTime_ = use; }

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

        if (!vectorFieldInput_) return {};

        const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
        if (!fieldAny.is<VectorField3D>()) return {};

        auto fieldPtr = fieldAny.get<VectorField3D>();
        if (!fieldPtr || !fieldPtr->valid()) return {};

        float dt = system_.params().dt;
        if (useContextTime_ && ctx.frame > 0) {
            dt = system_.params().dt;   // context provides frame timing only
        }

        if (running_) {
            system_.emit(dt);
        }

        system_.advect(*fieldPtr, dt);

        const auto& renderParticles = system_.generateRenderData();

        auto result = std::make_shared<ParticleRenderData>();
        result->renderParticles = renderParticles;
        result->stats = system_.stats();
        result->aliveCount = system_.aliveCount();
        result->particles = &system_.particles();
        result->maxParticles = system_.params().maxParticles;

        return AnyData::make(std::move(result));
    }

    void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
    {
        vectorFieldInput_ = std::move(input);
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
