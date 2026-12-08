// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Dataflow node wrapping StreaklineTracer3D: inputs a vector field (or an external sampler) and a
// SeedSet3D, advances the simulation as EvalContext time moves, outputs a LineSet3D.
//

#pragma once

#include <cmath>
#include <memory>
#include <span>

#include "../algorithms/streaklineTracer3d.h"
#include "../dataFlow.h"
#include "../types/fieldInterface3d.h"
#include "../types/fieldInterfaceRegistry3d.h"
#include "../types/lineSet3d.h"
#include "../types/seedSet3d.h"
#include "../types/timeVaryingSampler3d.h"

namespace vis
{
    class StreakLines3DNode final : public DataflowNode
    {
    public:
        StreakLines3DNode(
            std::shared_ptr<DataflowNode> vectorFieldInput = nullptr,
            std::shared_ptr<DataflowNode> seedInput = nullptr)
            : vectorFieldInput_(std::move(vectorFieldInput))
            , seedInput_(std::move(seedInput))
        {
        }

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
        {
            vectorFieldInput_ = std::move(input);
        }

        void setSeedInput(std::shared_ptr<DataflowNode> input)
        {
            seedInput_ = std::move(input);
        }

        void setParams(const StreaklineParams& params)
        {
            params_ = params;
        }

        [[nodiscard]] const StreaklineParams& params() const
        {
            return params_;
        }

        /// An external time-varying sampler and domain, e.g. cache-backed.
        void setExternalSampler(TimeVaryingSampler3D sampler, const Domain3D& domain)
        {
            externalSampler_ = std::move(sampler);
            externalDomain_  = domain;
            hasExternalSampler_ = true;
        }

        void clearExternalSampler()
        {
            externalSampler_ = nullptr;
            hasExternalSampler_ = false;
        }

        /// Clears all particles.
        void resetSimulation()
        {
            tracer_.reset();
            initialized_ = false;
            lastTime_ = -1.0;
        }

        [[nodiscard]] size_t totalParticleCount() const
        {
            return tracer_.totalParticleCount();
        }

        std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};

            TimeVaryingSampler3D sampler;
            Domain3D domain;

            if (hasExternalSampler_ && externalSampler_) {
                sampler = externalSampler_;
                domain  = externalDomain_;
            } else if (vectorFieldInput_) {
                // Analytic fields get a time-varying sampler; other registered types are wrapped as steady.
                const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
                sampler = asTimeVaryingSampler3D(fieldAny, &domain, params_.normalizeSamples);
                if (!sampler) {
                    return {};
                }
            } else {
                return {};
            }

            SeedSet3D seeds;
            if (seedInput_) {
                const AnyData seedAny = seedInput_->evaluate(0, ctx);
                if (seedAny.is<SeedSet3D>()) {
                    auto s = seedAny.get<SeedSet3D>();
                    if (s) seeds = *s;
                }
            }

            if (!initialized_ || seedVersion_ != seeds.version) {
                tracer_.initialize(seeds, domain);
                seedVersion_ = seeds.version;
                initialized_ = true;
                lastTime_ = ctx.timestep;

                tracer_.advance(sampler, static_cast<float>(ctx.timestep), 0.0f, params_);
            }

            const double currentTime = ctx.timestep;
            const double dtGlobal = currentTime - lastTime_;

            if (dtGlobal > 1.0e-8) {
                tracer_.advance(sampler,
                                static_cast<float>(currentTime),
                                static_cast<float>(dtGlobal),
                                params_);
                lastTime_ = currentTime;
            }

            auto result = std::make_shared<LineSet3D>(tracer_.extractLineSet(params_));
            return AnyData::make(std::move(result));
        }

    private:
        std::shared_ptr<DataflowNode> vectorFieldInput_;
        std::shared_ptr<DataflowNode> seedInput_;

        StreaklineTracer3D tracer_;
        StreaklineParams params_;

        TimeVaryingSampler3D externalSampler_;
        Domain3D externalDomain_;
        bool hasExternalSampler_ = false;

        bool initialized_ = false;
        double lastTime_ = -1.0;
        uint64_t seedVersion_ = 0;

        PortDesc in_[2]{
            {"vectorField", type_id<IVectorField3D>()},
            {"seedSet",     type_id<SeedSet3D>()}
        };
        PortDesc out_[1]{{"streakLines", type_id<LineSet3D>()}};
    };

} // namespace vis
