// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// 3D pathline dataflow node: seeds + time-varying velocity field -> LineSet3D, with time from
// EvalContext. Analytic fields are sampled as v = f(x, t); other fields are treated as steady.
// For cache-backed discrete fields, pass a sampler via setExternalSampler().
//

#pragma once

#include <memory>
#include <span>

#include "../algorithms/pathlineTracer3d.h"
#include "../dataFlow.h"
#include "../types/fieldInterface3d.h"
#include "../types/fieldInterfaceRegistry3d.h"
#include "../types/lineSet3d.h"
#include "../types/seedSet3d.h"
#include "../types/timeVaryingSampler3d.h"

namespace vis
{
    class PathLines3DNode final : public DataflowNode
    {
    public:
        PathLines3DNode(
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

        void setTraceParams(const PathlineTraceParams& params)
        {
            traceParams_ = params;
        }

        [[nodiscard]] const PathlineTraceParams& traceParams() const
        {
            return traceParams_;
        }

        /// Overrides the sampler derived from the input node (e.g. a cache-backed one).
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

        /// If true, pathlines start at ctx.timestep; otherwise at traceParams_.startTime.
        void setUseContextTime(bool use) { useContextTime_ = use; }

        std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};

            if (!seedInput_) return {};
            const AnyData seedAny = seedInput_->evaluate(0, ctx);
            if (!seedAny.is<SeedSet3D>()) return {};
            auto seeds = seedAny.get<SeedSet3D>();
            if (!seeds || seeds->empty()) return {};

            PathlineTraceParams params = traceParams_;
            if (useContextTime_) {
                params.startTime = static_cast<float>(ctx.timestep);
            }

            if (hasExternalSampler_ && externalSampler_) {
                auto result = std::make_shared<LineSet3D>(
                    tracer_.trace(externalSampler_, externalDomain_, *seeds, params));
                return AnyData::make(std::move(result));
            }

            // Steady fields become time-ignoring wrappers; LineVertex3D::time still records physical time.
            if (!vectorFieldInput_) return {};
            const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);

            Domain3D bounds{};
            auto sampler = asTimeVaryingSampler3D(fieldAny, &bounds, params.normalizeSamples);
            if (!sampler) {
                return {};
            }

            auto result = std::make_shared<LineSet3D>(
                tracer_.trace(sampler, bounds, *seeds, params));
            return AnyData::make(std::move(result));
        }

    private:
        std::shared_ptr<DataflowNode> vectorFieldInput_;
        std::shared_ptr<DataflowNode> seedInput_;

        PathlineTraceParams traceParams_;
        PathlineTracer3D tracer_;

        TimeVaryingSampler3D externalSampler_;
        Domain3D externalDomain_;
        bool hasExternalSampler_ = false;
        bool useContextTime_ = true;

        PortDesc in_[2]{
            {"vectorField", type_id<IVectorField3D>()},
            {"seedSet",     type_id<SeedSet3D>()}
        };
        PortDesc out_[1]{{"pathLines", type_id<LineSet3D>()}};
    };

} // namespace vis
