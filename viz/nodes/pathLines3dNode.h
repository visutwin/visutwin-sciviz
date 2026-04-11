//
// 3D pathline tracing dataflow node.
//
// Produces a LineSet3D of pathlines from a time-varying velocity field
// and a set of seed points. Time information comes from EvalContext.
//
// Accepts any registered vector field type — analytic fields drive a
// true time-varying sampler (v = f(x, t)); every other registered type
// is wrapped as steady (time parameter ignored). The dispatch lives in
// fieldInterfaceRegistry3d.h::asTimeVaryingSampler3D.
//
// For cache-backed discrete fields (e.g. Isabel wind), construct the
// TimeVaryingSampler3D externally and set it via setExternalSampler().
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

        // ── Configuration ────────────────────────────────────────────

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
        {
            vectorFieldInput_ = std::move(input);
        }

        void setSeedInput(std::shared_ptr<DataflowNode> input)
        {
            seedInput_ = std::move(input);
        }

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            switch (portIdx) {
                case 0: setVectorFieldInput(std::move(source)); break;
                case 1: setSeedInput(std::move(source)); break;
                default: break;
            }
        }

        void setTraceParams(const PathlineTraceParams& params)
        {
            traceParams_ = params;
        }

        [[nodiscard]] const PathlineTraceParams& traceParams() const
        {
            return traceParams_;
        }

        /// Set an external time-varying sampler (e.g. cache-backed).
        /// When set, this overrides the sampler derived from the input node.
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

        /// Whether to use EvalContext time as the pathline start time.
        /// If true, pathlines start at ctx.timestep (in timestep units).
        /// If false, uses traceParams_.startTime directly.
        void setUseContextTime(bool use) { useContextTime_ = use; }

        // ── DataflowNode interface ───────────────────────────────────

        std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};

            // Get seeds
            if (!seedInput_) return {};
            const AnyData seedAny = seedInput_->evaluate(0, ctx);
            if (!seedAny.is<SeedSet3D>()) return {};
            auto seeds = seedAny.get<SeedSet3D>();
            if (!seeds || seeds->empty()) return {};

            // Determine start time from context if requested
            PathlineTraceParams params = traceParams_;
            if (useContextTime_) {
                params.startTime = static_cast<float>(ctx.timestep);
            }

            // External sampler path (cache-backed)
            if (hasExternalSampler_ && externalSampler_) {
                auto result = std::make_shared<LineSet3D>(
                    tracer_.trace(externalSampler_, externalDomain_, *seeds, params));
                return AnyData::make(std::move(result));
            }

            // Node-input path: dispatch by the registry helper. Analytic
            // fields become true time-varying samplers; steady fields
            // (regular, rectilinear, curvilinear, unstructured) become
            // time-ignoring wrappers. Pathlines on a steady field reduce
            // to streamlines, but LineVertex3D::time still records
            // physical time.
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
