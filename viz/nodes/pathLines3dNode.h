//
// 3D pathline tracing dataflow node.
//
// Produces a LineSet3D of pathlines from a time-varying velocity field
// and a set of seed points.  Time information comes from EvalContext.
//
// Accepts input fields as:
//   - AnalyticVectorField3D  (procedural time-varying fields)
//   - VectorField3D          (steady-state field treated as constant in time)
//
// For cache-backed discrete fields (e.g. Isabel wind), construct the
// TimeVaryingSampler3D externally and set it via setExternalSampler().
//

#pragma once

#include <memory>
#include <span>

#include "../algorithms/pathlineTracer3d.h"
#include "../dataFlow.h"
#include "../types/timeVaryingSampler3d.h"
#include "../types/vectorField3d.h"
#include "../types/seedSet3d.h"
#include "../types/lineSet3d.h"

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

            // Node-input path
            if (!vectorFieldInput_) return {};
            const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);

            // AnalyticVectorField3D — naturally time-varying
            if (fieldAny.is<AnalyticVectorField3D>()) {
                auto field = fieldAny.get<AnalyticVectorField3D>();
                if (!field || !field->valid()) return {};

                auto sampler = makeTimeVaryingSampler(*field, params.normalizeSamples);
                auto result = std::make_shared<LineSet3D>(
                    tracer_.trace(sampler, field->domain, *seeds, params));
                return AnyData::make(std::move(result));
            }

            // VectorField3D — steady-state; treat velocity as time-independent.
            // The pathline reduces to a streamline in this case, but the
            // time axis is still tracked (LineVertex3D::time records physical time).
            if (fieldAny.is<VectorField3D>()) {
                auto field = fieldAny.get<VectorField3D>();
                if (!field || !field->valid()) return {};

                // Wrap steady field: ignore time parameter
                TimeVaryingSampler3D sampler =
                    [field, normalize = params.normalizeSamples](
                        const Vec3f& pos, float /*t*/) -> Vec3f {
                    Vec3f v = field->sampleTrilinear(pos);
                    if (normalize) {
                        const float l = std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
                        if (l > 0.0f) { v[0]/=l; v[1]/=l; v[2]/=l; }
                    }
                    return v;
                };

                auto result = std::make_shared<LineSet3D>(
                    tracer_.trace(sampler, field->domain, *seeds, params));
                return AnyData::make(std::move(result));
            }

            return {};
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
            {"vectorField", type_id<AnalyticVectorField3D>()},
            {"seedSet", type_id<SeedSet3D>()}
        };
        PortDesc out_[1]{{"pathLines", type_id<LineSet3D>()}};
    };

} // namespace vis
