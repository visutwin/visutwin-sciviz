//
// 3D stream line tracing dataflow node.
// Direct 3D port of streamLines2dNode.h.
//

#pragma once

#include <memory>

#include "../algorithms/integralLineTracer3d.h"
#include "../dataFlow.h"
#include "../types/fieldSampler3d.h"
#include "../types/rectilinearGrid3d.h"
#include "../types/curvilinearGrid3d.h"
#include "../types/unstructuredGrid3d.h"

namespace vis
{
    class StreamLines3DNode final : public DataflowNode
    {
    public:
        StreamLines3DNode(std::shared_ptr<DataflowNode> vectorFieldInput = nullptr,
                          std::shared_ptr<DataflowNode> seedInput = nullptr)
            : vectorFieldInput_(std::move(vectorFieldInput))
            , seedInput_(std::move(seedInput))
        {
        }

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input) { vectorFieldInput_ = std::move(input); }
        void setSeedInput(std::shared_ptr<DataflowNode> input) { seedInput_ = std::move(input); }

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            switch (portIdx) {
                case 0: setVectorFieldInput(std::move(source)); break;
                case 1: setSeedInput(std::move(source)); break;
                default: break;
            }
        }

        void setTraceParams(const IntegralLineTrace3DParams& params) { traceParams_ = params; }
        [[nodiscard]] const IntegralLineTrace3DParams& traceParams() const { return traceParams_; }

        std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0 || !vectorFieldInput_ || !seedInput_) {
                return {};
            }

            const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
            const AnyData seedAny = seedInput_->evaluate(0, ctx);

            if (!seedAny.is<SeedSet3D>()) {
                return {};
            }
            auto seeds = seedAny.get<SeedSet3D>();
            if (!seeds) {
                return {};
            }

            // Support both discrete VectorField3D and AnalyticVectorField3D
            if (fieldAny.is<VectorField3D>()) {
                auto field = fieldAny.get<VectorField3D>();
                if (!field || !field->valid()) {
                    return {};
                }
                auto result = std::make_shared<LineSet3D>(tracer_.trace(*field, *seeds, traceParams_));
                return AnyData::make(result);
            }

            if (fieldAny.is<AnalyticVectorField3D>()) {
                auto field = fieldAny.get<AnalyticVectorField3D>();
                if (!field || !field->valid()) {
                    return {};
                }
                auto result = std::make_shared<LineSet3D>(tracer_.trace(*field, *seeds, traceParams_));
                return AnyData::make(result);
            }

            // Rectilinear vector field (non-uniform axis spacing)
            if (fieldAny.is<RectilinearVectorField3D>()) {
                auto field = fieldAny.get<RectilinearVectorField3D>();
                if (!field || !field->valid()) {
                    return {};
                }
                auto sampler = makeVelocitySampler(*field, traceParams_.normalizeSamples);
                auto result = std::make_shared<LineSet3D>(
                    tracer_.trace(sampler, field->domain, *seeds, traceParams_));
                return AnyData::make(result);
            }

            // Curvilinear vector field (body-fitted grid)
            if (fieldAny.is<CurvilinearVectorField3D>()) {
                auto field = fieldAny.get<CurvilinearVectorField3D>();
                if (!field || !field->valid()) {
                    return {};
                }
                auto sampler = makeVelocitySampler(*field, traceParams_.normalizeSamples);
                auto result = std::make_shared<LineSet3D>(
                    tracer_.trace(sampler, field->domain, *seeds, traceParams_));
                return AnyData::make(result);
            }

            // Unstructured vector field (tet/hex mesh)
            if (fieldAny.is<UnstructuredVectorField3D>()) {
                auto field = fieldAny.get<UnstructuredVectorField3D>();
                if (!field || !field->valid()) {
                    return {};
                }
                auto sampler = makeVelocitySampler(*field, traceParams_.normalizeSamples);
                auto result = std::make_shared<LineSet3D>(
                    tracer_.trace(sampler, field->domain, *seeds, traceParams_));
                return AnyData::make(result);
            }

            return {};
        }

    private:
        std::shared_ptr<DataflowNode> vectorFieldInput_{};
        std::shared_ptr<DataflowNode> seedInput_{};

        IntegralLineTrace3DParams traceParams_{};
        IntegralLineTracer3D tracer_{};

        PortDesc in_[2]{{"vectorField", type_id<VectorField3D>()},
                        {"seedSet", type_id<SeedSet3D>()}};
        PortDesc out_[1]{{"streamLines", type_id<LineSet3D>()}};
    };
}
