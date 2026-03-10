#pragma once

#include <memory>

#include "../algorithms/integralLineTracer2d.h"
#include "../dataFlow.h"

namespace vis
{
    class StreamLines2DNode final : public DataflowNode
    {
    public:
        StreamLines2DNode(std::shared_ptr<DataflowNode> vectorFieldInput = nullptr,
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

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            switch (portIdx) {
                case 0: setVectorFieldInput(std::move(source)); break;
                case 1: setSeedInput(std::move(source)); break;
                default: break;
            }
        }

        void setTraceParams(const IntegralLineTrace2DParams& params) { traceParams_ = params; }
        [[nodiscard]] const IntegralLineTrace2DParams& traceParams() const { return traceParams_; }

        std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0 || !vectorFieldInput_ || !seedInput_) {
                return {};
            }

            const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
            const AnyData seedAny = seedInput_->evaluate(0, ctx);

            if (!fieldAny.is<VectorField2D>() || !seedAny.is<SeedSet2D>()) {
                return {};
            }

            auto field = fieldAny.get<VectorField2D>();
            auto seeds = seedAny.get<SeedSet2D>();
            if (!field || !seeds) {
                return {};
            }

            auto result = std::make_shared<LineSet2D>(tracer_.trace(*field, *seeds, traceParams_));
            return AnyData::make(result);
        }

    private:
        std::shared_ptr<DataflowNode> vectorFieldInput_{};
        std::shared_ptr<DataflowNode> seedInput_{};

        IntegralLineTrace2DParams traceParams_{};
        IntegralLineTracer2D tracer_{};

        PortDesc in_[2]{{"vectorField", type_id<VectorField2D>()},
                        {"seedSet", type_id<SeedSet2D>()}};
        PortDesc out_[1]{{"streamLines", type_id<LineSet2D>()}};
    };
}
