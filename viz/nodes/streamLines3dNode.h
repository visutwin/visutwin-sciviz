//
// 3D stream line tracing dataflow node.
//
// Accepts any registered vector field type (VectorField3D, Analytic,
// Rectilinear, Curvilinear, Unstructured) via the IVectorField3D
// interface — the concrete-type cascade that used to live here moved
// into fieldInterfaceRegistry3d.h.
//

#pragma once

#include <memory>

#include "../algorithms/integralLineTracer3d.h"
#include "../dataFlow.h"
#include "../types/fieldInterface3d.h"
#include "../types/fieldInterfaceRegistry3d.h"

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
            const AnyData seedAny  = seedInput_->evaluate(0, ctx);

            if (!seedAny.is<SeedSet3D>()) {
                return {};
            }
            auto seeds = seedAny.get<SeedSet3D>();
            if (!seeds) {
                return {};
            }

            // Single dispatch for all registered vector-field types.
            // Adding a new grid variant (e.g. AMR, particle) is a one-line
            // change in fieldInterfaceRegistry3d.h — this node stays
            // untouched.
            const auto field = asVectorField3D(fieldAny);
            if (!field || !field->isValid()) {
                return {};
            }

            // Build a sampler that forwards through the interface, with
            // optional normalization applied on top. Captures a
            // shared_ptr by value so the field outlives the sampler.
            const bool normalize = traceParams_.normalizeSamples;
            auto sampler = [field, normalize](const Vec3f& pos) -> Vec3f {
                Vec3f v = field->sampleAt(pos);
                if (normalize) {
                    const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    if (l > 0.0f) { v[0] /= l; v[1] /= l; v[2] /= l; }
                }
                return v;
            };

            auto result = std::make_shared<LineSet3D>(
                tracer_.trace(sampler, field->bounds(), *seeds, traceParams_));
            return AnyData::make(result);
        }

    private:
        std::shared_ptr<DataflowNode> vectorFieldInput_{};
        std::shared_ptr<DataflowNode> seedInput_{};

        IntegralLineTrace3DParams traceParams_{};
        IntegralLineTracer3D tracer_{};

        // Port type is the abstract interface — any field implementing
        // IVectorField3D is accepted regardless of the concrete backing
        // grid type.
        PortDesc in_[2]{{"vectorField", type_id<IVectorField3D>()},
                        {"seedSet",     type_id<SeedSet3D>()}};
        PortDesc out_[1]{{"streamLines", type_id<LineSet3D>()}};
    };
}
