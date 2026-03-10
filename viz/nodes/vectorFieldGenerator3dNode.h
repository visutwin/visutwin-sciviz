//
// 3D vector field generator dataflow node.
// Wraps procedural generators (tornado, Lorenz, ABC flow, etc.)
// as dataflow-compatible nodes, producing either AnalyticVectorField3D
// or discretized VectorField3D.
//

#pragma once

#include <memory>

#include "../dataFlow.h"
#include "../generators/vectorFieldGenerators3d.h"
#include "../types/vectorField3d.h"

namespace vis
{
    enum class VectorFieldPreset3D
    {
        Tornado,
        Lorenz,
        ABCFlow,
        Vortex
    };

    class VectorFieldGenerator3DNode final : public DataflowNode
    {
    public:
        std::span<const PortDesc> inputPorts() const override { return {in_, 0}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) {
                return {};
            }

            auto field = std::make_shared<AnalyticVectorField3D>();
            field->domain = domain_;
            field->time = static_cast<float>(ctx.timeSeconds);

            switch (preset_) {
                case VectorFieldPreset3D::Tornado:
                    field->sampleFn = &fieldGenerators3d::tornadoField;
                    field->userData = &tornadoParams_;
                    break;
                case VectorFieldPreset3D::Lorenz:
                    field->sampleFn = &fieldGenerators3d::lorenzField;
                    field->userData = &lorenzParams_;
                    break;
                case VectorFieldPreset3D::ABCFlow:
                    field->sampleFn = &fieldGenerators3d::abcFlowField;
                    field->userData = &abcFlowParams_;
                    break;
                case VectorFieldPreset3D::Vortex:
                default:
                    field->sampleFn = &fieldGenerators3d::vortexField;
                    field->userData = nullptr;
                    break;
            }

            return AnyData::make(field);
        }

        void setDomain(const Domain3D& domain) { domain_ = domain; }
        void setPreset(const VectorFieldPreset3D preset) { preset_ = preset; }

        // Parameter accessors for the different presets
        fieldGenerators3d::TornadoParams& tornadoParams() { return tornadoParams_; }
        fieldGenerators3d::LorenzParams& lorenzParams() { return lorenzParams_; }
        fieldGenerators3d::ABCFlowParams& abcFlowParams() { return abcFlowParams_; }

    private:
        Domain3D domain_{{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        VectorFieldPreset3D preset_ = VectorFieldPreset3D::Tornado;

        fieldGenerators3d::TornadoParams tornadoParams_{};
        fieldGenerators3d::LorenzParams lorenzParams_{};
        fieldGenerators3d::ABCFlowParams abcFlowParams_{};

        PortDesc in_[0]{};
        PortDesc out_[1]{{"vectorField", type_id<AnalyticVectorField3D>()}};
    };
}
