//
// 3D FTLE (Finite-Time Lyapunov Exponent) dataflow node.
//
// Wraps FTLEComputer3D for use in the dataflow graph.
// Outputs a scalar Volume3D of FTLE values that can be fed to
// MarchingCubes for isosurface extraction of Lagrangian coherent
// structures (LCS).
//
// Inputs:
//   - vectorField: AnalyticVectorField3D or VectorField3D
//                  (or use setExternalSampler for cache-backed fields)
//
// Output:
//   - ftleField: Volume3D (scalar FTLE values)
//
// Usage patterns:
//   a) Procedural field (tornado, ABC flow):
//        Set vectorFieldInput to an AnalyticVectorField3D source.
//        FTLE is computed fresh each evaluate() call.
//
//   b) Cache-backed discrete field (Isabel wind):
//        Call setExternalSampler() with a TimestepCache-based sampler.
//        Start time is taken from EvalContext::timestep.
//
// The 95th percentile FTLE value is available via lastResult() and
// makes a good automatic isosurface threshold.
//

#pragma once

#include <memory>
#include <span>

#include "../algorithms/ftleComputer3d.h"
#include "../dataFlow.h"
#include "../types/timeVaryingSampler3d.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis
{
    class FTLENode final : public DataflowNode
    {
    public:
        explicit FTLENode(
            std::shared_ptr<DataflowNode> vectorFieldInput = nullptr)
            : vectorFieldInput_(std::move(vectorFieldInput))
        {
        }

        // ── Configuration ────────────────────────────────────────────

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
        {
            vectorFieldInput_ = std::move(input);
        }

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            if (portIdx == 0) setVectorFieldInput(std::move(source));
        }

        void setParams(const FTLEParams& params)
        {
            params_ = params;
        }

        [[nodiscard]] const FTLEParams& params() const
        {
            return params_;
        }

        /// Set an external time-varying sampler and domain
        /// (e.g., cache-backed for Isabel wind data).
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

        /// Whether to read start time from EvalContext::timestep.
        /// If true (default), params_.startTime is overridden each frame.
        void setUseContextTime(bool use) { useContextTime_ = use; }

        /// Access the last computation result (for threshold heuristics).
        [[nodiscard]] const FTLEResult& lastResult() const { return lastResult_; }

        // ── DataflowNode interface ───────────────────────────────────

        std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};

            FTLEParams params = params_;
            if (useContextTime_) {
                params.startTime = static_cast<float>(ctx.timestep);
            }

            // ── External sampler path (cache-backed) ────────────────
            if (hasExternalSampler_ && externalSampler_) {
                lastResult_ = FTLEComputer3D::compute(
                    externalSampler_, externalDomain_, params);
                auto result = std::make_shared<Volume3D>(
                    std::move(lastResult_.volume));
                return AnyData::make(std::move(result));
            }

            // ── Node-input path ─────────────────────────────────────
            if (!vectorFieldInput_) return {};
            const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);

            // AnalyticVectorField3D — naturally time-varying
            if (fieldAny.is<AnalyticVectorField3D>()) {
                auto field = fieldAny.get<AnalyticVectorField3D>();
                if (!field || !field->valid()) return {};

                auto sampler = makeTimeVaryingSampler(*field, params.normalizeSamples);
                lastResult_ = FTLEComputer3D::compute(
                    sampler, field->domain, params);
                auto result = std::make_shared<Volume3D>(
                    std::move(lastResult_.volume));
                return AnyData::make(std::move(result));
            }

            // VectorField3D — steady-state field
            if (fieldAny.is<VectorField3D>()) {
                auto field = fieldAny.get<VectorField3D>();
                if (!field || !field->valid()) return {};

                lastResult_ = FTLEComputer3D::compute(*field, params);
                auto result = std::make_shared<Volume3D>(
                    std::move(lastResult_.volume));
                return AnyData::make(std::move(result));
            }

            return {};
        }

    private:
        std::shared_ptr<DataflowNode> vectorFieldInput_;

        FTLEParams params_;
        FTLEResult lastResult_;

        TimeVaryingSampler3D externalSampler_;
        Domain3D externalDomain_;
        bool hasExternalSampler_ = false;
        bool useContextTime_ = true;

        PortDesc in_[1]{
            {"vectorField", type_id<AnalyticVectorField3D>()}
        };
        PortDesc out_[1]{{"ftleField", type_id<Volume3D>()}};
    };

} // namespace vis
