//
// 3D streakline dataflow node.
//
// Wraps StreaklineTracer3D for use in the dataflow graph.
// Manages the simulation lifecycle (initialize → advance → extract)
// driven by EvalContext timing.
//
// Inputs:
//   - vectorField: AnalyticVectorField3D or VectorField3D
//                  (or use setExternalSampler for cache-backed fields)
//   - seedSet:     SeedSet3D
//
// Output:
//   - streakLines: LineSet3D (compatible with TubeMeshGenerator)
//
// Each evaluate() call:
//   1. Detects time change from EvalContext
//   2. Calls tracer_.advance() to inject/advect/cull
//   3. Returns the current streakline geometry
//

#pragma once

#include <cmath>
#include <memory>
#include <span>

#include "../algorithms/streaklineTracer3d.h"
#include "../dataFlow.h"
#include "../types/lineSet3d.h"
#include "../types/seedSet3d.h"
#include "../types/timeVaryingSampler3d.h"
#include "../types/vectorField3d.h"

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

        void setParams(const StreaklineParams& params)
        {
            params_ = params;
        }

        [[nodiscard]] const StreaklineParams& params() const
        {
            return params_;
        }

        /// Set an external time-varying sampler and domain
        /// (e.g. cache-backed for Isabel wind data).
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

        /// Force a reset of the simulation (clear all particles).
        void resetSimulation()
        {
            tracer_.reset();
            initialized_ = false;
            lastTime_ = -1.0;
        }

        /// Total living particle count (for diagnostics).
        [[nodiscard]] size_t totalParticleCount() const
        {
            return tracer_.totalParticleCount();
        }

        // ── DataflowNode interface ───────────────────────────────────

        std::span<const PortDesc> inputPorts() const override { return {in_, 2}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};

            // ── Resolve sampler and domain ───────────────────────────
            TimeVaryingSampler3D sampler;
            Domain3D domain;

            if (hasExternalSampler_ && externalSampler_) {
                sampler = externalSampler_;
                domain  = externalDomain_;
            } else if (vectorFieldInput_) {
                const AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);

                if (fieldAny.is<AnalyticVectorField3D>()) {
                    auto field = fieldAny.get<AnalyticVectorField3D>();
                    if (!field || !field->valid()) return {};
                    sampler = makeTimeVaryingSampler(*field, params_.normalizeSamples);
                    domain  = field->domain;
                } else if (fieldAny.is<VectorField3D>()) {
                    auto field = fieldAny.get<VectorField3D>();
                    if (!field || !field->valid()) return {};
                    // Steady field: ignore time
                    sampler = [field, norm = params_.normalizeSamples](
                                  const Vec3f& pos, float /*t*/) -> Vec3f {
                        Vec3f v = field->sampleTrilinear(pos);
                        if (norm) {
                            const float l = std::sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
                            if (l > 0.0f) { v[0]/=l; v[1]/=l; v[2]/=l; }
                        }
                        return v;
                    };
                    domain = field->domain;
                } else {
                    return {};
                }
            } else {
                return {};
            }

            // ── Resolve seeds ────────────────────────────────────────
            SeedSet3D seeds;
            if (seedInput_) {
                const AnyData seedAny = seedInput_->evaluate(0, ctx);
                if (seedAny.is<SeedSet3D>()) {
                    auto s = seedAny.get<SeedSet3D>();
                    if (s) seeds = *s;
                }
            }

            // ── Initialize on first call or seed change ──────────────
            if (!initialized_ || seedVersion_ != seeds.version) {
                tracer_.initialize(seeds, domain);
                seedVersion_ = seeds.version;
                initialized_ = true;
                lastTime_ = ctx.timestep;

                // Inject initial particles without advection
                tracer_.advance(sampler, static_cast<float>(ctx.timestep), 0.0f, params_);
            }

            // ── Advance simulation if time has progressed ────────────
            const double currentTime = ctx.timestep;
            const double dtGlobal = currentTime - lastTime_;

            if (dtGlobal > 1.0e-8) {
                tracer_.advance(sampler,
                                static_cast<float>(currentTime),
                                static_cast<float>(dtGlobal),
                                params_);
                lastTime_ = currentTime;
            }

            // ── Extract and return ───────────────────────────────────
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
            {"vectorField", type_id<AnalyticVectorField3D>()},
            {"seedSet", type_id<SeedSet3D>()}
        };
        PortDesc out_[1]{{"streakLines", type_id<LineSet3D>()}};
    };

} // namespace vis
