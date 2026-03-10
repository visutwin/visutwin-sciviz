#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>

#include "../dataFlow.h"
#include "../types/seedSet2d.h"
#include "../types/vectorField2d.h"

namespace vis
{
    enum class SeedGenerator2DMode
    {
        Grid,
        Random,
        Halton
    };

    class SeedPointGenerator2DNode final : public DataflowNode
    {
    public:
        explicit SeedPointGenerator2DNode(std::shared_ptr<DataflowNode> vectorFieldInput = nullptr)
            : vectorFieldInput_(std::move(vectorFieldInput))
        {
        }

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input)
        {
            vectorFieldInput_ = std::move(input);
        }

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            if (portIdx == 0) setVectorFieldInput(std::move(source));
        }

        void setMode(const SeedGenerator2DMode mode) { mode_ = mode; }
        void setOutputSpace(const SeedSpace2D space) { outputSpace_ = space; }
        void setRandomSeed(const uint32_t seed) { randomSeed_ = seed; }
        void setGridResolution(const Vec2i grid) { gridResolution_ = {std::max(1, grid[0]), std::max(1, grid[1])}; }
        void setCount(const size_t count) { count_ = std::max<size_t>(1, count); }
        void setJitter(const bool enabled, const float amount)
        {
            jitterEnabled_ = enabled;
            jitterAmount_ = std::clamp(amount, 0.0f, 1.0f);
        }

        std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) {
                return {};
            }

            auto seeds = std::make_shared<SeedSet2D>();
            seeds->space = outputSpace_;

            Domain2D domain{};
            bool haveField = false;
            std::shared_ptr<VectorField2D> field;
            if (vectorFieldInput_) {
                AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
                if (fieldAny.is<VectorField2D>()) {
                    field = fieldAny.get<VectorField2D>();
                    if (field && field->valid()) {
                        domain = field->domain;
                        haveField = true;
                    }
                }
            }

            switch (mode_) {
                case SeedGenerator2DMode::Grid:
                    generateGrid(*seeds, domain);
                    break;
                case SeedGenerator2DMode::Random:
                    generateRandom(*seeds, domain);
                    break;
                case SeedGenerator2DMode::Halton:
                default:
                    generateHalton(*seeds, domain);
                    break;
            }

            if (outputSpace_ == SeedSpace2D::World && !haveField) {
                // keep default [0,1] world domain when field input is unavailable
            }

            return AnyData::make(seeds);
        }

    private:
        static float halton(const size_t index, const int base)
        {
            float f = 1.0f;
            float r = 0.0f;
            size_t i = index;
            while (i > 0) {
                f /= static_cast<float>(base);
                r += f * static_cast<float>(i % static_cast<size_t>(base));
                i /= static_cast<size_t>(base);
            }
            return r;
        }

        Vec2f applyDomain(const Domain2D& d, const Vec2f uv) const
        {
            if (outputSpace_ == SeedSpace2D::Data) {
                return {std::clamp(uv[0], 0.0f, 1.0f), std::clamp(uv[1], 0.0f, 1.0f)};
            }
            return {
                d.min[0] + std::clamp(uv[0], 0.0f, 1.0f) * d.width(),
                d.min[1] + std::clamp(uv[1], 0.0f, 1.0f) * d.height(),
            };
        }

        Vec2f withJitter(const Vec2f uv, const Vec2f cellSize, std::mt19937& rng) const
        {
            if (!jitterEnabled_ || jitterAmount_ <= 0.0f) {
                return uv;
            }
            std::uniform_real_distribution<float> d(-0.5f, 0.5f);
            return {
                uv[0] + d(rng) * cellSize[0] * jitterAmount_,
                uv[1] + d(rng) * cellSize[1] * jitterAmount_,
            };
        }

        void generateGrid(SeedSet2D& out, const Domain2D& domain) const
        {
            out.positions.clear();
            out.positions.reserve(static_cast<size_t>(gridResolution_[0]) * static_cast<size_t>(gridResolution_[1]));

            std::mt19937 rng(randomSeed_);
            const Vec2f cellSize{1.0f / static_cast<float>(gridResolution_[0]),
                                 1.0f / static_cast<float>(gridResolution_[1])};

            for (int y = 0; y < gridResolution_[1]; ++y) {
                for (int x = 0; x < gridResolution_[0]; ++x) {
                    Vec2f uv{(static_cast<float>(x) + 0.5f) * cellSize[0],
                             (static_cast<float>(y) + 0.5f) * cellSize[1]};
                    uv = withJitter(uv, cellSize, rng);
                    out.positions.push_back(applyDomain(domain, uv));
                }
            }
            ++out.version;
        }

        void generateRandom(SeedSet2D& out, const Domain2D& domain) const
        {
            out.positions.clear();
            out.positions.reserve(count_);

            std::mt19937 rng(randomSeed_);
            std::uniform_real_distribution<float> d(0.0f, 1.0f);

            for (size_t i = 0; i < count_; ++i) {
                out.positions.push_back(applyDomain(domain, {d(rng), d(rng)}));
            }
            ++out.version;
        }

        void generateHalton(SeedSet2D& out, const Domain2D& domain) const
        {
            out.positions.clear();
            out.positions.reserve(count_);

            for (size_t i = 1; i <= count_; ++i) {
                const Vec2f uv{halton(i, 2), halton(i, 3)};
                out.positions.push_back(applyDomain(domain, uv));
            }
            ++out.version;
        }

        std::shared_ptr<DataflowNode> vectorFieldInput_{};

        SeedGenerator2DMode mode_ = SeedGenerator2DMode::Halton;
        SeedSpace2D outputSpace_ = SeedSpace2D::World;
        uint32_t randomSeed_ = 0;
        Vec2i gridResolution_{16, 16};
        size_t count_ = 256;
        bool jitterEnabled_ = false;
        float jitterAmount_ = 0.25f;

        PortDesc in_[1]{{"vectorField", type_id<VectorField2D>()}};
        PortDesc out_[1]{{"seeds", type_id<SeedSet2D>()}};
    };
}
