//
// 3D seed point generator dataflow node.
// Direct 3D port of seedPointGenerator2dNode.h.
// Supports Grid, Random, and Halton seeding modes within a Domain3D.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>

#include "../dataFlow.h"
#include "../types/seedSet3d.h"
#include "../types/vectorField3d.h"

namespace vis
{
    enum class SeedGenerator3DMode
    {
        Grid,
        Random,
        Halton
    };

    class SeedPointGenerator3DNode final : public DataflowNode
    {
    public:
        explicit SeedPointGenerator3DNode(std::shared_ptr<DataflowNode> vectorFieldInput = nullptr)
            : vectorFieldInput_(std::move(vectorFieldInput))
        {
        }

        void setVectorFieldInput(std::shared_ptr<DataflowNode> input) { vectorFieldInput_ = std::move(input); }

        void setInputNode(uint32_t portIdx, std::shared_ptr<DataflowNode> source) override
        {
            if (portIdx == 0) setVectorFieldInput(std::move(source));
        }

        void setMode(const SeedGenerator3DMode mode) { mode_ = mode; }
        void setOutputSpace(const SeedSpace3D space) { outputSpace_ = space; }
        void setRandomSeed(const uint32_t seed) { randomSeed_ = seed; }
        void setGridResolution(const Vec3i& grid)
        {
            gridResolution_ = {std::max(1, grid[0]), std::max(1, grid[1]), std::max(1, grid[2])};
        }
        void setCount(const size_t count) { count_ = std::max<size_t>(1, count); }
        void setJitter(const bool enabled, const float amount)
        {
            jitterEnabled_ = enabled;
            jitterAmount_ = std::clamp(amount, 0.0f, 1.0f);
        }

        /// Set an explicit domain. When provided, this overrides the field's domain.
        void setDomain(const Domain3D& domain)
        {
            explicitDomain_ = domain;
            useExplicitDomain_ = true;
        }

        std::span<const PortDesc> inputPorts() const override { return {in_, 1}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) {
                return {};
            }

            auto seeds = std::make_shared<SeedSet3D>();
            seeds->space = outputSpace_;

            Domain3D domain{};
            if (useExplicitDomain_) {
                domain = explicitDomain_;
            } else if (vectorFieldInput_) {
                AnyData fieldAny = vectorFieldInput_->evaluate(0, ctx);
                if (fieldAny.is<VectorField3D>()) {
                    auto field = fieldAny.get<VectorField3D>();
                    if (field && field->valid()) {
                        domain = field->domain;
                    }
                }
            }

            switch (mode_) {
                case SeedGenerator3DMode::Grid:
                    generateGrid(*seeds, domain);
                    break;
                case SeedGenerator3DMode::Random:
                    generateRandom(*seeds, domain);
                    break;
                case SeedGenerator3DMode::Halton:
                default:
                    generateHalton(*seeds, domain);
                    break;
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

        Vec3f applyDomain(const Domain3D& d, const Vec3f& uvw) const
        {
            const float u = std::clamp(uvw[0], 0.0f, 1.0f);
            const float v = std::clamp(uvw[1], 0.0f, 1.0f);
            const float w = std::clamp(uvw[2], 0.0f, 1.0f);
            if (outputSpace_ == SeedSpace3D::Data) {
                return {u, v, w};
            }
            return {
                d.min[0] + u * d.extentX(),
                d.min[1] + v * d.extentY(),
                d.min[2] + w * d.extentZ(),
            };
        }

        Vec3f withJitter(const Vec3f& uvw, const Vec3f& cellSize, std::mt19937& rng) const
        {
            if (!jitterEnabled_ || jitterAmount_ <= 0.0f) {
                return uvw;
            }
            std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
            return {
                uvw[0] + dist(rng) * cellSize[0] * jitterAmount_,
                uvw[1] + dist(rng) * cellSize[1] * jitterAmount_,
                uvw[2] + dist(rng) * cellSize[2] * jitterAmount_,
            };
        }

        void generateGrid(SeedSet3D& out, const Domain3D& domain) const
        {
            out.positions.clear();
            const auto total = static_cast<size_t>(gridResolution_[0]) *
                               static_cast<size_t>(gridResolution_[1]) *
                               static_cast<size_t>(gridResolution_[2]);
            out.positions.reserve(total);

            std::mt19937 rng(randomSeed_);
            const Vec3f cellSize{1.0f / static_cast<float>(gridResolution_[0]),
                                 1.0f / static_cast<float>(gridResolution_[1]),
                                 1.0f / static_cast<float>(gridResolution_[2])};

            for (int z = 0; z < gridResolution_[2]; ++z) {
                for (int y = 0; y < gridResolution_[1]; ++y) {
                    for (int x = 0; x < gridResolution_[0]; ++x) {
                        Vec3f uvw{(static_cast<float>(x) + 0.5f) * cellSize[0],
                                  (static_cast<float>(y) + 0.5f) * cellSize[1],
                                  (static_cast<float>(z) + 0.5f) * cellSize[2]};
                        uvw = withJitter(uvw, cellSize, rng);
                        out.positions.push_back(applyDomain(domain, uvw));
                    }
                }
            }
            ++out.version;
        }

        void generateRandom(SeedSet3D& out, const Domain3D& domain) const
        {
            out.positions.clear();
            out.positions.reserve(count_);

            std::mt19937 rng(randomSeed_);
            std::uniform_real_distribution<float> d(0.0f, 1.0f);

            for (size_t i = 0; i < count_; ++i) {
                out.positions.push_back(applyDomain(domain, {d(rng), d(rng), d(rng)}));
            }
            ++out.version;
        }

        void generateHalton(SeedSet3D& out, const Domain3D& domain) const
        {
            out.positions.clear();
            out.positions.reserve(count_);

            // Halton bases 2, 3, 5 for three dimensions (co-prime)
            for (size_t i = 1; i <= count_; ++i) {
                const Vec3f uvw{halton(i, 2), halton(i, 3), halton(i, 5)};
                out.positions.push_back(applyDomain(domain, uvw));
            }
            ++out.version;
        }

        std::shared_ptr<DataflowNode> vectorFieldInput_{};

        SeedGenerator3DMode mode_ = SeedGenerator3DMode::Halton;
        SeedSpace3D outputSpace_ = SeedSpace3D::World;
        uint32_t randomSeed_ = 0;
        Vec3i gridResolution_{8, 8, 8};
        size_t count_ = 512;
        bool jitterEnabled_ = false;
        float jitterAmount_ = 0.25f;
        bool useExplicitDomain_ = false;
        Domain3D explicitDomain_{};

        PortDesc in_[1]{{"vectorField", type_id<VectorField3D>()}};
        PortDesc out_[1]{{"seeds", type_id<SeedSet3D>()}};
    };
}
