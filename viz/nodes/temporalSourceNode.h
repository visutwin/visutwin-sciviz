// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Temporal dataflow nodes over a TimestepCache: TemporalVolumeSourceNode (time-interpolated
// Volume3D) and TemporalStatisticsNode (statistics over a sliding window). Both drive prefetching.
//

#pragma once

#include <memory>
#include <span>

#include "../dataFlow.h"
#include "../volume.h"
#include "../temporal/timestepCache.h"
#include "../temporal/temporalInterpolator.h"
#include "../temporal/temporalStatistics.h"

namespace vis
{
    /// Interpolates cached timesteps at EvalContext::timestep (continuous time).
    class TemporalVolumeSourceNode final : public DataflowNode
    {
    public:
        TemporalVolumeSourceNode(
            std::shared_ptr<TimestepCache<Volume3D>> cache,
            int totalTimesteps,
            double timestepDuration = 1.0)
            : cache_(std::move(cache))
            , interpolator_(cache_.get(), totalTimesteps, timestepDuration)
        {
        }

        std::span<const PortDesc> inputPorts() const override
        {
            return {};
        }

        std::span<const PortDesc> outputPorts() const override
        {
            return {out_, 1};
        }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0 || !cache_) return {};

            cache_->updatePrefetch(
                ctx.timestepIndex,
                ctx.playbackDirection,
                ctx.frame);

            interpolator_.setMode(interpMode_);
            auto vol = interpolator_.interpolate(ctx.timestep);
            if (!vol) return {};

            return AnyData::make(std::move(vol));
        }

        void setInterpolationMode(TemporalInterpolation mode) { interpMode_ = mode; }
        [[nodiscard]] TemporalInterpolation interpolationMode() const { return interpMode_; }

    private:
        std::shared_ptr<TimestepCache<Volume3D>> cache_;
        TemporalInterpolator<Volume3D> interpolator_;
        TemporalInterpolation interpMode_ = TemporalInterpolation::Linear;
        PortDesc out_[1]{{"volume", type_id<Volume3D>()}};
    };

    /// Statistic over a sliding window, from EvalContext::computeTemporalStats, timestepIndex
    /// and statsWindowSize.
    class TemporalStatisticsNode final : public DataflowNode
    {
    public:
        explicit TemporalStatisticsNode(
            std::shared_ptr<TimestepCache<Volume3D>> cache)
            : cache_(std::move(cache))
            , computer_(cache_.get())
        {
        }

        std::span<const PortDesc> inputPorts() const override
        {
            return {};
        }

        std::span<const PortDesc> outputPorts() const override
        {
            return {out_, 1};
        }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0 || !cache_) return {};

            if (!ctx.computeTemporalStats) return {};

            auto result = computer_.compute(statType_, ctx.timestepIndex, ctx.statsWindowSize);
            if (!result.volume) return {};

            return AnyData::make(std::move(result.volume));
        }

        void setStatType(TemporalStatType type) { statType_ = type; }
        [[nodiscard]] TemporalStatType statType() const { return statType_; }

    private:
        std::shared_ptr<TimestepCache<Volume3D>> cache_;
        TemporalStatisticsComputer computer_;
        TemporalStatType statType_ = TemporalStatType::Mean;
        PortDesc out_[1]{{"statVolume", type_id<Volume3D>()}};
    };

} // namespace vis
