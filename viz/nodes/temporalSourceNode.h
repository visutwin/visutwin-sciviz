//
// Dataflow nodes for temporal navigation.
//
// TemporalVolumeSourceNode  — produces time-interpolated Volume3D
// TemporalStatisticsNode    — produces temporal-statistics Volume3D
//
// Both wrap TimestepCache and drive prefetching from EvalContext.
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
    /// Dataflow source node producing time-interpolated Volume3D.
    ///
    /// Reads EvalContext::timestep to determine the continuous time position,
    /// calls the TemporalInterpolator to blend cached timesteps, and drives
    /// prefetching on each evaluate() call.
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

            // Drive prefetching
            cache_->updatePrefetch(
                ctx.timestepIndex,
                ctx.playbackDirection,
                ctx.frame);

            // Interpolate at the current continuous time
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

    /// Dataflow node producing temporal statistics as a Volume3D.
    ///
    /// Reads EvalContext::computeTemporalStats, timestepIndex, and statsWindowSize
    /// to compute the requested statistic over a sliding time window.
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
