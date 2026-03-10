//
// Temporal statistics over sliding time windows.
//
// Computes per-voxel statistics across cached timesteps:
//   Mean, Variance, StdDev, Min, Max, Range, Gradient (dV/dt), Anomaly (z-score)
//
// Output is a Volume3D that feeds directly into MarchingCubes / rendering.
// CPU-only — GPU acceleration is future work.
//

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#include "../volume.h"
#include "timestepCache.h"

namespace vis
{
    enum class TemporalStatType : uint8_t
    {
        Mean,
        Variance,
        StdDev,
        Min,
        Max,
        Range,
        Gradient,
        Anomaly
    };

    [[nodiscard]] inline std::string temporalStatName(TemporalStatType type)
    {
        switch (type) {
            case TemporalStatType::Mean:     return "Mean";
            case TemporalStatType::Variance: return "Variance";
            case TemporalStatType::StdDev:   return "StdDev";
            case TemporalStatType::Min:      return "Min";
            case TemporalStatType::Max:      return "Max";
            case TemporalStatType::Range:    return "Range";
            case TemporalStatType::Gradient: return "Gradient";
            case TemporalStatType::Anomaly:  return "Anomaly";
        }
        return "Unknown";
    }

    struct TemporalStatResult
    {
        std::shared_ptr<Volume3D> volume;
        TemporalStatType type{};
        int windowSize = 0;
        int centerTimestep = 0;
        int actualSamples = 0;      ///< How many timesteps were actually available.
        double computeTimeMs = 0.0;
    };

    class TemporalStatisticsComputer
    {
    public:
        explicit TemporalStatisticsComputer(TimestepCache<Volume3D>* cache)
            : cache_(cache)
        {
        }

        /// Compute a temporal statistic centered at a given timestep.
        /// The window spans [centerTimestep - halfW, centerTimestep + halfW],
        /// clamped to [0, totalTimesteps).  Missing (un-cached) timesteps are skipped.
        [[nodiscard]] TemporalStatResult compute(
            TemporalStatType type, int centerTimestep, int windowSize) const
        {
            const auto t0 = std::chrono::steady_clock::now();

            TemporalStatResult result;
            result.type = type;
            result.windowSize = windowSize;
            result.centerTimestep = centerTimestep;

            // Gather available timesteps in the window
            const int halfW = windowSize / 2;
            const int lo = std::max(0, centerTimestep - halfW);
            const int hi = std::min(cache_->config().totalTimesteps - 1, centerTimestep + halfW);

            std::vector<std::shared_ptr<Volume3D>> vols;
            vols.reserve(static_cast<size_t>(hi - lo + 1));

            for (int i = lo; i <= hi; ++i) {
                auto vol = cache_->getTimestep(i);
                if (vol && vol->valid()) {
                    vols.push_back(std::move(vol));
                }
            }

            result.actualSamples = static_cast<int>(vols.size());

            if (vols.empty()) {
                spdlog::warn("[TemporalStats] No cached timesteps in window [{},{}]", lo, hi);
                result.computeTimeMs = 0.0;
                return result;
            }

            switch (type) {
                case TemporalStatType::Mean:
                    result.volume = computeMean(vols);
                    break;
                case TemporalStatType::Variance:
                    result.volume = computeVariance(vols);
                    break;
                case TemporalStatType::StdDev:
                    result.volume = computeStdDev(vols);
                    break;
                case TemporalStatType::Min:
                    result.volume = computeMin(vols);
                    break;
                case TemporalStatType::Max:
                    result.volume = computeMax(vols);
                    break;
                case TemporalStatType::Range:
                    result.volume = computeRange(vols);
                    break;
                case TemporalStatType::Gradient:
                    result.volume = computeGradient(centerTimestep);
                    break;
                case TemporalStatType::Anomaly:
                    result.volume = computeAnomaly(vols, centerTimestep);
                    break;
            }

            const auto t1 = std::chrono::steady_clock::now();
            result.computeTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

            spdlog::debug("[TemporalStats] {} over {} samples: {:.1f} ms",
                temporalStatName(type), result.actualSamples, result.computeTimeMs);

            return result;
        }

    private:
        static std::shared_ptr<Volume3D> makeResultLike(const Volume3D& ref)
        {
            auto out = std::make_shared<Volume3D>();
            out->dims = ref.dims;
            out->spacing = ref.spacing;
            out->domain = ref.domain;
            out->data.resize(ref.data.size(), 0.0f);
            return out;
        }

        static std::shared_ptr<Volume3D> computeMean(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto out = makeResultLike(*vols[0]);
            const size_t count = out->data.size();
            const float invN = 1.0f / static_cast<float>(vols.size());

            for (const auto& vol : vols) {
                for (size_t i = 0; i < count; ++i) {
                    out->data[i] += vol->data[i];
                }
            }
            for (size_t i = 0; i < count; ++i) {
                out->data[i] *= invN;
            }

            ++out->version;
            return out;
        }

        static std::shared_ptr<Volume3D> computeVariance(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            // Two-pass: first compute mean, then compute variance
            auto mean = computeMean(vols);
            auto out = makeResultLike(*vols[0]);
            const size_t count = out->data.size();
            const float invN = 1.0f / static_cast<float>(vols.size());

            for (const auto& vol : vols) {
                for (size_t i = 0; i < count; ++i) {
                    const float diff = vol->data[i] - mean->data[i];
                    out->data[i] += diff * diff;
                }
            }
            for (size_t i = 0; i < count; ++i) {
                out->data[i] *= invN;
            }

            ++out->version;
            return out;
        }

        static std::shared_ptr<Volume3D> computeStdDev(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto var = computeVariance(vols);
            for (auto& v : var->data) {
                v = std::sqrt(v);
            }
            ++var->version;
            return var;
        }

        static std::shared_ptr<Volume3D> computeMin(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto out = makeResultLike(*vols[0]);
            const size_t count = out->data.size();

            // Initialize with first volume
            std::copy(vols[0]->data.begin(), vols[0]->data.end(), out->data.begin());

            for (size_t v = 1; v < vols.size(); ++v) {
                for (size_t i = 0; i < count; ++i) {
                    out->data[i] = std::min(out->data[i], vols[v]->data[i]);
                }
            }

            ++out->version;
            return out;
        }

        static std::shared_ptr<Volume3D> computeMax(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto out = makeResultLike(*vols[0]);
            const size_t count = out->data.size();

            std::copy(vols[0]->data.begin(), vols[0]->data.end(), out->data.begin());

            for (size_t v = 1; v < vols.size(); ++v) {
                for (size_t i = 0; i < count; ++i) {
                    out->data[i] = std::max(out->data[i], vols[v]->data[i]);
                }
            }

            ++out->version;
            return out;
        }

        static std::shared_ptr<Volume3D> computeRange(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto minVol = computeMin(vols);
            auto maxVol = computeMax(vols);
            const size_t count = minVol->data.size();

            for (size_t i = 0; i < count; ++i) {
                minVol->data[i] = maxVol->data[i] - minVol->data[i];
            }

            ++minVol->version;
            return minVol;
        }

        /// Central difference: dV/dt = (V_{i+1} - V_{i-1}) / 2
        [[nodiscard]] std::shared_ptr<Volume3D> computeGradient(int centerTimestep) const
        {
            const int prev = std::max(0, centerTimestep - 1);
            const int next = std::min(cache_->config().totalTimesteps - 1, centerTimestep + 1);

            auto volPrev = cache_->getTimestep(prev);
            auto volNext = cache_->getTimestep(next);

            if (!volPrev || !volNext) return nullptr;

            auto out = makeResultLike(*volPrev);
            const size_t count = out->data.size();

            // dt = number of timestep gaps (1 for central diff, 2 if prev != next - 1)
            const float invTwoDt = (prev == next) ? 0.0f : 0.5f / static_cast<float>(next - prev);

            for (size_t i = 0; i < count; ++i) {
                out->data[i] = (volNext->data[i] - volPrev->data[i]) * invTwoDt;
            }

            // Normalize gradient to [0,1] for visualization
            float minG = std::numeric_limits<float>::max();
            float maxG = std::numeric_limits<float>::lowest();
            for (const auto& v : out->data) {
                minG = std::min(minG, v);
                maxG = std::max(maxG, v);
            }
            if (maxG > minG) {
                const float invRange = 1.0f / (maxG - minG);
                for (auto& v : out->data) {
                    v = (v - minG) * invRange;
                }
            }

            ++out->version;
            return out;
        }

        /// Anomaly = (current - mean) / stddev (z-score).
        /// Normalized to [0,1] for visualization.
        [[nodiscard]] std::shared_ptr<Volume3D> computeAnomaly(
            const std::vector<std::shared_ptr<Volume3D>>& vols,
            int centerTimestep) const
        {
            auto currentVol = cache_->getTimestep(centerTimestep);
            if (!currentVol) return nullptr;

            auto mean = computeMean(vols);
            auto stddev = computeStdDev(vols);

            auto out = makeResultLike(*currentVol);
            const size_t count = out->data.size();

            for (size_t i = 0; i < count; ++i) {
                const float sd = stddev->data[i];
                if (sd > 1.0e-8f) {
                    out->data[i] = (currentVol->data[i] - mean->data[i]) / sd;
                } else {
                    out->data[i] = 0.0f;
                }
            }

            // Map z-scores to [0,1]: clamp to [-3, 3] then normalize
            for (auto& v : out->data) {
                v = std::clamp(v, -3.0f, 3.0f);
                v = (v + 3.0f) / 6.0f;
            }

            ++out->version;
            return out;
        }

        TimestepCache<Volume3D>* cache_;
    };

} // namespace vis
