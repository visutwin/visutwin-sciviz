// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Sensor data types (timestamped samples, interpolated time series, located sensors) and
// SensorDataSourceNode, a dataflow node that outputs a SensorDataSet.
//
// Usage:
//   SensorDescriptor sensor{.id = ..., .position = ...};
//   sensor.timeSeries.addSample(0.0, {20.5f, 0, 0, 0});
//   node->addSensor(std::move(sensor));
//   auto values = node->evaluate(0, ctx).get<SensorDataSet>()->sampleAll(0.5);
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "../dataFlow.h"
#include "../types/vectorTypes.h"

namespace vis
{
    struct SensorSample
    {
        double timestamp = 0.0;        ///< Seconds (absolute or relative to epoch).

        /// Scalar sensors use value[0]; vector sensors value[0..2]; value[3] is unused.
        Vec4f value{0.0f, 0.0f, 0.0f, 0.0f};
    };

    /// Time series with linear interpolation; samples are kept in chronological order.
    struct SensorTimeSeries
    {
        std::vector<SensorSample> samples;
        uint64_t version = 0;

        /// Inserts in sorted order.
        void addSample(const double timestamp, const Vec4f& value)
        {
            SensorSample s;
            s.timestamp = timestamp;
            s.value = value;

            if (samples.empty() || timestamp >= samples.back().timestamp) {
                samples.push_back(s);
            } else {
                auto it = std::lower_bound(
                    samples.begin(), samples.end(), timestamp,
                    [](const SensorSample& a, double t) { return a.timestamp < t; });
                samples.insert(it, s);
            }
            ++version;
        }

        void clear()
        {
            samples.clear();
            ++version;
        }

        /// Linear interpolation; clamps to the first/last sample outside the range.
        [[nodiscard]] Vec4f sampleAt(const double time) const
        {
            if (samples.empty()) {
                return {0.0f, 0.0f, 0.0f, 0.0f};
            }

            // Negated so NaN takes the first sample.
            if (!(time > samples.front().timestamp)) {
                return samples.front().value;
            }

            if (time >= samples.back().timestamp) {
                return samples.back().value;
            }

            auto it = std::upper_bound(
                samples.begin(), samples.end(), time,
                [](double t, const SensorSample& s) { return t < s.timestamp; });

            const auto& high = *it;
            const auto& low = *std::prev(it);

            const double span = high.timestamp - low.timestamp;
            const float frac = (span > 1.0e-12)
                ? static_cast<float>((time - low.timestamp) / span)
                : 0.0f;

            return {
                low.value[0] + (high.value[0] - low.value[0]) * frac,
                low.value[1] + (high.value[1] - low.value[1]) * frac,
                low.value[2] + (high.value[2] - low.value[2]) * frac,
                low.value[3] + (high.value[3] - low.value[3]) * frac
            };
        }

        [[nodiscard]] double startTime() const
        {
            return samples.empty() ? 0.0 : samples.front().timestamp;
        }

        [[nodiscard]] double endTime() const
        {
            return samples.empty() ? 0.0 : samples.back().timestamp;
        }

        [[nodiscard]] bool empty() const { return samples.empty(); }
        [[nodiscard]] size_t size() const { return samples.size(); }
    };

    enum class SensorType : uint8_t
    {
        Scalar,     ///< Uses value[0].
        Vector      ///< Uses value[0..2].
    };

    struct SensorDescriptor
    {
        std::string id;                       ///< Unique identifier (e.g., "T-01").
        std::string label;
        std::string unit;                     ///< Unit string (e.g., "C", "m/s", "hPa").
        SensorType type = SensorType::Scalar;
        Vec3f position{0.0f, 0.0f, 0.0f};    ///< Position in field-local coordinates.
        SensorTimeSeries timeSeries;
    };

    struct SensorDataSet
    {
        std::vector<SensorDescriptor> sensors;
        uint64_t version = 0;

        void addSensor(SensorDescriptor sensor)
        {
            sensors.push_back(std::move(sensor));
            ++version;
        }

        void clear()
        {
            sensors.clear();
            ++version;
        }

        /// One value per sensor, in sensors[] order.
        [[nodiscard]] std::vector<Vec4f> sampleAll(const double time) const
        {
            std::vector<Vec4f> result;
            result.reserve(sensors.size());
            for (const auto& sensor : sensors) {
                result.push_back(sensor.timeSeries.sampleAt(time));
            }
            return result;
        }

        [[nodiscard]] bool empty() const { return sensors.empty(); }
        [[nodiscard]] size_t size() const { return sensors.size(); }
    };

    /// Dataflow node that outputs the SensorDataSet populated via addSensor() / data().
    class SensorDataSourceNode final : public DataflowNode
    {
    public:
        std::span<const PortDesc> inputPorts() const override
        {
            return {};
        }

        std::span<const PortDesc> outputPorts() const override
        {
            return {out_, 1};
        }

        AnyData evaluate(uint32_t outIdx, [[maybe_unused]] EvalContext& ctx) override
        {
            if (outIdx != 0) {
                return {};
            }
            return AnyData::make(_data);
        }

        void addSensor(SensorDescriptor sensor)
        {
            _data->addSensor(std::move(sensor));
        }

        void clear()
        {
            _data->clear();
        }

        SensorDataSet& data() { return *_data; }
        const SensorDataSet& data() const { return *_data; }

    private:
        PortDesc out_[1]{{"sensors", type_id<SensorDataSet>()}};
        std::shared_ptr<SensorDataSet> _data = std::make_shared<SensorDataSet>();
    };

}  // namespace vis
