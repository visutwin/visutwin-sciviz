//
// Sensor data types and dataflow node for digital twin sensor overlays.
//
// Provides:
//   - SensorSample: a single timestamped reading (scalar or vector)
//   - SensorTimeSeries: ordered samples with linear interpolation
//   - SensorDescriptor: one sensor with location, metadata, and time series
//   - SensorDataSet: collection of sensors (the dataflow payload)
//   - SensorDataSourceNode: DataflowNode that outputs a SensorDataSet
//
// Usage:
//   auto node = std::make_shared<SensorDataSourceNode>();
//   SensorDescriptor sensor;
//   sensor.id = "T-01";
//   sensor.label = "Temperature Probe 1";
//   sensor.unit = "C";
//   sensor.type = SensorType::Scalar;
//   sensor.position = {1.0f, 2.0f, 0.0f};
//   sensor.timeSeries.addSample(0.0, {20.5f, 0, 0, 0});
//   sensor.timeSeries.addSample(1.0, {22.1f, 0, 0, 0});
//   node->addSensor(std::move(sensor));
//
//   EvalContext ctx{0, 0.5};
//   auto data = node->evaluate(0, ctx);
//   auto& set = *data.get<SensorDataSet>();
//   auto values = set.sampleAll(0.5);  // → {21.3, 0, 0, 0}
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
    /// A single sensor reading at a point in time.
    struct SensorSample
    {
        double timestamp = 0.0;        ///< Seconds (absolute or relative to epoch).

        /// Measurement value.
        /// For scalar sensors (temperature, pressure): value[0] holds the reading.
        /// For vector sensors (wind, current): value[0..2] = x,y,z components.
        /// value[3] is reserved (unused).
        Vec4f value{0.0f, 0.0f, 0.0f, 0.0f};
    };

    // ── SensorTimeSeries ─────────────────────────────────────────────

    /// Ordered time series for one sensor with linear interpolation.
    ///
    /// Samples must be added in chronological order (or sorted after bulk insertion).
    /// sampleAt() provides O(log n) lookup via binary search.
    struct SensorTimeSeries
    {
        std::vector<SensorSample> samples;
        uint64_t version = 0;

        /// Add a sample at the given timestamp.  Maintains sorted order.
        void addSample(const double timestamp, const Vec4f& value)
        {
            SensorSample s;
            s.timestamp = timestamp;
            s.value = value;

            // Insert in sorted position (most common case: append at end)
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

        /// Linear interpolation at the given time.
        /// Returns the first/last sample if time is outside the range.
        [[nodiscard]] Vec4f sampleAt(const double time) const
        {
            if (samples.empty()) {
                return {0.0f, 0.0f, 0.0f, 0.0f};
            }

            // Before first sample
            if (time <= samples.front().timestamp) {
                return samples.front().value;
            }

            // After last sample
            if (time >= samples.back().timestamp) {
                return samples.back().value;
            }

            // Binary search: find first sample with timestamp > time
            auto it = std::upper_bound(
                samples.begin(), samples.end(), time,
                [](double t, const SensorSample& s) { return t < s.timestamp; });

            // it points to the first sample after 'time'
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

    // ── SensorDescriptor ─────────────────────────────────────────────

    /// Type of quantity a sensor measures.
    enum class SensorType : uint8_t
    {
        Scalar,     ///< Temperature, pressure, humidity — uses value[0].
        Vector      ///< Wind speed, ocean current — uses value[0..2].
    };

    /// A single sensor with geographic location, metadata, and time series.
    struct SensorDescriptor
    {
        std::string id;                       ///< Unique identifier (e.g., "T-01").
        std::string label;                    ///< Human-readable name.
        std::string unit;                     ///< Unit string (e.g., "C", "m/s", "hPa").
        SensorType type = SensorType::Scalar;
        Vec3f position{0.0f, 0.0f, 0.0f};    ///< Position in field-local coordinates.
        SensorTimeSeries timeSeries;
    };

    // ── SensorDataSet ────────────────────────────────────────────────

    /// Collection of sensors — the primary data payload for sensor visualization.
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

        /// Snapshot: sample all sensors at the given time.
        /// Returns one Vec4f per sensor, in the same order as sensors[].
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

    // ── SensorDataSourceNode ─────────────────────────────────────────

    /// Dataflow node that outputs a SensorDataSet.
    ///
    /// The caller populates the dataset via addSensor() / data(), then
    /// evaluate() returns a shared_ptr to the dataset as AnyData.
    /// Follows the pattern of VectorFieldGenerator3DNode.
    class SensorDataSourceNode final : public DataflowNode
    {
    public:
        std::span<const PortDesc> inputPorts() const override
        {
            return {in_, 0};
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

        // ── Configuration ────────────────────────────────────────────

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
        PortDesc in_[0]{};
        PortDesc out_[1]{{"sensors", type_id<SensorDataSet>()}};
        std::shared_ptr<SensorDataSet> _data = std::make_shared<SensorDataSet>();
    };

}  // namespace vis
