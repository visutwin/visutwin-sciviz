// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// SensorDataSourceNode, a dataflow node that outputs a SensorDataSet (viz/types/sensorData.h).
//
// Usage:
//   node->addSensor(std::move(sensor));
//   auto values = node->evaluate(0, ctx).get<SensorDataSet>()->sampleAll(0.5);
//

#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <utility>

#include "../dataFlow.h"
#include "../types/sensorData.h"

namespace vis
{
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
