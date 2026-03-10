//
// Bridge utilities for connecting in-situ data to the visualization pipeline.
//
// Provides:
//   - InSituChannelInfo: introspection of available data channels
//   - InSituTimestepInfo: summary of current simulation state
//   - Convenience factories for creating InSituSourceNodes from a store
//   - Value range computation for auto-scaling transfer functions
//
// Usage:
//   auto info = queryInSituChannels(store);
//   for (const auto& ch : info.channels) {
//       std::cout << ch.name << " (" << channelTypeName(ch.type) << ")\n";
//   }
//
//   auto nodes = createSourceNodes(store);
//   // nodes["temperature"] → InSituSourceNode for volume channel
//

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "inSituAdaptor.h"

namespace vis
{
    // ── Channel descriptor ──────────────────────────────────────────

    /// Description of a single data channel in the store.
    struct InSituChannelDesc
    {
        std::string name;
        InSituChannelType type = InSituChannelType::Volume;
    };

    /// Summary of all available channels in the data store.
    struct InSituChannelInfo
    {
        std::vector<InSituChannelDesc> channels;
        int volumeCount = 0;
        int fieldCount = 0;
        int sensorCount = 0;
        int meshCount = 0;

        [[nodiscard]] int totalCount() const
        {
            return volumeCount + fieldCount + sensorCount + meshCount;
        }

        [[nodiscard]] bool hasChannel(const std::string& name) const
        {
            for (const auto& ch : channels) {
                if (ch.name == name) return true;
            }
            return false;
        }

        [[nodiscard]] const InSituChannelDesc* find(const std::string& name) const
        {
            for (const auto& ch : channels) {
                if (ch.name == name) return &ch;
            }
            return nullptr;
        }
    };

    /// Snapshot of the current simulation timestep state.
    struct InSituTimestepSummary
    {
        double time = 0.0;
        int step = -1;
        bool inProgress = false;
        uint64_t completedTimesteps = 0;
        InSituChannelInfo channels;
    };

    // ── Utility functions ───────────────────────────────────────────

    /// Get a human-readable name for a channel type.
    [[nodiscard]] inline const char* channelTypeName(InSituChannelType type)
    {
        switch (type) {
            case InSituChannelType::Volume:      return "Volume";
            case InSituChannelType::VectorField: return "VectorField";
            case InSituChannelType::Sensors:     return "Sensors";
            case InSituChannelType::Mesh:        return "Mesh";
        }
        return "Unknown";
    }

    /// Query all available channels from the live snapshot.
    [[nodiscard]] inline InSituChannelInfo queryInSituChannels(
        const InSituDataStore& store)
    {
        InSituChannelInfo info;

        auto addChannels = [&](const std::vector<std::string>& names,
                               InSituChannelType type, int& count) {
            count = static_cast<int>(names.size());
            for (const auto& name : names) {
                info.channels.push_back({name, type});
            }
        };

        addChannels(store.volumeChannels(), InSituChannelType::Volume, info.volumeCount);
        addChannels(store.fieldChannels(), InSituChannelType::VectorField, info.fieldCount);
        addChannels(store.sensorChannels(), InSituChannelType::Sensors, info.sensorCount);
        addChannels(store.meshChannels(), InSituChannelType::Mesh, info.meshCount);

        return info;
    }

    /// Get a summary of the current simulation state including channels.
    [[nodiscard]] inline InSituTimestepSummary queryInSituState(
        const InSituDataStore& store)
    {
        InSituTimestepSummary summary;
        auto tsInfo = store.timestepInfo();
        summary.time = tsInfo.time;
        summary.step = tsInfo.step;
        summary.inProgress = tsInfo.inProgress;
        summary.completedTimesteps = store.timestepCount();
        summary.channels = queryInSituChannels(store);
        return summary;
    }

    // ── Source node factories ────────────────────────────────────────

    /// Create an InSituSourceNode for every channel in the live snapshot.
    /// Returns a map from channel name to source node.
    [[nodiscard]] inline std::unordered_map<std::string, std::shared_ptr<InSituSourceNode>>
    createSourceNodes(const std::shared_ptr<InSituDataStore>& store)
    {
        std::unordered_map<std::string, std::shared_ptr<InSituSourceNode>> nodes;
        auto info = queryInSituChannels(*store);

        for (const auto& ch : info.channels) {
            nodes[ch.name] = std::make_shared<InSituSourceNode>(store, ch.name, ch.type);
        }
        return nodes;
    }

    /// Create source nodes for specific channel names.
    /// Skips channels that don't exist in the store.
    [[nodiscard]] inline std::unordered_map<std::string, std::shared_ptr<InSituSourceNode>>
    createSourceNodes(const std::shared_ptr<InSituDataStore>& store,
                      const std::vector<std::pair<std::string, InSituChannelType>>& requests)
    {
        std::unordered_map<std::string, std::shared_ptr<InSituSourceNode>> nodes;
        for (const auto& [name, type] : requests) {
            nodes[name] = std::make_shared<InSituSourceNode>(store, name, type);
        }
        return nodes;
    }

    // ── Value range helpers ─────────────────────────────────────────

    /// Compute the min/max scalar range of a volume in the store.
    /// Returns {0, 1} if the channel doesn't exist or is empty.
    [[nodiscard]] inline std::pair<float, float> volumeRange(
        const InSituDataStore& store,
        const std::string& channelName)
    {
        auto vol = store.getVolume(channelName);
        if (!vol || !vol->valid() || vol->data.empty()) {
            return {0.0f, 1.0f};
        }

        float mn = std::numeric_limits<float>::max();
        float mx = std::numeric_limits<float>::lowest();
        for (float v : vol->data) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        return {mn, mx};
    }

    /// Compute the min/max velocity magnitude range of a vector field.
    [[nodiscard]] inline std::pair<float, float> fieldMagnitudeRange(
        const InSituDataStore& store,
        const std::string& channelName)
    {
        auto field = store.getField(channelName);
        if (!field || !field->valid() || field->values.empty()) {
            return {0.0f, 1.0f};
        }

        float mn = std::numeric_limits<float>::max();
        float mx = std::numeric_limits<float>::lowest();
        for (const auto& v : field->values) {
            float mag = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
            if (mag < mn) mn = mag;
            if (mag > mx) mx = mag;
        }
        return {mn, mx};
    }

    /// Compute the vertex count and triangle count of a mesh in the store.
    struct MeshStats
    {
        size_t vertexCount = 0;
        size_t triangleCount = 0;
        bool hasNormals = false;
        bool hasColors = false;
    };

    [[nodiscard]] inline MeshStats meshStats(
        const InSituDataStore& store,
        const std::string& channelName)
    {
        auto mesh = store.getMesh(channelName);
        if (!mesh || mesh->empty()) {
            return {};
        }
        return {
            mesh->vertexCount(),
            mesh->indexCount() / 3,
            mesh->hasNormals(),
            mesh->hasColors()
        };
    }

}  // namespace vis
