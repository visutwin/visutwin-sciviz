// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// SENSEI-style in-situ coupling: a simulation pushes named channels each timestep through an
// InSituAdaptor into a double-buffered InSituDataStore; InSituSourceNode feeds them to the dataflow graph.
//
//   DefaultInSituAdaptor adaptor(store);
//   adaptor.beginTimestep(0.5, 10);
//   adaptor.publishVolume("temperature", tempVolume);
//   adaptor.endTimestep();
//

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../dataFlow.h"
#include "../types/vectorTypes.h"
#include "../types/vectorField3d.h"
#include "../volume.h"
#include "../types/sensorData.h"

namespace vis
{
    /// Raw mesh data from a simulation (not an engine Mesh); the bridge layer converts it.
    struct SimMesh
    {
        std::vector<Vec3f> positions;
        std::vector<Vec3f> normals;
        std::vector<uint32_t> indices;
        std::vector<Vec4f> colors;    ///< Optional per-vertex RGBA.
        uint64_t version = 0;

        [[nodiscard]] bool empty() const { return positions.empty(); }
        [[nodiscard]] size_t vertexCount() const { return positions.size(); }
        [[nodiscard]] size_t indexCount() const { return indices.size(); }
        [[nodiscard]] bool hasNormals() const { return normals.size() == positions.size(); }
        [[nodiscard]] bool hasColors() const { return colors.size() == positions.size(); }
    };

    struct Annotation
    {
        std::string id;
        std::string text;
        float severity = 0.0f;
        double timestamp = 0.0;
    };

    struct AnnotationSet
    {
        std::vector<Annotation> annotations;
        uint64_t version = 0;
    };

    enum class InSituChannelType : uint8_t
    {
        Volume,
        VectorField,
        Sensors,     ///< SensorDataSet.
        Mesh         ///< SimMesh.
    };

    /// Simulation-facing interface: bracket a coherent snapshot with begin/endTimestep and
    /// publish named channels in between. The visualization reads from InSituDataStore instead.
    class InSituAdaptor
    {
    public:
        virtual ~InSituAdaptor() = default;

        /// Must be paired with endTimestep(); time in seconds.
        virtual void beginTimestep(double time, int step) = 0;

        virtual void publishVolume(const std::string& name,
                                    std::shared_ptr<Volume3D> volume) = 0;

        virtual void publishField(const std::string& name,
                                   std::shared_ptr<VectorField3D> field) = 0;

        virtual void publishSensors(const std::string& name,
                                     std::shared_ptr<SensorDataSet> sensors) = 0;

        virtual void publishMesh(const std::string& name,
                                  std::shared_ptr<SimMesh> mesh) = 0;

        /// Makes everything published since beginTimestep() visible to the visualization.
        virtual void endTimestep() = 0;
    };

    /// Double-buffered store: the simulation writes a staging snapshot that endTimestep() copies
    /// to the live one the render thread reads. Both sides take only brief mutex locks.
    class InSituDataStore
    {
    public:
        struct TimestepInfo
        {
            double time = 0.0;
            int step = -1;
            bool inProgress = false;  ///< Between begin/endTimestep.
            uint32_t steeringRevision = 0;   ///< As Snapshot::steeringRevision.
        };

        struct Snapshot
        {
            double time = 0.0;
            int step = -1;
            /// The last steering change this timestep was computed with (see TransportAdaptor);
            /// 0: none. Counts from 0 again when the simulation restarts.
            uint32_t steeringRevision = 0;

            std::unordered_map<std::string, std::shared_ptr<Volume3D>> volumes;
            std::unordered_map<std::string, std::shared_ptr<VectorField3D>> fields;
            std::unordered_map<std::string, std::shared_ptr<SensorDataSet>> sensors;
            std::unordered_map<std::string, std::shared_ptr<SimMesh>> meshes;
            std::unordered_map<std::string, std::shared_ptr<AnnotationSet>> annotations;

            void clear()
            {
                volumes.clear();
                fields.clear();
                sensors.clear();
                meshes.clear();
                annotations.clear();
                time = 0.0;
                step = -1;
                steeringRevision = 0;
            }
        };

        // Simulation thread: write to staging

        void beginTimestep(double time, int step, uint32_t steeringRevision = 0)
        {
            std::lock_guard lock(stagingMutex_);
            staging_.clear();
            staging_.time = time;
            staging_.step = step;
            staging_.steeringRevision = steeringRevision;
            inProgress_.store(true, std::memory_order_release);
        }

        void publishVolume(const std::string& name, std::shared_ptr<Volume3D> volume)
        {
            std::lock_guard lock(stagingMutex_);
            staging_.volumes[name] = std::move(volume);
        }

        void publishField(const std::string& name, std::shared_ptr<VectorField3D> field)
        {
            std::lock_guard lock(stagingMutex_);
            staging_.fields[name] = std::move(field);
        }

        void publishSensors(const std::string& name, std::shared_ptr<SensorDataSet> sensors)
        {
            std::lock_guard lock(stagingMutex_);
            staging_.sensors[name] = std::move(sensors);
        }

        void publishMesh(const std::string& name, std::shared_ptr<SimMesh> mesh)
        {
            std::lock_guard lock(stagingMutex_);
            staging_.meshes[name] = std::move(mesh);
        }

        void publishAnnotations(const std::string& name, std::shared_ptr<AnnotationSet> annotations)
        {
            std::lock_guard lock(stagingMutex_);
            staging_.annotations[name] = std::move(annotations);
        }

        /// Copies staging to live. Staging is kept until the next beginTimestep() clears it.
        void endTimestep()
        {
            std::lock_guard stageLock(stagingMutex_);
            {
                std::lock_guard liveLock(liveMutex_);
                live_ = staging_;
            }
            inProgress_.store(false, std::memory_order_release);
            ++timestepCount_;
        }

        // Render thread: read the live snapshot

        /// Getters read the live snapshot; nullptr when the name is absent.
        [[nodiscard]] std::shared_ptr<Volume3D> getVolume(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.volumes.find(name);
            return (it != live_.volumes.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<VectorField3D> getField(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.fields.find(name);
            return (it != live_.fields.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<SensorDataSet> getSensors(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.sensors.find(name);
            return (it != live_.sensors.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<SimMesh> getMesh(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.meshes.find(name);
            return (it != live_.meshes.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<AnnotationSet> getAnnotations(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.annotations.find(name);
            return (it != live_.annotations.end()) ? it->second : nullptr;
        }

        [[nodiscard]] Snapshot getLiveSnapshot() const
        {
            std::lock_guard lock(liveMutex_);
            return live_;
        }

        [[nodiscard]] TimestepInfo timestepInfo() const
        {
            std::lock_guard lock(liveMutex_);
            return {
                live_.time,
                live_.step,
                inProgress_.load(std::memory_order_acquire),
                live_.steeringRevision
            };
        }

        [[nodiscard]] double liveTime() const
        {
            std::lock_guard lock(liveMutex_);
            return live_.time;
        }

        [[nodiscard]] int liveStep() const
        {
            std::lock_guard lock(liveMutex_);
            return live_.step;
        }

        /// Of the live snapshot. To pair it with the data, take both from one getLiveSnapshot().
        [[nodiscard]] uint32_t liveSteeringRevision() const
        {
            std::lock_guard lock(liveMutex_);
            return live_.steeringRevision;
        }

        [[nodiscard]] uint64_t timestepCount() const
        {
            return timestepCount_.load(std::memory_order_acquire);
        }

        [[nodiscard]] bool isInProgress() const
        {
            return inProgress_.load(std::memory_order_acquire);
        }

        /// Channel names in the live snapshot.
        [[nodiscard]] std::vector<std::string> volumeChannels() const
        {
            std::lock_guard lock(liveMutex_);
            return keys(live_.volumes);
        }

        [[nodiscard]] std::vector<std::string> fieldChannels() const
        {
            std::lock_guard lock(liveMutex_);
            return keys(live_.fields);
        }

        [[nodiscard]] std::vector<std::string> sensorChannels() const
        {
            std::lock_guard lock(liveMutex_);
            return keys(live_.sensors);
        }

        [[nodiscard]] std::vector<std::string> meshChannels() const
        {
            std::lock_guard lock(liveMutex_);
            return keys(live_.meshes);
        }

    private:
        template <typename Map>
        static std::vector<std::string> keys(const Map& map)
        {
            std::vector<std::string> result;
            result.reserve(map.size());
            for (const auto& [key, _] : map) {
                result.push_back(key);
            }
            return result;
        }

        Snapshot staging_;
        Snapshot live_;
        mutable std::mutex stagingMutex_;
        mutable std::mutex liveMutex_;
        std::atomic<bool> inProgress_{false};
        std::atomic<uint64_t> timestepCount_{0};
    };

    /// InSituAdaptor backed by an InSituDataStore. Simulations needing custom preprocessing can
    /// implement InSituAdaptor themselves and call the store directly.
    class DefaultInSituAdaptor final : public InSituAdaptor
    {
    public:
        explicit DefaultInSituAdaptor(std::shared_ptr<InSituDataStore> store)
            : store_(std::move(store))
        {
        }

        void beginTimestep(double time, int step) override
        {
            store_->beginTimestep(time, step);
        }

        void publishVolume(const std::string& name,
                            std::shared_ptr<Volume3D> volume) override
        {
            store_->publishVolume(name, std::move(volume));
        }

        void publishField(const std::string& name,
                           std::shared_ptr<VectorField3D> field) override
        {
            store_->publishField(name, std::move(field));
        }

        void publishSensors(const std::string& name,
                             std::shared_ptr<SensorDataSet> sensors) override
        {
            store_->publishSensors(name, std::move(sensors));
        }

        void publishMesh(const std::string& name,
                          std::shared_ptr<SimMesh> mesh) override
        {
            store_->publishMesh(name, std::move(mesh));
        }

        void endTimestep() override
        {
            store_->endTimestep();
        }

        /// For connecting InSituSourceNodes.
        [[nodiscard]] std::shared_ptr<InSituDataStore> store() const
        {
            return store_;
        }

    private:
        std::shared_ptr<InSituDataStore> store_;
    };

    /// Dataflow source node reading one named channel (Volume3D, VectorField3D, SensorDataSet or
    /// SimMesh, by InSituChannelType) from an InSituDataStore.
    class InSituSourceNode final : public DataflowNode
    {
    public:
        InSituSourceNode(std::shared_ptr<InSituDataStore> store,
                         std::string channelName,
                         InSituChannelType channelType)
            : store_(std::move(store))
            , channelName_(std::move(channelName))
            , channelType_(channelType)
        {
            switch (channelType_) {
                case InSituChannelType::Volume:
                    outPort_ = {"volume", type_id<Volume3D>()};
                    break;
                case InSituChannelType::VectorField:
                    outPort_ = {"field", type_id<VectorField3D>()};
                    break;
                case InSituChannelType::Sensors:
                    outPort_ = {"sensors", type_id<SensorDataSet>()};
                    break;
                case InSituChannelType::Mesh:
                    outPort_ = {"mesh", type_id<SimMesh>()};
                    break;
            }
        }

        std::span<const PortDesc> inputPorts() const override
        {
            return {};  // source node
        }

        std::span<const PortDesc> outputPorts() const override
        {
            return {&outPort_, 1};
        }

        AnyData evaluate(uint32_t outIdx, [[maybe_unused]] EvalContext& ctx) override
        {
            if (outIdx != 0 || !store_) {
                return {};
            }

            switch (channelType_) {
                case InSituChannelType::Volume: {
                    auto vol = store_->getVolume(channelName_);
                    return vol ? AnyData::make(std::move(vol)) : AnyData{};
                }
                case InSituChannelType::VectorField: {
                    auto field = store_->getField(channelName_);
                    return field ? AnyData::make(std::move(field)) : AnyData{};
                }
                case InSituChannelType::Sensors: {
                    auto sensors = store_->getSensors(channelName_);
                    return sensors ? AnyData::make(std::move(sensors)) : AnyData{};
                }
                case InSituChannelType::Mesh: {
                    auto mesh = store_->getMesh(channelName_);
                    return mesh ? AnyData::make(std::move(mesh)) : AnyData{};
                }
            }
            return {};
        }

        [[nodiscard]] const std::string& channelName() const { return channelName_; }
        [[nodiscard]] InSituChannelType channelType() const { return channelType_; }
        [[nodiscard]] std::shared_ptr<InSituDataStore> store() const { return store_; }

    private:
        std::shared_ptr<InSituDataStore> store_;
        std::string channelName_;
        InSituChannelType channelType_;
        PortDesc outPort_{};
    };

}  // namespace vis
