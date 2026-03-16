//
// SENSEI-inspired in-situ data adaptor interface for digital twin coupling.
//
// Provides a thin API that simulation codes call to push data each timestep,
// decoupling the simulation from the visualization pipeline.  The simulation
// side only fills lightweight data structures; the visualization side consumes
// them through DataflowNode evaluation.
//
// Architecture (SENSEI three-component model):
//   Data Adaptor   — simulation pushes data via InSituAdaptor::publish*()
//   Data Store     — thread-safe double-buffered InSituDataStore
//   Source Node    — InSituSourceNode reads from store, feeds dataflow graph
//
// Thread safety:
//   - Simulation thread writes to staging buffer (brief mutex lock per publish)
//   - endTimestep() swaps staging → live (brief swap-mutex lock)
//   - Render thread reads from live buffer (lock-free via shared_ptr)
//
// Usage (simulation side):
//   auto store = std::make_shared<InSituDataStore>();
//   DefaultInSituAdaptor adaptor(store);
//   adaptor.beginTimestep(0.5, 10);
//   adaptor.publishVolume("temperature", tempVolume);
//   adaptor.publishField("velocity", velField);
//   adaptor.endTimestep();
//
// Usage (visualization side):
//   auto tempNode = std::make_shared<InSituSourceNode>(store, "temperature",
//                       InSituChannelType::Volume);
//   EvalContext ctx{frame, time};
//   AnyData data = tempNode->evaluate(0, ctx);
//   auto vol = data.get<Volume3D>();  // ready for DataHandle<Volume3D>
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
#include "../nodes/sensorDataNode.h"

namespace vis
{
    // ── SimMesh: lightweight CPU mesh data from simulation ──────────

    /// CPU-side mesh data published by a simulation.
    /// This is NOT an engine Mesh — it holds raw vertex/index data for the
    /// bridge layer to convert into engine Mesh + MeshInstance.
    struct SimMesh
    {
        std::vector<Vec3f> positions;
        std::vector<Vec3f> normals;
        std::vector<uint32_t> indices;
        std::vector<Vec4f> colors;    ///< Optional per-vertex RGBA color.
        uint64_t version = 0;

        [[nodiscard]] bool empty() const { return positions.empty(); }
        [[nodiscard]] size_t vertexCount() const { return positions.size(); }
        [[nodiscard]] size_t indexCount() const { return indices.size(); }
        [[nodiscard]] bool hasNormals() const { return normals.size() == positions.size(); }
        [[nodiscard]] bool hasColors() const { return colors.size() == positions.size(); }
    };

    // ── Annotation: text data from simulation ──────────────────────

    /// A single text annotation (explanation, recommendation, etc.).
    struct Annotation
    {
        std::string id;
        std::string text;
        float severity = 0.0f;
        double timestamp = 0.0;
    };

    /// Named set of text annotations published by a simulation.
    struct AnnotationSet
    {
        std::vector<Annotation> annotations;
        uint64_t version = 0;
    };

    // ── Channel type enum ──────────────────────────────────────────

    /// Types of data channels an in-situ adaptor can publish.
    enum class InSituChannelType : uint8_t
    {
        Volume,      ///< Volume3D (scalar volume).
        VectorField, ///< VectorField3D (3D vector field).
        Sensors,     ///< SensorDataSet (time-series sensor readings).
        Mesh         ///< SimMesh (CPU-side triangle mesh).
    };

    // ── Abstract adaptor interface ──────────────────────────────────

    /// Simulation-facing abstract interface.
    ///
    /// Simulation codes call beginTimestep/endTimestep to bracket a coherent
    /// snapshot, and publish*() to push named data channels.  The visualization
    /// side never calls these methods directly — it reads from InSituDataStore.
    class InSituAdaptor
    {
    public:
        virtual ~InSituAdaptor() = default;

        /// Begin a new timestep.  Must be paired with endTimestep().
        /// @param time  Simulation time in seconds.
        /// @param step  Integer timestep number.
        virtual void beginTimestep(double time, int step) = 0;

        /// Publish a scalar volume for this timestep.
        virtual void publishVolume(const std::string& name,
                                    std::shared_ptr<Volume3D> volume) = 0;

        /// Publish a 3D vector field for this timestep.
        virtual void publishField(const std::string& name,
                                   std::shared_ptr<VectorField3D> field) = 0;

        /// Publish a sensor data set for this timestep.
        virtual void publishSensors(const std::string& name,
                                     std::shared_ptr<SensorDataSet> sensors) = 0;

        /// Publish a CPU-side mesh for this timestep.
        virtual void publishMesh(const std::string& name,
                                  std::shared_ptr<SimMesh> mesh) = 0;

        /// End the current timestep and make all published data available
        /// to the visualization thread.
        virtual void endTimestep() = 0;
    };

    // ── Data store (double-buffered, thread-safe) ───────────────────

    /// Thread-safe double-buffered data store for in-situ coupling.
    ///
    /// The simulation thread writes to the staging snapshot, then
    /// endTimestep() atomically swaps it into the live snapshot that
    /// the render thread reads.
    ///
    /// Reading from live_ is lock-free: the render thread copies a
    /// shared_ptr (which is atomic for reference count updates) and
    /// works with it for the entire frame.
    class InSituDataStore
    {
    public:
        // ── Timestep metadata ──────────────────────────────────────

        struct TimestepInfo
        {
            double time = 0.0;
            int step = -1;
            bool inProgress = false;  ///< True between begin/endTimestep.
        };

        // ── Snapshot: all data for one timestep ────────────────────

        struct Snapshot
        {
            double time = 0.0;
            int step = -1;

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
            }
        };

        // ── Simulation thread: write to staging ────────────────────

        void beginTimestep(double time, int step)
        {
            std::lock_guard lock(stagingMutex_);
            staging_.clear();
            staging_.time = time;
            staging_.step = step;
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

        /// Swap staging → live.  After this call, the render thread sees the
        /// new data.  The staging buffer is NOT cleared — it persists until
        /// the next beginTimestep() clears it.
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

        // ── Render thread: read from live ──────────────────────────

        /// Get a named volume from the live snapshot.  Returns nullptr if not found.
        [[nodiscard]] std::shared_ptr<Volume3D> getVolume(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.volumes.find(name);
            return (it != live_.volumes.end()) ? it->second : nullptr;
        }

        /// Get a named vector field from the live snapshot.
        [[nodiscard]] std::shared_ptr<VectorField3D> getField(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.fields.find(name);
            return (it != live_.fields.end()) ? it->second : nullptr;
        }

        /// Get a named sensor data set from the live snapshot.
        [[nodiscard]] std::shared_ptr<SensorDataSet> getSensors(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.sensors.find(name);
            return (it != live_.sensors.end()) ? it->second : nullptr;
        }

        /// Get a named mesh from the live snapshot.
        [[nodiscard]] std::shared_ptr<SimMesh> getMesh(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.meshes.find(name);
            return (it != live_.meshes.end()) ? it->second : nullptr;
        }

        /// Get a named annotation set from the live snapshot.
        [[nodiscard]] std::shared_ptr<AnnotationSet> getAnnotations(const std::string& name) const
        {
            std::lock_guard lock(liveMutex_);
            auto it = live_.annotations.find(name);
            return (it != live_.annotations.end()) ? it->second : nullptr;
        }

        /// Get a copy of the full live snapshot.
        [[nodiscard]] Snapshot getLiveSnapshot() const
        {
            std::lock_guard lock(liveMutex_);
            return live_;
        }

        // ── Metadata ──────────────────────────────────────────────

        [[nodiscard]] TimestepInfo timestepInfo() const
        {
            std::lock_guard lock(liveMutex_);
            return {
                live_.time,
                live_.step,
                inProgress_.load(std::memory_order_acquire)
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

        [[nodiscard]] uint64_t timestepCount() const
        {
            return timestepCount_.load(std::memory_order_acquire);
        }

        [[nodiscard]] bool isInProgress() const
        {
            return inProgress_.load(std::memory_order_acquire);
        }

        // ── Channel queries ───────────────────────────────────────

        /// List all volume channel names in the live snapshot.
        [[nodiscard]] std::vector<std::string> volumeChannels() const
        {
            std::lock_guard lock(liveMutex_);
            return keys(live_.volumes);
        }

        /// List all vector field channel names.
        [[nodiscard]] std::vector<std::string> fieldChannels() const
        {
            std::lock_guard lock(liveMutex_);
            return keys(live_.fields);
        }

        /// List all sensor channel names.
        [[nodiscard]] std::vector<std::string> sensorChannels() const
        {
            std::lock_guard lock(liveMutex_);
            return keys(live_.sensors);
        }

        /// List all mesh channel names.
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

    // ── Default adaptor implementation ──────────────────────────────

    /// Default InSituAdaptor backed by an InSituDataStore.
    ///
    /// Simulation codes can either:
    ///   (a) Use DefaultInSituAdaptor directly (simplest path), or
    ///   (b) Implement InSituAdaptor themselves and call InSituDataStore
    ///       methods manually (for custom pre-processing).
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

        /// Access the underlying data store (for connecting InSituSourceNodes).
        [[nodiscard]] std::shared_ptr<InSituDataStore> store() const
        {
            return store_;
        }

    private:
        std::shared_ptr<InSituDataStore> store_;
    };

    // ── InSituSourceNode: DataflowNode reading from data store ──────

    /// DataflowNode that reads a named channel from an InSituDataStore.
    ///
    /// Each instance is configured with a channel name and type:
    ///   - Volume    → output port is Volume3D
    ///   - VectorField → output port is VectorField3D
    ///   - Sensors   → output port is SensorDataSet
    ///   - Mesh      → output port is SimMesh
    ///
    /// Usage:
    ///   auto tempNode = std::make_shared<InSituSourceNode>(
    ///       store, "temperature", InSituChannelType::Volume);
    ///   EvalContext ctx{0, 0.5};
    ///   AnyData data = tempNode->evaluate(0, ctx);
    ///   auto volume = data.get<Volume3D>();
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
            // Set up output port description based on channel type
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
            return {};  // No inputs — this is a source node.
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

        // ── Accessors ────────────────────────────────────────────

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
