// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Lock-free co-processing store for same-process in-situ coupling: the simulation thread
// stages a timestep and publishes it to the render thread under a frame pacing policy.
//
//   store.beginTimestep(0.5, 10);
//   store.publishVolume("temperature", vol);
//   store.endTimestep();                  // sim thread
//   auto frame = store.acquireFrame();    // render thread
//

#pragma once

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "inSituAdaptor.h"

namespace vis
{
    /// How frames are handed from the simulation thread to the visualization thread.
    enum class FramePacingPolicy : uint8_t
    {
        LatestOnly,  ///< Viz reads the newest snapshot; older ones are dropped.
        Buffered,    ///< Ring buffer of N snapshots, consumed in order.
        Throttled    ///< Sim blocks at endTimestep() until viz calls releaseFrame().
    };

    struct CoProcessingStats
    {
        uint64_t publishedFrames = 0;
        uint64_t consumedFrames = 0;
        uint64_t droppedFrames = 0;     ///< Frames overwritten before viz read them.
        double lastPublishTime = 0.0;   ///< Simulation time.
        double lastConsumeTime = 0.0;   ///< Simulation time.
    };

    namespace detail
    {
        /// Lock-free SPSC ring buffer: producer is the sim thread, consumer the render thread.
        template <typename T>
        class SpscRingBuffer
        {
        public:
            explicit SpscRingBuffer(size_t capacity = 4)
                : capacity_(capacity)
                , slots_(capacity)
            {
                assert(capacity >= 2);
            }

            /// Returns false if the buffer is full.
            bool push(T item)
            {
                const size_t w = writeIdx_.load(std::memory_order_relaxed);
                const size_t nextW = (w + 1) % capacity_;
                if (nextW == readIdx_.load(std::memory_order_acquire)) {
                    return false;  // full
                }
                slots_[w] = std::move(item);
                writeIdx_.store(nextW, std::memory_order_release);
                return true;
            }

            /// Returns an empty T if the buffer is empty.
            T pop()
            {
                const size_t r = readIdx_.load(std::memory_order_relaxed);
                if (r == writeIdx_.load(std::memory_order_acquire)) {
                    return T{};  // empty
                }
                T item = std::move(slots_[r]);
                readIdx_.store((r + 1) % capacity_, std::memory_order_release);
                return item;
            }

            /// Approximate.
            [[nodiscard]] bool empty() const
            {
                return readIdx_.load(std::memory_order_acquire)
                    == writeIdx_.load(std::memory_order_acquire);
            }

            /// Approximate.
            [[nodiscard]] size_t size() const
            {
                const size_t w = writeIdx_.load(std::memory_order_acquire);
                const size_t r = readIdx_.load(std::memory_order_acquire);
                return (w >= r) ? (w - r) : (capacity_ - r + w);
            }

            /// NOT thread-safe; call only when idle.
            void reset(size_t newCapacity)
            {
                capacity_ = newCapacity;
                slots_.clear();
                slots_.resize(newCapacity);
                writeIdx_.store(0, std::memory_order_relaxed);
                readIdx_.store(0, std::memory_order_relaxed);
            }

        private:
            size_t capacity_;
            std::vector<T> slots_;
            std::atomic<size_t> writeIdx_{0};
            std::atomic<size_t> readIdx_{0};
        };

        /// Spinlock-guarded shared_ptr, because Apple libc++ lacks std::atomic<std::shared_ptr<T>>.
        /// The critical section is one shared_ptr copy/move, so contention is negligible.
        template <typename T>
        class AtomicSharedPtr
        {
        public:
            AtomicSharedPtr() = default;
            explicit AtomicSharedPtr(std::shared_ptr<T> ptr) : ptr_(std::move(ptr)) {}

            [[nodiscard]] std::shared_ptr<T> load(
                [[maybe_unused]] std::memory_order order = std::memory_order_seq_cst) const
            {
                lock();
                auto copy = ptr_;
                unlock();
                return copy;
            }

            void store(std::shared_ptr<T> desired,
                       [[maybe_unused]] std::memory_order order = std::memory_order_seq_cst)
            {
                lock();
                ptr_.swap(desired);
                unlock();
                // The old value dies with `desired`, outside the spinlock.
            }

            std::shared_ptr<T> exchange(std::shared_ptr<T> desired,
                                        [[maybe_unused]] std::memory_order order = std::memory_order_seq_cst)
            {
                lock();
                auto old = std::move(ptr_);
                ptr_ = std::move(desired);
                unlock();
                return old;
            }

        private:
            void lock() const
            {
                while (flag_.test_and_set(std::memory_order_acquire)) {
                }
            }

            void unlock() const
            {
                flag_.clear(std::memory_order_release);
            }

            mutable std::atomic_flag flag_ = ATOMIC_FLAG_INIT;
            std::shared_ptr<T> ptr_{};
        };

    }  // namespace detail

    /// Lock-free co-processing store for same-process in-situ coupling.
    /// `staging_` is touched only by the simulation thread, so it needs no synchronization.
    /// Snapshots are InSituDataStore::Snapshot, so inSituBridge.h utilities still apply.
    class CoProcessingStore
    {
    public:
        using Snapshot = InSituDataStore::Snapshot;

        explicit CoProcessingStore(FramePacingPolicy policy = FramePacingPolicy::LatestOnly)
            : policy_(policy)
            , ring_(4)
        {
        }

        /// Call before first use or when both threads are idle.
        void setPolicy(FramePacingPolicy policy)
        {
            policy_ = policy;
        }

        /// Depth for the Buffered policy. Call before first use or when both threads are idle.
        void setBufferDepth(int depth)
        {
            assert(depth >= 2);
            ring_.reset(static_cast<size_t>(depth));
        }

        [[nodiscard]] FramePacingPolicy policy() const { return policy_; }

        /// Simulation thread only.
        void beginTimestep(double time, int step)
        {
            staging_.clear();
            staging_.time = time;
            staging_.step = step;
            inProgress_.store(true, std::memory_order_release);
        }

        void publishVolume(const std::string& name, std::shared_ptr<Volume3D> volume)
        {
            staging_.volumes[name] = std::move(volume);
            bumpChannelVersion(name);
        }

        void publishField(const std::string& name, std::shared_ptr<VectorField3D> field)
        {
            staging_.fields[name] = std::move(field);
            bumpChannelVersion(name);
        }

        void publishSensors(const std::string& name, std::shared_ptr<SensorDataSet> sensors)
        {
            staging_.sensors[name] = std::move(sensors);
            bumpChannelVersion(name);
        }

        void publishMesh(const std::string& name, std::shared_ptr<SimMesh> mesh)
        {
            staging_.meshes[name] = std::move(mesh);
            bumpChannelVersion(name);
        }

        /// Makes the staged timestep available to the render thread. Blocks under Throttled
        /// (until releaseFrame() or shutdown()); under Buffered a full ring drops the oldest frame.
        void endTimestep()
        {
            auto snap = std::make_shared<Snapshot>(std::move(staging_));
            staging_ = {};
            published_.store(snap, std::memory_order_release);

            switch (policy_) {
                case FramePacingPolicy::LatestOnly: {
                    auto old = latest_.exchange(snap, std::memory_order_acq_rel);
                    if (old) {
                        droppedFrames_.fetch_add(1, std::memory_order_relaxed);
                    }
                    break;
                }
                case FramePacingPolicy::Buffered: {
                    if (!ring_.push(snap)) {
                        std::shared_ptr<Snapshot> oldest;
                        {
                            // The ring has one consumer: take its place to drop the oldest.
                            std::lock_guard lock(popMutex_);
                            oldest = ring_.pop();
                        }
                        if (oldest) droppedFrames_.fetch_add(1, std::memory_order_relaxed);
                        ring_.push(snap);
                    }
                    break;
                }
                case FramePacingPolicy::Throttled: {
                    {
                        std::lock_guard lock(throttleMutex_);
                        frameConsumed_.store(false, std::memory_order_release);
                    }
                    latest_.store(snap, std::memory_order_release);
                    std::unique_lock lock(throttleMutex_);
                    throttleCv_.wait(lock, [this] {
                        return frameConsumed_.load(std::memory_order_acquire)
                            || shutdown_.load(std::memory_order_acquire);
                    });
                    break;
                }
            }

            lastPublishTime_.store(snap->time, std::memory_order_relaxed);
            publishedFrames_.fetch_add(1, std::memory_order_relaxed);
            inProgress_.store(false, std::memory_order_release);
        }

        /// Takes the next frame (newest, or oldest queued under Buffered), or nullptr.
        /// The returned pointer keeps the snapshot alive after the sim publishes a new one.
        [[nodiscard]] std::shared_ptr<const Snapshot> acquireFrame()
        {
            std::shared_ptr<Snapshot> snap;

            switch (policy_) {
                case FramePacingPolicy::LatestOnly:
                case FramePacingPolicy::Throttled:
                    snap = latest_.exchange(nullptr, std::memory_order_acq_rel);
                    break;
                case FramePacingPolicy::Buffered: {
                    std::lock_guard lock(popMutex_);
                    snap = ring_.pop();
                    break;
                }
            }

            if (snap) {
                lastConsumeTime_.store(snap->time, std::memory_order_relaxed);
                consumedFrames_.fetch_add(1, std::memory_order_relaxed);
            }
            return snap;
        }

        /// Unblocks the sim thread under Throttled; no-op otherwise.
        void releaseFrame()
        {
            if (policy_ == FramePacingPolicy::Throttled) {
                {
                    // Under the mutex, or the waiter can miss it between its check and its wait.
                    std::lock_guard lock(throttleMutex_);
                    frameConsumed_.store(true, std::memory_order_release);
                }
                throttleCv_.notify_one();
            }
        }

        /// Wakes a simulation blocked in endTimestep() under Throttled, and keeps later ones from
        /// blocking: call it before stopping the render thread. Any thread.
        void shutdown()
        {
            {
                std::lock_guard lock(throttleMutex_);
                shutdown_.store(true, std::memory_order_release);
            }
            throttleCv_.notify_all();
        }

        [[nodiscard]] bool isShutdown() const { return shutdown_.load(std::memory_order_acquire); }

        /// Incremented each time the channel is published; 0 if never published.
        [[nodiscard]] uint64_t channelVersion(const std::string& name) const
        {
            std::lock_guard lock(versionMutex_);
            auto it = channelVersions_.find(name);
            return (it != channelVersions_.end()) ? it->second : 0;
        }

        [[nodiscard]] bool channelChanged(const std::string& name,
                                           uint64_t sinceVersion) const
        {
            return channelVersion(name) > sinceVersion;
        }

        // These peek at the last published timestep under every policy, taken or not; render loops
        // should use acquireFrame().

        /// The last published timestep as a whole: its channels belong together.
        [[nodiscard]] Snapshot getLiveSnapshot() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return snap ? *snap : Snapshot{};
        }

        [[nodiscard]] std::shared_ptr<Volume3D> getVolume(const std::string& name) const
        {
            auto snap = published_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->volumes.find(name);
            return (it != snap->volumes.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<VectorField3D> getField(const std::string& name) const
        {
            auto snap = published_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->fields.find(name);
            return (it != snap->fields.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<SensorDataSet> getSensors(const std::string& name) const
        {
            auto snap = published_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->sensors.find(name);
            return (it != snap->sensors.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<SimMesh> getMesh(const std::string& name) const
        {
            auto snap = published_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->meshes.find(name);
            return (it != snap->meshes.end()) ? it->second : nullptr;
        }

        [[nodiscard]] InSituDataStore::TimestepInfo timestepInfo() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return {
                snap ? snap->time : 0.0,
                snap ? snap->step : -1,
                inProgress_.load(std::memory_order_acquire)
            };
        }

        [[nodiscard]] double liveTime() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return snap ? snap->time : 0.0;
        }

        [[nodiscard]] int liveStep() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return snap ? snap->step : -1;
        }

        [[nodiscard]] uint64_t timestepCount() const
        {
            return publishedFrames_.load(std::memory_order_acquire);
        }

        [[nodiscard]] bool isInProgress() const
        {
            return inProgress_.load(std::memory_order_acquire);
        }

        [[nodiscard]] std::vector<std::string> volumeChannels() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return snap ? keys(snap->volumes) : std::vector<std::string>{};
        }

        [[nodiscard]] std::vector<std::string> fieldChannels() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return snap ? keys(snap->fields) : std::vector<std::string>{};
        }

        [[nodiscard]] std::vector<std::string> sensorChannels() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return snap ? keys(snap->sensors) : std::vector<std::string>{};
        }

        [[nodiscard]] std::vector<std::string> meshChannels() const
        {
            auto snap = published_.load(std::memory_order_acquire);
            return snap ? keys(snap->meshes) : std::vector<std::string>{};
        }

        [[nodiscard]] CoProcessingStats stats() const
        {
            return {
                publishedFrames_.load(std::memory_order_acquire),
                consumedFrames_.load(std::memory_order_acquire),
                droppedFrames_.load(std::memory_order_acquire),
                lastPublishTime_.load(std::memory_order_acquire),
                lastConsumeTime_.load(std::memory_order_acquire)
            };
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

        void bumpChannelVersion(const std::string& name)
        {
            std::lock_guard lock(versionMutex_);
            ++channelVersions_[name];
        }

        FramePacingPolicy policy_;

        Snapshot staging_;

        detail::AtomicSharedPtr<Snapshot> latest_;      ///< The frame acquireFrame() takes next.
        detail::AtomicSharedPtr<Snapshot> published_;   ///< The last one published: what the getters read.

        detail::SpscRingBuffer<std::shared_ptr<Snapshot>> ring_;

        std::mutex throttleMutex_;
        std::condition_variable throttleCv_;
        std::atomic<bool> frameConsumed_{true};
        std::atomic<bool> shutdown_{false};

        std::mutex popMutex_;   ///< Serializes the ring's pops: the consumer's and an overflow's.

        std::unordered_map<std::string, uint64_t> channelVersions_;
        mutable std::mutex versionMutex_;

        std::atomic<uint64_t> publishedFrames_{0};
        std::atomic<uint64_t> consumedFrames_{0};
        std::atomic<uint64_t> droppedFrames_{0};
        std::atomic<double> lastPublishTime_{0.0};
        std::atomic<double> lastConsumeTime_{0.0};
        std::atomic<bool> inProgress_{false};
    };

    /// InSituAdaptor backed by a CoProcessingStore; drop-in for DefaultInSituAdaptor.
    class CoProcessingAdaptor final : public InSituAdaptor
    {
    public:
        explicit CoProcessingAdaptor(std::shared_ptr<CoProcessingStore> store)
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

        [[nodiscard]] std::shared_ptr<CoProcessingStore> store() const
        {
            return store_;
        }

    private:
        std::shared_ptr<CoProcessingStore> store_;
    };

    /// DataflowNode exposing one named channel of a CoProcessingStore.
    /// Peeks at the latest snapshot without consuming it.
    class CoProcessingSourceNode final : public DataflowNode
    {
    public:
        CoProcessingSourceNode(std::shared_ptr<CoProcessingStore> store,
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
            return {};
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
        [[nodiscard]] std::shared_ptr<CoProcessingStore> store() const { return store_; }

    private:
        std::shared_ptr<CoProcessingStore> store_;
        std::string channelName_;
        InSituChannelType channelType_;
        PortDesc outPort_{};
    };

}  // namespace vis
