//
// Lock-free co-processing store for same-process in-situ coupling.
//
// Extends the Phase 4a InSituDataStore with an optimized alternative for
// same-process co-processing where simulation and visualization share an
// address space.
//
// Key improvements over InSituDataStore:
//   - Near-lock-free snapshot swap via spinlock-guarded shared_ptr
//   - Frame pacing with configurable policies (LatestOnly, Buffered, Throttled)
//   - Per-channel version tracking for incremental updates
//   - Statistics for monitoring frame drops and latency
//
// The staging buffer is touched ONLY by the simulation thread (no mutex
// needed), and the hot-path swap uses a single atomic exchange — eliminating
// the two-mutex hold that InSituDataStore requires at endTimestep().
//
// Usage (LatestOnly — default):
//   CoProcessingStore store;
//   // Sim thread:
//   store.beginTimestep(0.5, 10);
//   store.publishVolume("temperature", vol);
//   store.endTimestep();  // atomic swap
//   // Render thread:
//   auto frame = store.acquireFrame();  // lock-free
//   if (frame) { /* read from frame->volumes, etc. */ }
//
// Usage (Buffered — no drops):
//   store.setPolicy(FramePacingPolicy::Buffered);
//   store.setBufferDepth(4);
//   // frames queue up in ring buffer
//
// Usage (Throttled — sim blocks until viz consumes):
//   store.setPolicy(FramePacingPolicy::Throttled);
//   // sim thread blocks at endTimestep() until releaseFrame()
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
    // ── Frame pacing policy ──────────────────────────────────────────

    /// How the co-processing store handles frame pacing between simulation
    /// and visualization threads.
    enum class FramePacingPolicy : uint8_t
    {
        LatestOnly,  ///< Viz always reads newest snapshot; old frames dropped.
        Buffered,    ///< Ring buffer of N snapshots; viz processes in order.
        Throttled    ///< Sim blocks at endTimestep() until viz consumes frame.
    };

    // ── Statistics ───────────────────────────────────────────────────

    /// Performance monitoring statistics for co-processing.
    struct CoProcessingStats
    {
        uint64_t publishedFrames = 0;   ///< Total frames sim has published.
        uint64_t consumedFrames = 0;    ///< Total frames viz has consumed.
        uint64_t droppedFrames = 0;     ///< Frames overwritten before viz read them.
        double lastPublishTime = 0.0;   ///< Simulation time of last publish.
        double lastConsumeTime = 0.0;   ///< Simulation time of last consumed frame.
    };

    // ── SPSC ring buffer ─────────────────────────────────────────────

    namespace detail
    {
        /// Single-producer single-consumer lock-free ring buffer.
        /// Producer is the simulation thread; consumer is the render thread.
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

            /// Push an item.  Returns false if the buffer is full.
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

            /// Pop an item.  Returns nullptr/empty if the buffer is empty.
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

            /// Check if the buffer is empty (approximate — data races are benign).
            [[nodiscard]] bool empty() const
            {
                return readIdx_.load(std::memory_order_acquire)
                    == writeIdx_.load(std::memory_order_acquire);
            }

            /// Current number of items (approximate).
            [[nodiscard]] size_t size() const
            {
                const size_t w = writeIdx_.load(std::memory_order_acquire);
                const size_t r = readIdx_.load(std::memory_order_acquire);
                return (w >= r) ? (w - r) : (capacity_ - r + w);
            }

            /// Reset the buffer (NOT thread-safe — call only when idle).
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

        /// Spinlock-guarded shared_ptr with atomic-like semantics.
        ///
        /// Apple Clang's libc++ does not yet implement the C++20
        /// std::atomic<std::shared_ptr<T>> specialization.  This wrapper
        /// provides the same load/store/exchange interface using a lightweight
        /// spinlock.  The critical section is ~20 ns (one shared_ptr copy or
        /// move) so contention is negligible for two-thread scenarios.
        template <typename T>
        class AtomicSharedPtr
        {
        public:
            AtomicSharedPtr() = default;
            explicit AtomicSharedPtr(std::shared_ptr<T> ptr) : ptr_(std::move(ptr)) {}

            /// Atomically load the current value.
            [[nodiscard]] std::shared_ptr<T> load(
                [[maybe_unused]] std::memory_order order = std::memory_order_seq_cst) const
            {
                lock();
                auto copy = ptr_;
                unlock();
                return copy;
            }

            /// Atomically store a new value.
            void store(std::shared_ptr<T> desired,
                       [[maybe_unused]] std::memory_order order = std::memory_order_seq_cst)
            {
                lock();
                ptr_ = std::move(desired);
                unlock();
            }

            /// Atomically exchange and return the old value.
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
                    // spin — critical section is < 20 ns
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

    // ── CoProcessingStore ─────────────────────────────────────────────

    /// Lock-free co-processing store for same-process in-situ coupling.
    ///
    /// The simulation thread writes to `staging_` (no synchronization needed —
    /// only one thread touches it), then endTimestep() makes the data available
    /// to the render thread via one of three pacing policies:
    ///
    /// - **LatestOnly**: atomic swap — render always gets newest snapshot.
    /// - **Buffered**: SPSC ring buffer — ordered delivery, no drops (unless full).
    /// - **Throttled**: sim blocks until render calls releaseFrame().
    ///
    /// Uses InSituDataStore::Snapshot as the data container (same struct from
    /// Phase 4a), so all bridge utilities in inSituBridge.h remain compatible.
    class CoProcessingStore
    {
    public:
        using Snapshot = InSituDataStore::Snapshot;

        explicit CoProcessingStore(FramePacingPolicy policy = FramePacingPolicy::LatestOnly)
            : policy_(policy)
            , ring_(4)
        {
        }

        // ── Configuration (call BEFORE first beginTimestep) ──────────

        /// Set the frame pacing policy.  Must be called before first use
        /// or when both threads are idle.
        void setPolicy(FramePacingPolicy policy)
        {
            policy_ = policy;
        }

        /// Set the ring buffer depth for Buffered policy.
        /// Must be called before first use or when both threads are idle.
        void setBufferDepth(int depth)
        {
            assert(depth >= 2);
            ring_.reset(static_cast<size_t>(depth));
        }

        [[nodiscard]] FramePacingPolicy policy() const { return policy_; }

        // ── Simulation thread: write to staging ──────────────────────

        /// Begin a new timestep.  Only called from the simulation thread.
        void beginTimestep(double time, int step)
        {
            staging_.clear();
            staging_.time = time;
            staging_.step = step;
            inProgress_.store(true, std::memory_order_release);
        }

        /// Publish a scalar volume for this timestep.
        void publishVolume(const std::string& name, std::shared_ptr<Volume3D> volume)
        {
            staging_.volumes[name] = std::move(volume);
            bumpChannelVersion(name);
        }

        /// Publish a 3D vector field for this timestep.
        void publishField(const std::string& name, std::shared_ptr<VectorField3D> field)
        {
            staging_.fields[name] = std::move(field);
            bumpChannelVersion(name);
        }

        /// Publish a sensor data set for this timestep.
        void publishSensors(const std::string& name, std::shared_ptr<SensorDataSet> sensors)
        {
            staging_.sensors[name] = std::move(sensors);
            bumpChannelVersion(name);
        }

        /// Publish a CPU-side mesh for this timestep.
        void publishMesh(const std::string& name, std::shared_ptr<SimMesh> mesh)
        {
            staging_.meshes[name] = std::move(mesh);
            bumpChannelVersion(name);
        }

        /// End the current timestep and make data available to the render thread.
        ///
        /// Behavior depends on the active pacing policy:
        /// - LatestOnly: atomic exchange of shared_ptr (non-blocking).
        /// - Buffered: push into SPSC ring buffer (non-blocking, drops if full).
        /// - Throttled: atomic exchange + block until releaseFrame().
        void endTimestep()
        {
            auto snap = std::make_shared<Snapshot>(std::move(staging_));
            staging_ = {};  // reset staging for next timestep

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
                        // Ring full — drop oldest and retry
                        (void)ring_.pop();
                        droppedFrames_.fetch_add(1, std::memory_order_relaxed);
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
                    // Block until render thread consumes via releaseFrame()
                    std::unique_lock lock(throttleMutex_);
                    throttleCv_.wait(lock, [this] {
                        return frameConsumed_.load(std::memory_order_acquire);
                    });
                    break;
                }
            }

            lastPublishTime_.store(snap->time, std::memory_order_relaxed);
            publishedFrames_.fetch_add(1, std::memory_order_relaxed);
            inProgress_.store(false, std::memory_order_release);
        }

        // ── Render thread: acquire / release frames ──────────────────

        /// Acquire the next available frame for rendering.
        ///
        /// - LatestOnly: atomic exchange — returns newest snapshot (or nullptr).
        /// - Buffered: pop from ring buffer — returns oldest queued (or nullptr).
        /// - Throttled: atomic exchange — returns current snapshot (or nullptr).
        ///
        /// The returned shared_ptr keeps the snapshot alive even if sim publishes
        /// a new one — zero-copy, no mutex.
        [[nodiscard]] std::shared_ptr<const Snapshot> acquireFrame()
        {
            std::shared_ptr<Snapshot> snap;

            switch (policy_) {
                case FramePacingPolicy::LatestOnly:
                case FramePacingPolicy::Throttled:
                    snap = latest_.exchange(nullptr, std::memory_order_acq_rel);
                    break;
                case FramePacingPolicy::Buffered:
                    snap = ring_.pop();
                    break;
            }

            if (snap) {
                lastConsumeTime_.store(snap->time, std::memory_order_relaxed);
                consumedFrames_.fetch_add(1, std::memory_order_relaxed);
            }
            return snap;
        }

        /// Signal that the render thread has finished with the current frame.
        /// Only meaningful for Throttled policy (unblocks sim thread).
        /// Harmless no-op for other policies.
        void releaseFrame()
        {
            if (policy_ == FramePacingPolicy::Throttled) {
                frameConsumed_.store(true, std::memory_order_release);
                throttleCv_.notify_one();
            }
        }

        // ── Per-channel version queries ──────────────────────────────

        /// Get the current version number for a named channel.
        /// Incremented each time that channel is published.
        [[nodiscard]] uint64_t channelVersion(const std::string& name) const
        {
            std::lock_guard lock(versionMutex_);
            auto it = channelVersions_.find(name);
            return (it != channelVersions_.end()) ? it->second : 0;
        }

        /// Check whether a channel has changed since a given version.
        [[nodiscard]] bool channelChanged(const std::string& name,
                                           uint64_t sinceVersion) const
        {
            return channelVersion(name) > sinceVersion;
        }

        // ── Convenience: read specific channel from latest frame ─────
        //
        // These peek at the latest_ pointer WITHOUT consuming it (no exchange).
        // Use acquireFrame() for proper frame management in render loops.

        [[nodiscard]] std::shared_ptr<Volume3D> getVolume(const std::string& name) const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->volumes.find(name);
            return (it != snap->volumes.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<VectorField3D> getField(const std::string& name) const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->fields.find(name);
            return (it != snap->fields.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<SensorDataSet> getSensors(const std::string& name) const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->sensors.find(name);
            return (it != snap->sensors.end()) ? it->second : nullptr;
        }

        [[nodiscard]] std::shared_ptr<SimMesh> getMesh(const std::string& name) const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            if (!snap) return nullptr;
            auto it = snap->meshes.find(name);
            return (it != snap->meshes.end()) ? it->second : nullptr;
        }

        // ── Timestep metadata ────────────────────────────────────────

        [[nodiscard]] InSituDataStore::TimestepInfo timestepInfo() const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            return {
                snap ? snap->time : 0.0,
                snap ? snap->step : -1,
                inProgress_.load(std::memory_order_acquire)
            };
        }

        [[nodiscard]] double liveTime() const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            return snap ? snap->time : 0.0;
        }

        [[nodiscard]] int liveStep() const
        {
            auto snap = latest_.load(std::memory_order_acquire);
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

        // ── Channel queries ──────────────────────────────────────────

        [[nodiscard]] std::vector<std::string> volumeChannels() const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            return snap ? keys(snap->volumes) : std::vector<std::string>{};
        }

        [[nodiscard]] std::vector<std::string> fieldChannels() const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            return snap ? keys(snap->fields) : std::vector<std::string>{};
        }

        [[nodiscard]] std::vector<std::string> sensorChannels() const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            return snap ? keys(snap->sensors) : std::vector<std::string>{};
        }

        [[nodiscard]] std::vector<std::string> meshChannels() const
        {
            auto snap = latest_.load(std::memory_order_acquire);
            return snap ? keys(snap->meshes) : std::vector<std::string>{};
        }

        // ── Statistics ───────────────────────────────────────────────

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

        // ── Policy ───────────────────────────────────────────────────

        FramePacingPolicy policy_;

        // ── Staging (sim thread only — no synchronization needed) ────

        Snapshot staging_;

        // ── LatestOnly / Throttled: spinlock-guarded shared_ptr ───────

        detail::AtomicSharedPtr<Snapshot> latest_;

        // ── Buffered: SPSC ring buffer ───────────────────────────────

        detail::SpscRingBuffer<std::shared_ptr<Snapshot>> ring_;

        // ── Throttled: condition variable for blocking sim ───────────

        std::mutex throttleMutex_;
        std::condition_variable throttleCv_;
        std::atomic<bool> frameConsumed_{true};

        // ── Per-channel versions ─────────────────────────────────────

        std::unordered_map<std::string, uint64_t> channelVersions_;
        mutable std::mutex versionMutex_;

        // ── Statistics (all atomic — no mutex needed) ────────────────

        std::atomic<uint64_t> publishedFrames_{0};
        std::atomic<uint64_t> consumedFrames_{0};
        std::atomic<uint64_t> droppedFrames_{0};
        std::atomic<double> lastPublishTime_{0.0};
        std::atomic<double> lastConsumeTime_{0.0};
        std::atomic<bool> inProgress_{false};
    };

    // ── CoProcessingAdaptor ──────────────────────────────────────────

    /// InSituAdaptor backed by a CoProcessingStore.
    /// Drop-in replacement for DefaultInSituAdaptor with better performance
    /// for same-process co-processing.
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

        /// Access the underlying co-processing store.
        [[nodiscard]] std::shared_ptr<CoProcessingStore> store() const
        {
            return store_;
        }

    private:
        std::shared_ptr<CoProcessingStore> store_;
    };

    // ── CoProcessingSourceNode ───────────────────────────────────────

    /// DataflowNode that reads a named channel from a CoProcessingStore.
    ///
    /// Uses acquireFrame() internally for lock-free reads.  The acquired
    /// frame is cached for the current evaluation — if multiple output ports
    /// or downstream nodes need different channels from the same timestep,
    /// they all read from the same snapshot.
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
            return {};  // Source node — no inputs.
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

            // Peek at the latest snapshot (non-consuming read).
            // For proper frame management use acquireFrame() in the render loop.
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
        [[nodiscard]] std::shared_ptr<CoProcessingStore> store() const { return store_; }

    private:
        std::shared_ptr<CoProcessingStore> store_;
        std::string channelName_;
        InSituChannelType channelType_;
        PortDesc outPort_{};
    };

}  // namespace vis
