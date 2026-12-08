// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Thread-safe sliding-window + LRU cache of time-varying data, loaded and prefetched on a
// background thread. The render thread reads Ready slots under a shared lock; the loader only
// writes Loading slots, so they don't contend.
//

#pragma once

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "temporalLog.h"

#include "../volume.h"
#include "../types/vectorField3d.h"
#include "../types/vectorTypes.h"

namespace vis
{
    struct TimestepCacheConfig
    {
        int capacity = 12;           ///< Max cached timesteps.
        int totalTimesteps = 48;
        int prefetchAhead = 3;       ///< In playback direction.
        int prefetchBehind = 1;
        bool enablePrefetch = true;
    };

    struct MemoryBudget
    {
        size_t bytesPerTimestep = 0;
        size_t totalBytes = 0;
        double totalMB = 0.0;
        double totalGB = 0.0;
    };

    inline MemoryBudget calculateMemoryBudget(
        const Vec3i& dims, int componentCount, int slotCount)
    {
        MemoryBudget b;
        b.bytesPerTimestep = static_cast<size_t>(dims[0]) *
                             static_cast<size_t>(dims[1]) *
                             static_cast<size_t>(dims[2]) *
                             static_cast<size_t>(componentCount) * sizeof(float);
        b.totalBytes = b.bytesPerTimestep * static_cast<size_t>(slotCount);
        b.totalMB = static_cast<double>(b.totalBytes) / (1024.0 * 1024.0);
        b.totalGB = b.totalMB / 1024.0;
        return b;
    }

    enum class SlotState : uint8_t
    {
        Empty,
        Loading,
        Ready,
        Evicting
    };

    template <typename T>
    struct CacheSlot
    {
        int timestepIndex = -1;
        std::atomic<SlotState> state{SlotState::Empty};   ///< Read under mapMutex_, written under rwMutex.
        std::shared_ptr<T> data;
        std::atomic<uint64_t> lastAccessFrame{0};
        mutable std::shared_mutex rwMutex;

        void reset()
        {
            timestepIndex = -1;
            state = SlotState::Empty;
            data.reset();
            lastAccessFrame.store(0, std::memory_order_relaxed);
        }
    };

    /// Loads one timestep; called on the background loader thread.
    template <typename T>
    using TimestepLoader = std::function<std::shared_ptr<T>(int timestepIndex)>;

    template <typename T>
    class TimestepCache
    {
    public:
        explicit TimestepCache(TimestepLoader<T> loader, TimestepCacheConfig config = {})
            : loader_(std::move(loader))
            , config_(config)
        {
            assert(config_.capacity > 0);
            assert(config_.totalTimesteps > 0);

            slots_.reserve(static_cast<size_t>(config_.capacity));
            for (int i = 0; i < config_.capacity; ++i) {
                slots_.push_back(std::make_unique<CacheSlot<T>>());
            }

            loaderThread_ = std::thread([this] { loaderLoop(); });

            VIS_TEMPORAL_LOG_INFO("[TimestepCache] Created: {} slots, {} total timesteps",
                config_.capacity, config_.totalTimesteps);
        }

        ~TimestepCache()
        {
            shutdown();
        }

        TimestepCache(const TimestepCache&) = delete;
        TimestepCache& operator=(const TimestepCache&) = delete;

        /// Non-blocking; no-op if already cached or loading.
        void requestTimestep(int index)
        {
            if (index < 0 || index >= config_.totalTimesteps) return;

            {
                std::shared_lock lock(mapMutex_);
                auto it = indexToSlot_.find(index);
                if (it != indexToSlot_.end()) {
                    auto& slot = *slots_[it->second];
                    if (slot.state == SlotState::Ready || slot.state == SlotState::Loading) {
                        return;
                    }
                }
            }

            {
                std::lock_guard lock(queueMutex_);

                for (const auto& req : loadQueue_) {
                    if (req == index) return;
                }

                loadQueue_.push_back(index);
            }
            queueCV_.notify_one();
        }

        /// nullptr if not yet loaded.
        [[nodiscard]] std::shared_ptr<T> getTimestep(int index) const
        {
            if (index < 0 || index >= config_.totalTimesteps) return nullptr;

            std::shared_lock mapLock(mapMutex_);
            auto it = indexToSlot_.find(index);
            if (it == indexToSlot_.end()) return nullptr;

            auto& slot = *slots_[it->second];
            if (slot.state != SlotState::Ready) return nullptr;

            std::shared_lock slotLock(slot.rwMutex);
            slot.lastAccessFrame.store(currentFrame_.load(std::memory_order_relaxed),
                                       std::memory_order_relaxed);
            return slot.data;
        }

        [[nodiscard]] bool isReady(int index) const
        {
            std::shared_lock lock(mapMutex_);
            auto it = indexToSlot_.find(index);
            if (it == indexToSlot_.end()) return false;
            return slots_[it->second]->state == SlotState::Ready;
        }

        [[nodiscard]] bool isLoading(int index) const
        {
            std::shared_lock lock(mapMutex_);
            auto it = indexToSlot_.find(index);
            if (it == indexToSlot_.end()) return false;
            return slots_[it->second]->state == SlotState::Loading;
        }

        /// Blocks until the timestep is ready or the timeout expires.
        bool waitForReady(int index, std::chrono::milliseconds timeout) const
        {
            requestTimestep_const(index);

            const auto deadline = std::chrono::steady_clock::now() + timeout;
            while (std::chrono::steady_clock::now() < deadline) {
                if (isReady(index)) return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            return isReady(index);
        }

        /// Call each frame to drive prefetching.
        void updatePrefetch(int currentIndex, int direction, uint64_t currentFrame)
        {
            currentFrame_.store(currentFrame, std::memory_order_relaxed);

            if (!config_.enablePrefetch) return;

            const int ahead = (direction >= 0) ? config_.prefetchAhead : config_.prefetchBehind;
            const int behind = (direction >= 0) ? config_.prefetchBehind : config_.prefetchAhead;

            for (int i = 1; i <= ahead; ++i) {
                const int idx = currentIndex + i * (direction >= 0 ? 1 : -1);
                if (idx >= 0 && idx < config_.totalTimesteps) {
                    requestTimestep(idx);
                }
            }

            for (int i = 1; i <= behind; ++i) {
                const int idx = currentIndex - i * (direction >= 0 ? 1 : -1);
                if (idx >= 0 && idx < config_.totalTimesteps) {
                    requestTimestep(idx);
                }
            }

            requestTimestep(currentIndex);
        }

        void shutdown()
        {
            if (shutdownRequested_.exchange(true)) return;

            queueCV_.notify_all();
            if (loaderThread_.joinable()) {
                loaderThread_.join();
            }

            VIS_TEMPORAL_LOG_INFO("[TimestepCache] Shutdown complete");
        }

        [[nodiscard]] const TimestepCacheConfig& config() const { return config_; }

        [[nodiscard]] int cachedCount() const
        {
            std::shared_lock lock(mapMutex_);
            int count = 0;
            for (const auto& slot : slots_) {
                if (slot->state == SlotState::Ready) ++count;
            }
            return count;
        }

    private:
        void requestTimestep_const(int index) const
        {
            const_cast<TimestepCache*>(this)->requestTimestep(index);
        }

        /// Caller must hold exclusive mapMutex_.
        size_t findOrEvictSlot()
        {
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i]->state == SlotState::Empty) {
                    return i;
                }
            }

            size_t lruIdx = 0;
            uint64_t lruFrame = std::numeric_limits<uint64_t>::max();
            bool found = false;

            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i]->state == SlotState::Ready) {
                    const uint64_t frame = slots_[i]->lastAccessFrame.load(
                        std::memory_order_relaxed);
                    if (frame < lruFrame) {
                        lruFrame = frame;
                        lruIdx = i;
                        found = true;
                    }
                }
            }

            if (found) {
                auto& slot = *slots_[lruIdx];
                std::unique_lock slotLock(slot.rwMutex);
                VIS_TEMPORAL_LOG_DEBUG("[TimestepCache] Evicting timestep {} from slot {}",
                    slot.timestepIndex, lruIdx);
                indexToSlot_.erase(slot.timestepIndex);
                slot.reset();
                return lruIdx;
            }

            // All slots Loading: should not happen normally.
            VIS_TEMPORAL_LOG_WARN("[TimestepCache] All slots busy, cannot evict");
            return 0;
        }

        void loaderLoop()
        {
            VIS_TEMPORAL_LOG_DEBUG("[TimestepCache] Loader thread started");

            while (!shutdownRequested_.load()) {
                int timestepToLoad = -1;

                {
                    std::unique_lock lock(queueMutex_);
                    queueCV_.wait(lock, [this] {
                        return !loadQueue_.empty() || shutdownRequested_.load();
                    });

                    if (shutdownRequested_.load()) break;
                    if (loadQueue_.empty()) continue;

                    timestepToLoad = loadQueue_.front();
                    loadQueue_.pop_front();
                }

                {
                    std::shared_lock lock(mapMutex_);
                    auto it = indexToSlot_.find(timestepToLoad);
                    if (it != indexToSlot_.end()) {
                        const auto& slot = *slots_[it->second];
                        if (slot.state == SlotState::Ready ||
                            slot.state == SlotState::Loading) {
                            continue;
                        }
                    }
                }

                size_t slotIdx;
                {
                    std::unique_lock lock(mapMutex_);
                    slotIdx = findOrEvictSlot();
                    auto& slot = *slots_[slotIdx];
                    slot.timestepIndex = timestepToLoad;
                    slot.state = SlotState::Loading;
                    indexToSlot_[timestepToLoad] = slotIdx;
                }

                VIS_TEMPORAL_LOG_DEBUG("[TimestepCache] Loading timestep {} into slot {}",
                    timestepToLoad, slotIdx);

                auto data = loader_(timestepToLoad);

                {
                    auto& slot = *slots_[slotIdx];
                    // Lock order everywhere: mapMutex_, then the slot.
                    std::unique_lock mapLock(mapMutex_, std::defer_lock);
                    if (!data) mapLock.lock();
                    std::unique_lock slotLock(slot.rwMutex);

                    if (data) {
                        slot.data = std::move(data);
                        slot.state = SlotState::Ready;
                        slot.lastAccessFrame.store(
                            currentFrame_.load(std::memory_order_relaxed),
                            std::memory_order_relaxed);
                        VIS_TEMPORAL_LOG_DEBUG("[TimestepCache] Timestep {} ready", timestepToLoad);
                    } else {
                        VIS_TEMPORAL_LOG_WARN("[TimestepCache] Failed to load timestep {}",
                            timestepToLoad);
                        indexToSlot_.erase(timestepToLoad);
                        slot.reset();
                    }
                }
            }

            VIS_TEMPORAL_LOG_DEBUG("[TimestepCache] Loader thread exiting");
        }

        TimestepLoader<T> loader_;
        TimestepCacheConfig config_;

        // unique_ptr because CacheSlot has non-movable members.
        mutable std::vector<std::unique_ptr<CacheSlot<T>>> slots_;
        mutable std::unordered_map<int, size_t> indexToSlot_;
        mutable std::shared_mutex mapMutex_;

        std::deque<int> loadQueue_;
        std::mutex queueMutex_;
        std::condition_variable queueCV_;

        std::thread loaderThread_;
        std::atomic<bool> shutdownRequested_{false};

        // Frame counter for LRU.
        std::atomic<uint64_t> currentFrame_{0};
    };

} // namespace vis
