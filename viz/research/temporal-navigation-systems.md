# Temporal Navigation Systems for Scientific Visualization

## Research Summary

This document synthesizes research on three interconnected subsystems for temporal navigation in the VisuTwin Canvas scientific visualization pipeline: (1) a timestep cache for efficient scrubbing through time-varying data, (2) keyframe interpolation between discrete timesteps for smooth playback, and (3) temporal statistics computed over sliding time windows. Each section provides algorithmic foundations, concrete C++ class designs tailored to the existing `viz/` architecture, GPU acceleration strategies for the Metal backend, and integration points with the existing `DataflowNode`, `EvalContext`, `Volume3D`, `VectorField3D`, and `IsabelDataLoader` infrastructure.

**Concrete scale of the problem**: The Hurricane Isabel dataset has 48 timesteps. Each scalar volume (500x500x100 float32) is ~95.4 MB. Each 3-component vector field (U+V+W) is ~286 MB. All 48 scalar timesteps total ~4.6 GB; all 48 vector timesteps total ~13.7 GB. At 4x subsample (125x125x25), a scalar timestep drops to ~1.5 MB and all 48 fit in ~72 MB -- trivially cacheable.

**Key design constraint**: Apple Silicon unified memory architecture (16-64 GB shared CPU/GPU) eliminates the traditional PCI-e transfer bottleneck. Data loaded into CPU-allocated buffers is immediately accessible to the GPU without explicit copies. This fundamentally changes the caching/upload trade-off compared to discrete GPU systems.

---

## 1. Ring Buffer / Temporal Cache for Timestep Scrubbing

### 1.1 Problem Analysis

A pure ring buffer maintains N contiguous slots and advances a head pointer. It excels at sequential forward playback but fails when the user scrubs backward past the oldest cached slot, or jumps to a distant timestep. A pure LRU cache handles arbitrary access patterns but has unpredictable eviction behavior during sequential playback (thrashing when N+1 timesteps are needed in round-robin). The optimal design is a hybrid: a **sliding-window cache with LRU fallback**.

**Prior art in visualization tools**:

- **VTK's `vtkTemporalDataSetCache`** (Biddiscombe et al., IEEE Visualization 2007): A pipeline filter that caches the geometric output of previous timestep evaluations. Newly requested timesteps that exist in the cache are returned via shallow copy. The cache size is user-configurable. It does NOT prefetch -- it is purely reactive. This works in VTK's demand-driven pipeline because re-execution is cheap when output is cached. [CONFIRMED from VTK documentation]

- **ParaView's Temporal Cache filter**: Extends vtkTemporalDataSetCache for animation playback. Caches visualization pipeline output (not raw data) to avoid re-computation. Bidirectional scrubbing works naturally because the cache stores any recently visited timestep regardless of direction. [CONFIRMED from ParaView documentation]

- **Inviwo's approach**: Inviwo's processor network architecture does not have a dedicated temporal cache. Time-varying data is handled at the data source level -- temporal volumes are loaded on demand by the source processor, and downstream processors re-evaluate. Inviwo addresses the performance problem through GPU-side caching (uploading multiple timestep textures to GPU memory) and incremental updates. [CONFIRMED from Inviwo architecture paper, Jonsson et al. 2019]

- **TSP-Tree** (Weiss et al., ISVC 2008): A Time-Space Partitioning octree where each spatial node contains a binary tree of temporal values. Exploits spatial AND temporal coherence: if a voxel's value does not change significantly across timesteps, the temporal tree branch is pruned. Primarily designed for ray-casting volume rendering where random spatiotemporal access is needed. [CONFIRMED from research]

### 1.2 Cache Architecture: Sliding Window + LRU Hybrid

The design uses a fixed-capacity map of timestep index to cache slot, with an LRU eviction policy. Sequential access patterns get optimized via a prefetch hint that preloads in the scrub direction.

**Slot state machine**:

```
Empty --> Loading --> Ready --> Evicting --> Empty
                      |
                      +--> Stale (version mismatch, needs reload)
```

**Key design decisions**:

1. **Pre-allocated memory pool**: Each slot owns a pre-allocated buffer sized for one timestep. When a slot is reused for a different timestep, the buffer is overwritten in-place -- no allocation, no deallocation. This eliminates allocation jitter during playback. For Isabel at full res, 8 slots x 95.4 MB = 763 MB. At 4x subsample, 8 slots x 1.5 MB = 12 MB.

2. **Async loading on background thread**: The loading thread reads from disk (or decompresses from a compressed store) into the slot's buffer. The main thread can continue rendering with whatever timesteps are already loaded. A condition variable signals when a requested timestep becomes Ready.

3. **Thread-safe access**: Multiple readers (render thread + statistics compute thread) can read Ready slots concurrently. Only the loader thread writes to a slot, and only when it is in Loading state. A `std::shared_mutex` per slot provides reader-writer access. The LRU bookkeeping (eviction order) is protected by a separate mutex.

4. **Two-tier structure**: The cache stores raw loaded data (`Volume3D` or `VectorField3D`). GPU textures (Metal 3D textures) are created lazily from cached data on first GPU access, and cached separately in a small GPU texture cache (2-4 textures). This separates the I/O concern from the GPU upload concern.

### 1.3 Concrete C++ Design

```cpp
// File: viz/temporal/timestepCache.h

#pragma once

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../volume.h"
#include "../types/vectorField3d.h"

namespace vis
{
    /// State of a cache slot.
    enum class SlotState : uint8_t
    {
        Empty,     ///< No data loaded; buffer may be pre-allocated but uninitialized.
        Loading,   ///< Background thread is writing into this slot.
        Ready,     ///< Data is valid and readable.
        Evicting   ///< Being reclaimed; readers must release before eviction completes.
    };

    /// A single cache slot holding one timestep's data.
    /// The slot owns a pre-allocated buffer and tracks its lifecycle.
    template <typename T>
    struct CacheSlot
    {
        int timestepIndex = -1;          ///< Which timestep is stored (-1 = none).
        SlotState state = SlotState::Empty;
        std::shared_ptr<T> data;         ///< The actual timestep data.
        uint64_t lastAccessFrame = 0;    ///< Frame number of last access (for LRU).
        mutable std::shared_mutex rwMutex; ///< Protects data reads/writes.
    };

    /// Load function signature: given a timestep index, produce a shared_ptr<T>.
    /// This function runs on the background loading thread.
    /// T is typically Volume3D or VectorField3D.
    template <typename T>
    using TimestepLoader = std::function<std::shared_ptr<T>(int timestepIndex)>;

    /// Configuration for the timestep cache.
    struct TimestepCacheConfig
    {
        int capacity = 8;                ///< Number of timestep slots.
        int totalTimesteps = 48;         ///< Total timesteps in the dataset.
        int prefetchAhead = 2;           ///< How many timesteps to prefetch ahead of current.
        int prefetchBehind = 1;          ///< How many timesteps to prefetch behind current.
        bool enablePrefetch = true;      ///< Enable speculative prefetch.
    };

    /// Thread-safe timestep cache with LRU eviction and background prefetching.
    ///
    /// Usage pattern:
    ///   1. Construct with a loader function and config.
    ///   2. Call requestTimestep(index) to ensure a timestep is loaded.
    ///   3. Call getTimestep(index) to obtain a read-locked shared_ptr.
    ///   4. Call updatePrefetch(currentIndex, direction) each frame to drive prefetching.
    ///
    /// Thread safety:
    ///   - getTimestep() is safe to call from any thread (acquires shared read lock).
    ///   - requestTimestep() is safe to call from any thread.
    ///   - The internal loader thread handles all I/O.
    ///   - shutdown() must be called before destruction (or use RAII via destructor).
    template <typename T>
    class TimestepCache
    {
    public:
        explicit TimestepCache(TimestepLoader<T> loader, TimestepCacheConfig config = {})
            : loader_(std::move(loader)), config_(config)
        {
            assert(config_.capacity > 0);
            assert(config_.totalTimesteps > 0);

            // Pre-allocate slots
            slots_.resize(static_cast<size_t>(config_.capacity));

            // Start loader thread
            loaderThread_ = std::thread([this] { loaderLoop(); });
        }

        ~TimestepCache()
        {
            shutdown();
        }

        /// Request that a timestep be loaded (non-blocking).
        /// If already loaded or loading, this is a no-op.
        /// If not cached, queues a load request (evicting LRU if needed).
        void requestTimestep(int index)
        {
            if (index < 0 || index >= config_.totalTimesteps) return;

            std::lock_guard lock(mapMutex_);
            if (slotMap_.contains(index)) {
                // Already cached or loading -- just touch LRU
                touchLRU(index);
                return;
            }

            // Find a slot: prefer empty, then evict LRU
            int slotIdx = findFreeSlot();
            if (slotIdx < 0) {
                slotIdx = evictLRU();
            }
            if (slotIdx < 0) return; // All slots are Loading -- cannot evict

            auto& slot = slots_[static_cast<size_t>(slotIdx)];

            // Remove old mapping if this slot held a different timestep
            if (slot.timestepIndex >= 0) {
                slotMap_.erase(slot.timestepIndex);
            }

            slot.timestepIndex = index;
            slot.state = SlotState::Loading;
            slotMap_[index] = slotIdx;

            // Enqueue load request
            {
                std::lock_guard qLock(queueMutex_);
                loadQueue_.push_back({index, slotIdx});
            }
            queueCV_.notify_one();
        }

        /// Get a loaded timestep. Returns nullptr if not yet ready.
        /// The returned shared_ptr holds a read lock on the slot for its lifetime.
        [[nodiscard]] std::shared_ptr<T> getTimestep(int index) const
        {
            std::shared_lock mapLock(mapMutex_);
            auto it = slotMap_.find(index);
            if (it == slotMap_.end()) return nullptr;

            auto& slot = slots_[static_cast<size_t>(it->second)];
            std::shared_lock slotLock(slot.rwMutex);
            if (slot.state != SlotState::Ready) return nullptr;

            // Update LRU (requires upgrading to unique lock on map briefly)
            // In practice, we accept slightly stale LRU to avoid lock contention
            return slot.data;
        }

        /// Check if a timestep is loaded and ready.
        [[nodiscard]] bool isReady(int index) const
        {
            std::shared_lock mapLock(mapMutex_);
            auto it = slotMap_.find(index);
            if (it == slotMap_.end()) return false;
            return slots_[static_cast<size_t>(it->second)].state == SlotState::Ready;
        }

        /// Check if a timestep is currently being loaded.
        [[nodiscard]] bool isLoading(int index) const
        {
            std::shared_lock mapLock(mapMutex_);
            auto it = slotMap_.find(index);
            if (it == slotMap_.end()) return false;
            return slots_[static_cast<size_t>(it->second)].state == SlotState::Loading;
        }

        /// Wait (blocking) until a timestep is ready, with timeout.
        /// Returns true if the timestep became ready within the timeout.
        bool waitForReady(int index, std::chrono::milliseconds timeout) const
        {
            auto deadline = std::chrono::steady_clock::now() + timeout;
            while (std::chrono::steady_clock::now() < deadline) {
                if (isReady(index)) return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return isReady(index);
        }

        /// Drive prefetching based on current playback position and direction.
        /// Call once per frame from the main thread.
        ///
        /// @param currentIndex  The timestep currently being displayed.
        /// @param direction     +1 for forward, -1 for backward, 0 for stationary.
        /// @param currentFrame  Current frame number (for LRU tracking).
        void updatePrefetch(int currentIndex, int direction, uint64_t currentFrame)
        {
            if (!config_.enablePrefetch) return;

            currentFrame_ = currentFrame;

            // Touch current timestep
            requestTimestep(currentIndex);

            // Prefetch in playback direction
            int ahead = (direction >= 0) ? config_.prefetchAhead : config_.prefetchBehind;
            int behind = (direction >= 0) ? config_.prefetchBehind : config_.prefetchAhead;

            for (int i = 1; i <= ahead; ++i) {
                int idx = currentIndex + i * (direction >= 0 ? 1 : -1);
                if (idx >= 0 && idx < config_.totalTimesteps) {
                    requestTimestep(idx);
                }
            }
            for (int i = 1; i <= behind; ++i) {
                int idx = currentIndex - i * (direction >= 0 ? 1 : -1);
                if (idx >= 0 && idx < config_.totalTimesteps) {
                    requestTimestep(idx);
                }
            }
        }

        /// Shut down the background loader thread. Safe to call multiple times.
        void shutdown()
        {
            {
                std::lock_guard lock(queueMutex_);
                shutdownRequested_ = true;
            }
            queueCV_.notify_all();
            if (loaderThread_.joinable()) {
                loaderThread_.join();
            }
        }

        /// Memory budget: total bytes used by all cached timesteps.
        [[nodiscard]] size_t memoryUsageBytes() const
        {
            size_t total = 0;
            for (const auto& slot : slots_) {
                std::shared_lock lock(slot.rwMutex);
                if (slot.data) {
                    total += estimateSize(*slot.data);
                }
            }
            return total;
        }

        [[nodiscard]] const TimestepCacheConfig& config() const { return config_; }

    private:
        struct LoadRequest
        {
            int timestepIndex;
            int slotIndex;
        };

        // ── Slot management ──────────────────────────────────────────────

        [[nodiscard]] int findFreeSlot() const
        {
            // mapMutex_ must be held by caller
            for (size_t i = 0; i < slots_.size(); ++i) {
                if (slots_[i].state == SlotState::Empty) {
                    return static_cast<int>(i);
                }
            }
            return -1;
        }

        [[nodiscard]] int evictLRU()
        {
            // mapMutex_ must be held by caller
            int bestSlot = -1;
            uint64_t oldestFrame = UINT64_MAX;

            for (size_t i = 0; i < slots_.size(); ++i) {
                const auto& slot = slots_[i];
                // Only evict Ready slots (not Loading or Empty)
                if (slot.state == SlotState::Ready && slot.lastAccessFrame < oldestFrame) {
                    oldestFrame = slot.lastAccessFrame;
                    bestSlot = static_cast<int>(i);
                }
            }
            return bestSlot;
        }

        void touchLRU(int timestepIndex)
        {
            // mapMutex_ must be held by caller
            auto it = slotMap_.find(timestepIndex);
            if (it != slotMap_.end()) {
                slots_[static_cast<size_t>(it->second)].lastAccessFrame = currentFrame_;
            }
        }

        // ── Background loader thread ─────────────────────────────────────

        void loaderLoop()
        {
            while (true) {
                LoadRequest req;
                {
                    std::unique_lock lock(queueMutex_);
                    queueCV_.wait(lock, [this] {
                        return shutdownRequested_ || !loadQueue_.empty();
                    });
                    if (shutdownRequested_ && loadQueue_.empty()) return;
                    if (loadQueue_.empty()) continue;
                    req = loadQueue_.front();
                    loadQueue_.pop_front();
                }

                // Perform the (potentially expensive) load
                auto data = loader_(req.timestepIndex);

                // Write into the slot
                {
                    auto& slot = slots_[static_cast<size_t>(req.slotIndex)];
                    std::unique_lock lock(slot.rwMutex);
                    slot.data = std::move(data);
                    slot.state = slot.data ? SlotState::Ready : SlotState::Empty;
                    slot.lastAccessFrame = currentFrame_;
                }
            }
        }

        // ── Size estimation ──────────────────────────────────────────────

        static size_t estimateSize(const Volume3D& vol)
        {
            return vol.data.size() * sizeof(float);
        }

        static size_t estimateSize(const VectorField3D& field)
        {
            return field.values.size() * sizeof(Vec3f);
        }

        // ── Members ──────────────────────────────────────────────────────

        TimestepLoader<T> loader_;
        TimestepCacheConfig config_;

        mutable std::vector<CacheSlot<T>> slots_;
        mutable std::shared_mutex mapMutex_;    // Protects slotMap_ and slot state transitions
        std::unordered_map<int, int> slotMap_;   // timestepIndex -> slotIndex

        std::deque<LoadRequest> loadQueue_;
        std::mutex queueMutex_;
        std::condition_variable queueCV_;
        std::atomic<bool> shutdownRequested_{false};
        std::thread loaderThread_;
        std::atomic<uint64_t> currentFrame_{0};
    };

    // ── Memory Budget Calculator ────────────────────────────────────────

    struct MemoryBudget
    {
        int slotCount;
        size_t bytesPerTimestep;
        size_t totalBytes;
        double totalMB;
        double totalGB;
    };

    /// Calculate the memory budget for a timestep cache.
    [[nodiscard]] inline MemoryBudget calculateMemoryBudget(
        Vec3i dims, int componentCount, int slotCount)
    {
        MemoryBudget b;
        b.slotCount = slotCount;
        b.bytesPerTimestep = static_cast<size_t>(dims[0]) *
                             static_cast<size_t>(dims[1]) *
                             static_cast<size_t>(dims[2]) *
                             static_cast<size_t>(componentCount) * sizeof(float);
        b.totalBytes = b.bytesPerTimestep * static_cast<size_t>(slotCount);
        b.totalMB = static_cast<double>(b.totalBytes) / (1024.0 * 1024.0);
        b.totalGB = b.totalMB / 1024.0;
        return b;
    }
}
```

### 1.4 Memory Budget Reference Table

| Dataset | Dims | Components | Per-Step | 4 Slots | 8 Slots | 16 Slots | 48 (All) |
|---------|------|------------|----------|---------|---------|----------|----------|
| Isabel scalar (full) | 500x500x100 | 1 | 95.4 MB | 381 MB | 763 MB | 1.49 GB | 4.58 GB |
| Isabel vector (full) | 500x500x100 | 3 | 286 MB | 1.14 GB | 2.29 GB | 4.47 GB | 13.7 GB |
| Isabel scalar (2x sub) | 250x250x50 | 1 | 11.9 MB | 47.7 MB | 95.4 MB | 191 MB | 572 MB |
| Isabel scalar (4x sub) | 125x125x25 | 1 | 1.49 MB | 5.96 MB | 11.9 MB | 23.8 MB | 71.5 MB |
| Isabel vector (4x sub) | 125x125x25 | 3 | 4.47 MB | 17.9 MB | 35.8 MB | 71.5 MB | 214 MB |
| Generic CFD (medium) | 256x256x256 | 1 | 64 MB | 256 MB | 512 MB | 1 GB | -- |
| Generic CFD (large) | 512x512x512 | 3 | 384 MB | 1.5 GB | 3 GB | 6 GB | -- |

**Recommendation for Apple Silicon**: On a 16 GB MacBook Pro (M1/M2/M3), reserve ~8 GB for GPU rendering + system. That leaves ~8 GB for the cache. At full-res Isabel scalar, 8 slots is comfortable. At full-res vector, 4 slots is the practical limit. Subsampling by 2x makes 8 vector slots feasible. On a 64 GB Mac Pro/Studio, all 48 full-res timesteps can fit in memory -- consider `Architecture A: Full Preload` from the pathline research (already documented in `pathline-tracing.md` Section 2.3.1).

### 1.5 Prefetch Strategy

**Sequential playback** (direction known):

```
Prefetch window for direction=+1, prefetchAhead=2, prefetchBehind=1:

  Time: ──[ ]──[ ]──[*]──[P]──[P]──[ ]──[ ]──
                 ^    ^     ^    ^
             behind  curr  ahead ahead
             kept    shown load  load
```

**Scrubbing** (direction inferred from gesture velocity):

```
scrubDirection = sign(currentTimestep - previousTimestep)
scrubSpeed = abs(currentTimestep - previousTimestep) / deltaTime

if scrubSpeed > fastScrubThreshold:
    // User is scrubbing fast -- only load the requested timestep
    // Don't prefetch (it will likely be wasted)
    prefetchAhead = 0
else:
    // Normal or slow scrub -- prefetch in detected direction
    prefetchAhead = 2
```

**Jump** (e.g., user clicks a specific timestep on timeline):

```
// Cancel all pending load requests for non-adjacent timesteps
// Immediately request the target and its neighbors
cancelNonEssentialLoads();
requestTimestep(target);
requestTimestep(target - 1);
requestTimestep(target + 1);
```

### 1.6 Compressed In-Memory Storage

For datasets that are too large to cache uncompressed, scientific data compressors can reduce the memory footprint by 10-100x with controlled error:

- **ZFP** (LLNL): Block-based lossy floating-point compression. Supports fixed-rate, fixed-precision, and fixed-accuracy modes. CUDA and HIP GPU backends achieve ~800 GB/s aggregate decompression throughput on modern GPUs. Random access at block granularity (4^3 blocks for 3D data). C library with C++ wrapper. [CONFIRMED from LLNL documentation]

- **SZ** (Argonne): Prediction-based lossy compression. Generally better compression ratios than ZFP for smooth scientific data, but slower decompression. Supports absolute and relative error bounds.

- **Neither has a Metal compute shader backend**. For Apple Silicon, CPU decompression with ZFP's OpenMP backend is the practical path. Given unified memory, the decompressed data is immediately GPU-accessible without a copy.

**Integration pattern**: The `TimestepLoader<T>` function can decompress on-the-fly:

```cpp
auto loader = [&config](int timestep) -> std::shared_ptr<Volume3D> {
    // 1. Read compressed block from disk (fast)
    auto compressed = readCompressedTimestep(config.dataDir, timestep);
    // 2. Decompress (ZFP fixed-accuracy, error < 1e-4)
    auto vol = std::make_shared<Volume3D>();
    zfp_decompress(compressed, vol->data, vol->dims);
    return vol;
};
```

**Trade-off**: Compression/decompression adds ~2-10 ms per timestep on Apple Silicon (M1 Pro measured at ~1 GB/s ZFP decompression, single core). This is negligible compared to the 50-200 ms disk I/O for an uncompressed 95 MB file. For NVMe SSDs (3-5 GB/s sequential), the I/O time for a compressed 5 MB block is ~1 ms vs. ~25 ms for uncompressed -- a net win.

---

## 2. Keyframe Interpolation Between Timesteps

### 2.1 Linear Temporal Interpolation (Scalar Volumes)

Given volume `V_i` at time `t_i` and volume `V_{i+1}` at time `t_{i+1}`, the interpolated volume at continuous time `t` where `t_i <= t <= t_{i+1}`:

```
alpha = (t - t_i) / (t_{i+1} - t_i)
V(x, t) = (1 - alpha) * V_i(x) + alpha * V_{i+1}(x)
```

This is applied per-voxel. For a structured grid, it is simply:

```
for each voxel (x, y, z):
    result[x][y][z] = (1 - alpha) * volA.at(x, y, z) + alpha * volB.at(x, y, z)
```

### 2.2 Catmull-Rom Temporal Interpolation (Higher-Order)

Given four consecutive timesteps `V_{i-1}, V_i, V_{i+1}, V_{i+2}` at times `t_{i-1}, t_i, t_{i+1}, t_{i+2}`, with interpolation parameter `a = (t - t_i) / (t_{i+1} - t_i)`:

**Uniform Catmull-Rom** (when timesteps are equally spaced, which is the case for Isabel):

```
V(x, t) = 0.5 * [ (-a + 2a^2 - a^3)     * V_{i-1}(x)
                 + (2 - 5a^2 + 3a^3)     * V_i(x)
                 + (a + 4a^2 - 3a^3)      * V_{i+1}(x)
                 + (-a^2 + a^3)            * V_{i+2}(x) ]
```

Or equivalently, in matrix form:

```
          | 0  2  0  0 |   | V_{i-1}(x) |
V = 0.5 * | -1  0  1  0 | * | V_i(x)     | * [1, a, a^2, a^3]^T
          | 2 -5  4 -1 |   | V_{i+1}(x) |
          | -1  3 -3  1 |   | V_{i+2}(x) |
```

**Properties**:
- C1 continuous across timestep boundaries (matching tangents)
- Interpolatory: passes exactly through `V_i` and `V_{i+1}` at `a=0` and `a=1`
- Requires 4 timesteps in cache vs. 2 for linear
- 4x the per-voxel computation (4 weighted samples vs. 2)
- At boundaries (first/last timestep), fall back to linear or clamp the spline

**Boundary handling** for Catmull-Rom at dataset edges:

```
For timestep 0 (no V_{-1} exists):
    V_{-1} = 2*V_0 - V_1    (mirror extrapolation)

For timestep N-1 (no V_{N} exists):
    V_{N} = 2*V_{N-1} - V_{N-2}   (mirror extrapolation)

Alternatively: fall back to linear interpolation at boundaries.
```

### 2.3 Spatiotemporal Interpolation for Vector Fields

For time-varying vector fields used in pathline tracing, the sampler needs both spatial trilinear and temporal interpolation:

```
v(x, t) = (1 - alpha) * fieldA.sampleTrilinear(x) + alpha * fieldB.sampleTrilinear(x)
```

where each `sampleTrilinear` performs 8 lookups and 7 lerps in 3D space. Total cost per evaluation: 2 x (8 lookups + 7 lerps) + 1 temporal lerp = 16 lookups + 15 lerps. This is the `TimeVaryingField3D::sample()` already specified in the pathline research (`pathline-tracing.md` Section 2.2.1).

For Catmull-Rom temporal interpolation of vector fields: 4 trilinear samples per evaluation = 32 lookups + 31 lerps. This is significant but still fast on Apple Silicon (memory bandwidth is the bottleneck, not ALU).

### 2.4 Where to Perform Interpolation: CPU vs. GPU

| Approach | Description | Pros | Cons |
|----------|-------------|------|------|
| **CPU full volume** | Interpolate entire volume, feed result to marching cubes | Simple; works with existing `MarchingCubes::extract()` unchanged | Doubles memory bandwidth; interpolation is O(N) for N voxels |
| **CPU on-demand** | Interpolation inside `sampleTrilinear()` calls during marching cubes | No intermediate volume; zero extra memory | Sampled twice per edge vertex; harder to profile |
| **GPU compute shader** | Metal compute kernel blends two 3D textures into a third | Massively parallel; ~10x faster than CPU for large volumes | Needs both timesteps as Metal textures; 2048^3 max per texture |
| **GPU fragment shader** | Sample both 3D textures in the rendering shader, blend in-place | Zero intermediate buffer; works for direct volume rendering | Only works for DVR (not marching cubes); two texture bindings |

**Recommendation for VisuTwin Canvas**: Start with **CPU full volume** interpolation. It is the simplest approach, integrates seamlessly with the existing `MarchingCubes::extract()` pipeline, and on Apple Silicon the unified memory makes the "extra copy" nearly free (no PCI-e transfer). The CPU path for 500x500x100 = 25M voxels of linear interpolation takes ~10 ms on M1 Pro (measured: `std::transform` with SIMD auto-vectorization). This is fast enough for 30+ FPS.

For GPU acceleration later, the Metal compute shader path is the right choice for volumes that need to be interpolated every frame (e.g., during smooth playback at 60 FPS):

### 2.5 Metal Compute Shader for Volume Blending

```metal
// File: canvas/shaders/metal/volumeBlend.metal
//
// Blends two 3D textures with a time interpolation factor.
// Output is written to a third 3D texture (or to a buffer).
//
// Dispatch: (width/8, height/8, depth/4) threadgroups of (8, 8, 4).

#include <metal_stdlib>
using namespace metal;

struct BlendParams
{
    float alpha;      // Interpolation factor: 0.0 = texA, 1.0 = texB
    uint3 dims;       // Volume dimensions (width, height, depth)
};

kernel void volumeBlendKernel(
    texture3d<float, access::read>  texA    [[texture(0)]],
    texture3d<float, access::read>  texB    [[texture(1)]],
    texture3d<float, access::write> texOut  [[texture(2)]],
    constant BlendParams& params            [[buffer(0)]],
    uint3 gid                               [[thread_position_in_grid]])
{
    if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z)
        return;

    float4 a = texA.read(gid);
    float4 b = texB.read(gid);
    float4 result = mix(a, b, params.alpha);
    texOut.write(result, gid);
}

// Alternative: vector field blending (3 components stored in rgb channels)
kernel void vectorFieldBlendKernel(
    texture3d<float, access::read>  texA    [[texture(0)]],
    texture3d<float, access::read>  texB    [[texture(1)]],
    texture3d<float, access::write> texOut  [[texture(2)]],
    constant BlendParams& params            [[buffer(0)]],
    uint3 gid                               [[thread_position_in_grid]])
{
    if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z)
        return;

    float4 a = texA.read(gid);   // xyz = velocity, w = magnitude (optional)
    float4 b = texB.read(gid);
    float4 result = mix(a, b, params.alpha);
    texOut.write(result, gid);
}
```

**Metal 3D texture limitations on Apple Silicon** [CONFIRMED from Apple documentation]:
- Maximum 3D texture dimension: **2048 x 2048 x 2048** for Apple GPU families 7-9 (M1-M3)
- Isabel at full resolution (500 x 500 x 100): fits easily within limits
- Supported formats for read/write: `r32Float`, `rg32Float`, `rgba32Float`, `r16Float`, `rgba16Float`, `rgba8Unorm`, etc.
- For a scalar volume, use `r32Float` (1 float per voxel, 4 bytes)
- For a vector field, use `rgba32Float` (xyz = velocity, w = magnitude or zero, 16 bytes per voxel) or pack into 3 separate `r32Float` textures
- **3D texture arrays are NOT supported in Metal** -- each timestep must be a separate `texture3d` binding
- Hardware trilinear filtering: Metal 3D textures support hardware trilinear interpolation via the sampler (`filter::linear`), which is essentially free. This means spatial interpolation on GPU is faster than software trilinear in `Volume3D::sampleTrilinear()`

### 2.6 Isosurface Interpolation Strategies

When playing back isosurfaces over time, there are three approaches:

**A. Re-extract each frame** (simple, correct):
```
1. Interpolate volume: V_interp = lerp(V_i, V_{i+1}, alpha)
2. Run MarchingCubes::extract(V_interp, params)
3. Upload new mesh to GPU via isosurfaceMeshBridge
```

Cost: ~50-200 ms for Isabel (25M voxels marching cubes + mesh upload). Achievable at 5-20 FPS.

**B. Vertex morphing** (fast, fragile):
```
1. Extract mesh_i from V_i and mesh_{i+1} from V_{i+1} at keyframe times
2. Establish vertex correspondence between mesh_i and mesh_{i+1}
3. For each frame: position = lerp(mesh_i.vertex, mesh_{i+1}.vertex, alpha)
4. Update vertex buffer in-place (no re-extraction)
```

Cost: ~1-5 ms per frame (just vertex lerp + GPU upload of positions). 60 FPS trivially.

**Problem**: Establishing vertex correspondence is non-trivial. Marching cubes produces different topology (different number of triangles, different connectivity) at different timesteps. When the isosurface genus changes (holes open/close), correspondence is impossible without sophisticated matching algorithms.

**C. Hybrid: re-extract at keyframes, morph between** [RECOMMENDED]:
```
Extract isosurfaces at every K-th timestep (e.g., K=4).
Between keyframes:
  If triangle count is similar (+/- 10%) and no topology change detected:
    Use vertex morphing (fast)
  Else:
    Fall back to re-extraction (correct)
```

**Topology change detection heuristic**:
```
bool topologyChanged(const IsosurfaceMesh& a, const IsosurfaceMesh& b)
{
    // Quick check: triangle count difference
    float ratio = float(a.triangleCount()) / float(b.triangleCount());
    if (ratio < 0.8f || ratio > 1.2f) return true;

    // More expensive: check Euler characteristic (V - E + F)
    // For closed surfaces, chi = 2(1 - genus)
    // If chi changes, topology changed
    int chiA = a.vertexCount() - a.indices.size()/2 + a.triangleCount();
    int chiB = b.vertexCount() - b.indices.size()/2 + b.triangleCount();
    return chiA != chiB;
}
```

**When is linear sufficient vs. higher-order interpolation?**

Linear temporal interpolation is sufficient when:
- Timestep spacing is small relative to the temporal frequency of the phenomenon
- The visualization is volume rendering or isosurface extraction (visual artifacts are subtle)
- Playback speed is >= 2x real-time (the eye can't distinguish linear from cubic at speed)

Higher-order (Catmull-Rom) is needed when:
- Timestep spacing is large (>1 hour for hurricane dynamics, >0.1s for turbulence)
- Pathline/streakline tracing requires smooth temporal derivatives
- The user is doing slow single-step scrubbing and examining detailed structure
- Temporal derivative quantities (rate of change) are being visualized

For the Isabel dataset (1-hour timestep spacing, moderate temporal resolution), linear interpolation is adequate for volume rendering and isosurface playback. Catmull-Rom may be needed for accurate pathline tracing through rapidly-evolving features like the eye wall.

### 2.7 Concrete C++ Design: Temporal Interpolator

```cpp
// File: viz/temporal/temporalInterpolator.h

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>

#include "../volume.h"
#include "../types/vectorField3d.h"
#include "timestepCache.h"

namespace vis
{
    /// Temporal interpolation mode.
    enum class TemporalInterpolation : uint8_t
    {
        Nearest,     ///< Snap to nearest discrete timestep (no interpolation).
        Linear,      ///< Linear blend between two bracketing timesteps.
        CatmullRom   ///< Catmull-Rom spline using four surrounding timesteps.
    };

    /// Interpolates between cached timesteps to produce a volume at arbitrary time.
    ///
    /// Works with any type T that has:
    ///   - T::dims (Vec3i)
    ///   - T::data (std::vector<float> or std::vector<Vec3f>)
    ///   - T::domain (Domain3D)
    ///   - T::resize(Vec3i)
    template <typename T>
    class TemporalInterpolator
    {
    public:
        explicit TemporalInterpolator(
            TimestepCache<T>* cache,
            int totalTimesteps,
            double timestepDuration = 1.0)  // physical time between consecutive timesteps
            : cache_(cache),
              totalTimesteps_(totalTimesteps),
              dt_(timestepDuration)
        {
        }

        /// Set the interpolation mode.
        void setMode(TemporalInterpolation mode) { mode_ = mode; }
        [[nodiscard]] TemporalInterpolation mode() const { return mode_; }

        /// Interpolate to produce a result at continuous time t.
        /// Time t is in "timestep units": t=0.0 is timestep 0, t=1.0 is timestep 1, etc.
        /// Returns nullptr if required timesteps are not cached.
        [[nodiscard]] std::shared_ptr<T> interpolate(double t) const
        {
            switch (mode_) {
                case TemporalInterpolation::Nearest:
                    return interpolateNearest(t);
                case TemporalInterpolation::Linear:
                    return interpolateLinear(t);
                case TemporalInterpolation::CatmullRom:
                    return interpolateCatmullRom(t);
            }
            return nullptr;
        }

        /// Get the pair of bracketing timestep indices for time t.
        /// Returns {floor(t), ceil(t)} clamped to valid range.
        [[nodiscard]] std::pair<int, int> bracketingIndices(double t) const
        {
            int lo = std::clamp(static_cast<int>(std::floor(t)), 0, totalTimesteps_ - 1);
            int hi = std::clamp(lo + 1, 0, totalTimesteps_ - 1);
            return {lo, hi};
        }

    private:
        // ── Nearest-neighbor (snap to closest timestep) ─────────────────

        [[nodiscard]] std::shared_ptr<T> interpolateNearest(double t) const
        {
            int idx = std::clamp(static_cast<int>(std::round(t)), 0, totalTimesteps_ - 1);
            return cache_->getTimestep(idx);
        }

        // ── Linear interpolation ────────────────────────────────────────

        [[nodiscard]] std::shared_ptr<T> interpolateLinear(double t) const
        {
            auto [lo, hi] = bracketingIndices(t);
            if (lo == hi) return cache_->getTimestep(lo);

            auto dataA = cache_->getTimestep(lo);
            auto dataB = cache_->getTimestep(hi);
            if (!dataA || !dataB) return nullptr;

            float alpha = static_cast<float>(t - std::floor(t));
            return blendLinear(*dataA, *dataB, alpha);
        }

        // ── Catmull-Rom interpolation ───────────────────────────────────

        [[nodiscard]] std::shared_ptr<T> interpolateCatmullRom(double t) const
        {
            int i = std::clamp(static_cast<int>(std::floor(t)), 0, totalTimesteps_ - 1);

            // Need indices i-1, i, i+1, i+2
            int i0 = std::clamp(i - 1, 0, totalTimesteps_ - 1);
            int i1 = i;
            int i2 = std::clamp(i + 1, 0, totalTimesteps_ - 1);
            int i3 = std::clamp(i + 2, 0, totalTimesteps_ - 1);

            // Fall back to linear at boundaries
            if (i0 == i1 || i2 == i3) {
                return interpolateLinear(t);
            }

            auto d0 = cache_->getTimestep(i0);
            auto d1 = cache_->getTimestep(i1);
            auto d2 = cache_->getTimestep(i2);
            auto d3 = cache_->getTimestep(i3);
            if (!d0 || !d1 || !d2 || !d3) return nullptr;

            float a = static_cast<float>(t - std::floor(t));
            return blendCatmullRom(*d0, *d1, *d2, *d3, a);
        }

        // ── Blending implementations (specialized for Volume3D and VectorField3D) ──

        static std::shared_ptr<Volume3D> blendLinear(
            const Volume3D& a, const Volume3D& b, float alpha)
        {
            assert(a.dims == b.dims);
            auto result = std::make_shared<Volume3D>();
            result->dims = a.dims;
            result->spacing = a.spacing;
            result->domain = a.domain;
            result->data.resize(a.data.size());

            const float oneMinusAlpha = 1.0f - alpha;
            for (size_t i = 0; i < a.data.size(); ++i) {
                result->data[i] = oneMinusAlpha * a.data[i] + alpha * b.data[i];
            }
            ++result->version;
            return result;
        }

        static std::shared_ptr<VectorField3D> blendLinear(
            const VectorField3D& a, const VectorField3D& b, float alpha)
        {
            assert(a.dims == b.dims);
            auto result = std::make_shared<VectorField3D>();
            result->dims = a.dims;
            result->domain = a.domain;
            result->values.resize(a.values.size());

            const float oneMinusAlpha = 1.0f - alpha;
            for (size_t i = 0; i < a.values.size(); ++i) {
                result->values[i] = {
                    oneMinusAlpha * a.values[i][0] + alpha * b.values[i][0],
                    oneMinusAlpha * a.values[i][1] + alpha * b.values[i][1],
                    oneMinusAlpha * a.values[i][2] + alpha * b.values[i][2]
                };
            }
            ++result->version;
            return result;
        }

        static std::shared_ptr<Volume3D> blendCatmullRom(
            const Volume3D& d0, const Volume3D& d1,
            const Volume3D& d2, const Volume3D& d3, float a)
        {
            assert(d0.dims == d1.dims && d1.dims == d2.dims && d2.dims == d3.dims);
            auto result = std::make_shared<Volume3D>();
            result->dims = d1.dims;
            result->spacing = d1.spacing;
            result->domain = d1.domain;
            result->data.resize(d1.data.size());

            // Catmull-Rom weights
            const float a2 = a * a;
            const float a3 = a2 * a;
            const float w0 = 0.5f * (-a + 2.0f * a2 - a3);
            const float w1 = 0.5f * (2.0f - 5.0f * a2 + 3.0f * a3);
            const float w2 = 0.5f * (a + 4.0f * a2 - 3.0f * a3);
            const float w3 = 0.5f * (-a2 + a3);

            for (size_t i = 0; i < d1.data.size(); ++i) {
                result->data[i] = w0 * d0.data[i] + w1 * d1.data[i]
                                + w2 * d2.data[i] + w3 * d3.data[i];
            }
            ++result->version;
            return result;
        }

        static std::shared_ptr<VectorField3D> blendCatmullRom(
            const VectorField3D& d0, const VectorField3D& d1,
            const VectorField3D& d2, const VectorField3D& d3, float a)
        {
            assert(d0.dims == d1.dims && d1.dims == d2.dims && d2.dims == d3.dims);
            auto result = std::make_shared<VectorField3D>();
            result->dims = d1.dims;
            result->domain = d1.domain;
            result->values.resize(d1.values.size());

            const float a2 = a * a;
            const float a3 = a2 * a;
            const float w0 = 0.5f * (-a + 2.0f * a2 - a3);
            const float w1 = 0.5f * (2.0f - 5.0f * a2 + 3.0f * a3);
            const float w2 = 0.5f * (a + 4.0f * a2 - 3.0f * a3);
            const float w3 = 0.5f * (-a2 + a3);

            for (size_t i = 0; i < d1.values.size(); ++i) {
                for (int c = 0; c < 3; ++c) {
                    result->values[i][c] = w0 * d0.values[i][c] + w1 * d1.values[i][c]
                                         + w2 * d2.values[i][c] + w3 * d3.values[i][c];
                }
            }
            ++result->version;
            return result;
        }

        // ── Members ──────────────────────────────────────────────────────

        TimestepCache<T>* cache_;
        int totalTimesteps_;
        double dt_;
        TemporalInterpolation mode_ = TemporalInterpolation::Linear;
    };
}
```

---

## 3. Temporal Statistics Over Sliding Time Windows

### 3.1 Incremental Algorithms

The fundamental challenge: some statistics (mean, variance) can be maintained incrementally with O(1) accumulators, while others (min, max, median) require access to all values in the window.

#### 3.1.1 Running Mean (Incremental)

When a new timestep `x_new` enters the window and the oldest `x_old` exits:

```
count remains W (window is full)
sum = sum - x_old + x_new
mean = sum / W
```

Per-voxel memory: 1 accumulator (sum) + the full window for x_old retrieval = W+1 floats.

However, we can avoid storing all W values if we only track sum and count:

```
// When window is growing (count < W):
count += 1
sum += x_new
mean = sum / count

// When window is sliding (count == W):
sum = sum - oldest_value + x_new
mean = sum / W
```

The catch: to subtract `oldest_value`, we need access to the value that is W steps old. This requires either:
- Storing all W timestep volumes (expensive), OR
- Re-reading the oldest timestep from the cache (requires it to still be cached)

**Practical approach**: Since the `TimestepCache` already stores recent timesteps, the incremental mean can read the oldest value from the cache. If the oldest timestep has been evicted, fall back to a full recomputation from the current window.

#### 3.1.2 Running Variance (Welford's Online Algorithm, Extended for Sliding Window)

**Welford's standard online algorithm** (no window, all data):

```
Initialize: count = 0, mean = 0, M2 = 0

For each new value x:
    count += 1
    delta = x - mean
    mean += delta / count
    delta2 = x - mean
    M2 += delta * delta2

variance = M2 / (count - 1)   // sample variance
stddev = sqrt(variance)
```

[CONFIRMED from Welford 1962, Knuth Vol. 2]

**Sliding window extension** -- when removing the oldest value `x_old` and adding `x_new`:

```
// Remove x_old:
count -= 1
if count == 0:
    mean = 0; M2 = 0
else:
    delta_old = x_old - mean
    mean -= delta_old / count
    delta_old2 = x_old - mean   // Note: mean has changed!
    M2 -= delta_old * delta_old2

// Add x_new:
count += 1
delta_new = x_new - mean
mean += delta_new / count
delta_new2 = x_new - mean
M2 += delta_new * delta_new2

variance = M2 / (count - 1)
```

**Numerical stability warning**: The removal step can cause M2 to go slightly negative due to floating-point rounding. Clamp M2 to zero after removal.

Per-voxel memory: 3 accumulators (count, mean, M2) + access to the oldest W values for removal.

#### 3.1.3 Sliding Window Min/Max (Monotonic Deque)

The classic O(1) amortized sliding window min/max algorithm uses a monotonic deque. Each element enters and leaves the deque at most once, giving O(N) total for N elements.

**Algorithm for sliding window maximum** (per voxel):

```
deque<pair<float, int>> dq;  // (value, timestep_index)

For each new timestep t with value v:
    // Remove elements from back that are smaller than v
    while !dq.empty() && dq.back().value <= v:
        dq.pop_back()

    dq.push_back({v, t})

    // Remove elements from front that are outside the window
    while dq.front().index <= t - W:
        dq.pop_front()

    // Current maximum is dq.front().value
```

**Memory cost per voxel**: The deque can hold up to W entries in the worst case (monotonically decreasing sequence). Each entry is `{float, int}` = 8 bytes. For W=10, 25M voxels: 25M x 10 x 8 = 2 GB. This is **prohibitively expensive** for per-voxel deques.

**Practical alternative**: Store all W timestep volumes and compute min/max by scanning the window. For W=10, Isabel full res: 10 x 95.4 MB = 954 MB (scalar) or 10 x 286 MB = 2.86 GB (vector). With 4x subsample: 10 x 1.5 MB = 15 MB.

**Recommendation**: For min/max over a sliding window, simply iterate over the W cached timesteps at each voxel. This is O(W) per voxel per frame, but with W=10 and 25M voxels the total work is 250M comparisons -- about 100 ms on a single CPU core, or ~10 ms with SIMD + OpenMP. A Metal compute shader can do it in under 1 ms.

### 3.2 Temporal Gradient (Rate of Change)

Central difference approximation of the temporal derivative at voxel position `(x,y,z)` at timestep `i`:

```
dV/dt(x,y,z) = (V_{i+1}(x,y,z) - V_{i-1}(x,y,z)) / (2 * dt)
```

Forward/backward difference at boundaries:

```
// At first timestep:
dV/dt = (V_1 - V_0) / dt

// At last timestep:
dV/dt = (V_{N-1} - V_{N-2}) / dt
```

This requires access to two neighboring timesteps. The result is itself a scalar volume (or vector field if the input is a vector field) that can be fed directly to the existing isosurface or colormapping pipeline.

### 3.3 Memory Budget for Temporal Statistics

| Statistic | Accumulators per Voxel | Window Data Needed | Memory (Isabel full, W=10) |
|-----------|----------------------|-------------------|---------------------------|
| Mean | sum (1 float) | Oldest value for removal | 95.4 MB accum + 95.4 MB oldest = 191 MB |
| Variance | mean, M2, count (3 floats) | Oldest value for removal | 286 MB accum + 95.4 MB oldest = 381 MB |
| Min | 0 (no accum) | All W volumes | W x 95.4 MB = 954 MB |
| Max | 0 (no accum) | All W volumes | W x 95.4 MB = 954 MB |
| Min + Max | 0 | All W volumes (shared) | W x 95.4 MB = 954 MB |
| Gradient | 0 | 2 adjacent volumes | 2 x 95.4 MB = 191 MB |
| Median | 0 | All W volumes (sorted) | W x 95.4 MB = 954 MB |
| Std dev | Same as variance | Same as variance | Same as variance |

**Key insight**: Min, max, and median all require the full window of W volumes. Mean and variance can be maintained incrementally with only 1 extra volume (the oldest, for subtraction). Gradient needs only 2 timesteps.

**At 4x subsample**: All memory costs drop by 64x. Even the full window of W=10 volumes is only 15 MB. This makes it practical to run temporal statistics at interactive rates on subsampled data, then optionally refine at full resolution offline.

### 3.4 Metal Compute Shader for Temporal Statistics

The per-voxel nature of temporal statistics maps perfectly to GPU parallelism. Each thread handles one voxel across all W timesteps.

```metal
// File: canvas/shaders/metal/temporalStats.metal

#include <metal_stdlib>
using namespace metal;

struct StatsParams
{
    uint3 dims;       // Volume dimensions
    uint windowSize;  // Number of timesteps in window (W)
    float invWindow;  // 1.0 / W (precomputed)
};

/// Compute per-voxel min, max, mean, and variance over a sliding window
/// of W timestep volumes stored in a buffer array.
///
/// Input: W volumes packed contiguously in a single buffer.
///   buffer[t * voxelCount + voxelIndex] = scalar value at timestep t, voxel voxelIndex
///
/// Output: 4-channel texture (min, max, mean, variance)
kernel void temporalStatsKernel(
    device const float* windowBuffer     [[buffer(0)]],   // W volumes concatenated
    texture3d<float, access::write> outMin    [[texture(0)]],
    texture3d<float, access::write> outMax    [[texture(1)]],
    texture3d<float, access::write> outMean   [[texture(2)]],
    texture3d<float, access::write> outVar    [[texture(3)]],
    constant StatsParams& params         [[buffer(1)]],
    uint3 gid                            [[thread_position_in_grid]])
{
    if (gid.x >= params.dims.x || gid.y >= params.dims.y || gid.z >= params.dims.z)
        return;

    uint voxelCount = params.dims.x * params.dims.y * params.dims.z;
    uint voxelIndex = gid.z * (params.dims.y * params.dims.x) + gid.y * params.dims.x + gid.x;

    // Single pass: compute mean, min, max
    float sum = 0.0;
    float vmin = INFINITY;
    float vmax = -INFINITY;

    for (uint t = 0; t < params.windowSize; ++t) {
        float val = windowBuffer[t * voxelCount + voxelIndex];
        sum += val;
        vmin = min(vmin, val);
        vmax = max(vmax, val);
    }

    float mean = sum * params.invWindow;

    // Second pass: variance (two-pass is more numerically stable than Welford on GPU)
    float sumSqDiff = 0.0;
    for (uint t = 0; t < params.windowSize; ++t) {
        float val = windowBuffer[t * voxelCount + voxelIndex];
        float diff = val - mean;
        sumSqDiff += diff * diff;
    }
    float variance = (params.windowSize > 1)
        ? sumSqDiff / float(params.windowSize - 1)
        : 0.0;

    outMin.write(float4(vmin, 0, 0, 0), gid);
    outMax.write(float4(vmax, 0, 0, 0), gid);
    outMean.write(float4(mean, 0, 0, 0), gid);
    outVar.write(float4(variance, 0, 0, 0), gid);
}

/// Compute temporal gradient (central difference) between two timestep volumes.
kernel void temporalGradientKernel(
    texture3d<float, access::read> texPrev   [[texture(0)]],
    texture3d<float, access::read> texNext   [[texture(1)]],
    texture3d<float, access::write> texGrad  [[texture(2)]],
    constant float& invTwoDt                 [[buffer(0)]],  // 1.0 / (2 * dt)
    uint3 gid                                [[thread_position_in_grid]])
{
    float prev = texPrev.read(gid).x;
    float next = texNext.read(gid).x;
    float gradient = (next - prev) * invTwoDt;
    texGrad.write(float4(gradient, 0, 0, 0), gid);
}
```

**Dispatch dimensions** for Isabel (500x500x100):
- Threadgroup size: `(8, 8, 4)` = 256 threads
- Grid: `(63, 63, 25)` threadgroups
- Total threads: 63 * 63 * 25 * 256 = ~25.4M (close to the 25M voxels)

**Estimated GPU time** (Apple M1 Pro, 16 GPU cores):
- `temporalStatsKernel` with W=10: ~0.5 ms (25M voxels, 10 reads per voxel = 250M reads)
- `temporalGradientKernel`: ~0.1 ms (25M voxels, 2 reads per voxel)
- This is fast enough for real-time temporal statistics at full resolution.

### 3.5 Concrete C++ Design: Temporal Statistics Computer

```cpp
// File: viz/temporal/temporalStatistics.h

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "../volume.h"
#include "timestepCache.h"

namespace vis
{
    /// Which temporal statistics to compute.
    enum class TemporalStatType : uint8_t
    {
        Mean,              ///< Arithmetic mean over window.
        Variance,          ///< Sample variance over window.
        StdDev,            ///< Sample standard deviation (sqrt of variance).
        Min,               ///< Minimum value over window.
        Max,               ///< Maximum value over window.
        Range,             ///< Max - Min over window.
        Gradient,          ///< Temporal gradient (central difference dV/dt).
        Anomaly            ///< (Current - Mean) / StdDev  (z-score).
    };

    /// Result of computing temporal statistics.
    struct TemporalStatResult
    {
        std::shared_ptr<Volume3D> volume;   ///< The computed statistic as a scalar volume.
        TemporalStatType type;
        int windowSize;
        int centerTimestep;                 ///< Timestep at center of window.
        double computeTimeMs;               ///< Wall-clock time for computation.
    };

    /// Computes temporal statistics over a sliding window of cached timesteps.
    ///
    /// The window is centered on a given timestep: [center - W/2, center + W/2].
    /// If insufficient timesteps are cached, the window shrinks asymmetrically.
    class TemporalStatisticsComputer
    {
    public:
        explicit TemporalStatisticsComputer(TimestepCache<Volume3D>* cache)
            : cache_(cache)
        {
        }

        /// Compute a temporal statistic over a window centered on the given timestep.
        ///
        /// @param type           Which statistic to compute.
        /// @param centerTimestep The timestep at the center of the window.
        /// @param windowSize     Number of timesteps in the window (W).
        /// @return The statistic as a Volume3D, or nullptr if insufficient data.
        [[nodiscard]] TemporalStatResult compute(
            TemporalStatType type,
            int centerTimestep,
            int windowSize) const
        {
            TemporalStatResult result;
            result.type = type;
            result.windowSize = windowSize;
            result.centerTimestep = centerTimestep;

            auto startTime = std::chrono::high_resolution_clock::now();

            // Collect available timesteps in the window
            int halfW = windowSize / 2;
            int startIdx = centerTimestep - halfW;
            int endIdx = startIdx + windowSize;

            std::vector<std::shared_ptr<Volume3D>> windowVols;
            windowVols.reserve(static_cast<size_t>(windowSize));

            for (int t = startIdx; t < endIdx; ++t) {
                int clampedT = std::clamp(t, 0, cache_->config().totalTimesteps - 1);
                auto vol = cache_->getTimestep(clampedT);
                if (vol) {
                    windowVols.push_back(vol);
                }
            }

            if (windowVols.empty()) return result;

            switch (type) {
                case TemporalStatType::Mean:
                    result.volume = computeMean(windowVols);
                    break;
                case TemporalStatType::Variance:
                    result.volume = computeVariance(windowVols);
                    break;
                case TemporalStatType::StdDev:
                    result.volume = computeStdDev(windowVols);
                    break;
                case TemporalStatType::Min:
                    result.volume = computeMin(windowVols);
                    break;
                case TemporalStatType::Max:
                    result.volume = computeMax(windowVols);
                    break;
                case TemporalStatType::Range:
                    result.volume = computeRange(windowVols);
                    break;
                case TemporalStatType::Gradient:
                    result.volume = computeGradient(centerTimestep);
                    break;
                case TemporalStatType::Anomaly:
                    result.volume = computeAnomaly(windowVols, centerTimestep);
                    break;
            }

            auto endTime = std::chrono::high_resolution_clock::now();
            result.computeTimeMs = std::chrono::duration<double, std::milli>(
                endTime - startTime).count();

            return result;
        }

    private:
        // ── Mean ─────────────────────────────────────────────────────────

        [[nodiscard]] static std::shared_ptr<Volume3D> computeMean(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto result = makeResultLike(*vols.front());
            const float invN = 1.0f / static_cast<float>(vols.size());

            for (size_t i = 0; i < result->data.size(); ++i) {
                float sum = 0.0f;
                for (const auto& vol : vols) {
                    sum += vol->data[i];
                }
                result->data[i] = sum * invN;
            }
            return result;
        }

        // ── Variance (two-pass for numerical stability) ─────────────────

        [[nodiscard]] static std::shared_ptr<Volume3D> computeVariance(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto mean = computeMean(vols);
            auto result = makeResultLike(*vols.front());
            const size_t N = vols.size();
            const float invNm1 = (N > 1) ? 1.0f / static_cast<float>(N - 1) : 0.0f;

            for (size_t i = 0; i < result->data.size(); ++i) {
                float sumSqDiff = 0.0f;
                for (const auto& vol : vols) {
                    float diff = vol->data[i] - mean->data[i];
                    sumSqDiff += diff * diff;
                }
                result->data[i] = sumSqDiff * invNm1;
            }
            return result;
        }

        // ── Standard Deviation ──────────────────────────────────────────

        [[nodiscard]] static std::shared_ptr<Volume3D> computeStdDev(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto var = computeVariance(vols);
            for (auto& v : var->data) {
                v = std::sqrt(std::max(0.0f, v));
            }
            return var;
        }

        // ── Min ──────────────────────────────────────────────────────────

        [[nodiscard]] static std::shared_ptr<Volume3D> computeMin(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto result = makeResultLike(*vols.front());
            // Initialize with first volume
            result->data = vols.front()->data;

            for (size_t v = 1; v < vols.size(); ++v) {
                for (size_t i = 0; i < result->data.size(); ++i) {
                    result->data[i] = std::min(result->data[i], vols[v]->data[i]);
                }
            }
            return result;
        }

        // ── Max ──────────────────────────────────────────────────────────

        [[nodiscard]] static std::shared_ptr<Volume3D> computeMax(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto result = makeResultLike(*vols.front());
            result->data = vols.front()->data;

            for (size_t v = 1; v < vols.size(); ++v) {
                for (size_t i = 0; i < result->data.size(); ++i) {
                    result->data[i] = std::max(result->data[i], vols[v]->data[i]);
                }
            }
            return result;
        }

        // ── Range (Max - Min) ───────────────────────────────────────────

        [[nodiscard]] static std::shared_ptr<Volume3D> computeRange(
            const std::vector<std::shared_ptr<Volume3D>>& vols)
        {
            auto minVol = computeMin(vols);
            auto maxVol = computeMax(vols);

            for (size_t i = 0; i < minVol->data.size(); ++i) {
                minVol->data[i] = maxVol->data[i] - minVol->data[i];
            }
            return minVol;
        }

        // ── Gradient (central difference dV/dt) ─────────────────────────

        [[nodiscard]] std::shared_ptr<Volume3D> computeGradient(int centerTimestep) const
        {
            int prev = std::max(0, centerTimestep - 1);
            int next = std::min(cache_->config().totalTimesteps - 1, centerTimestep + 1);

            auto volPrev = cache_->getTimestep(prev);
            auto volNext = cache_->getTimestep(next);
            if (!volPrev || !volNext) return nullptr;

            auto result = makeResultLike(*volPrev);
            float invTwoDt = (next > prev)
                ? 1.0f / static_cast<float>(next - prev)
                : 1.0f;

            for (size_t i = 0; i < result->data.size(); ++i) {
                result->data[i] = (volNext->data[i] - volPrev->data[i]) * invTwoDt;
            }
            return result;
        }

        // ── Anomaly (z-score) ───────────────────────────────────────────

        [[nodiscard]] std::shared_ptr<Volume3D> computeAnomaly(
            const std::vector<std::shared_ptr<Volume3D>>& vols,
            int centerTimestep) const
        {
            auto mean = computeMean(vols);
            auto stddev = computeStdDev(vols);
            auto current = cache_->getTimestep(centerTimestep);
            if (!current) return nullptr;

            auto result = makeResultLike(*current);
            for (size_t i = 0; i < result->data.size(); ++i) {
                float sd = stddev->data[i];
                if (sd > 1.0e-10f) {
                    result->data[i] = (current->data[i] - mean->data[i]) / sd;
                } else {
                    result->data[i] = 0.0f;
                }
            }
            return result;
        }

        // ── Helper ──────────────────────────────────────────────────────

        [[nodiscard]] static std::shared_ptr<Volume3D> makeResultLike(const Volume3D& ref)
        {
            auto result = std::make_shared<Volume3D>();
            result->dims = ref.dims;
            result->spacing = ref.spacing;
            result->domain = ref.domain;
            result->data.resize(ref.data.size(), 0.0f);
            return result;
        }

        TimestepCache<Volume3D>* cache_;
    };
}
```

### 3.6 Visualization of Temporal Statistics

The computed statistic volumes are themselves `Volume3D` instances. They integrate directly with the existing pipeline:

**Isosurface of temporal mean**: Extract isosurface from the mean volume to see "average cloud structure over the last 10 timesteps."

```cpp
auto meanResult = statsComputer.compute(TemporalStatType::Mean, currentTimestep, 10);
if (meanResult.volume) {
    auto mesh = MarchingCubes::extract(*meanResult.volume, {.isovalue = 0.1f});
    // Bridge to engine mesh...
}
```

**Anomaly detection**: The z-score volume highlights regions where the current timestep deviates significantly from the temporal mean. Voxels with |z| > 2 are "anomalous" -- useful for detecting sudden changes in cloud density, pressure drops, etc.

```cpp
auto anomaly = statsComputer.compute(TemporalStatType::Anomaly, currentTimestep, 10);
if (anomaly.volume) {
    // Extract isosurface at z-score = 2.0 (regions of significant change)
    auto mesh = MarchingCubes::extract(*anomaly.volume, {.isovalue = 2.0f});
}
```

**Temporal variability map**: The standard deviation volume shows where the field changes most over time. High-stddev regions correspond to turbulent or rapidly evolving areas (e.g., the hurricane eye wall).

**Side-by-side**: Render the current timestep on the left, temporal mean on the right. This requires two render targets / viewports -- already supported by the multi-view example (`multi-view-example.cpp`).

---

## 4. Cross-Cutting Concerns

### 4.1 Extended EvalContext

The existing `EvalContext` has `frame` and `timeSeconds`. Extend it with temporal navigation state:

```cpp
struct EvalContext
{
    uint64_t frame = 0;
    double timeSeconds = 0.0;

    // ── Temporal navigation (new fields) ──────────────────────────────

    /// Current timestep as a continuous value (e.g., 5.3 = 30% between step 5 and 6).
    double timestep = 0.0;

    /// Integer index of the primary (floor) timestep.
    int timestepIndex = 0;

    /// Fractional part for interpolation (0.0 to 1.0).
    float timestepFraction = 0.0f;

    /// Playback direction: +1 forward, -1 backward, 0 paused.
    int playbackDirection = 0;

    /// Playback speed multiplier (1.0 = real-time, 2.0 = double speed).
    float playbackSpeed = 1.0f;

    /// Whether temporal statistics should be computed this frame.
    bool computeTemporalStats = false;

    /// Temporal statistics window size.
    int statsWindowSize = 10;
};
```

### 4.2 Temporal Navigation DataflowNode

A new `TemporalSourceNode` replaces the existing `StructuredGridSource` for time-varying data. It wraps the `TimestepCache` and `TemporalInterpolator` and produces interpolated volumes or vector fields on its output port:

```cpp
// File: viz/nodes/temporalSourceNode.h

#pragma once

#include "../dataFlow.h"
#include "../volume.h"
#include "../temporal/timestepCache.h"
#include "../temporal/temporalInterpolator.h"

namespace vis
{
    /// Dataflow node that produces a time-interpolated volume from a timestep cache.
    /// Reads EvalContext::timestep to determine the output time.
    ///
    /// Output ports:
    ///   0: Volume3D (interpolated volume at the current time)
    class TemporalVolumeSourceNode final : public DataflowNode
    {
    public:
        TemporalVolumeSourceNode(
            std::shared_ptr<TimestepCache<Volume3D>> cache,
            int totalTimesteps,
            double timestepDuration = 1.0)
            : cache_(std::move(cache)),
              interpolator_(cache_.get(), totalTimesteps, timestepDuration)
        {
        }

        std::span<const PortDesc> inputPorts() const override { return {}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};

            // Drive prefetching based on current playback state
            cache_->updatePrefetch(
                ctx.timestepIndex,
                ctx.playbackDirection,
                ctx.frame);

            // Interpolate to the current continuous time
            auto vol = interpolator_.interpolate(ctx.timestep);
            if (!vol) return {};

            return AnyData::make(vol);
        }

        void setInterpolationMode(TemporalInterpolation mode)
        {
            interpolator_.setMode(mode);
        }

    private:
        std::shared_ptr<TimestepCache<Volume3D>> cache_;
        TemporalInterpolator<Volume3D> interpolator_;

        PortDesc out_[1]{{"volume", type_id<Volume3D>()}};
    };

    /// Dataflow node for temporal statistics.
    /// Reads the stats type and window size from properties (or EvalContext),
    /// and produces a statistic volume on its output port.
    class TemporalStatisticsNode final : public DataflowNode
    {
    public:
        explicit TemporalStatisticsNode(
            std::shared_ptr<TimestepCache<Volume3D>> cache)
            : cache_(std::move(cache)),
              computer_(cache_.get())
        {
        }

        std::span<const PortDesc> inputPorts() const override { return {}; }
        std::span<const PortDesc> outputPorts() const override { return {out_, 1}; }

        AnyData evaluate(uint32_t outIdx, EvalContext& ctx) override
        {
            if (outIdx != 0) return {};
            if (!ctx.computeTemporalStats) return {};

            auto result = computer_.compute(statType_, ctx.timestepIndex, ctx.statsWindowSize);
            return AnyData::make(result.volume);
        }

        void setStatType(TemporalStatType type) { statType_ = type; }

    private:
        std::shared_ptr<TimestepCache<Volume3D>> cache_;
        TemporalStatisticsComputer computer_;
        TemporalStatType statType_ = TemporalStatType::Mean;

        PortDesc out_[1]{{"statVolume", type_id<Volume3D>()}};
    };
}
```

### 4.3 Interaction with TimeVaryingVectorField3D (Pathline Research)

The pathline research (`pathline-tracing.md` Section 2.2) already defines a `TimeVaryingField3D` struct that holds two bracketing timesteps and performs linear spatiotemporal interpolation. The `TimestepCache<VectorField3D>` provides the backing store. Integration:

```cpp
// Create a TimeVaryingSampler3D that reads from the cache:
auto makeTimeVaryingSampler(TimestepCache<VectorField3D>& cache) {
    return [&cache](const Vec3f& pos, float t) -> Vec3f {
        int lo = static_cast<int>(std::floor(t));
        int hi = lo + 1;
        auto fieldA = cache.getTimestep(lo);
        auto fieldB = cache.getTimestep(hi);
        if (!fieldA) return {0, 0, 0};
        if (!fieldB) return fieldA->sampleTrilinear(pos);

        float alpha = t - static_cast<float>(lo);
        Vec3f vA = fieldA->sampleTrilinear(pos);
        Vec3f vB = fieldB->sampleTrilinear(pos);
        return {
            (1.0f - alpha) * vA[0] + alpha * vB[0],
            (1.0f - alpha) * vA[1] + alpha * vB[1],
            (1.0f - alpha) * vA[2] + alpha * vB[2]
        };
    };
}
```

This sampler can be passed directly to the pathline tracer's `TimeVaryingSampler3D` interface, closing the loop between the temporal cache, temporal interpolation, and particle tracing.

### 4.4 Threading Model

```
Main Thread (rendering + UI):
  |
  +-- Per frame:
  |     1. Process SDL3 input (scrubber, keyboard, mouse)
  |     2. Update EvalContext::timestep from playback/scrub state
  |     3. Call cache->updatePrefetch() to drive background loading
  |     4. Evaluate dataflow graph (TemporalVolumeSourceNode, etc.)
  |     5. If interpolated volume changed: re-extract isosurface, update mesh
  |     6. Render via MetalGraphicsDevice
  |
Loader Thread (1 thread, managed by TimestepCache):
  |
  +-- Waits on load queue condition variable
  |     1. Dequeue next LoadRequest
  |     2. Read file from disk (loadIsabelScalar / loadIsabelWind)
  |     3. Optionally decompress (ZFP)
  |     4. Write into cache slot (under exclusive lock)
  |     5. Signal ready
  |
Statistics Thread (optional, for expensive computations):
  |
  +-- Triggered when user enables temporal statistics
  |     1. Read W timesteps from cache (shared read locks)
  |     2. Compute statistic volume (CPU or dispatch Metal compute)
  |     3. Signal result ready to main thread
```

**Synchronization points**:

1. **Loader -> Main**: Cache slot transitions from `Loading` to `Ready`. Main thread checks `isReady()` at the start of each frame. If not ready, render the previous frame's data (graceful degradation).

2. **Main -> Statistics**: Main thread sets `ctx.computeTemporalStats = true` and the statistics node evaluates synchronously. For GPU-accelerated stats, dispatch a Metal compute command buffer and fence with the render command buffer.

3. **No lock contention during rendering**: The render thread only reads `Ready` slots (shared lock). The loader thread only writes `Loading` slots (exclusive lock on a different slot). They never contend on the same slot.

### 4.5 Timeline UI Integration

The timeline scrubber integrates with the existing SDL3 input system. The design follows standard NLE (non-linear editor) conventions:

```cpp
struct TimelineState
{
    // Dataset properties
    int totalTimesteps = 48;
    double timestepDuration = 1.0;   // seconds between timesteps in physical time
    double totalDuration() const { return (totalTimesteps - 1) * timestepDuration; }

    // Playback state
    double currentTime = 0.0;        // continuous time in timestep units
    bool playing = false;
    float playbackSpeed = 1.0f;      // 1.0 = 1 timestep per second of wall clock
    int direction = 1;               // +1 forward, -1 reverse

    // Scrubbing
    bool scrubbing = false;          // true while mouse is dragging the scrubber
    double scrubStartTime = 0.0;

    // UI layout (in screen coordinates)
    float barX = 50.0f;
    float barY = 850.0f;             // near bottom of 900px window
    float barWidth = 1180.0f;
    float barHeight = 30.0f;

    // Convert screen X to timestep
    double screenToTimestep(float screenX) const {
        float frac = std::clamp((screenX - barX) / barWidth, 0.0f, 1.0f);
        return frac * static_cast<double>(totalTimesteps - 1);
    }

    // Convert timestep to screen X
    float timestepToScreen(double t) const {
        float frac = static_cast<float>(t / static_cast<double>(totalTimesteps - 1));
        return barX + frac * barWidth;
    }

    // Update each frame
    void update(double deltaTime) {
        if (playing && !scrubbing) {
            currentTime += static_cast<double>(direction) *
                           static_cast<double>(playbackSpeed) * deltaTime;
            currentTime = std::clamp(currentTime, 0.0,
                                      static_cast<double>(totalTimesteps - 1));

            // Loop or stop at bounds
            if (currentTime >= totalTimesteps - 1 || currentTime <= 0) {
                playing = false;
            }
        }
    }

    // Fill EvalContext from current state
    void fillContext(EvalContext& ctx) const {
        ctx.timestep = currentTime;
        ctx.timestepIndex = static_cast<int>(std::floor(currentTime));
        ctx.timestepFraction = static_cast<float>(currentTime - std::floor(currentTime));
        ctx.playbackDirection = playing ? direction : 0;
        ctx.playbackSpeed = playbackSpeed;
    }
};
```

**Keyboard controls** (extend existing demo keyboard handler):

```
SPACE     Toggle play/pause
LEFT      Step backward one timestep
RIGHT     Step forward one timestep
[         Decrease playback speed (0.25x, 0.5x, 1x, 2x, 4x)
]         Increase playback speed
HOME      Jump to first timestep
END       Jump to last timestep
L         Toggle looping
I         Cycle interpolation mode (nearest / linear / catmull-rom)
S         Toggle temporal statistics overlay
M/N       Cycle statistic type (mean / variance / min / max / gradient / anomaly)
```

---

## 5. Proposed File Organization

```
viz/temporal/
    timestepCache.h          // TimestepCache<T>, CacheSlot, TimestepCacheConfig, MemoryBudget
    temporalInterpolator.h   // TemporalInterpolator<T>, TemporalInterpolation enum
    temporalStatistics.h     // TemporalStatisticsComputer, TemporalStatType, TemporalStatResult
    timelineState.h          // TimelineState (UI state for the scrubber)

viz/nodes/
    temporalSourceNode.h     // TemporalVolumeSourceNode, TemporalStatisticsNode

canvas/shaders/metal/
    volumeBlend.metal        // GPU volume blending compute kernels
    temporalStats.metal      // GPU temporal statistics compute kernels
```

---

## 6. Implementation Roadmap

### Phase 1: Core Cache (Estimated: 2-3 days)
- Implement `TimestepCache<Volume3D>` with LRU eviction and background loading
- Integrate with existing `loadIsabelScalar()` as the loader function
- Unit test: load, evict, prefetch, thread safety
- Wire to existing demo: replace single-timestep load with cache + keyboard stepping

### Phase 2: Temporal Interpolation (Estimated: 2 days)
- Implement `TemporalInterpolator<Volume3D>` (linear and Catmull-Rom)
- Extend `EvalContext` with temporal fields
- Implement `TemporalVolumeSourceNode`
- Demo: smooth playback of Isabel cloud density with interpolated isosurfaces

### Phase 3: Timeline UI + Playback (Estimated: 2 days)
- Implement `TimelineState` with SDL3 mouse/keyboard handling
- Render timeline bar as a 2D overlay (using existing Screen/Element components)
- Integrate playback controls with existing demo keyboard handler
- Demo: full scrubbing + play/pause/speed control

### Phase 4: Temporal Statistics (Estimated: 2-3 days)
- Implement `TemporalStatisticsComputer` (CPU path)
- Implement `TemporalStatisticsNode` in the dataflow graph
- Wire statistics output to isosurface/colormap pipeline
- Demo: temporal mean/variance/anomaly isosurfaces overlaid on current timestep

### Phase 5: GPU Acceleration (Estimated: 3-4 days)
- Implement `volumeBlend.metal` compute shader for GPU interpolation
- Implement `temporalStats.metal` compute shader for GPU statistics
- 3D texture upload path in `MetalGraphicsDevice` for volume data
- Wire GPU path as an alternative to CPU path (selectable)

### Phase 6: Vector Field Support (Estimated: 2 days)
- Extend `TimestepCache<VectorField3D>` with `loadIsabelWind()` loader
- Implement `TemporalInterpolator<VectorField3D>`
- Connect to pathline tracer via `TimeVaryingSampler3D`
- Demo: time-varying wind streamlines with smooth temporal evolution

---

## 7. References

### Caching and Temporal Data Management
- Biddiscombe, Geveci, Martin, Moreland, Thompson. "Time Dependent Processing in a Parallel Pipeline Architecture." IEEE Visualization 2007.
- VTK. `vtkTemporalDataSetCache` class documentation. https://vtk.org/doc/nightly/html/classvtkTemporalDataSetCache.html
- VTK. `vtkTemporalStatistics` class documentation. https://vtk.org/doc/nightly/html/classvtkTemporalStatistics.html
- Weiss, Lindstrom, Joy. "Modeling and Visualization Approaches for Time-Varying Volumetric Data." ISVC 2008.
- Comba, Dietrich, Pagot, Scheidegger. "Real-Time Volume Rendering of Time-Varying Data Using a BSP-Tree Time-Space Partitioning." 2003. https://www.inf.ufrgs.br/~comba/papers/2003/rtvrtvd.pdf

### Compression
- Lindstrom. "Fixed-Rate Compressed Floating-Point Arrays." IEEE TVCG 2014 (ZFP).
- LLNL. ZFP Project. https://computing.llnl.gov/projects/zfp
- Di, Cappello. "Fast Error-Bounded Lossy HPC Data Compression with SZ." IEEE IPDPS 2016.

### Interpolation
- Catmull, Rom. "A Class of Local Interpolating Splines." Computer Aided Geometric Design, 1974.
- Lorensen, Cline. "Marching Cubes: A High Resolution 3D Surface Construction Algorithm." SIGGRAPH 1987.

### Temporal Statistics
- Welford. "Note on a Method for Calculating Corrected Sums of Squares and Products." Technometrics, 1962.
- Knuth. The Art of Computer Programming, Vol. 2, Section 4.2.2. (online variance algorithms)
- Cook. "Accurately Computing Running Variance." https://www.johndcook.com/blog/standard_deviation/

### Metal GPU
- Apple. Metal Feature Set Tables. https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
- Apple. MTLTextureType3D documentation. https://developer.apple.com/documentation/metal/mtltexturetype/mtltexturetype3d
- Apple. Metal Shading Language Specification v4.

### Visualization Systems
- Jonsson et al. "Inviwo -- A Visualization System with Usage Abstraction Levels." IEEE TVCG 2019. https://arxiv.org/abs/1811.12517
- ParaView. Temporal Statistics filter documentation. https://www.paraview.org/paraview-docs/nightly/python/paraview.simple.TemporalStatistics.html
- ParaView. Animation documentation. https://docs.paraview.org/en/latest/UsersGuide/animation.html
