# Triple-Buffered Texture Streaming on Apple Metal

## Research for Intraoperative Medical Visualization

**Date**: 2026-02-23
**Context**: Real-time endoscope video + overlaid 3D simulation data on macOS with Apple Silicon (M1/M2/M3)
**Engine**: visutwin-canvas, C++ with metal-cpp
**Resolution target**: Up to 4K (3840x2160) at 30-60 fps

---

## 1. Triple-Buffered Texture Streaming Architecture

### 1.1 The Write / Ready / Read Rotation

The fundamental pattern uses three `MTL::Texture` instances representing distinct lifecycle states:

| Slot | State | Owner | Description |
|------|-------|-------|-------------|
| Write | CPU-owned | Producer thread | CPU actively writes new pixel data into this texture |
| Ready | Transitional | Neither (or both) | Most recent completed frame, waiting for GPU to pick it up |
| Read | GPU-owned | Render thread | GPU reads from this texture during the current render pass |

The rotation works as follows:

```
Frame N:   [Write: T0]  [Ready: T2]  [Read: T1]
Frame N+1: [Write: T1]  [Ready: T0]  [Read: T2]
Frame N+2: [Write: T2]  [Ready: T1]  [Read: T0]
```

**Critical invariant**: The CPU never writes to a texture the GPU is currently reading. The "Ready" slot acts as a decoupling buffer between producer and consumer.

### 1.2 C++ Implementation Pattern (metal-cpp)

```cpp
#include <Metal/Metal.hpp>
#include <array>
#include <atomic>
#include <dispatch/dispatch.h>

class TripleBufferedTextureStream {
public:
    static constexpr int kNumBuffers = 3;

    TripleBufferedTextureStream(MTL::Device* device,
                                 uint32_t width, uint32_t height,
                                 MTL::PixelFormat format = MTL::PixelFormatBGRA8Unorm)
        : _device(device), _width(width), _height(height), _format(format)
    {
        auto* desc = MTL::TextureDescriptor::texture2DDescriptor(
            format, width, height, /*mipmapped=*/false);

        // On Apple Silicon unified memory: StorageModeShared allows
        // zero-copy CPU writes that are immediately visible to GPU.
        // No blit needed.
        desc->setStorageMode(MTL::StorageModeShared);
        desc->setUsage(MTL::TextureUsageShaderRead);

        // IMPORTANT: Set cpuCacheMode to WriteCombined for write-only
        // CPU access. This bypasses CPU cache and streams directly to
        // unified memory, improving write throughput significantly.
        desc->setCpuCacheMode(MTL::CPUCacheModeWriteCombined);

        for (int i = 0; i < kNumBuffers; ++i) {
            _textures[i] = device->newTexture(desc);
            _textures[i]->setLabel(
                NS::String::string(
                    ("StreamTex_" + std::to_string(i)).c_str(),
                    NS::UTF8StringEncoding));
        }
        desc->release();

        _writeIndex.store(0);
        _readyIndex.store(1);
        _readIndex.store(2);
    }

    ~TripleBufferedTextureStream() {
        for (auto& tex : _textures) {
            if (tex) { tex->release(); tex = nullptr; }
        }
    }

    /// Called by the producer thread after writing pixel data into
    /// the write texture. Atomically swaps write and ready slots.
    void publishFrame() {
        int oldWrite = _writeIndex.load(std::memory_order_acquire);
        int oldReady = _readyIndex.load(std::memory_order_acquire);
        _readyIndex.store(oldWrite, std::memory_order_release);
        _writeIndex.store(oldReady, std::memory_order_release);
    }

    /// Called by the render thread before encoding draw commands.
    /// Atomically swaps ready and read slots, returning the texture
    /// the GPU should sample from.
    MTL::Texture* acquireReadTexture() {
        int oldReady = _readyIndex.load(std::memory_order_acquire);
        int oldRead = _readIndex.load(std::memory_order_acquire);
        _readIndex.store(oldReady, std::memory_order_release);
        _readyIndex.store(oldRead, std::memory_order_release);
        return _textures[_readIndex.load(std::memory_order_acquire)];
    }

    /// Returns the texture the CPU should write into.
    MTL::Texture* writeTexture() const {
        return _textures[_writeIndex.load(std::memory_order_acquire)];
    }

    uint32_t width() const { return _width; }
    uint32_t height() const { return _height; }

private:
    MTL::Device* _device;
    uint32_t _width, _height;
    MTL::PixelFormat _format;

    std::array<MTL::Texture*, kNumBuffers> _textures{};

    // Atomic indices for lock-free producer-consumer rotation.
    // Only the producer calls publishFrame(), only the consumer
    // calls acquireReadTexture(). The ready slot is the handoff.
    std::atomic<int> _writeIndex;
    std::atomic<int> _readyIndex;
    std::atomic<int> _readIndex;
};
```

**Thread safety note**: The above pattern assumes a single producer and single consumer. If the producer and consumer are on different threads, the atomic operations ensure correctness without locks. For multiple producers, a mutex around `publishFrame()` would be required.

### 1.3 Apple's Recommended Pattern (Metal Best Practices Guide)

Apple's canonical triple buffering pattern for dynamic data uses `dispatch_semaphore_t` with initial count 3 [Apple Metal Best Practices: Triple Buffering]:

```cpp
static constexpr int kMaxInflightFrames = 3;
dispatch_semaphore_t frameSemaphore = dispatch_semaphore_create(kMaxInflightFrames);
int frameIndex = 0;

// --- Frame start (CPU side) ---
dispatch_semaphore_wait(frameSemaphore, DISPATCH_TIME_FOREVER);
frameIndex = (frameIndex + 1) % kMaxInflightFrames;

// Write to textures[frameIndex] ...

// --- Frame end (GPU side) ---
dispatch_semaphore_t sem = frameSemaphore;
commandBuffer->addCompletedHandler(^(MTL::CommandBuffer*) {
    dispatch_semaphore_signal(sem);
});
commandBuffer->commit();
```

**Existing engine implementation**: The visutwin-canvas engine already implements this pattern in `MetalUniformRingBuffer` (see `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/engine/platform/graphics/metal/metalUniformRingBuffer.h`), which uses `dispatch_semaphore_create(3)` with `beginFrame()`/`endFrame()` lifecycle. The texture streaming system should follow the same pattern for consistency.

---

## 2. CPU-to-GPU Texture Upload Without Stalling

### 2.1 Storage Mode Decision Matrix for Apple Silicon

On Apple Silicon, the unified memory architecture fundamentally changes the storage mode calculus compared to discrete GPU systems.

| Storage Mode | CPU Access | GPU Access | Blit Required | Apple Silicon Behavior |
|-------------|------------|------------|---------------|----------------------|
| **Shared** | Direct read/write | Direct read/write | No | CPU and GPU access same physical memory. No copy. |
| **Managed** | Direct read/write | Direct read/write | Sync required | macOS API; driver optimizes for unified memory internally |
| **Private** | None | Direct read/write | Yes (CPU->buffer->blit->texture) | GPU-only; lossless compression enabled by default |
| **Memoryless** | None | Tile memory only | N/A | On-chip only; not applicable to streaming |

**Key insight from WWDC 2020 (Optimize Metal Performance for Apple Silicon Macs)**: On Apple Silicon, blitting for the sake of residence is no longer needed since memory is shared. Leaving blit copies from discrete GPU code results in wasted system memory bandwidth, less GPU time for actual processing, and scheduling overhead.

### 2.2 Recommendation: StorageModeShared + WriteCombined for Streaming

For real-time texture streaming on Apple Silicon, the optimal path is:

```
CPU writes pixel data -> StorageModeShared texture -> GPU reads directly
```

No staging buffer. No blit. No intermediate copy.

**Why this works on Apple Silicon**:
- Unified memory means the physical memory backing a `StorageModeShared` texture is the same memory the GPU reads from.
- `replaceRegion()` on a Shared texture performs a `memcpy` into the texture's backing store, which is already GPU-accessible.
- The `CPUCacheModeWriteCombined` flag bypasses CPU caches for write-only patterns, improving throughput for streaming writes.

**When to use Private + blit instead**:
- When the GPU reads the same texture data many times across multiple frames (e.g., static scene textures).
- Private textures benefit from lossless compression (transparent to shaders), reducing memory bandwidth on GPU reads.
- For streaming video textures that change every frame, the compression/decompression overhead negates the benefit.

### 2.3 replaceRegion vs Staging Buffer + Blit

| Approach | Steps | Latency | Throughput | Best For |
|----------|-------|---------|------------|----------|
| `replaceRegion()` on Shared | 1: memcpy | Low | High (Apple Silicon) | Streaming, per-frame updates |
| Staging MTL::Buffer + Blit | 3: fill buffer -> encode blit -> GPU executes | Higher | Equivalent (Apple Silicon) | Static data, Private dest |
| Direct `contents()` write | 0: write directly | Lowest | Highest | When you control the data source |

**replaceRegion() on Shared texture** (current engine approach):
```cpp
// This is what MetalTexture::uploadRawImage() currently does:
const MTL::Region region = MTL::Region(0, 0, 0, width, height, 1);
texture->replaceRegion(region, 0, 0, pixelData, bytesPerRow, 0);
```

**Direct contents() access** (optimal for streaming):
For `StorageModeShared` textures backed by an `MTL::Buffer` (texture view), or for buffers used as staging:
```cpp
// Create a buffer-backed texture for direct CPU write access
auto* buffer = device->newBuffer(bytesPerRow * height,
    MTL::ResourceStorageModeShared | MTL::ResourceCPUCacheModeWriteCombined);
auto* textureDesc = MTL::TextureDescriptor::texture2DDescriptor(
    MTL::PixelFormatBGRA8Unorm, width, height, false);
textureDesc->setStorageMode(MTL::StorageModeShared);

// Create texture view from buffer (zero-copy texture alias)
auto* texture = buffer->newTexture(textureDesc, 0, bytesPerRow);

// Write directly into the buffer's memory; texture reads the same data
void* ptr = buffer->contents();
memcpy(ptr, sourcePixels, bytesPerRow * height);
// No upload call needed -- GPU will see the data via the texture view.
```

### 2.4 optimizeContentsForGPUAccess

After writing to a Shared or Managed texture, calling `optimizeContentsForGPUAccess()` via a blit encoder enables lossless compression, improving GPU read bandwidth:

```cpp
auto* blitEncoder = commandBuffer->blitCommandEncoder();
blitEncoder->optimizeContentsForGPUAccess(texture);
blitEncoder->endEncoding();
```

**Caveat for streaming**: This adds GPU work per frame. For textures that change every frame, the compression overhead may exceed the bandwidth savings. Benchmark before adopting.

**Requirements**: Texture must have `TextureUsageShaderRead` or `TextureUsageRenderTarget` set on its descriptor.

### 2.5 Memory Bandwidth Budget

| Chip | Memory BW | 4K BGRA8 Frame Size | Frames/s at 1% BW | Frames/s at 5% BW |
|------|-----------|---------------------|---------------------|---------------------|
| M1 | 68.25 GB/s | 31.85 MB | 21 fps | 107 fps |
| M1 Pro | 200 GB/s | 31.85 MB | 62 fps | 314 fps |
| M1 Max | 400 GB/s | 31.85 MB | 125 fps | 628 fps |
| M2 | 100 GB/s | 31.85 MB | 31 fps | 157 fps |
| M3 | 100 GB/s | 31.85 MB | 31 fps | 157 fps |
| M3 Pro | 150 GB/s | 31.85 MB | 47 fps | 235 fps |

4K BGRA8 = 3840 x 2160 x 4 bytes = 33,177,600 bytes = 31.85 MB per frame.

At 60 fps, a single 4K stream consumes ~1.91 GB/s, which is 1.9% of M2 bandwidth. This is well within budget even on base M1.

---

## 3. Real-Time Video Frame Ingestion

### 3.1 CVPixelBuffer / CVMetalTexture / IOSurface Zero-Copy Path

For endoscope video frames arriving via AVFoundation or a medical capture card, the zero-copy path through CoreVideo is the lowest-latency approach:

```cpp
// 1. Create a Metal texture cache (once, at initialization)
CVMetalTextureCacheRef textureCache;
CVMetalTextureCacheCreate(
    kCFAllocatorDefault,
    nullptr,               // cache attributes
    device,                // MTL::Device (cast to id<MTLDevice>)
    nullptr,               // texture attributes
    &textureCache);

// 2. Per-frame: Convert CVPixelBuffer to Metal texture (zero-copy)
CVPixelBufferRef pixelBuffer = /* from AVCaptureVideoDataOutput or capture card */;

CVMetalTextureRef cvTexture = nullptr;
CVReturn result = CVMetalTextureCacheCreateTextureFromImage(
    kCFAllocatorDefault,
    textureCache,
    pixelBuffer,
    nullptr,                        // texture attributes
    MTL::PixelFormatBGRA8Unorm,     // must match CVPixelBuffer format
    CVPixelBufferGetWidth(pixelBuffer),
    CVPixelBufferGetHeight(pixelBuffer),
    0,                              // plane index
    &cvTexture);

if (result == kCVReturnSuccess && cvTexture) {
    // 3. Get the actual MTLTexture (no copy -- backed by IOSurface)
    MTL::Texture* metalTexture = CVMetalTextureGetTexture(cvTexture);
    // Use metalTexture in render encoder...

    // 4. Release when done (after GPU finishes reading)
    CFRelease(cvTexture);
}

// Periodic cache flush (Apple recommends once per frame or as needed)
CVMetalTextureCacheFlush(textureCache, 0);
```

**How this works internally**: When a CVPixelBuffer is backed by an IOSurface (which is the default for camera capture and video decode), `CVMetalTextureCacheCreateTextureFromImage` creates a Metal texture that shares the same backing memory. No pixel data is copied. Multiple Metal textures can reference the same IOSurface, all sharing the same physical memory.

**Limitations**:
- The CVPixelBuffer format must be compatible with the requested Metal pixel format.
- The IOSurface-backed texture is typically `StorageModeShared` on Apple Silicon.
- The texture remains valid only while the CVMetalTextureRef is alive.
- Not directly available through metal-cpp; requires Objective-C bridging or direct C API calls.

### 3.2 Integration with metal-cpp

Since CVMetalTexture APIs are C-based (CoreVideo framework), they work directly from C++ without Objective-C bridging:

```cpp
// In your CMakeLists.txt, link CoreVideo:
// target_link_libraries(your_target PRIVATE "-framework CoreVideo")

#include <CoreVideo/CoreVideo.h>
// CVMetalTextureCacheCreate, CVMetalTextureCacheCreateTextureFromImage, etc.
// are all C functions -- no Objective-C needed.

// The returned MTLTexture from CVMetalTextureGetTexture() can be cast:
auto* tex = reinterpret_cast<MTL::Texture*>(CVMetalTextureGetTexture(cvTexture));
```

### 3.3 Variable-Rate Producer Handling

For an endoscope at 30 fps and a simulation producing data at variable rates:

**Strategy: Latest-frame-wins with backpressure detection**

```cpp
class FrameDropPolicy {
public:
    enum class Mode {
        DropOldest,     // Always use latest frame (surgical video)
        QueueBounded,   // Queue up to N frames, drop oldest when full
        Blocking        // Block producer until consumer catches up
    };

    // For endoscope video: DropOldest
    // Rationale: In surgery, stale frames are dangerous. The surgeon
    // must always see the most current view. A 1-frame-old view at
    // 30fps means 33ms of stale data -- unacceptable.

    // For simulation overlay: QueueBounded with N=2
    // Rationale: Simulation frames are expensive to compute.
    // Dropping them wastes computation. Small queue absorbs jitter.
};
```

**Implementation with the triple-buffer rotation**:

The triple-buffer design inherently implements "latest-frame-wins" backpressure:
- If the producer is faster than the consumer, `publishFrame()` overwrites the Ready slot. The consumer always gets the most recent completed frame.
- If the consumer is faster than the producer, `acquireReadTexture()` returns the same Ready frame again. The consumer renders the same data twice (acceptable for surgical display -- no visual artifact).
- No frames queue up. Maximum staleness is 1 producer frame period.

### 3.4 Multi-Stream Compositing

For endoscope + simulation overlay, use two independent triple-buffer streams:

```
Video Stream:      [TripleBufferedTextureStream] -> videoTexture
Simulation Stream: [TripleBufferedTextureStream] -> simTexture

Render Pass:
  Fragment shader samples both:
    float4 video = videoTexture.sample(sampler, uv);
    float4 sim   = simTexture.sample(sampler, uv);
    float4 out   = mix(video, sim, sim.a);  // alpha-composite
```

---

## 4. Synchronization Patterns

### 4.1 dispatch_semaphore_t: In-Flight Frame Tracking

This is the standard Apple pattern and is already implemented in visutwin-canvas via `MetalUniformRingBuffer`.

```cpp
// Initialization
static constexpr int kMaxInflightFrames = 3;
dispatch_semaphore_t _frameSemaphore = dispatch_semaphore_create(kMaxInflightFrames);

// Frame start: blocks if 3 frames are already in-flight
dispatch_semaphore_wait(_frameSemaphore, DISPATCH_TIME_FOREVER);

// Frame end: signal when GPU completes this frame's command buffer
dispatch_semaphore_t sem = _frameSemaphore;
commandBuffer->addCompletedHandler(^(MTL::CommandBuffer*) {
    dispatch_semaphore_signal(sem);
});
commandBuffer->commit();
```

**Latency implication**: With 3 in-flight frames, the displayed frame was submitted 2 frames ago (current frame is being encoded, previous frame is being executed, the one before that is being displayed). At 60 fps, this adds ~33ms of latency.

### 4.2 MTL::Event: Intra-Queue GPU Ordering

`MTL::Event` provides ordering guarantees within a single command queue. Not suitable for CPU-GPU synchronization.

```cpp
// Create event
auto* event = device->newEvent();

// In command buffer A: signal after compute pass
computeEncoder->endEncoding();
commandBufferA->encodeSignalEvent(event, 1);
commandBufferA->commit();

// In command buffer B: wait before render pass
commandBufferB->encodeWaitForEvent(event, 1);
auto* renderEncoder = commandBufferB->renderCommandEncoder(desc);
// ... render using compute results ...
```

**Use case**: Ordering compute-then-render within the same frame when using separate command buffers (e.g., GPU marching cubes output consumed by render pass).

### 4.3 MTL::SharedEvent: Cross-Queue CPU-GPU Signaling

`MTL::SharedEvent` enables signaling between CPU and GPU, and across different command queues. This is the most flexible synchronization primitive.

**Available metal-cpp API** (from `MTLEvent.hpp` in the engine):
```cpp
class SharedEvent : public NS::Referencing<SharedEvent, Event> {
public:
    SharedEventHandle* newSharedEventHandle();
    void notifyListener(const SharedEventListener* listener, uint64_t value,
                        const SharedEventNotificationBlock block);
    void notifyListener(const SharedEventListener* listener, uint64_t value,
                        const SharedEventNotificationFunction& function);
    void setSignaledValue(uint64_t signaledValue);
    uint64_t signaledValue() const;
    bool waitUntilSignaledValue(uint64_t value, uint64_t milliseconds);
};
```

**Pattern: GPU notifies CPU when texture read is complete**:

```cpp
// --- Initialization ---
auto* sharedEvent = device->newSharedEvent();
auto* eventListener = MTL::SharedEventListener::alloc()->init(
    dispatch_queue_create("com.visutwin.texture-stream", DISPATCH_QUEUE_SERIAL));
uint64_t frameCounter = 0;

// --- Per frame (render thread) ---
frameCounter++;
uint64_t currentFrame = frameCounter;

// Encode render pass that reads from the streaming texture...
renderEncoder->setFragmentTexture(readTexture, 0);
// ...
renderEncoder->endEncoding();

// Signal the shared event after GPU finishes reading
commandBuffer->encodeSignalEvent(sharedEvent, currentFrame);
commandBuffer->commit();

// --- CPU listener (producer thread) ---
// Register a notification for when GPU signals completion
sharedEvent->notifyListener(eventListener, currentFrame,
    [this](MTL::SharedEvent* event, uint64_t value) {
        // GPU has finished reading frame 'value'.
        // Safe to reclaim the texture for the next write.
        _availableWriteSlots.push(value % kNumBuffers);
    });
```

**Pattern: CPU signals GPU when new texture data is ready**:

```cpp
// Producer thread writes texture data, then:
sharedEvent->setSignaledValue(uploadFrame);

// GPU command buffer waits for upload completion:
commandBuffer->encodeWaitForEvent(sharedEvent, uploadFrame);
```

### 4.4 dispatch_semaphore_t vs MTL::SharedEvent: Comparison

| Feature | dispatch_semaphore_t | MTL::SharedEvent |
|---------|---------------------|------------------|
| CPU-to-GPU signal | Via addCompletedHandler (indirect) | encodeWaitForEvent (direct) |
| GPU-to-CPU signal | Via addCompletedHandler | notifyListener callback |
| Cross-queue | No (CPU-side only) | Yes |
| Cross-process | No | Yes (via SharedEventHandle) |
| Granularity | Per command buffer | Per arbitrary GPU operation |
| Value semantics | Binary (signal/wait) | Monotonic counter (ordered values) |
| Overhead | Very low | Low |
| Use case | Frame-level throttling | Fine-grained multi-queue coordination |

**Recommendation for texture streaming**: Use `dispatch_semaphore_t` for frame-level throttling (consistent with existing engine pattern). Add `MTL::SharedEvent` only if you need to coordinate texture uploads on a separate command queue from the render queue.

### 4.5 Ensuring Read-Write Safety on Triple-Buffered Textures

The triple-buffer rotation inherently prevents read-write conflicts because the Write and Read indices never point to the same texture. However, you must ensure:

1. **The producer finishes writing before calling `publishFrame()`**: Use a memory fence (or simply complete the `memcpy`/`replaceRegion` before the call).

2. **The GPU finishes reading before the producer writes to the same texture again**: The `dispatch_semaphore_t` with count 3 handles this when the texture indices are synchronized with the frame index.

3. **Atomics are sufficient for single-producer single-consumer**: The `std::atomic<int>` indices with acquire/release ordering provide the necessary happens-before relationship.

---

## 5. Latency Analysis for Medical/Intraoperative Display

### 5.1 Latency Requirements

| Requirement | Value | Source |
|-------------|-------|--------|
| Gold standard (high-precision surgery) | < 30 ms glass-to-glass | Industry consensus |
| Acceptable (most procedures) | < 50 ms glass-to-glass | Industry standard |
| Worst-case acceptable | < 80 ms glass-to-glass | Reshin Monitors |
| Noticeable degradation | > 100 ms | Clinical studies |
| Dangerous for fine motor control | > 200 ms | Telesurgery studies |

"Glass-to-glass" means from the endoscope camera lens capturing photons to the surgical display emitting the corresponding pixels.

### 5.2 Latency Budget Breakdown

| Component | Typical Latency | Notes |
|-----------|----------------|-------|
| Camera sensor exposure + readout | 5-15 ms | Depends on exposure time, rolling vs global shutter |
| Video capture / frame grab | 1-5 ms | PCIe/Thunderbolt capture card |
| CPU processing (color, distortion) | 1-3 ms | Minimal for passthrough |
| CPU-to-GPU texture upload | 0.5-2 ms | replaceRegion on Shared, or zero-copy CVMetalTexture |
| GPU render (composite + overlay) | 1-3 ms | Simple composite of 2 textures |
| Display scanout | 4-16 ms | 60 Hz = 16.67 ms, 120 Hz = 8.33 ms |
| Display panel response | 1-5 ms | IPS typical 4-8 ms; OLED < 1 ms |
| **Total (optimistic)** | **~14-33 ms** | |
| **Total (conservative)** | **~20-49 ms** | |

### 5.3 Triple Buffering vs Double Buffering Latency Trade-Off

| Scheme | Max In-Flight Frames | Added Latency | Stall Risk | Recommended For |
|--------|---------------------|---------------|------------|-----------------|
| Single buffer (blocking) | 1 | 0 ms | Very high (GPU idles) | Never in production |
| Double buffer | 2 | 0-16 ms (1 frame) | Medium | Low-latency interactive |
| Triple buffer | 3 | 16-33 ms (1-2 frames) | Low | Throughput-optimized |

**For intraoperative display**, the choice depends on priority:

**Option A: Double buffering (lowest latency)**
```cpp
static constexpr int kMaxInflightFrames = 2;
// CAMetalLayer:
metalLayer->setMaximumDrawableCount(2);  // Default is 3
```
- Saves 1 frame of latency (~16 ms at 60 fps).
- Higher risk of GPU stalls if CPU work varies.
- Recommended when latency budget is tight (approaching 50 ms limit).

**Option B: Triple buffering (smoother, 1 frame more latency)**
- Absorbs CPU/GPU timing jitter without stalls.
- Adds ~16 ms latency at 60 fps.
- Recommended when latency budget has margin (total < 35 ms without buffering).

**Recommendation**: Start with **double buffering** for the display pipeline and triple buffering for the data ingestion pipeline. The texture streaming (3 textures) is decoupled from the swapchain buffering (2 drawables). This gives:
- 2 drawables in the swapchain = minimal display latency
- 3 texture slots for video streaming = producer-consumer decoupling

### 5.4 Strategies for Minimum Display Latency

**1. Disable display sync for lower latency**:
```cpp
// CAMetalLayer:
metalLayer->setDisplaySyncEnabled(false);
```
When disabled, the layer presents as soon as the GPU finishes, rather than waiting for the next vsync. Reduces latency by up to 16 ms but may cause tearing.

**2. Use presentsWithTransaction for synchronized display**:
```cpp
metalLayer->setPresentsWithTransaction(true);
```
Coordinates Metal presentation with Core Animation transactions. Useful when overlaying Metal content with UI elements (instrument readouts, patient data).

**3. Minimize command buffer commit-to-present gap**:
```cpp
// Encode all work in a single command buffer per frame.
// Multiple command buffers add scheduling overhead.
auto* cmdBuf = commandQueue->commandBuffer();
// ... encode all render passes ...
cmdBuf->presentDrawable(drawable);
cmdBuf->commit();
// Do NOT call waitUntilCompleted() -- this stalls the CPU.
```

**4. Avoid waitUntilCompleted()**:
The current engine uses `waitUntilCompleted()` in several places (notably `MetalMarchingCubesPass`). For the intraoperative display path, this must be replaced with asynchronous completion handlers.

**5. CAMetalDisplayLink for precise frame timing** (macOS 14+):
```cpp
// CAMetalDisplayLink provides a callback synchronized to the display
// refresh, with the target presentation timestamp.
// This allows encoding work just-in-time rather than speculatively.
```

### 5.5 End-to-End Latency Optimization Pipeline

```
Endoscope Camera (30 fps, ~33ms frame period)
    |
    v
Capture Card / AVFoundation
    |-- CVPixelBuffer with IOSurface backing
    |
    v
CVMetalTextureCacheCreateTextureFromImage (zero-copy: ~0.1 ms)
    |-- MTL::Texture backed by IOSurface
    |
    v
Triple-Buffer publishFrame() (atomic swap: ~0 ms)
    |
    v
Render Thread: acquireReadTexture() (atomic swap: ~0 ms)
    |
    v
GPU Render Pass (~1-3 ms)
    |-- Sample video texture + simulation overlay
    |-- Composite in fragment shader
    |
    v
presentDrawable (next vsync or immediate)
    |
    v
Display Panel
```

**Best-case latency with zero-copy**: Camera readout (10 ms) + zero-copy texture (0.1 ms) + GPU render (2 ms) + display scanout (8 ms at 120 Hz) = **~20 ms**.

---

## 6. Metal 3 Fast Resource Loading (MTLIOCommandQueue)

### 6.1 Overview

Metal 3 (macOS 13+, Apple Silicon) introduces `MTLIOCommandQueue` for high-throughput, low-latency resource loading directly from SSD to Metal buffers and textures. This is Apple's equivalent to DirectStorage.

**Available in metal-cpp** as `MTL::IOCommandBuffer` with:
- `loadTexture()`: Load directly from file into an MTL::Texture
- `loadBuffer()`: Load directly from file into an MTL::Buffer
- `loadBytes()`: Load directly from file into CPU memory
- `signalEvent()` / `wait()`: Synchronize with `MTL::SharedEvent`

### 6.2 Relevance to Medical Visualization

For **live video streaming**, Metal 3 fast resource loading is **not applicable** -- it is designed for disk-to-GPU loading (game assets, texture atlases). Live video frames arrive via AVFoundation or capture card APIs, not from disk.

For **pre-recorded surgical video playback** or **loading CT/MRI volumes**, Metal 3 fast resource loading could provide significant throughput improvements, loading volume slices directly into 3D textures without CPU intermediary.

---

## 7. Integration Plan for visutwin-canvas

### 7.1 Current State Assessment

| Component | Current State | Needed Change |
|-----------|--------------|---------------|
| Frame sync | `dispatch_semaphore_t` via `MetalUniformRingBuffer` | Extend pattern to texture streaming |
| Texture storage | `StorageModeShared` everywhere | Correct for streaming; add `WriteCombined` for producer |
| Texture upload | `replaceRegion()` synchronous | Add CVMetalTexture zero-copy path |
| Command buffer | `waitUntilCompleted()` in compute passes | Replace with event-based async |
| Drawable count | Default (3) | Set to 2 for lower latency |
| Display sync | Default (enabled) | Consider disabling for intraoperative |

### 7.2 Proposed Class Design

```cpp
// File: canvas/engine/platform/graphics/metal/metalTextureStream.h

#pragma once

#include <Metal/Metal.hpp>
#include <dispatch/dispatch.h>
#include <array>
#include <atomic>
#include <functional>

namespace visutwin::canvas {

/**
 * Triple-buffered texture streaming for real-time data ingestion.
 *
 * Supports two ingestion modes:
 *   1. CPU memcpy: Producer writes pixel data via writeRegion().
 *   2. Zero-copy: Producer provides IOSurface-backed CVPixelBuffer
 *      that is directly wrapped as a Metal texture.
 *
 * The producer thread calls beginWrite() / endWrite() or publishExternal().
 * The render thread calls acquireForRead() to get the latest texture.
 *
 * Uses dispatch_semaphore_t for frame-level throttling, consistent
 * with MetalUniformRingBuffer.
 */
class MetalTextureStream {
public:
    static constexpr int kNumSlots = 3;

    struct Descriptor {
        uint32_t width = 1920;
        uint32_t height = 1080;
        MTL::PixelFormat format = MTL::PixelFormatBGRA8Unorm;
        bool writeCombined = true;  // CPU write-only optimization
        const char* label = "TextureStream";
    };

    MetalTextureStream(MTL::Device* device, const Descriptor& desc);
    ~MetalTextureStream();

    // --- Producer API (called from producer thread) ---

    /// Begin writing to the next available texture slot.
    /// Returns pointer to the texture the producer should write into.
    /// Blocks if no slot is available (all 3 in use).
    MTL::Texture* beginWrite();

    /// Write pixel data into a region of the current write texture.
    void writeRegion(const void* data, size_t bytesPerRow,
                     MTL::Region region, uint32_t mipLevel = 0);

    /// Finish writing. The texture becomes the new "ready" frame.
    void endWrite();

    /// Publish an externally-owned texture (e.g., from CVMetalTextureCache).
    /// The stream does NOT own this texture; caller must keep it alive
    /// until the next publishExternal() or endWrite() call.
    void publishExternal(MTL::Texture* externalTexture);

    // --- Consumer API (called from render thread) ---

    /// Get the most recently completed texture for GPU reading.
    /// Returns nullptr if no frame has been published yet.
    MTL::Texture* acquireForRead();

    /// Register GPU completion on the command buffer so that the
    /// texture slot can be recycled.
    void signalGPUComplete(MTL::CommandBuffer* commandBuffer);

    // --- Accessors ---
    uint32_t width() const { return _desc.width; }
    uint32_t height() const { return _desc.height; }
    uint64_t framesPublished() const { return _publishCount.load(); }
    uint64_t framesDropped() const { return _dropCount.load(); }

private:
    MTL::Device* _device;
    Descriptor _desc;

    std::array<MTL::Texture*, kNumSlots> _ownedTextures{};
    dispatch_semaphore_t _slotSemaphore;

    std::atomic<int> _writeIndex{0};
    std::atomic<int> _readyIndex{-1};  // -1 = no frame ready yet
    std::atomic<int> _readIndex{1};

    // External texture (from CVMetalTextureCache) -- not owned
    std::atomic<MTL::Texture*> _externalReady{nullptr};
    bool _usingExternal = false;

    std::atomic<uint64_t> _publishCount{0};
    std::atomic<uint64_t> _dropCount{0};
};

} // namespace visutwin::canvas
```

### 7.3 Implementation Phases

**Phase 1: Core triple-buffer streaming** (Week 1)
- Implement `MetalTextureStream` with `writeRegion()`/`acquireForRead()`.
- Integrate with `MetalGraphicsDevice::onFrameStart()`/`onFrameEnd()` lifecycle.
- Test with synthetic data (gradient pattern at 60 fps).

**Phase 2: CVMetalTexture zero-copy path** (Week 2)
- Add `publishExternal()` for IOSurface-backed textures.
- Create `VideoCapture` wrapper around AVFoundation/capture card API.
- Bridge CVMetalTexture to metal-cpp `MTL::Texture*`.

**Phase 3: Latency optimization** (Week 3)
- Switch to double-buffered swapchain (`maximumDrawableCount = 2`).
- Profile end-to-end latency with GPU frame capture.
- Evaluate `displaySyncEnabled = false` for intraoperative path.
- Replace `waitUntilCompleted()` with `MTL::SharedEvent` in compute passes.

**Phase 4: Multi-stream compositing** (Week 4)
- Two `MetalTextureStream` instances (video + simulation).
- Fragment shader alpha compositing.
- Independent frame rate handling (30 fps video, variable simulation).
- Backpressure monitoring and frame drop statistics.

---

## 8. Performance Estimates

### 8.1 Texture Upload Throughput

| Resolution | Format | Frame Size | memcpy Time (M1) | replaceRegion (M1) | Zero-copy |
|-----------|--------|-----------|------------------|-------------------|-----------|
| 1080p | BGRA8 | 7.91 MB | ~0.3 ms | ~0.5 ms | ~0.1 ms |
| 4K | BGRA8 | 31.85 MB | ~1.0 ms | ~1.5 ms | ~0.1 ms |
| 4K | RGBA16F | 63.70 MB | ~2.0 ms | ~3.0 ms | ~0.1 ms |

Zero-copy via CVMetalTexture/IOSurface is essentially free (pointer aliasing).

### 8.2 GPU Render Time for Compositing

| Operation | Time (M1 GPU) | Notes |
|-----------|--------------|-------|
| Sample 2 textures + alpha blend (4K) | ~0.5 ms | Bandwidth-bound |
| Sample + tone mapping + color correction | ~1.0 ms | |
| Sample + simulation overlay + UI elements | ~2.0 ms | |
| Full PBR scene with 3D overlay | ~5-10 ms | Depends on scene complexity |

### 8.3 End-to-End Latency Estimates

| Configuration | Estimated Latency | Notes |
|--------------|------------------|-------|
| Zero-copy + double-buffer + vsync off | ~15-25 ms | Lowest practical latency |
| Zero-copy + double-buffer + vsync on | ~25-40 ms | No tearing |
| memcpy + triple-buffer + vsync on | ~35-55 ms | Maximum smoothness |
| Current engine (waitUntilCompleted) | ~50-80 ms | Blocking stalls CPU |

---

## 9. References

### Apple Documentation
1. [Metal Best Practices: Triple Buffering](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/TripleBuffering.html)
2. [Synchronizing CPU and GPU Work](https://developer.apple.com/documentation/metal/synchronization/synchronizing_cpu_and_gpu_work)
3. [Metal Best Practices: Resource Options](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/ResourceOptions.html)
4. [MTLSharedEvent](https://developer.apple.com/documentation/metal/mtlsharedevent)
5. [Synchronizing Events Between GPU and CPU](https://developer.apple.com/documentation/metal/synchronizing-events-between-a-gpu-and-the-cpu)
6. [CVMetalTexture](https://developer.apple.com/documentation/corevideo/cvmetaltexture-q3g)
7. [Optimizing Texture Data](https://developer.apple.com/documentation/metal/textures/optimizing_texture_data)
8. [CAMetalLayer maximumDrawableCount](https://developer.apple.com/documentation/quartzcore/cametallayer/maximumdrawablecount)
9. [CAMetalLayer displaySyncEnabled](https://developer.apple.com/documentation/quartzcore/cametallayer/displaysyncenabled)
10. [CAMetalDisplayLink](https://developer.apple.com/documentation/quartzcore/cametaldisplaylink)
11. [Load Resources Faster with Metal 3 (WWDC22)](https://developer.apple.com/videos/play/wwdc2022/10104/)
12. [Metal Best Practices: Command Buffers](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/CommandBuffers.html)
13. [Optimize Metal Performance for Apple Silicon Macs (WWDC20)](https://developer.apple.com/videos/play/wwdc2020/10632/)
14. [Modern Rendering with Metal (WWDC19)](https://developer.apple.com/videos/play/wwdc2019/601/)
15. [Bring Your Metal App to Apple Silicon Macs (WWDC20)](https://developer.apple.com/videos/play/wwdc2020/10631/)
16. [Program Metal in C++ with metal-cpp (WWDC22)](https://developer.apple.com/videos/play/wwdc2022/10160/)
17. [MTLBlitCommandEncoder](https://developer.apple.com/documentation/metal/mtlblitcommandencoder)
18. [presentsWithTransaction](https://developer.apple.com/documentation/quartzcore/cametallayer/1478157-presentswithtransaction)

### Medical Display Standards
19. [Surgical Display Latency: Glass-to-Glass < 50ms](https://reshinmonitors.com/surgical-display-latency-glass-to-glass-50ms/)
20. [Endoscopic Surgery Image Lag](https://reshinmonitors.com/endoscopic-surgery-image-lag/)
21. [IEC 62563-1: Medical Image Display Systems](https://standards.globalspec.com/std/10000689/IEC%2062563-1) -- evaluation methods for medical displays
22. [Toward Intraoperative Visual Intelligence (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11171602/)
23. [Real-Time Streaming of Surgery Performance (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7316181/)
24. [Intraoperative Real-Time Volumetric OCT (PMC)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10368043/)

### Community / Technical References
25. [Metal Camera Tutorial: CVPixelBuffer to Metal Texture](https://navoshta.com/metal-camera-part-2-metal-texture/)
26. [MetalCameraSample (GitHub)](https://github.com/McZonk/MetalCameraSample)
27. [Apple Developer Forums: Triple Buffering](https://developer.apple.com/forums/thread/651581)
28. [Apple Developer Forums: dispatch_semaphore](https://developer.apple.com/forums/thread/718029)
29. [MoltenVK: MTLEvent for device-side synchronization](https://github.com/KhronosGroup/MoltenVK/pull/591)
30. [Apple Silicon M-Series HPC Evaluation (arXiv)](https://arxiv.org/html/2502.05317v1)
31. [Triple Buffering in Rendering APIs](https://www.4rknova.com/blog/2025/09/12/triple-buffering)

### Engine Files Referenced
32. `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/engine/platform/graphics/metal/metalUniformRingBuffer.h` -- existing triple-buffered ring buffer
33. `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/engine/platform/graphics/metal/metalGraphicsDevice.h` -- device with ring buffer integration
34. `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/engine/platform/graphics/metal/metalGraphicsDevice.cpp` -- onFrameStart/onFrameEnd lifecycle
35. `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/engine/platform/graphics/metal/metalTexture.cpp` -- current texture upload (replaceRegion)
36. `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/lib/metal-cpp/Metal/MTLEvent.hpp` -- SharedEvent/SharedEventListener API
37. `/Users/arnis/dev/visutwin/visutwin-canvas/canvas/lib/metal-cpp/Metal/MTLIOCommandBuffer.hpp` -- Metal 3 fast resource loading API
