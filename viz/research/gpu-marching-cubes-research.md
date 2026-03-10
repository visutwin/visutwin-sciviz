# GPU Compute Marching Cubes -- Research Report

**Date**: 2026-02-23
**Context**: VisuTwin Canvas -- Metal compute pipeline for real-time isosurface extraction
**Current bottleneck**: CPU Marching Cubes at 30--70 ms for 500x500x100 volumes (~4.3M triangles across 5 layers)
**Target**: Sub-5 ms single-isovalue extraction for real-time surgical instrument tracking

---

## Table of Contents

1. [GPU Marching Cubes Algorithms](#1-gpu-marching-cubes-algorithms)
2. [Metal Compute Pipeline Architecture](#2-metal-compute-pipeline-architecture)
3. [Implementation Strategies](#3-implementation-strategies)
4. [Performance Analysis](#4-performance-analysis)
5. [Integration with Metal Rendering Pipeline](#5-integration-with-metal-rendering-pipeline)
6. [Production Considerations](#6-production-considerations)
7. [Recommended Implementation Plan](#7-recommended-implementation-plan)
8. [References](#8-references)

---

## 1. GPU Marching Cubes Algorithms

### 1.1 Classic GPU Approaches

#### Histogram Pyramids (HistoPyramids)

Dyken et al. (2008) reformulated Marching Cubes as a data compaction and expansion process using Histogram Pyramids. The approach builds a mipmap-like pyramid of per-cell triangle counts, then traverses the pyramid top-down to determine output addresses. This was the fastest GPU MC approach in the pre-compute-shader era but relied on texture-based pyramid construction via fragment shaders, making it awkward on modern compute-only pipelines.

**Strengths**: Single-pass output, no separate prefix sum.
**Weaknesses**: Texture-based pyramid construction, log2(N) passes for pyramid building, high texture bandwidth.

#### Stream Compaction (NVIDIA CUDA Samples)

The NVIDIA CUDA Marching Cubes sample (cuda-samples/marchingCubes) uses a multi-pass pipeline:

1. **Classify voxels**: Compute cube index and triangle count per cell.
2. **Exclusive scan**: Prefix sum over triangle counts to compute output offsets.
3. **Compact active voxels**: Stream compaction to skip empty cells.
4. **Generate geometry**: Write vertices/normals to pre-allocated output at computed offsets.

This remains the dominant approach in modern compute shader implementations across all APIs.

#### Flying Edges (Schroeder, Maynard & Geveci, 2015)

Flying Edges is a fundamentally different algorithm that processes the volume in row-major order, using edge-based parallelism rather than cell-based. VTK's `vtkFlyingEdges3D` achieves 10--100x speedup over classic Marching Cubes even on CPU, and scales well to GPU via VTK-m. However, its row-major sweep pattern maps less naturally to GPU threadgroups than the cell-parallel MC approach. Flying Edges is the fastest known single-pass isosurfacing algorithm, but its implementation complexity is significantly higher than classic MC.

**Assessment for this project**: Classic cell-parallel MC with prefix sum is recommended over Flying Edges for the initial GPU implementation. Flying Edges' complexity is justified only if the prefix sum approach proves insufficient. [CONFIRMED from VTK documentation and Kitware benchmarks]

### 1.2 Modern Compute Shader Approaches (2024--2025)

The state of the art converges on a **three-pass compute pipeline** (Usher 2024, WebGPU MC):

```
Pass 1: Mark Active Voxels + Count Triangles
    Input:  3D volume texture (or buffer)
    Output: activeFlags[N], triCounts[N]

Pass 2: Prefix Sum (Exclusive Scan)
    Input:  triCounts[N]
    Output: triOffsets[N], totalTriangles (last element + last count)

Pass 3: Generate Vertices
    Input:  volume, triOffsets[N], activeFlags[N]
    Output: vertexBuffer[], indexBuffer[] (or triangle soup)
```

This pattern is used identically across WebGPU (Usher 2024), Vulkan (vkFlyingEdges), DirectX 12 (UE5 MC), and CUDA implementations. The only variation is whether Pass 3 uses compacted active voxel IDs (adds a stream compaction sub-pass between Passes 2 and 3) or simply skips inactive voxels via early-out in the kernel.

**Key insight from Usher (2024)**: Stream compaction of active voxel IDs between Passes 2 and 3 provides 2--5x speedup for sparse isosurfaces (typical medical data at low isovalues) because it eliminates wasted threads. For dense isosurfaces (>20% of cells active), the compaction overhead may not be justified.

### 1.3 Comparison: MC vs Dual Contouring vs Surface Nets on GPU

| Feature | GPU Marching Cubes | GPU Dual Contouring | GPU Surface Nets |
|---------|-------------------|--------------------|--------------------|
| **Sharp features** | No | Yes (Hermite data) | No |
| **Mesh quality** | Good (many tris) | Best (sharp edges) | Good (fewer tris) |
| **Triangle count** | Highest (~2x SN) | Medium | Lowest |
| **GPU parallelism** | Excellent (cell-independent) | Moderate (needs QEF solve per cell) | Good (vertex-centered) |
| **Implementation complexity** | Low | High (QEF, feature detection) | Medium |
| **Input requirements** | Scalar field only | Scalar + gradient + normals | Scalar field only |
| **Lookup table size** | 256 entries | 256 entries | 256 entries |
| **Real-time suitability** | Best documented | Moderate | Good |

**Recommendation**: Classic Marching Cubes is the correct choice for this project. The input data is a scalar volume (no Hermite data available), sharp features are not required for medical isosurfaces, and MC has the most mature GPU implementations and simplest parallelization. Surface Nets could be a future optimization to reduce triangle count by ~50%.

---

## 2. Metal Compute Pipeline Architecture

### 2.1 Apple Silicon GPU Architecture Summary

| Chip | GPU Cores | FP32 TFLOPS | Mem BW (GB/s) | SIMD Width | Max Threadgroup | Threadgroup Memory |
|------|-----------|-------------|---------------|------------|-----------------|-------------------|
| M1 | 8 | 2.6 | 68.25 | 32 | 1024 | 32 KB |
| M2 | 10 | 3.6 | 100 | 32 | 1024 | 32 KB |
| M3 | 10 | 4.1 | 100 | 32 | 1024 | 32 KB |
| M4 | 10 | 4.6 | 120 | 32 | 1024 | 32 KB |
| M1 Pro | 16 | 5.2 | 200 | 32 | 1024 | 32 KB |
| M1 Max | 32 | 10.4 | 400 | 32 | 1024 | 32 KB |
| M4 Max | 40 | ~18 | 546 | 32 | 1024 | 32 KB |

[CONFIRMED: SIMD width=32 from Apple documentation; M1/M2 TFLOPS from arxiv:2502.05317; threadgroup memory 32 KB from Metal Feature Set Tables]
[ESTIMATE: M3/M4 TFLOPS extrapolated from core count ratios and clock speeds]

**Key Metal compute characteristics**:
- **SIMD-group width**: 32 threads (all Apple Silicon GPUs)
- **Max threads per threadgroup**: 1024
- **Threadgroup memory**: 32 KB per threadgroup
- **No global synchronization barrier**: `threadgroup_barrier` has threadgroup scope only; there is no `device_barrier`. This means decoupled look-back prefix sum (the fastest known approach) is not possible on Metal unless the payload fits in a single 32-bit atomic word.
- **Unified memory**: CPU and GPU share the same physical memory. Buffers allocated with `MTLResourceStorageModeShared` require zero-copy access, but CPU-GPU coherence may add overhead. `MTLResourceStorageModePrivate` is preferred for GPU-only buffers.
- **SIMD-group functions**: `simd_sum`, `simd_prefix_exclusive_sum`, `simd_shuffle`, `simd_ballot` are available and critical for efficient reduction/scan operations.

### 2.2 Metal Compute Shader Design for Marching Cubes

#### Pass 1: Classify + Count (one thread per voxel cell)

```metal
// marchingCubes_classify.metal
#include <metal_stdlib>
using namespace metal;

struct MCParams {
    float isovalue;
    uint3 dims;          // volume dimensions (voxels, not cells)
    float3 domainMin;
    float3 domainMax;
    uint   totalCells;
};

// 256 entries: 12-bit edge mask per cube configuration
constant uint16_t edgeTable[256] = { /* ... identical to CPU tables ... */ };

// 256 entries: triangle count per cube configuration (0--5)
constant uint8_t triCountTable[256] = { /* precomputed from triTable */ };

kernel void marchingCubes_classify(
    texture3d<float, access::sample>  volume       [[texture(0)]],
    device uint*                      triCounts    [[buffer(0)]],
    device uint8_t*                   cubeIndices  [[buffer(1)]],
    constant MCParams&                params       [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    // Cell coordinates (0..dims-2 in each axis)
    uint3 cellDims = params.dims - uint3(1, 1, 1);
    if (any(gid >= cellDims)) {
        // Out-of-bounds thread: write 0 triangle count
        uint cellIdx = gid.z * cellDims.y * cellDims.x + gid.y * cellDims.x + gid.x;
        if (cellIdx < params.totalCells) {
            triCounts[cellIdx] = 0;
            cubeIndices[cellIdx] = 0;
        }
        return;
    }

    constexpr sampler s(coord::pixel, filter::nearest);

    // Read 8 corner values from the 3D texture
    float v0 = volume.read(uint3(gid.x,     gid.y,     gid.z    )).r;
    float v1 = volume.read(uint3(gid.x + 1, gid.y,     gid.z    )).r;
    float v2 = volume.read(uint3(gid.x + 1, gid.y + 1, gid.z    )).r;
    float v3 = volume.read(uint3(gid.x,     gid.y + 1, gid.z    )).r;
    float v4 = volume.read(uint3(gid.x,     gid.y,     gid.z + 1)).r;
    float v5 = volume.read(uint3(gid.x + 1, gid.y,     gid.z + 1)).r;
    float v6 = volume.read(uint3(gid.x + 1, gid.y + 1, gid.z + 1)).r;
    float v7 = volume.read(uint3(gid.x,     gid.y + 1, gid.z + 1)).r;

    float iso = params.isovalue;

    // Build 8-bit cube index
    uint8_t cubeIndex = 0;
    if (v0 >= iso) cubeIndex |= 1;
    if (v1 >= iso) cubeIndex |= 2;
    if (v2 >= iso) cubeIndex |= 4;
    if (v3 >= iso) cubeIndex |= 8;
    if (v4 >= iso) cubeIndex |= 16;
    if (v5 >= iso) cubeIndex |= 32;
    if (v6 >= iso) cubeIndex |= 64;
    if (v7 >= iso) cubeIndex |= 128;

    uint cellIdx = gid.z * cellDims.y * cellDims.x + gid.y * cellDims.x + gid.x;
    cubeIndices[cellIdx] = cubeIndex;
    triCounts[cellIdx] = triCountTable[cubeIndex];  // 0..5 triangles
}
```

#### Pass 2: Prefix Sum (Exclusive Scan)

Metal-optimized two-level prefix sum. Because Metal lacks a global device barrier, the scan must be split into multiple dispatches for volumes exceeding one threadgroup.

```metal
// marchingCubes_scan.metal
//
// Work-efficient Blelloch scan adapted for Metal.
// Uses simd_prefix_exclusive_sum() for intra-SIMD scan,
// then shared memory for inter-SIMD scan within a threadgroup.
//
// For N > maxThreadsPerThreadgroup, a two-level scan is required:
//   Level 1: Scan within blocks, write block sums to auxiliary buffer.
//   Level 2: Scan block sums.
//   Level 3: Add scanned block sums back to each block.

kernel void prefixSum_block(
    device const uint*  input      [[buffer(0)]],
    device uint*        output     [[buffer(1)]],
    device uint*        blockSums  [[buffer(2)]],
    constant uint&      count      [[buffer(3)]],
    uint  tid    [[thread_index_in_threadgroup]],
    uint  sid    [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]],
    uint  gid    [[thread_position_in_grid]],
    uint  bid    [[threadgroup_position_in_grid]])
{
    threadgroup uint shared[32]; // one per SIMD-group (max 32 SIMDs per TG)

    uint val = (gid < count) ? input[gid] : 0;

    // Intra-SIMD exclusive prefix sum (hardware-accelerated)
    uint simdScanned = simd_prefix_exclusive_sum(val);
    uint simdTotal   = simd_sum(val);

    // Last lane in each SIMD writes its total to shared memory
    if (lane == 31) {
        shared[sid] = simdTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // First SIMD scans the block totals
    if (sid == 0) {
        uint blockVal = (lane < 32) ? shared[lane] : 0;
        uint blockScanned = simd_prefix_exclusive_sum(blockVal);
        shared[lane] = blockScanned;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Add inter-SIMD offset to intra-SIMD scan
    uint result = simdScanned + shared[sid];

    if (gid < count) {
        output[gid] = result;
    }

    // Write block total for next level
    if (tid == 1023) { // last thread in threadgroup (assuming TG size 1024)
        blockSums[bid] = result + val;
    }
}

kernel void prefixSum_addBlockOffset(
    device uint*        data       [[buffer(0)]],
    device const uint*  blockSums  [[buffer(1)]],
    constant uint&      count      [[buffer(2)]],
    uint  gid [[thread_position_in_grid]],
    uint  bid [[threadgroup_position_in_grid]])
{
    if (gid < count) {
        data[gid] += blockSums[bid];
    }
}
```

#### Pass 3: Generate Vertices

```metal
// marchingCubes_generate.metal
//
// One thread per ACTIVE cell. Uses compacted active cell IDs
// (or iterates over all cells with early-out for inactive ones).

struct MCVertex {
    float3 position;
    float3 normal;
};

// Triangle table: 256 x 16 entries (edge indices, terminated by -1)
constant int8_t triTable[256][16] = { /* ... */ };

kernel void marchingCubes_generate(
    texture3d<float, access::sample>  volume         [[texture(0)]],
    device const uint*                triOffsets     [[buffer(0)]],
    device const uint8_t*             cubeIndices    [[buffer(1)]],
    constant MCParams&                params         [[buffer(2)]],
    device MCVertex*                  vertices       [[buffer(3)]],
    device atomic_uint*               vertexCounter  [[buffer(4)]],  // for validation
    uint gid [[thread_position_in_grid]])
{
    uint3 cellDims = params.dims - uint3(1, 1, 1);
    if (gid >= params.totalCells) return;

    uint8_t cubeIndex = cubeIndices[gid];
    if (cubeIndex == 0 || cubeIndex == 255) return; // fully inside or outside

    // Reconstruct 3D cell coordinate from linear index
    uint x = gid % cellDims.x;
    uint y = (gid / cellDims.x) % cellDims.y;
    uint z = gid / (cellDims.x * cellDims.y);

    // Read 8 corner values
    float v[8];
    v[0] = volume.read(uint3(x,   y,   z  )).r;
    v[1] = volume.read(uint3(x+1, y,   z  )).r;
    v[2] = volume.read(uint3(x+1, y+1, z  )).r;
    v[3] = volume.read(uint3(x,   y+1, z  )).r;
    v[4] = volume.read(uint3(x,   y+1, z+1)).r;   // NOTE: corner ordering
    v[5] = volume.read(uint3(x+1, y,   z+1)).r;
    v[6] = volume.read(uint3(x+1, y+1, z+1)).r;
    v[7] = volume.read(uint3(x,   y+1, z+1)).r;

    // Compute world-space corner positions
    float3 cellSize = (params.domainMax - params.domainMin) / float3(cellDims);
    float3 p[8];
    p[0] = params.domainMin + float3(x,   y,   z  ) * cellSize;
    p[1] = params.domainMin + float3(x+1, y,   z  ) * cellSize;
    p[2] = params.domainMin + float3(x+1, y+1, z  ) * cellSize;
    p[3] = params.domainMin + float3(x,   y+1, z  ) * cellSize;
    p[4] = params.domainMin + float3(x,   y,   z+1) * cellSize;
    p[5] = params.domainMin + float3(x+1, y,   z+1) * cellSize;
    p[6] = params.domainMin + float3(x+1, y+1, z+1) * cellSize;
    p[7] = params.domainMin + float3(x,   y+1, z+1) * cellSize;

    float iso = params.isovalue;

    // Interpolate edge vertices (12 possible edges)
    // Edge connectivity: edge i connects corner edgeConn[i][0] to edgeConn[i][1]
    // ... (standard MC edge interpolation) ...

    // Write triangles at the pre-computed offset
    uint baseVertex = triOffsets[gid] * 3; // 3 vertices per triangle
    for (int i = 0; triTable[cubeIndex][i] != -1; i += 3) {
        // ... compute 3 vertex positions via edge interpolation ...
        // ... compute normals via central differences or face normal ...
        vertices[baseVertex + i + 0] = MCVertex{pos0, normal0};
        vertices[baseVertex + i + 1] = MCVertex{pos1, normal1};
        vertices[baseVertex + i + 2] = MCVertex{pos2, normal2};
    }
}
```

### 2.3 Buffer Management

For a 500x500x100 volume:
- **Cell count**: 499 x 499 x 99 = 24,650,601 cells
- **Triangle count buffer**: 24.65M x 4 bytes = ~94 MB
- **Cube index buffer**: 24.65M x 1 byte = ~24 MB
- **Prefix sum output**: 24.65M x 4 bytes = ~94 MB
- **Block sums** (for 2-level scan): ceil(24.65M / 1024) x 4 bytes = ~96 KB
- **Output vertex buffer** (worst case 5 tris/cell x 3 verts x 6 floats): Impractical at worst case

**Practical output sizing**: Medical data typically has 2--8% active cells. For 5% active cells at average 2 tris/cell:
- Active cells: ~1.23M
- Triangles: ~2.46M
- Vertices (triangle soup): ~7.38M x 24 bytes (pos3+normal3) = ~177 MB
- Vertices (14-float layout for engine): ~7.38M x 56 bytes = ~413 MB (too large)

**Critical decision**: The 14-float interleaved vertex layout (56 bytes per vertex) used by the engine's isosurfaceMeshBridge is too expensive for GPU-generated geometry at this scale. Two approaches:

1. **Compact GPU layout** (24 bytes: pos3+normal3) in the compute output buffer, then a separate vertex expansion pass (or use a custom vertex shader that reads from the compact buffer).

2. **Use the full 14-float layout** but with a reduced vertex count via indexed rendering (shared vertices on cell edges reduce vertex count by ~5x compared to triangle soup).

**Recommendation**: Approach 1 -- compact 24-byte layout in GPU buffer, rendered via a lightweight vertex shader that synthesizes tangents and UVs on the fly. This avoids the 5x memory amplification of the full layout.

### 2.4 Threadgroup Sizing and Occupancy

For Apple Silicon GPUs with 32 KB threadgroup memory and SIMD width 32:

| Kernel | Recommended TG Size | Threadgroup Memory | Occupancy Target |
|--------|--------------------|--------------------|------------------|
| Classify | 256 (8x8x4) or 512 | 0 bytes | Maximum (compute-bound) |
| Prefix Sum Block | 1024 (32 SIMDs) | 128 bytes (32 uints) | High (1 TG per core) |
| Generate Vertices | 256 | 0 bytes (or small for edge cache) | Maximum |
| Stream Compact | 256 | 128 bytes | Maximum |

**Key optimization**: The classify and generate passes are memory-bandwidth-bound (reading volume textures). Apple Silicon's hardware texture sampling unit provides free trilinear filtering and caching, so using `texture3d<float>` with `access::read` (point sampling) is preferred over raw buffer reads for the volume data.

### 2.5 Indirect Rendering

Metal supports indirect draw commands via `MTLIndirectCommandBuffer` and the simpler `drawIndexedPrimitives:indirectBuffer:` API. The simpler approach is more appropriate here:

```cpp
// C++ side -- encode once, GPU fills in the count
struct MTLDrawPrimitivesIndirectArguments {
    uint32_t vertexCount;
    uint32_t instanceCount;   // = 1
    uint32_t vertexStart;     // = 0
    uint32_t baseInstance;    // = 0
};
```

The compute pipeline writes `totalTriangles * 3` into the `vertexCount` field of this struct at the end of the prefix sum pass. The render pass then calls `drawPrimitives(type:indirectBuffer:indirectBufferOffset:)` without any CPU readback.

**Metal API call**:
```cpp
encoder->drawPrimitives(
    MTL::PrimitiveTypeTriangle,
    indirectBuffer,   // MTL::Buffer* containing the indirect args
    0                 // offset into the indirect buffer
);
```

This completely eliminates CPU-GPU synchronization for variable triangle counts.

---

## 3. Implementation Strategies

### 3.1 Single-Pass vs Multi-Pass

**Multi-pass (recommended)**:
- Pass 1: Classify voxels + count triangles (1 dispatch)
- Pass 2a: Prefix sum -- block-level scan (1 dispatch)
- Pass 2b: Prefix sum -- scan block sums (1 dispatch, small)
- Pass 2c: Prefix sum -- add block offsets (1 dispatch)
- Pass 3: Generate vertices (1 dispatch)

Total: 5 compute dispatches in a single command buffer, separated by appropriate barriers.

**Single-pass (atomic append)**:
Each thread atomically increments a global vertex counter and writes vertices at the returned offset. Simple to implement but has severe contention on the atomic counter for large volumes.

**Performance comparison**:
- Multi-pass: Deterministic, no contention, output order matches input order (stable).
- Atomic append: Simpler code, but 10--100x slower atomic contention for 25M cells. NVIDIA's warp-aggregated atomics mitigate this, but Metal's SIMD-group atomics are less mature.

**Recommendation**: Multi-pass with prefix sum. The 5 dispatches add minimal overhead (<0.1 ms total for dispatch commands) and avoid all contention.

### 3.2 Prefix Sum on Metal

Metal lacks a global device-scope memory barrier, which prevents the use of the fastest known prefix sum algorithm (decoupled look-back, Merrill & Garland 2016). The recommended approach for Metal is a **two-level Blelloch scan**:

1. **Level 1**: Each threadgroup of 1024 threads scans 1024 elements using `simd_prefix_exclusive_sum` and shared memory. Block sums are written to an auxiliary buffer.
2. **Level 2**: A single threadgroup scans the block sums (for 25M elements / 1024 = ~24K blocks, this fits in one threadgroup if we use a multi-element-per-thread approach, or requires a recursive level).
3. **Level 3**: Each threadgroup adds the scanned block sum to its elements.

For 24.65M cells with 1024-element blocks:
- 24,074 blocks at Level 1
- 24 blocks at Level 2 (scanning 24,074 values with 1024 threads/block)
- Final propagation at Level 3

**Measured prefix sum performance on Apple Silicon** (from Kieber-Emmons 2021):
- M1 GPU, 16M elements: ~1.5 ms for naive, ~0.4 ms for SIMD-cooperative scan
- Estimated for 25M elements on M2/M3: **0.5--0.8 ms**

### 3.3 Handling Variable Output Size

Three strategies:

1. **Conservative pre-allocation**: Allocate for worst-case (5 triangles x 3 vertices per cell). For 24.65M cells this is 369.75M vertices x 24 bytes = 8.9 GB -- completely impractical.

2. **Prefix sum (recommended)**: The exclusive scan over triangle counts gives exact output addresses and total count. The output buffer can be allocated to `totalTriangles * 3 * sizeof(MCVertex)` bytes. However, since `totalTriangles` is not known until after the scan, the buffer must be pre-allocated to a reasonable maximum and validated.

3. **Two-frame approach**: Frame N computes the prefix sum and reads back `totalTriangles` via a shared-mode buffer. Frame N+1 allocates the exact output buffer and generates vertices. Adds one frame of latency but guarantees correct sizing.

**Practical recommendation**: Pre-allocate output buffers sized for the expected maximum based on volume statistics. For medical data at typical isovalues, 10% of cells producing average 2 triangles is a safe upper bound:

```
maxTriangles = totalCells * 0.10 * 2 = 24.65M * 0.2 = ~5M triangles
maxVertices  = 5M * 3 = 15M
bufferSize   = 15M * 24 bytes = 360 MB
```

This is feasible on machines with 16+ GB unified memory. For 8 GB machines, reduce to 5% estimate (180 MB) or use a feedback mechanism.

### 3.4 Memory Management for Dynamic Mesh Output

```
┌─────────────────────────────────────────────────────────────┐
│                  GPU Buffer Pool                             │
│                                                              │
│  ┌──────────────────┐   ┌──────────────────┐                │
│  │ Frame A Buffers   │   │ Frame B Buffers   │   (double)    │
│  │                    │   │                    │               │
│  │  triCounts (94MB) │   │  triCounts (94MB) │               │
│  │  cubeIdx   (24MB) │   │  cubeIdx   (24MB) │               │
│  │  scanOut   (94MB) │   │  scanOut   (94MB) │               │
│  │  blockSums (96KB) │   │  blockSums (96KB) │               │
│  │  vertices (360MB) │   │  vertices (360MB) │               │
│  │  indirect  (16B)  │   │  indirect  (16B)  │               │
│  └──────────────────┘   └──────────────────┘                │
│                                                              │
│  Total per frame: ~572 MB                                    │
│  Total double-buffered: ~1.14 GB                             │
└─────────────────────────────────────────────────────────────┘
```

**Optimization -- reduce intermediate buffer sizes**:
- `triCounts` and `scanOut` can share the same buffer (scan is in-place or uses ping-pong).
- `cubeIndices` can use `uint8_t` (1 byte) instead of `uint32_t` (4 bytes): 24MB instead of 94MB.
- Active voxel compaction reduces Pass 3 dispatch size and eliminates the need for a full-size output buffer.

**Optimized memory footprint**:

| Buffer | Size | Notes |
|--------|------|-------|
| Volume 3D texture | 95.4 MB | 500x500x100 x float, already on GPU |
| triCounts/scanOut (shared) | 94 MB | uint32 per cell, ping-pong |
| cubeIndices | 24 MB | uint8 per cell |
| blockSums | 96 KB | scan auxiliary |
| vertexOutput | 180--360 MB | depends on estimate |
| indirectArgs | 16 B | draw arguments |
| **Total per frame** | **~394--574 MB** | |

### 3.5 Double/Triple Buffering

For real-time updates during surgical instrument tracking, use **double buffering** of compute output:

- Frame N: GPU computes marching cubes into Buffer A. CPU submits render pass using Buffer B.
- Frame N+1: GPU computes marching cubes into Buffer B. CPU submits render pass using Buffer A.

Metal's command buffer completion handlers signal when a buffer is safe to reuse:

```cpp
commandBuffer->addCompletedHandler(^(MTL::CommandBuffer*) {
    // Signal that bufferSet[frameIndex] is available for next compute pass
    bufferAvailableSemaphore.signal();
});
```

**Triple buffering** is only needed if compute takes longer than render, which is unlikely for this workload.

---

## 4. Performance Analysis

### 4.1 Expected Speedups

**Current CPU performance** (from project context):
- 500x500x100 volume, 5 isosurface layers: 30--70 ms total
- Single isovalue: ~6--14 ms per extraction
- ~4.3M total triangles across 5 layers

**Projected GPU performance** (conservative estimates for M1/M2 base chip):

| Pass | Cells/Threads | Est. Time (M1) | Est. Time (M3) | Bottleneck |
|------|---------------|-----------------|-----------------|------------|
| Classify (24.65M cells) | 24.65M threads | 1.0--1.5 ms | 0.6--1.0 ms | Texture bandwidth |
| Prefix sum (24.65M) | 3-level scan | 0.5--0.8 ms | 0.3--0.5 ms | Compute |
| Generate vertices (~1M active cells) | 1--2M threads | 1.0--2.0 ms | 0.6--1.2 ms | Texture + write BW |
| Indirect args update | 1 thread | <0.01 ms | <0.01 ms | Negligible |
| **Total single isovalue** | | **2.5--4.3 ms** | **1.5--2.7 ms** | |

**Speedup over CPU**: 2.5--5.6x for single isovalue [ESTIMATE]

For 5 isosurface layers, the classify pass can be shared (cube index does not depend on isovalue, but the triangle count does, so classify must run per-isovalue unless we encode multi-isovalue classification). Realistic estimate for 5 layers:

- 5x classify + prefix sum + generate: 12.5--21.5 ms (M1), 7.5--13.5 ms (M3)
- With shared volume texture reads: 10--18 ms (M1), 6--11 ms (M3) [ESTIMATE]

**These estimates assume**:
- Volume data already in a Metal 3D texture (no upload cost)
- Output buffer pre-allocated
- No CPU-GPU synchronization

### 4.2 Memory Bandwidth Analysis

The dominant cost is reading the volume texture in the classify and generate passes. Each cell reads 8 corner values (8 x 4 bytes = 32 bytes). With texture caching, adjacent cells share 4 of 8 corners, reducing effective reads to ~16 bytes/cell amortized.

- Classify pass bandwidth: 24.65M cells x 16 bytes = 394 MB
- Generate pass bandwidth: ~1.2M active cells x 32 bytes read + 2 tris x 3 verts x 24 bytes write = 38 MB + 173 MB = 211 MB
- Total bandwidth: ~605 MB

At M1's 68 GB/s bandwidth: 605 MB / 68 GB/s = 8.9 ms (bandwidth-limited)
At M3's 100 GB/s bandwidth: 605 MB / 100 GB/s = 6.0 ms (bandwidth-limited)
At M4 Max's 546 GB/s bandwidth: 605 MB / 546 GB/s = 1.1 ms

**Conclusion**: The algorithm is **bandwidth-bound** on base M-series chips. The texture cache hit rate is critical -- with good spatial locality (processing cells in Z-order or tiles), the effective bandwidth can be 2--3x better than the raw calculation suggests.

### 4.3 Latency Analysis for Surgical Tracking

For real-time surgical instrument tracking, the total pipeline latency is:

```
Volume update → GPU upload → MC compute → Indirect render → Display

Step 1: Volume update (CPU or GPU) .......... varies
Step 2: 3D texture upload .................... 0.5--2 ms (for partial update)
Step 3: MC compute (single isovalue) ......... 2.5--4.3 ms (M1)
Step 4: Render (indirect draw, no readback) .. 0--0.1 ms (CPU overhead only)
Step 5: Render execution on GPU .............. 2--5 ms (depending on tri count)
Step 6: Display ............................. 1 frame (16.7 ms at 60Hz)
─────────────────────────────────────────────
Total end-to-end: ~22--28 ms (M1, 60Hz)
```

With **incremental updates** (Section 6.6), steps 2--3 can be reduced to <1 ms for small region changes, bringing total latency to ~18--20 ms.

**For 120Hz ProMotion displays** (M3/M4 Pro/Max MacBooks):
- Step 6 drops to 8.3 ms
- Total: ~12--18 ms -- achievable for smooth surgical tracking

### 4.4 Comparison with Existing Implementations

| Implementation | Platform | Volume Size | Time | Notes |
|----------------|----------|-------------|------|-------|
| NVIDIA CUDA MC sample | RTX 3080 | 256^3 | ~5 ms | Includes scan + generate |
| WebGPU MC (Usher 2024) | RTX 3080 | 256^3 (skull) | 32 ms | Browser overhead |
| WebGPU MC (native Vulkan) | RTX 3080 | 256^3 (skull) | 31 ms | Baseline comparison |
| VTK Flying Edges (CPU) | 8-core | 512^3 | ~20 ms | Multi-threaded |
| VTK-m Flying Edges (GPU) | A100 | 512^3 | ~2 ms | CUDA via VTK-m |
| This project (CPU) | M1 | 500x500x100 | 6--14 ms | Single isovalue |
| **This project (GPU, est.)** | **M1** | **500x500x100** | **2.5--4.3 ms** | **Single isovalue** |
| **This project (GPU, est.)** | **M3** | **500x500x100** | **1.5--2.7 ms** | **Single isovalue** |

[ESTIMATE for "this project GPU" rows; others are [CONFIRMED] from cited sources]

---

## 5. Integration with Metal Rendering Pipeline

### 5.1 Compute-to-Render Pipeline

The key architectural advantage of GPU Marching Cubes is that the generated vertex buffer never leaves the GPU. The pipeline flows:

```
┌──────────────────────────────────────────────────────────────────┐
│                    Metal Command Buffer                          │
│                                                                  │
│  ┌─────────────────┐     ┌─────────────────┐                    │
│  │  Compute Pass    │ ──> │  Render Pass     │                   │
│  │                  │     │                  │                    │
│  │  classify()      │     │  drawPrimitives  │                   │
│  │  prefixSum()     │     │  (indirect)      │                   │
│  │  generate()      │     │                  │                   │
│  │  → vertexBuffer  │     │  reads:          │                   │
│  │  → indirectArgs  │     │   vertexBuffer   │                   │
│  │                  │     │   indirectArgs   │                   │
│  └─────────────────┘     └─────────────────┘                    │
└──────────────────────────────────────────────────────────────────┘
```

**Critical requirement**: The vertex buffer produced by the compute pass must use `MTLResourceStorageModePrivate` (GPU-only memory). This provides the best bandwidth and avoids any CPU-visible mapping overhead.

### 5.2 Avoiding CPU Readback

The entire pipeline runs without any CPU readback by using:

1. **Indirect draw arguments**: The compute pass writes `totalVertices` into a small buffer that the render pass reads as indirect draw arguments. No `waitUntilCompleted()` or `contents()` call needed.

2. **Private storage mode**: Both the vertex buffer and the indirect arguments buffer use `StorageModePrivate`, keeping all data on the GPU.

3. **No CPU vertex count query**: The CPU never needs to know how many triangles were generated. If needed for statistics, a separate shared-mode buffer can be used without blocking the render pipeline.

### 5.3 Synchronization

Metal's command buffer execution model provides implicit synchronization between compute and render passes within the same command buffer. The key rules:

1. **Within a command buffer**: Compute pass encoded before render pass is guaranteed to complete before the render pass begins (write-after-read hazard handled by Metal).

2. **Between command buffers**: Use `MTLEvent` or `MTLFence` for cross-queue synchronization. Not needed if compute and render are in the same command buffer.

3. **Between frames**: Double-buffered resources require tracking via a semaphore:

```cpp
// C++ pseudo-code for frame synchronization
dispatch_semaphore_t frameSemaphore = dispatch_semaphore_create(2); // double buffer

void renderFrame() {
    dispatch_semaphore_wait(frameSemaphore, DISPATCH_TIME_FOREVER);

    uint frameIdx = currentFrame % 2;
    auto* cmdBuf = commandQueue->commandBuffer();

    // Compute pass: write to buffers[frameIdx]
    encodeComputePass(cmdBuf, buffers[frameIdx]);

    // Render pass: read from buffers[frameIdx]
    encodeRenderPass(cmdBuf, buffers[frameIdx]);

    cmdBuf->addCompletedHandler(^(MTL::CommandBuffer*) {
        dispatch_semaphore_signal(frameSemaphore);
    });

    cmdBuf->commit();
    currentFrame++;
}
```

### 5.4 Integration with Existing Engine Architecture

The existing `MetalGraphicsDevice::computeDispatch()` method (lines 288--362 of `metalGraphicsDevice.cpp`) creates a **separate** command buffer for compute work, which commits independently. This means there is a CPU-GPU synchronization point between compute and render.

For GPU Marching Cubes, the compute and render passes should be encoded into the **same** command buffer to avoid synchronization overhead. This requires extending the engine's compute infrastructure:

**Option A**: Add a `computeDispatchInline()` method that encodes compute work into the current frame's command buffer (the one used for render passes).

**Option B**: Refactor `onFrameStart()` / `onFrameEnd()` to support compute-before-render within a single command buffer.

**Recommendation**: Option A is simpler and non-breaking. The existing `computeDispatch()` remains for standalone compute tasks, while `computeDispatchInline()` is used when compute output feeds directly into rendering.

### 5.5 LOD Strategies

For real-time isosurface updates, LOD can reduce computation cost:

1. **Volume downsampling**: Extract isosurface from a 250x250x50 volume (1/8 cells) when the camera is far or during fast motion. Full resolution when stable. This gives ~8x speedup.

2. **Adaptive resolution per axis**: For the 500x500x100 Isabel dataset, the Z-axis is already coarse (100 slices). Downsample only XY to 250x250x100 for a 4x speedup.

3. **Region-of-interest extraction**: For surgical tracking, only recompute the isosurface in a bounding box around the instrument (e.g., 64x64x64 subvolume). This reduces cell count from 25M to 262K -- a 95x reduction.

4. **Progressive refinement**: Start with coarse LOD, progressively refine while user interacts. Similar to the terrain tiling LOD system already in the geo subproject.

---

## 6. Production Considerations

### 6.1 Degenerate Triangles

The MC algorithm can produce degenerate triangles (zero-area) when:
- The isovalue exactly equals a corner value (edge interpolation produces t=0 or t=1).
- Two or three vertices of a triangle coincide.

**Mitigation**: In the GPU kernel, apply a small epsilon to the interpolation parameter:
```metal
float t = clamp((iso - v0) / (v1 - v0 + 1e-10f), 0.001f, 0.999f);
```

### 6.2 Cracks at Volume Boundaries

Cracks can appear at the edges of subvolumes when using chunked processing. This is not an issue for single-volume extraction but becomes relevant for incremental updates:

**Mitigation**: Extend each subvolume by 1 voxel in each direction (ghost layer). During incremental updates, recompute the 1-voxel boundary ring around the changed region.

### 6.3 Interpolation Quality

Linear interpolation along edges (as in the current CPU implementation) is standard and sufficient for most medical visualization. Higher-order interpolation options:

- **Trilinear** (current): Simple, fast, C0 continuous.
- **Tricubic** (Catmull-Rom): Smoother normals, 64 volume reads per interpolation point. 8x more bandwidth.
- **Gradient-based**: Use the scalar field gradient for better vertex placement (Kobbelt et al. 2001).

**Recommendation**: Keep linear interpolation for the GPU implementation. The quality improvement from tricubic does not justify the 8x bandwidth increase. Smooth normals are better achieved via post-processing (see 6.4).

### 6.4 Normal Generation Strategies

The current CPU implementation computes normals via central differences at each vertex position, requiring 6 additional trilinear samples per vertex (6 `sampleTrilinear` calls). On GPU:

1. **Central differences from 3D texture** (recommended): 6 texture reads per vertex, but the texture cache makes this efficient. The 3D texture's hardware trilinear filtering handles sub-voxel positions automatically.

```metal
float3 computeNormal(texture3d<float, access::sample> vol, float3 worldPos,
                     float3 domainMin, float3 domainSize, float3 texelSize)
{
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float3 uvw = (worldPos - domainMin) / domainSize;
    float3 h = texelSize * 0.5;

    float dx = vol.sample(s, uvw + float3(h.x, 0, 0)).r
             - vol.sample(s, uvw - float3(h.x, 0, 0)).r;
    float dy = vol.sample(s, uvw + float3(0, h.y, 0)).r
             - vol.sample(s, uvw - float3(0, h.y, 0)).r;
    float dz = vol.sample(s, uvw + float3(0, 0, h.z)).r
             - vol.sample(s, uvw - float3(0, 0, h.z)).r;

    return normalize(float3(-dx, -dy, -dz)); // negate for outward-pointing
}
```

2. **Face normals**: No additional texture reads, but produces faceted appearance. Not suitable for medical visualization.

3. **Pre-computed gradient volume**: Store a 3D texture of gradients (3 floats per voxel). Requires 3x memory but only 1 texture read per vertex for the normal. Best when the volume is static and normals are needed at high quality.

**Recommendation**: Option 1 (central differences from 3D texture) for the initial implementation. The hardware texture sampler makes this efficient and matches the current CPU behavior.

### 6.5 Multi-Isosurface Extraction

The current demo extracts 5 isosurface layers. On GPU, there are two approaches:

**Approach A -- Sequential dispatches**: Run the full 3-pass pipeline 5 times, once per isovalue. Each produces an independent vertex buffer. Total: 5x single-isovalue cost.

**Approach B -- Batched classification**: A single classify pass computes cube indices and triangle counts for ALL isovalues simultaneously:

```metal
// Classify for K isovalues in one pass
kernel void marchingCubes_classify_multi(
    texture3d<float>    volume      [[texture(0)]],
    device uint*        triCounts   [[buffer(0)]],  // K * totalCells entries
    device uint8_t*     cubeIndices [[buffer(1)]],  // K * totalCells entries
    constant MCParams*  params      [[buffer(2)]],  // array of K param sets
    constant uint&      numIsovalues [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    // ... read 8 corner values once ...
    for (uint k = 0; k < numIsovalues; k++) {
        // compute cube index for params[k].isovalue
        // write to triCounts[k * totalCells + cellIdx]
    }
}
```

The volume reads are shared across isovalues, saving ~80% of the bandwidth for Pass 1. Passes 2 and 3 still run per-isovalue.

**Estimated savings**: For 5 isovalues, Approach B saves ~4 ms on M1 by eliminating 4 redundant volume reads in the classify pass.

### 6.6 Incremental Updates

For real-time surgical tracking where the volume changes in a localized region per frame:

1. **Dirty region tracking**: Maintain a 3D bitmask or list of changed blocks (e.g., 8x8x8 blocks). Only the blocks in the changed region need reclassification and vertex regeneration.

2. **Partial texture upload**: Metal's `replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:` uploads only the changed subregion of the 3D texture.

3. **Block-based MC**: Divide the volume into fixed-size blocks (e.g., 32x32x32). Each block has its own vertex buffer segment. Only recompute blocks that overlap the dirty region.

```
Volume blocks:         Dirty region:        Recompute:
┌──┬──┬──┬──┐         ┌──┬──┬──┬──┐        ┌──┬──┬──┬──┐
│  │  │  │  │         │  │  │  │  │        │  │  │  │  │
├──┼──┼──┼──┤         ├──┼──┼──┼──┤        ├──┼──┼──┼──┤
│  │  │  │  │         │  │XX│XX│  │        │  │##│##│  │
├──┼──┼──┼──┤         ├──┼──┼──┼──┤        ├──┼──┼──┼──┤
│  │  │  │  │         │  │XX│XX│  │        │  │##│##│  │
├──┼──┼──┼──┤         ├──┼──┼──┼──┤        ├──┼──┼──┼──┤
│  │  │  │  │         │  │  │  │  │        │  │  │  │  │
└──┴──┴──┴──┘         └──┴──┴──┴──┘        └──┴──┴──┴──┘
```

Only 4 of 16 blocks need recomputation -- a 4x speedup for this example. For typical surgical instrument tracking (instrument tip in a 3--5 cm region of a 20 cm field), the dirty region covers <5% of blocks, giving 20x or greater speedup.

---

## 7. Recommended Implementation Plan

### Phase 1: Foundation (Priority: Critical, Estimated: 3--4 days)

**Goal**: End-to-end GPU MC for a single isovalue with visual output.

1. **Upload Volume3D to Metal 3D texture**
   - Add `Volume3D::toMetal3DTexture(MTL::Device*)` helper.
   - Use `MTLPixelFormatR32Float`, `StorageModePrivate` with blit copy.
   - Wire into the existing `MetalGraphicsDevice` texture creation path.

2. **Create MC lookup table buffers**
   - Upload `edgeTable[256]` and `triTable[256][16]` as Metal buffers (constant address space).
   - Create `triCountTable[256]` (precomputed from triTable).

3. **Implement Classify kernel** (`marchingCubes_classify.metal`)
   - 3D dispatch: `dispatchThreads(cellDims, threadsPerThreadgroup(8,8,4))`
   - Output: `triCounts[]` and `cubeIndices[]` buffers.

4. **Implement Prefix Sum** (`marchingCubes_scan.metal`)
   - Two-level Blelloch scan with `simd_prefix_exclusive_sum`.
   - Test with known inputs, verify against CPU scan.

5. **Implement Generate kernel** (`marchingCubes_generate.metal`)
   - Output: compact 24-byte vertices (pos3 + normal3) as triangle soup.
   - Normals via central differences from 3D texture.

6. **Indirect draw integration**
   - Write indirect draw arguments from compute.
   - Add lightweight vertex shader that reads from compact buffer and synthesizes the full vertex layout.
   - Render via `drawPrimitives(indirectBuffer:)`.

7. **Add `MetalMarchingCubesPass` class**
   - Follows the `MetalVolumeRaycastPass` / `MetalTaaPass` decomposition pattern.
   - Owns compute pipeline states, buffers, and dispatch logic.
   - Lazy resource creation on first use.

**Deliverable**: Single isosurface rendered from GPU compute output, no CPU readback.

### Phase 2: Performance Optimization (Priority: High, Estimated: 2--3 days)

1. **Stream compaction of active voxels** -- skip empty cells in Pass 3.
2. **Batched multi-isovalue classification** -- shared volume reads across 5 isovalues.
3. **Inline compute dispatch** -- encode compute + render in same command buffer.
4. **Double-buffered output** -- overlap compute frame N with render frame N-1.
5. **Tuned threadgroup sizes** -- profile with Xcode GPU Profiler to find optimal TG dimensions.

**Deliverable**: 5 isosurface layers at <10 ms total on M3.

### Phase 3: Real-Time Surgical Tracking (Priority: High, Estimated: 2--3 days)

1. **Block-based MC** -- 32x32x32 blocks for incremental updates.
2. **Dirty region tracking** -- recompute only changed blocks.
3. **Partial 3D texture upload** -- Metal region replacement for changed subvolumes.
4. **LOD system** -- adaptive resolution based on camera distance.
5. **Latency optimization** -- minimize frames of delay between volume update and display.

**Deliverable**: Sub-5 ms isosurface update for localized volume changes.

### Phase 4: Integration and Polish (Priority: Medium, Estimated: 1--2 days)

1. **Bridge to existing `isosurfaceMeshBridge`** -- GPU MC output as alternative to CPU MC.
2. **Fallback path** -- maintain CPU MC for platforms without compute support (future Vulkan/WebGPU).
3. **Memory budget management** -- configurable maximum output buffer sizes.
4. **Profiling annotations** -- MTLCommandBuffer debug labels for Xcode GPU Profiler.
5. **Unit tests** -- verify GPU MC output against CPU MC for known volumes.

### Summary of Files to Create/Modify

**New files**:
- `canvas/shaders/metal/compute/marchingCubes_classify.metal` -- Classify kernel
- `canvas/shaders/metal/compute/marchingCubes_scan.metal` -- Prefix sum kernels
- `canvas/shaders/metal/compute/marchingCubes_generate.metal` -- Vertex generation kernel
- `canvas/shaders/metal/compute/marchingCubes_compact.metal` -- Stream compaction kernel (Phase 2)
- `canvas/engine/platform/graphics/metal/metalMarchingCubesPass.h` -- Pass class
- `canvas/engine/platform/graphics/metal/metalMarchingCubesPass.cpp` -- Pass implementation
- `viz/algorithms/gpuMarchingCubes.h` -- High-level GPU MC interface (wraps MetalMarchingCubesPass)
- `viz/algorithms/gpuMarchingCubes.cpp` -- GPU MC orchestration

**Modified files**:
- `canvas/engine/platform/graphics/metal/metalGraphicsDevice.h` -- Add `MetalMarchingCubesPass` member + inline compute method
- `canvas/engine/platform/graphics/metal/metalGraphicsDevice.cpp` -- Implement inline compute dispatch
- `canvas/engine/platform/graphics/graphicsDevice.h` -- Add virtual `executeMarchingCubesPass()` or generic inline compute API
- `viz/bridge/isosurfaceMeshBridge.h` -- Add GPU path option
- `canvas/CMakeLists.txt` -- Add new .metal files to Metal compilation
- `viz/CMakeLists.txt` -- Add new source files

---

## 8. References

### Primary Sources

1. Lorensen, W.E.; Cline, H.E. "Marching Cubes: A High Resolution 3D Surface Construction Algorithm." *SIGGRAPH* 1987.

2. Dyken, C.; Ziegler, G.; Theobalt, C.; Seidel, H.P. "High-speed Marching Cubes using HistoPyramids." *Computer Graphics Forum* 27(8), 2028--2039, 2008.
   - https://onlinelibrary.wiley.com/doi/10.1111/j.1467-8659.2008.01182.x

3. Schroeder, W.; Maynard, R.; Geveci, B. "Flying Edges -- A High-Performance Scalable Isocontouring Algorithm." *IEEE Symposium on Large Data Analysis and Visualization (LDAV)*, 2015.
   - https://www.researchgate.net/publication/282975362_Flying_Edges_A_High-Performance_Scalable_Isocontouring_Algorithm

4. Usher, W. "WebGPU Marching Cubes." Blog post, April 2024.
   - https://www.willusher.io/graphics/2024/04/22/webgpu-marching-cubes/

5. Harris, M.; Sengupta, S.; Owens, J.D. "Parallel Prefix Sum (Scan) with CUDA." *GPU Gems 3*, Chapter 39.
   - https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda

### Metal-Specific Sources

6. Kieber-Emmons, M. "Efficient Parallel Prefix Sum in Metal for Apple M1." Medium, 2021.
   - https://kieber-emmons.medium.com/efficient-parallel-prefix-sum-in-metal-for-apple-m1-9e60b974d62

7. Kieber-Emmons, M. "Optimizing Parallel Reduction in Metal for Apple M1." Medium, 2021.
   - https://kieber-emmons.medium.com/optimizing-parallel-reduction-in-metal-for-apple-m1-8e8677b49b01

8. Apple. "Calculating Threadgroup and Grid Sizes." Metal Documentation.
   - https://developer.apple.com/documentation/metal/compute_passes/calculating_threadgroup_and_grid_sizes

9. Apple. "Optimize Metal Performance for Apple Silicon Macs." WWDC 2020, Session 10632.
   - https://developer.apple.com/videos/play/wwdc2020/10632/

10. Apple. "Scale Compute Workloads Across Apple GPUs." WWDC 2022, Session 10159.
    - https://developer.apple.com/videos/play/wwdc2022/10159/

11. Turner, P. "Metal Benchmarks: Apple GPU Microarchitecture." GitHub.
    - https://github.com/philipturner/metal-benchmarks

12. Apple. "Metal Feature Set Tables." Developer Documentation.
    - https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf

### GPU MC Implementations

13. NVIDIA. "CUDA Samples: Marching Cubes." GitHub.
    - https://github.com/tpn/cuda-samples/blob/master/v8.0/2_Graphics/marchingCubes/marchingCubes.cpp

14. Smistad, E. "Marching Cubes Implementation using OpenCL and OpenGL." Blog post.
    - https://www.eriksmistad.no/marching-cubes-implementation-using-opencl-and-opengl/

15. bones164. "GPUPrefixSums: A Collection of Prefix Sum Algorithms in CUDA, D3D12, Unity and WGPU." GitHub.
    - https://github.com/b0nes164/GPUPrefixSums

16. Oreate AI. "Detailed Implementation of the Marching Cubes Algorithm on GPU in UE5." Blog post, January 2026.
    - https://www.oreateai.com/blog/detailed-implementation-of-the-marching-cubes-algorithm-on-gpu-in-ue5/89f79911ce372b136850f6ff0b8a25c8

### Performance Benchmarks

17. Gallagher, I. et al. "Apple vs. Oranges: Evaluating the Apple Silicon M-Series SoCs for HPC Performance and Efficiency." arXiv:2502.05317, February 2025.
    - https://arxiv.org/abs/2502.05317

18. Apple Developer Forums. "Generating Vertex Data in Compute Shader." Thread 733428.
    - https://developer.apple.com/forums/thread/733428

19. Tellusim Technologies. "MultiDrawIndirect and Metal."
    - https://tellusim.com/metal-mdi/

### Algorithm Comparisons

20. Kitware. "Really Fast Isocontouring." Blog post.
    - https://www.kitware.com/really-fast-isocontouring/

21. Levien, R. "Prefix Sum on Portable Compute Shaders." Blog post, November 2021.
    - https://raphlinus.github.io/gpu/2021/11/17/prefix-sum-portable.html

22. NVIDIA. "CUDA Pro Tip: Optimized Filtering with Warp-Aggregated Atomics." Developer Blog.
    - https://developer.nvidia.com/blog/cuda-pro-tip-optimized-filtering-warp-aggregated-atomics/

---

## Appendix A: Existing Code Inventory

### Current CPU Marching Cubes (`viz/algorithms/marchingCubes.h`)
- Header-only, `MarchingCubes::extract()` static method
- Output: `IsosurfaceMesh` (vector of `IsosurfaceVertex{pos, normal}` + vector of `uint32_t` indices)
- Normal computation: central-difference gradient via `Volume3D::sampleTrilinear()`
- No vertex deduplication (duplicate vertices on shared cell edges)
- Lookup tables: `kEdgeTable[256]` (uint16_t) + `kTriTable[256][16]` (int8_t)

### Isosurface Bridge (`viz/bridge/isosurfaceMeshBridge.h`)
- Packs `IsosurfaceMesh` into engine's 14-float interleaved vertex layout (56 bytes)
- Creates `VertexBuffer`, `IndexBuffer`, `Mesh`, `StandardMaterial`
- Computes tangents from normals, sets trivial UVs (0,0)
- Returns `IsosurfaceBridgeResult{mesh, material, vertexBuffer, indexBuffer}`

### Metal Compute Infrastructure
- `MetalComputePipeline` (`metalComputePipeline.h/cpp`): Shader-keyed pipeline state cache
- `Compute` class (`compute.h`): Wraps shader + texture parameters + dispatch dimensions
- `MetalGraphicsDevice::computeDispatch()`: Creates separate command buffer, encodes compute, commits
- Workgroup size currently hardcoded to 8x8x1 (from edge-detect example)
- No buffer binding support yet (only texture parameters)

### Metal Indirect Command Buffer API (available in metal-cpp)
- `MTL::IndirectCommandBufferDescriptor` -- full API available
- `MTL::IndirectCommandBuffer` -- create, reset, access commands
- `MTL::IndirectRenderCommand` -- drawPrimitives, drawIndexedPrimitives, setVertexBuffer
- `MTL::IndirectComputeCommand` -- concurrentDispatchThreadgroups, setKernelBuffer

### Volume Data (`viz/volume.h`)
- `Volume3D`: dims (Vec3i), spacing (Vec3f), domain (Domain3D), data (vector<float>)
- `sampleTrilinear()`: world-position trilinear interpolation
- Isabel data: 500x500x100, float, normalized [0,1], domain normalized to +/-10 units

## Appendix B: Metal Prefix Sum -- Implementation Sketch

A complete two-level prefix sum for Metal, handling up to 1024^2 = ~1M elements per level. For 24.65M elements, a three-level scan is needed. The structure:

```
Level 1: 24,074 threadgroups, each scanning 1024 elements
         → 24,074 block sums

Level 2: 24 threadgroups, each scanning 1024 elements of block sums
         → 24 level-2 block sums

Level 3: 1 threadgroup scanning 24 level-2 block sums
         → scan complete

Propagation (reverse):
Level 3 sums → add to Level 2 blocks
Level 2 sums → add to Level 1 blocks
```

Total dispatches: 3 (scan) + 2 (propagate) = 5 dispatches for the prefix sum alone.

**Alternative**: Use `simd_prefix_exclusive_sum` with a "raking" pattern where each thread processes multiple elements sequentially. With 1024 threads each processing 24 elements, a single threadgroup can scan 24,576 elements. This reduces Level 1 to ~1007 threadgroups and may eliminate Level 3 entirely.

## Appendix C: Metal Shader Key Constants

```metal
// Shared constants for all MC shaders

// Maximum triangles per cube configuration = 5
constant uint MC_MAX_TRIS_PER_CELL = 5;

// Maximum vertices per cube configuration = 15 (5 tris x 3 verts)
constant uint MC_MAX_VERTS_PER_CELL = 15;

// Compact vertex size: position (float3) + normal (float3) = 24 bytes
constant uint MC_VERTEX_STRIDE = 24;

// Edge connectivity: edgeConn[edgeIndex] = {corner0, corner1}
constant uint2 edgeConn[12] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},  // bottom face
    {4, 5}, {5, 6}, {6, 7}, {7, 4},  // top face
    {0, 4}, {1, 5}, {2, 6}, {3, 7}   // vertical edges
};

// Corner offsets: cornerOffset[i] = {dx, dy, dz} for the 8 cube corners
constant uint3 cornerOffset[8] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}
};
```
