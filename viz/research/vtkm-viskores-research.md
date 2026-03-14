# VTK-m / Viskores: Comprehensive Research for Custom Engine Integration

**Date:** 2026-03-12
**Context:** Evaluating VTK-m (now Viskores) for potential integration with the VisuTwin-Viz custom C++ visualization framework (Metal rendering, ImGui, own algorithms for marching cubes, FTLE, streamlines, pathlines, particle advection)

---

## 1. Overview and Project Status

### 1.1 What Is VTK-m?

VTK-m is a toolkit of scientific visualization algorithms designed for emerging processor architectures. Unlike VTK (the Visualization Toolkit), VTK-m is built from the ground up for **fine-grained concurrency** -- every algorithm is designed to expose parallelism at the finest possible level (per-element), making it suitable for GPUs and many-core CPUs.

**Key distinction from VTK:** VTK is a large monolithic framework with its own rendering pipeline, I/O, and windowing. VTK-m is a focused **algorithm library** that can be used standalone or embedded in VTK, ParaView, VisIt, or Ascent. It has no mandatory dependency on VTK.

### 1.2 Rename to Viskores (2025)

As of 2025, VTK-m has been **rebranded as Viskores** and accepted into the High Performance Software Foundation (HPSF) under the Linux Foundation. The migration involved:

- Moving from Kitware's GitLab to GitHub: https://github.com/Viskores/viskores
- Comprehensive namespace/identifier rename from `vtk-m`/`vtkm` to `viskores`
- Developer Certificate of Origin (DCO) adoption
- All future development happens in the Viskores repository

VTK 9.5+ has transitioned its accelerator dependency from VTK-m to Viskores, though the VTK Accelerator API remains backward-compatible.

**For this document:** "VTK-m" and "Viskores" are used interchangeably. The API namespace is transitioning from `vtkm::` to `viskores::`. Code examples use the established `vtkm::` namespace since documentation is more mature.

### 1.3 License

BSD 3-clause (OSI-approved). Fully permissible for commercial and proprietary use.

---

## 2. Architecture and Design Philosophy

### 2.1 Core Design Principles

1. **Pervasive parallelism.** Every algorithm is expressed as massively parallel operations. There are no serial-first algorithms later parallelized -- parallelism is the foundation.

2. **Performance portability.** Write once, compile for any backend. The same algorithm source targets CUDA, HIP (AMD), OpenMP, TBB, Kokkos, and serial -- with no code changes.

3. **Zero-overhead abstraction (goal).** Template-based code generation means the abstraction layer compiles away. The overhead vs. hand-written CUDA is measured at **<40%**, trending toward zero as data size grows (see Section 5).

4. **Separation of concerns.** Two distinct environments:
   - **Control environment** (`vtkm::cont`): Runs on CPU, manages data, schedules work. Analogous to CUDA host code.
   - **Execution environment** (`vtkm::exec`): Runs on device (GPU/many-core), processes data. Analogous to CUDA device code.

5. **Data-parallel primitives.** Algorithms are composed from well-known parallel primitives (scan, sort, reduce, scatter) rather than hand-tuned kernel code. This enables portability.

### 2.2 The Worklet System

Worklets are the fundamental unit of computation -- small, stateless functors that operate on a single element. VTK-m handles scheduling, dispatch, and parallelism around them.

**Worklet types:**

| Worklet Type | Description | Use Case |
|---|---|---|
| `WorkletMapField` | Maps input fields to output fields 1:1 | Per-point/per-cell scalar operations |
| `WorkletMapTopology` | Maps across topological relationships (cell-to-point, point-to-cell) | Gradient computation, averaging |
| `WorkletReduceByKey` | Groups values by key, reduces each group | Histogram, connected components |
| `WorkletPointNeighborhood` | Access to 3D structured neighborhood | Stencil operations, convolution |
| `WorkletVisitCellsWithPoints` | Visit each cell with access to its points | Marching cubes classification |
| `WorkletVisitPointsWithCells` | Visit each point with access to its cells | Point averaging |

**Example -- a simple magnitude worklet:**

```cpp
class ComputeMagnitude : public vtkm::worklet::WorkletMapField
{
public:
  using ControlSignature = void(FieldIn inputVectors, FieldOut outputMagnitudes);
  using ExecutionSignature = void(_1, _2);

  VTKM_EXEC void operator()(const vtkm::Vec3f& vec, vtkm::Float32& mag) const
  {
    mag = vtkm::Magnitude(vec);
  }
};
```

**Why worklets are well-designed:**
- **Declarative I/O.** The `ControlSignature` declares what data flows in and out. The framework handles memory allocation, transfer, and binding.
- **Stateless and serial.** Each worklet invocation sees only its own element -- no shared mutable state, no synchronization, no race conditions by construction.
- **Composable.** Complex algorithms are built by chaining worklets through dispatchers.
- **Portable.** The same worklet compiles for CUDA threads, OpenMP parallel loops, TBB tasks, etc.

### 2.3 The ArrayHandle System

`ArrayHandle<T, StorageTag>` is VTK-m's core data abstraction -- a smart, reference-counted array that manages data across host and device memory.

**Key properties:**

1. **Lazy transfer.** Data is only copied between host and device when actually needed. If an array is created on the host and used on the GPU, transfer happens automatically on first GPU access. If results stay on GPU for the next filter, no transfer occurs.

2. **Dual-copy management.** An ArrayHandle may maintain up to two copies (host + device). Validity is tracked per copy. When you call `ReadPortal()` on the host after GPU execution, VTK-m automatically syncs.

3. **Zero-copy wrapping.** External data can be wrapped without copying:
   ```cpp
   float* myData = ...;
   auto handle = vtkm::cont::make_ArrayHandle(myData, numValues, vtkm::CopyFlag::Off);
   ```

4. **Move semantics.** Safely transfer ownership from `std::vector`:
   ```cpp
   std::vector<float> data = ...;
   auto handle = vtkm::cont::make_ArrayHandleMove(std::move(data));
   ```

5. **Preparation API.** Explicit methods for device-side access:
   - `PrepareForInput(device, token)` -- read-only on device
   - `PrepareForOutput(numValues, device, token)` -- allocate + write-only
   - `PrepareForInPlace(device, token)` -- read-write on device

**Fancy (implicit) ArrayHandle types -- zero storage:**

| Type | Description |
|---|---|
| `ArrayHandleConstant` | All elements have the same value |
| `ArrayHandleIndex` | Sequential 0, 1, 2, ... |
| `ArrayHandleCounting` | Arithmetic sequence with start + step |
| `ArrayHandleUniformPointCoordinates` | 3D uniform grid coordinates computed on-the-fly |
| `ArrayHandleCartesianProduct` | Rectilinear grid from three 1D arrays |
| `ArrayHandleRandomUniformReal` | Random values without storage |
| `ArrayHandleRandomStandardNormal` | Normal distribution values |

**Transform/view ArrayHandles:**

| Type | Description |
|---|---|
| `ArrayHandleCast<T>` | On-the-fly type conversion |
| `ArrayHandlePermutation` | Reindexed view of another array |
| `ArrayHandleZip` | Pairs two arrays element-wise |
| `ArrayHandleView` | Sub-range window into another array |
| `ArrayHandleExtractComponent` | Scalar slice of a vector array |
| `ArrayHandleGroupVec<N>` | Groups consecutive scalars into `Vec<N>` |
| `ArrayHandleCompositeVector` | Combines separate component arrays into vectors |
| `ArrayHandleDiscard` | Write-only black hole (for unused outputs) |
| `ArrayHandleDecorator` | User-defined transform over source arrays |
| `ArrayHandleSOA` | Structure-of-arrays layout for vectors |

**Why this design is powerful:**
- Implicit arrays mean a 500x500x100 uniform grid's 25 million point coordinates consume **zero memory** -- they're computed on-the-fly during kernel execution.
- Transform arrays avoid materializing intermediate results (e.g., casting float32 to float64 for a computation without allocating a second array).
- The `UnknownArrayHandle` provides runtime polymorphism over any ArrayHandle type, enabling generic filter interfaces without template explosion.

### 2.4 Data Model

VTK-m's data model is lightweight compared to VTK:

- **`DataSet`**: Container holding coordinate systems, cell sets, and fields.
- **`CellSet`**: Describes topology (structured, explicit, permutation).
  - `CellSetStructured<3>`: Regular 3D grid (no explicit connectivity stored).
  - `CellSetExplicit`: Unstructured mesh with explicit connectivity arrays.
  - `CellSetSingleType`: Optimized explicit mesh where all cells share one shape.
- **`Field`**: Named array associated with points, cells, or whole mesh.
- **`CoordinateSystem`**: Named association of an array as spatial coordinates.

### 2.5 Memory Management

- **Automatic host-device synchronization.** No manual `cudaMemcpy` or `MTLBuffer` staging.
- **Reference counting.** ArrayHandles are shallow-copied (shared pointers internally). Deep copy requires explicit `DeepCopyFrom()` or `ArrayCopy()`.
- **Resource release.** `ReleaseResourcesExecution()` frees device memory; `ReleaseResources()` frees all.
- **Token-based access.** Portals are obtained with tokens that track lifetime and prevent concurrent access violations.
- **No global state.** Each ArrayHandle independently manages its memory.

---

## 3. Available Algorithms and Filters

### 3.1 Complete Filter Catalog

All filters are GPU-accelerated when a GPU backend is enabled. Organized by module:

**Contouring / Isosurface:**
- `Contour` -- Marching Cubes (unstructured) or Flying Edges (structured 3D)
- `Slice` -- Intersect mesh with implicit surface
- `ClipWithField` -- Remove regions by scalar threshold
- `ClipWithImplicitFunction` -- Remove regions by implicit function

**Flow Analysis:**
- `Streamline` -- Steady-state flow tracing (RK4)
- `Pathline` -- Time-varying flow tracing
- `StreamSurface` -- Surface generation from streamline bundles
- `LagrangianCoherentStructures` -- FTLE/LCS computation
- `ParticleAdvection` -- Generic particle advection

**Vector Analysis:**
- `Gradients` -- Scalar/vector gradient computation
- `SurfaceNormals` -- Surface normal generation
- `VectorMagnitude` -- Magnitude computation
- `CrossProduct`, `DotProduct`

**Geometry:**
- `CleanGrid` -- Explicit cell set conversion, deduplication
- `ExternalFaces` -- Extract surface of volume
- `ExtractGeometry` -- Extract cells by implicit function
- `ExtractStructured` -- Sub-sample structured grids
- `GhostCellRemove` -- Remove ghost/halo cells
- `Threshold` -- Extract cells by scalar range
- `Tetrahedralize`, `Triangulate` -- Cell decomposition
- `Tube` -- Tube geometry from polylines
- `VertexClustering` -- Geometric simplification
- `Shrink` -- Scale cells toward centroids
- `SplitSharpEdges` -- Normal-based edge splitting
- `ConvertToPointCloud`

**Field Operations:**
- `CellAverage` -- Point-to-cell averaging
- `PointAverage` -- Cell-to-point averaging
- `PointElevation` -- Elevation scalar generation
- `PointTransform` -- Geometric transforms
- `FieldToColors` -- Scalar-to-color mapping
- `CompositeVectors` -- Combine vector components
- `LogValues` -- Logarithmic transform
- `Warp` -- Field-based displacement
- `GenerateIds`
- `CylindricalCoordinateSystemTransform`, `SphericalCoordinateSystemTransform`

**Connected Components:**
- `CellSetConnectivity` -- Topological connectivity
- `ImageConnectivity` -- Value-based connectivity

**Statistics / Density:**
- `Histogram` -- Scalar histogram
- `Statistics` -- Mean, variance, skewness, kurtosis
- `ParticleDensityNearestGridPoint`
- `ParticleDensityCloudInCell`

**Mesh Quality:**
- `CellMeasures` -- Cell size/volume/area
- `GhostCellClassify`
- `MeshQuality` -- Various quality metrics

**Resampling:**
- `Probe` -- Interpolate fields at arbitrary locations
- `HistSampling`

**Multi-Block:**
- `AMRArrays` -- Adaptive mesh refinement support
- `MergeDataSets` -- Combine multiple datasets

**Compression:**
- `ZFPCompressor1D/2D/3D`, `ZFPDecompressor1D/2D/3D` -- ZFP lossy compression

### 3.2 Algorithms Directly Relevant to VisuTwin

| VisuTwin Feature | VTK-m Equivalent | Notes |
|---|---|---|
| Marching cubes | `Contour` (Flying Edges for structured) | Flying Edges is state-of-the-art, faster than classic MC |
| FTLE/LCS | `LagrangianCoherentStructures` | Full FTLE computation with flow map |
| Streamlines | `Streamline` | RK4 integration, GPU-parallel |
| Pathlines | `Pathline` | Time-varying, GPU-parallel |
| Particle advection | `ParticleAdvection` | Foundation for all flow algorithms |
| Gradient computation | `Gradients` | Multi-field gradient |
| Surface normals | `SurfaceNormals` | Point/cell normals |
| External faces | `ExternalFaces` | Surface extraction from volumes |

---

## 4. Backend / Device System

### 4.1 Available Backends

| Backend | GPU/CPU | Requirements | Status |
|---|---|---|---|
| **Serial** | CPU (1 thread) | None (always available) | Stable, good for debugging |
| **OpenMP** | CPU (multi-thread) | OpenMP 4.0+ compiler support | Stable |
| **TBB** | CPU (multi-thread) | Intel oneTBB library | Stable |
| **CUDA** | NVIDIA GPU | CUDA Toolkit 9.2 or >=10.2, nvcc | Stable, primary GPU target |
| **Kokkos** | CPU or GPU | Kokkos 3.7+ library | Stable; inherits Kokkos device |

### 4.2 Metal / Apple GPU Support

**VTK-m has NO native Metal backend.** This is a critical finding for the VisuTwin project.

The possible paths to Apple GPU compute through VTK-m are:

1. **Kokkos SYCL backend -> Metal**: Kokkos has a SYCL backend, and there is experimental work on SYCL-to-Metal translation (via AdaptiveCpp/hipSYCL). This is **not production-ready** as of early 2026. The fundamental challenge is that Metal is a dual-source API (separate shader language) while SYCL/CUDA are single-source.

2. **OpenMP on Apple Silicon**: Works today. Apple's M-series chips have high core counts (up to 16P+4E on M4 Max) and VTK-m's OpenMP backend will use all cores. No GPU acceleration, but strong CPU parallelism.

3. **TBB on Apple Silicon**: Works today via Homebrew/vcpkg. Similar CPU-only parallelism.

4. **None of these target the Apple GPU.** For GPU compute on Apple Silicon, you must use Metal compute shaders directly (as VisuTwin already does).

**Practical implication:** VTK-m cannot replace VisuTwin's Metal compute shaders for GPU execution on Apple hardware. It can supplement CPU-side parallel algorithms (OpenMP/TBB) or be used in a cross-platform context where NVIDIA/AMD GPUs are available.

### 4.3 Device Selection at Runtime

VTK-m maintains a per-thread `RuntimeDeviceTracker` that manages which backends are available:

```cpp
// Force a specific device
vtkm::cont::ScopedRuntimeDeviceTracker tracker(
    vtkm::cont::DeviceAdapterTagCuda{},
    vtkm::cont::RuntimeDeviceTrackerMode::Force);

// Within this scope, only CUDA is used
auto result = filter.Execute(dataSet);
// Scope exit restores previous device settings
```

If a device fails (e.g., CUDA kernel launch failure), it is automatically disabled for the remainder of execution to prevent repeated failures.

---

## 5. Performance Characteristics

### 5.1 Abstraction Overhead

The key question: how much slower is VTK-m compared to hand-written CUDA?

**Measured overhead: always within 40% of raw CUDA, trending toward 0% as data grows.**

Specific findings from published research:

- **Marching Cubes code complexity:** VTK-m achieves the same functionality in 265 lines vs. 431 lines in CUDA reference -- 38% less code.
- **Particle advection (Pugmire et al., EGPGV 2018):** VTK-m's hardware-agnostic particle advection has **comparable performance** to hardware-specific (hand-written CUDA) implementations.
- **CPU performance (Yenpure et al., 2020):** On Intel Ivy Bridge, VTK-m runs in ~89% of VTK's time (11% faster). On Intel KNL (many-core), VTK-m runs in ~26% of VTK's time (3.8x faster) due to better parallelism exploitation.
- **Serial overhead:** VTK-m's data-parallel primitive approach can have worse cache utilization than VTK's serial implementation for some algorithms. This is the trade-off: worse serial, much better parallel.

### 5.2 Exascale Benchmarks

**Frontier full-system test (Moreland et al., 2024):**
- 80 trillion cells of Perlin noise data
- 9,400 nodes, 74,088 AMD GPU GCDs
- **300 ms total rendering time** (not including isosurface extraction)
- Demonstrates near-linear strong scaling

**Flying Edges (Schroeder, Maynard, Geveci):**
- 3x speedup on GPU vs. CPU for CT-Angio dataset (512^3)
- Well over 10x improvement compared to classic Marching Cubes when using multiple threads
- Flying Edges is the fastest known single-pass isosurfacing algorithm

### 5.3 VTK-m Accelerated Filters in VTK

A practical note: when VTK-m filters are used through VTK (not standalone), there were historical performance regressions where `vtkmContour` was slower than native `vtkContourFilter`. This was resolved in VTK 9.6.0 (CUDA backend). The issue was data conversion overhead between VTK and VTK-m data structures, not algorithmic performance.

### 5.4 Comparison: VTK-m vs. Custom Metal Compute Shaders

| Aspect | VTK-m (OpenMP on Apple) | Custom Metal Compute |
|---|---|---|
| Apple GPU utilization | No | Yes |
| Parallelism | CPU threads (8-16 cores) | GPU threads (thousands) |
| Marching cubes speed estimate (500^3) | ~10-50ms (M-series CPU) | ~2-5ms (M-series GPU) |
| Memory management | Automatic host copies | Manual MTLBuffer staging |
| Algorithm portability | Write once, run on CUDA/HIP/OpenMP/TBB | Metal-only |
| Integration effort | find_package + link | Custom compute pipelines |
| FTLE computation | Built-in filter | Custom kernel needed |
| Code maintainability | High (well-tested library) | Medium (own code) |

---

## 6. Standalone Usage (Without VTK)

### 6.1 Yes, VTK-m Is Fully Standalone

VTK-m was designed as an independent library. It does NOT require VTK, Qt, or any heavy dependencies.

**Minimum dependencies:**
- C++17 compiler (GCC 8.5+, Clang 6.0+, MSVC 2019+)
- CMake 3.15+
- No other required dependencies

**Optional dependencies:**
- CUDA Toolkit (for CUDA backend)
- Kokkos 3.7+ (for Kokkos backend)
- TBB (for TBB backend)
- OpenMP 4.0+ (for OpenMP backend -- usually built into the compiler)
- GLEW + OpenGL (only for VTK-m's own rendering, which you would NOT use)

### 6.2 CMake Integration

```cmake
cmake_minimum_required(VERSION 3.15)
project(MyApp CXX)

find_package(VTKm REQUIRED QUIET)

add_executable(my_app main.cpp)
target_link_libraries(my_app
    vtkm::filter    # Algorithm filters
    vtkm::cont      # ArrayHandle, DataSet
    vtkm::io        # Optional: VTK file I/O
    # vtkm::rendering  # NOT needed for compute-only usage
    # vtkm::source     # NOT needed unless using built-in data sources
)
```

For Viskores (post-rename):
```cmake
find_package(Viskores REQUIRED QUIET)
target_link_libraries(my_app viskores::filter viskores::cont)
```

### 6.3 Building VTK-m from Source

```bash
git clone https://github.com/Viskores/viskores.git
cd viskores
mkdir build && cd build

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DVTKm_ENABLE_OPENMP=ON \
    -DVTKm_ENABLE_TBB=OFF \
    -DVTKm_ENABLE_CUDA=OFF \
    -DVTKm_ENABLE_RENDERING=OFF \
    -DVTKm_ENABLE_TESTING=OFF \
    -DVTKm_ENABLE_BENCHMARKS=OFF \
    -DCMAKE_INSTALL_PREFIX=/path/to/install

cmake --build . -j$(nproc)
cmake --install .
```

Disabling rendering, testing, and benchmarks significantly reduces build time.

### 6.4 vcpkg Availability

VTK-m is available in vcpkg as part of the `vtk` package. For standalone VTK-m (not full VTK), building from source is recommended since vcpkg's `vtk` port pulls in the entire VTK dependency tree.

---

## 7. Integration Patterns for Custom Engines

### 7.1 Pattern A: Compute-Only Library (Recommended for VisuTwin)

Use VTK-m purely for algorithmic computation. Feed data in, get results out, render with your own Metal pipeline.

```
┌─────────────────────────────────────────────┐
│  Your Application (Metal Rendering + ImGui) │
│                                             │
│  ┌──────────┐   ┌──────────┐   ┌─────────┐ │
│  │ Volume   │──>│ VTK-m    │──>│ Metal   │ │
│  │ Data     │   │ Contour  │   │ Renderer│ │
│  │ (CPU)    │   │ Filter   │   │ (GPU)   │ │
│  └──────────┘   └──────────┘   └─────────┘ │
│                      │                      │
│              CPU-parallel (OpenMP)           │
│              No GPU involvement              │
└─────────────────────────────────────────────┘
```

### 7.2 Example: Marching Cubes with VTK-m in a Custom Engine

```cpp
#include <vtkm/cont/DataSetBuilderUniform.h>
#include <vtkm/cont/ArrayHandle.h>
#include <vtkm/filter/contour/Contour.h>

// === Step 1: Create DataSet from your volume data ===

// Your existing volume data (e.g., from a simulation or file)
// Assumes data is stored in a contiguous float array, dimension-order: x-fastest
const float* volumeData = myVolume->getData();
vtkm::Id3 dims(500, 500, 100);
vtkm::Vec3f origin(0.0f, 0.0f, 0.0f);
vtkm::Vec3f spacing(1.0f, 1.0f, 1.0f);

// Build a uniform (structured) 3D dataset
vtkm::cont::DataSetBuilderUniform builder;
vtkm::cont::DataSet dataSet = builder.Create(dims, origin, spacing);

// Wrap your scalar data as an ArrayHandle (zero-copy)
vtkm::Id numPoints = dims[0] * dims[1] * dims[2];
auto scalarHandle = vtkm::cont::make_ArrayHandle(
    volumeData, numPoints, vtkm::CopyFlag::Off);

// Add as a point field named "scalars"
dataSet.AddPointField("scalars", scalarHandle);

// === Step 2: Run the Contour filter ===

vtkm::filter::contour::Contour contourFilter;
contourFilter.SetActiveField("scalars");
contourFilter.SetIsoValue(0, 128.0);           // Single isovalue
// contourFilter.SetIsoValue(1, 200.0);         // Multiple isovalues supported
contourFilter.SetMergeDuplicatePoints(true);
contourFilter.SetGenerateNormals(true);
contourFilter.SetComputeFastNormals(true);     // Use structured gradients

// Execute (uses best available backend -- OpenMP on Mac)
vtkm::cont::DataSet outputDataSet = contourFilter.Execute(dataSet);

// === Step 3: Extract results for your renderer ===

// Get coordinate system (vertex positions)
auto coordSystem = outputDataSet.GetCoordinateSystem();
auto coordArray = coordSystem.GetData();

// Cast to concrete type (uniform grid coords produce Vec3f)
using Vec3fArray = vtkm::cont::ArrayHandle<vtkm::Vec3f>;
Vec3fArray coordHandle;
coordArray.AsArrayHandle(coordHandle);

// Get read portal for CPU access
auto coordPortal = coordHandle.ReadPortal();
vtkm::Id numVertices = coordPortal.GetNumberOfValues();

// Get normals
auto normalField = outputDataSet.GetPointField("normals");
auto normalArray = normalField.GetData();
Vec3fArray normalHandle;
normalArray.AsArrayHandle(normalHandle);
auto normalPortal = normalHandle.ReadPortal();

// Get cell connectivity (triangles)
auto cellSet = outputDataSet.GetCellSet();
auto explicitCellSet = cellSet.AsCellSet<vtkm::cont::CellSetSingleType<>>();

// === Step 4: Copy to your Metal vertex buffer ===

// Your 14-float vertex layout: pos(3) + normal(3) + uv(2) + tangent(4) + color(2)
std::vector<float> vertexBuffer(numVertices * 14, 0.0f);
for (vtkm::Id i = 0; i < numVertices; ++i) {
    auto pos = coordPortal.Get(i);
    auto nrm = normalPortal.Get(i);
    float* v = &vertexBuffer[i * 14];
    v[0] = pos[0]; v[1] = pos[1]; v[2] = pos[2];     // position
    v[3] = nrm[0]; v[4] = nrm[1]; v[5] = nrm[2];     // normal
    // uv, tangent, color left as zero
}

// Upload to Metal buffer
// id<MTLBuffer> mtlBuffer = [device newBufferWithBytes:vertexBuffer.data()
//                                              length:vertexBuffer.size() * sizeof(float)
//                                             options:MTLResourceStorageModeShared];

// Get index buffer (triangle connectivity)
auto connArray = explicitCellSet.GetConnectivityArray(
    vtkm::TopologyElementTagCell{}, vtkm::TopologyElementTagPoint{});
auto connPortal = connArray.ReadPortal();
vtkm::Id numIndices = connPortal.GetNumberOfValues();
// connPortal contains flat triangle indices: [v0, v1, v2, v0, v1, v2, ...]
```

### 7.3 Example: Particle Advection / Streamlines

```cpp
#include <vtkm/cont/DataSetBuilderUniform.h>
#include <vtkm/filter/flow/Streamline.h>
#include <vtkm/Particle.h>

// === Step 1: Create a vector field DataSet ===
vtkm::Id3 dims(100, 100, 100);
vtkm::cont::DataSetBuilderUniform builder;
auto dataSet = builder.Create(dims);

// Your velocity data as Vec3f array (interleaved xyz)
// Zero-copy wrap
auto velocityHandle = vtkm::cont::make_ArrayHandle(
    reinterpret_cast<const vtkm::Vec3f*>(velocityData),
    dims[0] * dims[1] * dims[2],
    vtkm::CopyFlag::Off);
dataSet.AddPointField("velocity", velocityHandle);

// === Step 2: Create seed particles ===
std::vector<vtkm::Particle> seeds;
for (int i = 0; i < 100; ++i) {
    vtkm::Vec3f seedPos(10.0f, 50.0f, i * 1.0f);
    seeds.push_back(vtkm::Particle(seedPos, i));  // position + id
}
auto seedHandle = vtkm::cont::make_ArrayHandle(seeds, vtkm::CopyFlag::On);

// === Step 3: Configure and run Streamline filter ===
vtkm::filter::flow::Streamline streamline;
streamline.SetActiveField("velocity");
streamline.SetStepSize(0.5f);
streamline.SetNumberOfSteps(500);
streamline.SetSeeds(seedHandle);

auto result = streamline.Execute(dataSet);

// === Step 4: Extract polyline geometry ===
auto coords = result.GetCoordinateSystem();
auto coordData = coords.GetData();
// ... extract points and connectivity for your tube renderer
```

### 7.4 Example: FTLE/LCS Computation

```cpp
#include <vtkm/filter/flow/LagrangianStructures.h>

// Set up a vector field DataSet (same as streamline example)
// ...

vtkm::filter::flow::LagrangianStructures lcsFilter;
lcsFilter.SetActiveField("velocity");
lcsFilter.SetStepSize(0.1f);
lcsFilter.SetNumberOfSteps(100);
// lcsFilter.SetFlowMapOutput(true);  // if you want the flow map too

auto result = lcsFilter.Execute(dataSet);

// The result contains an FTLE scalar field
auto ftleField = result.GetPointField("FTLE");
// Extract as scalar array for volume rendering or isosurface extraction
```

---

## 8. Practical Considerations

### 8.1 Build Size and Compile Time

**Build size (Release, OpenMP only, no rendering/testing):**
- Shared libraries: ~20-40 MB total
- Static libraries: ~50-100 MB (template instantiations)

**Compile time:**
- Full build with all backends and tests: 30-60 minutes
- Minimal build (OpenMP, no rendering, no testing): ~10-15 minutes
- Known issue: Template instantiation is the primary compile-time cost. VTK-m uses explicit template instantiation to break compilation into many translation units.
- Known issue: AMD HIP compiler can take **days** on some files due to aggressive inlining of `Variant::CastAndCall`. Workaround exists (disable inlining for those functions).
- Incremental builds are fast once the initial build completes.

### 8.2 Runtime Overhead

- **First filter execution:** May include device initialization, JIT compilation (CUDA), or memory allocation overhead. Can be 100-500ms for CUDA.
- **Subsequent executions:** Near-optimal. Data stays on device if passed between VTK-m filters.
- **Data conversion cost:** The main overhead in mixed pipelines (your engine + VTK-m) is copying data between your representation and VTK-m's ArrayHandle. Use zero-copy (`CopyFlag::Off`) wherever possible.
- **OpenMP on Apple Silicon:** Excellent performance. M-series CPUs are fast and have high memory bandwidth. For a 500^3 isosurface, expect ~10-30ms on M3 Pro.

### 8.3 API Stability

- **Mature and stable.** VTK-m has been in development since ~2014, with production use in ParaView, VisIt, and Ascent.
- **Version 2.x** is current (Viskores inherits this).
- The Viskores rename changed namespaces but the API structure is preserved.
- Filter API is stable: `SetActiveField()`, `Execute()`, result extraction.
- ArrayHandle API is stable: `make_ArrayHandle()`, portals, `PrepareFor*()`.

### 8.4 Documentation Quality

- **User's Guide:** Comprehensive, 4-part document (200+ pages), available at [vtk-m.readthedocs.io](https://vtk-m.readthedocs.io/en/stable/).
- **Doxygen API docs:** Complete but sometimes sparse on usage examples.
- **Examples:** Located in `examples/` directory of the repository. Cover demos, contour, particle advection, Lagrangian, game of life, etc.
- **Academic papers:** Strong foundation (IEEE CGA 2016, EGPGV 2018, IJHPCA 2024).
- **Weakness:** Few standalone integration tutorials. Most documentation assumes either standalone VTK-m rendering or VTK/ParaView context.

### 8.5 Community and Support

- Discourse forum: [discourse.vtk.org](https://discourse.vtk.org/) (shared with VTK)
- GitHub issues: [github.com/Viskores/viskores](https://github.com/Viskores/viskores)
- Core team: Sandia National Labs, ORNL, Kitware, University of Oregon
- NVIDIA interest: [viskores-graph](https://github.com/NVIDIA/VTK-m-graph) project builds filter execution graphs on top of VTK-m
- Active development with regular releases

### 8.6 Known Limitations and Gotchas

1. **No Metal backend.** Cannot use Apple GPUs. This is the biggest limitation for VisuTwin.

2. **Template bloat.** Filters that support many types create many template instantiations. This affects compile time and binary size. The `UnknownArrayHandle::CastAndCallForTypes` mechanism helps but adds complexity.

3. **No in-situ GPU interop.** If your data is already in a Metal buffer on the GPU, you cannot pass it to VTK-m's CUDA backend without round-tripping through CPU memory. Even within CUDA, interop with external GPU buffers requires careful management.

4. **Structured grid bias.** Many algorithms (especially Flying Edges) are optimized for structured grids. Unstructured mesh performance may not match hand-tuned implementations.

5. **Data conversion overhead.** When using VTK-m in a mixed pipeline, the cost of converting between your data structures and VTK-m's DataSet can dominate for small datasets. For large datasets (>1M elements), this overhead is negligible.

6. **Limited time-varying support.** The `Pathline` and `LagrangianCoherentStructures` filters handle time-varying data, but the temporal data management (caching, interpolation, prefetching) is minimal compared to what VisuTwin's temporal navigation system provides.

7. **Cell set type limitations.** Some filters only work with specific cell set types. The `Contour` filter automatically selects between Flying Edges (structured) and Marching Cubes (unstructured), but this selection is internal.

8. **Empty instantiation file bug.** Template instantiation files can become empty due to preprocessor/SFINAE, causing compiler/linker errors. VTK-m works around this with dummy symbols.

9. **Filter execution is synchronous.** No built-in async execution or pipeline parallelism. You must manage concurrency externally.

---

## 9. Recommendation for VisuTwin Integration

### 9.1 Assessment Summary

| Factor | Rating | Notes |
|---|---|---|
| Algorithm quality | Excellent | State-of-the-art (Flying Edges, LCS, particle advection) |
| Apple GPU support | None | No Metal backend; CPU-only on Mac |
| Portability value | High (cross-platform) | Valuable if targeting NVIDIA/AMD GPUs in the future |
| Integration complexity | Medium | Clean API, but data conversion adds friction |
| Build system impact | Medium | ~10-15 min initial build, ~50 MB libraries |
| Runtime overhead | Low-Medium | <40% vs raw CUDA; CPU perf is competitive |
| Maintenance burden | Low | Well-maintained library with institutional backing |

### 9.2 Recommended Strategy

**For Apple-only deployment (current VisuTwin):**

VTK-m provides **limited value** because:
- It cannot use the Apple GPU (the primary compute resource)
- VisuTwin already has custom Metal compute shaders for marching cubes, FTLE, streamlines
- The CPU-parallel (OpenMP) path would be slower than Metal GPU for these algorithms

**Where VTK-m DOES add value on Apple:**
- CPU-parallel algorithms that you haven't written GPU kernels for yet (e.g., mesh quality, connected components, histogram, ZFP compression, gradient computation)
- As a reference implementation for validating your own GPU algorithms
- If you need to process data that doesn't fit in GPU memory (VTK-m's CPU path handles arbitrarily large data)
- If you add Linux/Windows deployment targets with NVIDIA GPUs

**For cross-platform deployment (future):**

VTK-m becomes significantly more valuable:
- CUDA backend for NVIDIA GPUs (common in scientific/medical workstations)
- HIP/Kokkos backend for AMD GPUs (common in HPC)
- Single algorithm codebase instead of maintaining Metal + CUDA + compute shader variants
- Production-proven at exascale (Frontier, Summit, Perlmutter)

### 9.3 Recommended Integration Pattern

If you decide to integrate:

1. Build VTK-m with OpenMP backend only (minimal build, no rendering).
2. Use it as a compute-only library -- no VTK-m rendering.
3. Create thin adapter functions that convert between your `Volume3D`/`VectorField3D` and VTK-m `DataSet`.
4. Use zero-copy `ArrayHandle` wrapping wherever possible.
5. Extract results (vertices, indices, normals) into your existing Metal vertex buffer format.
6. Consider using VTK-m for algorithms you don't have GPU implementations for.

---

## 10. Key References

1. Moreland, K. et al. (2016). "VTK-m: Accelerating the Visualization Toolkit for Massively Threaded Architectures." IEEE Computer Graphics and Applications, 36(3), 48-58.
2. Pugmire, D. et al. (2018). "Performance-Portable Particle Advection with VTK-m." Eurographics Symposium on Parallel Graphics and Visualization (EGPGV).
3. Moreland, K. et al. (2024). "Visualization at exascale: Making it all work with VTK-m." The International Journal of High Performance Computing Applications.
4. Yenpure, A. et al. (2020). "Performance Analysis of Traditional and VTK-m Implementations." arXiv:2010.02361.
5. Schroeder, W., Maynard, R., Geveci, B. "Flying Edges: A High-Performance Scalable Isocontouring Algorithm." ResearchGate.
6. VTK-m User's Guide v2.3: https://vtk-m.readthedocs.io/en/stable/
7. Viskores GitHub: https://github.com/Viskores/viskores
8. Kitware VTK-m GitHub (mirror): https://github.com/Kitware/VTK-m
9. Viskores-graph (NVIDIA): https://github.com/NVIDIA/VTK-m-graph
10. Sandia CCR VisKores page: https://www.sandia.gov/ccr/software/vtk-m/
11. Exascale Computing Project VTK-m: https://www.exascaleproject.org/research-project/vtk-m/

---

## Appendix A: VTK-m vs. Competing Approaches

| Feature | VTK-m/Viskores | Kokkos (raw) | Thrust/CUB | Custom Metal |
|---|---|---|---|---|
| Visualization algorithms | 40+ built-in | None (primitives only) | None (primitives only) | Write your own |
| GPU backends | CUDA, HIP, Kokkos | CUDA, HIP, SYCL, OpenMP | CUDA only | Metal only |
| Metal support | No | No | No | Yes |
| Data model | DataSet/CellSet/Field | Raw arrays | Raw arrays | Raw arrays |
| Memory management | Automatic host/device | Manual (Views) | Automatic (device_vector) | Manual (MTLBuffer) |
| Topological operations | Yes (cell/point queries) | No | No | No |
| Exascale proven | Yes (80T cells, Frontier) | Yes | Yes | No |
| Standalone | Yes | Yes | CUDA SDK only | Xcode/Metal SDK |
| License | BSD-3 | BSD-3 | Apache-2 | Proprietary SDK |
