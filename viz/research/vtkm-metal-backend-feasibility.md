# Metal Backend for VTK-m/Viskores: Technical Feasibility Analysis

**Date:** 2026-03-12
**Context:** Evaluating the feasibility of implementing a Metal device adapter for VTK-m (now Viskores) to run scientific visualization algorithms on Apple GPUs via Metal compute shaders. The target is integration with the VisuTwin custom C++ visualization framework on Apple Silicon.

---

## Executive Summary

Implementing a native Metal device adapter for VTK-m/Viskores is **technically possible but extremely challenging**, primarily due to the fundamental architectural mismatch between VTK-m's single-source C++ compilation model and Metal's dual-source shader language. The effort is estimated at **12-24 person-months** for a senior engineer with deep expertise in both LLVM/compiler infrastructure and Metal GPU programming. There are no shortcuts -- every approach involves building or adapting a compilation pipeline that transforms C++ worklet code into MSL.

**Verdict: Not recommended as a direct implementation project.** The most practical path to Apple GPU acceleration through VTK-m is the **AdaptiveCpp (SYCL) route**, which has recently merged a Metal backend (February 2026) and could eventually enable VTK-m's Kokkos-SYCL backend to target Metal. This path is 6-18 months from being production-viable but requires no VTK-m core changes. For immediate needs, custom Metal compute shaders remain the correct approach for Apple-only deployment.

---

## 1. VTK-m Device Adapter Architecture

### 1.1 How Device Adapters Work

VTK-m's portability rests on a clean separation between **control environment** (CPU-side management code) and **execution environment** (device-side parallel code). A device adapter encapsulates all device-specific behavior behind a templated interface.

Every device adapter must provide these components:

| Component | File Pattern | Purpose |
|---|---|---|
| **DeviceAdapterTag** | `DeviceAdapterTagMetal.h` | Empty struct type used as template parameter to select this backend |
| **DeviceAdapterAlgorithm** | `DeviceAdapterAlgorithmMetal.h` | Static methods implementing ~21 parallel primitives |
| **DeviceAdapterMemoryManager** | `DeviceAdapterMemoryManagerMetal.h/.mm` | Host-device memory allocation, transfer, mapping |
| **DeviceAdapterRuntimeDetector** | `DeviceAdapterRuntimeDetectorMetal.h/.mm` | Checks at runtime whether Metal GPU is available |
| **RuntimeDeviceConfiguration** | `RuntimeDeviceConfigurationMetal.h` | Device properties (max threads, memory, etc.) |
| **DeviceTaskTypes** | (optional) | Maps worklet dispatch to device-specific launch patterns |
| **CudaAllocator equivalent** | `MetalAllocator.h/.mm` | GPU memory allocation via MTLDevice |

### 1.2 Required Parallel Primitives (DeviceAdapterAlgorithm)

The CUDA backend implements these via Thrust; the Kokkos backend via Kokkos parallel patterns. A Metal backend must provide all of them:

| Primitive | Description | Metal Feasibility |
|---|---|---|
| `Schedule(functor, range)` | Launch parallel work for N elements (1D and 3D) | Core challenge -- requires worklet-to-MSL compilation |
| `Synchronize()` | Wait for async work to complete | `commandBuffer->waitUntilCompleted()` -- trivial |
| `Copy` | Array copy | `memcpy` or blit encoder -- trivial |
| `CopyIf` | Predicated stream compaction | Requires prefix sum + scatter -- non-trivial |
| `CopySubRange` | Partial copy | Trivial |
| `Fill` | Initialize array | Trivial compute kernel or `memset` |
| `LowerBounds` | Vectorized binary search | Compute kernel -- moderate |
| `UpperBounds` | Vectorized binary search | Compute kernel -- moderate |
| `Reduce` | Parallel reduction | Two-level threadgroup reduction -- well-known |
| `ReduceByKey` | Segmented reduction | Non-trivial, requires scan |
| `ScanInclusive` | Inclusive prefix sum | Two-level Blelloch without decoupled look-back -- moderate |
| `ScanExclusive` | Exclusive prefix sum | Same as above with offset |
| `ScanInclusiveByKey` | Segmented scan | Non-trivial |
| `ScanExclusiveByKey` | Segmented scan | Non-trivial |
| `ScanExtended` | Extended scan (N+1 output) | Variant of ScanExclusive |
| `Sort` | Parallel sort | Radix sort or bitonic sort -- substantial |
| `SortByKey` | Key-value sort | Substantial |
| `Transform` | Element-wise binary op | Trivial compute kernel |
| `Unique` | Remove adjacent duplicates | Sort + compact -- moderate |
| `BitFieldToUnorderedSet` | Extract set bit indices | Stream compaction variant |
| `CountSetBits` | Population count | Parallel reduction with `popcount` |

The `DeviceAdapterAlgorithmGeneral` base class provides default implementations of most primitives using only `Schedule` and `Synchronize`. However, performance-critical primitives (Sort, Scan, Reduce) should have optimized Metal implementations.

**Minimum viable implementation:** Implement `Schedule`, `Synchronize`, `Sort`, `ScanInclusive`, `ScanExclusive`, and `Reduce` natively. The rest can fall back to the general implementations.

### 1.3 How the CUDA Backend Works (Reference Implementation)

The CUDA backend (~15 files in `vtkm/cont/cuda/internal/`) works as follows:

1. **Compilation:** Files are `.cu` files compiled by `nvcc`. The `VTKM_EXEC` macro expands to `__device__`, causing worklet `operator()` methods to be compiled as CUDA device code. The same source file contains both host and device code (single-source model).

2. **Schedule:** Launches a CUDA kernel that calls the worklet functor for each element. VTK-m creates a "task" object (TaskStrided or TaskTiling) that wraps the worklet and its input/output arrays, then launches it as a CUDA global function.

3. **Algorithms:** Uses NVIDIA Thrust for `Sort`, `Reduce`, `Scan`, `Copy`, etc. Thrust provides highly optimized CUB-based implementations. VTK-m wraps ArrayHandle iterators as Thrust iterators via `MakeThrustIterator.h`.

4. **Memory:** `DeviceAdapterMemoryManagerCuda` uses `cudaMalloc`/`cudaFree`. ArrayHandle tracks whether data is valid on host, device, or both. Transfer is `cudaMemcpy`.

**Key insight:** The CUDA backend works because `nvcc` compiles C++ templates (worklets) directly as GPU code. The worklet's `operator()` is literally a `__device__` function.

### 1.4 How the Kokkos Backend Works

The Kokkos backend (~13 files in `vtkm/cont/kokkos/internal/`) takes a different approach:

1. **Compilation:** Uses standard C++ compiler (no special compiler needed). Kokkos provides its own parallel dispatch (`Kokkos::parallel_for`, `parallel_reduce`, `parallel_scan`) that compiles to CUDA, HIP, SYCL, or OpenMP depending on Kokkos's build configuration.

2. **Schedule:** Wraps VTK-m's task functor in a Kokkos lambda and dispatches via `Kokkos::parallel_for`. The worklet code must be compiled with whatever compiler Kokkos uses for its backend (e.g., `nvcc` for CUDA, `hipcc` for HIP).

3. **Algorithms:** Uses `Kokkos::sort`, `Kokkos::Experimental::exclusive_scan`, etc.

4. **Memory:** Uses `Kokkos::View` memory management. `KokkosAlloc` handles allocation in Kokkos's memory spaces.

**Key insight:** The Kokkos backend's portability comes from delegating to Kokkos, which itself handles the single-source-to-device compilation problem. This means VTK-m+Kokkos inherits whatever backends Kokkos supports. Kokkos does NOT support Metal.

---

## 2. The Fundamental Challenge: Single-Source vs. Dual-Source

### 2.1 Why This Is Hard

VTK-m worklets are **C++ template classes** with an `operator()` method marked `VTKM_EXEC`. In the CUDA backend, this annotation becomes `__device__`, and `nvcc` compiles the same C++ source for both CPU and GPU. The worklet code uses C++ features including:

- Template parameters and specializations
- `vtkm::Vec<T, N>` template types
- Operator overloading
- Inline functions and lambdas (C++14+)
- `constexpr` evaluation
- Type traits and SFINAE

Metal Shading Language (MSL) is a **separate language** (C++14 subset). You cannot simply add a `VTKM_EXEC` annotation that makes C++ compile as MSL. The MSL compiler (`metal`) is invoked separately from the C++ compiler (`clang++`). MSL kernels cannot call arbitrary C++ functions.

**This is the core problem:** How do you take a VTK-m worklet written in C++ and execute it on a Metal GPU?

### 2.2 What MSL Can and Cannot Do

**MSL supports:**
- C++14 subset (classes, templates, operator overloading, constexpr)
- Compute kernels with `kernel` function qualifier
- Threadgroup shared memory (`threadgroup` address space)
- SIMD-group operations (`simd_prefix_exclusive_sum`, `simd_shuffle`, etc.)
- Atomic operations (32-bit only for most operations, 64-bit load/store on newer GPUs)
- Function pointers (Metal 3+, limited)
- Half-precision (native `half` type, very fast on Apple GPUs)

**MSL does NOT support:**
- Arbitrary C++ standard library usage
- Global device-scope barriers (only threadgroup-scope barriers)
- 64-bit floating point (no native double support; requires software emulation)
- Virtual functions or dynamic dispatch (no vtables)
- Exceptions
- RTTI
- Most of `<algorithm>`, `<vector>`, etc.

**Critical limitation: No global device-scope barrier.** Metal is the only major GPU API lacking this. It prevents single-pass decoupled look-back prefix sums (the fastest known algorithm). Multi-pass approaches are required, with ~2/3 the throughput of optimal CUDA implementations.

### 2.3 The Six Possible Approaches

#### Approach A: Source-to-Source Translation (C++ Worklet -> MSL at Build Time)

**How it would work:** A custom tool (clang plugin or standalone transpiler) parses VTK-m worklet C++ source files, extracts worklet classes, and generates equivalent MSL compute kernel source code. The generated MSL is compiled at build time into `.metallib` files. At runtime, VTK-m loads the appropriate pre-compiled kernel.

**Precedent:** Taichi Lang uses this approach. Its `codegen_metal` module generates MSL source strings from its own IR, which are then compiled at runtime via `MTL::Device::newLibrary(source)`.

**Pros:**
- Most direct path to Metal native performance
- Can optimize MSL output for Apple GPU characteristics
- No runtime compilation overhead if pre-compiled to .metallib

**Cons:**
- Must handle the full C++ template metaprogramming that VTK-m uses
- Worklets use `vtkm::Vec<T,N>`, `vtkm::Float32`, etc. -- need MSL equivalents for every VTK-m type
- Custom worklets written by users also need transpilation
- Build system complexity: need a pre-compilation step that understands VTK-m's type system
- Maintenance burden: every VTK-m type or worklet change requires transpiler updates

**Estimated effort:** 12-18 person-months. Requires compiler/transpiler expertise.

**Verdict:** Theoretically sound but the maintenance burden makes it impractical for tracking upstream VTK-m changes.

#### Approach B: LLVM IR -> SPIR-V -> SPIRV-Cross -> MSL

**How it would work:** Compile worklet C++ with Clang to LLVM IR. Convert LLVM IR to SPIR-V using SPIRV-LLVM-Translator. Convert SPIR-V to MSL using SPIRV-Cross. Compile MSL to metallib. This can happen at build time or runtime (JIT).

**Precedent:** This is exactly what AdaptiveCpp's Metal backend does (merged February 2026):
1. LLVM IR extracted from SYCL kernels during compilation
2. `StructurizeCFG` pass applied (Metal requires structured control flow)
3. SPIRV-LLVM-Translator converts to SPIR-V
4. Modified SPIRV-Cross converts to MSL with compute-specific extensions
5. MSL compiled via Metal runtime

**Pros:**
- Proven pipeline (AdaptiveCpp demonstrates it works)
- SPIRV-Cross has mature MSL output with compute shader support
- Handles most C++ constructs via LLVM IR (templates already monomorphized)
- MoltenVK uses the same SPIR-V -> MSL path for Vulkan compute shaders

**Cons:**
- VTK-m worklets use `VTKM_EXEC` (currently `__host__` or `__device__`), not SYCL/OpenCL kernel conventions
- Need custom Clang pass to extract worklet code into device LLVM IR
- StructurizeCFG pass required (Metal cannot handle unstructured control flow)
- Runtime JIT compilation adds latency (~30-60s first compilation per kernel)
- Complex dependency chain: Clang + SPIRV-LLVM-Translator + SPIRV-Cross + Metal runtime
- SPIRV-Cross MSL output may not be optimal for Apple GPU architecture

**Estimated effort:** 8-14 person-months if building on AdaptiveCpp's infrastructure.

**Verdict:** Most technically viable path for a native backend. AdaptiveCpp has proven the pipeline works.

#### Approach C: Leverage AdaptiveCpp Metal Backend via Kokkos SYCL

**How it would work:** Use VTK-m's existing Kokkos backend. Configure Kokkos to use its SYCL backend. Configure AdaptiveCpp as the SYCL implementation. AdaptiveCpp's Metal backend handles kernel compilation.

```
VTK-m worklet -> Kokkos parallel_for -> SYCL kernel -> AdaptiveCpp SSCP -> LLVM IR -> SPIR-V -> MSL -> Metal GPU
```

**Pros:**
- Requires ZERO changes to VTK-m source code
- Leverages existing, maintained compilation pipelines
- AdaptiveCpp Metal backend actively developed
- Future improvements to AdaptiveCpp automatically benefit VTK-m

**Cons:**
- Multi-layer abstraction: VTK-m -> Kokkos -> SYCL -> AdaptiveCpp -> Metal
- Each layer adds potential performance overhead
- Kokkos SYCL backend is less mature than its CUDA/HIP backends
- AdaptiveCpp's Metal backend is newly merged (Feb 2026) and experimental
- USM (Unified Shared Memory) support on Metal is complex (GPU addresses start at 0x1500000000, unmappable via mmap)
- FP64 emulation adds overhead for any double-precision operations
- Build system complexity: need Kokkos + AdaptiveCpp + Metal SDK

**Current status (March 2026):**
- AdaptiveCpp Metal backend: merged, experimental
- Kokkos SYCL backend: functional but less mature
- VTK-m Kokkos backend: stable
- End-to-end VTK-m -> Kokkos -> SYCL -> AdaptiveCpp -> Metal: NOT YET TESTED by anyone

**Estimated effort:** 2-4 person-months to integrate and test (assuming components work), but depends heavily on upstream maturity.

**Estimated timeline to production viability:** 6-18 months (waiting for AdaptiveCpp Metal to mature).

**Verdict:** The most practical long-term path. Zero VTK-m changes needed, but depends on upstream ecosystem maturity.

#### Approach D: WebGPU/Dawn Abstraction Layer

**How it would work:** Implement a VTK-m device adapter that targets WebGPU (via Dawn). Dawn abstracts over Metal/Vulkan/D3D12. Write parallel primitives as WGSL compute shaders. The worklet-to-WGSL translation problem remains.

**Precedent:** VTK (not VTK-m) has a WebGPU rendering backend using Dawn (VTK 9.4+). It uses Dawn's `wgpu::Device` and writes shaders in WGSL. However, VTK's WebGPU backend is for rendering only -- it does not address compute dispatch or VTK-m integration.

**WGSL -> MSL translation:** Dawn uses Tint (now part of Dawn); wgpu-rs uses Naga. Both translate WGSL to MSL for Metal execution. This path is well-proven.

**Pros:**
- Automatic Metal/Vulkan/D3D12 portability
- WGSL is simpler than MSL and well-documented
- Dawn is actively maintained by Google (Chrome WebGPU)
- VTK already has Dawn integration experience

**Cons:**
- WebGPU compute is a lowest-common-denominator API (no Metal-specific optimizations)
- Same fundamental problem: need to translate C++ worklets to WGSL shaders
- WGSL is even more restrictive than MSL (no pointer arithmetic, limited types)
- Performance overhead: WGSL -> Tint -> MSL -> AIR -> GPU (multiple translation layers)
- VTK-m has NO WebGPU work at all -- this would be a from-scratch device adapter
- WebGPU compute lacks advanced features (no subgroup operations in base spec)

**Estimated effort:** 10-16 person-months (new device adapter + worklet-to-WGSL translation).

**Verdict:** Attractive for cross-platform portability but does not solve the worklet compilation problem and adds abstraction overhead.

#### Approach E: Pre-Compiled MSL Kernel Library

**How it would work:** Instead of translating arbitrary worklets, implement VTK-m's algorithms as hand-written Metal compute shaders. The `Schedule` function dispatches pre-compiled MSL kernels with data passed via MTLBuffers. User worklets cannot be extended -- only built-in algorithms work.

**Precedent:** This is how PyTorch's MPS backend works. PyTorch has a fixed set of operations (ATen ops). Each op has a hand-written Metal/MPSGraph implementation in `aten/src/ATen/native/mps/kernels/`. There is no user-defined kernel compilation.

**Pros:**
- No compiler infrastructure needed
- Can optimize each kernel for Apple GPU (threadgroup sizes, SIMD operations)
- metal-cpp provides clean C++ API for dispatch
- Most practical for a focused subset of algorithms

**Cons:**
- Breaks VTK-m's fundamental extensibility model (user worklets cannot run on Metal)
- Must hand-write MSL for every VTK-m algorithm (~40 filters)
- Enormous initial effort and ongoing maintenance
- Not a true "device adapter" -- more like a parallel implementation

**Estimated effort:** 6-12 person-months for core primitives (scan, sort, reduce, marching cubes, streamlines). 24+ months for full filter coverage.

**Verdict:** Practical for a limited set of algorithms (marching cubes, scan, sort, reduce) but fundamentally incompatible with VTK-m's worklet extensibility model. This is essentially what VisuTwin already does with its own Metal compute shaders.

#### Approach F: Clang-Based Single-Source Metal Compilation

**How it would work:** Since both the C++ compiler (clang++) and the Metal compiler (metal) are based on LLVM/Clang, exploit the shared compiler infrastructure. Compile worklet code with Clang targeting AIR (Apple Intermediate Representation) instead of x86/ARM. Package as .metallib.

**Technical details:**
- Apple's `metal` compiler is a modified Clang that emits AIR (an LLVM IR dialect)
- AIR target triple: `air64-apple-macosx14.0.0`
- AIR format is NOT publicly documented by Apple
- `.metallib` files are linked AIR bitcode

**Relevant projects:**
- `philipturner/llvm-metal`: Fork of LLVM with metallib emission support (experimental, unmaintained)
- `gzorin/LLAIR`: Library to manipulate Metal Shading Language IR (reverse-engineered)
- `floor` project: Reverse-engineered Metal compilation (less robust)

**Pros:**
- Most direct path -- Clang already knows how to compile C++ to LLVM IR, and Metal uses LLVM IR
- Could theoretically enable `VTKM_EXEC` -> AIR compilation in a single pass
- No SPIR-V intermediary needed

**Cons:**
- AIR is UNDOCUMENTED by Apple. All knowledge is reverse-engineered.
- Apple explicitly chose not to expose AIR as a public interface
- The `air64` target is not registered in upstream LLVM
- Metal's Clang modifications are not open-source (Apple's LLVM fork)
- Fragile: any macOS/Metal update could break reverse-engineered AIR assumptions
- No community or institutional support for this approach
- As noted on LLVM Discourse: "There's no way to do this currently because Apple metal compilation paths aren't public/exposed/documented"

**Estimated effort:** 18-30 person-months, extremely high risk.

**Verdict:** Architecturally elegant but practically untenable due to reliance on undocumented, proprietary Apple internals. Not recommended.

---

## 3. Metal Compute Capabilities vs. VTK-m Requirements

### 3.1 Apple GPU Architecture Characteristics

| Property | Apple Silicon (M1-M4) |
|---|---|
| Architecture | TBDR (Tile-Based Deferred Renderer) |
| Memory model | Unified (CPU and GPU share system RAM) |
| SIMD width | 32 threads |
| Max threadgroup size | 1024 threads |
| Threadgroup memory | 32 KB |
| Global barrier | NOT SUPPORTED (threadgroup only) |
| Atomic operations | 32-bit (all ops), 64-bit (load/store only on newer GPUs) |
| FP64 (double) | NOT SUPPORTED natively |
| FP16 (half) | Native, fast |
| Function pointers | Metal 3+ (limited) |
| Indirect dispatch | Supported |
| Memory bandwidth | 68-400 GB/s (M1 through M3 Max) |

### 3.2 Parallel Primitive Implementation on Metal

**Prefix Sum (Scan):**
- Metal lacks global device-scope barriers, preventing decoupled look-back (fastest algorithm)
- Two-level Blelloch scan is the best option: ~2/3 throughput of CUDA optimal
- `simd_prefix_exclusive_sum` for intra-SIMD scan
- Demonstrated achievable performance on M1: Kieber-Emmons (2022) shows near-bandwidth-limited scan
- Estimated: ~0.5-0.8ms for 25M elements (500x500x100 volume)

**Sort:**
- Radix sort: best for 32/64-bit keys, achievable at ~80% of bandwidth limit
- Bitonic sort: simpler, good for small arrays
- No MPS built-in sort primitive for arbitrary types
- Estimated: ~2-5ms for 25M elements

**Reduce:**
- Two-level threadgroup reduction + atomics for final accumulation
- Well-understood algorithm, ~90% of bandwidth limit achievable
- Estimated: ~0.3ms for 25M elements

**MPS (Metal Performance Shaders) for Primitives:**
MPS provides image processing, neural network, and matrix operations but does NOT provide general-purpose parallel primitives (scan, sort, reduce) for arbitrary data types. MPS is focused on fixed-function operations, not programmable compute infrastructure.

### 3.3 Metal 4 Improvements (WWDC 2025)

Metal 4 introduces several features relevant to compute workloads:

1. **Unified Compute Encoder (`MTL4ComputeCommandEncoder`):** Consolidates compute, blit, and acceleration structure encoding. Independent workloads run concurrently without synchronization overhead. This is beneficial for pipelining VTK-m filter chains.

2. **Argument Tables:** New `MTL4ArgumentTable` type for scalable resource binding. Reduces resource binding overhead for complex compute passes.

3. **Residency Sets:** Fine-grained control over which resources are GPU-resident. Important for managing large scientific datasets.

4. **Placement Sparse Resources:** On-demand memory page allocation. Useful for adaptive mesh refinement and variable-size output buffers (like marching cubes vertex lists).

5. **Shader ML / Tensor Ops:** Tensor operations in shaders. Not directly relevant to VTK-m but could accelerate some filter operations.

**No change to the global barrier situation.** Metal 4 still does not provide device-scope barriers. This fundamental limitation persists.

---

## 4. Existing Work and Precedents

### 4.1 Has Anyone Attempted a Metal Backend for VTK-m?

**No.** There is no GitHub issue, discussion thread, merge request, or known attempt to implement a Metal device adapter for VTK-m or Viskores. The topic has not been raised on the VTK Discourse forum or Kitware's GitLab.

### 4.2 AdaptiveCpp (formerly hipSYCL) Metal Backend

**Status:** Merged into main branch, February 2026.

**Pipeline:** LLVM IR -> StructurizeCFG -> SPIR-V (via SPIRV-LLVM-Translator) -> MSL (via modified SPIRV-Cross) -> Metal runtime compilation

**Key technical achievements:**
- USM (Unified Shared Memory) support via pointer offset translation (GPU virtual addresses start at 0x1500000000)
- FP64 emulation via custom algorithms (2-4x faster than generic soft-float)
- Structured control flow enforcement via LLVM's StructurizeCFG pass
- CUDA dialect support: can run CUDA-style code on Apple GPUs

**Key limitations:**
- Experimental quality
- Some SYCL features not fully supported
- Performance not yet benchmarked against native Metal
- Runtime JIT compilation adds ~30-60s for first kernel compilation

**Significance for VTK-m:** This is the strongest evidence that the LLVM IR -> SPIR-V -> MSL pipeline is viable for C++-based GPU programming targeting Metal.

### 4.3 PyTorch MPS Backend

**Approach:** Pre-compiled MSL kernels + MPSGraph for composite operations.

**Architecture:**
- ~800 ATen operations implemented for MPS
- Each operation has a hand-written Metal kernel in `.metal` files
- `MPSGraph` used for composite operations (automatic graph fusion)
- Dispatcher routes `DispatchKey::MPS` to Metal implementations
- Three execution modes: eager (MPSGraph), compiled (TorchInductor -> Metal), AOTI (ahead-of-time)

**Relevance:** Demonstrates the "pre-compiled kernel library" approach (our Approach E) at scale. Works well for a fixed operation set but does not support user-defined GPU operations.

### 4.4 Taichi Lang Metal Backend

**Approach:** Source-to-source codegen (Taichi IR -> MSL strings).

**Architecture:**
- `codegen_metal` module generates MSL source code from Taichi's internal IR
- Metal APIs wrapped into C++ via objc-runtime APIs
- Runtime compilation via `MTL::Device::newLibrary(source)`
- Supports dense data structures only (sparse SNode support removed)

**Relevance:** Demonstrates source-to-source translation from a high-level IR to MSL. However, Taichi's IR is much simpler than VTK-m's templated C++ worklets.

### 4.5 JAX Metal Plugin (jax-metal)

**Approach:** XLA/PJRT plugin using Metal.

**Architecture:**
- OpenXLA compiler + PJRT runtime
- Metal plugin provides Metal-accelerated XLA ops
- Up to 28x speedup over CPU

**Status:** Experimental. Not all JAX functionality supported. No FP64 or complex types. Ongoing compatibility issues.

### 4.6 VTK WebGPU Backend

**Approach:** Dawn-based WebGPU rendering (not compute).

**Architecture:**
- Uses Dawn's C++ WebGPU implementation (tag v20250621.085109)
- Dawn internally translates to Metal on macOS, Vulkan on Linux, D3D12 on Windows
- Shaders written in WGSL, translated to MSL by Dawn's Tint compiler
- VTK 9.4+ supports this for rendering

**Limitation:** This is a VTK rendering backend, NOT a VTK-m compute backend. There is no VTK-m WebGPU device adapter and no path from VTK-m worklets to WGSL.

### 4.7 SPIRV-Cross (Khronos)

SPIRV-Cross is the standard tool for cross-compiling SPIR-V to MSL. Its `CompilerMSL` class handles:
- Resource binding translation (descriptor sets -> Metal buffer/texture indices)
- Compute kernel attribute generation
- Type mapping (vec4 -> float4, etc.)
- Combined image/sampler splitting
- Atomic operation translation

Used by MoltenVK, AdaptiveCpp, wgpu, and Dawn. This is a mature, battle-tested component.

### 4.8 Naga (wgpu-rs)

Naga is wgpu's shader translation library. It translates:
- WGSL -> MSL (for Metal)
- WGSL -> SPIR-V (for Vulkan)
- WGSL -> HLSL (for D3D12)
- GLSL -> any of the above

Naga's MSL writer handles Metal-specific type mappings, namespace prefixes, array wrapping, and atomic reference semantics. It demonstrates that high-quality MSL generation from a portable IR is achievable.

### 4.9 metal-cpp (Apple)

Apple's official C++ wrapper for Metal. Provides zero-overhead C++ classes (`MTL::Device`, `MTL::ComputePipelineState`, `MTL::Buffer`, etc.) mapping directly to Objective-C Metal classes. Used by VisuTwin already.

**Relevance:** Essential for the host-side code of any Metal device adapter. The memory manager, runtime detector, and command dispatch would all use metal-cpp. This part is straightforward.

---

## 5. Effort Estimation

### 5.1 CUDA Backend as Reference

The VTK-m CUDA backend consists of approximately:
- **15 implementation files** (`.h`, `.cu`) in `vtkm/cont/cuda/internal/`
- **~5,000-8,000 lines** of CUDA-specific code (excluding tests)
- Heavy reliance on Thrust for algorithm implementations
- Approximately **2-3 person-years** of development by the VTK-m core team over multiple release cycles
- Maintained by institutional developers at Sandia, ORNL, and Kitware

### 5.2 Kokkos Backend as Reference

The VTK-m Kokkos backend consists of:
- **13 implementation files** in `vtkm/cont/kokkos/internal/`
- **~3,000-5,000 lines** of Kokkos-specific code
- Simpler than CUDA because it delegates to Kokkos's parallel patterns
- Estimated **6-12 person-months** of development
- Benefit: Kokkos handles the device compilation problem

### 5.3 Metal Backend Estimate by Approach

| Approach | Effort | Risk | Dependencies | Maintenance |
|---|---|---|---|---|
| A: Source-to-source C++ -> MSL | 12-18 PM | Very High | Custom transpiler | Very High |
| B: LLVM IR -> SPIR-V -> MSL | 8-14 PM | High | Clang, SPIRV-LLVM-Translator, SPIRV-Cross | Medium |
| C: Kokkos-SYCL-AdaptiveCpp | 2-4 PM | Medium | AdaptiveCpp, Kokkos | Low (upstream) |
| D: WebGPU/Dawn | 10-16 PM | High | Dawn, custom WGSL translation | Medium |
| E: Pre-compiled MSL kernels | 6-12 PM (core) / 24+ PM (full) | Low | metal-cpp | Very High |
| F: Clang -> AIR (undocumented) | 18-30 PM | Extreme | Reverse-engineered AIR | Extreme |

### 5.4 Required Expertise

Any approach requires a developer with:
- Deep VTK-m internals knowledge (worklet dispatch, ArrayHandle, device adapter interfaces)
- Metal compute shader programming (MSL, command queues, buffer management)
- LLVM/Clang compiler infrastructure (for Approaches B, C, F)
- SPIR-V ecosystem (for Approaches B, C)
- Apple GPU architecture knowledge (threadgroup sizing, SIMD operations, TBDR)
- C++ template metaprogramming (VTK-m's type system is deeply templated)

This combination of skills is extremely rare. The VTK-m core team does not have Metal expertise; Apple's Metal team does not have VTK-m expertise.

---

## 6. Recommended Approach: Decision Matrix

### 6.1 For Immediate Needs (Next 6 Months)

**Continue with custom Metal compute shaders.** VisuTwin already has hand-optimized Metal kernels for marching cubes, FTLE, streamlines, and pathlines. These will outperform any VTK-m abstraction layer on Apple hardware because:
- No translation overhead
- Optimized for Apple GPU characteristics (TBDR, unified memory, SIMD width 32)
- Direct control over threadgroup sizes, memory access patterns, and buffer management
- Already working and debugged

Use VTK-m with the OpenMP backend for CPU-parallel algorithms you haven't written Metal shaders for (connected components, mesh quality, ZFP compression, histograms).

### 6.2 For Medium-Term Cross-Platform Strategy (6-18 Months)

**Monitor the AdaptiveCpp Metal backend maturation.** The VTK-m -> Kokkos -> SYCL -> AdaptiveCpp -> Metal chain (Approach C) is the most practical path because:
- Zero VTK-m core changes
- Each component is maintained by a different team
- The LLVM IR -> SPIR-V -> MSL pipeline is proven
- Performance overhead from the abstraction layers is likely acceptable for most algorithms

**Action items:**
1. Track AdaptiveCpp Metal backend stability (GitHub issues, release notes)
2. Test Kokkos SYCL backend independently on a Linux box
3. When AdaptiveCpp declares Metal backend stable, attempt the end-to-end build
4. Benchmark against custom Metal shaders for key algorithms

### 6.3 For Long-Term Platform Strategy (18+ Months)

**If Apple GPU performance through VTK-m becomes critical**, the LLVM IR -> SPIR-V -> MSL approach (Approach B) offers the best balance of directness and proven infrastructure. It would be the first native Metal device adapter for VTK-m and could be contributed upstream.

However, the effort (8-14 person-months) should only be justified if:
- Cross-platform deployment to Apple hardware is a product requirement
- The Kokkos-SYCL-AdaptiveCpp path (Approach C) proves too slow or unreliable
- There is institutional funding for the development
- A developer with the required combined expertise is available

---

## 7. Alternative: Metal Compute as a VTK-m-Style Library

Rather than implementing a VTK-m device adapter, an alternative is to build a **VTK-m-inspired library** that targets Metal natively:

- **Same design principles:** Worklet-like functors, ArrayHandle-style memory management, data-parallel primitives
- **Native MSL:** Kernels written directly in MSL (not translated from C++)
- **metal-cpp host code:** Memory management, command encoding, dispatch
- **Subset of algorithms:** Focus on the algorithms VisuTwin actually uses

This is essentially what VisuTwin is already building with its GPU marching cubes, FTLE, and streamline compute shaders. The question is whether to formalize this into a reusable library with VTK-m's design patterns.

**Advantages over a VTK-m Metal backend:**
- No compilation pipeline complexity
- Full control over Apple GPU optimization
- No upstream dependency risk
- Faster development for a focused algorithm set

**Disadvantages:**
- No cross-platform portability
- Must implement and maintain all algorithms
- No benefit from VTK-m's tested implementations
- No access to VTK-m's 40+ filter library

---

## 8. Summary Table

| Approach | Feasibility | Effort | Performance | Portability | Risk |
|---|---|---|---|---|---|
| Custom Metal shaders (status quo) | Proven | Done | Optimal | Apple only | Low |
| VTK-m OpenMP on Apple CPU | Works now | Minimal | Good (CPU) | Full VTK-m | Low |
| VTK-m Kokkos-SYCL-AdaptiveCpp-Metal | 6-18mo | Low | Unknown | Full VTK-m | Medium |
| VTK-m native Metal backend (SPIR-V) | Technically possible | 8-14 PM | Near-native | Full VTK-m | High |
| VTK-m WebGPU/Dawn backend | Technically possible | 10-16 PM | Reduced | WebGPU targets | High |
| VTK-m source-to-source C++ -> MSL | Technically possible | 12-18 PM | Near-native | Full VTK-m | Very High |
| VTK-m pre-compiled MSL kernels | Limited but practical | 6-12 PM | Near-native | Apple only | Medium |

---

## 9. Key References

### VTK-m / Viskores
1. [Viskores GitHub Repository](https://github.com/Viskores/viskores)
2. [VTK-m User's Guide v2.3](https://vtk-m.readthedocs.io/en/stable/)
3. [DeviceAdapterAlgorithm API Reference](https://docs-m.vtk.org/latest/structvtkm_1_1cont_1_1DeviceAdapterAlgorithm.html)
4. [Implementing Device Adapters (User Guide LaTeX source)](https://gitlab.kitware.com/vtk/vtk-m-user-guide/-/blob/master/ImplementingDeviceAdapters.tex)
5. [CUDA Backend Files](https://github.com/Kitware/VTK-m/tree/master/vtkm/cont/cuda/internal)
6. [Kokkos Backend Files](https://github.com/Kitware/VTK-m/tree/master/vtkm/cont/kokkos/internal)
7. [Kokkos Backend Implementation Issue #485](https://gitlab.kitware.com/vtk/vtk-m/-/issues/485)
8. [Transitioning from VTK-m to Viskores](https://discourse.vtk.org/t/transitioning-from-vtk-m-to-viskores/15599)

### Metal and Apple GPU
9. [Metal Performance Shaders Documentation](https://developer.apple.com/documentation/metalperformanceshaders)
10. [Metal Shading Language Specification v4](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
11. [Discover Metal 4 -- WWDC25](https://developer.apple.com/videos/play/wwdc2025/205/)
12. [MTL4ComputeCommandEncoder](https://developer.apple.com/documentation/metal/mtl4computecommandencoder)
13. [Metal-cpp Getting Started](https://developer.apple.com/metal/cpp/)
14. [Efficient Parallel Prefix Sum in Metal for Apple M1 (Kieber-Emmons)](https://kieber-emmons.medium.com/efficient-parallel-prefix-sum-in-metal-for-apple-m1-9e60b974d62)
15. [Metal shader converter and the missing device-scoped barrier (Raph Levien)](https://raphlinus.github.io/gpu/2023/06/12/shader-converter.html)
16. [Apple GPU Microarchitecture Benchmarks](https://github.com/philipturner/metal-benchmarks)

### SPIR-V and Shader Translation
17. [SPIRV-Cross (Khronos)](https://github.com/KhronosGroup/SPIRV-Cross)
18. [SPIRV-Cross MSL Backend](https://deepwiki.com/KhronosGroup/SPIRV-Cross/3.1-metal-shading-language-(msl))
19. [MoltenVK](https://github.com/KhronosGroup/MoltenVK)
20. [Naga Shader Translation (wgpu)](https://deepwiki.com/gfx-rs/wgpu/4.3-shader-translation)
21. [SPIRV-LLVM-Translator](https://github.com/KhronosGroup/SPIRV-LLVM-Translator)

### AdaptiveCpp / SYCL
22. [AdaptiveCpp Metal Backend Issue #864](https://github.com/AdaptiveCpp/AdaptiveCpp/issues/864)
23. [AdaptiveCpp Compilation Model](https://adaptivecpp.github.io/AdaptiveCpp/compilation/)
24. [AdaptiveCpp GitHub](https://github.com/AdaptiveCpp/AdaptiveCpp)
25. [AdaptiveCpp Metal Backend Announcement (HN)](https://news.ycombinator.com/item?id=47185101)
26. [AdaptiveCpp SSCP Architecture](https://adaptivecpp.github.io/hipsycl/sscp/compiler/generic-sscp/)

### Existing Metal Compute Backends
27. [PyTorch MPS Backend Architecture](https://deepwiki.com/pytorch/pytorch/3.2-mps-backend)
28. [PyTorch MPS Documentation](https://docs.pytorch.org/docs/stable/notes/mps.html)
29. [Taichi Metal Backend Issue #396](https://github.com/taichi-dev/taichi/issues/396)
30. [JAX Metal Plugin](https://developer.apple.com/metal/jax/)

### VTK WebGPU
31. [VTK WebGPU on the Desktop (Kitware)](https://www.kitware.com/vtk-webgpu-on-the-desktop/)
32. [WebGPU Compute API in VTK](https://www.kitware.com/webgpu-compute-api-in-vtk/)
33. [Dawn (Google)](https://github.com/google/dawn)

### LLVM / AIR
34. [Running GPU Programs on Apple Platforms (LLVM Discourse)](https://discourse.llvm.org/t/running-gpu-programs-on-apple-platforms/88609)
35. [LLAIR: Library to Manipulate Apple Metal IR](https://github.com/gzorin/LLAIR)
36. [llvm-metal: Fork with MetalLib Emission](https://github.com/philipturner/llvm-metal)
37. [metal-float64: Double Precision Emulation](https://github.com/philipturner/metal-float64)
38. [metal-usm: CPU Pointer Access from Apple GPU](https://github.com/philipturner/metal-usm)
39. [Breaking Down Metal's IR Format](https://medium.com/@samuliak/breaking-down-metals-intermediate-representation-format-41827022489c)

### Parallel Primitives on GPU
40. [Prefix Sum on Portable Compute Shaders (Raph Levien)](https://raphlinus.github.io/gpu/2021/11/17/prefix-sum-portable.html)
41. [GPUPrefixSums Collection](https://github.com/b0nes164/GPUPrefixSums)
42. [GPU Gems 3: Parallel Prefix Sum with CUDA](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-39-parallel-prefix-sum-scan-cuda)
