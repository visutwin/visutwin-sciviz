# VisuTwin SciViz

[![CI](https://github.com/visutwin/visutwin-sciviz/actions/workflows/ci.yml/badge.svg)](https://github.com/visutwin/visutwin-sciviz/actions/workflows/ci.yml)
[![Website](https://img.shields.io/badge/website-visutwin.com%2Fsciviz-0a7ea4.svg)](https://www.visutwin.com/sciviz)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](#platform-support)

**GPU-native scientific and in-situ visualization in C++23 (Metal & Vulkan via Slang) — built as first-class components of a physically based 3D scene.** · [visutwin.com/sciviz](https://www.visutwin.com/sciviz)

![Two reconnecting vortex tubes with their cores, FTLE ridges, a stream surface, pathlines, critical points, a contour slice and a line probe](docs/vortex-anatomy.png)

*`visutwin-vortex-anatomy`: Q/λ₂ vortex cores, dual FTLE ridges, stream ribbon, pathlines, critical points, contour slice and line probe — every layer is a component of one PBR scene.*

---

## Why VisuTwin SciViz?

Most scientific visualization libraries treat fields and volumes as a separate rendering pipeline from the rest of your application. VisuTwin SciViz is built directly on [VisuTwin Engine](https://github.com/visutwin/visutwin-engine) so scientific data lives natively inside a digital-twin scene:

- **One PBR scene, not a separate vis window.** Volume rendering, isosurfaces, stream tubes, slices, glyphs and unstructured grids are ordinary components on entities. They share depth buffers, lighting, shadows, picking, clipping and post-processing with CAD geometry, terrain and robots. A volume is lit by a headlight until `lightFrom` is set to the scene; then it takes the scene's lights and shadows, shadows itself, and can throw a shadow of its own ([limits](#lights-shadows-and-large-volumes)).
- **Zero-GPU in-situ coupling & live steering.** Link `visutwin::viz-insitu` (header-only: standard library, POSIX, JSON) into a running simulation on a cluster or workstation to stream volumes, fields, sensors and meshes over shared memory or TCP — and steer the solver live over JSON-RPC.
- **Modern GPU stack, no VTK/OpenGL runtime.** C++23 with single-source Slang shaders running natively on Metal and Vulkan, including GPU marching cubes, multi-field raymarching and surface LIC. Reads and writes VTK legacy/XML and gzip NRRD directly with no VTK dependency, and NetCDF and HDF5 through an optional target.
- **Modular targets & C API.** Use only what you need — from the engine-free in-situ header or CPU algorithms library up to the full GPU component suite and C API (`<visutwin/viz.h>`) for C, Julia or Python.

## Architecture

```
   simulation process                          visualization process
 ┌──────────────────────┐   snapshots   ┌────────────────────────────────────┐
 │ visutwin::viz-insitu │ ────────────▶ │ visutwin::viz-insitu  (receiver)   │
 │   publishVolume(...) │ ◀──────────── │ visutwin::viz-core    (algorithms) │
 └──────────────────────┘   JSON-RPC    │ visutwin::viz         (components) │
                                        │ visutwin-engine       (Metal/Vulkan)│
                                        └────────────────────────────────────┘
```

Five CMake targets, from least dependent to most. Link the one you need; each pulls in the layers it is built on.

| Target | Kind | Depends on | What it provides |
|---|---|---|---|
| `visutwin::viz-insitu` | header-only | C++23 stdlib, POSIX, nlohmann-json | In-situ coupling API: publish volumes, fields, sensors and meshes per timestep; shared-memory and TCP transports; JSON-RPC control channel |
| `visutwin::viz-core` | static | C++23 stdlib | CPU algorithms and I/O: marching cubes, flying edges, contours, cutting planes, integral lines, FTLE, LIC, hyperstreamlines, mesh/cell filters, rectilinear/curvilinear resampling, VTK legacy/XML and gzip NRRD readers & writers |
| `visutwin::viz-netcdf` | static, optional | `viz-core`, netcdf-c | NetCDF (classic and netCDF-4) and HDF5 reader: CF axes and time steps, two-dimensional coordinates and terrain-following levels, WRF and ROMS output, packed and missing values |
| `visutwin::viz` | static | `visutwin-engine` | Scene components (`VolumeRender`, `Isosurface` and `Slice` with optional surface LIC, `Streamlines`, `Pathlines`, `Streaklines`, `Particles`, `StreamSurface`, `Hyperstreamlines`, `Glyphs`, `Probe`, `DerivedField` for Q/λ₂/FTLE, `TimeSeriesSource`, `DataSetSource`, `OriginPlacement`, `UnstructuredGrid`, `ColorLegend`, `VolumeAxes`) and GPU bridges |
| `visutwin::viz-c` | shared | shared `visutwin-engine` | C API (`<visutwin/viz.h>`, `vtv_*`): the same components and data from C, Julia or Python |

`visutwin::viz-insitu` and `visutwin::viz-core` require no engine and no GPU stack (`-DVISUTWIN_VIZ_ENGINE=OFF`), so a headless simulation on a cluster can link them alone.

---

## How it looks in code

### Attach a visualization component to an entity

```cpp
#include "viz/components/isosurface.h"
#include "viz/volume.h"

auto volume = std::make_shared<vis::Volume3D>();
volume->dims = {64, 64, 64};
volume->data.resize(64 * 64 * 64);
// ... fill volume->data ...

engine.scripts()->registerType<vis::Isosurface>();
auto* entity = new visutwin::canvas::Entity();
entity->setEngine(&engine);
entity->addComponent<visutwin::canvas::ScriptComponent>();
engine.root()->addChild(entity);

auto* surface = entity->script()->create<vis::Isosurface>();
surface->setVolume(volume);
surface->setIsovalue(0.4f);          // re-extracted only when something that shapes it changes
```

A large volume's surface is extracted on a worker thread, and sent to the GPU over a few frames, the last one drawn until the new one is there (`computing()`); `computeNow()` waits for it. Before editing a volume, vector field or grid in place, call `waitForBackgroundReads()` (`viz/components/backgroundReads.h`).

The surface is an ordinary lit mesh in the scene: it casts and receives shadows, and the engine's picking, clipping and post-processing apply to it.

### Lights, shadows and large volumes

```cpp
#include "viz/components/volumeRender.h"

cloud->setLighting(true);
cloud->setLightFrom(vis::VolumeRender::LightFrom::Scene);   // not the headlight
cloud->setCastShadows(true);
cloud->setPrecision(vis::VolumePrecision::Normalized16);    // half the memory
cloud->setTextureBudget(1024.0f);                           // MiB
```

- **Lights.** The eight brightest that reach the volume, by the engine's falloffs. In lights that cast shadows (up to four) the volume shadows itself, through a grid of `shadowResolution` cells made on a worker thread when the look, the volume or a light changes, the last shadows drawn meanwhile (`computing()`). The scene's geometry shadows it from up to two directional lights (not with VSM shadow maps) and, under clustered lighting, the engine's default, from the four brightest point and spot lights.
- **The shadow it throws** (`castShadows`), from the four brightest lights that cast shadows, is dithered to the volume's opacity. It is thrown from the sides of the volume's box where the light leaves it, so it falls right on what is outside the box, not on things inside it. An engine without `MeshInstance::setOnlyLight` needs the scene to have only one light casting shadows.
- **Precision.** `half`, `normalized16` and `normalized8` keep a sample within 1/4096, 1/131070 and 1/510 of the volume's range. Volumes with missing samples use `half` instead of the integer formats. `precisionInUse` says what is drawn; an engine without the 16-bit formats draws `full`. A `Slice` has the same property, and shares the texture of a `VolumeRender` with the same setting.
- **Bricks.** A volume that is over `textureBudget`, or longer than a texture can be, is cut into bricks of 32³ cells and only those that show are kept. If they do not fit either, the volume is drawn from every 2nd, 4th, … sample (`brickLevel`). A volume in memory that is cut into bricks is not blended between time steps. A `Slice` does not use bricks: it uploads the whole volume in memory, or is cut on the CPU when a texture cannot hold it. The samples themselves stay in main memory.
- **Larger than memory.** `readNetcdf` with `maxSamples` (C API: `max_samples`) reads a longer variable through once, for a coarser volume of at most that many samples and the value range of every brick, and keeps the file open. `VolumeRender` then draws that at once and reads the bricks the view needs on two worker threads (`computing()`), neighbours together, finer ones where a sample covers more than a pixel, as many as `textureBudget` holds; `brickMemory` is the main memory for bricks read before. The samples of that first reading stay in main memory up to `keepBytes` (C API: `keep_bytes`; 1 GiB by default, four bytes a sample) and are not read again. For smooth playback give it room for two steps, which a `NetcdfSteps` reading ahead shares it between; the viewer takes a quarter of the machine's memory. A compressed file also takes up to 256 MiB per variable for unpacked chunks. `Volume3D::place` draws it in another box. Two time steps on one grid blend (`setBlend`, C API: `vtv_entity_set_blend`) and share `textureBudget`, so each may be coarser. At alpha 0 the next step's bricks are read ahead, and once `computing()` is false it is sharp from its first frame; a playing `TimeSeriesSource` does this by itself. The first time, a larger texture may be made for the two: the one before is drawn while it fills, and both take up memory for those frames. Played faster than its bricks can be read, a step sharpens as they arrive. A `Slice` reads the samples its plane cuts at full resolution, on a thread of its own, up to 16 million of them and 8192 a side; while it moves, and until they are there (`computing()`), it shows the coarser volume, as it does in `cpu` mode. A `Probe` reads the samples about its point or line in the same way, so its values are the file's once its `computing()` is false. An `Isosurface` shows the coarser volume's surface at first, then the file's own, for which it reads only the bricks it passes through. All of it has one resolution, so there are no cracks: the finest within `maxTriangles` (8 million by default), where `step` 1 is full resolution. A tighter clip box leaves room for a finer one. Between two time steps it is the surface of the mix, and the next step's is made ahead. The volume's own shadows use the coarser volume, and flat maps over the limit are refused. Curved grids (WRF, ROMS) and uneven axes are resampled brick by brick, to the samples the whole grid resampled would have; `readNetcdfVectors` still reads everything. `NetcdfSteps` (C API: `read_ahead`, `vtv_netcdf_step_ready`) goes through the time steps: it places the grid once and reads the next step on a thread of its own, for the memory of one more, while bricks of the step on screen go first. Data from elsewhere: implement `VolumeDetail`, or `ColumnSource` for a grid of columns, and pass it to `makeOverview`. An engine without `Texture::write` sends the whole atlas again for each batch of bricks.

Components on the same entity compose automatically. A `DerivedField` given a vector field computes Q, λ₂ or FTLE on a worker thread and feeds the entity's `VolumeRender`, `Slice`, `Isosurface` and `Probe`. Setting `licStrength > 0` on a `Slice` or `Isosurface` overlays surface LIC streaks from the entity's vector field; `Particles`, `Pathlines` and `Streaklines` follow a sibling `TimeSeriesSource` or `DataSetSource`.

### Couple and steer a running simulation

```cpp
#include "viz/insitu/networkTransport.h"
#include "viz/insitu/transportAdaptor.h"

using namespace vis;
auto transport = std::make_shared<NetworkClientTransport>(NetworkConfig{.host = "viz-host"});
transport->open();
TransportAdaptor adaptor(transport, {.everyNSteps = 5});
adaptor.rpc().on("setViscosity", [&](const rpc::json& p) { nu = p.at("value"); return nu; });

for (int step = 0; step < steps; ++step) {
    adaptor.beginTimestep(step * dt, step);       // handles steering requests from the viewer
    adaptor.publishVolume("temperature", temperature);
    adaptor.endTimestep();                        // publishes every 5th step
}
```

A method registered with `rpc().on` counts as a steering change unless it is passed `rpc::Effect::ReadOnly`. The response to a change carries `"steering": {"revision", "step"}`, and every snapshot carries the revision it was computed with (`InSituDataStore::Snapshot::steeringRevision`), so a viewer can tell when its change has arrived. A slow viewer does not hold up the simulation: over either transport, a snapshot it has not taken yet is replaced by the next, while JSON-RPC messages are never dropped. Shared-memory buffers have a fixed size, 64 MiB by default: a 256³ float volume needs more, so set `SharedMemoryConfig::bufferSize` from `serializedSnapshotBytes(snapshot)`. What the coupling costs is measured by [benchmarks/](benchmarks/README.md).

The simulation links `visutwin::viz-insitu` and nothing else. On the visualization side, a `TransportReceiver` populates an `InSituDataStore` that components read identically to in-process data. Uploading a very large volume (512³) takes several frames; `uploadVolumeTexture()` (`viz/bridge/sharedVolumeTexture.h`) does it on another thread while the previous volume is still drawn. See `visutwin-insitu-simulation` and `visutwin-insitu-viewer` in `viz/examples/` for a complete two-process runnable demo.

### Call from C, Julia or Python

```c
#include <visutwin/viz.h>

vtv_register_types();
vt_component_add(engine, entity, "isosurface");
vtv_volume_create(engine, &desc, &volume);
vtv_isosurface_set_volume(engine, entity, volume);
```

Built with `VISUTWIN_VIZ_NETCDF`, the C API also reads NetCDF and HDF5: `vtv_netcdf_open` lists a file's variables, `vtv_netcdf_get_times` its time steps, and `vtv_netcdf_read_volume` and `vtv_netcdf_read_vector_field` read one step; `max_samples` leaves a variable too large for memory in its file, read as it is drawn. `vtv_entity_set_blend` fades an entity's volume, slice, isosurface and probe from one step to the next. Other builds return `VT_ERROR_UNSUPPORTED`.

Once registered, SciViz component types are added, inspected and modified through the engine's own C calls by name. See [capi/include/visutwin/viz.h](capi/include/visutwin/viz.h) for the full API.

### Use in a CMake project

```cmake
find_package(VisuTwinViz CONFIG REQUIRED COMPONENTS viz)   # or: insitu core capi
target_link_libraries(my-app PRIVATE visutwin::viz)
```

`insitu` and `core` are found without `visutwin-engine` installed. The same target names work via `add_subdirectory` or `FetchContent`, with examples and tests excluded automatically.

---

## Quick start

**Prerequisites:** CMake 3.28+, Ninja, [vcpkg](https://vcpkg.io/) and a C++23 compiler (Apple Clang from a current Xcode, or GCC 14).

```bash
git clone https://github.com/visutwin/visutwin-sciviz.git && cd visutwin-sciviz
export VCPKG_ROOT=/path/to/vcpkg
cmake --preset standalone && cmake --build --preset standalone
ctest --preset standalone
open build-standalone/viz/examples/visutwin-vortex-anatomy.app
```

> The `standalone` preset fetches the pinned `visutwin-engine` revision and builds its dependencies via vcpkg, so the first configure takes a while. For Linux or macOS over Vulkan, use `--preset standalone-vulkan`. For the engine-free targets only (no GPU stack), use `--preset core`.

<details>
<summary><strong>Building against an already-installed engine, presets & CMake options</strong></summary>

### Over an installed engine

If you already build `visutwin-engine`, install it once and point SciViz at it. This is the fast path and what the `default` preset expects in `../install`:

```bash
cmake -S ../visutwin-engine -B ../visutwin-engine/build-install \
      -DVISUTWIN_ENGINE_SHARED=ON -DCMAKE_INSTALL_PREFIX=$PWD/../install
cmake --build ../visutwin-engine/build-install --target install
cmake --preset default && cmake --build --preset default
```

A sibling `../visutwin-engine` checkout's vcpkg tree is found automatically; any other location can be passed via `CMAKE_PREFIX_PATH`. The C API (`visutwin::viz-c`) is built when `visutwin-engine` is shared.

### Presets

| Preset | Engine | Builds |
|---|---|---|
| `default`, `release` | installed (`../install`) | everything, with the examples |
| `standalone` | fetched, platform default backend | everything, with the examples |
| `standalone-vulkan` | fetched, Vulkan backend | everything, with the examples |
| `core` | none | `viz-insitu`, `viz-core` and their tests |

The presets compile through [ccache](https://ccache.dev/) when it is installed; add `-DCMAKE_CXX_COMPILER_LAUNCHER=` to build without it.

### CMake options

| Option | Default | Description |
|---|---|---|
| `VISUTWIN_VIZ_ENGINE` | `AUTO` | `AUTO` (installed, else fetched), `INSTALLED`, `FETCH` or `OFF` |
| `VISUTWIN_VIZ_BUILD_EXAMPLES` | `OFF` | Example and demo programs (enabled by the presets) |
| `VISUTWIN_VIZ_BUILD_BENCHMARKS` | `ON` when top-level | Benchmark programs (engine-free) |
| `VISUTWIN_VIZ_BUILD_C_API` | `ON` | `visutwin::viz-c`, when the engine is shared |
| `VISUTWIN_VIZ_NETCDF` | `OFF` | `visutwin::viz-netcdf`, and NetCDF in the C API; needs netcdf-c (`brew install netcdf`, `apt install libnetcdf-dev`, or the vcpkg feature `netcdf`) |
| `VISUTWIN_VIZ_WARNINGS_AS_ERRORS` | `OFF` | `-Werror` on SciViz's own sources |

</details>

---

## Examples

Built into `viz/examples/` of the build tree when `VISUTWIN_VIZ_BUILD_EXAMPLES=ON`. Most run on procedural data with no download required.

### Flow & vortex analysis
| Program | What it demonstrates | Data |
|---|---|---|
| `visutwin-vortex-anatomy` | 3D vortex reconnection: Q/λ₂ cores, dual FTLE ridges, stream ribbon, pathlines, critical points, slice and line probe | procedural |
| `visutwin-lorenz` | Stream tubes with picking/selection, legend and termination reasons | procedural |
| `visutwin-tornado` | Velocity-mapped stream tubes through a tornado field | procedural |
| `visutwin-navier-stokes` | Trajectories around the core of a Navier-Stokes blowup candidate | procedural |
| `visutwin-hyperstreamlines` | Stress tensor field rendered as hyperstreamlines | procedural |
| `visutwin-lic` | 3D line integral convolution as volumetric detail | procedural |

### Volumetric, multi-field & GPU compute
| Program | What it demonstrates | Data |
|---|---|---|
| `visutwin-isabel` | Three fields of Hurricane Isabel in a single multi-channel raymarch | `tools/fetch-datasets.sh` |
| `visutwin-boron` | Lit volume rendering with an isosurface, axes and color legend | `tools/fetch-datasets.sh` |
| `visutwin-fields` | Slice with a line probe, glyphs and an unstructured grid | procedural |
| `visutwin-flood` | Flood over terrain with GPU marching cubes (`viz/algorithms/gpuMarchingCubes.h`) | user DEM |
| `visutwin-flywire` | Stream tubes through a fly-brain connectome field | `data/flywire/README.md` |
| `visutwin-netcdf-viewer` | Any field of a NetCDF or HDF5 file as a volume, a surface of one value, a slice or a map, with the value under the pointer, through its time steps, which fade into each other while playing. A step of over 64 million samples (`--max-samples`) is read in parts (needs `VISUTWIN_VIZ_NETCDF=ON`) | your file; procedural without one |
| `visutwin-origin` | Two tiles in a map projection (millions of metres) using 64-bit origins | procedural |
| `visutwin-multimodal-visual-demo` | Several of the above in one program, plus Hurricane Isabel through time | procedural (Isabel optional) |

### In-situ & headless
| Program | What it demonstrates | Data |
|---|---|---|
| `visutwin-insitu-viewer` + `visutwin-insitu-simulation` | Two-process in-situ coupling: engine-free simulation streaming over TCP or shared memory, steered via JSON-RPC (pause, speed, frequency, status) | procedural |
| `visutwin-insitu-series` | Simulation thread recorded into time series: live follow, stepping and playback | procedural |
| `visutwin-multimodal-demo`, `visutwin-visualization-demo` | Headless pipeline demos without a window | procedural |

Interactive programs load environment maps and fonts from `visutwin-engine`'s `assets/` directory (found automatically at configure time, or overridden at run time via `VISUTWIN_ENGINE_ASSETS`).

### Sample datasets

No datasets are committed to this repository. To fetch the public boron and Hurricane Isabel volumes (from [Inviwo](https://inviwo.org)'s data repository, under its terms):

```bash
tools/fetch-datasets.sh            # downloads into data/volumes
```

Run examples from the repository root, or set `VISUTWIN_DATA_PATH` to the folder holding the datasets. SciViz reads these formats and draws on several Inviwo and VTK designs, but links neither — see [NOTICE](NOTICE) for full attributions.

---

## Platform support

> **Status: alpha.** Active development; APIs may change between commits.

| Platform | Status |
|---|---|
| macOS, Apple silicon, Metal | Built and tested; CI |
| Linux, engine-free targets (`core`) | CI (GCC 14) |
| macOS, Vulkan over MoltenVK | Built and tested (`standalone-vulkan`) |
| Linux, Vulkan | CI (`standalone-vulkan`); not yet verified on physical Linux GPU |
| Windows | Not yet |

GPU marching cubes (`viz/algorithms/gpuMarchingCubes.h`) is a Slang compute kernel on the engine's compute API, so both backends build and run `visutwin-flood` and `visutwin-multimodal-visual-demo`.

## Tests

```bash
ctest --preset default             # CPU and null-device component tests
ctest --preset gpu                 # tests requiring a GPU device and window
ctest --preset core                # engine-free targets only
```

CPU unit tests link `visutwin::viz-core` only; component tests run headlessly on the engine's null graphics device.

## The VisuTwin stack

| Module | Repository | Role |
|---|---|---|
| VisuTwin Engine | [visutwin-engine](https://github.com/visutwin/visutwin-engine) | Core rendering engine: C++23, Metal & Vulkan, single-source Slang shaders |
| **VisuTwin SciViz** | **visutwin-sciviz** (this repo) | Scientific and in-situ visualization on the engine |
| VisuTwin Geo | visutwin-geo | WGS84 ellipsoid, 3D Tiles, terrain tiling, globe camera, atmosphere |
| VisuTwin Robotics | visutwin-robotics | URDF and MuJoCo pipelines for robotics and biomechanics |
| VisuTwin.jl | VisuTwin.jl | Julia bindings over the C APIs of Engine and SciViz |

## Contributing and licence

Contributions are welcome — start with [CONTRIBUTING.md](CONTRIBUTING.md).

VisuTwin SciViz is licensed under the [Apache License 2.0](LICENSE). The origins of the algorithms and file formats it implements are credited in [NOTICE](NOTICE).
