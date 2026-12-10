# VisuTwin SciViz

[![CI](https://github.com/visutwin/visutwin-sciviz/actions/workflows/ci.yml/badge.svg)](https://github.com/visutwin/visutwin-sciviz/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://en.cppreference.com/w/cpp/23)

![Two reconnecting vortex tubes with their cores, FTLE ridges, a stream surface, pathlines, critical points, a contour slice and a line probe](docs/vortex-anatomy.png)

*The `visutwin-vortex-anatomy` example: every layer is a component of one scene.*

**Scientific and in-situ visualization for digital twins: the `visutwin-sciviz`
layer of the VisuTwin stack, GPU-native and built on
[VisuTwin Engine](https://github.com/visutwin/visutwin-engine).** Volume
rendering, isosurfaces, stream tubes, glyphs, slices and unstructured grids are
components of an entity in a physically based scene: they share its depth
buffer, its lights and its camera with everything else the engine draws. A
running simulation pushes its timesteps into that scene through an in-situ API
that links nothing but the standard library.

> **Status: alpha.** The API is not stable and changes without notice.

## The VisuTwin stack

| Module | Repository | What it is |
|---|---|---|
| VisuTwin Engine | [visutwin-engine](https://github.com/visutwin/visutwin-engine) | The rendering engine: C++23, Metal and Vulkan, every shader once in Slang |
| **VisuTwin SciViz** | **visutwin-sciviz** (this repository) | Scientific and in-situ visualization on the engine |
| VisuTwin Geo | visutwin-geo | WGS84 ellipsoid, 3D Tiles, terrain tiling, globe camera, atmosphere |
| VisuTwin Robotics | visutwin-robotics | URDF and MuJoCo pipelines for robot and biomechanics visualization |
| VisuTwin.jl | VisuTwin.jl | Julia bindings over the C APIs of the engine and of SciViz |

## What is in it

Four targets, from the least dependent to the most. Link the one you need; each
brings the ones above it.

| Target | Kind | Depends on | What it holds |
|---|---|---|---|
| `visutwin::viz-insitu` | header-only | standard library, POSIX, nlohmann-json | The in-situ coupling API: publish volumes, fields, sensors and meshes per timestep; shared-memory and TCP transports; a JSON-RPC control channel |
| `visutwin::viz-core` | static | standard library | CPU algorithms and file formats: marching cubes, flying edges, contours, cutting planes, integral lines, FTLE, LIC, hyperstreamlines, mesh and cell filters, rectilinear and curvilinear grids resampled to uniform ones, VTK legacy and XML readers and writers |
| `visutwin::viz` | static | visutwin-engine | The components (`VolumeRender`, `Isosurface` and `Slice` with optional surface LIC, `Streamlines`, `Pathlines`, `Streaklines`, `Particles`, `StreamSurface`, `Hyperstreamlines`, `Glyphs`, `Probe`, `DerivedField` for Q, $\lambda_2$ and FTLE, `TimeSeriesSource`, `DataSetSource`, `OriginPlacement`, `UnstructuredGrid`, `ColorLegend`, `VolumeAxes`) and the bridges from data to engine meshes and textures |
| `visutwin::viz-c` | shared | a shared visutwin-engine | The C API (`<visutwin/viz.h>`, `vtv_*`): the same components and data from C, Julia or Python |

The first two need no engine and no GPU stack: a simulation on a cluster can
build and link them alone (`-DVISUTWIN_VIZ_ENGINE=OFF`).

```
   simulation process                          visualization process
 ┌──────────────────────┐   snapshots   ┌────────────────────────────────────┐
 │ visutwin::viz-insitu │ ────────────▶ │ visutwin::viz-insitu  (receiver)   │
 │   publishVolume(...) │ ◀──────────── │ visutwin::viz-core    (algorithms) │
 └──────────────────────┘   JSON-RPC    │ visutwin::viz         (components) │
                                        │ visutwin-engine       (Metal/Vulkan)│
                                        └────────────────────────────────────┘
```

## Quick start

You need CMake 3.28+, Ninja, [vcpkg](https://vcpkg.io/) and a C++23 compiler
(Apple Clang from a current Xcode, or GCC 14).

```bash
git clone https://github.com/visutwin/visutwin-sciviz.git && cd visutwin-sciviz
export VCPKG_ROOT=/path/to/vcpkg
cmake --preset standalone && cmake --build --preset standalone
ctest --preset standalone
open build-standalone/viz/examples/visutwin-lorenz.app
```

The `standalone` preset fetches visutwin-engine at the revision this tree was
tested against and builds it here, so the first configure builds the engine's
dependencies through vcpkg and takes a while.

### Over an installed engine

When you already build the engine, install it once and point viz at it. This is
the fast path, and what the `default` preset does with an engine installed in
`../install`:

```bash
cmake -S ../visutwin-engine -B ../visutwin-engine/build-install \
      -DVISUTWIN_ENGINE_SHARED=ON -DCMAKE_INSTALL_PREFIX=$PWD/../install
cmake --build ../visutwin-engine/build-install --target install
cmake --preset default && cmake --build --preset default
```

The engine's own dependencies come from the vcpkg tree it was built with; a
sibling `../visutwin-engine` checkout's is found automatically, any other goes
on `CMAKE_PREFIX_PATH`. The C API (`visutwin::viz-c`) is built over a shared
engine only.

### Presets and options

| Preset | Engine | Builds |
|---|---|---|
| `default`, `release` | installed (`../install`) | everything, with the examples |
| `standalone` | fetched, the platform's default backend | everything, with the examples |
| `standalone-vulkan` | fetched, Vulkan backend | everything, with the examples |
| `core` | none | `viz-insitu`, `viz-core` and their tests |

| Option | Default | |
|---|---|---|
| `VISUTWIN_VIZ_ENGINE` | `AUTO` | `AUTO` (installed, else fetched), `INSTALLED`, `FETCH` or `OFF` |
| `VISUTWIN_VIZ_BUILD_EXAMPLES` | `OFF` | The example and demo programs (the presets turn them on) |
| `VISUTWIN_VIZ_BUILD_C_API` | `ON` | `visutwin::viz-c`, when the engine is shared |
| `VISUTWIN_VIZ_WARNINGS_AS_ERRORS` | `OFF` | `-Werror` on viz's own sources |

| Platform | Status |
|---|---|
| macOS, Apple silicon, Metal | Built and tested; CI |
| Linux, engine-free targets | CI (GCC 14) |
| macOS, Vulkan over MoltenVK | Built and tested (`standalone-vulkan`) |
| Linux, Vulkan | The same preset, in CI; not yet verified on a Linux machine |
| Windows | Not yet |

GPU marching cubes (`viz/algorithms/gpuMarchingCubes.h`) is a Slang kernel on
the engine's compute API, so it and the two programs built on it
(`visutwin-flood`, `visutwin-multimodal-visual-demo`) build on either backend.

## Using it

### In a CMake project

```cmake
find_package(VisuTwinViz CONFIG REQUIRED COMPONENTS viz)   # or: insitu core capi
target_link_libraries(my-app PRIVATE visutwin::viz)
```

`insitu` and `core` are found without visutwin-engine installed. As a
subdirectory or through FetchContent the same targets are there under the same
names, and the examples and tests stay out of your build.

### A component on an entity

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

The surface is an ordinary lit mesh of the scene: it casts and receives
shadows, and the engine's picking, clipping and post-processing apply to it.

Components on one entity work together. A `DerivedField` given a vector field
computes Q, $\lambda_2$ or FTLE on a worker thread and hands the scalar to the
entity's `VolumeRender`, `Slice`, `Isosurface` and `Probe`, setting the
isosurface to a useful level. A `Slice` or `Isosurface` with `licStrength`
above 0 overlays surface LIC streaks of the entity's vector field; an
isosurface keeps its streaks across isovalues. `Particles` move through
whatever field is set each frame, and `Streaklines` follow the same series as
`Pathlines`; a `TimeSeriesSource` or `DataSetSource` beside them feeds them all.

### Coupling a running simulation

```cpp
#include "viz/insitu/networkTransport.h"
#include "viz/insitu/transportAdaptor.h"

using namespace vis;
auto transport = std::make_shared<NetworkClientTransport>(NetworkConfig{.host = "viz-host"});
transport->open();
TransportAdaptor adaptor(transport, {.everyNSteps = 5});
adaptor.rpc().on("setViscosity", [&](const rpc::json& p) { nu = p.at("value"); return nu; });

for (int step = 0; step < steps; ++step) {
    adaptor.beginTimestep(step * dt, step);       // answers the visualization's requests
    adaptor.publishVolume("temperature", temperature);
    adaptor.endTimestep();                        // sends every 5th step
}
```

The simulation links `visutwin::viz-insitu` and nothing else. On the other side
a `TransportReceiver` fills an `InSituDataStore` that the components read as
they read in-process data (`viz/insitu/transportAdaptor.h`). Both halves, runnable:
`visutwin-insitu-simulation` and `visutwin-insitu-viewer` in `viz/examples`.

### From C, Julia or Python

```c
#include <visutwin/viz.h>

vtv_register_types();
vt_component_add(engine, entity, "isosurface");
vtv_volume_create(engine, &desc, &volume);
vtv_isosurface_set_volume(engine, entity, volume);
```

Once registered, viz's component types are added, described and edited with the
engine's own C calls, by name. `capi/include/visutwin/viz.h` documents the rest.

## Examples

Built with `VISUTWIN_VIZ_BUILD_EXAMPLES=ON` (the presets turn it on), into
`viz/examples/` of the build tree.

| Program | Shows | Data |
|---|---|---|
| `visutwin-lorenz` | Stream tubes with selection, a legend, and why each line ended | procedural |
| `visutwin-tornado` | Velocity-mapped stream tubes through a tornado | procedural |
| `visutwin-fields` | A slice with a line probe, glyphs and an unstructured grid, one scene each | procedural |
| `visutwin-insitu-series` | A simulation thread recorded into time series: followed live, stepped and played back | procedural |
| `visutwin-insitu-viewer` + `visutwin-insitu-simulation` | The same as two processes: an engine-free simulation sends over TCP or shared memory and is steered back over JSON-RPC (pause, speed, frequency, status) | procedural |
| `visutwin-origin` | Two tiles in a map projection, metres in the millions: placed by their 64-bit origins, axes in the projection's coordinates | procedural |
| `visutwin-lic` | 3D line integral convolution as the detail of a volume | procedural |
| `visutwin-hyperstreamlines` | A stress tensor field as hyperstreamlines | procedural |
| `visutwin-navier-stokes` | Trajectories around the core of a Navier-Stokes blowup candidate | procedural |
| `visutwin-vortex-anatomy` | 3D vortex reconnection: Q/$\lambda_2$ cores, dual FTLE ridges, stream ribbon, pathlines, critical points, slice and probe | procedural |
| `visutwin-boron` | Lit volume rendering with an isosurface, axes and a legend | `tools/fetch-datasets.sh` |
| `visutwin-isabel` | Three fields of Hurricane Isabel in one raymarch | `tools/fetch-datasets.sh` |
| `visutwin-flywire` | Stream tubes through a fly-brain connectome field | `data/flywire/README.md` |
| `visutwin-flood` | A flood over terrain, the water surface extracted on the GPU | a DEM you supply |
| `visutwin-multimodal-visual-demo` | Several of the above in one program, and Isabel through time | procedural, Isabel optional |
| `visutwin-multimodal-demo`, `visutwin-visualization-demo` | The pipeline without a window | procedural |

The interactive programs load environment maps and fonts from visutwin-engine's
`assets` directory: a sibling checkout's or the fetched engine's is found at
configure time, and `VISUTWIN_ENGINE_ASSETS` overrides it at run time.

### Sample data

No dataset is stored in this repository.

```bash
tools/fetch-datasets.sh            # boron and Hurricane Isabel volumes, into data/volumes
```

fetches the volumes of `visutwin-boron` and `visutwin-isabel` from
[Inviwo](https://inviwo.org)'s data folder, under the terms stated there. Run
the examples from the repository root, or set `VISUTWIN_DATA_PATH` to the
folders that hold the data. viz reads the file formats these datasets come in
and follows several of Inviwo's and VTK's designs, but includes and links
neither: [NOTICE](NOTICE) lists every origin.

## Tests

```bash
ctest --preset default             # everything that needs no GPU
ctest --preset gpu                 # the tests that need a device and a window
ctest --preset core                # the engine-free targets alone
```

The unit tests of the CPU side link `visutwin::viz-core` only; those of the
components run on the engine's null graphics device.

## Contributing and licence

Contributions are welcome: start with [CONTRIBUTING.md](CONTRIBUTING.md).

VisuTwin SciViz is licensed under the [Apache License 2.0](LICENSE). The origins of
the algorithms and file formats it implements are credited in [NOTICE](NOTICE).
