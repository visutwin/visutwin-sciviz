# Contributing

Notes for working on VisuTwin SciViz (`visutwin-sciviz`) itself. For building and using it, see the
[README](README.md).

## Reporting and submitting

- Bugs and feature requests: open an
  [issue](https://github.com/visutwin/visutwin-sciviz/issues). For a rendering
  bug, say which backend (Metal or Vulkan) and which engine revision.
- A bug that reproduces without viz belongs to
  [visutwin-engine](https://github.com/visutwin/visutwin-engine/issues).
- Pull requests: one change per request, with the test that covers it. CI must
  pass; the checks below are the ones it runs.

## Layout

```
visutwin-sciviz/
├── viz/
│   ├── types/         # Grids, fields, line sets (header-only, engine-free)
│   ├── algorithms/    # Extractors, tracers, filters (engine-free; the larger ones compiled into viz-core)
│   ├── generators/    # Procedural fields, tube meshes
│   ├── io/            # VTK legacy and XML, raw volume files, NetCDF and HDF5 (optional target)
│   ├── insitu/        # The in-situ coupling API and its transports (header-only, engine-free)
│   ├── temporal/      # Timestep cache, interpolation, statistics
│   ├── data/          # Colour maps, transfer functions, selection, axis ticks
│   ├── nodes/         # Data-flow nodes over the algorithms
│   ├── rendering/     # The volume raymarch shader's composition
│   ├── bridge/        # From viz data to engine meshes, textures and materials
│   ├── components/    # What an entity carries: VolumeRender, Isosurface, Streamlines, ...
│   ├── loaders/       # Dataset-specific readers (PVM, Isabel, DEM)
│   ├── examples/      # The example programs and their shared window-and-loop
│   └── demo/          # Larger demo programs
├── capi/              # The C API (libvisutwin_viz_c) over the engine's
├── benchmarks/        # Benchmark programs, their scripts and results
├── tests/             # Unit tests; tests/package holds the find_package consumers CI builds
├── tools/             # Dataset scripts
└── cmake/             # Package config, engine resolution
```

## The rules the build enforces

- **The engine-free side stays engine-free.** `viz/types`, `viz/algorithms`
  (but for `gpuMarchingCubes.h`, `terrainMeshGenerator.h` and
  `floodVolumeGenerator.h`), `viz/generators`, `viz/io`, `viz/insitu`,
  `viz/temporal`, `viz/data`, `viz/nodes` and `viz/rendering` include nothing
  of visutwin-engine, SDL or spdlog. The `core` preset builds and tests them
  with no engine on the machine; a stray include fails there.
- **Backend-specific code is guarded.** Anything that names a Metal or Vulkan
  type is compiled only when `VISUTWIN_ENGINE_BACKEND_METAL` /
  `VISUTWIN_ENGINE_BACKEND_VULKAN` says the engine has that backend, and the
  library builds without it.
- **No warnings.** viz's own sources build with `-Wall -Wextra`, and CI adds
  `-Werror`.
- **New public headers are installed by being where they are**: everything
  under `viz/` but `examples`, `demo` and `research` is installed. A new
  compiled source is added to `viz-core` (engine-free) or `viz` in
  `viz/CMakeLists.txt`.
- **A new C function** is declared in `capi/include/visutwin/viz.h` and listed
  in both `capi/exports.txt` (macOS) and `capi/exports.map` (Linux).

## Checks before a pull request

```bash
cmake --preset default -DVISUTWIN_VIZ_WARNINGS_AS_ERRORS=ON
cmake --build --preset default
ctest --preset default            # and `ctest --preset gpu` on a machine with a display
cmake --preset core && cmake --build --preset core && ctest --preset core
```

When a change needs a newer visutwin-engine, update
`VISUTWIN_VIZ_ENGINE_GIT_TAG` in `cmake/VisuTwinVizEngine.cmake` to the engine
revision it was tested against, in the same pull request. When the engine's
dependencies change, mirror them in the `engine` feature of `vcpkg.json` and
keep `builtin-baseline` equal to the engine's.

## Conventions

- C++23, the engine's naming: `camelCase` files and functions, `PascalCase`
  types, `_member` fields.
- Every source file begins with the SPDX line and the copyright line.
- Comments are short. A header opens with a few lines saying what the thing is,
  plus a usage snippet when that is not obvious. A public declaration gets a
  one- or two-line `///` comment when its name does not already say enough.
- Code comments say why, not what: a constraint, an invariant, a non-obvious
  choice. No narration of what the next lines do, no derivations, measurements
  or history (those go in the commit message or the docs), and no decorative
  banners.
- An algorithm, interface or file format with a published origin is credited in
  [NOTICE](NOTICE), and no third-party source is copied in without its licence.
- No dataset is committed. A script under `tools/` fetches or generates it, and
  its directory under `data/` is ignored by git.

## Licence

By contributing you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE).
