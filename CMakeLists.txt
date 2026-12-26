# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers

cmake_minimum_required(VERSION 3.28)
project(visutwin-viz VERSION 0.1.0 LANGUAGES C CXX)
# The interactive programs are macOS bundles over an engine that links Apple's frameworks.
if(APPLE)
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++ modules: otherwise CMake scans each GCC compile for them, a step ccache cannot cache.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# ── Options ─────────────────────────────────────────────────────────────
# Off by default, so a project that consumes viz (add_subdirectory, FetchContent, or an install
# made for it) does not build thirteen programs it will not run. The presets turn them on.
option(VISUTWIN_VIZ_BUILD_EXAMPLES "Build the example and demo programs" OFF)
option(VISUTWIN_VIZ_BUILD_C_API "Build the C API shared library (visutwin_viz_c), over a shared engine" ON)
option(VISUTWIN_VIZ_BUILD_BENCHMARKS "Build the benchmark programs" ${PROJECT_IS_TOP_LEVEL})
option(VISUTWIN_VIZ_NETCDF "Build visutwin::viz-netcdf, the NetCDF and HDF5 reader (needs netcdf-c)" OFF)
option(VISUTWIN_VIZ_WARNINGS "Build with -Wall -Wextra" ON)
option(VISUTWIN_VIZ_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# ── Project root for Info.plist and source references ──────────────────
set(VISUTWIN_VIZ_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})

include(GNUInstallDirs)
set(VISUTWIN_VIZ_INSTALL_INCLUDE_DIR "${CMAKE_INSTALL_INCLUDEDIR}/visutwin")
set(VISUTWIN_VIZ_INSTALL_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/VisuTwinViz")

# ── The engine ──────────────────────────────────────────────────────────
# Installed, fetched, or none (VISUTWIN_VIZ_ENGINE): cmake/VisuTwinVizEngine.cmake. Before the
# warning flags below, which are for this project's own sources.
include(cmake/VisuTwinVizEngine.cmake)

# ── viz's own deps, not in the engine ────────────────────────────────────
# JSON-RPC for the in-situ control channel (viz/insitu/rpc.h).
find_package(nlohmann_json CONFIG REQUIRED)

# Warnings for this project's own targets (dependencies arrive as imported targets, and their
# headers as system includes). -Wmissing-field-initializers is off because partial aggregate
# initialisation is an idiom here, as in the engine.
if(VISUTWIN_VIZ_WARNINGS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:-Wall;-Wextra;-Wno-missing-field-initializers>")
    if(VISUTWIN_VIZ_WARNINGS_AS_ERRORS)
        add_compile_options("$<$<COMPILE_LANGUAGE:CXX,OBJCXX>:-Werror>")
    endif()
endif()

# vcpkg's zlib reaches a link line through the engine twice, as two imported targets for one
# libz.a; Apple's linker links it once and warns for every executable. Say nothing instead.
if(APPLE)
    include(CheckLinkerFlag)
    check_linker_flag(CXX "-Wl,-no_warn_duplicate_libraries" VISUTWIN_VIZ_LINKER_NO_DUPLICATE_WARNING)
    if(VISUTWIN_VIZ_LINKER_NO_DUPLICATE_WARNING)
        add_link_options("-Wl,-no_warn_duplicate_libraries")
    endif()
endif()

# ── The C API (libvisutwin_viz_c), over the engine's ───────────────────────
# Before viz/: it links visutwin-viz by name, resolved once viz/ has defined it.
set(VISUTWIN_VIZ_HAS_C_API OFF)
if(VISUTWIN_VIZ_HAS_ENGINE AND VISUTWIN_VIZ_BUILD_C_API)
    add_subdirectory(capi)
endif()

# ── Viz sources and targets ────────────────────────────────────────────
add_subdirectory(viz)

# ── Tests (ctest; BUILD_TESTING, on by default when this is the top project) ──
if(PROJECT_IS_TOP_LEVEL)
    include(CTest)
    if(BUILD_TESTING)
        add_subdirectory(tests)
    endif()
endif()

# ── Benchmarks ──────────────────────────────────────────────────────────
if(VISUTWIN_VIZ_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()
