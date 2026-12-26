# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# The example and demo programs (VISUTWIN_VIZ_BUILD_EXAMPLES): one scene each, on the widget kit
# and the shared window-and-loop of exampleApp.h. The sources of the demos are in viz/demo.

# visutwin-engine's assets (environment maps, the UI fonts), which the interactive programs load
# through exampleApp.h. By default a sibling visutwin-engine checkout's, or the fetched engine's;
# ENV{VISUTWIN_ENGINE_ASSETS} overrides it when they run.
if(NOT VISUTWIN_ENGINE_ASSETS_DIR AND EXISTS "${VISUTWIN_VIZ_ROOT_DIR}/../visutwin-engine/assets")
    get_filename_component(_engineAssets "${VISUTWIN_VIZ_ROOT_DIR}/../visutwin-engine/assets" REALPATH)
    set(VISUTWIN_ENGINE_ASSETS_DIR "${_engineAssets}" CACHE PATH "visutwin-engine's assets directory")
endif()
if(NOT VISUTWIN_ENGINE_ASSETS_DIR)
    message(STATUS "visutwin-viz examples: no engine assets directory found; set VISUTWIN_ENGINE_ASSETS "
                   "to visutwin-engine's assets when running them")
endif()

set(_demoDir "${VISUTWIN_VIZ_ROOT_DIR}/viz/demo")

# visutwin_viz_program(<target> [INTERACTIVE <bundle id>] SOURCES <source>...)
#
# INTERACTIVE: a program with a window, which finds the engine's assets; a bundle on macOS.
function(visutwin_viz_program target)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "INTERACTIVE" "SOURCES")
    add_executable(${target} ${ARG_SOURCES})
    target_link_libraries(${target} PRIVATE visutwin::viz)
    target_compile_definitions(${target} PRIVATE VISUTWIN_VIZ_SOURCE_DIR="${VISUTWIN_VIZ_ROOT_DIR}")
    set_target_properties(${target} PROPERTIES FOLDER "examples")
    if(NOT ARG_INTERACTIVE)
        return()
    endif()
    target_compile_definitions(${target} PRIVATE VISUTWIN_ENGINE_ASSETS_DIR="${VISUTWIN_ENGINE_ASSETS_DIR}")
    if(APPLE)
        set_target_properties(${target} PROPERTIES
            MACOSX_BUNDLE ON
            MACOSX_BUNDLE_INFO_PLIST "${VISUTWIN_VIZ_ROOT_DIR}/Info.plist"
            MACOSX_BUNDLE_GUI_IDENTIFIER ${ARG_INTERACTIVE}
            XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER ${ARG_INTERACTIVE})
    endif()
    # metal-cpp's private implementation: a static engine leaves it to the application.
    if(VISUTWIN_ENGINE_BACKEND_METAL)
        target_sources(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/metalCppImplementation.cpp)
    endif()
endfunction()

# Stream tubes through a tornado.
visutwin_viz_program(visutwin-tornado INTERACTIVE com.visutwin.tornado SOURCES tornado-example.cpp)
# FlyWire connectome stream tubes (data/flywire/README.md).
visutwin_viz_program(visutwin-flywire INTERACTIVE com.visutwin.flywire SOURCES flywire-example.cpp)
# Blowup core trajectories of a Navier-Stokes solution.
visutwin_viz_program(visutwin-navier-stokes INTERACTIVE com.visutwin.navier-stokes SOURCES navier-stokes-example.cpp)
# Charge density: volume rendering, isosurface, legend.
visutwin_viz_program(visutwin-boron INTERACTIVE com.visutwin.boron SOURCES boron-example.cpp)
# Stream tubes: selection, legend, why lines end.
visutwin_viz_program(visutwin-lorenz INTERACTIVE com.visutwin.lorenz SOURCES lorenz-example.cpp)
# Three fields of a hurricane in one march: channels.
visutwin_viz_program(visutwin-isabel INTERACTIVE com.visutwin.isabel SOURCES isabel-example.cpp)
# 3D line integral convolution: streaks as a volume's detail.
visutwin_viz_program(visutwin-lic INTERACTIVE com.visutwin.lic SOURCES lic-example.cpp)
# A stress tensor field as hyperstreamlines.
visutwin_viz_program(visutwin-hyperstreamlines INTERACTIVE com.visutwin.hyperstreamlines
    SOURCES hyperstreamlines-example.cpp)
# A slice, glyphs and an unstructured grid, one scene each.
visutwin_viz_program(visutwin-fields INTERACTIVE com.visutwin.fields SOURCES fields-example.cpp)
# A simulation thread recorded into time series and shown as it runs.
visutwin_viz_program(visutwin-insitu-series INTERACTIVE com.visutwin.insitu-series SOURCES insitu-series-example.cpp)
# The same as two processes: a simulation with no engine sends over TCP or shared memory, steered
# back over JSON-RPC by the viewer.
add_executable(visutwin-insitu-simulation insitu-simulation.cpp)
target_link_libraries(visutwin-insitu-simulation PRIVATE visutwin::viz-insitu)
set_target_properties(visutwin-insitu-simulation PROPERTIES FOLDER "examples")
visutwin_viz_program(visutwin-insitu-viewer INTERACTIVE com.visutwin.insitu-viewer SOURCES insitu-viewer-example.cpp)
# Vortex Anatomy: 3D antiparallel vortex reconnection with Q/lambda2 cores, dual FTLE LCS, ribbon, pathlines, slice and probe.
visutwin_viz_program(visutwin-vortex-anatomy INTERACTIVE com.visutwin.vortex-anatomy SOURCES vortex-anatomy-example.cpp)
# Any NetCDF or HDF5 file: variables, time steps, slices and volumes.
if(TARGET visutwin-viz-netcdf)
    find_package(netCDF CONFIG REQUIRED)
    visutwin_viz_program(visutwin-netcdf-viewer INTERACTIVE com.visutwin.netcdf-viewer SOURCES netcdf-viewer-example.cpp)
    target_link_libraries(visutwin-netcdf-viewer PRIVATE visutwin::viz-netcdf netCDF::netcdf)
endif()
# Two tiles in a map projection: 64-bit origins, placed by them.
visutwin_viz_program(visutwin-origin INTERACTIVE com.visutwin.origin SOURCES origin-example.cpp)

# The pipeline without a window: algorithms and nodes run and report.
visutwin_viz_program(visutwin-visualization-demo
    SOURCES ${_demoDir}/main.cpp ${_demoDir}/visualizationDemo.cpp ${_demoDir}/visualizationDemo.h)
# Four procedural scenes (stream tubes, isosurfaces, glyphs, in-situ replay), without a window.
visutwin_viz_program(visutwin-multimodal-demo
    SOURCES ${_demoDir}/multiModalMain.cpp ${_demoDir}/multiModalDemo.cpp ${_demoDir}/multiModalDemo.h)

# A flood over a terrain: the water surface extracted on the GPU each step.
visutwin_viz_program(visutwin-flood INTERACTIVE com.visutwin.flood SOURCES flood-example.cpp)
# The multi-modal scenes with a window, and the Isabel hurricane through time.
visutwin_viz_program(visutwin-multimodal-visual-demo INTERACTIVE com.visutwin.multimodal-visual
    SOURCES ${_demoDir}/multiModalVisualMain.cpp ${_demoDir}/multiModalVisualDemo.cpp
            ${_demoDir}/multiModalVisualDemo.h)
