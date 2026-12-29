# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# viz's targets, from the least dependent to the most:
#
#   visutwin::viz-insitu   header-only: the in-situ coupling API (standard library, POSIX, nlohmann-json)
#   visutwin::viz-core     static: the CPU algorithms and file formats (standard library only)
#   visutwin::viz-netcdf   static, optional: the NetCDF and HDF5 reader (viz-core, netcdf-c)
#   visutwin::viz          static: the components and bridges, on visutwin-engine
#   visutwin::viz-c        shared: the C API (capi/), over a shared engine
#
# The first two are always built; viz-netcdf with VISUTWIN_VIZ_NETCDF; the last two when there is
# an engine (VISUTWIN_VIZ_ENGINE).

# ── In-situ coupling API (header-only, no renderer dependency) ─────────
#
# viz/insitu and viz/types use nothing but the standard library, POSIX and the
# header-only nlohmann-json (the JSON-RPC control channel), so a simulation can push
# timesteps into the visualization pipeline without linking the engine or the rest of
# viz. Exported on its own for exactly that reason; visutwin-viz below builds on it.
add_library(visutwin-viz-insitu INTERFACE)
add_library(visutwin::viz-insitu ALIAS visutwin-viz-insitu)
set_target_properties(visutwin-viz-insitu PROPERTIES EXPORT_NAME viz-insitu)
target_compile_features(visutwin-viz-insitu INTERFACE cxx_std_23)
# Threads: the transport adaptor polls on one of its own.
find_package(Threads REQUIRED)
target_link_libraries(visutwin-viz-insitu INTERFACE nlohmann_json::nlohmann_json Threads::Threads)
target_include_directories(visutwin-viz-insitu
    INTERFACE
        $<BUILD_INTERFACE:${VISUTWIN_VIZ_ROOT_DIR}>
        $<INSTALL_INTERFACE:${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}>)

# ── The engine-free core (compiled; the standard library only) ─────────
#
# The larger parts of viz's CPU side that are not templates: the mesh filters, the surface
# extractors and tube, glyph and particle generators, and the file readers and writers. Most of that side is header-only (viz/types, viz/algorithms, viz/insitu:
# included and used, nothing to link); these are compiled once here instead of in every file
# that includes them. Nothing of the engine: the CPU unit tests link it, and so does visutwin-viz.
add_library(visutwin-viz-core STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/columnVolume.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/contourExtractor3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/cuttingPlane3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/flyingEdges3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/ftleComputer3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/glyphGenerator3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/hyperstreamlines3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/marchingCubes.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/meshFilters.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/particleSystem3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/resampleGrid3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/surfaceLIC.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/generators/tubeMeshGenerator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/io/volumeFiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/io/vtkLegacy.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/io/vtkXml.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/loaders/isabelDataLoader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/loaders/pvmLoader.cpp
)
add_library(visutwin::viz-core ALIAS visutwin-viz-core)
set_target_properties(visutwin-viz-core PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    EXPORT_NAME viz-core)
target_compile_features(visutwin-viz-core PUBLIC cxx_std_23)
target_include_directories(visutwin-viz-core
    PUBLIC
        $<BUILD_INTERFACE:${VISUTWIN_VIZ_ROOT_DIR}>
        $<INSTALL_INTERFACE:${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}>)
target_link_libraries(visutwin-viz-core PUBLIC Threads::Threads)

# ── NetCDF and HDF5 files (optional) ───────────────────────────────────
#
# Apart from the core, which has no dependencies.
if(VISUTWIN_VIZ_NETCDF)
    find_package(netCDF CONFIG REQUIRED)
    add_library(visutwin-viz-netcdf STATIC ${CMAKE_CURRENT_SOURCE_DIR}/io/netcdfFiles.cpp)
    add_library(visutwin::viz-netcdf ALIAS visutwin-viz-netcdf)
    set_target_properties(visutwin-viz-netcdf PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        EXPORT_NAME viz-netcdf)
    target_link_libraries(visutwin-viz-netcdf PUBLIC visutwin-viz-core PRIVATE netCDF::netcdf)
endif()

# ── The engine side: components and bridges ────────────────────────────
if(VISUTWIN_VIZ_HAS_ENGINE)
    add_library(visutwin-viz STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/bridge/brickedVolume.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/bridge/navierStokesScene.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/bridge/sensorGlyphBridge.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/bridge/sharedVolumeTexture.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/bridge/streamedBricks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/backgroundReads.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/colorLegend.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/coloredMesh.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/glyphs.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/dataBox.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/dataSetSource.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/derivedField.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/originPlacement.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/probe.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/slice.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/timeSeriesSource.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/unstructuredGrid.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/volumeAxes.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/isosurface.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/pathlines.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/particles.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/streaklines.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/streamlines.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/streamSurface.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/hyperstreamlines.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/tracedLines.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/volumeRender.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/components/vizTypes.cpp
    )
    target_sources(visutwin-viz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/bridge/floodScene.cpp)
    add_library(visutwin::viz ALIAS visutwin-viz)
    # Linked into the shared C library (capi/) as well as into executables.
    set_target_properties(visutwin-viz PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        EXPORT_NAME viz)
    target_include_directories(visutwin-viz
        PUBLIC
            $<BUILD_INTERFACE:${VISUTWIN_VIZ_ROOT_DIR}>        # "viz/algorithms/foo.h" style includes
            $<INSTALL_INTERFACE:${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}>)
    target_link_libraries(visutwin-viz
        PUBLIC
            visutwin::viz-core
            visutwin::viz-insitu
            visutwin::engine
    )

    if(VISUTWIN_VIZ_BUILD_EXAMPLES)
        add_subdirectory(examples)
    endif()
endif()

# ── Install and export ─────────────────────────────────────────────────
#
# Export sets, so that find_package(VisuTwinViz) serves each kind of consumer:
#
#   VisuTwinVizCoreTargets   viz-insitu, viz-core: no engine, no GPU stack. What a simulation
#                            coupling to viz needs, found without visutwin-engine installed.
#   VisuTwinVizTargets       viz, viz-c: loaded when visutwin-engine is found as well.
include(CMakePackageConfigHelpers)

install(TARGETS visutwin-viz-insitu visutwin-viz-core EXPORT VisuTwinVizCoreTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR})
install(EXPORT VisuTwinVizCoreTargets
    FILE VisuTwinVizCoreTargets.cmake
    NAMESPACE visutwin::
    DESTINATION "${VISUTWIN_VIZ_INSTALL_CMAKE_DIR}")

# An export set of its own: only this one makes a consumer find netCDF.
if(TARGET visutwin-viz-netcdf)
    install(TARGETS visutwin-viz-netcdf EXPORT VisuTwinVizNetcdfTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(EXPORT VisuTwinVizNetcdfTargets
        FILE VisuTwinVizNetcdfTargets.cmake
        NAMESPACE visutwin::
        DESTINATION "${VISUTWIN_VIZ_INSTALL_CMAKE_DIR}")
endif()

# The headers, as "viz/..." below the include root: everything but the programs. Those of
# bridge/ and components/, and the few elsewhere that include the engine, are for visutwin::viz.
install(DIRECTORY "${VISUTWIN_VIZ_ROOT_DIR}/viz/"
    DESTINATION "${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}/viz"
    FILES_MATCHING PATTERN "*.h"
    PATTERN "examples" EXCLUDE
    PATTERN "demo" EXCLUDE
    PATTERN "research" EXCLUDE)

set(VISUTWIN_VIZ_EXPORTS_ENGINE_TARGETS OFF)
if(TARGET visutwin-viz)
    set(VISUTWIN_VIZ_EXPORTS_ENGINE_TARGETS ON)
    install(TARGETS visutwin-viz EXPORT VisuTwinVizTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        INCLUDES DESTINATION ${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR})
    # visutwin-viz-c joins this set in capi/.
    install(EXPORT VisuTwinVizTargets
        FILE VisuTwinVizTargets.cmake
        NAMESPACE visutwin::
        DESTINATION "${VISUTWIN_VIZ_INSTALL_CMAKE_DIR}")
endif()

install(FILES "${VISUTWIN_VIZ_ROOT_DIR}/LICENSE" "${VISUTWIN_VIZ_ROOT_DIR}/NOTICE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/visutwin-viz")

configure_package_config_file(
    "${VISUTWIN_VIZ_ROOT_DIR}/cmake/VisuTwinVizConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfig.cmake"
    INSTALL_DESTINATION "${VISUTWIN_VIZ_INSTALL_CMAKE_DIR}")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfigVersion.cmake"
    DESTINATION "${VISUTWIN_VIZ_INSTALL_CMAKE_DIR}")
