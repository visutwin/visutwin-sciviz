# ── Helper functions ────────────────────────────────────────────────────
function(visutwin_set_macos_bundle target_name bundle_id)
    set_target_properties(${target_name} PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST "${VISUTWIN_VIZ_ROOT_DIR}/Info.plist"
        MACOSX_BUNDLE_GUI_IDENTIFIER ${bundle_id}
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER ${bundle_id}
    )
endfunction()

# visutwin-engine's assets (environment maps), which the interactive programs load through
# examples/exampleApp.h. By default a sibling visutwin-engine checkout's; ENV{VISUTWIN_ENGINE_ASSETS}
# overrides it when they run.
if(NOT VISUTWIN_ENGINE_ASSETS_DIR AND EXISTS "${VISUTWIN_VIZ_ROOT_DIR}/../visutwin-engine/assets")
    get_filename_component(_engineAssets "${VISUTWIN_VIZ_ROOT_DIR}/../visutwin-engine/assets" REALPATH)
    set(VISUTWIN_ENGINE_ASSETS_DIR "${_engineAssets}" CACHE PATH "visutwin-engine's assets directory")
endif()

# An interactive program: a macOS bundle that finds the engine's assets.
function(visutwin_viz_interactive target_name bundle_id)
    visutwin_set_macos_bundle(${target_name} ${bundle_id})
    # metal-cpp's private implementation: a static engine leaves it to the application.
    target_sources(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/examples/metalCppImplementation.cpp)
    target_compile_definitions(${target_name} PRIVATE VISUTWIN_ENGINE_ASSETS_DIR="${VISUTWIN_ENGINE_ASSETS_DIR}"
        VISUTWIN_VIZ_SOURCE_DIR="${VISUTWIN_VIZ_ROOT_DIR}")
endfunction()

# ── In-situ coupling API (header-only, no renderer dependency) ─────────
#
# viz/insitu and viz/types use nothing but the standard library, POSIX and the
# header-only nlohmann-json (the JSON-RPC control channel), so a simulation can push
# timesteps into the visualization pipeline without linking the engine, ImGui or the
# rest of viz. Exported on its own for exactly that reason;
# visutwin-viz below builds on it.
add_library(visutwin-viz-insitu INTERFACE)
add_library(visutwin::viz-insitu ALIAS visutwin-viz-insitu)
set_target_properties(visutwin-viz-insitu PROPERTIES EXPORT_NAME viz-insitu)
target_compile_features(visutwin-viz-insitu INTERFACE cxx_std_23)
target_link_libraries(visutwin-viz-insitu INTERFACE nlohmann_json::nlohmann_json)
target_include_directories(visutwin-viz-insitu
    INTERFACE
        $<BUILD_INTERFACE:${VISUTWIN_VIZ_ROOT_DIR}>
        $<INSTALL_INTERFACE:${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}>)

# ── The ImGui/ImPlot overlay (viz/overlay/imguiOverlay.h) ──────────────
#
# A HUD drawn over an engine frame, on Metal and (when the engine has it) Vulkan. viz's own
# panels use the engine's widget kit (framework/ui); this stays, exported, only for robotics'
# HUD until that moves to the kit too. An engine package built with Vulkan needs imgui's
# vulkan-binding feature in this manifest.
add_library(visutwin-viz-overlay STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/overlay/imguiOverlay.cpp
)
if(APPLE)
    target_sources(visutwin-viz-overlay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/overlay/imguiMetalBridge.mm)
endif()
add_library(visutwin::viz-overlay ALIAS visutwin-viz-overlay)
set_target_properties(visutwin-viz-overlay PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    EXPORT_NAME viz-overlay)
target_compile_features(visutwin-viz-overlay PUBLIC cxx_std_23)
target_include_directories(visutwin-viz-overlay
    PUBLIC
        $<BUILD_INTERFACE:${VISUTWIN_VIZ_ROOT_DIR}>
        $<INSTALL_INTERFACE:${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}>)
target_link_libraries(visutwin-viz-overlay
    PUBLIC
        visutwin::engine
        imgui::imgui
        implot::implot
)

# ── The engine-free core (compiled; the standard library only) ─────────
#
# The larger parts of viz's CPU side that are not templates: the mesh filters, the surface
# extractors and tube, glyph and particle generators, and the file readers and writers. Most of that side is header-only (viz/types, viz/algorithms, viz/insitu:
# included and used, nothing to link); these are compiled once here instead of in every file
# that includes them. Nothing of the engine: the CPU unit tests link it, and so does visutwin-viz.
find_package(Threads REQUIRED)
add_library(visutwin-viz-core STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/contourExtractor3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/cuttingPlane3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/flyingEdges3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/ftleComputer3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/glyphGenerator3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/hyperstreamlines3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/marchingCubes.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/meshFilters.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/particleSystem3d.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/algorithms/surfaceLIC.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/generators/tubeMeshGenerator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/io/volumeFiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/io/vtkLegacy.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/io/vtkXml.cpp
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

# ── Static library — compiled sources ──────────────────────────────────
add_library(visutwin-viz STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/bridge/floodScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bridge/navierStokesScene.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/bridge/sensorGlyphBridge.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/loaders/isabelDataLoader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/loaders/pvmLoader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/colorLegend.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/coloredMesh.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/glyphs.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/slice.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/unstructuredGrid.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/volumeAxes.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/isosurface.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/pathlines.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/streamlines.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/streamSurface.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/hyperstreamlines.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/tracedLines.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/volumeRender.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/components/vizTypes.cpp
)
add_library(visutwin::viz ALIAS visutwin-viz)
# Linked into the shared C library (capi/) as well as into executables.
set_target_properties(visutwin-viz PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_target_properties(visutwin-viz PROPERTIES EXPORT_NAME viz)

target_include_directories(visutwin-viz
    PUBLIC
        ${VISUTWIN_VIZ_ROOT_DIR}        # "viz/algorithms/foo.h" style includes
)

target_link_libraries(visutwin-viz
    PUBLIC
        visutwin::viz-core
        visutwin::viz-insitu
        visutwin::engine
)


# ── 1. visutwin-tornado ────────────────────────────────────────────────
add_executable(visutwin-tornado MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/tornado-example.cpp
)
target_link_libraries(visutwin-tornado PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-tornado com.visutwin.tornado)

# ── 2. visutwin-visualization-demo ─────────────────────────────────────
add_executable(visutwin-visualization-demo
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/visualizationDemo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/visualizationDemo.h
)
target_link_libraries(visutwin-visualization-demo PRIVATE visutwin-viz)
target_compile_definitions(visutwin-visualization-demo PRIVATE VISUTWIN_VIZ_SOURCE_DIR="${VISUTWIN_VIZ_ROOT_DIR}")

# ── 3. visutwin-inviwo-demo ───────────────────────────────────────────
add_executable(visutwin-inviwo-demo
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoMain.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoDemo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoDemo.h
)
target_link_libraries(visutwin-inviwo-demo PRIVATE visutwin-viz)

# ── 4. visutwin-inviwo-visual-demo (widget kit + cameraControls) ───────────
add_executable(visutwin-inviwo-visual-demo MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoVisualMain.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoVisualDemo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoVisualDemo.h
)
target_link_libraries(visutwin-inviwo-visual-demo PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-inviwo-visual-demo com.visutwin.inviwo-visual)

# ── 5. visutwin-flood (widget kit + cameraControls) ────────────────────────
add_executable(visutwin-flood MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/flood-example.cpp
)
target_link_libraries(visutwin-flood PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-flood com.visutwin.flood)

# ── 6. visutwin-flywire (FlyWire connectome streamtubes) ──────────────
add_executable(visutwin-flywire MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/flywire-example.cpp
)
target_link_libraries(visutwin-flywire PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-flywire com.visutwin.flywire)

# ── 7. visutwin-navier-stokes (blowup core trajectories) ──────────────
add_executable(visutwin-navier-stokes MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/navier-stokes-example.cpp
)
target_link_libraries(visutwin-navier-stokes PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-navier-stokes com.visutwin.navier-stokes)

# ── 8. visutwin-boron (charge density: volume rendering, isosurface, legend) ──
add_executable(visutwin-boron MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/boron-example.cpp
)
target_link_libraries(visutwin-boron PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-boron com.visutwin.boron)

# ── 9. visutwin-lorenz (stream tubes: selection, legend, why lines end) ──
add_executable(visutwin-lorenz MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/lorenz-example.cpp
)
target_link_libraries(visutwin-lorenz PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-lorenz com.visutwin.lorenz)

# ── 10. visutwin-isabel (three fields of a hurricane in one march: channels) ──
add_executable(visutwin-isabel MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/isabel-example.cpp
)
target_link_libraries(visutwin-isabel PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-isabel com.visutwin.isabel)

# ── 11. visutwin-lic (3D line integral convolution: streaks as a volume's detail) ──
add_executable(visutwin-lic MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/lic-example.cpp
)
target_link_libraries(visutwin-lic PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-lic com.visutwin.lic)

# ── 12. visutwin-hyperstreamlines (a stress tensor field as hyperstreamlines) ──
add_executable(visutwin-hyperstreamlines MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/hyperstreamlines-example.cpp
)
target_link_libraries(visutwin-hyperstreamlines PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-hyperstreamlines com.visutwin.hyperstreamlines)

# ── 13. visutwin-fields (a slice, glyphs and an unstructured grid, one scene each) ──
add_executable(visutwin-fields MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/fields-example.cpp
)
target_link_libraries(visutwin-fields PRIVATE visutwin-viz)
visutwin_viz_interactive(visutwin-fields com.visutwin.fields)

# ── Install and export ─────────────────────────────────────────────────
# Packaged: the in-situ API (header-only, no dependencies, which is what a simulation coupling
# to viz needs) and the overlay (for robotics' HUD). The renderer side (visutwin-viz)
# still expects a source checkout.
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS visutwin-viz-insitu visutwin-viz-overlay EXPORT VisuTwinVizTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    INCLUDES DESTINATION ${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR})
install(FILES "${VISUTWIN_VIZ_ROOT_DIR}/viz/overlay/imguiOverlay.h"
    DESTINATION "${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}/viz/overlay")

foreach(_dir IN ITEMS insitu types)
    install(DIRECTORY "${VISUTWIN_VIZ_ROOT_DIR}/viz/${_dir}"
        DESTINATION "${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}/viz"
        FILES_MATCHING PATTERN "*.h")
endforeach()
install(FILES
        "${VISUTWIN_VIZ_ROOT_DIR}/viz/dataFlow.h"
        "${VISUTWIN_VIZ_ROOT_DIR}/viz/volume.h"
    DESTINATION "${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}/viz")
install(FILES "${VISUTWIN_VIZ_ROOT_DIR}/viz/nodes/sensorDataNode.h"
    DESTINATION "${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}/viz/nodes")
# dataFlow.h includes it (and it only types/, installed above).
install(FILES "${VISUTWIN_VIZ_ROOT_DIR}/viz/data/colormaps.h"
    DESTINATION "${VISUTWIN_VIZ_INSTALL_INCLUDE_DIR}/viz/data")

configure_package_config_file(
    "${VISUTWIN_VIZ_ROOT_DIR}/cmake/VisuTwinVizConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/VisuTwinViz")
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfigVersion.cmake"
    VERSION 0.1.0 COMPATIBILITY SameMinorVersion)

install(EXPORT VisuTwinVizTargets
    FILE VisuTwinVizTargets.cmake
    NAMESPACE visutwin::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/VisuTwinViz")
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/VisuTwinVizConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/VisuTwinViz")
