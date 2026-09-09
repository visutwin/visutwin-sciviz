# ── Helper function ─────────────────────────────────────────────────────
function(visutwin_set_macos_bundle target_name bundle_id)
    set_target_properties(${target_name} PROPERTIES
        MACOSX_BUNDLE_INFO_PLIST "${VISUTWIN_VIZ_ROOT_DIR}/Info.plist"
        MACOSX_BUNDLE_GUI_IDENTIFIER ${bundle_id}
        XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER ${bundle_id}
    )
endfunction()

# ── Static library — compiled sources ──────────────────────────────────
add_library(visutwin-viz STATIC
    ${CMAKE_CURRENT_SOURCE_DIR}/networkEvaluator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/rendering/volumeShaderComposer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/overlay/imguiOverlay.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/overlay/imguiMetalBridge.mm
)
add_library(visutwin::viz ALIAS visutwin-viz)

target_include_directories(visutwin-viz
    PUBLIC
        ${VISUTWIN_VIZ_ROOT_DIR}        # "viz/algorithms/foo.h" style includes
)

target_link_libraries(visutwin-viz
    PUBLIC
        visutwin-canvas
        imgui::imgui
        implot::implot
)

# ── cameraControls from canvas examples ────────────────────────────────
set(CAMERA_CONTROLS_CPP "${VISUTWIN_CANVAS_DIR}/examples/cameraControls.cpp")
set(CAMERA_CONTROLS_INC "${VISUTWIN_CANVAS_DIR}/examples")

# ── 1. visutwin-tornado ────────────────────────────────────────────────
add_executable(visutwin-tornado MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/tornado-example.cpp
    ${CAMERA_CONTROLS_CPP}
)
target_include_directories(visutwin-tornado PRIVATE ${CAMERA_CONTROLS_INC})
target_link_libraries(visutwin-tornado PRIVATE visutwin-viz)
visutwin_set_macos_bundle(visutwin-tornado com.visutwin.tornado)

# ── 2. visutwin-visualization-demo ─────────────────────────────────────
add_executable(visutwin-visualization-demo
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/main.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/visualizationDemo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/visualizationDemo.h
)
target_link_libraries(visutwin-visualization-demo PRIVATE visutwin-viz)

# ── 3. visutwin-inviwo-demo ───────────────────────────────────────────
add_executable(visutwin-inviwo-demo
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoMain.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoDemo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoDemo.h
)
target_link_libraries(visutwin-inviwo-demo PRIVATE visutwin-viz)

# ── 4. visutwin-inviwo-visual-demo (ImGui + cameraControls) ───────────
add_executable(visutwin-inviwo-visual-demo MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoVisualMain.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoVisualDemo.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/demo/inviwoVisualDemo.h
    ${CAMERA_CONTROLS_CPP}
)
target_include_directories(visutwin-inviwo-visual-demo PRIVATE ${CAMERA_CONTROLS_INC})
target_link_libraries(visutwin-inviwo-visual-demo PRIVATE visutwin-viz)
visutwin_set_macos_bundle(visutwin-inviwo-visual-demo com.visutwin.inviwo-visual)

# ── 5. visutwin-flood (ImGui + cameraControls) ────────────────────────
add_executable(visutwin-flood MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/flood-example.cpp
    ${CAMERA_CONTROLS_CPP}
)
target_include_directories(visutwin-flood PRIVATE ${CAMERA_CONTROLS_INC})
target_link_libraries(visutwin-flood PRIVATE visutwin-viz)
visutwin_set_macos_bundle(visutwin-flood com.visutwin.flood)

# ── 6. visutwin-flywire (FlyWire connectome streamtubes) ──────────────
add_executable(visutwin-flywire MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/flywire-example.cpp
    ${CAMERA_CONTROLS_CPP}
)
target_include_directories(visutwin-flywire PRIVATE ${CAMERA_CONTROLS_INC})
target_link_libraries(visutwin-flywire PRIVATE visutwin-viz)
visutwin_set_macos_bundle(visutwin-flywire com.visutwin.flywire)

# ── 7. visutwin-navier-stokes (blowup core trajectories) ──────────────
add_executable(visutwin-navier-stokes MACOSX_BUNDLE
    ${CMAKE_CURRENT_SOURCE_DIR}/examples/navier-stokes-example.cpp
    ${CAMERA_CONTROLS_CPP}
)
target_include_directories(visutwin-navier-stokes PRIVATE ${CAMERA_CONTROLS_INC})
target_link_libraries(visutwin-navier-stokes PRIVATE visutwin-viz)
visutwin_set_macos_bundle(visutwin-navier-stokes com.visutwin.navier-stokes)
