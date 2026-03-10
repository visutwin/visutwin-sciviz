cmake_minimum_required(VERSION 3.28)
project(visutwin-viz LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# ── External project paths ─────────────────────────────────────────────
set(VISUTWIN_CANVAS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../visutwin-canvas"
    CACHE PATH "Path to visutwin-canvas source tree")

if(NOT EXISTS "${VISUTWIN_CANVAS_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "visutwin-canvas not found at ${VISUTWIN_CANVAS_DIR}. "
        "Set VISUTWIN_CANVAS_DIR to the root of the visutwin-canvas project.")
endif()

# ── Bring in the canvas engine library only (skip canvas examples) ─────
set(VISUTWIN_ROOT_DIR "${VISUTWIN_CANVAS_DIR}")
add_subdirectory("${VISUTWIN_CANVAS_DIR}/engine" "${CMAKE_BINARY_DIR}/_deps/visutwin-canvas-engine")

# ── ImGui / ImPlot (viz's own deps, not in canvas) ────────────────────
find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)

# ── OBJCXX for the Metal ImGui bridge (.mm file) ──────────────────────
enable_language(OBJCXX)

# ── Project root for Info.plist and source references ──────────────────
set(VISUTWIN_VIZ_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# ── Viz sources and targets ────────────────────────────────────────────
add_subdirectory(viz)
