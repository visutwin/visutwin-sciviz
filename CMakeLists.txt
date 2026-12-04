cmake_minimum_required(VERSION 3.28)
project(visutwin-viz LANGUAGES C CXX)
enable_language(OBJCXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

# ── The engine ──────────────────────────────────────────────────
#
# Consumed as an installed library, never by add_subdirectory: the engine is built
# and installed once, and every consumer links that one artifact instead of
# compiling its own copy into its build tree.
#
#   cmake -S . -B build -DCMAKE_PREFIX_PATH="<engine-prefix>;<engine-vcpkg-tree>"
#
# Build and install the engine first (a shared build keeps consumers small):
#   cmake -S ../visutwin-engine -B ../visutwin-engine/build-install \
#         -DVISUTWIN_ENGINE_SHARED=ON -DCMAKE_INSTALL_PREFIX=<engine-prefix>
#   cmake --build ../visutwin-engine/build-install --target install
#
# The presets look in ../install (CMakePresets.json). The engine's own dependencies come from the
# vcpkg tree it was built with; a sibling engine checkout's is added here when it is there, so
# a preset (which cannot name this machine's triplet) needs no more than the install prefix.
if(VCPKG_TARGET_TRIPLET)
    foreach(_engineBuild build build-install)
        set(_engineVcpkg "${CMAKE_CURRENT_SOURCE_DIR}/../visutwin-engine/${_engineBuild}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}")
        if(EXISTS "${_engineVcpkg}")
            get_filename_component(_engineVcpkg "${_engineVcpkg}" ABSOLUTE)
            list(APPEND CMAKE_PREFIX_PATH "${_engineVcpkg}")
            break()
        endif()
    endforeach()
endif()
find_package(VisuTwinEngine CONFIG REQUIRED)
message(STATUS "visutwin-engine: ${VisuTwinEngine_DIR} (shared=${VISUTWIN_ENGINE_SHARED})")

# ── ImGui / ImPlot (viz's own deps, not in the engine) ────────────────────
# JSON-RPC for the in-situ control channel (viz/insitu/rpc.h).
find_package(nlohmann_json CONFIG REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)

# OBJCXX is enabled in the project() declaration above

# ── Project root for Info.plist and source references ──────────────────
set(VISUTWIN_VIZ_ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR})

include(GNUInstallDirs)
set(VISUTWIN_VIZ_INSTALL_INCLUDE_DIR "${CMAKE_INSTALL_INCLUDEDIR}/visutwin")

# ── The C API (libvisutwin_viz_c), over the engine's ───────────────────────
# Before viz/: it links visutwin-viz by name, resolved once viz/ has defined it.
add_subdirectory(capi)

# ── Viz sources and targets ────────────────────────────────────────────
add_subdirectory(viz)

# ── Tests (ctest; BUILD_TESTING, on by default) ────────────────────────
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
