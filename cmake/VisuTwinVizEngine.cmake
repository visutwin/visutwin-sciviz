# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# Where visutwin-engine comes from. VISUTWIN_VIZ_ENGINE chooses:
#
#   AUTO       (default) an installed engine when find_package finds one, else fetched
#   INSTALLED  an installed engine, or the configure fails
#   FETCH      fetched and built inside this build tree (FetchContent), installed engine or not
#   OFF        no engine: only the engine-free targets (visutwin::viz-insitu, visutwin::viz-core)
#
# An installed engine is the fast path: built once, linked by every consumer.
#
#   cmake -S ../visutwin-engine -B ../visutwin-engine/build-install \
#         -DVISUTWIN_ENGINE_SHARED=ON -DCMAKE_INSTALL_PREFIX=<engine-prefix>
#   cmake --build ../visutwin-engine/build-install --target install
#   cmake -S . -B build -DCMAKE_PREFIX_PATH="<engine-prefix>;<engine-vcpkg-tree>"
#
# The fetched engine is the one-step path for a fresh clone. Its dependencies then have to come
# from this project's vcpkg manifest: configure with -DVCPKG_MANIFEST_FEATURES=engine (the
# `standalone` preset does), or the engine's find_package calls fail.
#
# Sets VISUTWIN_VIZ_HAS_ENGINE, and VISUTWIN_VIZ_ENGINE_FETCHED when the engine is part of this
# build. VISUTWIN_ENGINE_SHARED, VISUTWIN_ENGINE_BACKEND_METAL and VISUTWIN_ENGINE_BACKEND_VULKAN
# say how the engine was built, whichever way it came.

set(VISUTWIN_VIZ_ENGINE "AUTO" CACHE STRING "Where visutwin-engine comes from: AUTO, INSTALLED, FETCH or OFF")
set_property(CACHE VISUTWIN_VIZ_ENGINE PROPERTY STRINGS AUTO INSTALLED FETCH OFF)
set(VISUTWIN_VIZ_ENGINE_GIT_REPOSITORY "https://github.com/visutwin/visutwin-engine.git"
    CACHE STRING "The engine repository FetchContent clones")
# The engine revision this tree was last built and tested against.
set(VISUTWIN_VIZ_ENGINE_GIT_TAG "260510559e55997f3b31cbee46a31078a3f20e32"
    CACHE STRING "The engine revision FetchContent checks out")

set(VISUTWIN_VIZ_HAS_ENGINE OFF)
set(VISUTWIN_VIZ_ENGINE_FETCHED OFF)

if(NOT VISUTWIN_VIZ_ENGINE MATCHES "^(AUTO|INSTALLED|FETCH|OFF)$")
    message(FATAL_ERROR "VISUTWIN_VIZ_ENGINE is '${VISUTWIN_VIZ_ENGINE}': expected AUTO, INSTALLED, FETCH or OFF")
endif()

if(VISUTWIN_VIZ_ENGINE STREQUAL "OFF")
    message(STATUS "visutwin-engine: off (the engine-free targets only)")
    return()
endif()

# The engine's own dependencies come from the vcpkg tree it was built with. A sibling engine
# checkout's is added here when it is there, so a preset (which cannot name this machine's
# triplet) needs no more than the install prefix.
if(VCPKG_TARGET_TRIPLET AND NOT VISUTWIN_VIZ_ENGINE STREQUAL "FETCH")
    foreach(_engineBuild build build-install)
        set(_engineVcpkg "${CMAKE_CURRENT_SOURCE_DIR}/../visutwin-engine/${_engineBuild}/vcpkg_installed/${VCPKG_TARGET_TRIPLET}")
        if(EXISTS "${_engineVcpkg}")
            get_filename_component(_engineVcpkg "${_engineVcpkg}" ABSOLUTE)
            list(APPEND CMAKE_PREFIX_PATH "${_engineVcpkg}")
            break()
        endif()
    endforeach()
endif()

if(VISUTWIN_VIZ_ENGINE STREQUAL "INSTALLED")
    find_package(VisuTwinEngine CONFIG REQUIRED)
elseif(VISUTWIN_VIZ_ENGINE STREQUAL "AUTO")
    find_package(VisuTwinEngine CONFIG QUIET)
endif()

if(VisuTwinEngine_FOUND)
    set(VISUTWIN_VIZ_HAS_ENGINE ON)
    message(STATUS "visutwin-engine: installed, ${VisuTwinEngine_DIR} (shared=${VISUTWIN_ENGINE_SHARED})")
    return()
endif()

if(VISUTWIN_VIZ_ENGINE STREQUAL "AUTO" AND VisuTwinEngine_CONSIDERED_CONFIGS)
    # Found, and then rejected: usually one of the engine's own dependencies is missing from
    # CMAKE_PREFIX_PATH. Fetching a second engine would hide that.
    message(FATAL_ERROR
        "visutwin-engine was found (${VisuTwinEngine_CONSIDERED_CONFIGS}) but could not be used: "
        "${VisuTwinEngine_NOT_FOUND_MESSAGE}\n"
        "Add the vcpkg tree the engine was built with to CMAKE_PREFIX_PATH, or configure with "
        "-DVISUTWIN_VIZ_ENGINE=FETCH to build the engine here.")
endif()

# ── Fetched ─────────────────────────────────────────────────────────────
if(NOT "engine" IN_LIST VCPKG_MANIFEST_FEATURES AND DEFINED VCPKG_TARGET_TRIPLET)
    message(WARNING
        "visutwin-engine is being fetched, but the vcpkg manifest feature 'engine' is not on, so "
        "its dependencies may be missing. Configure with -DVCPKG_MANIFEST_FEATURES=engine "
        "(or use the 'standalone' preset).")
endif()

include(FetchContent)
message(STATUS "visutwin-engine: fetching ${VISUTWIN_VIZ_ENGINE_GIT_REPOSITORY} at ${VISUTWIN_VIZ_ENGINE_GIT_TAG}")
FetchContent_Declare(visutwin-engine
    GIT_REPOSITORY "${VISUTWIN_VIZ_ENGINE_GIT_REPOSITORY}"
    GIT_TAG        "${VISUTWIN_VIZ_ENGINE_GIT_TAG}")

# The engine as a part of this build: the library and its C API, not its examples or tests. A
# shared engine by default, which the C API (capi/) needs.
set(VISUTWIN_BUILD_EXAMPLES OFF)
if(NOT DEFINED VISUTWIN_ENGINE_SHARED)
    set(VISUTWIN_ENGINE_SHARED ON)
endif()
if(DEFINED BUILD_TESTING)
    set(_visutwinVizBuildTesting "${BUILD_TESTING}")
endif()
set(BUILD_TESTING OFF)
FetchContent_MakeAvailable(visutwin-engine)
if(DEFINED _visutwinVizBuildTesting)
    set(BUILD_TESTING "${_visutwinVizBuildTesting}")
    unset(_visutwinVizBuildTesting)
else()
    unset(BUILD_TESTING)
endif()

# What VisuTwinEngineConfig.cmake reports of an installed engine.
set(VISUTWIN_ENGINE_BACKEND_METAL "${VISUTWIN_BACKEND_METAL}")
set(VISUTWIN_ENGINE_BACKEND_VULKAN "${VISUTWIN_BACKEND_VULKAN}")
set(VISUTWIN_VIZ_HAS_ENGINE ON)
set(VISUTWIN_VIZ_ENGINE_FETCHED ON)
if(NOT VISUTWIN_ENGINE_ASSETS_DIR)
    set(VISUTWIN_ENGINE_ASSETS_DIR "${visutwin-engine_SOURCE_DIR}/assets"
        CACHE PATH "visutwin-engine's assets directory")
endif()
