# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers

# The viz C API: a shared library exporting only the vtv_* functions of
# capi/include/visutwin/viz.h, over the engine's C library (visutwin::engine-c).
#
# Both must run over the same SHARED engine: that is what makes the types this library
# registers (isosurface) visible to the engine's schema, describe and component calls, which read the
# engine's one property table. Over a static engine each library would carry its own copy of
# the engine and its own table, so the library is not built then.
if(NOT TARGET visutwin::engine-c OR NOT VISUTWIN_ENGINE_SHARED)
    message(STATUS "visutwin-viz-c: skipped (needs visutwin-engine built with VISUTWIN_ENGINE_SHARED "
                   "and its C API installed)")
    return()
endif()

add_library(visutwin-viz-c SHARED src/vizCapi.cpp)
add_library(visutwin::viz-c ALIAS visutwin-viz-c)
set_target_properties(visutwin-viz-c PROPERTIES
    OUTPUT_NAME visutwin_viz_c
    EXPORT_NAME viz-c
    VERSION 0.1
    SOVERSION 0
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
target_include_directories(visutwin-viz-c PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_definitions(visutwin-viz-c PRIVATE VTV_BUILDING_LIBRARY)
target_link_libraries(visutwin-viz-c
    PUBLIC visutwin::engine-c
    PRIVATE visutwin-viz)
# Without it the vtv_netcdf_* functions are there and return VT_ERROR_UNSUPPORTED. The option, as
# viz/ defines the target after this.
if(VISUTWIN_VIZ_NETCDF)
    target_link_libraries(visutwin-viz-c PRIVATE visutwin-viz-netcdf)
    target_compile_definitions(visutwin-viz-c PRIVATE VTV_HAS_NETCDF)
endif()

# The viz library is linked in whole and compiled with default visibility, so the linker is
# told to export the vtv_* symbols and nothing else.
if(APPLE)
    target_link_options(visutwin-viz-c PRIVATE
        "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/exports.txt")
    # Found beside the engine's libraries once installed into the same prefix.
    set_target_properties(visutwin-viz-c PROPERTIES INSTALL_RPATH "@loader_path")
elseif(UNIX)
    target_link_options(visutwin-viz-c PRIVATE
        "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
    set_target_properties(visutwin-viz-c PROPERTIES INSTALL_RPATH "$ORIGIN")
endif()
set_property(TARGET visutwin-viz-c APPEND PROPERTY LINK_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/exports.txt ${CMAKE_CURRENT_SOURCE_DIR}/exports.map)

set(VISUTWIN_VIZ_HAS_C_API ON PARENT_SCOPE)
install(TARGETS visutwin-viz-c EXPORT VisuTwinVizTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/visutwin/viz.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/visutwin)
