# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# Compile through ccache when it is installed. The presets load this through
# CMAKE_PROJECT_TOP_LEVEL_INCLUDES, so a machine without ccache builds as before. A launcher
# given on the command line wins; -DCMAKE_CXX_COMPILER_LAUNCHER= (empty) turns ccache off.

find_program(CCACHE_PROGRAM ccache)
mark_as_advanced(CCACHE_PROGRAM)
if(CCACHE_PROGRAM)
    foreach(_language C CXX OBJC OBJCXX)
        if(NOT DEFINED CMAKE_${_language}_COMPILER_LAUNCHER)
            set(CMAKE_${_language}_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
        endif()
    endforeach()
endif()
