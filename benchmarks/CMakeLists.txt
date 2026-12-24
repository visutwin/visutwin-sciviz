# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# Benchmarks (VISUTWIN_VIZ_BUILD_BENCHMARKS): see README.md here.

# In-situ coupling: the simulation's overhead and the steering delay. No engine, not even viz-core.
add_executable(visutwin-insitu-benchmark insituBenchmark.cpp)
target_link_libraries(visutwin-insitu-benchmark PRIVATE visutwin::viz-insitu)
target_compile_definitions(visutwin-insitu-benchmark PRIVATE VISUTWIN_BENCHMARK_BUILD_TYPE="$<CONFIG>")
set_target_properties(visutwin-insitu-benchmark PROPERTIES FOLDER "benchmarks")

# That it runs, over both transports and in two processes; its numbers mean nothing here.
if(BUILD_TESTING)
    add_test(NAME insitu-benchmark-smoke COMMAND visutwin-insitu-benchmark
        --quick --out "${CMAKE_CURRENT_BINARY_DIR}/smoke")
    set_tests_properties(insitu-benchmark-smoke PROPERTIES LABELS insitu TIMEOUT 120)
endif()
