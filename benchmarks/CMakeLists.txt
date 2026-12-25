# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# Benchmarks (VISUTWIN_VIZ_BUILD_BENCHMARKS): see README.md here.

# In-situ coupling: the simulation's overhead and the steering delay. No engine, not even viz-core.
add_executable(visutwin-insitu-benchmark insituBenchmark.cpp)
target_link_libraries(visutwin-insitu-benchmark PRIVATE visutwin::viz-insitu)
target_compile_definitions(visutwin-insitu-benchmark PRIVATE VISUTWIN_BENCHMARK_BUILD_TYPE="$<CONFIG>")
set_target_properties(visutwin-insitu-benchmark PROPERTIES FOLDER "benchmarks")

# The display scenario's receiver draws, and asks Metal when its frames reached the screen.
if(APPLE AND VISUTWIN_VIZ_HAS_ENGINE AND VISUTWIN_ENGINE_BACKEND_METAL)
    add_executable(visutwin-insitu-benchmark-viewer insituDisplayViewer.cpp presentTimes.h presentTimes.mm
        "${VISUTWIN_VIZ_ROOT_DIR}/viz/examples/metalCppImplementation.cpp")
    set_source_files_properties(presentTimes.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(visutwin-insitu-benchmark-viewer PRIVATE visutwin::viz visutwin::viz-insitu
        "-framework Metal" "-framework QuartzCore" "-framework Foundation")
    set_target_properties(visutwin-insitu-benchmark-viewer PROPERTIES FOLDER "benchmarks")
endif()

# That it runs, over both transports and in two processes; its numbers mean nothing here.
if(BUILD_TESTING)
    add_test(NAME insitu-benchmark-smoke COMMAND visutwin-insitu-benchmark
        --quick --out "${CMAKE_CURRENT_BINARY_DIR}/smoke")
    set_tests_properties(insitu-benchmark-smoke PROPERTIES LABELS insitu TIMEOUT 120)
    add_test(NAME insitu-benchmark-flow-smoke COMMAND visutwin-insitu-benchmark
        --quick --solver flow --out "${CMAKE_CURRENT_BINARY_DIR}/flow-smoke")
    set_tests_properties(insitu-benchmark-flow-smoke PROPERTIES LABELS insitu TIMEOUT 120)
endif()
