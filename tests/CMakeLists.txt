# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers

# visutwin_viz_add_unit_test(<target> <test name> <source> [ENGINE] [LABELS <label>...])
#
# One test executable, registered as one ctest test. Most cover viz's CPU side (types,
# algorithms, generators, the in-situ wire format), which needs nothing but the standard
# library: headers, and the small compiled core (visutwin-viz-core); no engine, no GPU, no window. ENGINE links the viz library and
# the engine, for a test of viz's components on an engine (the engine's null graphics device, so
# still no GPU or window).
# The parallel algorithms (viz/algorithms/parallel.h) use std::thread.
find_package(Threads REQUIRED)

function(visutwin_viz_add_unit_test target testName source)
    cmake_parse_arguments(PARSE_ARGV 3 ARG "ENGINE" "" "LABELS")
    add_executable(${target} ${source})
    target_compile_features(${target} PRIVATE cxx_std_23)
    target_include_directories(${target} PRIVATE
        ${VISUTWIN_VIZ_ROOT_DIR}            # "viz/..." includes
        ${CMAKE_CURRENT_SOURCE_DIR})        # "support/check.h"
    # viz's compiled, engine-free part (the mesh filters, the file readers); the rest of the
    # CPU side is headers.
    target_link_libraries(${target} PRIVATE Threads::Threads)
    if(ARG_ENGINE)
        target_link_libraries(${target} PRIVATE visutwin-viz)   # which brings the core
    else()
        target_link_libraries(${target} PRIVATE visutwin-viz-core)
    endif()
    add_test(NAME ${testName} COMMAND ${target})
    if(ARG_LABELS)
        set_tests_properties(${testName} PROPERTIES LABELS "${ARG_LABELS}")
    endif()
    if(ARG_ENGINE)
        visutwin_viz_engine_shaders(${testName})
    endif()
endfunction()

# A fetched engine finds its shaders by its own __FILE__, which ccache makes relative when
# CCACHE_BASEDIR is set, as in CI.
function(visutwin_viz_engine_shaders testName)
    if(VISUTWIN_VIZ_ENGINE_FETCHED)
        set_tests_properties(${testName} PROPERTIES ENVIRONMENT "VISUTWIN_ENGINE_SHADERS=${visutwin-engine_SOURCE_DIR}")
    endif()
endfunction()

visutwin_viz_add_unit_test(visutwin-viz-contour-tests contour contourTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-unstructured-grid-tests unstructured-grid unstructuredGridTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-structured-grid-tests structured-grid structuredGridTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-version-tests volume-version volumeVersionTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-isosurface-facing-tests isosurface-facing isosurfaceFacingTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-shared-helpers-tests shared-helpers sharedHelpersTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-parallel-tests parallel parallelTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-data-model-tests data-model dataModelTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-unstructured-contour-tests unstructured-contour unstructuredContourTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-mesh-filters-tests mesh-filters meshFiltersTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-unstructured-filters-tests unstructured-filters unstructuredFiltersTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-flow-features-tests flow-features flowFeaturesTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-integral-line-tests integral-lines integralLineTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-hyperstreamlines-tests hyperstreamlines hyperstreamlinesTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-axis-ticks-tests axis-ticks axisTicksTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-selection-tests selection selectionTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-lic3d-tests lic3d lic3dTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-shader-composer-tests volume-shader-composer
    volumeShaderComposerTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-occupancy-tests volume-occupancy volumeOccupancyTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-encoding-tests volume-encoding volumeEncodingTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-bricks-tests volume-bricks volumeBricksTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-detail-tests volume-detail volumeDetailTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-light-grid-tests volume-light-grid volumeLightGridTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-slice-shader-tests slice-shader sliceShaderTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-probe-tests probe probeTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-data-set-tests data-set dataSetTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-volume-opacity-tests volume-opacity volumeOpacityTests.cpp)

# The symmetric 3x3 eigensolver against Eigen, as an oracle. Eigen is a test-only dependency,
# not in viz's manifest: the test is built when CMake finds it (Homebrew's eigen, a vcpkg
# eigen3, or -DEigen3_DIR=...), and left out otherwise.
find_package(Eigen3 CONFIG QUIET)
if(TARGET Eigen3::Eigen)
    visutwin_viz_add_unit_test(visutwin-viz-eigen-cross-check-tests eigen-cross-check eigenCrossCheckTests.cpp
        LABELS oracle)
    target_link_libraries(visutwin-viz-eigen-cross-check-tests PRIVATE Eigen3::Eigen)
    message(STATUS "Eigen ${Eigen3_VERSION}: the eigensolver cross-check is built")
else()
    message(STATUS "Eigen not found: the eigensolver cross-check (eigen-cross-check) is left out")
endif()
visutwin_viz_add_unit_test(visutwin-viz-file-formats-tests file-formats fileFormatsTests.cpp)
if(TARGET visutwin-viz-netcdf)
    # netcdf-c itself writes the test files.
    find_package(netCDF CONFIG REQUIRED)
    visutwin_viz_add_unit_test(visutwin-viz-netcdf-files-tests netcdf-files netcdfFilesTests.cpp)
    target_link_libraries(visutwin-viz-netcdf-files-tests PRIVATE visutwin-viz-netcdf netCDF::netcdf)
    add_test(NAME netcdf-exit COMMAND visutwin-viz-netcdf-files-tests exit)
endif()
visutwin_viz_add_unit_test(visutwin-viz-snapshot-serialization-tests snapshot-serialization
    snapshotSerializationTests.cpp LABELS insitu)
# The transports and their JSON-RPC control channel (loopback TCP, POSIX shared memory).
visutwin_viz_add_unit_test(visutwin-viz-insitu-transport-tests insitu-transport
    insituTransportTests.cpp LABELS insitu)
target_link_libraries(visutwin-viz-insitu-transport-tests PRIVATE visutwin::viz-insitu)
# Regressions: numerics, core types, hostile input, in-situ/temporal concurrency.
visutwin_viz_add_unit_test(visutwin-viz-numerical-regression-tests numerical-regression
    numericalRegressionTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-core-types-regression-tests core-types-regression
    coreTypesRegressionTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-untrusted-input-tests untrusted-input untrustedInputTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-temporal-tests temporal temporalTests.cpp)
visutwin_viz_add_unit_test(visutwin-viz-time-series-tests time-series timeSeriesTests.cpp LABELS insitu)
target_link_libraries(visutwin-viz-time-series-tests PRIVATE visutwin::viz-insitu)
visutwin_viz_add_unit_test(visutwin-viz-insitu-concurrency-tests insitu-concurrency
    insituConcurrencyTests.cpp LABELS insitu)
target_link_libraries(visutwin-viz-insitu-concurrency-tests PRIVATE visutwin::viz-insitu)
# The in-situ benchmark's flow solver. Optimized in every build: it takes minutes otherwise.
visutwin_viz_add_unit_test(visutwin-viz-lattice-boltzmann-tests lattice-boltzmann latticeBoltzmannTests.cpp LABELS insitu)
target_compile_options(visutwin-viz-lattice-boltzmann-tests PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3>)
# viz's components on an engine (its null graphics device): when there is one.
if(TARGET visutwin-viz)
    visutwin_viz_add_unit_test(visutwin-viz-isosurface-component-tests isosurface-component
        isosurfaceComponentTests.cpp ENGINE LABELS engine)
    visutwin_viz_add_unit_test(visutwin-viz-streamlines-component-tests streamlines-component
        streamlinesComponentTests.cpp ENGINE LABELS engine)
    visutwin_viz_add_unit_test(visutwin-viz-hyperstreamlines-component-tests hyperstreamlines-component
        hyperstreamlinesComponentTests.cpp ENGINE LABELS engine)
    visutwin_viz_add_unit_test(visutwin-viz-field-components-tests field-components
        fieldComponentsTests.cpp ENGINE LABELS engine)
    visutwin_viz_add_unit_test(visutwin-viz-origin-tests origin originTests.cpp ENGINE LABELS engine)
endif()

# The C API, from C99 on the null backend, with the engine's C API beside it.
if(TARGET visutwin-viz-c)
    add_executable(visutwin-viz-capi-tests vizCapiTests.c)
    set_target_properties(visutwin-viz-capi-tests PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_link_libraries(visutwin-viz-capi-tests PRIVATE visutwin-viz-c $<$<PLATFORM_ID:Linux>:m>)
    add_test(NAME viz-capi COMMAND visutwin-viz-capi-tests)
    set_tests_properties(viz-capi PROPERTIES LABELS engine)
    visutwin_viz_engine_shaders(viz-capi)

    # NetCDF through the C API, or its refusal where the library has none.
    add_executable(visutwin-viz-capi-netcdf-tests netcdfCapiTests.c)
    set_target_properties(visutwin-viz-capi-netcdf-tests PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_link_libraries(visutwin-viz-capi-netcdf-tests PRIVATE visutwin-viz-c $<$<PLATFORM_ID:Linux>:m>)
    if(TARGET visutwin-viz-netcdf)
        target_link_libraries(visutwin-viz-capi-netcdf-tests PRIVATE netCDF::netcdf)
        target_compile_definitions(visutwin-viz-capi-netcdf-tests PRIVATE VTV_TEST_NETCDF)
        add_test(NAME viz-capi-netcdf-exit COMMAND visutwin-viz-capi-netcdf-tests exit)
        set_tests_properties(viz-capi-netcdf-exit PROPERTIES LABELS engine)
        visutwin_viz_engine_shaders(viz-capi-netcdf-exit)
    endif()
    add_test(NAME viz-capi-netcdf COMMAND visutwin-viz-capi-netcdf-tests)
    set_tests_properties(viz-capi-netcdf PROPERTIES LABELS engine)
    visutwin_viz_engine_shaders(viz-capi-netcdf)
endif()

# GPU marching cubes on this machine's GPU, in a hidden window (label gpu: needs a device and a
# window system; `ctest -LE gpu` leaves it out).
if(TARGET visutwin-viz)
    visutwin_viz_add_unit_test(visutwin-viz-gpu-marching-cubes-tests gpu-marching-cubes
        gpuMarchingCubesTests.cpp ENGINE LABELS gpu)
    visutwin_viz_add_unit_test(visutwin-viz-slice-depth-gpu-tests slice-depth-gpu sliceDepthGpuTests.cpp ENGINE LABELS gpu)
    # Volume rendering captured offscreen: the scene depth comes from the camera's own target.
    if(TARGET visutwin-viz-c)
        add_executable(visutwin-viz-capi-gpu-tests vizCapiGpuTests.c)
        set_target_properties(visutwin-viz-capi-gpu-tests PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
        target_link_libraries(visutwin-viz-capi-gpu-tests PRIVATE visutwin-viz-c $<$<PLATFORM_ID:Linux>:m>)
        # The colour legend's text needs a font file, which neither library installs: the engine's
        # Roboto, when a engine checkout sits beside this one. Without it the labels go untested.
        set(_vizTestFont "${VISUTWIN_VIZ_ROOT_DIR}/../visutwin-engine/assets/fonts/roboto-regular.json")
        if(EXISTS "${_vizTestFont}")
            get_filename_component(_vizTestFont "${_vizTestFont}" ABSOLUTE)
            target_compile_definitions(visutwin-viz-capi-gpu-tests PRIVATE VTV_TEST_FONT="${_vizTestFont}")
        endif()
        add_test(NAME viz-capi-gpu COMMAND visutwin-viz-capi-gpu-tests)
        set_tests_properties(viz-capi-gpu PROPERTIES LABELS gpu)
        # Volumes in smaller texels and in bricks, lit and shadowed by the scene's lights.
        add_executable(visutwin-viz-capi-volume-gpu-tests vizCapiVolumeGpuTests.c)
        set_target_properties(visutwin-viz-capi-volume-gpu-tests PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
        target_link_libraries(visutwin-viz-capi-volume-gpu-tests PRIVATE visutwin-viz-c $<$<PLATFORM_ID:Linux>:m>)
        if(TARGET visutwin-viz-netcdf)
            target_link_libraries(visutwin-viz-capi-volume-gpu-tests PRIVATE netCDF::netcdf)
            target_compile_definitions(visutwin-viz-capi-volume-gpu-tests PRIVATE VTV_TEST_NETCDF)
        endif()
        add_test(NAME viz-capi-volume-gpu COMMAND visutwin-viz-capi-volume-gpu-tests)
        set_tests_properties(viz-capi-volume-gpu PROPERTIES LABELS gpu)
        add_test(NAME viz-capi-volume-gpu-float-blend COMMAND visutwin-viz-capi-volume-gpu-tests)
        set_tests_properties(viz-capi-volume-gpu-float-blend PROPERTIES LABELS gpu ENVIRONMENT "VISUTWIN_VIZ_FLOAT_FILTER=manual")
        # Again as a device that cannot filter float textures would draw it: texels blended in the shaders.
        add_test(NAME viz-capi-gpu-float-blend COMMAND visutwin-viz-capi-gpu-tests)
        set_tests_properties(viz-capi-gpu-float-blend PROPERTIES LABELS gpu ENVIRONMENT "VISUTWIN_VIZ_FLOAT_FILTER=manual")
    endif()
endif()
