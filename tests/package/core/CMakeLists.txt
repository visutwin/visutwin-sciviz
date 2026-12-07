# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# A consumer of an INSTALLED visutwin-viz that has no engine: what a simulation coupling to viz
# through the in-situ API configures. Not part of the build; CI configures it against the install.
#
#   cmake -S tests/package/core -B build-consumer -DCMAKE_PREFIX_PATH=<viz prefix>
cmake_minimum_required(VERSION 3.28)
project(visutwin-viz-package-core CXX)

find_package(VisuTwinViz CONFIG REQUIRED COMPONENTS insitu core)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE visutwin::viz-insitu visutwin::viz-core)
