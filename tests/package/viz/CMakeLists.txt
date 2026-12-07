# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 Arnis Lektauers
#
# A consumer of an INSTALLED visutwin-viz with its engine side: what an application built on
# viz's components configures. Not part of the build; CI configures it against the install.
#
#   cmake -S tests/package/viz -B build-consumer \
#         -DCMAKE_PREFIX_PATH="<viz prefix>;<engine prefix>;<the engine's vcpkg tree>"
cmake_minimum_required(VERSION 3.28)
project(visutwin-viz-package-viz C CXX)

find_package(VisuTwinViz CONFIG REQUIRED COMPONENTS viz)

add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE visutwin::viz)
