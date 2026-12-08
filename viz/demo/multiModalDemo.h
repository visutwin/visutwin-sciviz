// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Multi-modal demo on procedural data: 1 tornado tubes + plume volume, 2 tangle isosurface,
// 3 nucleon volume + sensor glyphs, 4 in-situ replay. Scenes modelled on Inviwo's workspaces.
// Keys: 1-4 mode, F focus, R reset, SPACE animate, +/- isovalue, T TAA, N normals, ESC quit.

#pragma once

#include <memory>
#include <string>

namespace vis
{
    /// Returns the process exit code.
    int runMultiModalDemo();
}
