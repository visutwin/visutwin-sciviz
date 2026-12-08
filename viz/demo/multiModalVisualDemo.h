// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Hurricane Isabel multi-modal demo: five modes (streamtubes + plume, tangle, nucleon,
// metaballs, temporal Isabel cloud). Uses PVM/raw Isabel data when found, else procedural volumes.
// Keys: 1-5 mode, C transfer function, T TAA, N normals, F/R camera; mode 5: SPACE play,
// LEFT/RIGHT step, [/] speed, L loop, I interpolation, S/G stats, +/- isovalue.

#pragma once

namespace vis
{
    int runMultiModalVisualDemo();
}
