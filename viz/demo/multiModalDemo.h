//
// Multi-Modal Scientific Visualization Demo
//
// Demonstrates the full visutwin-engine visualization pipeline using
// procedural data sources (zero external data dependencies):
//
//   Mode 1 — Tornado Streamtubes + Gaussian Thermal Plume (Volume)
//   Mode 2 — Tangle Isosurface (Marching Cubes)
//   Mode 3 — Nucleon Electron Density (Volume) + Sensor Glyphs
//   Mode 4 — In-Situ Replay (time-varying tornado via CoProcessingStore)
//
// The scenes follow the patterns of Inviwo's bundled workspaces (https://inviwo.org); nothing of
// Inviwo is linked or included, and all data here is procedural.
//
// Controls:
//   1-4       switch visualization mode
//   LMB/RMB   orbit   Shift/MMB   pan   Wheel/Pinch   zoom
//   F  focus   R  reset camera
//   SPACE      toggle animation (time-varying fields)
//   +/-        adjust isovalue (mode 2)
//   T          toggle TAA
//   N          toggle normal debug
//   ESC        quit
//

#pragma once

#include <memory>
#include <string>

namespace vis
{
    /// Return codes for the demo.
    int runMultiModalDemo();
}
