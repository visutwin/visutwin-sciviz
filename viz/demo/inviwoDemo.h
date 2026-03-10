//
// Multi-Modal Scientific Visualization Demo
//
// Demonstrates the full visutwin-canvas visualization pipeline using
// procedural data sources (zero external data dependencies):
//
//   Mode 1 — Tornado Streamtubes + Gaussian Thermal Plume (Volume)
//   Mode 2 — Tangle Isosurface (Marching Cubes)
//   Mode 3 — Nucleon Electron Density (Volume) + Sensor Glyphs
//   Mode 4 — In-Situ Replay (time-varying tornado via CoProcessingStore)
//
// Inspired by Inviwo's bundled datasets and visualization workspace patterns.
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
    int runInviwoDemo();
}
