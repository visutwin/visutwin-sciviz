//
// Hurricane Isabel Multi-Modal Visual Demo
//
// GPU-rendered interactive visualization combining:
//   Mode 1 — Tornado streamtubes with turbo colormap + thermal plume isosurface
//   Mode 2 — Tangle algebraic isosurface (dual-layer)
//   Mode 3 — Nucleon electron density isosurfaces + sensor glyphs
//   Mode 4 — Metaball + tangle combined (static multi-volume showcase)
//   Mode 5 — Temporal navigation (Isabel cloud density, 48 timesteps)
//
// Data sources (with graceful fallback):
//   - PVM volumes as Inviwo's data folder ships them (if found): Isabel-Cloud.pvm, Isabel-Precip.pvm
//   - Hurricane Isabel raw binaries (if found): CLOUDf01.bin, etc.
//   - Procedural generators (always available): plume, tangle, nucleon, metaballs
//
// Controls:
//   1-5       switch visualization mode
//   LMB/RMB   orbit   Shift/MMB   pan   Wheel/Pinch   zoom
//   F  focus   R  reset camera    ESC  quit
//   C          cycle transfer function preset
//   T          toggle TAA
//   N          toggle normal debug
//
// Mode 5 controls:
//   SPACE      play/pause       LEFT/RIGHT  step backward/forward
//   [/]        speed down/up    HOME/END    jump to start/end
//   L          toggle looping   I           cycle interpolation mode
//   S          toggle stats     G           cycle stat type
//   +/-        adjust isovalue
//

#pragma once

namespace vis
{
    int runMultiModalVisualDemo();
}
