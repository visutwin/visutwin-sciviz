//
// PVM volume file loader.
//
// Reads Inviwo/V^3 PVM volume files into a Volume3D.
// Supports PVM, PVM2, and PVM3 header variants:
//   PVM  — width, height, depth, components
//   PVM2 — adds scalex, scaley, scalez
//   PVM3 — adds description, courtesy, parameter, comment strings
//
// DDS-compressed PVM files (magic "DDS v3d" or "DDS v3e") are transparently
// decompressed before parsing. Both v3d and v3e formats are supported.
//
// Voxel data is stored as raw bytes after the ASCII header.
// Supports uint8 (1-component) and uint16 (big-endian, byte-swapped to host).
// Multi-component volumes (2+) use only the first component.
//
// Values are normalized to [0, 1]:
//   uint8  -> value / 255.0
//   uint16 -> value / 65535.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../volume.h"
#include "../types/vectorTypes.h"

namespace vis
{
    /// Metadata extracted from a PVM file header.
    struct PvmHeader
    {
        int width = 0;
        int height = 0;
        int depth = 0;
        int components = 1;          ///< bytes per voxel (1=uint8, 2=uint16, 3=RGB, 4=RGBA)
        float scaleX = 1.0f;         ///< PVM2/3: voxel spacing X
        float scaleY = 1.0f;         ///< PVM2/3: voxel spacing Y
        float scaleZ = 1.0f;         ///< PVM2/3: voxel spacing Z
        std::string description;     ///< PVM3: description string
        std::string courtesy;        ///< PVM3: courtesy string
        std::string parameter;       ///< PVM3: parameter string
        std::string comment;         ///< PVM3: comment string
        int headerVersion = 1;       ///< 1, 2, or 3
        bool wasCompressed = false;  ///< true if the file was DDS-compressed
    };

    /// Result of loading a PVM file.
    struct PvmLoadResult
    {
        std::shared_ptr<Volume3D> volume;
        PvmHeader header;
        bool success = false;
        std::string error;
    };

    /// Load a PVM volume file into a Volume3D.
    ///
    /// Transparently handles DDS-compressed PVM files ("DDS v3d" / "DDS v3e")
    /// by decompressing them before parsing. Also supports uncompressed PVM,
    /// PVM2, and PVM3 files.
    ///
    /// The PVM file format (from Stefan Roettger's V^3 library and used by Inviwo):
    ///   PVM1:  "PVM\n"  [#comment\n]* "{w} {h} {d}\n" "{comp}\n" [voxels]
    ///   PVM2:  "PVM2\n" "{w} {h} {d}\n" "{sx} {sy} {sz}\n" "{comp}\n" [voxels]
    ///   PVM3:  "PVM3\n" "{w} {h} {d}\n" "{sx} {sy} {sz}\n" "{comp}\n"
    ///          [voxels: w*h*d*comp bytes] [desc\0] [courtesy\0] [param\0] [comment\0]
    ///
    /// Voxel layout: X varies fastest, then Y, then Z (same as Volume3D).
    ///
    /// Returns a PvmLoadResult with the loaded volume and header metadata.
    [[nodiscard]] PvmLoadResult loadPvm(const std::string& path);

    /// The PVM file `filename` in the data search paths (dataPaths.h: VISUTWIN_DATA_PATH and
    /// its "volumes" subfolders, then data/volumes); empty when it is in none.
    [[nodiscard]] std::string findPvmFile(const std::string& filename);
}
