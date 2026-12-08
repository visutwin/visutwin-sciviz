// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Loader for Inviwo/V^3 PVM volume files (PVM, PVM2, PVM3, DDS-compressed v3d/v3e).
// uint8 and big-endian uint16 voxels are normalized to [0, 1]; only the first component is kept.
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
    struct PvmHeader
    {
        int width = 0;
        int height = 0;
        int depth = 0;
        int components = 1;          ///< Bytes per voxel (1=uint8, 2=uint16, 3=RGB, 4=RGBA).
        float scaleX = 1.0f;         ///< Voxel spacing (PVM2/3).
        float scaleY = 1.0f;
        float scaleZ = 1.0f;
        std::string description;     ///< PVM3 only, like the strings below.
        std::string courtesy;
        std::string parameter;
        std::string comment;
        int headerVersion = 1;       ///< 1, 2, or 3
        bool wasCompressed = false;  ///< DDS-compressed on disk.
    };

    struct PvmLoadResult
    {
        std::shared_ptr<Volume3D> volume;
        PvmHeader header;
        bool success = false;
        std::string error;
    };

    /// Voxel layout is X fastest, then Y, then Z (same as Volume3D).
    [[nodiscard]] PvmLoadResult loadPvm(const std::string& path);

    /// The PVM file `filename` in the data search paths (dataPaths.h: VISUTWIN_DATA_PATH and
    /// its "volumes" subfolders, then data/volumes); empty when it is in none.
    [[nodiscard]] std::string findPvmFile(const std::string& filename);
}
