// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Scalar volumes to and from NRRD (read any type; written float32 raw little-endian, NaN = missing),
// raw arrays with a caller-given layout, and Inviwo .dat headers (read only, one channel; samples
// mapped from DataRange to ValueRange). gzip-encoded NRRD is inflated here (no zlib needed); bzip2 is refused.
//
#pragma once

#include <string>

#include "ioCommon.h"
#include "../volume.h"

namespace vis::io
{
    /// How a raw file is laid out: samples x fastest, then y, then z.
    struct RawVolumeLayout
    {
        Vec3i dims{0, 0, 0};
        SampleType type = SampleType::Float32;
        bool bigEndian = false;
        size_t headerBytes = 0;   ///< Bytes before the first sample.
        Domain3D domain{{0, 0, 0}, {1, 1, 1}};
    };


    [[nodiscard]] Result<Volume3D> readRawVolume(const std::string& path, const RawVolumeLayout& layout);


    /// A volume described by an Inviwo `.dat` header beside its raw samples.
    [[nodiscard]] Result<Volume3D> readInviwoDat(const std::string& path);


    [[nodiscard]] Result<Volume3D> readNrrd(const std::string& path);

    /// Writes float32, raw, little-endian, attached; missing samples as NaN.
    bool writeNrrd(const std::string& path, const Volume3D& v, std::string* error = nullptr);
}
