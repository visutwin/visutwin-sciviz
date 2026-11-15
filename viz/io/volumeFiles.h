// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Scalar volumes (Volume3D) to and from files:
//
//   NRRD   (teem's nearly raw raster data, .nrrd / .nhdr): read 3D volumes of any integer or
//          float sample type, raw or text encoded, either byte order, attached or in a detached
//          data file, with spacings or axis-aligned space directions and a space origin. Written
//          as float32, raw, little-endian, attached. Missing samples are written as NaN, and
//          non-finite samples read back as missing. The header's `content` and `sample units`
//          are the volume's quantity and unit, both ways.
//   raw    a bare array whose layout the caller describes (dims, sample type, byte order, a
//          header to skip): the commonest way scientific volumes are shared.
//
//   .dat   Inviwo's volume header (a text file of `Key: value` lines naming a raw file beside
//          it): one scalar channel of any integer or float type, either byte order. The stored
//          numbers are mapped from the header's DataRange onto its ValueRange, so the volume
//          holds real values; ValueName and ValueUnit are its quantity and unit, AxisNames and
//          AxisUnits (or Axis1Name ... Axis3Unit) its axes' names and units. The box is the
//          basis vectors' (axis-aligned ones only), centred on the origin unless Offset is given.
//          Read only; sequences, compression and several channels are refused.
//
// gzip-encoded NRRD needs zlib and is refused with a message saying so.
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

    // ── raw ─────────────────────────────────────────────────────────────

    [[nodiscard]] Result<Volume3D> readRawVolume(const std::string& path, const RawVolumeLayout& layout);

    // ── Inviwo .dat ─────────────────────────────────────────────────────

    /// A volume described by an Inviwo `.dat` header beside its raw samples.
    [[nodiscard]] Result<Volume3D> readInviwoDat(const std::string& path);

    // ── NRRD ────────────────────────────────────────────────────────────

    [[nodiscard]] Result<Volume3D> readNrrd(const std::string& path);

    /// Writes float32, raw, little-endian, attached; missing samples as NaN.
    bool writeNrrd(const std::string& path, const Volume3D& v, std::string* error = nullptr);
}
