// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Loader for .vf3 FlyWire signal-flow vector fields (tools/flywire/synapses_to_field.py).
//
// Layout (little-endian): 52-byte FlyWireFieldHeader, then float32 vectors [z][y][x][3] (x fastest,
// matching VectorField3D::index); v2 with HasDensity appends float32 maxDensity + density[z][y][x].
//
// The vector magnitude is directional coherence in [0, 1], NOT synapse density (it can be
// anti-correlated); use `density` for occupancy. v1 files have no density.
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include <spdlog/spdlog.h>

#include "../io/ioCommon.h"
#include "../types/vectorField3d.h"
#include "../types/vectorTypes.h"
#include "../volume.h"

namespace vis
{
    struct FlyWireFieldHeader
    {
        char     magic[4];
        uint32_t version;
        int32_t  dimX;
        int32_t  dimY;
        int32_t  dimZ;
        float    domainMin[3];
        float    domainMax[3];
        float    maxMagnitude;
        uint32_t flags;
    };
    static_assert(sizeof(FlyWireFieldHeader) == 52,
        "FlyWireFieldHeader must be 52 bytes — matches preprocessor output");

    enum FlyWireFieldFlags : uint32_t
    {
        FlyWireHasDensity = 1u << 0,
    };

    struct FlyWireFieldResult
    {
        std::shared_ptr<VectorField3D> field;

        /// Synapse density on the same grid as `field`; null for v1 or --no-density files.
        std::shared_ptr<Volume3D> density;

        bool        success = false;
        std::string error;
        float       rawMaxMagnitude = 0.0f;
        float       rawMaxDensity = 0.0f;    // 0 when no density
    };

    /// Loads a .vf3 file into a VectorField3D usable by any IVectorField3D consumer.
    [[nodiscard]] inline FlyWireFieldResult loadFlyWireField(const std::string& path)
    {
        FlyWireFieldResult result;

        std::ifstream file(path, std::ios::binary);
        if (!file.is_open()) {
            result.error = "Cannot open file: " + path;
            spdlog::warn("[FlyWire] {}", result.error);
            return result;
        }

        FlyWireFieldHeader hdr{};
        file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!file) {
            result.error = "Failed to read header (file truncated?)";
            spdlog::warn("[FlyWire] {}", result.error);
            return result;
        }

        if (std::memcmp(hdr.magic, "VF3D", 4) != 0) {
            result.error = "Bad magic — expected 'VF3D'";
            spdlog::warn("[FlyWire] {} in {}", result.error, path);
            return result;
        }
        if (hdr.version != 1u && hdr.version != 2u) {
            result.error = "Unsupported .vf3 version: " + std::to_string(hdr.version);
            spdlog::warn("[FlyWire] {}", result.error);
            return result;
        }
        if (hdr.dimX <= 0 || hdr.dimY <= 0 || hdr.dimZ <= 0) {
            result.error = "Invalid dims";
            spdlog::warn("[FlyWire] {}", result.error);
            return result;
        }

        // Checked before allocating: the header's dims against the bytes the file has.
        std::error_code sizeError;
        const auto fileSize = std::filesystem::file_size(path, sizeError);
        const auto cells = io::product(hdr.dimX, hdr.dimY, hdr.dimZ, size_t{1} << 31);
        if (sizeError || !cells || fileSize < sizeof(hdr) || (fileSize - sizeof(hdr)) / sizeof(Vec3f) < *cells) {
            result.error = "Payload truncated — the file is too short for " + std::to_string(hdr.dimX) + "x" +
                std::to_string(hdr.dimY) + "x" + std::to_string(hdr.dimZ) + " vectors";
            spdlog::warn("[FlyWire] {}", result.error);
            return result;
        }
        const size_t vectorBytes = *cells * sizeof(Vec3f);

        auto field = std::make_shared<VectorField3D>();
        field->domain = Domain3D{
            {hdr.domainMin[0], hdr.domainMin[1], hdr.domainMin[2]},
            {hdr.domainMax[0], hdr.domainMax[1], hdr.domainMax[2]},
        };
        field->resize({hdr.dimX, hdr.dimY, hdr.dimZ});

        // Vec3f is 3 packed floats in the file's x->y->z order, so the payload is read in bulk.
        const std::streamsize payloadBytes =
            static_cast<std::streamsize>(field->values.size()) *
            static_cast<std::streamsize>(sizeof(Vec3f));
        static_assert(sizeof(Vec3f) == 3 * sizeof(float),
            "Vec3f must be 3 packed floats for direct .vf3 ingestion");

        file.read(reinterpret_cast<char*>(field->values.data()), payloadBytes);
        if (file.gcount() != payloadBytes) {
            result.error = "Payload truncated — got " +
                std::to_string(file.gcount()) + " of " +
                std::to_string(payloadBytes) + " bytes";
            spdlog::warn("[FlyWire] {}", result.error);
            return result;
        }
        ++field->version;

        // Optional density (v2). A missing or truncated block only warns: the vector field is still usable.
        std::shared_ptr<Volume3D> density;
        float rawMaxDensity = 0.0f;
        if (hdr.version >= 2u && (hdr.flags & FlyWireHasDensity) != 0u) {
            float maxDensity = 0.0f;
            file.read(reinterpret_cast<char*>(&maxDensity), sizeof(float));
            if (file.gcount() != static_cast<std::streamsize>(sizeof(float))) {
                spdlog::warn("[FlyWire] Density channel advertised but the "
                             "block is missing — continuing without it");
            } else if (const size_t densityAt = sizeof(hdr) + vectorBytes + sizeof(float);
                       fileSize < densityAt || (fileSize - densityAt) / sizeof(float) < *cells) {
                // Before allocating, as above.
                spdlog::warn("[FlyWire] Density channel truncated — continuing without it");
            } else {
                auto vol = std::make_shared<Volume3D>();
                vol->resize({hdr.dimX, hdr.dimY, hdr.dimZ});
                vol->domain = field->domain;
                vol->spacing = {
                    field->domain.extentX() / static_cast<float>(std::max(1, hdr.dimX - 1)),
                    field->domain.extentY() / static_cast<float>(std::max(1, hdr.dimY - 1)),
                    field->domain.extentZ() / static_cast<float>(std::max(1, hdr.dimZ - 1)),
                };

                const std::streamsize densityBytes =
                    static_cast<std::streamsize>(vol->data.size()) *
                    static_cast<std::streamsize>(sizeof(float));
                file.read(reinterpret_cast<char*>(vol->data.data()), densityBytes);
                if (file.gcount() != densityBytes) {
                    spdlog::warn("[FlyWire] Density channel truncated — got {} "
                                 "of {} bytes; continuing without it",
                        static_cast<long long>(file.gcount()),
                        static_cast<long long>(densityBytes));
                } else {
                    density = std::move(vol);
                    rawMaxDensity = maxDensity;
                    spdlog::info("[FlyWire] Density channel loaded "
                                 "(raw max {:.4g} synapse-weight per voxel)",
                        maxDensity);
                }
            }
        } else if (hdr.version < 2u) {
            spdlog::info("[FlyWire] v1 file — no density channel. Regenerate "
                         "with synapses_to_field.py for the density envelope.");
        }

        spdlog::info("[FlyWire] Loaded {}×{}×{} vector field, "
                     "domain ({:.3f},{:.3f},{:.3f}) → ({:.3f},{:.3f},{:.3f}), "
                     "raw max ‖V‖ = {:.4g}",
            hdr.dimX, hdr.dimY, hdr.dimZ,
            hdr.domainMin[0], hdr.domainMin[1], hdr.domainMin[2],
            hdr.domainMax[0], hdr.domainMax[1], hdr.domainMax[2],
            hdr.maxMagnitude);

        result.field = std::move(field);
        result.density = std::move(density);
        result.success = true;
        result.rawMaxMagnitude = hdr.maxMagnitude;
        result.rawMaxDensity = rawMaxDensity;
        return result;
    }
} // namespace vis
