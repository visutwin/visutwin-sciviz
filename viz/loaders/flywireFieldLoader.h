//
// FlyWire connectome → vector field loader.
//
// Reads a .vf3 binary produced by tools/flywire/synapses_to_field.py.
// The file represents a smoothed signal-flow vector field built by splatting
// FlyWire pre→post synapse displacements into a regular 3D grid.
//
// .vf3 binary layout (little-endian, total header = 52 bytes):
//     char[4]   magic          = "VF3D"
//     uint32    version        = 1 or 2
//     int32     dimX, dimY, dimZ
//     float32   domainMinX, domainMinY, domainMinZ
//     float32   domainMaxX, domainMaxY, domainMaxZ
//     float32   maxMagnitude   (pre-normalization, diagnostics only)
//     uint32    flags          (v1: reserved, always 0)
//     float32   data[dimZ][dimY][dimX][3]   row-major; x varies fastest
//   — v2 only, present iff (flags & HasDensity) —
//     float32   maxDensity     (pre-normalization, diagnostics only)
//     float32   density[dimZ][dimY][dimX]   same grid, same ordering
//
// The data layout exactly matches vis::VectorField3D::index(x, y, z) so the
// payload can be loaded with a single std::ifstream::read into the values
// vector once it's been resized.
//
// The two channels mean different things and are not interchangeable:
//
//   vector    per-voxel mean UNIT direction of synaptic communication. Its
//             magnitude is a directional-coherence measure in [0,1] — the
//             preprocessor divides the synapse count out, so a single
//             isolated synapse scores 1.0 while a dense neuropil with mixed
//             directions scores ~0.2. Magnitude is NOT synapse density and
//             can be anti-correlated with it.
//   density   per-voxel summed synapse weight, i.e. the actual occupancy
//             signal. Use this — never the vector magnitude — for anything
//             claiming to show where tissue/synapses are.
//
// v1 files carry no density channel; `FlyWireFieldResult::density` is then
// null and callers must handle its absence.
//

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

#include <spdlog/spdlog.h>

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

    /// Header flag bits (v2+).
    enum FlyWireFieldFlags : uint32_t
    {
        FlyWireHasDensity = 1u << 0,
    };

    struct FlyWireFieldResult
    {
        std::shared_ptr<VectorField3D> field;

        /// Per-voxel synapse density, on the same grid and domain as `field`.
        /// Null for v1 files and for v2 files written with --no-density.
        /// This — not the vector magnitude — is the occupancy signal.
        std::shared_ptr<Volume3D> density;

        bool        success = false;
        std::string error;
        float       rawMaxMagnitude = 0.0f;  // diagnostic from header
        float       rawMaxDensity = 0.0f;    // diagnostic, 0 when no density
    };

    /// Load a .vf3 vector field file produced by the FlyWire preprocessor.
    ///
    /// On success, returns a shared VectorField3D ready to feed any node
    /// expecting an IVectorField3D (e.g. StreamLines3DNode, FtleNode,
    /// GlyphFieldNode).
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

        auto field = std::make_shared<VectorField3D>();
        field->domain = Domain3D{
            {hdr.domainMin[0], hdr.domainMin[1], hdr.domainMin[2]},
            {hdr.domainMax[0], hdr.domainMax[1], hdr.domainMax[2]},
        };
        field->resize({hdr.dimX, hdr.dimY, hdr.dimZ});

        // VectorField3D::values is std::vector<Vec3f>, where Vec3f is laid out
        // as 3 contiguous floats. The preprocessor wrote tightly-packed
        // float32[dimZ][dimY][dimX][3] in the same x→y→z order, so we can
        // bulk-read directly into the storage.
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

        // ── Optional density channel (v2) ───────────────────────────────
        // A missing or truncated density block is not fatal: the vector
        // field is fully loaded and usable, the caller just loses the
        // envelope overlay. Report it loudly rather than failing the load.
        std::shared_ptr<Volume3D> density;
        float rawMaxDensity = 0.0f;
        if (hdr.version >= 2u && (hdr.flags & FlyWireHasDensity) != 0u) {
            float maxDensity = 0.0f;
            file.read(reinterpret_cast<char*>(&maxDensity), sizeof(float));
            if (file.gcount() != static_cast<std::streamsize>(sizeof(float))) {
                spdlog::warn("[FlyWire] Density channel advertised but the "
                             "block is missing — continuing without it");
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
