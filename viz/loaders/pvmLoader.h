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

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#include "../volume.h"
#include "../types/vectorTypes.h"
#include "ddsDecompressor.h"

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

    namespace detail_pvm
    {
        /// Byte-swap a uint16 from big-endian to host (little-endian on x86/ARM).
        inline uint16_t swapU16(uint16_t val)
        {
            return static_cast<uint16_t>((val >> 8) | (val << 8));
        }

        /// Simple cursor-based reader over a byte buffer for PVM header parsing.
        struct BufferCursor
        {
            const uint8_t* data = nullptr;
            size_t size = 0;
            size_t pos = 0;

            [[nodiscard]] bool atEnd() const { return pos >= size; }
            [[nodiscard]] size_t remaining() const { return pos < size ? size - pos : 0; }

            /// Skip whitespace characters.
            void skipWhitespace()
            {
                while (pos < size) {
                    const char c = static_cast<char>(data[pos]);
                    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') break;
                    ++pos;
                }
            }

            /// Read the next whitespace-delimited token.
            [[nodiscard]] bool readToken(std::string& out)
            {
                out.clear();
                skipWhitespace();
                if (pos >= size) return false;

                while (pos < size) {
                    const char c = static_cast<char>(data[pos]);
                    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                        ++pos;  // consume the delimiter
                        break;
                    }
                    out += c;
                    ++pos;
                }
                return !out.empty();
            }

            /// Skip to after the next newline.
            void skipLine()
            {
                while (pos < size && static_cast<char>(data[pos]) != '\n') ++pos;
                if (pos < size) ++pos;  // skip the newline
            }

            /// Get a pointer to the current position (for raw voxel data access).
            [[nodiscard]] const uint8_t* current() const
            {
                return (pos < size) ? data + pos : nullptr;
            }
        };

        /// Read the entire file into a byte vector.
        [[nodiscard]] inline std::vector<uint8_t> readEntireFile(const std::string& path)
        {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file.is_open()) return {};

            const auto fileSize = static_cast<size_t>(file.tellg());
            if (fileSize == 0) return {};

            file.seekg(0, std::ios::beg);
            std::vector<uint8_t> buffer(fileSize);
            file.read(reinterpret_cast<char*>(buffer.data()),
                      static_cast<std::streamsize>(fileSize));
            return buffer;
        }

        /// Parse the PVM header and voxel data from a raw byte buffer.
        ///
        /// Matches the reference readPVMvolume format:
        ///   PVM1:  "PVM\n"  [#comment\n]* "{w} {h} {d}\n" "{comp}\n" [voxels]
        ///   PVM2:  "PVM2\n" "{w} {h} {d}\n" "{sx} {sy} {sz}\n" "{comp}\n" [voxels]
        ///   PVM3:  "PVM3\n" "{w} {h} {d}\n" "{sx} {sy} {sz}\n" "{comp}\n" [voxels] [desc\0 court\0 param\0 comment\0]
        ///
        /// Note: PVM2/PVM3 have scale on a separate line BEFORE components.
        /// PVM3 metadata strings are appended AFTER the voxel data as null-terminated C strings.
        [[nodiscard]] inline PvmLoadResult parsePvmBuffer(
            const uint8_t* data, size_t size, bool wasCompressed)
        {
            PvmLoadResult result;
            result.header.wasCompressed = wasCompressed;

            if (size < 4) {
                result.error = "Buffer too small for PVM header";
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            BufferCursor cur;
            cur.data = data;
            cur.size = size;

            // Read magic token (first line)
            std::string magic;
            if (!cur.readToken(magic)) {
                result.error = "Failed to read PVM magic";
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            // Reject raw DDS data that wasn't decompressed
            if (magic.find("DDS") != std::string::npos) {
                result.error = "Unexpected DDS magic in buffer — decompression should have occurred";
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            if (magic == "PVM") {
                result.header.headerVersion = 1;
            } else if (magic == "PVM2") {
                result.header.headerVersion = 2;
            } else if (magic == "PVM3") {
                result.header.headerVersion = 3;
            } else {
                result.error = "Unknown PVM magic: '" + magic + "'";
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            // PVM1: skip optional '#' comment lines before dimensions
            if (result.header.headerVersion == 1) {
                cur.skipWhitespace();
                while (cur.pos < cur.size && static_cast<char>(cur.data[cur.pos]) == '#') {
                    cur.skipLine();
                }
            }

            // Read dimensions: "{width} {height} {depth}\n"
            std::string tok;
            if (!cur.readToken(tok)) { result.error = "Missing width";  spdlog::error("[PVM] {}", result.error); return result; }
            result.header.width = std::stoi(tok);
            if (!cur.readToken(tok)) { result.error = "Missing height"; spdlog::error("[PVM] {}", result.error); return result; }
            result.header.height = std::stoi(tok);
            if (!cur.readToken(tok)) { result.error = "Missing depth";  spdlog::error("[PVM] {}", result.error); return result; }
            result.header.depth = std::stoi(tok);

            // PVM2/PVM3: read scale line "{scaleX} {scaleY} {scaleZ}\n" BEFORE components
            if (result.header.headerVersion >= 2) {
                if (cur.readToken(tok)) result.header.scaleX = std::stof(tok);
                if (cur.readToken(tok)) result.header.scaleY = std::stof(tok);
                if (cur.readToken(tok)) result.header.scaleZ = std::stof(tok);
            }

            // Read components (on its own line): "{components}\n"
            if (!cur.readToken(tok)) { result.error = "Missing components"; spdlog::error("[PVM] {}", result.error); return result; }
            result.header.components = std::stoi(tok);

            // Validate dimensions
            const int w    = result.header.width;
            const int h    = result.header.height;
            const int d    = result.header.depth;
            const int comp = result.header.components;

            if (w <= 0 || h <= 0 || d <= 0) {
                result.error = "Invalid dimensions: " + std::to_string(w) + "x" +
                               std::to_string(h) + "x" + std::to_string(d);
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            if (comp < 1) {
                result.error = "Invalid components: " + std::to_string(comp);
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            if (comp != 1 && comp != 2) {
                spdlog::warn("[PVM] {} components per voxel — only first scalar channel will be used", comp);
            }

            const size_t voxelCount = static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(d);
            const size_t dataBytes  = voxelCount * static_cast<size_t>(comp);

            // Get pointer to raw voxel data (everything after the header lines)
            const uint8_t* voxelPtr = cur.current();
            const size_t available = cur.remaining();

            if (!voxelPtr || available == 0) {
                result.error = "No voxel data after header";
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            // PVM3: metadata strings are appended AFTER the voxel data as
            // null-terminated C strings: description\0 courtesy\0 parameter\0 comment\0
            if (result.header.headerVersion >= 3 && available > dataBytes) {
                const uint8_t* metaStart = voxelPtr + dataBytes;
                const size_t metaAvail = available - dataBytes;

                auto readNullStr = [](const uint8_t* ptr, size_t avail, size_t& offset) -> std::string {
                    if (offset >= avail) return {};
                    const char* start = reinterpret_cast<const char*>(ptr + offset);
                    const size_t maxLen = avail - offset;
                    const size_t len = strnlen(start, maxLen);
                    offset += len + 1;  // skip past the null terminator
                    return std::string(start, len);
                };

                size_t metaOff = 0;
                result.header.description = readNullStr(metaStart, metaAvail, metaOff);
                result.header.courtesy    = readNullStr(metaStart, metaAvail, metaOff);
                result.header.parameter   = readNullStr(metaStart, metaAvail, metaOff);
                result.header.comment     = readNullStr(metaStart, metaAvail, metaOff);
            }

            spdlog::info("[PVM] {}{}x{}x{} volume, {} component(s), version PVM{}, scale=({:.3f},{:.3f},{:.3f})",
                wasCompressed ? "DDS-decompressed " : "",
                w, h, d, comp, result.header.headerVersion,
                result.header.scaleX, result.header.scaleY, result.header.scaleZ);

            if (!result.header.description.empty()) {
                spdlog::info("[PVM] Description: {}", result.header.description);
            }

            if (available < dataBytes) {
                spdlog::warn("[PVM] Expected {} voxel bytes but only {} available — padding with zeros",
                    dataBytes, available);
            }

            // Create Volume3D
            auto vol = std::make_shared<Volume3D>();
            vol->dims = {w, h, d};
            vol->spacing = {result.header.scaleX, result.header.scaleY, result.header.scaleZ};

            // Set domain: centered at origin, extents = dims * spacing
            const float extX = static_cast<float>(w) * result.header.scaleX;
            const float extY = static_cast<float>(h) * result.header.scaleY;
            const float extZ = static_cast<float>(d) * result.header.scaleZ;
            vol->domain = {{-extX * 0.5f, -extY * 0.5f, -extZ * 0.5f},
                           { extX * 0.5f,  extY * 0.5f,  extZ * 0.5f}};

            vol->data.resize(voxelCount);

            // Convert voxels to normalized float [0, 1]
            const size_t safeBytes = std::min(available, dataBytes);

            if (comp == 1) {
                // uint8 -> float
                for (size_t i = 0; i < voxelCount; ++i) {
                    const float v = (i < safeBytes)
                        ? static_cast<float>(voxelPtr[i]) / 255.0f
                        : 0.0f;
                    vol->data[i] = v;
                }
            } else if (comp == 2) {
                // uint16 big-endian -> float
                const size_t safeVoxels = safeBytes / 2;
                for (size_t i = 0; i < voxelCount; ++i) {
                    if (i < safeVoxels) {
                        const size_t byteIdx = i * 2;
                        const uint16_t raw = static_cast<uint16_t>(
                            (static_cast<uint16_t>(voxelPtr[byteIdx]) << 8) |
                             static_cast<uint16_t>(voxelPtr[byteIdx + 1]));
                        vol->data[i] = static_cast<float>(raw) / 65535.0f;
                    } else {
                        vol->data[i] = 0.0f;
                    }
                }
            } else {
                // Multi-component: take first byte as uint8
                for (size_t i = 0; i < voxelCount; ++i) {
                    const size_t byteIdx = i * static_cast<size_t>(comp);
                    const float v = (byteIdx < safeBytes)
                        ? static_cast<float>(voxelPtr[byteIdx]) / 255.0f
                        : 0.0f;
                    vol->data[i] = v;
                }
            }

            ++vol->version;

            // Compute value range
            float minVal = 1.0f, maxVal = 0.0f;
            for (const float v : vol->data) {
                minVal = std::min(minVal, v);
                maxVal = std::max(maxVal, v);
            }
            spdlog::info("[PVM] Loaded: value range [{:.4f}, {:.4f}]", minVal, maxVal);

            result.volume = std::move(vol);
            result.success = true;
            return result;
        }

    } // namespace detail_pvm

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
    [[nodiscard]] inline PvmLoadResult loadPvm(const std::string& path)
    {
        PvmLoadResult result;

        // Step 1: Read the entire file into memory
        auto fileData = detail_pvm::readEntireFile(path);
        if (fileData.empty()) {
            result.error = "Cannot open or read file: " + path;
            spdlog::error("[PVM] {}", result.error);
            return result;
        }

        spdlog::info("[PVM] Reading {} ({} bytes)", path, fileData.size());

        // Step 2: Check if DDS-compressed and decompress if needed
        const int ddsVersion = dds::identifyVersion(fileData.data(), fileData.size());

        if (ddsVersion > 0) {
            spdlog::info("[PVM] Detected DDS v3{} compression — decompressing...",
                ddsVersion == 1 ? 'd' : 'e');

            auto decompressed = dds::decompressFile(fileData.data(), fileData.size());
            if (decompressed.empty()) {
                result.error = "DDS decompression failed for: " + path;
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            // Parse the decompressed PVM data
            return detail_pvm::parsePvmBuffer(
                decompressed.data(), decompressed.size(), /*wasCompressed=*/true);
        }

        // Step 3: Not compressed — parse directly
        return detail_pvm::parsePvmBuffer(
            fileData.data(), fileData.size(), /*wasCompressed=*/false);
    }

    /// Search common Inviwo data directories for PVM files.
    /// Returns the full path if found, empty string otherwise.
    [[nodiscard]] inline std::string findPvmFile(const std::string& filename)
    {
        // Common Inviwo PVM data locations
        static const std::string searchPaths[] = {
            "/Users/arnis/sources/visualization/inviwo/data/volumes/",
            "/Users/arnis/sources/visualization/inviwo/modules/base/data/volumes/",
            "/opt/inviwo/data/volumes/",
            "./data/volumes/",
            "../data/volumes/",
        };

        for (const auto& dir : searchPaths) {
            const std::string fullPath = dir + filename;
            std::ifstream test(fullPath);
            if (test.good()) {
                spdlog::info("[PVM] Found: {}", fullPath);
                return fullPath;
            }
        }

        spdlog::warn("[PVM] File not found in any search path: {}", filename);
        return {};
    }

} // namespace vis
