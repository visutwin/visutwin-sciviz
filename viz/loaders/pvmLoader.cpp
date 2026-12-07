// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "pvmLoader.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>

#include <spdlog/spdlog.h>

#include "dataPaths.h"
#include "ddsDecompressor.h"
#include "../io/ioCommon.h"

namespace vis
{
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

            void skipLine()
            {
                while (pos < size && static_cast<char>(data[pos]) != '\n') ++pos;
                if (pos < size) ++pos;  // skip the newline
            }

            [[nodiscard]] const uint8_t* current() const
            {
                return (pos < size) ? data + pos : nullptr;
            }
        };

        // The largest volume read: 2^31 voxels (8 GiB of float), as viz/io's readers.
        constexpr size_t kMaxVoxels = size_t{1} << 31;

        /// The whole token as a number; false for anything else (std::stoi would throw).
        [[nodiscard]] inline bool parseNumber(const std::string& token, int& out)
        {
            const char* const end = token.data() + token.size();
            const auto [stop, ec] = std::from_chars(token.data(), end, out);
            return ec == std::errc{} && stop == end;
        }

        [[nodiscard]] inline bool parseNumber(const std::string& token, float& out)
        {
            char* stop = nullptr;
            out = std::strtof(token.c_str(), &stop);
            return !token.empty() && stop == token.c_str() + token.size() && std::isfinite(out);
        }

        [[nodiscard]] inline std::vector<uint8_t> readEntireFile(const std::string& path)
        {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file.is_open()) return {};

            const std::streamoff end = file.tellg();
            if (end <= 0) return {};   // -1: not a seekable file
            const auto fileSize = static_cast<size_t>(end);

            file.seekg(0, std::ios::beg);
            std::vector<uint8_t> buffer(fileSize);
            if (!file.read(reinterpret_cast<char*>(buffer.data()),
                           static_cast<std::streamsize>(fileSize))) {
                return {};
            }
            return buffer;
        }

        /// Parse the PVM header and voxel data from a raw byte buffer.
        ///
        /// Matches the reference readPVMvolume format:
        ///   PVM1:  "PVM\n"  [#comment\n]* "{w} {h} {d}\n" "{comp}\n" [voxels]
        ///   PVM2:  "PVM2\n" "{w} {h} {d}\n" "{sx} {sy} {sz}\n" "{comp}\n" [voxels]
        ///   PVM3:  "PVM3\n" "{w} {h} {d}\n" "{sx} {sy} {sz}\n" "{comp}\n" [voxels] [desc\0 court\0 param\0 comment\0]
        ///
        /// PVM2/3 put scale BEFORE components; PVM3 metadata strings follow the voxel data.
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

            std::string tok;
            auto fail = [&](const std::string& why) {
                result.error = why;
                spdlog::error("[PVM] {}", result.error);
                return result;
            };
            if (!cur.readToken(tok) || !parseNumber(tok, result.header.width)) return fail("Missing or unreadable width");
            if (!cur.readToken(tok) || !parseNumber(tok, result.header.height)) return fail("Missing or unreadable height");
            if (!cur.readToken(tok) || !parseNumber(tok, result.header.depth)) return fail("Missing or unreadable depth");

            // PVM2/PVM3: read scale line "{scaleX} {scaleY} {scaleZ}\n" BEFORE components
            if (result.header.headerVersion >= 2) {
                for (float* scale : {&result.header.scaleX, &result.header.scaleY, &result.header.scaleZ}) {
                    if (cur.readToken(tok) && !parseNumber(tok, *scale)) return fail("Unreadable scale: '" + tok + "'");
                }
            }

            if (!cur.readToken(tok) || !parseNumber(tok, result.header.components)) return fail("Missing or unreadable components");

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

            const auto voxels = io::product(w, h, d, kMaxVoxels);
            if (!voxels) {
                result.error = "Too many voxels: " + std::to_string(w) + "x" +
                               std::to_string(h) + "x" + std::to_string(d);
                spdlog::error("[PVM] {}", result.error);
                return result;
            }
            const size_t voxelCount = *voxels;

            const uint8_t* voxelPtr = cur.current();
            const size_t available = cur.remaining();

            if (!voxelPtr || available == 0) {
                result.error = "No voxel data after header";
                spdlog::error("[PVM] {}", result.error);
                return result;
            }

            // Checked before allocating; the division also keeps voxelCount * comp from overflowing.
            if (available / static_cast<size_t>(comp) < voxelCount) {
                result.error = "Voxel data truncated: " + std::to_string(available) + " bytes for " +
                               std::to_string(voxelCount) + " voxels of " + std::to_string(comp) + " byte(s)";
                spdlog::error("[PVM] {}", result.error);
                return result;
            }
            const size_t dataBytes = voxelCount * static_cast<size_t>(comp);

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

            const size_t safeBytes = std::min(available, dataBytes);

            if (comp == 1) {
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

            vol->touch();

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

    PvmLoadResult loadPvm(const std::string& path)
    {
        PvmLoadResult result;

        auto fileData = detail_pvm::readEntireFile(path);
        if (fileData.empty()) {
            result.error = "Cannot open or read file: " + path;
            spdlog::error("[PVM] {}", result.error);
            return result;
        }

        spdlog::info("[PVM] Reading {} ({} bytes)", path, fileData.size());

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

            return detail_pvm::parsePvmBuffer(
                decompressed.data(), decompressed.size(), /*wasCompressed=*/true);
        }

        return detail_pvm::parsePvmBuffer(
            fileData.data(), fileData.size(), /*wasCompressed=*/false);
    }

    std::string findPvmFile(const std::string& filename)
    {
        const std::string found = findDataFile("volumes", filename);
        if (found.empty()) {
            spdlog::warn("[PVM] {} not found; set VISUTWIN_DATA_PATH to a directory holding it (or its volumes/)", filename);
        } else {
            spdlog::info("[PVM] Found: {}", found);
        }
        return found;
    }
}
