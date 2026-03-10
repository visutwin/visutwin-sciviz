//
// DDS (Differential Data Stream) volume decompressor.
//
// Decompresses PVM volume files that use DDS compression
// (magic headers "DDS v3d\n" or "DDS v3e\n").
//
// The DDS format is a differential encoding scheme by Stefan Roettger
// used in the V^3 (Versatile Volume Viewer) / PVM tool chain. It stores
// voxel data as run-length-coded differential bit-streams with optional
// byte interleaving for improved compression.
//
// Two versions exist:
//   DDS v3d (version 1) — no block-level interleaving
//   DDS v3e (version 2) — block-level interleaving (block size = 1<<24)
//
// After decompression the output is identical to an uncompressed PVM file
// (ASCII header + raw voxel bytes), which the existing PVM parser handles.
//
// Reference: Stefan Roettger, licensed under GPL 2+
//   https://code.google.com/p/vvv/
//   https://github.com/dc2/volrenderer/blob/master/Formats/DDSLoader.cpp
//

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

namespace vis
{
    namespace dds
    {
        // ── Constants ────────────────────────────────────────────────────

        inline constexpr uint32_t BLOCKSIZE  = 1u << 20;    // 1 MB allocation granularity
        inline constexpr uint32_t INTERLEAVE = 1u << 24;    // v3e block-interleave size
        inline constexpr uint32_t RL_BITS    = 7;           // run-length field width

        inline constexpr char ID_V3D[] = "DDS v3d\n";       // version 1 magic (8 bytes)
        inline constexpr char ID_V3E[] = "DDS v3e\n";       // version 2 magic (8 bytes)

        // ── Bit reader ───────────────────────────────────────────────────

        /// Stateful big-endian bit stream reader over a byte buffer.
        struct BitReader
        {
            const uint8_t* data = nullptr;
            uint32_t dataSize   = 0;     // padded size in bytes (multiple of 4)
            uint32_t pos        = 0;     // byte read position
            uint32_t buffer     = 0;     // current 32-bit window
            uint32_t bitsLeft   = 0;     // valid bits remaining in buffer

            void init(const uint8_t* src, uint32_t srcSize)
            {
                data     = src;
                dataSize = ((srcSize + 3u) / 4u) * 4u;  // round up to 4-byte boundary
                pos      = 0;
                buffer   = 0;
                bitsLeft = 0;
            }

            /// Read `bits` bits from the stream (1..32). Returns the value.
            [[nodiscard]] uint32_t read(uint32_t bits)
            {
                uint32_t value;

                if (bits < bitsLeft) {
                    bitsLeft -= bits;
                    value = safeShiftR(buffer, bitsLeft);
                } else {
                    value = safeShiftL(buffer, bits - bitsLeft);

                    // Refill from data
                    if (pos >= dataSize) {
                        buffer = 0;
                    } else {
                        buffer = loadBE32(pos);
                        pos += 4;
                    }

                    bitsLeft += 32 - bits;
                    value |= safeShiftR(buffer, bitsLeft);
                }

                // Mask off consumed bits from buffer
                buffer &= safeShiftL(1u, bitsLeft) - 1u;
                return value;
            }

        private:
            /// Load a big-endian uint32 from data at byte offset `off`.
            [[nodiscard]] uint32_t loadBE32(uint32_t off) const
            {
                // Read 4 bytes; data is guaranteed padded to 4-byte alignment.
                uint32_t raw;
                std::memcpy(&raw, data + off, 4);

                // Convert from big-endian to host order.
                if constexpr (std::endian::native == std::endian::little) {
                    raw = ((raw & 0x000000FFu) << 24) |
                          ((raw & 0x0000FF00u) <<  8) |
                          ((raw & 0x00FF0000u) >>  8) |
                          ((raw & 0xFF000000u) >> 24);
                }
                return raw;
            }

            static uint32_t safeShiftL(uint32_t v, uint32_t n)
            { return n >= 32 ? 0u : v << n; }

            static uint32_t safeShiftR(uint32_t v, uint32_t n)
            { return n >= 32 ? 0u : v >> n; }
        };

        // ── Byte (de)interleaving ────────────────────────────────────────

        /// Deinterleave (or restore-interleave) a byte buffer in place.
        ///
        /// When `restore == false`: rearranges bytes so that every `skip`-th
        /// byte is grouped together (compression-friendly order).
        /// When `restore == true`: reverses the above (restores original order).
        ///
        /// `block` controls block-level chunking (0 = whole buffer at once).
        inline void deinterleave(uint8_t* data, uint32_t bytes,
                                 uint32_t skip, uint32_t block = 0,
                                 bool restore = false)
        {
            if (skip <= 1 || bytes == 0) return;

            if (block == 0) {
                // Whole-buffer interleave
                std::vector<uint8_t> tmp(bytes);

                if (!restore) {
                    uint8_t* dst = tmp.data();
                    for (uint32_t i = 0; i < skip; ++i)
                        for (uint32_t j = i; j < bytes; j += skip)
                            *dst++ = data[j];
                } else {
                    const uint8_t* src = data;
                    for (uint32_t i = 0; i < skip; ++i)
                        for (uint32_t j = i; j < bytes; j += skip)
                            tmp[j] = *src++;
                }

                std::memcpy(data, tmp.data(), bytes);
            } else {
                // Block-level interleave
                const uint32_t chunkSize = skip * block;
                const uint32_t allocSize = std::min(bytes, chunkSize);
                std::vector<uint8_t> tmp(allocSize);

                const uint32_t fullBlocks = bytes / chunkSize;

                if (!restore) {
                    for (uint32_t k = 0; k < fullBlocks; ++k) {
                        uint8_t* dst = tmp.data();
                        for (uint32_t i = 0; i < skip; ++i)
                            for (uint32_t j = i; j < chunkSize; j += skip)
                                *dst++ = data[k * chunkSize + j];
                        std::memcpy(data + k * chunkSize, tmp.data(), chunkSize);
                    }
                    // Remainder
                    const uint32_t rem = bytes - fullBlocks * chunkSize;
                    if (rem > 0) {
                        uint8_t* dst = tmp.data();
                        for (uint32_t i = 0; i < skip; ++i)
                            for (uint32_t j = i; j < rem; j += skip)
                                *dst++ = data[fullBlocks * chunkSize + j];
                        std::memcpy(data + fullBlocks * chunkSize, tmp.data(), rem);
                    }
                } else {
                    for (uint32_t k = 0; k < fullBlocks; ++k) {
                        const uint8_t* src = data + k * chunkSize;
                        for (uint32_t i = 0; i < skip; ++i)
                            for (uint32_t j = i; j < chunkSize; j += skip)
                                tmp[j] = *src++;
                        std::memcpy(data + k * chunkSize, tmp.data(), chunkSize);
                    }
                    const uint32_t rem = bytes - fullBlocks * chunkSize;
                    if (rem > 0) {
                        const uint8_t* src = data + fullBlocks * chunkSize;
                        for (uint32_t i = 0; i < skip; ++i)
                            for (uint32_t j = i; j < rem; j += skip)
                                tmp[j] = *src++;
                        std::memcpy(data + fullBlocks * chunkSize, tmp.data(), rem);
                    }
                }
            }
        }

        /// Restore interleaved byte order (inverse of deinterleave).
        inline void interleave(uint8_t* data, uint32_t bytes,
                               uint32_t skip, uint32_t block = 0)
        {
            deinterleave(data, bytes, skip, block, /*restore=*/true);
        }

        // ── Core DDS decode ──────────────────────────────────────────────

        /// Decode a DDS-compressed chunk into raw bytes.
        ///
        /// @param chunk       Compressed data (after magic header)
        /// @param chunkSize   Size of compressed data in bytes
        /// @param block       Interleave block size (0 for v3d, INTERLEAVE for v3e)
        /// @return            Decompressed byte buffer, or empty on failure
        [[nodiscard]] inline std::vector<uint8_t> decode(
            const uint8_t* chunk, uint32_t chunkSize, uint32_t block = 0)
        {
            // Pad the input to 4-byte alignment for the bit reader.
            const uint32_t paddedSize = ((chunkSize + 3u) / 4u) * 4u;
            std::vector<uint8_t> padded(paddedSize, 0);
            std::memcpy(padded.data(), chunk, chunkSize);

            BitReader reader;
            reader.init(padded.data(), chunkSize);

            const uint32_t skip  = reader.read(2) + 1;   // interleave stride (1..4)
            const uint32_t strip = reader.read(16) + 1;   // predictor strip width

            std::vector<uint8_t> output;
            output.reserve(BLOCKSIZE);

            int act = 0;

            for (;;) {
                const uint32_t runLen = reader.read(RL_BITS);
                if (runLen == 0) break;  // end-of-stream marker

                // Read bit-width for this run's deltas.
                // Encoding: stored value v → actual bits = (v >= 1) ? v+1 : v
                const uint32_t rawBits = reader.read(3);
                const uint32_t bits = (rawBits >= 1) ? rawBits + 1 : rawBits;

                const uint32_t cnt = static_cast<uint32_t>(output.size());

                for (uint32_t i = 0; i < runLen; ++i) {
                    const uint32_t idx = cnt + i;

                    if (strip == 1 || idx <= strip) {
                        // Simple differential: delta around zero
                        act += static_cast<int>(reader.read(bits)) -
                               static_cast<int>(1u << bits) / 2;
                    } else {
                        // Lorenzo predictor: use strip-distance neighbours
                        const int prev1 = static_cast<int>(output[idx - strip]);
                        const int prev2 = static_cast<int>(output[idx - strip - 1]);
                        act += prev1 - prev2 +
                               static_cast<int>(reader.read(bits)) -
                               static_cast<int>(1u << bits) / 2;
                    }

                    // Wrap to [0, 255]
                    while (act < 0)   act += 256;
                    while (act > 255) act -= 256;

                    output.push_back(static_cast<uint8_t>(act));
                }
            }

            // Restore original byte order
            if (!output.empty()) {
                interleave(output.data(), static_cast<uint32_t>(output.size()),
                           skip, block);
            }

            return output;
        }

        // ── File-level DDS decompression ─────────────────────────────────

        /// Identify the DDS version from raw file bytes.
        /// Returns 1 for v3d, 2 for v3e, 0 if not a DDS file.
        [[nodiscard]] inline int identifyVersion(const uint8_t* data, size_t size)
        {
            if (size >= 8 && std::memcmp(data, ID_V3D, 8) == 0) return 1;
            if (size >= 8 && std::memcmp(data, ID_V3E, 8) == 0) return 2;
            return 0;
        }

        /// Decompress a complete DDS-compressed file buffer.
        ///
        /// @param fileData  Entire file contents (including magic header)
        /// @param fileSize  Size in bytes
        /// @return          Decompressed data (the PVM payload), or empty on error
        [[nodiscard]] inline std::vector<uint8_t> decompressFile(
            const uint8_t* fileData, size_t fileSize)
        {
            const int version = identifyVersion(fileData, fileSize);
            if (version == 0) {
                spdlog::warn("[DDS] Not a DDS-compressed file");
                return {};
            }

            // Skip the 8-byte magic header
            const uint8_t* payload = fileData + 8;
            const uint32_t payloadSize = static_cast<uint32_t>(fileSize - 8);

            const uint32_t block = (version == 1) ? 0u : INTERLEAVE;

            spdlog::info("[DDS] Decompressing {} format ({} bytes compressed)",
                version == 1 ? "v3d" : "v3e", payloadSize);

            auto result = decode(payload, payloadSize, block);

            if (result.empty()) {
                spdlog::error("[DDS] Decompression failed — produced no output");
            } else {
                spdlog::info("[DDS] Decompressed to {} bytes", result.size());
            }

            return result;
        }

    } // namespace dds
} // namespace vis
