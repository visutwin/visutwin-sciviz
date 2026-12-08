// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// DDS volume decompressor for PVM files ("DDS v3d" / "DDS v3e"): run-length coded differential
// bit streams with byte interleaving; the output is a plain PVM file.
// Format by Stefan Roettger (V^3 / PVM tools); see github.com/dc2/volrenderer Formats/DDSLoader.cpp.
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
        inline constexpr uint32_t BLOCKSIZE  = 1u << 20;    // 1 MB allocation granularity
        inline constexpr uint32_t INTERLEAVE = 1u << 24;    // v3e block-interleave size
        inline constexpr uint32_t RL_BITS    = 7;           // run-length field width
        inline constexpr size_t   MAX_BYTES  = size_t{1} << 31;   // largest chunk read or volume written

        inline constexpr char ID_V3D[] = "DDS v3d\n";       // version 1 magic (8 bytes)
        inline constexpr char ID_V3E[] = "DDS v3e\n";       // version 2 magic (8 bytes)

        /// Big-endian bit stream reader.
        struct BitReader
        {
            const uint8_t* data = nullptr;
            size_t   dataSize   = 0;     // padded size in bytes (multiple of 4)
            size_t   pos        = 0;     // byte read position
            uint32_t buffer     = 0;     // current 32-bit window
            uint32_t bitsLeft   = 0;     // valid bits remaining in buffer

            void init(const uint8_t* src, size_t srcSize)
            {
                data     = src;
                dataSize = (srcSize + 3u) / 4u * 4u;    // round up to 4-byte boundary
                pos      = 0;
                buffer   = 0;
                bitsLeft = 0;
            }

            /// 1..32 bits.
            [[nodiscard]] uint32_t read(uint32_t bits)
            {
                uint32_t value;

                if (bits < bitsLeft) {
                    bitsLeft -= bits;
                    value = safeShiftR(buffer, bitsLeft);
                } else {
                    value = safeShiftL(buffer, bits - bitsLeft);

                    if (pos >= dataSize) {
                        buffer = 0;
                    } else {
                        buffer = loadBE32(pos);
                        pos += 4;
                    }

                    bitsLeft += 32 - bits;
                    value |= safeShiftR(buffer, bitsLeft);
                }

                buffer &= safeShiftL(1u, bitsLeft) - 1u;
                return value;
            }

        private:
            [[nodiscard]] uint32_t loadBE32(size_t off) const
            {
                uint32_t raw;
                std::memcpy(&raw, data + off, 4);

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

        /// In-place byte (de)interleave by stride `skip`; `restore` inverts it. `block` chunks the
        /// buffer (0 = whole buffer).
        inline void deinterleave(uint8_t* data, uint32_t bytes,
                                 uint32_t skip, uint32_t block = 0,
                                 bool restore = false)
        {
            if (skip <= 1 || bytes == 0) return;

            if (block == 0) {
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

        inline void interleave(uint8_t* data, uint32_t bytes,
                               uint32_t skip, uint32_t block = 0)
        {
            deinterleave(data, bytes, skip, block, /*restore=*/true);
        }

        /// Decodes a DDS chunk (after the magic); block is 0 for v3d, INTERLEAVE for v3e.
        /// Empty on failure, which a chunk or an output over the byte limits is.
        [[nodiscard]] inline std::vector<uint8_t> decode(
            const uint8_t* chunk, size_t chunkSize, uint32_t block = 0, size_t maxOutput = MAX_BYTES)
        {
            // Bounded so the padding below and interleave()'s 32-bit sizes cannot wrap.
            maxOutput = std::min(maxOutput, MAX_BYTES);
            if (chunkSize > MAX_BYTES) {
                spdlog::error("[DDS] A {}-byte chunk is over the {}-byte limit", chunkSize, MAX_BYTES);
                return {};
            }

            // The bit reader needs 4-byte padding.
            const size_t paddedSize = (chunkSize + 3u) / 4u * 4u;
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

                // Stored width v means v + 1 bits when v >= 1.
                const uint32_t rawBits = reader.read(3);
                const uint32_t bits = (rawBits >= 1) ? rawBits + 1 : rawBits;

                if (runLen > maxOutput - output.size()) {
                    spdlog::error("[DDS] The stream decodes to more than {} bytes", maxOutput);
                    return {};
                }

                const uint32_t cnt = static_cast<uint32_t>(output.size());

                for (uint32_t i = 0; i < runLen; ++i) {
                    const uint32_t idx = cnt + i;

                    if (strip == 1 || idx <= strip) {
                        act += static_cast<int>(reader.read(bits)) -
                               static_cast<int>(1u << bits) / 2;
                    } else {
                        // Lorenzo predictor over strip-distance neighbours
                        const int prev1 = static_cast<int>(output[idx - strip]);
                        const int prev2 = static_cast<int>(output[idx - strip - 1]);
                        act += prev1 - prev2 +
                               static_cast<int>(reader.read(bits)) -
                               static_cast<int>(1u << bits) / 2;
                    }

                    while (act < 0)   act += 256;
                    while (act > 255) act -= 256;

                    output.push_back(static_cast<uint8_t>(act));
                }
            }

            if (!output.empty()) {
                interleave(output.data(), static_cast<uint32_t>(output.size()),
                           skip, block);
            }

            return output;
        }

        /// 1 for v3d, 2 for v3e, 0 if not DDS.
        [[nodiscard]] inline int identifyVersion(const uint8_t* data, size_t size)
        {
            if (size >= 8 && std::memcmp(data, ID_V3D, 8) == 0) return 1;
            if (size >= 8 && std::memcmp(data, ID_V3E, 8) == 0) return 2;
            return 0;
        }

        /// Whole DDS file (magic included) to the PVM payload; empty on error.
        [[nodiscard]] inline std::vector<uint8_t> decompressFile(
            const uint8_t* fileData, size_t fileSize)
        {
            const int version = identifyVersion(fileData, fileSize);
            if (version == 0) {
                spdlog::warn("[DDS] Not a DDS-compressed file");
                return {};
            }

            const uint8_t* payload = fileData + 8;
            const size_t payloadSize = fileSize - 8;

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
