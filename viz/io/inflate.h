// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Inflate (RFC 1951) into a buffer of known size, from a zlib or a gzip stream: the stream must
// fill the buffer exactly and match its checksum. For the file readers; no zlib needed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace vis::io
{
    class Inflater
    {
    public:
        Inflater(const uint8_t* in, const size_t inSize, uint8_t* out, const size_t outSize)
            : in_(in), inSize_(inSize), out_(out), outSize_(outSize) {}

        /// A zlib stream (RFC 1950). Empty on success, else what was wrong with it.
        std::string run()
        {
            if (inSize_ < 6) return "a zlib block too short to be one";
            const unsigned cmf = in_[0], flg = in_[1];
            if ((cmf & 15u) != 8 || (cmf >> 4) > 7 || ((cmf << 8) | flg) % 31 != 0 || (flg & 32u)) return "a block is not a zlib stream";
            inPos_ = 2;
            if (std::string why = blocks("zlib block"); !why.empty()) return why;
            if (inSize_ - inPos_ < 4) return "a zlib block has no checksum";
            uint32_t a = 1, b = 0;
            for (size_t i = 0; i < outSize_;) {
                const size_t end = std::min(outSize_, i + 5552);
                for (; i < end; ++i) {
                    a += out_[i];
                    b += a;
                }
                a %= 65521;
                b %= 65521;
            }
            const uint32_t stored = uint32_t(in_[inPos_]) << 24 | uint32_t(in_[inPos_ + 1]) << 16 | uint32_t(in_[inPos_ + 2]) << 8 | in_[inPos_ + 3];
            if (stored != ((b << 16) | a)) return "a zlib block fails its checksum";
            return {};
        }

        /// A gzip member (RFC 1952), checked against its CRC-32 and length. Empty on success.
        std::string runGzip()
        {
            if (inSize_ < 18) return "a gzip stream too short to be one";
            if (in_[0] != 0x1f || in_[1] != 0x8b || in_[2] != 8 || (in_[3] & 0xe0u)) return "not a gzip stream";
            const unsigned flags = in_[3];
            inPos_ = 10;
            if (flags & 4u) {   // extra field
                if (inSize_ - inPos_ < 2) return "a gzip header ends early";
                const size_t extra = size_t(in_[inPos_]) | size_t(in_[inPos_ + 1]) << 8;
                if (inSize_ - inPos_ - 2 < extra) return "a gzip header ends early";
                inPos_ += 2 + extra;
            }
            for (const unsigned text : {8u, 16u}) {   // file name, comment: zero-terminated
                if (!(flags & text)) continue;
                while (inPos_ < inSize_ && in_[inPos_] != 0) ++inPos_;
                if (inPos_ >= inSize_) return "a gzip header ends early";
                ++inPos_;
            }
            if (flags & 2u) {   // header checksum
                if (inSize_ - inPos_ < 2) return "a gzip header ends early";
                inPos_ += 2;
            }
            if (std::string why = blocks("gzip stream"); !why.empty()) return why;
            if (inSize_ - inPos_ < 8) return "a gzip stream has no checksum";
            uint32_t crc = 0xffffffffu;
            for (size_t i = 0; i < outSize_; ++i) {
                crc ^= out_[i];
                for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
            }
            const auto word = [this](const size_t at) {
                return uint32_t(in_[at]) | uint32_t(in_[at + 1]) << 8 | uint32_t(in_[at + 2]) << 16 | uint32_t(in_[at + 3]) << 24;
            };
            if (word(inPos_) != ~crc) return "a gzip stream fails its checksum";
            if (word(inPos_ + 4) != uint32_t(outSize_)) return "a gzip stream's length is not the one it ends with";
            return {};
        }

    private:
        /// The deflate blocks from inPos_, which must fill the output exactly. Empty on success.
        std::string blocks(const char* what)
        {
            const auto fail = [what](const char* problem) { return std::string("a ") + what + " " + problem; };
            for (;;) {
                const int last = bits(1), type = bits(2);
                if (last < 0 || type < 0) return fail("ends early");
                bool ok = false;
                if (type == 0) ok = stored();
                else if (type == 1) ok = fixed();
                else if (type == 2) ok = dynamic();
                if (!ok) return fail("is corrupt");
                if (last) break;
            }
            if (outPos_ != outSize_) return fail("inflates to fewer bytes than its header says");
            return {};
        }
        struct Huffman
        {
            uint16_t count[16];
            uint16_t symbol[288];
        };

        int bits(const int need)   // -1 when the input runs out
        {
            while (bitCount_ < need) {
                if (inPos_ >= inSize_) return -1;
                bitBuffer_ |= uint32_t(in_[inPos_++]) << bitCount_;
                bitCount_ += 8;
            }
            const int v = int(bitBuffer_ & ((1u << need) - 1u));
            bitBuffer_ >>= need;
            bitCount_ -= need;
            return v;
        }

        int decode(const Huffman& h)
        {
            int code = 0, first = 0, index = 0;
            for (int len = 1; len <= 15; ++len) {
                const int bit = bits(1);
                if (bit < 0) return -1;
                code |= bit;
                const int count = h.count[len];
                if (code - count < first) return h.symbol[index + (code - first)];
                index += count;
                first += count;
                first <<= 1;
                code <<= 1;
            }
            return -1;
        }

        /// 0 for a complete code, negative for an over-subscribed one, positive for an
        /// incomplete one.
        static int construct(Huffman& h, const uint8_t* length, const int n)
        {
            for (auto& c : h.count) c = 0;
            for (int i = 0; i < n; ++i) ++h.count[length[i]];
            if (h.count[0] == n) return 0;
            int left = 1;
            for (int len = 1; len <= 15; ++len) {
                left <<= 1;
                left -= h.count[len];
                if (left < 0) return left;
            }
            uint16_t offset[16];
            offset[1] = 0;
            for (int len = 1; len < 15; ++len) offset[len + 1] = uint16_t(offset[len] + h.count[len]);
            for (int i = 0; i < n; ++i) {
                if (length[i] != 0) h.symbol[offset[length[i]]++] = uint16_t(i);
            }
            return left;
        }

        bool stored()
        {
            bitBuffer_ = 0;
            bitCount_ = 0;
            if (inSize_ - inPos_ < 4) return false;
            const size_t len = size_t(in_[inPos_]) | size_t(in_[inPos_ + 1]) << 8;
            const size_t nlen = size_t(in_[inPos_ + 2]) | size_t(in_[inPos_ + 3]) << 8;
            inPos_ += 4;
            if (len != (~nlen & 0xffffu) || inSize_ - inPos_ < len || outSize_ - outPos_ < len) return false;
            std::memcpy(out_ + outPos_, in_ + inPos_, len);
            inPos_ += len;
            outPos_ += len;
            return true;
        }

        bool codes(const Huffman& lengthCode, const Huffman& distanceCode)
        {
            static constexpr uint16_t lengthBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
            static constexpr uint8_t lengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
                3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
            static constexpr uint16_t distanceBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
                257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
            static constexpr uint8_t distanceExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
                7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
            for (;;) {
                int symbol = decode(lengthCode);
                if (symbol < 0) return false;
                if (symbol < 256) {
                    if (outPos_ >= outSize_) return false;
                    out_[outPos_++] = uint8_t(symbol);
                    continue;
                }
                if (symbol == 256) return true;
                symbol -= 257;
                if (symbol >= 29) return false;
                int extra = bits(lengthExtra[symbol]);
                if (extra < 0) return false;
                const size_t length = size_t(lengthBase[symbol]) + size_t(extra);
                const int d = decode(distanceCode);
                if (d < 0 || d >= 30) return false;
                extra = bits(distanceExtra[d]);
                if (extra < 0) return false;
                const size_t distance = size_t(distanceBase[d]) + size_t(extra);
                if (distance > outPos_ || length > outSize_ - outPos_) return false;
                for (size_t i = 0; i < length; ++i, ++outPos_) out_[outPos_] = out_[outPos_ - distance];
            }
        }

        bool fixed()
        {
            uint8_t length[288];
            int i = 0;
            for (; i < 144; ++i) length[i] = 8;
            for (; i < 256; ++i) length[i] = 9;
            for (; i < 280; ++i) length[i] = 7;
            for (; i < 288; ++i) length[i] = 8;
            Huffman lengthCode{}, distanceCode{};
            construct(lengthCode, length, 288);
            for (i = 0; i < 30; ++i) length[i] = 5;
            construct(distanceCode, length, 30);
            return codes(lengthCode, distanceCode);
        }

        bool dynamic()
        {
            static constexpr uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            const int a = bits(5), b = bits(5), c = bits(4);
            if (a < 0 || b < 0 || c < 0) return false;
            const int lengthCount = a + 257, distanceCount = b + 1, codeCount = c + 4;
            if (lengthCount > 286 || distanceCount > 30) return false;
            uint8_t length[320] = {};
            for (int i = 0; i < codeCount; ++i) {
                const int v = bits(3);
                if (v < 0) return false;
                length[order[i]] = uint8_t(v);
            }
            Huffman lengthCode{}, distanceCode{};
            if (construct(lengthCode, length, 19) != 0) return false;
            uint8_t lengths[320] = {};
            for (int index = 0; index < lengthCount + distanceCount;) {
                const int symbol = decode(lengthCode);
                if (symbol < 0) return false;
                if (symbol < 16) {
                    lengths[index++] = uint8_t(symbol);
                    continue;
                }
                int value = 0, repeat = 0;
                if (symbol == 16) {
                    if (index == 0) return false;
                    value = lengths[index - 1];
                    repeat = bits(2);
                    if (repeat < 0) return false;
                    repeat += 3;
                } else {
                    repeat = bits(symbol == 17 ? 3 : 7);
                    if (repeat < 0) return false;
                    repeat += symbol == 17 ? 3 : 11;
                }
                if (index + repeat > lengthCount + distanceCount) return false;
                while (repeat-- > 0) lengths[index++] = uint8_t(value);
            }
            if (lengths[256] == 0) return false;   // no end-of-block code
            // An incomplete code is allowed only when it has a single symbol.
            int state = construct(lengthCode, lengths, lengthCount);
            if (state < 0 || (state > 0 && lengthCount != lengthCode.count[0] + lengthCode.count[1])) return false;
            state = construct(distanceCode, lengths + lengthCount, distanceCount);
            if (state < 0 || (state > 0 && distanceCount != distanceCode.count[0] + distanceCode.count[1])) return false;
            return codes(lengthCode, distanceCode);
        }

        const uint8_t* in_;
        size_t inSize_, inPos_ = 0;
        uint8_t* out_;
        size_t outSize_, outPos_ = 0;
        uint32_t bitBuffer_ = 0;
        int bitCount_ = 0;
    };
}
