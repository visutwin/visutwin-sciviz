// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// VTK's XML files (the serial ones ParaView and most solvers write) to viz's grid types:
//
//   .vti  ImageData          Volume3D (scalars) / VectorField3D (vectors)
//   .vtr  RectilinearGrid    RectilinearScalarField3D / RectilinearVectorField3D
//   .vts  StructuredGrid     CurvilinearScalarField3D / CurvilinearVectorField3D
//   .vtu  UnstructuredGrid   UnstructuredScalarField3D / UnstructuredVectorField3D (tetrahedra,
//                            type 10, hexahedra, 12, wedges, 13, pyramids, 14, and voxels, 11,
//                            as hexahedra)
//   .pvd  Collection         the time steps of a series: a time and a file each (readPvd)
//
// Every way the format stores an array is read: ascii, binary (base64 in the element) and
// appended (raw or base64), with 32- or 64-bit block headers, either byte order, any integer or
// float type, uncompressed or zlib-compressed (the inflater is below: viz's readers need nothing
// but the standard library). LZ4 and LZMA compression are refused, saying so.
//
// A file may hold many point arrays. readVtkXml() lists them all (VtkXmlData::arrays, with the
// cell arrays, which are listed but not read) and reads one scalar array and one vector array:
// the ones the caller names, else the ones the file marks active (PointData's Scalars / Vectors),
// else the first of each. An array's UNITS_LABEL information key is its unit, and the field data's
// TimeValue the file's time.
//
// Written: Volume3D and VectorField3D as .vti (writeVti), base64 or ascii, little-endian, with
// the quantity as the array's name and the unit as its UNITS_LABEL.
//
// Not read: several pieces in one file, the parallel formats (.pvti, .pvtu, ...), PolyData,
// multi-block files, cell data, and an ImageData whose Direction is not the identity.
//
// A file is untrusted input (see ioCommon.h): the XML's depth is bounded, every declared size is
// checked against the bytes that are there before anything is allocated, and a compressed block
// is inflated into a buffer of exactly the size the array needs, never more.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>

#include "ioCommon.h"
#include "vtkLegacy.h"

namespace vis::io
{
    /// An array a VTK XML file holds.
    struct VtkArrayInfo
    {
        std::string name;
        int components = 1;
        bool pointData = true;   ///< false: cell data, which is listed but not read
        std::string unit;        ///< its UNITS_LABEL, when it has one
    };

    /// What a VTK XML file held. `dataset` is the file's type ("ImageData", ...), and
    /// scalarName / vectorName the arrays that were read.
    struct VtkXmlData : VtkData
    {
        std::vector<VtkArrayInfo> arrays;   ///< every point and cell array, in file order
        std::string scalarUnit, vectorUnit;
        std::optional<double> time;         ///< the field data's TimeValue
    };

    /// Which point arrays to read, by name; empty: the file's active one, else its first.
    struct VtkXmlSelection
    {
        std::string scalars;   ///< a one-component array
        std::string vectors;   ///< a three-component array
    };

    /// One step of a .pvd series.
    struct PvdStep
    {
        double time = 0.0;
        std::string file;    ///< beside the .pvd when the collection gives a relative path
        std::string group, part;
    };

    struct PvdSeries
    {
        std::vector<PvdStep> steps;   ///< in file order
    };

    namespace detail_vtkxml
    {
        constexpr size_t kMaxItems = size_t{1} << 31;
        constexpr int kMaxDepth = 64;

        inline bool isSpace(const char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

        inline std::string_view strip(std::string_view s)
        {
            while (!s.empty() && isSpace(s.front())) s.remove_prefix(1);
            while (!s.empty() && isSpace(s.back())) s.remove_suffix(1);
            return s;
        }

        // ── XML ─────────────────────────────────────────────────────────
        //
        // The subset VTK writes: elements, attributes, text, comments and the declaration. Text
        // is kept as views into the file, so a large inline array is not copied.

        struct Node
        {
            std::string name;
            std::vector<std::pair<std::string, std::string>> attributes;
            std::vector<Node> children;
            std::vector<std::string_view> text;   ///< the non-blank runs of text, in order

            [[nodiscard]] const std::string* attribute(const std::string_view key) const
            {
                for (const auto& [k, v] : attributes) if (k == key) return &v;
                return nullptr;
            }
            [[nodiscard]] std::string attributeOr(const std::string_view key, std::string fallback = {}) const
            {
                const std::string* v = attribute(key);
                return v ? *v : std::move(fallback);
            }
            [[nodiscard]] const Node* child(const std::string_view childName) const
            {
                for (const auto& c : children) if (c.name == childName) return &c;
                return nullptr;
            }
        };

        inline std::string unescape(const std::string_view s)
        {
            std::string out;
            out.reserve(s.size());
            for (size_t i = 0; i < s.size(); ++i) {
                if (s[i] == '&') {
                    static constexpr std::pair<std::string_view, char> entities[] = {
                        {"&lt;", '<'}, {"&gt;", '>'}, {"&amp;", '&'}, {"&quot;", '"'}, {"&apos;", '\''}};
                    bool found = false;
                    for (const auto& [entity, c] : entities) {
                        if (s.substr(i, entity.size()) == entity) {
                            out += c;
                            i += entity.size() - 1;
                            found = true;
                            break;
                        }
                    }
                    if (found) continue;
                }
                out += s[i];
            }
            return out;
        }

        inline std::string escape(const std::string_view s)
        {
            std::string out;
            for (const char c : s) {
                switch (c) {
                case '<': out += "&lt;"; break;
                case '>': out += "&gt;"; break;
                case '&': out += "&amp;"; break;
                case '"': out += "&quot;"; break;
                default: out += c;
                }
            }
            return out;
        }

        /// Parses `s` into `top`'s children. The bytes of an <AppendedData> element are not XML
        /// (raw ones may hold any byte): they run from the '_' after its tag to the file's last
        /// </AppendedData>, and become the element's one run of text.
        inline bool parseXml(const std::string_view s, Node& top, std::string& error)
        {
            std::vector<Node*> open{&top};
            size_t pos = 0;
            auto failAt = [&](const std::string& why) {
                error = why + " at byte " + std::to_string(pos);
                return false;
            };
            while (pos < s.size()) {
                const size_t lt = s.find('<', pos);
                const std::string_view run = strip(s.substr(pos, lt == std::string_view::npos ? std::string_view::npos : lt - pos));
                if (!run.empty()) {
                    if (open.size() == 1) return failAt("text outside the root element");
                    open.back()->text.push_back(run);
                }
                if (lt == std::string_view::npos) break;
                pos = lt;
                auto skipPast = [&](const std::string_view closer) {
                    const size_t end = s.find(closer, pos);
                    if (end == std::string_view::npos) return false;
                    pos = end + closer.size();
                    return true;
                };
                if (s.substr(pos, 4) == "<!--") {
                    if (!skipPast("-->")) return failAt("an unclosed comment");
                    continue;
                }
                if (s.substr(pos, 2) == "<?") {
                    if (!skipPast("?>")) return failAt("an unclosed declaration");
                    continue;
                }
                if (s.substr(pos, 2) == "<!") {
                    if (!skipPast(">")) return failAt("an unclosed <! ... >");
                    continue;
                }
                if (s.substr(pos, 2) == "</") {
                    const size_t end = s.find('>', pos);
                    if (end == std::string_view::npos) return failAt("an unclosed end tag");
                    const std::string_view name = strip(s.substr(pos + 2, end - pos - 2));
                    if (open.size() == 1 || open.back()->name != name) return failAt("</" + std::string(name) + "> closes nothing");
                    open.pop_back();
                    pos = end + 1;
                    continue;
                }
                // A start tag.
                ++pos;
                size_t nameEnd = pos;
                while (nameEnd < s.size() && !isSpace(s[nameEnd]) && s[nameEnd] != '/' && s[nameEnd] != '>') ++nameEnd;
                if (nameEnd == pos) return failAt("a tag with no name");
                if (int(open.size()) > kMaxDepth) return failAt("elements nested too deep");
                Node node;
                node.name = std::string(s.substr(pos, nameEnd - pos));
                pos = nameEnd;
                bool selfClosed = false;
                for (;;) {
                    while (pos < s.size() && isSpace(s[pos])) ++pos;
                    if (pos >= s.size()) return failAt("the file ends inside <" + node.name);
                    if (s[pos] == '>') { ++pos; break; }
                    if (s[pos] == '/') {
                        if (pos + 1 >= s.size() || s[pos + 1] != '>') return failAt("a stray '/' in <" + node.name);
                        pos += 2;
                        selfClosed = true;
                        break;
                    }
                    size_t keyEnd = pos;
                    while (keyEnd < s.size() && !isSpace(s[keyEnd]) && s[keyEnd] != '=' && s[keyEnd] != '>' && s[keyEnd] != '/') ++keyEnd;
                    const std::string_view key = s.substr(pos, keyEnd - pos);
                    pos = keyEnd;
                    while (pos < s.size() && isSpace(s[pos])) ++pos;
                    if (key.empty() || pos >= s.size() || s[pos] != '=') return failAt("an attribute of <" + node.name + "> has no value");
                    ++pos;
                    while (pos < s.size() && isSpace(s[pos])) ++pos;
                    if (pos >= s.size() || (s[pos] != '"' && s[pos] != '\'')) return failAt("an attribute value of <" + node.name + "> is not quoted");
                    const char quote = s[pos++];
                    const size_t valueEnd = s.find(quote, pos);
                    if (valueEnd == std::string_view::npos) return failAt("an unclosed attribute value in <" + node.name);
                    node.attributes.emplace_back(std::string(key), unescape(s.substr(pos, valueEnd - pos)));
                    pos = valueEnd + 1;
                }
                const bool appended = node.name == "AppendedData" && !selfClosed;
                open.back()->children.push_back(std::move(node));
                Node* added = &open.back()->children.back();
                if (appended) {
                    while (pos < s.size() && isSpace(s[pos])) ++pos;
                    const size_t close = s.rfind("</AppendedData>");
                    if (pos >= s.size() || s[pos] != '_' || close == std::string_view::npos || close < pos + 1) {
                        return failAt("AppendedData without its '_' or its end tag");
                    }
                    added->text.push_back(s.substr(pos + 1, close - pos - 1));
                    pos = close + std::string_view("</AppendedData>").size();
                } else if (!selfClosed) {
                    open.push_back(added);
                }
            }
            if (open.size() != 1) {
                error = "<" + open.back()->name + "> is never closed";
                return false;
            }
            return true;
        }

        /// `n` numbers from an attribute such as WholeExtent="0 4 0 2 0 3".
        inline bool parseList(const std::string& s, double* out, const size_t n)
        {
            const char* p = s.c_str();
            for (size_t i = 0; i < n; ++i) {
                char* end = nullptr;
                out[i] = std::strtod(p, &end);
                if (end == p || !std::isfinite(out[i])) return false;
                p = end;
            }
            return true;
        }

        // ── zlib ────────────────────────────────────────────────────────
        //
        // Inflate (RFC 1951) in a zlib wrapper (RFC 1950), into a buffer whose size is known:
        // the stream must fill it exactly and its Adler-32 must match. Canonical Huffman codes
        // are decoded a bit at a time from per-length counts, the simplest correct way; it is
        // not the fastest.

        class Inflater
        {
        public:
            Inflater(const uint8_t* in, const size_t inSize, uint8_t* out, const size_t outSize)
                : in_(in), inSize_(inSize), out_(out), outSize_(outSize) {}

            /// Empty on success, else what was wrong with the stream.
            std::string run()
            {
                if (inSize_ < 6) return "a zlib block too short to be one";
                const unsigned cmf = in_[0], flg = in_[1];
                if ((cmf & 15u) != 8 || (cmf >> 4) > 7 || ((cmf << 8) | flg) % 31 != 0 || (flg & 32u)) return "a block is not a zlib stream";
                inPos_ = 2;
                for (;;) {
                    const int last = bits(1), type = bits(2);
                    if (last < 0 || type < 0) return "a zlib block ends early";
                    bool ok = false;
                    if (type == 0) ok = stored();
                    else if (type == 1) ok = fixed();
                    else if (type == 2) ok = dynamic();
                    if (!ok) return "a zlib block is corrupt";
                    if (last) break;
                }
                if (outPos_ != outSize_) return "a zlib block inflates to fewer bytes than its header says";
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

        private:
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

        // ── base64 ──────────────────────────────────────────────────────

        /// The first `n` bytes that `text` encodes, or nothing when it holds fewer. VTK encodes
        /// a compressed array's header and its blocks as two base64 streams, one after the
        /// other: decoding starts afresh after padding, so they read as one run of bytes.
        inline std::optional<std::vector<uint8_t>> base64Prefix(const std::string_view text, const size_t n)
        {
            if (text.size() / 4 + 1 < n / 3) return std::nullopt;   // before allocating
            std::vector<uint8_t> out;
            out.reserve(n + 3);
            uint32_t quad = 0;
            int have = 0;
            auto flushPartial = [&] {
                if (have == 2) out.push_back(uint8_t(quad >> 4));
                else if (have == 3) {
                    out.push_back(uint8_t(quad >> 10));
                    out.push_back(uint8_t(quad >> 2));
                }
                quad = 0;
                have = 0;
            };
            for (size_t i = 0; i < text.size() && out.size() < n; ++i) {
                const char c = text[i];
                int v;
                if (c >= 'A' && c <= 'Z') v = c - 'A';
                else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
                else if (c >= '0' && c <= '9') v = c - '0' + 52;
                else if (c == '+') v = 62;
                else if (c == '/') v = 63;
                else if (c == '=') { flushPartial(); continue; }
                else if (isSpace(c)) continue;
                else break;
                quad = quad << 6 | uint32_t(v);
                if (++have == 4) {
                    out.push_back(uint8_t(quad >> 16));
                    out.push_back(uint8_t(quad >> 8));
                    out.push_back(uint8_t(quad));
                    quad = 0;
                    have = 0;
                }
            }
            if (out.size() < n) flushPartial();
            if (out.size() < n) return std::nullopt;
            out.resize(n);
            return out;
        }

        inline std::string base64(const std::vector<uint8_t>& bytes)
        {
            static constexpr char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string out;
            out.reserve((bytes.size() + 2) / 3 * 4);
            for (size_t i = 0; i < bytes.size(); i += 3) {
                const size_t left = bytes.size() - i;
                const uint32_t v = uint32_t(bytes[i]) << 16 | (left > 1 ? uint32_t(bytes[i + 1]) << 8 : 0u) | (left > 2 ? uint32_t(bytes[i + 2]) : 0u);
                out += digits[v >> 18];
                out += digits[(v >> 12) & 63];
                out += left > 1 ? digits[(v >> 6) & 63] : '=';
                out += left > 2 ? digits[v & 63] : '=';
            }
            return out;
        }

        // ── Arrays ──────────────────────────────────────────────────────

        enum class DataType : uint8_t { Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64 };

        inline std::optional<DataType> dataType(const std::string& name)
        {
            static constexpr std::pair<std::string_view, DataType> names[] = {
                {"Int8", DataType::Int8}, {"UInt8", DataType::UInt8}, {"Int16", DataType::Int16}, {"UInt16", DataType::UInt16},
                {"Int32", DataType::Int32}, {"UInt32", DataType::UInt32}, {"Int64", DataType::Int64}, {"UInt64", DataType::UInt64},
                {"Float32", DataType::Float32}, {"Float64", DataType::Float64}};
            for (const auto& [n, t] : names) if (n == name) return t;
            return std::nullopt;
        }

        inline size_t dataSize(const DataType t)
        {
            switch (t) {
            case DataType::Int8: case DataType::UInt8: return 1;
            case DataType::Int16: case DataType::UInt16: return 2;
            case DataType::Int32: case DataType::UInt32: case DataType::Float32: return 4;
            default: return 8;
            }
        }

        inline bool isFloat(const DataType t) { return t == DataType::Float32 || t == DataType::Float64; }

        inline uint64_t readUInt(const uint8_t* p, const size_t n, const bool bigEndian)
        {
            uint64_t v = 0;
            for (size_t i = 0; i < n; ++i) v |= uint64_t(p[i]) << (8 * (bigEndian ? n - 1 - i : i));
            return v;
        }

        template <class Out, class In>
        Out cast(const In v)
        {
            if constexpr (std::is_integral_v<Out> && std::is_floating_point_v<In>) {
                return std::isfinite(v) && std::abs(v) < 9.0e18 ? Out(v) : Out(-1);
            } else {
                return Out(v);
            }
        }

        /// `count` packed values of `type` at `p`, as Out.
        template <class Out>
        void convert(const uint8_t* p, const size_t count, const DataType type, const bool swap, Out* out)
        {
            auto run = [&]<class T>(T) {
                for (size_t i = 0; i < count; ++i) {
                    uint8_t b[sizeof(T)];
                    std::memcpy(b, p + i * sizeof(T), sizeof(T));
                    if (swap) std::reverse(b, b + sizeof(T));
                    T v;
                    std::memcpy(&v, b, sizeof(T));
                    out[i] = cast<Out, T>(v);
                }
            };
            switch (type) {
            case DataType::Int8: run(int8_t{}); break;
            case DataType::UInt8: run(uint8_t{}); break;
            case DataType::Int16: run(int16_t{}); break;
            case DataType::UInt16: run(uint16_t{}); break;
            case DataType::Int32: run(int32_t{}); break;
            case DataType::UInt32: run(uint32_t{}); break;
            case DataType::Int64: run(int64_t{}); break;
            case DataType::UInt64: run(uint64_t{}); break;
            case DataType::Float32: run(float{}); break;
            case DataType::Float64: run(double{}); break;
            }
        }

        /// The file-wide settings an array is stored under, and the arrays' decoder.
        struct ArrayReader
        {
            bool bigEndian = false;
            size_t headerSize = 4;
            bool compressed = false;
            bool hasAppended = false, appendedBase64 = false;
            std::string_view appended;
            std::string error;   ///< set by numbers() when it fails

            /// The `count` values of the <DataArray> `a`, as Out; empty with `error` set on
            /// failure.
            template <class Out>
            std::vector<Out> numbers(const Node& a, const size_t count)
            {
                std::vector<Out> out;
                const std::string name = a.attributeOr("Name", "(unnamed)");
                auto fail = [&](const std::string& why) {
                    error = "array " + name + ": " + why;
                    return std::vector<Out>{};
                };
                const auto type = dataType(a.attributeOr("type"));
                if (!type) return fail("type '" + a.attributeOr("type") + "' is not read");
                if (count > kMaxItems) return fail("too many values (" + std::to_string(count) + ")");
                if (count == 0) return out;
                const std::string format = a.attributeOr("format", "ascii");

                std::string joined;
                std::string_view text;
                if (a.text.size() == 1) text = a.text.front();
                else if (a.text.size() > 1) {
                    for (const auto run : a.text) (joined += run) += ' ';
                    text = joined;
                }

                if (format == "ascii") {
                    if ((text.size() + 1) / 2 < count) return fail("too short for " + std::to_string(count) + " values");
                    out.resize(count);
                    // The text is followed by a '<' or the buffer's closing NUL, so strtod stops.
                    const char* p = text.data();
                    const char* const end = p + text.size();
                    const bool integers = std::is_integral_v<Out> && !isFloat(*type);
                    for (size_t i = 0; i < count; ++i) {
                        while (p < end && isSpace(*p)) ++p;
                        if (p >= end) return fail("ends after " + std::to_string(i) + " of " + std::to_string(count) + " values");
                        char* stop = nullptr;
                        if (integers) out[i] = Out(std::strtoll(p, &stop, 10));
                        else out[i] = cast<Out, double>(std::strtod(p, &stop));
                        if (stop == p || stop > end) return fail("expected a number");
                        p = stop;
                    }
                    return out;
                }

                // The bytes: a view into the file (raw appended data) or decoded base64.
                const uint8_t* raw = nullptr;
                size_t rawSize = 0;
                std::string_view encoded;
                bool isBase64 = true;
                if (format == "binary") {
                    encoded = text;
                } else if (format == "appended") {
                    double offset = 0;
                    if (!hasAppended || !parseList(a.attributeOr("offset"), &offset, 1) || offset < 0 || offset > double(appended.size())) {
                        return fail("its offset is not in the file's appended data");
                    }
                    const std::string_view from = appended.substr(size_t(offset));
                    if (appendedBase64) {
                        encoded = from;
                    } else {
                        isBase64 = false;
                        raw = reinterpret_cast<const uint8_t*>(from.data());
                        rawSize = from.size();
                    }
                } else {
                    return fail("format '" + format + "' is not read");
                }
                std::vector<uint8_t> decoded;
                // The first `n` bytes of the array's stored form; null when there are fewer.
                auto take = [&](const size_t n) -> const uint8_t* {
                    if (!isBase64) return n <= rawSize ? raw : nullptr;
                    auto bytes = base64Prefix(encoded, n);
                    if (!bytes) return nullptr;
                    decoded = std::move(*bytes);
                    return decoded.data();
                };
                const size_t h = headerSize;
                const size_t need = count * dataSize(*type);
                const bool swap = bigEndian != (std::endian::native == std::endian::big);
                const std::string ends = "the file ends inside it";
                out.resize(count);

                if (!compressed) {
                    const uint8_t* p = take(h);
                    if (!p) return fail(ends);
                    const uint64_t stored = readUInt(p, h, bigEndian);
                    if (stored != need) {
                        return fail("holds " + std::to_string(stored) + " bytes where " + std::to_string(count) + " " + a.attributeOr("type") +
                                    " values take " + std::to_string(need));
                    }
                    p = take(h + need);
                    if (!p) return fail(ends);
                    convert(p + h, count, *type, swap, out.data());
                    return out;
                }

                const uint8_t* p = take(3 * h);
                if (!p) return fail(ends);
                const uint64_t blocks = readUInt(p, h, bigEndian), blockSize = readUInt(p + h, h, bigEndian), lastSize = readUInt(p + 2 * h, h, bigEndian);
                // Every block but a partial last one holds blockSize bytes: together, `need`.
                if (blocks == 0 || blockSize == 0 || blocks > need || lastSize > blockSize ||
                    (blocks - (lastSize ? 1 : 0)) > (need - lastSize) / blockSize ||
                    (blocks - (lastSize ? 1 : 0)) * blockSize + lastSize != need) {
                    return fail("its compressed blocks do not add up to " + std::to_string(count) + " " + a.attributeOr("type") + " values");
                }
                const size_t headerBytes = (3 + size_t(blocks)) * h;
                p = take(headerBytes);
                if (!p) return fail(ends);
                std::vector<size_t> sizes(static_cast<size_t>(blocks), size_t{0});
                size_t packed = 0;
                for (size_t i = 0; i < sizes.size(); ++i) {
                    const uint64_t n = readUInt(p + (3 + i) * h, h, bigEndian);
                    if (n > kMaxItems * 8 || packed + n > kMaxItems * 8) return fail("a compressed block is too large");
                    sizes[i] = size_t(n);
                    packed += sizes[i];
                }
                p = take(headerBytes + packed);
                if (!p) return fail(ends);
                std::vector<uint8_t> bytes(need);
                size_t in = headerBytes, at = 0;
                for (size_t i = 0; i < sizes.size(); ++i) {
                    const size_t n = i + 1 == sizes.size() && lastSize ? size_t(lastSize) : size_t(blockSize);
                    if (const std::string why = Inflater(p + in, sizes[i], bytes.data() + at, n).run(); !why.empty()) return fail(why);
                    in += sizes[i];
                    at += n;
                }
                convert(bytes.data(), count, *type, swap, out.data());
                return out;
            }
        };

        /// The file's bytes with a closing NUL, parsed; `root` is its <VTKFile>.
        struct Document
        {
            std::vector<uint8_t> bytes;
            Node top;
            const Node* root = nullptr;
        };

        inline std::string load(const std::string& path, Document& doc)
        {
            auto file = readFile(path);
            if (!file) return "cannot read " + path;
            doc.bytes = std::move(*file);
            doc.bytes.push_back(0);
            const std::string_view text(reinterpret_cast<const char*>(doc.bytes.data()), doc.bytes.size() - 1);
            std::string why;
            if (!parseXml(text, doc.top, why)) return path + ": " + why;
            doc.root = doc.top.child("VTKFile");
            if (!doc.root) return path + ": not a VTK XML file";
            return {};
        }

        inline std::string unitOf(const Node& array)
        {
            for (const auto& c : array.children) {
                if (c.name == "InformationKey" && c.attributeOr("name") == "UNITS_LABEL" && !c.text.empty()) {
                    return unescape(c.text.front());
                }
            }
            return {};
        }

        inline int componentsOf(const Node& array)
        {
            double n = 1;
            if (const std::string* v = array.attribute("NumberOfComponents"); v && (!parseList(*v, &n, 1) || n < 1 || n > 64)) return 0;
            return int(n);
        }
    }

    /// Reads a .vti, .vtr, .vts or .vtu file: its grid with one scalar and one vector point array
    /// (see VtkXmlSelection), and the list of every array it holds.
    [[nodiscard]] inline Result<VtkXmlData> readVtkXml(const std::string& path, const VtkXmlSelection& select = {})
    {
        using namespace detail_vtkxml;
        using R = Result<VtkXmlData>;
        Document doc;
        if (const std::string why = load(path, doc); !why.empty()) return R::fail(why);
        auto fail = [&](const std::string& why) { return R::fail(path + ": " + why); };
        const Node& root = *doc.root;
        auto out = std::make_shared<VtkXmlData>();
        out->dataset = root.attributeOr("type");
        const std::string& type = out->dataset;
        if (type == "Collection") return fail("a collection of files: read it with readPvd()");
        if (type.size() > 1 && type[0] == 'P' && std::isupper(static_cast<unsigned char>(type[1]))) {
            return fail("the parallel format " + type + " is not read; open one of its piece files");
        }
        const bool image = type == "ImageData", rectilinear = type == "RectilinearGrid", structured = type == "StructuredGrid";
        if (!image && !rectilinear && !structured && type != "UnstructuredGrid") {
            return fail("a " + (type.empty() ? std::string("file with no type") : type) +
                        " is not read (ImageData, RectilinearGrid, StructuredGrid and UnstructuredGrid are)");
        }
        const Node* grid = root.child(type);
        if (!grid) return fail("no <" + type + "> element");

        ArrayReader in;
        in.bigEndian = root.attributeOr("byte_order", "LittleEndian") == "BigEndian";
        const std::string headerType = root.attributeOr("header_type", "UInt32");
        if (headerType != "UInt32" && headerType != "UInt64") return fail("header_type " + headerType + " is not read");
        in.headerSize = headerType == "UInt64" ? 8 : 4;
        if (const std::string compressor = root.attributeOr("compressor"); !compressor.empty()) {
            if (compressor != "vtkZLibDataCompressor") return fail(compressor + " compression is not read (zlib and no compression are)");
            in.compressed = true;
        }
        if (const Node* appended = root.child("AppendedData")) {
            const std::string encoding = appended->attributeOr("encoding", "base64");
            if (encoding != "raw" && encoding != "base64") return fail("appended data encoded as " + encoding + " is not read");
            in.hasAppended = true;
            in.appendedBase64 = encoding == "base64";
            in.appended = appended->text.empty() ? std::string_view{} : appended->text.front();
        }

        const Node* piece = nullptr;
        for (const auto& c : grid->children) {
            if (c.name != "Piece") continue;
            if (piece) return fail("several pieces in one file are not read");
            piece = &c;
        }
        if (!piece) return fail("no <Piece>");

        // The point count: from the extent of a structured type, declared by an unstructured one.
        long long dims[3] = {0, 0, 0};
        double extent[6] = {};
        size_t pointCount = 0, cellCount = 0;
        if (type != "UnstructuredGrid") {
            if (!parseList(grid->attributeOr("WholeExtent"), extent, 6)) return fail("no WholeExtent");
            if (const std::string* own = piece->attribute("Extent")) {
                double e[6];
                if (!parseList(*own, e, 6) || !std::equal(e, e + 6, extent)) return fail("a piece that is not the whole extent is not read");
            }
            for (int a = 0; a < 3; ++a) {
                const double n = extent[2 * a + 1] - extent[2 * a] + 1;
                if (!(n >= 1) || n > 1.0e9 || std::abs(extent[2 * a]) > 1.0e9) return fail("a bad WholeExtent");
                dims[a] = static_cast<long long>(n);
            }
            const auto n = product(dims[0], dims[1], dims[2], kMaxItems);
            if (!n) return fail("too many points");
            pointCount = *n;
        } else {
            double np = 0, nc = 0;
            if (!parseList(piece->attributeOr("NumberOfPoints"), &np, 1) || !parseList(piece->attributeOr("NumberOfCells"), &nc, 1) ||
                np < 1 || nc < 0 || np > double(kMaxItems / 3) || nc > double(kMaxItems)) {
                return fail("a bad NumberOfPoints or NumberOfCells");
            }
            pointCount = size_t(np);
            cellCount = size_t(nc);
        }
        const Vec3i d{int(dims[0]), int(dims[1]), int(dims[2])};

        // The arrays the file has, and the two to read.
        const Node* pointData = piece->child("PointData");
        for (const Node* data : {pointData, piece->child("CellData")}) {
            if (!data) continue;
            for (const auto& a : data->children) {
                if (a.name == "DataArray") out->arrays.push_back({a.attributeOr("Name"), componentsOf(a), data == pointData, unitOf(a)});
            }
        }
        std::string pickError;
        auto pick = [&](const std::string& wanted, const char* activeKey, const int components) -> const Node* {
            if (!pointData) return nullptr;
            const Node* first = nullptr;
            const Node* active = nullptr;
            const std::string activeName = pointData->attributeOr(activeKey);
            for (const auto& a : pointData->children) {
                if (a.name != "DataArray" || componentsOf(a) != components) continue;
                const std::string name = a.attributeOr("Name");
                if (!wanted.empty() && name == wanted) return &a;
                if (!first) first = &a;
                if (!active && !activeName.empty() && name == activeName) active = &a;
            }
            if (!wanted.empty()) {
                pickError = "no point array '" + wanted + "' with " + std::to_string(components) + (components == 1 ? " component" : " components");
                std::string names;
                for (const auto& a : out->arrays) if (a.pointData) names += (names.empty() ? "" : ", ") + a.name;
                pickError += names.empty() ? " (the file has no point arrays)" : " (the file has: " + names + ")";
                return nullptr;
            }
            return active ? active : first;
        };
        const Node* scalarArray = pick(select.scalars, "Scalars", 1);
        if (!pickError.empty()) return fail(pickError);
        const Node* vectorArray = pick(select.vectors, "Vectors", 3);
        if (!pickError.empty()) return fail(pickError);
        if (!scalarArray && !vectorArray) return fail("no point array with one or three components");

        std::vector<float> scalars, vectors;
        if (scalarArray) {
            scalars = in.numbers<float>(*scalarArray, pointCount);
            out->scalarName = scalarArray->attributeOr("Name");
            out->scalarUnit = unitOf(*scalarArray);
        }
        if (vectorArray && in.error.empty()) {
            vectors = in.numbers<float>(*vectorArray, pointCount * 3);
            out->vectorName = vectorArray->attributeOr("Name");
            out->vectorUnit = unitOf(*vectorArray);
        }
        if (!in.error.empty()) return fail(in.error);

        // The time, where the field data carries one; a broken one is no reason to refuse the grid.
        const Node* fieldData = grid->child("FieldData");
        if (!fieldData) fieldData = piece->child("FieldData");
        if (fieldData) {
            for (const auto& a : fieldData->children) {
                if (a.name != "DataArray" || a.attributeOr("Name") != "TimeValue") continue;
                const auto t = in.numbers<double>(a, 1);
                if (in.error.empty() && t.size() == 1 && std::isfinite(t[0])) out->time = t[0];
                in.error.clear();
            }
        }

        auto toVec3 = [](const std::vector<float>& flat) {
            std::vector<Vec3f> v(flat.size() / 3);
            for (size_t i = 0; i < v.size(); ++i) v[i] = {flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]};
            return v;
        };
        // The first <DataArray> of `parent`'s child `element`, `width` values a point.
        auto firstArray = [&](const Node& parent, const char* element) -> const Node* {
            const Node* e = parent.child(element);
            return e ? e->child("DataArray") : nullptr;
        };

        if (image) {
            double originD[3] = {0, 0, 0}, spacingD[3] = {1, 1, 1}, direction[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            if (const std::string* v = grid->attribute("Origin"); v && !parseList(*v, originD, 3)) return fail("a bad Origin");
            if (const std::string* v = grid->attribute("Spacing"); v && !parseList(*v, spacingD, 3)) return fail("a bad Spacing");
            if (const std::string* v = grid->attribute("Direction")) {
                static constexpr double identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                if (!parseList(*v, direction, 9) || !std::equal(direction, direction + 9, identity)) {
                    return fail("an ImageData with a Direction other than the identity is not read");
                }
            }
            Vec3f spacing{float(spacingD[0]), float(spacingD[1]), float(spacingD[2])};
            Domain3D domain;
            for (int a = 0; a < 3; ++a) {
                domain.min[a] = float(originD[a] + extent[2 * a] * spacingD[a]);
                domain.max[a] = domain.min[a] + spacing[a] * float(std::max(d[a] - 1, 1));
            }
            if (scalarArray) {
                auto v = std::make_shared<Volume3D>();
                v->dims = d;
                v->domain = domain;
                v->spacing = spacing;
                v->data = std::move(scalars);
                v->markMissing([](const float x) { return !std::isfinite(x); });
                v->quantity = detail_vtk::quantityOf(out->scalarName);
                v->unit = out->scalarUnit;
                v->touch();
                out->volume = v;
            }
            if (vectorArray) {
                auto f = std::make_shared<VectorField3D>();
                f->domain = domain;
                f->resize(d);
                f->values = toVec3(vectors);
                f->quantity = detail_vtk::quantityOf(out->vectorName);
                f->unit = out->vectorUnit;
                out->vectorField = f;
            }
        } else if (rectilinear) {
            const Node* coordinates = piece->child("Coordinates");
            std::vector<float> axes[3];
            int axis = 0;
            if (!coordinates) return fail("no <Coordinates>");
            for (const auto& a : coordinates->children) {
                if (a.name != "DataArray" || axis == 3) continue;
                axes[axis] = in.numbers<float>(a, size_t(dims[axis]));
                if (!in.error.empty()) return fail(in.error);
                ++axis;
            }
            if (axis != 3) return fail("<Coordinates> needs three arrays");
            auto setAxes = [&](auto& g) {
                g.xCoords = axes[0];
                g.yCoords = axes[1];
                g.zCoords = axes[2];
                g.updateDomain();
            };
            if (scalarArray) {
                auto g = std::make_shared<RectilinearScalarField3D>();
                setAxes(*g);
                g->values = std::move(scalars);
                out->rectilinearScalars = g;
            }
            if (vectorArray) {
                auto g = std::make_shared<RectilinearVectorField3D>();
                setAxes(*g);
                g->values = toVec3(vectors);
                out->rectilinearVectors = g;
            }
        } else {
            const Node* pointsArray = firstArray(*piece, "Points");
            if (!pointsArray || componentsOf(*pointsArray) != 3) return fail("no <Points> array of three components");
            const std::vector<Vec3f> positions = toVec3(in.numbers<float>(*pointsArray, pointCount * 3));
            if (!in.error.empty()) return fail(in.error);

            if (structured) {
                auto setPoints = [&](auto& g) {
                    g.dims = d;
                    g.positions = positions;
                    g.updateDomain();
                };
                if (scalarArray) {
                    auto g = std::make_shared<CurvilinearScalarField3D>();
                    setPoints(*g);
                    g->values = std::move(scalars);
                    out->curvilinearScalars = g;
                }
                if (vectorArray) {
                    auto g = std::make_shared<CurvilinearVectorField3D>();
                    setPoints(*g);
                    g->values = toVec3(vectors);
                    out->curvilinearVectors = g;
                }
            } else {
                const Node* cellsElement = piece->child("Cells");
                const Node* named[3] = {nullptr, nullptr, nullptr};   // offsets, connectivity, types
                if (!cellsElement) return fail("no <Cells>");
                for (const auto& a : cellsElement->children) {
                    const std::string name = a.attributeOr("Name");
                    if (a.name != "DataArray") continue;
                    if (name == "offsets") named[0] = &a;
                    else if (name == "connectivity") named[1] = &a;
                    else if (name == "types") named[2] = &a;
                }
                if (!named[0] || !named[1] || !named[2]) return fail("<Cells> needs its connectivity, offsets and types arrays");
                // A cell's offset is where its points END in the connectivity.
                const auto offsets = in.numbers<int64_t>(*named[0], cellCount);
                if (!in.error.empty()) return fail(in.error);
                int64_t previous = 0;
                for (const int64_t o : offsets) {
                    if (o < previous || o > int64_t(kMaxItems)) return fail("bad cell offsets");
                    previous = o;
                }
                const auto ids = in.numbers<int64_t>(*named[1], size_t(previous));
                if (!in.error.empty()) return fail(in.error);
                const auto types = in.numbers<int64_t>(*named[2], cellCount);
                if (!in.error.empty()) return fail(in.error);

                std::vector<CellDescriptor> cells;
                std::vector<uint32_t> connectivity;
                cells.reserve(cellCount);
                connectivity.reserve(ids.size());
                size_t begin = 0;
                for (size_t c = 0; c < cellCount; ++c) {
                    const size_t end = size_t(offsets[c]);
                    const int64_t t = types[c];
                    // A voxel (11) is a hexahedron with its points in another order.
                    const auto known = cellTypeFromVtk(t == 11 ? 12 : t);
                    if (!known || end - begin != size_t(cellVertexCount(*known))) {
                        return fail("cell type " + std::to_string(t) +
                                    " is not read (tetrahedra 10, voxels 11, hexahedra 12, wedges 13 and pyramids 14 are)");
                    }
                    cells.push_back({*known, uint32_t(connectivity.size())});
                    for (size_t k = begin; k < end; ++k) {
                        if (ids[k] < 0 || ids[k] >= int64_t(pointCount)) {
                            return fail("a cell names point " + std::to_string(ids[k]) + " of " + std::to_string(pointCount));
                        }
                        connectivity.push_back(uint32_t(ids[k]));
                    }
                    if (t == 11) {
                        const auto first = connectivity.end() - 8;
                        std::swap(first[2], first[3]);
                        std::swap(first[6], first[7]);
                    }
                    begin = end;
                }
                auto setCells = [&](auto& g) {
                    g.positions = positions;
                    g.cells = cells;
                    g.connectivity = connectivity;
                    g.updateDomain();
                };
                if (scalarArray) {
                    auto g = std::make_shared<UnstructuredScalarField3D>();
                    setCells(*g);
                    g->values = std::move(scalars);
                    out->unstructuredScalars = g;
                }
                if (vectorArray) {
                    auto g = std::make_shared<UnstructuredVectorField3D>();
                    setCells(*g);
                    g->values = toVec3(vectors);
                    out->unstructuredVectors = g;
                }
            }
        }
        return {out, {}};
    }

    /// Reads a .pvd collection: the files of a time series and their times. A relative file name
    /// is resolved against the .pvd's folder; the files themselves are not opened.
    [[nodiscard]] inline Result<PvdSeries> readPvd(const std::string& path)
    {
        using namespace detail_vtkxml;
        using R = Result<PvdSeries>;
        Document doc;
        if (const std::string why = load(path, doc); !why.empty()) return R::fail(why);
        const Node* collection = doc.root->attributeOr("type") == "Collection" ? doc.root->child("Collection") : nullptr;
        if (!collection) return R::fail(path + ": not a .pvd collection");
        auto out = std::make_shared<PvdSeries>();
        const std::filesystem::path folder = std::filesystem::path(path).parent_path();
        for (const auto& c : collection->children) {
            if (c.name != "DataSet") continue;
            PvdStep step;
            const std::string file = c.attributeOr("file");
            if (file.empty()) return R::fail(path + ": a DataSet names no file");
            if (const std::string* t = c.attribute("timestep"); t && !parseList(*t, &step.time, 1)) {
                return R::fail(path + ": a bad timestep '" + *t + "'");
            }
            const std::filesystem::path p(file);
            step.file = p.is_absolute() ? p.string() : (folder / p).string();
            step.group = c.attributeOr("group");
            step.part = c.attributeOr("part");
            out->steps.push_back(std::move(step));
        }
        if (out->steps.empty()) return R::fail(path + ": the collection names no files");
        return {out, {}};
    }

    // ── Writing ─────────────────────────────────────────────────────────

    namespace detail_vtkxml
    {
        /// An ImageData file of one point array.
        inline bool writeImage(const std::string& path, const Vec3i& dims, const Domain3D& domain, const std::vector<float>& values,
            const int components, const std::string& name, const std::string& unit, const bool binary, std::string* error)
        {
            std::ostringstream s;
            s.precision(9);
            s << "<?xml version=\"1.0\"?>\n<VTKFile type=\"ImageData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n";
            std::ostringstream extent;
            for (int a = 0; a < 3; ++a) extent << "0 " << dims[a] - 1 << (a < 2 ? " " : "");
            s << "  <ImageData WholeExtent=\"" << extent.str() << "\" Origin=\"" << domain.min[0] << ' ' << domain.min[1] << ' ' << domain.min[2]
              << "\" Spacing=\"";
            for (int a = 0; a < 3; ++a) s << (domain.max[a] - domain.min[a]) / float(std::max(dims[a] - 1, 1)) << (a < 2 ? " " : "");
            s << "\">\n    <Piece Extent=\"" << extent.str() << "\">\n      <PointData " << (components == 1 ? "Scalars" : "Vectors") << "=\""
              << escape(name) << "\">\n        <DataArray type=\"Float32\" Name=\"" << escape(name) << "\" NumberOfComponents=\"" << components
              << "\" format=\"" << (binary ? "binary" : "ascii") << "\">\n";
            if (!unit.empty()) {
                s << "          <InformationKey name=\"UNITS_LABEL\" location=\"vtkDataArray\">" << escape(unit) << "</InformationKey>\n";
            }
            s << "          ";
            if (binary) {
                // One base64 stream: the byte count, then the values, little-endian.
                std::vector<uint8_t> bytes;
                bytes.reserve(8 + values.size() * 4);
                const uint64_t n = uint64_t(values.size()) * 4;
                for (int i = 0; i < 8; ++i) bytes.push_back(uint8_t(n >> (8 * i)));
                for (const float x : values) appendFloat(bytes, x, false);
                s << base64(bytes);
            } else {
                for (size_t i = 0; i < values.size(); ++i) s << values[i] << ((i + 1) % 9 ? ' ' : '\n');
            }
            s << "\n        </DataArray>\n      </PointData>\n    </Piece>\n  </ImageData>\n</VTKFile>\n";
            return writeFile(path, s.str(), {}, error);
        }
    }

    /// A .vti of point scalars `name`; left empty, the volume's quantity, or "scalars" when it
    /// has none. Missing samples are written as NaN, and the volume's unit as UNITS_LABEL.
    inline bool writeVti(const std::string& path, const Volume3D& v, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr)
    {
        if (!v.valid()) { if (error) *error = "the volume is not valid"; return false; }
        const std::string array = !name.empty() ? name : (v.quantity.empty() ? std::string("scalars") : v.quantity);
        return detail_vtkxml::writeImage(path, v.dims, v.domain, detail_vtk::withNaN(v), 1, array, v.unit, binary, error);
    }

    /// A .vti of point vectors `name`; left empty, the field's quantity, or "vectors" when it has
    /// none.
    inline bool writeVti(const std::string& path, const VectorField3D& f, const bool binary = true, const std::string& name = {},
        std::string* error = nullptr)
    {
        if (!f.valid()) { if (error) *error = "the field is not valid"; return false; }
        std::vector<float> flat;
        flat.reserve(f.values.size() * 3);
        for (const auto& v : f.values) flat.insert(flat.end(), v.begin(), v.end());
        const std::string array = !name.empty() ? name : (f.quantity.empty() ? std::string("vectors") : f.quantity);
        return detail_vtkxml::writeImage(path, f.dims, f.domain, flat, 3, array, f.unit, binary, error);
    }
}
