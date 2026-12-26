// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// What viz's file readers and writers share. Files are untrusted: readers check header-declared
// sizes against the real byte count BEFORE allocating.
//
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace vis::io
{
    /// What a reader returns: the data, or why there is none.
    template <class T>
    struct Result
    {
        std::shared_ptr<T> value;
        std::string error;

        explicit operator bool() const { return value != nullptr; }
        static Result fail(std::string why) { return {nullptr, std::move(why)}; }
    };

    enum class SampleType : uint8_t
    {
        Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32, Float64
    };

    inline size_t sampleSize(const SampleType t)
    {
        switch (t) {
        case SampleType::Int8: case SampleType::UInt8: return 1;
        case SampleType::Int16: case SampleType::UInt16: return 2;
        case SampleType::Int32: case SampleType::UInt32: case SampleType::Float32: return 4;
        case SampleType::Float64: return 8;
        }
        return 0;
    }

    /// Sample `i` of a packed array of `type`, from either byte order: every type exactly.
    inline double readSampleDouble(const uint8_t* data, const size_t i, const SampleType type, const bool bigEndian)
    {
        const size_t n = sampleSize(type);
        uint8_t b[8];
        std::memcpy(b, data + i * n, n);
        if (bigEndian != (std::endian::native == std::endian::big)) {
            for (size_t k = 0; k < n / 2; ++k) std::swap(b[k], b[n - 1 - k]);
        }
        switch (type) {
        case SampleType::Int8: { int8_t v; std::memcpy(&v, b, 1); return double(v); }
        case SampleType::UInt8: return double(b[0]);
        case SampleType::Int16: { int16_t v; std::memcpy(&v, b, 2); return double(v); }
        case SampleType::UInt16: { uint16_t v; std::memcpy(&v, b, 2); return double(v); }
        case SampleType::Int32: { int32_t v; std::memcpy(&v, b, 4); return double(v); }
        case SampleType::UInt32: { uint32_t v; std::memcpy(&v, b, 4); return double(v); }
        case SampleType::Float32: { float v; std::memcpy(&v, b, 4); return v; }
        case SampleType::Float64: { double v; std::memcpy(&v, b, 8); return v; }
        }
        return 0.0;
    }

    /// The same as a float.
    inline float readSample(const uint8_t* data, const size_t i, const SampleType type, const bool bigEndian)
    {
        return float(readSampleDouble(data, i, type, bigEndian));
    }

    /// Appends a float32 in the given byte order.
    inline void appendFloat(std::vector<uint8_t>& out, const float v, const bool bigEndian)
    {
        uint8_t b[4];
        std::memcpy(b, &v, 4);
        if (bigEndian != (std::endian::native == std::endian::big)) {
            std::swap(b[0], b[3]);
            std::swap(b[1], b[2]);
        }
        out.insert(out.end(), b, b + 4);
    }

    /// The whole file, or nothing when it cannot be read.
    inline std::optional<std::vector<uint8_t>> readFile(const std::string& path)
    {
        // Linux opens a directory as a file of 2^63 - 1 bytes.
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            return std::nullopt;
        }
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            return std::nullopt;
        }
        in.seekg(0, std::ios::end);
        const std::streamoff size = in.tellg();
        if (size < 0) {
            return std::nullopt;
        }
        in.seekg(0);
        std::vector<uint8_t> bytes(static_cast<size_t>(size));
        if (size > 0 && !in.read(reinterpret_cast<char*>(bytes.data()), size)) {
            return std::nullopt;
        }
        return bytes;
    }

    inline bool writeFile(const std::string& path, const std::string& head, const std::vector<uint8_t>& body, std::string* error)
    {
        std::ofstream out(path, std::ios::binary);
        if (out) {
            out.write(head.data(), static_cast<std::streamsize>(head.size()));
            out.write(reinterpret_cast<const char*>(body.data()), static_cast<std::streamsize>(body.size()));
        }
        if (!out) {
            if (error) *error = "cannot write " + path;
            return false;
        }
        return true;
    }

    /// a * b * c, or nothing when it overflows or exceeds `limit`.
    inline std::optional<size_t> product(const long long a, const long long b, const long long c, const size_t limit)
    {
        if (a <= 0 || b <= 0 || c <= 0) {
            return std::nullopt;
        }
        const unsigned long long ab = static_cast<unsigned long long>(a) * static_cast<unsigned long long>(b);
        if (ab / static_cast<unsigned long long>(b) != static_cast<unsigned long long>(a)) return std::nullopt;
        const unsigned long long abc = ab * static_cast<unsigned long long>(c);
        if (abc / static_cast<unsigned long long>(c) != ab || abc > limit) return std::nullopt;
        return static_cast<size_t>(abc);
    }

    inline std::string_view trim(std::string_view s)
    {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.remove_prefix(1);
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
        return s;
    }
}
