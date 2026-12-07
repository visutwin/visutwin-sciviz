// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Vertex floats written straight into the bytes a vertex buffer takes, so a mesh is not held
// twice while it is uploaded. Used like the std::vector<float> it stands in for.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <utility>
#include <vector>

namespace vis
{
    class FloatBytes
    {
    public:
        struct End {};

        void reserve(const size_t floats) { _bytes.reserve(floats * sizeof(float)); }
        [[nodiscard]] size_t size() const { return _bytes.size() / sizeof(float); }
        [[nodiscard]] bool empty() const { return _bytes.empty(); }
        [[nodiscard]] End end() const { return {}; }

        void push_back(const float value) { append(&value, 1); }
        void insert(End, const std::initializer_list<float> values) { append(values.begin(), values.size()); }
        /// Longer: the new floats are `value`.
        void resize(const size_t floats, const float value = 0.0f)
        {
            const size_t before = size();
            _bytes.resize(floats * sizeof(float));
            for (size_t i = before; i < floats; ++i) {
                std::memcpy(_bytes.data() + i * sizeof(float), &value, sizeof(float));
            }
        }

        /// The bytes, for a vertex buffer; this is left empty.
        [[nodiscard]] std::vector<uint8_t> take() { return std::exchange(_bytes, {}); }

    private:
        void append(const float* values, const size_t count)
        {
            const size_t at = _bytes.size();
            _bytes.resize(at + count * sizeof(float));
            std::memcpy(_bytes.data() + at, values, count * sizeof(float));
        }

        std::vector<uint8_t> _bytes;
    };
}
