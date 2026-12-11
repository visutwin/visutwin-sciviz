// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A key over everything that decides what a component builds: it is rebuilt when the key changes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace vis::detail_components
{
    /// FNV-1a.
    struct Hash
    {
        uint64_t value = 1469598103934665603ull;

        void bytes(const void* data, const size_t size)
        {
            const auto* p = static_cast<const unsigned char*>(data);
            for (size_t i = 0; i < size; ++i) {
                value = (value ^ p[i]) * 1099511628211ull;
            }
        }
        template <class T>
        void add(const T& v) { bytes(&v, sizeof(v)); }
        void add(const std::string& s)
        {
            add(s.size());
            bytes(s.data(), s.size());
        }
    };
}
