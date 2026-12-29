// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
// Probing (probe.h) a volume too large for memory (volumeDetail.h) at full resolution: only what
// lies about the line is read. The values are those the whole volume would give.
//
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include "probe.h"
#include "../volumeDetail.h"

namespace vis
{
    /// As probeLine(), or of `from` alone for a `count` of 1; `box` is where the volume lies. No samples
    /// when it cannot be read, or once `stop`.
    [[nodiscard]] inline ProbeProfile probeDetail(const VolumeDetail& detail, const Domain3D& box, const Vec3f& from, const Vec3f& to,
        const int count, const std::atomic<bool>* stop = nullptr)
    {
        constexpr size_t kAtOnce = size_t{1} << 18;     // samples read together
        ProbeProfile out = probePlaces(from, to, count);
        struct Corner { std::array<int, 3> low{}; std::array<float, 3> past{}; bool inside = false; };
        std::vector<Corner> corners(out.samples.size());
        for (size_t i = 0; i < corners.size(); ++i) {
            Vec3f unit;
            corners[i].inside = detail_probe::inside(box, out.samples[i].position, unit);
            for (size_t a = 0; a < 3 && corners[i].inside; ++a) {
                const double at = double(unit[a]) * double(detail.dims[a] - 1);
                corners[i].low[a] = std::clamp(int(at), 0, std::max(detail.dims[a] - 2, 0));
                corners[i].past[a] = float(at - corners[i].low[a]);
            }
        }
        std::vector<std::pair<size_t, size_t>> pieces{{0, corners.size()}};
        std::vector<float> read;
        while (!pieces.empty()) {
            if (stop && *stop) return {};
            const auto [begin, end] = pieces.back();
            pieces.pop_back();
            Vec3i first = detail.dims, last{-1, -1, -1};
            for (size_t i = begin; i < end; ++i) for (size_t a = 0; a < 3 && corners[i].inside; ++a) {
                first[a] = std::min(first[a], corners[i].low[a]);
                last[a] = std::max(last[a], std::min(corners[i].low[a] + 1, detail.dims[a] - 1));
            }
            if (last[0] < 0) continue;
            const Vec3i size{last[0] - first[0] + 1, last[1] - first[1] + 1, last[2] - first[2] + 1};
            const std::array<size_t, 3> stride{1, size_t(size[0]), size_t(size[0]) * size_t(size[1])};
            if (stride[2] * size_t(size[2]) > kAtOnce && end - begin > 1) {
                const size_t middle = begin + (end - begin) / 2;
                pieces.push_back({middle, end});
                pieces.push_back({begin, middle});
                continue;
            }
            read.resize(stride[2] * size_t(size[2]));
            if (!detail.read(first, size, read)) return {};
            for (size_t i = begin; i < end; ++i) {
                const Corner& c = corners[i];
                if (!c.inside) continue;
                // As probeAt(): the nearest sample decides, and the rest are mixed without those missing.
                size_t nearest = 0;
                float sum = 0.0f, weights = 0.0f;
                for (size_t a = 0; a < 3; ++a) nearest += size_t(c.low[a] - first[a] + (c.past[a] >= 0.5f ? 1 : 0)) * stride[a];
                if (!std::isfinite(read[nearest])) continue;
                for (int k = 0; k < 8; ++k) {
                    float weight = 1.0f;
                    size_t at = 0;
                    for (size_t a = 0; a < 3; ++a) {
                        const bool upper = (k >> a) & 1;
                        weight *= upper ? c.past[a] : 1.0f - c.past[a];
                        at += size_t(c.low[a] - first[a] + (upper ? 1 : 0)) * stride[a];
                    }
                    if (!(weight > 0.0f) || !std::isfinite(read[at])) continue;
                    sum += weight * read[at];
                    weights += weight;
                }
                out.samples[i].value = sum / weights;
                out.samples[i].valid = true;
            }
        }
        summarize(out);
        return out;
    }
}
