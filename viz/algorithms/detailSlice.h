// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 29.12.2026
//
// A plane through a volume too large for memory (volumeDetail.h), as an image of its samples at full
// resolution: only what lies at the plane is read. Across an axis its pixels are the volume's own
// samples, so filtering it gives what filtering the whole volume would.
//
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "parallel.h"
#include "../bridge/volumeEncoding.h"
#include "../rendering/sliceShader.h"
#include "../volumeDetail.h"

namespace vis
{
    struct DetailSlice
    {
        int width = 0, height = 0;
        /// Over sliceLicFrame(), the first and last on its edges; kVolumeMissingValue where a sample is
        /// missing. Beside the box, the values of its faces, for the filter.
        std::vector<float> samples;
        /// The pixels' places in the volume, in samples: origin + x * u + y * v.
        std::array<double, 3> origin{}, u{}, v{};
        Vec3i dims{0, 0, 0};

        [[nodiscard]] bool valid() const { return width > 1 && height > 1 && samples.size() == size_t(width) * size_t(height); }

        [[nodiscard]] std::array<double, 3> at(const int x, const int y) const
        {
            std::array<double, 3> p;
            for (size_t a = 0; a < 3; ++a) p[a] = origin[a] + u[a] * x + v[a] * y;
            return p;
        }

        [[nodiscard]] bool inBox(const int x, const int y) const
        {
            const auto p = at(x, y);
            for (size_t a = 0; a < 3; ++a) if (p[a] < -0.01 || p[a] > double(dims[a]) - 0.99) return false;
            return true;
        }
    };

    /// The range in the box, `alpha` of the way to `next` when it is given and alike; {0, 0} when there is none.
    [[nodiscard]] inline std::pair<float, float> rangeOf(const DetailSlice& slice, const DetailSlice* next = nullptr, const float alpha = 0.0f)
    {
        float lo = std::numeric_limits<float>::max(), hi = std::numeric_limits<float>::lowest();
        for (int y = 0; y < slice.height; ++y) for (int x = 0; x < slice.width; ++x) {
            const size_t i = size_t(y) * size_t(slice.width) + size_t(x);
            float value = slice.samples[i];
            if (value == kVolumeMissingValue || (next && next->samples[i] == kVolumeMissingValue) || !slice.inBox(x, y)) continue;
            if (next) value += (next->samples[i] - value) * alpha;
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
        return lo <= hi ? std::pair{lo, hi} : std::pair{0.0f, 0.0f};
    }

    /// `position` and `normal` as SliceShaderParams has them, in `box`. At most `maxSide` pixels a side
    /// and `maxPixels` in all, between which samples are left out. Empty when it cannot be read, or once `stop`.
    [[nodiscard]] inline DetailSlice readSlice(const VolumeDetail& detail, const Domain3D& box, const Vec3f& position, const Vec3f& normal,
        const int maxSide = 8192, const size_t maxPixels = size_t{1} << 24, const std::atomic<bool>* stop = nullptr)
    {
        constexpr size_t kAtOnce = size_t{1} << 20;     // samples read together
        constexpr double kOnSample = 2.0e-3;            // the frame is in floats
        SliceShaderParams where;
        where.domain = box;
        where.position = position;
        where.normal = normal;
        const SliceLicFrame frame = sliceLicFrame(where);
        if (!(frame.width > 0.0f) || !(frame.height > 0.0f)) return {};

        DetailSlice out;
        out.dims = detail.dims;
        double across = 0.0, along = 0.0;               // samples of the volume passed
        for (size_t a = 0; a < 3; ++a) {
            const double extent = double(box.max[a]) - double(box.min[a]), scale = extent > 0.0 ? double(detail.dims[a] - 1) / extent : 0.0;
            out.origin[a] = (double(frame.origin[a]) - double(box.min[a])) * scale;
            out.u[a] = double(frame.u[a]) * double(frame.width) * scale;
            out.v[a] = double(frame.v[a]) * double(frame.height) * scale;
            across = std::max(across, std::abs(out.u[a]));
            along = std::max(along, std::abs(out.v[a]));
        }
        const double most = double(std::max(maxSide, 2) - 1);
        across = std::clamp(std::ceil(across - 0.01), 1.0, most);
        along = std::clamp(std::ceil(along - 0.01), 1.0, most);
        if (const double over = (across + 1.0) * (along + 1.0) / double(std::max<size_t>(maxPixels, 4)); over > 1.0) {
            // The longer side first: the other may be short already.
            double& longer = across > along ? across : along;
            double& shorter = across > along ? along : across;
            const double side = std::sqrt(double(maxPixels));
            shorter = std::min(shorter, std::max(1.0, std::floor(side) - 1.0));
            longer = std::max(1.0, std::floor(double(maxPixels) / (shorter + 1.0)) - 1.0);
        }
        out.width = int(across) + 1;
        out.height = int(along) + 1;
        for (size_t a = 0; a < 3; ++a) {
            out.u[a] /= across;
            out.v[a] /= along;
        }
        out.samples.resize(size_t(out.width) * size_t(out.height));

        /// The sample before a place along an axis, and how far it is past it.
        const auto split = [&](const double p, const size_t a) {
            const double last = double(detail.dims[a] - 1), nearest = std::round(p);
            const double in = std::clamp(std::abs(p - nearest) < kOnSample ? nearest : p, 0.0, last);
            const double low = std::floor(in);
            return std::pair{int(low), float(in - low)};
        };
        struct Piece { int x0, y0, x1, y1; };           // of the image, ends excluded
        std::vector<Piece> pieces{{0, 0, out.width, out.height}};
        std::vector<float> read;
        while (!pieces.empty()) {
            if (stop && *stop) return {};
            const Piece p = pieces.back();
            pieces.pop_back();
            Vec3i first = detail.dims, end{0, 0, 0}, count{};
            for (const auto& c : {out.at(p.x0, p.y0), out.at(p.x1 - 1, p.y0), out.at(p.x0, p.y1 - 1), out.at(p.x1 - 1, p.y1 - 1)}) {
                for (size_t a = 0; a < 3; ++a) {
                    const auto [low, past] = split(c[a], a);
                    first[a] = std::min(first[a], low);
                    end[a] = std::max(end[a], low + (past > 0.0f ? 2 : 1));
                }
            }
            for (size_t a = 0; a < 3; ++a) count[a] = end[a] - first[a];
            const size_t row = size_t(count[0]), layer = row * size_t(count[1]);
            const int w = p.x1 - p.x0, h = p.y1 - p.y0;
            if (layer * size_t(count[2]) > kAtOnce && (w > 1 || h > 1)) {
                if (w > h) {
                    pieces.push_back({p.x0 + w / 2, p.y0, p.x1, p.y1});
                    pieces.push_back({p.x0, p.y0, p.x0 + w / 2, p.y1});
                } else {
                    pieces.push_back({p.x0, p.y0 + h / 2, p.x1, p.y1});
                    pieces.push_back({p.x0, p.y0, p.x1, p.y0 + h / 2});
                }
                continue;
            }
            read.resize(layer * size_t(count[2]));
            if (!detail.read(first, count, read)) return {};
            parallelFor(size_t(h), [&](const size_t j) {
                const int y = p.y0 + int(j);
                for (int x = p.x0; x < p.x1; ++x) {
                    const auto at = out.at(x, y);
                    std::array<int, 3> low;
                    std::array<float, 3> past;
                    for (size_t a = 0; a < 3; ++a) {
                        std::tie(low[a], past[a]) = split(at[a], a);
                        low[a] -= first[a];
                    }
                    float sum = 0.0f;
                    for (int c = 0; c < 8; ++c) {
                        float weight = 1.0f;
                        size_t i = 0;
                        const std::array<size_t, 3> stride{1, row, layer};
                        for (size_t a = 0; a < 3; ++a) {
                            const bool upper = (c >> a) & 1;
                            weight *= upper ? past[a] : 1.0f - past[a];
                            i += size_t(low[a] + (upper ? 1 : 0)) * stride[a];
                        }
                        if (weight > 0.0f) sum += weight * read[i];     // NaN where one that counts is missing
                    }
                    out.samples[size_t(y) * size_t(out.width) + size_t(x)] = std::isfinite(sum) ? sum : kVolumeMissingValue;
                }
            }, 32);
        }
        return out;
    }
}
