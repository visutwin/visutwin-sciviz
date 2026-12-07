// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// 3D line integral convolution: white noise averaged along field lines (both ways, even-length
// steps, windowed), then stretched back over [0, 1]. Deterministic for a given seed. Draw alone or
// as a volumeRender detail volume over lic3d::speedVolume.
//
// Cabral and Leedom, "Imaging vector fields using line integral convolution" (SIGGRAPH 1993);
// 3D as in Inviwo's LIC3D (no Inviwo code included).
//
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "parallel.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis
{
    struct Lic3DOptions
    {
        /// Result samples per axis; 0 matches the field. More gives finer streaks.
        Vec3i dims{0, 0, 0};
        /// Steps followed each way from a sample (streak length).
        int steps = 24;
        /// In units of the result's smallest sample spacing.
        float stepSize = 0.6f;
        uint32_t seed = 1;
        /// Standard deviations either side of the mean mapped to [0, 1]; smaller is harsher.
        float contrast = 2.0f;
    };

    namespace detail_lic3d
    {
        /// Deterministic white noise in [0, 1] for a sample index.
        inline float noise(const uint32_t index, const uint32_t seed)
        {
            uint32_t h = index * 0x9E3779B1u + seed * 0x85EBCA77u + 0x165667B1u;
            h ^= h >> 15;
            h *= 0x2C1B3C6Du;
            h ^= h >> 12;
            h *= 0x297A2D39u;
            h ^= h >> 15;
            return static_cast<float>(h >> 8) * (1.0f / 16777215.0f);
        }

        /// Unsigned: int overflows on large dims; the hash only needs it modulo 2^32.
        inline uint32_t sampleIndex(const Vec3i& dims, const int x, const int y, const int z)
        {
            return (static_cast<uint32_t>(z) * static_cast<uint32_t>(dims[1]) + static_cast<uint32_t>(y)) *
                       static_cast<uint32_t>(dims[0]) + static_cast<uint32_t>(x);
        }

        /// Interpolated noise at a position in sample units (0 to dims - 1).
        inline float noiseAt(const float gx, const float gy, const float gz, const Vec3i& dims, const uint32_t seed)
        {
            const int x0 = std::clamp(static_cast<int>(std::floor(gx)), 0, dims[0] - 1);
            const int y0 = std::clamp(static_cast<int>(std::floor(gy)), 0, dims[1] - 1);
            const int z0 = std::clamp(static_cast<int>(std::floor(gz)), 0, dims[2] - 1);
            const int x1 = std::min(x0 + 1, dims[0] - 1), y1 = std::min(y0 + 1, dims[1] - 1), z1 = std::min(z0 + 1, dims[2] - 1);
            const float fx = std::clamp(gx - static_cast<float>(x0), 0.0f, 1.0f);
            const float fy = std::clamp(gy - static_cast<float>(y0), 0.0f, 1.0f);
            const float fz = std::clamp(gz - static_cast<float>(z0), 0.0f, 1.0f);
            const auto n = [&](const int x, const int y, const int z) {
                return noise(sampleIndex(dims, x, y, z), seed);
            };
            const float a = (n(x0, y0, z0) * (1 - fx) + n(x1, y0, z0) * fx) * (1 - fy) + (n(x0, y1, z0) * (1 - fx) + n(x1, y1, z0) * fx) * fy;
            const float b = (n(x0, y0, z1) * (1 - fx) + n(x1, y0, z1) * fx) * (1 - fy) + (n(x0, y1, z1) * (1 - fx) + n(x1, y1, z1) * fx) * fy;
            return a * (1 - fz) + b * fz;
        }
    }

    namespace lic3d
    {
        /// The unconvolved noise volume (what a zero field gives).
        [[nodiscard]] inline float noise(const Vec3i& dims, const int x, const int y, const int z, const uint32_t seed = 1)
        {
            return detail_lic3d::noise(detail_lic3d::sampleIndex(dims, x, y, z), seed);
        }

        /// Null for an invalid field or a hand-given dimension below 2.
        [[nodiscard]] inline std::shared_ptr<Volume3D> compute(const VectorField3D& field, const Lic3DOptions& options = {})
        {
            if (!field.valid()) {
                return nullptr;
            }
            Vec3i dims = options.dims;
            for (int a = 0; a < 3; ++a) {
                if (dims[a] == 0) dims[a] = std::max(field.dims[a], 2);
                if (dims[a] < 2 || dims[a] > 4096) return nullptr;
            }
            const size_t count = static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]) * static_cast<size_t>(dims[2]);
            if (count > (size_t{1} << 31)) {
                return nullptr;
            }
            auto out = std::make_shared<Volume3D>();
            out->domain = field.domain;
            out->resize(dims);
            for (int a = 0; a < 3; ++a) {
                out->spacing[a] = (field.domain.max[a] - field.domain.min[a]) / static_cast<float>(dims[a] - 1);
            }

            const Vec3f lo = field.domain.min;
            const Vec3f size{field.domain.max[0] - lo[0], field.domain.max[1] - lo[1], field.domain.max[2] - lo[2]};
            float smallest = std::numeric_limits<float>::max();
            for (int a = 0; a < 3; ++a) {
                if (size[a] > 0.0f) smallest = std::min(smallest, size[a] / static_cast<float>(dims[a] - 1));
            }
            const int steps = std::clamp(options.steps, 0, 1000);
            const float h = smallest < std::numeric_limits<float>::max() ? std::max(options.stepSize, 0.01f) * smallest : 0.0f;
            const uint32_t seed = options.seed;

            const auto noiseAtWorld = [&](const Vec3f& p) {
                float g[3];
                for (int a = 0; a < 3; ++a) {
                    g[a] = size[a] > 0.0f ? (p[a] - lo[a]) / size[a] * static_cast<float>(dims[a] - 1) : 0.0f;
                }
                return detail_lic3d::noiseAt(g[0], g[1], g[2], dims, seed);
            };
            const auto inside = [&](const Vec3f& p) {
                for (int a = 0; a < 3; ++a) {
                    if (p[a] < lo[a] || p[a] > field.domain.max[a]) return false;
                }
                return true;
            };
            // False where the field vanishes or is NaN.
            const auto direction = [&](const Vec3f& p, Vec3f& d) {
                const Vec3f v = field.sampleTrilinear(p);
                const float length = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (!(length > 1.0e-20f) || !std::isfinite(length)) return false;
                d = {v[0] / length, v[1] / length, v[2] / length};
                return true;
            };

            const size_t slab = static_cast<size_t>(dims[0]) * static_cast<size_t>(dims[1]);
            parallelFor(count, [&](const size_t i) {
                const int z = static_cast<int>(i / slab);
                const int y = static_cast<int>((i % slab) / static_cast<size_t>(dims[0]));
                const int x = static_cast<int>(i % static_cast<size_t>(dims[0]));
                const Vec3f start{lo[0] + size[0] * static_cast<float>(x) / static_cast<float>(dims[0] - 1),
                                  lo[1] + size[1] * static_cast<float>(y) / static_cast<float>(dims[1] - 1),
                                  lo[2] + size[2] * static_cast<float>(z) / static_cast<float>(dims[2] - 1)};
                float sum = detail_lic3d::noise(static_cast<uint32_t>(i), seed);
                float weight = 1.0f;
                for (const float way : {1.0f, -1.0f}) {
                    Vec3f p = start;
                    for (int s = 1; s <= steps && h > 0.0f; ++s) {
                        // Midpoint step along the direction only (even length, ignoring speed).
                        Vec3f d0, d1;
                        if (!direction(p, d0)) break;
                        const Vec3f mid{p[0] + way * 0.5f * h * d0[0], p[1] + way * 0.5f * h * d0[1], p[2] + way * 0.5f * h * d0[2]};
                        if (!inside(mid) || !direction(mid, d1)) break;
                        p = {p[0] + way * h * d1[0], p[1] + way * h * d1[1], p[2] + way * h * d1[2]};
                        if (!inside(p)) break;
                        const float w = 0.5f * (1.0f + std::cos(3.14159265f * static_cast<float>(s) / static_cast<float>(steps + 1)));
                        sum += w * noiseAtWorld(p);
                        weight += w;
                    }
                }
                out->data[i] = sum / weight;
            }, 2048);

            // Re-stretch: averaging pulls every sample toward the noise mean.
            double mean = 0.0;
            for (const float v : out->data) mean += v;
            mean /= static_cast<double>(count);
            double variance = 0.0;
            for (const float v : out->data) variance += (v - mean) * (v - mean);
            const double deviation = std::sqrt(variance / static_cast<double>(count));
            const double spread = 2.0 * std::max(static_cast<double>(options.contrast), 0.1) * deviation;
            if (spread > 1.0e-12) {
                for (float& v : out->data) {
                    v = static_cast<float>(std::clamp(0.5 + (v - mean) / spread, 0.0, 1.0));
                }
            }
            out->quantity = "line integral convolution";
            out->axisNames = field.axisNames;
            out->axisUnits = field.axisUnits;
            out->touch();
            return out;
        }

        /// Field speed as a volume (quantity "speed", the field's unit), to colour a LIC by.
        /// Null for an invalid field.
        [[nodiscard]] inline std::shared_ptr<Volume3D> speedVolume(const VectorField3D& field)
        {
            if (!field.valid()) {
                return nullptr;
            }
            auto out = std::make_shared<Volume3D>();
            out->domain = field.domain;
            out->resize(field.dims);
            bool gaps = false;
            for (size_t i = 0; i < field.values.size(); ++i) {
                const Vec3f& v = field.values[i];
                const float speed = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                out->data[i] = speed;
                gaps = gaps || !std::isfinite(speed);
            }
            if (gaps) {
                out->markMissing([](const float v) { return !std::isfinite(v); });
            }
            out->quantity = "speed";
            out->unit = field.unit;
            out->axisNames = field.axisNames;
            out->axisUnits = field.axisUnits;
            out->touch();
            return out;
        }
    }
}
