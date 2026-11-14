// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// Line integral convolution through a volume: a field of noise smeared along the lines of a
// vector field, so that every sample of the result is alike along the flow and unlike across it.
// Rendered, it shows the field's direction everywhere at once, as streaks, where streamlines show
// it only where they were seeded.
//
// For each sample of the result a line is followed from it both ways through the field (steps of
// even length, whatever the speed: the streaks show direction, not speed), and the noise met
// along it is averaged under a window that falls off toward the line's ends. A line stops where
// it leaves the box, or where the field vanishes or holds no number. The noise is white, one
// number a sample, made from the sample's index and a seed, so the same field gives the same
// volume. Averaging flattens the noise's spread, so the result is stretched back over 0 to 1
// around its mean.
//
// The result is a Volume3D over the field's box, to be drawn by itself (grey streaks) or as a
// volumeRender's detail volume over the field's speed (lic3d::speedVolume): colour by speed,
// streaks by direction.
//
// Cabral and Leedom, "Imaging vector fields using line integral convolution" (SIGGRAPH 1993), in
// three dimensions as Inviwo's LIC3D shows it; no Inviwo code is included.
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
        /// Samples of the result on each axis; 0 for as many as the field has. More than the
        /// field has gives finer streaks.
        Vec3i dims{0, 0, 0};
        /// Steps followed each way from a sample: the streaks' length, in steps.
        int steps = 24;
        /// A step's length, in the result's smallest sample spacing.
        float stepSize = 0.6f;
        /// A different seed gives different noise, and so different streaks along the same lines.
        uint32_t seed = 1;
        /// How much of the result's spread fills 0 to 1: this many standard deviations either
        /// side of the mean. Smaller is harsher.
        float contrast = 2.0f;
    };

    namespace detail_lic3d
    {
        /// A number from 0 to 1 for a sample's index: white noise, the same every time.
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

        /// The noise at a place given in samples (0 to dims - 1 on each axis), between its
        /// neighbours.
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
                return noise(static_cast<uint32_t>((z * dims[1] + y) * dims[0] + x), seed);
            };
            const float a = (n(x0, y0, z0) * (1 - fx) + n(x1, y0, z0) * fx) * (1 - fy) + (n(x0, y1, z0) * (1 - fx) + n(x1, y1, z0) * fx) * fy;
            const float b = (n(x0, y0, z1) * (1 - fx) + n(x1, y0, z1) * fx) * (1 - fy) + (n(x0, y1, z1) * (1 - fx) + n(x1, y1, z1) * fx) * fy;
            return a * (1 - fz) + b * fz;
        }
    }

    namespace lic3d
    {
        /// The noise the convolution smears, as a volume of its own: what a field that is zero
        /// everywhere gives.
        [[nodiscard]] inline float noise(const Vec3i& dims, const int x, const int y, const int z, const uint32_t seed = 1)
        {
            return detail_lic3d::noise(static_cast<uint32_t>((z * dims[1] + y) * dims[0] + x), seed);
        }

        /// The line integral convolution of `field`; null for a field that is not valid, or
        /// options that ask for nothing (a dimension below 2 on a result given by hand).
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

            // Where a place in the box falls among the result's samples.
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
            // The field's direction at a place: false where it vanishes or holds no number.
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
                        // A midpoint step along the direction alone.
                        Vec3f d0, d1;
                        if (!direction(p, d0)) break;
                        const Vec3f mid{p[0] + way * 0.5f * h * d0[0], p[1] + way * 0.5f * h * d0[1], p[2] + way * 0.5f * h * d0[2]};
                        if (!inside(mid) || !direction(mid, d1)) break;
                        p = {p[0] + way * h * d1[0], p[1] + way * h * d1[1], p[2] + way * h * d1[2]};
                        if (!inside(p)) break;
                        // A window falling to nothing a step past the last.
                        const float w = 0.5f * (1.0f + std::cos(3.14159265f * static_cast<float>(s) / static_cast<float>(steps + 1)));
                        sum += w * noiseAtWorld(p);
                        weight += w;
                    }
                }
                out->data[i] = sum / weight;
            }, 2048);

            // Back over 0 to 1: averaging drew every sample toward the noise's mean.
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

        /// The field's speed at each of its samples, as a volume over its box: what to colour a
        /// LIC by. Its quantity is "speed", its unit the field's. Null for a field that is not
        /// valid.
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
