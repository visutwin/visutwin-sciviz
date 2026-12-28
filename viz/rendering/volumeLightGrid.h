// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// How much of a light reaches each part of a volume, for volumetric shadows. The volume's look is
// resampled to a coarse grid of extinction over its box (volumeExtinctionGrid), and from each cell a
// ray is followed to the light through it (lightTransmittance). Made on the CPU, and only when
// the look, the volume or a light changes: moving the camera costs nothing.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "../algorithms/parallel.h"
#include "../types/gridHelpers3d.h"
#include "../types/vectorTypes.h"
#include "../volume.h"

namespace vis
{
    /// One volume as the raymarch shader draws it.
    struct VolumeAbsorption
    {
        const Volume3D* volume = nullptr;
        float windowMin = 0.0f, windowMax = 1.0f;
        float density = 1.0f;                   ///< Opacity per unit of distance at the window's top.
        float threshold = 0.0f;
        std::span<const float> transferTable;   ///< rgba entries: opacity is their alpha. Empty: the ramp.
        std::span<const float> gradientTable;   ///< Factors over 0..gradientMax. Empty: none.
        float gradientMax = 1.0f;
        bool isosurface = false;
        float isovalue = 0.0f;
        float isoAlpha = 1.0f;
    };

    /// A volume that thins the others' opacity (VolumeRender's detail volume).
    struct VolumeThinning
    {
        const Volume3D* volume = nullptr;
        float windowMin = 0.0f, windowMax = 1.0f;
        float strength = 0.0f;
    };

    /// Values at the middles of cells over a box.
    struct ExtinctionGrid
    {
        Vec3i cells{1, 1, 1};
        std::vector<float> extinction;      ///< Per unit of distance; x fastest.

        [[nodiscard]] bool empty() const
        {
            return std::all_of(extinction.begin(), extinction.end(), [](const float e) { return !(e > 0.0f); });
        }

        /// At fractions of the box; 0 outside it.
        [[nodiscard]] float at(const Vec3f& f) const
        {
            float result = 0.0f;
            int low[3];
            float t[3];
            for (size_t a = 0; a < 3; ++a) {
                if (!(f[a] >= 0.0f && f[a] <= 1.0f)) return 0.0f;
                const float p = std::clamp(f[a] * static_cast<float>(cells[a]) - 0.5f, 0.0f, static_cast<float>(cells[a] - 1));
                low[a] = std::min(static_cast<int>(p), std::max(cells[a] - 2, 0));
                t[a] = p - static_cast<float>(low[a]);
            }
            for (int c = 0; c < 8; ++c) {
                size_t i = 0;
                float weight = 1.0f;
                for (size_t a = 3; a-- > 0;) {
                    const bool high = (c >> a) & 1;
                    weight *= high ? t[a] : 1.0f - t[a];
                    i = i * static_cast<size_t>(cells[a]) + static_cast<size_t>(std::min(low[a] + (high ? 1 : 0), cells[a] - 1));
                }
                if (weight > 0.0f) result += weight * extinction[i];
            }
            return result;
        }
    };

    namespace detail_lightGrid
    {
        /// The volume at fractions of its box; false where it touches a missing sample.
        inline bool sample(const Volume3D& volume, const Vec3f& f, float& value)
        {
            int low[3];
            float t[3];
            for (size_t a = 0; a < 3; ++a) {
                const float p = std::clamp(f[a], 0.0f, 1.0f) * static_cast<float>(volume.dims[a] - 1);
                low[a] = std::min(static_cast<int>(p), std::max(volume.dims[a] - 2, 0));
                t[a] = p - static_cast<float>(low[a]);
            }
            value = 0.0f;
            for (int c = 0; c < 8; ++c) {
                const bool x = c & 1, y = c & 2, z = c & 4;
                const float weight = (x ? t[0] : 1.0f - t[0]) * (y ? t[1] : 1.0f - t[1]) * (z ? t[2] : 1.0f - t[2]);
                if (weight <= 0.0f) continue;
                const size_t i = volume.index(low[0] + x, low[1] + y, low[2] + z);
                if (volume.isMissing(i) || !std::isfinite(volume.data[i])) return false;
                value += weight * volume.data[i];
            }
            return true;
        }

        /// Entry i of the table stands for i / (entries - 1).
        inline float lookup(const std::span<const float> table, const size_t stride, const size_t channel, const float s)
        {
            const size_t entries = table.size() / stride;
            const float p = std::clamp(s, 0.0f, 1.0f) * static_cast<float>(entries - 1);
            const size_t i = std::min(static_cast<size_t>(p), entries - 1);
            const size_t next = std::min(i + 1, entries - 1);
            const float t = p - static_cast<float>(i);
            return table[i * stride + channel] * (1.0f - t) + table[next * stride + channel] * t;
        }

        inline float gradientLength(const Volume3D& volume, const Vec3f& f)
        {
            float sum = 0.0f;
            for (size_t a = 0; a < 3; ++a) {
                const float h = 1.0f / static_cast<float>(std::max(volume.dims[a] - 1, 1));
                Vec3f lo = f, hi = f;
                lo[a] -= h;
                hi[a] += h;
                float below = 0.0f, above = 0.0f;
                if (!sample(volume, lo, below) || !sample(volume, hi, above)) return 0.0f;
                const float slope = (above - below) / (2.0f * h * std::max(volume.domain.max[a] - volume.domain.min[a], 1.0e-20f));
                sum += slope * slope;
            }
            return std::sqrt(sum);
        }

        inline float opacityAt(const VolumeAbsorption& look, const Vec3f& f, const float value)
        {
            const float s = std::clamp((value - look.windowMin) / std::max(look.windowMax - look.windowMin, 1.0e-20f), 0.0f, 1.0f);
            float opacity = look.transferTable.empty()
                ? look.density * std::max(s - look.threshold, 0.0f) / (1.0f - look.threshold)
                : look.density * lookup(look.transferTable, 4, 3, s);
            if (opacity > 0.0f && !look.gradientTable.empty()) {
                opacity *= lookup(look.gradientTable, 1, 0, gradientLength(*look.volume, f) / std::max(look.gradientMax, 1.0e-30f));
            }
            return opacity;
        }
    }

    /// Cells for a box of `size`: `resolution` along its longest side, cubes as far as they can be.
    [[nodiscard]] inline Vec3i lightGridCells(const Vec3f& size, const int resolution)
    {
        const float longest = std::max({size[0], size[1], size[2], 1.0e-20f});
        Vec3i cells{1, 1, 1};
        for (size_t a = 0; a < 3; ++a) {
            cells[a] = std::clamp(static_cast<int>(std::ceil(size[a] / longest * static_cast<float>(resolution))), 1, resolution);
        }
        return cells;
    }

    /// The extinction of the volumes drawn together over the first one's box: opacities add, and
    /// where the first has no data nothing is drawn. An isosurface is a layer one cell thick.
    /// Nothing outside [clipMin, clipMax] (fractions of the box) counts. `worldScale` is the length
    /// one unit of the volume's coordinates has along each axis where distances are measured.
    [[nodiscard]] inline ExtinctionGrid volumeExtinctionGrid(const std::span<const VolumeAbsorption> looks, const VolumeThinning& detail,
        const Vec3i& cells, const Vec3f& clipMin, const Vec3f& clipMax, const Vec3f& worldScale = {1.0f, 1.0f, 1.0f})
    {
        using namespace detail_lightGrid;
        ExtinctionGrid grid;
        grid.cells = cells;
        const size_t nx = static_cast<size_t>(cells[0]), ny = static_cast<size_t>(cells[1]), nz = static_cast<size_t>(cells[2]);
        grid.extinction.assign(nx * ny * nz, 0.0f);
        if (looks.empty() || !looks[0].volume || !looks[0].volume->valid()) {
            return grid;
        }
        const auto inside = [&](const Vec3f& f) {
            for (size_t a = 0; a < 3; ++a) {
                if (f[a] < clipMin[a] || f[a] > clipMax[a]) return false;
            }
            return true;
        };
        const Domain3D& box = looks[0].volume->domain;
        float thickness = 1.0e30f;
        for (size_t a = 0; a < 3; ++a) {
            const float side = (box.max[a] - box.min[a]) * worldScale[a] / static_cast<float>(cells[a]);
            if (side > 0.0f) thickness = std::min(thickness, side);
        }
        parallelFor(nz, [&](const size_t z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    const auto place = [&](const int c, const float low, const float high) {
                        return Vec3f{(static_cast<float>(x) + (c & 1 ? high : low)) / static_cast<float>(nx),
                            (static_cast<float>(y) + (c & 2 ? high : low)) / static_cast<float>(ny),
                            (static_cast<float>(z) + (c & 4 ? high : low)) / static_cast<float>(nz)};
                    };
                    float sum = 0.0f;
                    for (int c = 0; c < 8; ++c) {
                        const Vec3f f = place(c, 0.25f, 0.75f);
                        float value = 0.0f;
                        if (!inside(f) || !sample(*looks[0].volume, f, value)) continue;
                        float opacity = opacityAt(looks[0], f, value);
                        for (const VolumeAbsorption& other : looks.subspan(1)) {
                            float v = 0.0f;
                            if (sample(*other.volume, f, v)) opacity += opacityAt(other, f, v);
                        }
                        float d = 0.0f;
                        if (opacity > 0.0f && detail.volume && detail.strength > 0.0f && sample(*detail.volume, f, d)) {
                            const float at = std::clamp((d - detail.windowMin) / std::max(detail.windowMax - detail.windowMin, 1.0e-20f), 0.0f, 1.0f);
                            opacity *= 1.0f + (at - 1.0f) * detail.strength;
                        }
                        sum += opacity;
                    }
                    float extinction = sum / 8.0f;
                    if (inside(place(0, 0.5f, 0.5f))) {
                        for (const VolumeAbsorption& look : looks) {
                            if (!look.isosurface || !(look.isoAlpha > 0.0f)) continue;
                            bool below = false, above = false;
                            for (int c = 0; c < 8; ++c) {
                                float v = 0.0f;
                                if (sample(*look.volume, place(c, 0.0f, 1.0f), v)) (v < look.isovalue ? below : above) = true;
                            }
                            if (below && above) extinction += -std::log(1.0f - std::min(look.isoAlpha, 0.999f)) / thickness;
                        }
                    }
                    grid.extinction[(z * ny + y) * nx + x] = extinction;
                }
            }
        });
        return grid;
    }

    /// A light, seen from the volume. Fractions are of the volume's box.
    struct GridLight
    {
        bool directional = true;
        /// Directional: the change of fractions over one unit of distance towards the light.
        Vec3f toLight{0.0f, 0.0f, 1.0f};
        /// Otherwise: where it is, and the length one whole box side has along each axis.
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f sideLength{1.0f, 1.0f, 1.0f};
    };

    namespace detail_lightGrid
    {
        /// exp(-optical depth) from `from` on along `direction` (fractions over a unit of distance),
        /// for at most `reach`.
        inline float transmittance(const ExtinctionGrid& grid, const Vec3f& from, const Vec3f& direction, const float reach)
        {
            // To where the ray leaves the box, in steps that cross no more than a cell.
            float leave = reach, fastest = 0.0f;
            for (size_t a = 0; a < 3; ++a) {
                if (direction[a] > 0.0f) leave = std::min(leave, (1.0f - from[a]) / direction[a]);
                if (direction[a] < 0.0f) leave = std::min(leave, -from[a] / direction[a]);
                fastest = std::max(fastest, std::abs(direction[a]) * static_cast<float>(grid.cells[a]));
            }
            if (!(leave > 0.0f) || !(fastest > 0.0f)) {
                return 1.0f;
            }
            const int steps = std::clamp(static_cast<int>(std::ceil(leave * fastest)), 1, 4096);
            const float step = leave / static_cast<float>(steps);
            float depth = 0.0f;
            for (int i = 0; i < steps && depth < 12.0f; ++i) {
                const float d = (static_cast<float>(i) + 0.5f) * step;
                depth += step * grid.at({from[0] + direction[0] * d, from[1] + direction[1] * d, from[2] + direction[2] * d});
            }
            return std::exp(-depth);
        }
    }

    /// The most lights one grid holds, a texture channel each.
    inline constexpr size_t kGridLights = 4;

    /// The part of each light (up to kGridLights) that reaches the middle of each cell: four
    /// floats for a cell, 1 for lights there are none of.
    [[nodiscard]] inline std::vector<float> lightTransmittance(const ExtinctionGrid& grid, const std::span<const GridLight> lights)
    {
        const size_t nx = static_cast<size_t>(grid.cells[0]), ny = static_cast<size_t>(grid.cells[1]), nz = static_cast<size_t>(grid.cells[2]);
        std::vector<float> out(nx * ny * nz * kGridLights, 1.0f);
        if (lights.empty() || grid.empty()) {
            return out;
        }
        parallelFor(nz, [&](const size_t z) {
            for (size_t y = 0; y < ny; ++y) {
                for (size_t x = 0; x < nx; ++x) {
                    const Vec3f from{(static_cast<float>(x) + 0.5f) / static_cast<float>(nx), (static_cast<float>(y) + 0.5f) / static_cast<float>(ny),
                        (static_cast<float>(z) + 0.5f) / static_cast<float>(nz)};
                    for (size_t l = 0; l < std::min(lights.size(), kGridLights); ++l) {
                        const GridLight& light = lights[l];
                        Vec3f direction = light.toLight;
                        float reach = 1.0e30f;
                        if (!light.directional) {
                            float squared = 0.0f;
                            for (size_t a = 0; a < 3; ++a) {
                                direction[a] = light.position[a] - from[a];
                                squared += direction[a] * direction[a] * light.sideLength[a] * light.sideLength[a];
                            }
                            reach = std::sqrt(squared);
                            for (float& d : direction) d /= std::max(reach, 1.0e-20f);
                        }
                        out[((z * ny + y) * nx + x) * kGridLights + l] = detail_lightGrid::transmittance(grid, from, direction, reach);
                    }
                }
            }
        });
        return out;
    }

    /// The shadow a volume throws from a directional light: how much of the light each texel of a
    /// `size` x `size` picture loses (0-1). `at(u, v)` gives a place behind the box, in fractions of it,
    /// for the texel's middle; `toLight` is as in GridLight.
    template <class Place>
    [[nodiscard]] std::vector<float> lightSilhouette(const ExtinctionGrid& grid, const Vec3f& toLight, const int size, const Place& at)
    {
        std::vector<float> lost(static_cast<size_t>(size) * static_cast<size_t>(size), 0.0f);
        parallelFor(static_cast<size_t>(size), [&](const size_t y) {
            for (int x = 0; x < size; ++x) {
                Vec3f from = at((static_cast<float>(x) + 0.5f) / static_cast<float>(size), (static_cast<float>(y) + 0.5f) / static_cast<float>(size));
                // To where the ray enters the box.
                float enter = 0.0f, leave = 1.0e30f;
                for (size_t a = 0; a < 3; ++a) {
                    if (std::abs(toLight[a]) < 1.0e-12f) {
                        if (from[a] < 0.0f || from[a] > 1.0f) leave = -1.0f;
                        continue;
                    }
                    const float t0 = -from[a] / toLight[a], t1 = (1.0f - from[a]) / toLight[a];
                    enter = std::max(enter, std::min(t0, t1));
                    leave = std::min(leave, std::max(t0, t1));
                }
                if (leave <= enter) continue;
                for (size_t a = 0; a < 3; ++a) from[a] = std::clamp(from[a] + toLight[a] * enter, 0.0f, 1.0f);
                lost[y * static_cast<size_t>(size) + static_cast<size_t>(x)] =
                    1.0f - detail_lightGrid::transmittance(grid, from, toLight, leave - enter);
            }
        }, 8);
        return lost;
    }
}
