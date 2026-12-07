// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "contourExtractor3d.h"

#include <deque>
#include <limits>
#include <unordered_map>

namespace vis
{
    ContourLineSet ContourExtractor3D::extractContours(
        const SliceImage2D& slice,
        const ContourParams& params)
    {
        ContourLineSet result;
        if (!slice.valid() || params.isovalues.empty()) return result;

        for (const float iso : params.isovalues) {
            auto segments = marchingSquares(slice, iso);
            auto chains = chainSegments(segments);

            for (auto& chain : chains) {
                ContourLine3D line;
                line.isovalue = iso;
                line.points = std::move(chain);

                if (line.points.size() >= 3) {
                    const Vec3f& first = line.points.front();
                    const Vec3f& last  = line.points.back();
                    const float dist = std::sqrt(
                        (first[0]-last[0])*(first[0]-last[0]) +
                        (first[1]-last[1])*(first[1]-last[1]) +
                        (first[2]-last[2])*(first[2]-last[2]));
                    if (dist < 1.0e-6f) {
                        line.closed = true;
                    }
                }

                if (!line.empty()) {
                    result.add(std::move(line));
                }
            }
        }

        return result;
    }

    ContourLineSet ContourExtractor3D::extractContours(
        const Volume3D& volume,
        const Plane3D& plane,
        const ContourParams& contourParams,
        const CuttingPlaneParams& sliceParams)
    {
        const SliceImage2D slice = CuttingPlane3D::extractSlice(
            volume, plane, sliceParams);
        return extractContours(slice, contourParams);
    }

    std::vector<IsolevelMesh> ContourExtractor3D::extractIsosurfaces(
        const Volume3D& volume,
        const ContourParams& params)
    {
        std::vector<IsolevelMesh> result;
        if (!volume.valid() || params.isovalues.empty()) return result;

        result.reserve(params.isovalues.size());
        for (const float iso : params.isovalues) {
            MarchingCubesParams mcParams;
            mcParams.isovalue = iso;
            mcParams.computeNormals = true;

            IsolevelMesh entry;
            entry.isovalue = iso;
            entry.mesh = MarchingCubes::extract(volume, mcParams);
            result.push_back(std::move(entry));
        }

        return result;
    }

    std::vector<ContourExtractor3D::Segment> ContourExtractor3D::marchingSquares(
        const SliceImage2D& slice, float iso)
    {
        std::vector<Segment> segments;
        const int nx = slice.width;
        const int ny = slice.height;

        // Edge pairs per case, -1 terminated. Corner bits: 1 = v0 (ix,iy), 2 = v1 (ix+1,iy),
        // 4 = v2 (ix,iy+1), 8 = v3 (ix+1,iy+1). Edges: 0 bottom, 1 right, 2 top, 3 left.
        // Saddles (6, 9) keep the inside corners apart unless the cell-centre average is inside.
        static constexpr int8_t edgeTable[16][5] = {
            {-1, -1, -1, -1, -1},   //  0: all outside
            { 0,  3, -1, -1, -1},   //  1: v0 inside
            { 0,  1, -1, -1, -1},   //  2: v1 inside
            { 1,  3, -1, -1, -1},   //  3: v0,v1 inside
            { 2,  3, -1, -1, -1},   //  4: v2 inside
            { 0,  2, -1, -1, -1},   //  5: v0,v2 inside
            { 0,  1,  2,  3, -1},   //  6: saddle (v1,v2 inside)
            { 1,  2, -1, -1, -1},   //  7: v0,v1,v2 inside
            { 1,  2, -1, -1, -1},   //  8: v3 inside
            { 0,  3,  1,  2, -1},   //  9: saddle (v0,v3 inside)
            { 0,  2, -1, -1, -1},   // 10: v1,v3 inside
            { 2,  3, -1, -1, -1},   // 11: v0,v1,v3 inside
            { 1,  3, -1, -1, -1},   // 12: v2,v3 inside
            { 0,  1, -1, -1, -1},   // 13: v0,v2,v3 inside
            { 0,  3, -1, -1, -1},   // 14: v1,v2,v3 inside
            {-1, -1, -1, -1, -1},   // 15: all inside
        };
        // Saddles with the inside corners joined through the cell centre: [0] for 6, [1] for 9.
        static constexpr int8_t saddleJoined[2][5] = {
            { 0,  3,  1,  2, -1},   //  6: cut off v0 and v3
            { 0,  1,  2,  3, -1},   //  9: cut off v1 and v2
        };

        for (int iy = 0; iy < ny - 1; ++iy) {
            for (int ix = 0; ix < nx - 1; ++ix) {
                const float v0 = slice.at(ix,     iy);
                const float v1 = slice.at(ix + 1, iy);
                const float v2 = slice.at(ix,     iy + 1);
                const float v3 = slice.at(ix + 1, iy + 1);

                const Vec3f& p0 = slice.posAt(ix,     iy);
                const Vec3f& p1 = slice.posAt(ix + 1, iy);
                const Vec3f& p2 = slice.posAt(ix,     iy + 1);
                const Vec3f& p3 = slice.posAt(ix + 1, iy + 1);

                int config = 0;
                if (v0 >= iso) config |= 1;
                if (v1 >= iso) config |= 2;
                if (v2 >= iso) config |= 4;
                if (v3 >= iso) config |= 8;

                if (config == 0 || config == 15) continue;

                Vec3f edgePts[4];
                edgePts[0] = lerpEdge(p0, p1, v0, v1, iso);  // bottom
                edgePts[1] = lerpEdge(p1, p3, v1, v3, iso);  // right
                edgePts[2] = lerpEdge(p2, p3, v2, v3, iso);  // top
                edgePts[3] = lerpEdge(p0, p2, v0, v2, iso);  // left

                const int8_t* entry = edgeTable[config];
                if ((config == 6 || config == 9) && 0.25f * (v0 + v1 + v2 + v3) >= iso) {
                    entry = saddleJoined[config == 6 ? 0 : 1];
                }
                for (int k = 0; k < 5; k += 2) {
                    if (entry[k] < 0) break;
                    segments.push_back({edgePts[entry[k]], edgePts[entry[k + 1]]});
                }
            }
        }

        return segments;
    }

    Vec3f ContourExtractor3D::lerpEdge(
        const Vec3f& p0, const Vec3f& p1,
        float v0, float v1, float iso)
    {
        const float denom = v1 - v0;
        const float t = (std::abs(denom) > 1.0e-10f)
                      ? std::clamp((iso - v0) / denom, 0.0f, 1.0f)
                      : 0.5f;
        return {
            p0[0] + t * (p1[0] - p0[0]),
            p0[1] + t * (p1[1] - p0[1]),
            p0[2] + t * (p1[2] - p0[2])
        };
    }

    std::vector<std::vector<Vec3f>> ContourExtractor3D::chainSegments(
        const std::vector<Segment>& segments)
    {
        if (segments.empty()) return {};

        constexpr float eps2 = 1.0e-10f;  // squared distance tolerance

        auto dist2 = [](const Vec3f& a, const Vec3f& b) -> float {
            const float dx = a[0]-b[0], dy = a[1]-b[1], dz = a[2]-b[2];
            return dx*dx + dy*dy + dz*dz;
        };

        // Endpoints bucketed on a grid coarser than the tolerance: a match lies in the 27 cells
        // around the query. Slots are 2 * segment + end, in ascending order per cell.
        static constexpr double cellSize = 1.0e-4;
        static constexpr double cellLimit = 4.0e18;   // keeps far-off coordinates inside int64
        auto cellOf = [](const float v) {
            return static_cast<int64_t>(std::clamp(std::floor(static_cast<double>(v) / cellSize), -cellLimit, cellLimit));
        };
        auto keyOf = [](const int64_t x, const int64_t y, const int64_t z) {
            uint64_t h = static_cast<uint64_t>(x) * 0x9E3779B97F4A7C15ull;
            h = (h ^ (h >> 32)) + static_cast<uint64_t>(y) * 0xC2B2AE3D27D4EB4Full;
            h = (h ^ (h >> 29)) + static_cast<uint64_t>(z) * 0x165667B19E3779F9ull;
            return h ^ (h >> 31);
        };
        auto finite = [](const Vec3f& p) {
            return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
        };
        auto endpoint = [&](const size_t slot) -> const Vec3f& {
            return (slot & 1) ? segments[slot / 2].b : segments[slot / 2].a;
        };

        std::unordered_map<uint64_t, std::vector<size_t>> buckets;
        buckets.reserve(segments.size() * 2);
        for (size_t slot = 0; slot < segments.size() * 2; ++slot) {
            const Vec3f& p = endpoint(slot);
            if (finite(p)) {   // a non-finite point matches nothing
                buckets[keyOf(cellOf(p[0]), cellOf(p[1]), cellOf(p[2]))].push_back(slot);
            }
        }

        std::vector<bool> used(segments.size(), false);
        constexpr size_t none = std::numeric_limits<size_t>::max();

        // The lowest unused segment with an end at `p`, as the linear scan would find it.
        auto findAt = [&](const Vec3f& p) {
            size_t best = none;
            if (!finite(p)) return best;
            const int64_t cx = cellOf(p[0]), cy = cellOf(p[1]), cz = cellOf(p[2]);
            for (int64_t dz = -1; dz <= 1; ++dz) {
                for (int64_t dy = -1; dy <= 1; ++dy) {
                    for (int64_t dx = -1; dx <= 1; ++dx) {
                        const auto it = buckets.find(keyOf(cx + dx, cy + dy, cz + dz));
                        if (it == buckets.end()) continue;
                        for (const size_t slot : it->second) {
                            const size_t j = slot / 2;
                            if (j >= best) break;   // ascending: nothing lower follows
                            if (!used[j] && dist2(p, endpoint(slot)) < eps2) {
                                best = j;
                                break;
                            }
                        }
                    }
                }
            }
            return best;
        };

        std::vector<std::vector<Vec3f>> chains;

        for (size_t startIdx = 0; startIdx < segments.size(); ++startIdx) {
            if (used[startIdx]) continue;

            used[startIdx] = true;
            std::deque<Vec3f> chain;
            chain.push_back(segments[startIdx].a);
            chain.push_back(segments[startIdx].b);

            // Grow forward from chain.back()
            for (size_t j; (j = findAt(chain.back())) != none;) {
                const Vec3f tail = chain.back();
                chain.push_back(dist2(tail, segments[j].a) < eps2 ? segments[j].b : segments[j].a);
                used[j] = true;
            }

            // Grow backward from chain.front()
            for (size_t j; (j = findAt(chain.front())) != none;) {
                const Vec3f head = chain.front();
                chain.push_front(dist2(head, segments[j].b) < eps2 ? segments[j].a : segments[j].b);
                used[j] = true;
            }

            chains.emplace_back(chain.begin(), chain.end());
        }

        return chains;
    }
} // namespace vis
