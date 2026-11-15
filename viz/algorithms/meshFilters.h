// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// Filters over a triangle surface (IsosurfaceMesh, what the isosurface extractors give):
//
//   weldVertices          one vertex for each position (marching cubes repeats them)
//   meshRegions           the connected pieces, largest first; keepLargestRegions,
//                         keepRegionNearest and dropSmallRegions pick among them
//   clipMesh              the part on a plane's normal side, optionally capped where it was cut
//   clipMeshByScalar      the part where a value at the vertices is above (or below) a threshold
//   smoothMesh            Taubin's lambda|mu smoothing, which does not shrink the surface
//   decimateMesh          fewer triangles, by quadric-error edge collapses
//   computeVertexNormals  area-weighted normals from the triangles
//
// None of them needs the mesh welded: vertices at the same position are taken as one (their
// "class") wherever what a filter does depends on which triangles meet. Clipping and decimation
// weld a mesh that shares no vertices (marching cubes') first.
//
// They follow the corresponding VTK filters in what they do (vtkConnectivityFilter,
// vtkClipPolyData, vtkWindowedSincPolyDataFilter, vtkQuadricDecimation); no VTK code is included.
// The smoothing is Taubin, "A signal processing approach to fair surface design" (SIGGRAPH 1995);
// the decimation Garland & Heckbert, "Surface simplification using quadric error metrics"
// (SIGGRAPH 1997); the cap's triangulation is ear clipping with the hole bridging of Mapbox's
// earcut (ISC licence), after Eberly and Held.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <span>
#include <unordered_map>
#include <vector>

#include "cuttingPlane3d.h"   // Plane3D
#include "marchingCubes.h"    // IsosurfaceMesh
#include "../types/gridHelpers3d.h"

namespace vis
{
    namespace detail_mesh
    {
        using namespace vecmath;

        /// The class of every vertex: vertices at one position share one, numbered from 0 in
        /// the order they first appear.
        struct Classes
        {
            std::vector<uint32_t> of;
            uint32_t count = 0;
        };

        /// A position by its bits (-0 as 0).
        struct PositionKey
        {
            uint32_t x, y, z;
            bool operator==(const PositionKey&) const = default;
        };
        struct PositionHash
        {
            size_t operator()(const PositionKey& k) const
            {
                uint64_t h = k.x * 0x9E3779B97F4A7C15ull;
                h ^= (k.y + 0x7F4A7C15ull) * 0xC2B2AE3D27D4EB4Full + (h << 6) + (h >> 2);
                h ^= (k.z + 0x165667B1ull) * 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
                return static_cast<size_t>(h);
            }
        };

        /// Whether no vertex is shared between triangles (what marching cubes gives).
        inline bool isSoup(const IsosurfaceMesh& mesh) { return !mesh.indices.empty() && mesh.vertices.size() == mesh.indices.size(); }

        /// "At one position" is exactly there for a mesh that shares vertices: where two of its
        /// vertices are apart at all, the extractor meant two (flying edges puts several within
        /// a hair of a grid point the surface passes through, and taking them for one would
        /// pinch the surface). In a triangle soup it is within a few units in the last place:
        /// marching cubes computes a vertex on a shared edge once for each cell around it, and
        /// the results differ in their last bits. Those are binned in a grid of cells eight
        /// tolerances wide; one near a cell's wall is looked for in the cells across it too.
        inline Classes positionClasses(const IsosurfaceMesh& mesh)
        {
            if (!isSoup(mesh)) {
                Classes exact;
                exact.of.resize(mesh.vertices.size());
                std::unordered_map<PositionKey, uint32_t, PositionHash> seen;
                seen.reserve(mesh.vertices.size());
                for (size_t i = 0; i < mesh.vertices.size(); ++i) {
                    const Vec3f& p = mesh.vertices[i].position;
                    const Vec3f q{p[0] + 0.0f, p[1] + 0.0f, p[2] + 0.0f};   // -0 + 0 is +0
                    PositionKey k{};
                    std::memcpy(&k, q.data(), sizeof(k));
                    const auto [it, added] = seen.try_emplace(k, exact.count);
                    if (added) {
                        ++exact.count;
                    }
                    exact.of[i] = it->second;
                }
                return exact;
            }
            Classes c;
            const size_t n = mesh.vertices.size();
            c.of.resize(n);
            if (n == 0) {
                return c;
            }
            Vec3f lo = mesh.vertices[0].position, hi = lo;
            for (const auto& v : mesh.vertices) {
                for (size_t a = 0; a < 3; ++a) {
                    lo[a] = std::min(lo[a], v.position[a]);
                    hi[a] = std::max(hi[a], v.position[a]);
                }
            }
            // A few units in the last place of the largest coordinate.
            double largest = 0.0;
            for (size_t a = 0; a < 3; ++a) {
                largest = std::max({largest, std::abs(double(lo[a])), std::abs(double(hi[a]))});
            }
            const double tolerance = std::max(5.0e-7 * largest, 1.0e-30);
            const double cell = 8.0 * tolerance;
            auto key = [](const int64_t x, const int64_t y, const int64_t z) {
                return (static_cast<uint64_t>(x) * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(y) * 0xC2B2AE3D27D4EB4Full) ^
                       (static_cast<uint64_t>(z) * 0x165667B19E3779F9ull);
            };
            std::unordered_map<uint64_t, uint32_t> head;   // a cell's first representative
            head.reserve(n);
            std::vector<uint32_t> representative;          // of each class: a vertex
            std::vector<uint32_t> nextInCell;              // of each class: the next in its cell
            for (size_t i = 0; i < n; ++i) {
                const Vec3f& p = mesh.vertices[i].position;
                std::array<int64_t, 3> at{};
                std::array<std::array<int64_t, 2>, 3> range{};
                for (size_t a = 0; a < 3; ++a) {
                    const double g = (double(p[a]) - double(lo[a])) / cell;
                    at[a] = static_cast<int64_t>(std::floor(g));
                    const double f = (g - std::floor(g)) * cell;
                    range[a] = {f < tolerance ? at[a] - 1 : at[a], cell - f < tolerance ? at[a] + 1 : at[a]};
                }
                uint32_t found = UINT32_MAX;
                for (int64_t z = range[2][0]; z <= range[2][1] && found == UINT32_MAX; ++z) {
                    for (int64_t y = range[1][0]; y <= range[1][1] && found == UINT32_MAX; ++y) {
                        for (int64_t x = range[0][0]; x <= range[0][1] && found == UINT32_MAX; ++x) {
                            const auto it = head.find(key(x, y, z));
                            for (uint32_t k = it == head.end() ? UINT32_MAX : it->second; k != UINT32_MAX; k = nextInCell[k]) {
                                const Vec3f& q = mesh.vertices[representative[k]].position;
                                if (std::abs(double(q[0]) - p[0]) <= tolerance && std::abs(double(q[1]) - p[1]) <= tolerance &&
                                    std::abs(double(q[2]) - p[2]) <= tolerance) {
                                    found = k;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (found == UINT32_MAX) {
                    found = c.count++;
                    representative.push_back(static_cast<uint32_t>(i));
                    const auto [it, added] = head.try_emplace(key(at[0], at[1], at[2]), found);
                    nextInCell.push_back(added ? UINT32_MAX : it->second);
                    it->second = found;
                }
                c.of[i] = found;
            }
            return c;
        }

        inline uint64_t edgeKey(const uint32_t a, const uint32_t b)
        {
            return a < b ? (uint64_t{a} << 32 | b) : (uint64_t{b} << 32 | a);
        }

        /// The triangles `keep(t)` says to keep, with the vertices they use.
        template <class Keep>
        IsosurfaceMesh keepTriangles(const IsosurfaceMesh& mesh, Keep&& keep)
        {
            IsosurfaceMesh out;
            std::vector<uint32_t> remap(mesh.vertices.size(), UINT32_MAX);
            for (size_t t = 0; t < mesh.triangleCount(); ++t) {
                if (!keep(t)) {
                    continue;
                }
                for (int k = 0; k < 3; ++k) {
                    const uint32_t v = mesh.indices[t * 3 + size_t(k)];
                    if (remap[v] == UINT32_MAX) {
                        remap[v] = static_cast<uint32_t>(out.vertices.size());
                        out.vertices.push_back(mesh.vertices[v]);
                    }
                    out.indices.push_back(remap[v]);
                }
            }
            return out;
        }
    }

    // ── Normals and welding ─────────────────────────────────────────────

    /// Gives every vertex the area-weighted normal of the triangles around its position (the
    /// way their fronts face).
    inline void computeVertexNormals(IsosurfaceMesh& mesh)
    {
        using namespace detail_mesh;
        const Classes classes = positionClasses(mesh);
        std::vector<Vec3f> sum(classes.count, Vec3f{0, 0, 0});
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const uint32_t a = mesh.indices[t], b = mesh.indices[t + 1], c = mesh.indices[t + 2];
            const Vec3f n = cross(sub(mesh.vertices[b].position, mesh.vertices[a].position),
                sub(mesh.vertices[c].position, mesh.vertices[a].position));
            for (const uint32_t v : {a, b, c}) {
                sum[classes.of[v]] = add(sum[classes.of[v]], n);
            }
        }
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            mesh.vertices[i].normal = vecmath::normalize(sum[classes.of[i]]);
        }
    }

    /// The mesh with one vertex for each position (its normal the mean of those merged), and
    /// without the triangles that have two corners at one position. Positions are matched
    /// exactly, but with a small tolerance in a mesh that shares no vertices at all (marching
    /// cubes'), whose copies of a vertex differ in their last bits.
    [[nodiscard]] inline IsosurfaceMesh weldVertices(const IsosurfaceMesh& mesh)
    {
        using namespace detail_mesh;
        const Classes classes = positionClasses(mesh);
        IsosurfaceMesh out;
        out.vertices.resize(classes.count);
        for (auto& v : out.vertices) {
            v.normal = {0, 0, 0};
        }
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            auto& v = out.vertices[classes.of[i]];
            v.position = mesh.vertices[i].position;
            v.normal = add(v.normal, mesh.vertices[i].normal);
        }
        for (auto& v : out.vertices) {
            v.normal = vecmath::normalize(v.normal);
        }
        out.indices.reserve(mesh.indices.size());
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const uint32_t a = classes.of[mesh.indices[t]], b = classes.of[mesh.indices[t + 1]],
                c = classes.of[mesh.indices[t + 2]];
            if (a != b && b != c && a != c) {
                out.indices.insert(out.indices.end(), {a, b, c});
            }
        }
        return out;
    }

    // ── Connected regions ───────────────────────────────────────────────

    /// The connected pieces of a mesh: triangles that share a vertex position are in one.
    struct MeshRegions
    {
        std::vector<uint32_t> ofTriangle;   ///< The region of each triangle.
        std::vector<uint32_t> triangles;    ///< How many triangles each region has.
        std::vector<float> area;            ///< Each region's area; largest first.

        [[nodiscard]] size_t count() const { return area.size(); }
    };

    [[nodiscard]] inline MeshRegions meshRegions(const IsosurfaceMesh& mesh)
    {
        using namespace detail_mesh;
        MeshRegions out;
        const size_t triangleCount = mesh.triangleCount();
        if (triangleCount == 0) {
            return out;
        }
        const Classes classes = positionClasses(mesh);
        std::vector<uint32_t> parent(classes.count);
        std::iota(parent.begin(), parent.end(), 0u);
        auto find = [&](uint32_t v) {
            while (parent[v] != v) {
                parent[v] = parent[parent[v]];
                v = parent[v];
            }
            return v;
        };
        for (size_t t = 0; t < triangleCount; ++t) {
            const uint32_t a = find(classes.of[mesh.indices[t * 3]]);
            for (int k = 1; k < 3; ++k) {
                const uint32_t b = find(classes.of[mesh.indices[t * 3 + size_t(k)]]);
                if (a != b) {
                    parent[b] = a;
                }
            }
        }
        // Number the roots, sum the areas, then renumber by area.
        std::vector<uint32_t> regionOfRoot(classes.count, UINT32_MAX);
        std::vector<double> area;
        std::vector<uint32_t> counts;
        out.ofTriangle.resize(triangleCount);
        for (size_t t = 0; t < triangleCount; ++t) {
            const uint32_t root = find(classes.of[mesh.indices[t * 3]]);
            if (regionOfRoot[root] == UINT32_MAX) {
                regionOfRoot[root] = static_cast<uint32_t>(area.size());
                area.push_back(0.0);
                counts.push_back(0);
            }
            const uint32_t r = regionOfRoot[root];
            const Vec3f& p0 = mesh.vertices[mesh.indices[t * 3]].position;
            const Vec3f& p1 = mesh.vertices[mesh.indices[t * 3 + 1]].position;
            const Vec3f& p2 = mesh.vertices[mesh.indices[t * 3 + 2]].position;
            area[r] += 0.5 * double(length(cross(sub(p1, p0), sub(p2, p0))));
            ++counts[r];
            out.ofTriangle[t] = r;
        }
        std::vector<uint32_t> order(area.size());
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](const uint32_t a, const uint32_t b) { return area[a] > area[b]; });
        std::vector<uint32_t> rank(area.size());
        out.area.resize(area.size());
        out.triangles.resize(area.size());
        for (uint32_t i = 0; i < order.size(); ++i) {
            rank[order[i]] = i;
            out.area[i] = static_cast<float>(area[order[i]]);
            out.triangles[i] = counts[order[i]];
        }
        for (auto& r : out.ofTriangle) {
            r = rank[r];
        }
        return out;
    }

    /// The `count` largest connected pieces (by area).
    [[nodiscard]] inline IsosurfaceMesh keepLargestRegions(const IsosurfaceMesh& mesh, const size_t count = 1)
    {
        const MeshRegions regions = meshRegions(mesh);
        return detail_mesh::keepTriangles(mesh, [&](const size_t t) { return regions.ofTriangle[t] < count; });
    }

    /// The connected piece with the vertex nearest to `point` (a seed).
    [[nodiscard]] inline IsosurfaceMesh keepRegionNearest(const IsosurfaceMesh& mesh, const Vec3f& point)
    {
        using namespace detail_mesh;
        const MeshRegions regions = meshRegions(mesh);
        uint32_t wanted = 0;
        float best = std::numeric_limits<float>::infinity();
        for (size_t t = 0; t < mesh.triangleCount(); ++t) {
            for (int k = 0; k < 3; ++k) {
                const Vec3f d = sub(mesh.vertices[mesh.indices[t * 3 + size_t(k)]].position, point);
                if (const float d2 = dot(d, d); d2 < best) {
                    best = d2;
                    wanted = regions.ofTriangle[t];
                }
            }
        }
        return keepTriangles(mesh, [&](const size_t t) { return regions.ofTriangle[t] == wanted; });
    }

    /// The mesh without its connected pieces of fewer than `minTriangles` triangles (the specks
    /// of a noisy field).
    [[nodiscard]] inline IsosurfaceMesh dropSmallRegions(const IsosurfaceMesh& mesh, const size_t minTriangles)
    {
        const MeshRegions regions = meshRegions(mesh);
        return detail_mesh::keepTriangles(mesh,
            [&](const size_t t) { return regions.triangles[regions.ofTriangle[t]] >= minTriangles; });
    }

    // ── Clipping ────────────────────────────────────────────────────────

    namespace detail_mesh
    {
        /// Ear clipping of one outer ring with holes, in the plane. Points are (x, y) with an id
        /// the triangles are emitted in; the outer ring must be counter-clockwise, the holes
        /// clockwise. Quadratic in the ring's length.
        class EarClipper
        {
        public:
            /// Adds a ring (its points in order) and returns one of its nodes.
            int addRing(const std::span<const std::array<double, 2>> points, const std::span<const uint32_t> ids)
            {
                const int first = static_cast<int>(_nodes.size());
                const int n = static_cast<int>(points.size());
                for (int i = 0; i < n; ++i) {
                    _nodes.push_back({points[size_t(i)][0], points[size_t(i)][1], ids[size_t(i)],
                        first + (i + n - 1) % n, first + (i + 1) % n});
                }
                return first;
            }

            /// Joins a hole's ring into the outer one by a bridge, so that one ring is left.
            void joinHole(const int outer, const int hole)
            {
                // From the hole's leftmost point.
                int left = hole;
                for (int p = _nodes[size_t(hole)].next; p != hole; p = _nodes[size_t(p)].next) {
                    if (x(p) < x(left) || (x(p) == x(left) && y(p) < y(left))) {
                        left = p;
                    }
                }
                const int bridge = findBridge(left, outer);
                if (bridge >= 0) {
                    split(bridge, left);
                }
            }

            /// Triangulates the ring `start` is on; emit(id, id, id) for each triangle,
            /// counter-clockwise.
            template <class Emit>
            void triangulate(int start, Emit&& emit)
            {
                int ear = start;
                int stop = start;
                while (prev(ear) != next(ear)) {
                    const int a = prev(ear), c = next(ear);
                    if (isEar(ear)) {
                        emit(id(a), id(ear), id(c));
                        remove(ear);
                        ear = next(c);
                        stop = next(c);
                        continue;
                    }
                    ear = c;
                    if (ear != stop) {
                        continue;
                    }
                    // No ear in a whole turn: cut a corner anyway, so this always ends. A flat one
                    // first (points in a line, or one on another: a triangle with no area, which
                    // keeps the cap joined to every point of the cut), else the first convex one
                    // (the ring crosses itself, as a cut through a surface that does can).
                    int victim = -1;
                    int p = ear;
                    do {
                        if (area(prev(p), p, next(p)) == 0.0) {
                            victim = p;
                            break;
                        }
                        p = next(p);
                    } while (p != ear);
                    if (victim < 0) {
                        victim = ear;
                        p = ear;
                        do {
                            if (area(prev(p), p, next(p)) < 0.0) {
                                victim = p;
                                break;
                            }
                            p = next(p);
                        } while (p != ear);
                    }
                    emit(id(prev(victim)), id(victim), id(next(victim)));
                    const int after = next(victim);
                    remove(victim);
                    ear = after;
                    stop = after;
                }
            }

        private:
            struct Node
            {
                double x, y;
                uint32_t id;
                int prev, next;
            };
            std::vector<Node> _nodes;

            [[nodiscard]] double x(const int i) const { return _nodes[size_t(i)].x; }
            [[nodiscard]] double y(const int i) const { return _nodes[size_t(i)].y; }
            [[nodiscard]] uint32_t id(const int i) const { return _nodes[size_t(i)].id; }
            [[nodiscard]] int prev(const int i) const { return _nodes[size_t(i)].prev; }
            [[nodiscard]] int next(const int i) const { return _nodes[size_t(i)].next; }

            void remove(const int i)
            {
                _nodes[size_t(prev(i))].next = next(i);
                _nodes[size_t(next(i))].prev = prev(i);
            }

            /// Negative for a left turn p, q, r (a convex corner of a counter-clockwise ring).
            [[nodiscard]] double area(const int p, const int q, const int r) const
            {
                return (y(q) - y(p)) * (x(r) - x(q)) - (x(q) - x(p)) * (y(r) - y(q));
            }

            [[nodiscard]] static bool inTriangle(const double ax, const double ay, const double bx, const double by,
                const double cx, const double cy, const double px, const double py)
            {
                return (cx - px) * (ay - py) >= (ax - px) * (cy - py) && (ax - px) * (by - py) >= (bx - px) * (ay - py) &&
                       (bx - px) * (cy - py) >= (cx - px) * (by - py);
            }

            [[nodiscard]] bool isEar(const int ear) const
            {
                const int a = prev(ear), b = ear, c = next(ear);
                if (area(a, b, c) >= 0.0) {
                    return false;   // reflex or flat
                }
                const double x0 = std::min({x(a), x(b), x(c)}), x1 = std::max({x(a), x(b), x(c)});
                const double y0 = std::min({y(a), y(b), y(c)}), y1 = std::max({y(a), y(b), y(c)});
                for (int p = next(c); p != a; p = next(p)) {
                    if (x(p) >= x0 && x(p) <= x1 && y(p) >= y0 && y(p) <= y1 &&
                        inTriangle(x(a), y(a), x(b), y(b), x(c), y(c), x(p), y(p)) && area(prev(p), p, next(p)) >= 0.0) {
                        return false;
                    }
                }
                return true;
            }

            [[nodiscard]] bool locallyInside(const int a, const int b) const
            {
                return area(prev(a), a, next(a)) < 0.0 ? area(a, b, next(a)) >= 0.0 && area(a, prev(a), b) >= 0.0
                                                       : area(a, b, prev(a)) < 0.0 || area(a, next(a), b) < 0.0;
            }

            [[nodiscard]] bool sectorContainsSector(const int m, const int p) const
            {
                return area(prev(m), m, prev(p)) < 0.0 && area(next(p), m, next(m)) < 0.0;
            }

            /// The outer ring's point a hole's leftmost point can be joined to without crossing
            /// anything (after Eberly): the edge a ray to the left hits, or a point between.
            [[nodiscard]] int findBridge(const int hole, const int outer) const
            {
                const double hx = x(hole), hy = y(hole);
                double qx = -std::numeric_limits<double>::infinity();
                int m = -1;
                int p = outer;
                do {
                    const int n = next(p);
                    if (hy <= y(p) && hy >= y(n) && y(n) != y(p)) {
                        const double xi = x(p) + (hy - y(p)) * (x(n) - x(p)) / (y(n) - y(p));
                        if (xi <= hx && xi > qx) {
                            qx = xi;
                            m = x(p) < x(n) ? p : n;
                            if (xi == hx) {
                                return m;
                            }
                        }
                    }
                    p = n;
                } while (p != outer);
                if (m < 0) {
                    return -1;
                }
                const int stop = m;
                const double mx = x(m), my = y(m);
                double tanMin = std::numeric_limits<double>::infinity();
                p = m;
                do {
                    if (hx >= x(p) && x(p) >= mx && hx != x(p) &&
                        inTriangle(hy < my ? hx : qx, hy, mx, my, hy < my ? qx : hx, hy, x(p), y(p))) {
                        const double tangent = std::abs(hy - y(p)) / (hx - x(p));
                        if (locallyInside(p, hole) &&
                            (tangent < tanMin ||
                                (tangent == tanMin && (x(p) > x(m) || (x(p) == x(m) && sectorContainsSector(m, p)))))) {
                            m = p;
                            tanMin = tangent;
                        }
                    }
                    p = next(p);
                } while (p != stop);
                return m;
            }

            /// Joins two rings through a and b, which are repeated: a -> b ... -> b' -> a' -> ...
            void split(const int a, const int b)
            {
                const int a2 = static_cast<int>(_nodes.size());
                _nodes.push_back(_nodes[size_t(a)]);
                const int b2 = static_cast<int>(_nodes.size());
                _nodes.push_back(_nodes[size_t(b)]);
                const int an = next(a), bp = prev(b);
                _nodes[size_t(a)].next = b;
                _nodes[size_t(b)].prev = a;
                _nodes[size_t(a2)].next = an;
                _nodes[size_t(an)].prev = a2;
                _nodes[size_t(b2)].next = a2;
                _nodes[size_t(a2)].prev = b2;
                _nodes[size_t(bp)].next = b2;
                _nodes[size_t(b2)].prev = bp;
            }
        };

        /// A closed loop of a cut, in the plane.
        struct CutLoop
        {
            std::vector<std::array<double, 2>> points;
            std::vector<uint32_t> ids;      // the cap's vertices
            double area = 0.0;              // signed: positive counter-clockwise
            std::array<double, 4> box{};    // x0, y0, x1, y1
            int depth = 0;                  // how many other loops it lies in
            int parent = -1;                // for a hole: the outer loop it is a hole of

            [[nodiscard]] bool contains(const double px, const double py) const
            {
                if (px < box[0] || px > box[2] || py < box[1] || py > box[3]) {
                    return false;
                }
                bool in = false;
                for (size_t i = 0, j = points.size() - 1; i < points.size(); j = i++) {
                    const auto& a = points[i];
                    const auto& b = points[j];
                    if ((a[1] > py) != (b[1] > py) && px < (b[0] - a[0]) * (py - a[1]) / (b[1] - a[1]) + a[0]) {
                        in = !in;
                    }
                }
                return in;
            }
        };

        /// What a clip leaves of a mesh: the part where `level` (a value at each vertex) is not
        /// negative. onSegment(key, position, key, position) is told of each segment of the cut,
        /// its ends named by the edge (of classes) they are on.
        template <class Segment>
        IsosurfaceMesh clipByLevel(const IsosurfaceMesh& mesh, const std::span<const float> levels, const Classes& classes,
            Segment&& onSegment)
        {
            IsosurfaceMesh out;
            if (levels.size() < mesh.vertices.size()) {
                return out;
            }
            // A vertex the cut passes within a millionth of the level's range is on it: no
            // sliver is cut off beside it.
            float largest = 0.0f;
            for (const float l : levels) {
                if (std::isfinite(l)) largest = std::max(largest, std::abs(l));
            }
            std::vector<float> level(levels.begin(), levels.end());
            for (float& l : level) {
                if (std::abs(l) <= 1.0e-6f * largest) l = 0.0f;
            }
            std::vector<uint32_t> remap(mesh.vertices.size(), UINT32_MAX);
            std::unordered_map<uint64_t, uint32_t> cutVertex;   // by the pair of mesh vertices
            auto kept = [&](const uint32_t v) {
                if (remap[v] == UINT32_MAX) {
                    remap[v] = static_cast<uint32_t>(out.vertices.size());
                    out.vertices.push_back(mesh.vertices[v]);
                }
                return remap[v];
            };
            // The point where the edge from `in` (level >= 0) to `outside` (< 0) crosses zero.
            auto cut = [&](const uint32_t in, const uint32_t outside) {
                if (level[in] == 0.0f) {
                    return kept(in);   // the cut goes through the vertex itself
                }
                const uint64_t key = edgeKey(in, outside);
                if (const auto it = cutVertex.find(key); it != cutVertex.end()) {
                    return it->second;
                }
                const float t = level[in] / (level[in] - level[outside]);
                IsosurfaceVertex v;
                v.position = lerpVec(mesh.vertices[in].position, mesh.vertices[outside].position, t);
                v.normal = vecmath::normalize(lerpVec(mesh.vertices[in].normal, mesh.vertices[outside].normal, t));
                const auto id = static_cast<uint32_t>(out.vertices.size());
                out.vertices.push_back(v);
                cutVertex.emplace(key, id);
                return id;
            };
            // What names a cut point for the cap: the edge it is on, or the vertex it is.
            auto classPair = [&](const uint32_t in, const uint32_t outside) {
                return level[in] == 0.0f ? edgeKey(classes.of[in], classes.of[in]) : edgeKey(classes.of[in], classes.of[outside]);
            };
            for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
                std::array<uint32_t, 3> v{mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]};
                const int inside = (level[v[0]] >= 0.0f) + (level[v[1]] >= 0.0f) + (level[v[2]] >= 0.0f);
                if (inside == 0) {
                    continue;
                }
                if (inside == 3) {
                    out.indices.insert(out.indices.end(), {kept(v[0]), kept(v[1]), kept(v[2])});
                    continue;
                }
                if (inside == 1) {
                    // Turned so that v[0] is the one inside.
                    while (!(level[v[0]] >= 0.0f)) {
                        std::rotate(v.begin(), v.begin() + 1, v.end());
                    }
                    const uint32_t a = kept(v[0]), ab = cut(v[0], v[1]), ac = cut(v[0], v[2]);
                    if (ab == a) {
                        continue;   // only touches the kept side
                    }
                    out.indices.insert(out.indices.end(), {a, ab, ac});
                    onSegment(classPair(v[0], v[1]), out.vertices[ab].position, classPair(v[0], v[2]),
                        out.vertices[ac].position);
                } else {
                    // Turned so that v[2] is the one outside.
                    while (level[v[2]] >= 0.0f) {
                        std::rotate(v.begin(), v.begin() + 1, v.end());
                    }
                    const uint32_t a = kept(v[0]), b = kept(v[1]), bc = cut(v[1], v[2]), ca = cut(v[0], v[2]);
                    if (bc != b) {
                        out.indices.insert(out.indices.end(), {a, b, bc});
                    }
                    if (ca != a) {
                        out.indices.insert(out.indices.end(), {a, bc, ca});
                    }
                    // (With both on the cut nothing is kept, but their edge is a segment of it.)
                    onSegment(classPair(v[1], v[2]), out.vertices[bc].position, classPair(v[0], v[2]),
                        out.vertices[ca].position);
                }
            }
            return out;
        }
    }

    /// The part of a mesh where `values` (one for each vertex) is at least `threshold`, or at
    /// most it with keepAbove false; the triangles the threshold crosses are cut along it.
    [[nodiscard]] inline IsosurfaceMesh clipMeshByScalar(const IsosurfaceMesh& mesh, const std::span<const float> values,
        const float threshold, const bool keepAbove = true)
    {
        using namespace detail_mesh;
        if (values.size() < mesh.vertices.size()) {
            return {};
        }
        if (isSoup(mesh)) {
            // Welded first, each vertex with the value of the first of those it stands for.
            const Classes classes = positionClasses(mesh);
            std::vector<float> welded(classes.count);
            for (size_t i = mesh.vertices.size(); i-- > 0;) {
                welded[classes.of[i]] = values[i];
            }
            return clipMeshByScalar(weldVertices(mesh), welded, threshold, keepAbove);
        }
        std::vector<float> level(mesh.vertices.size());
        for (size_t i = 0; i < level.size(); ++i) {
            level[i] = keepAbove ? values[i] - threshold : threshold - values[i];
        }
        return clipByLevel(mesh, level, positionClasses(mesh), [](uint64_t, const Vec3f&, uint64_t, const Vec3f&) {});
    }

    /// The part of a mesh on the side of `plane` its normal points to. With `cap`, the cut is
    /// closed: the region of the plane inside the surface is filled with triangles that face
    /// against the normal (out of the kept part). A cap needs the cut to make closed loops, as
    /// that of a closed surface wound one way does (the extractors' are); where the surface has
    /// an edge of its own on the plane the cut is left open. The cap's triangulation is
    /// quadratic in the length of a loop: fast for the cuts of surfaces up to millions of
    /// triangles, slow for one loop of very many points.
    [[nodiscard]] inline IsosurfaceMesh clipMesh(const IsosurfaceMesh& input, const Plane3D& plane, const bool cap = false)
    {
        using namespace detail_mesh;
        if (isSoup(input)) {
            return clipMesh(weldVertices(input), plane, cap);
        }
        const IsosurfaceMesh& mesh = input;
        const Vec3f n = vecmath::normalize(plane.normal);
        if (length(n) == 0.0f) {
            return mesh;
        }
        std::vector<float> level(mesh.vertices.size());
        for (size_t i = 0; i < level.size(); ++i) {
            level[i] = dot(sub(mesh.vertices[i].position, plane.point), n);
        }
        const Classes classes = positionClasses(mesh);

        // The cut's points (one for each crossed edge, by the classes of its ends) and its
        // segments, each directed as the kept triangle it bounds goes round.
        std::vector<Vec3f> points;
        std::vector<std::array<uint32_t, 2>> segments;
        std::unordered_map<uint64_t, uint32_t> pointOf;
        auto point = [&](const uint64_t key, const Vec3f& position) {
            const auto [it, added] = pointOf.try_emplace(key, static_cast<uint32_t>(points.size()));
            if (added) {
                points.push_back(position);
            }
            return it->second;
        };
        IsosurfaceMesh out = clipByLevel(mesh, level, classes,
            [&](const uint64_t keyA, const Vec3f& pa, const uint64_t keyB, const Vec3f& pb) {
                if (!cap) {
                    return;
                }
                const uint32_t a = point(keyA, pa), b = point(keyB, pb);
                if (a != b) {
                    segments.push_back({a, b});
                }
            });
        if (!cap || segments.empty()) {
            return out;
        }

        // A frame on the plane: u x v = n.
        const Vec3f helper = std::abs(n[0]) < 0.9f ? Vec3f{1, 0, 0} : Vec3f{0, 1, 0};
        const Vec3f u = vecmath::normalize(cross(helper, n));
        const Vec3f v = cross(n, u);

        // Walk the closed loops along the segments. Where several leave a point (the surface
        // touches itself there) any unused one is taken: the loops then touch at that point,
        // which the triangulation bears. A walk that cannot go on (an open cut) is dropped.
        std::vector<uint32_t> first(points.size() + 1, 0);
        for (const auto& segment : segments) {
            ++first[segment[0] + 1];
        }
        std::partial_sum(first.begin(), first.end(), first.begin());
        std::vector<uint32_t> leaving(segments.size());
        {
            std::vector<uint32_t> fill(first.begin(), first.end() - 1);
            for (uint32_t i = 0; i < segments.size(); ++i) {
                leaving[fill[segments[i][0]]++] = i;
            }
        }
        std::vector<CutLoop> loops;
        std::vector<uint8_t> used(segments.size(), 0);
        for (uint32_t s = 0; s < segments.size(); ++s) {
            if (used[s]) {
                continue;
            }
            std::vector<uint32_t> ring;
            const uint32_t start = segments[s][0];
            uint32_t segment = s;
            bool closed = false;
            while (true) {
                used[segment] = 1;
                ring.push_back(segments[segment][0]);
                const uint32_t at = segments[segment][1];
                if (at == start) {
                    closed = true;
                    break;
                }
                uint32_t next = UINT32_MAX;
                for (uint32_t k = first[at]; k < first[at + 1]; ++k) {
                    if (!used[leaving[k]]) {
                        next = leaving[k];
                        break;
                    }
                }
                if (next == UINT32_MAX) {
                    break;
                }
                segment = next;
            }
            if (!closed || ring.size() < 3) {
                continue;
            }
            CutLoop loop;
            loop.box = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
            for (const uint32_t i : ring) {
                const Vec3f d = sub(points[i], plane.point);
                const std::array<double, 2> xy{double(dot(d, u)), double(dot(d, v))};
                loop.points.push_back(xy);
                loop.box = {std::min(loop.box[0], xy[0]), std::min(loop.box[1], xy[1]), std::max(loop.box[2], xy[0]),
                    std::max(loop.box[3], xy[1])};
                IsosurfaceVertex vertex;
                vertex.position = points[i];
                vertex.normal = scale(n, -1.0f);
                loop.ids.push_back(static_cast<uint32_t>(out.vertices.size()));
                out.vertices.push_back(vertex);
            }
            for (size_t i = 0, j = loop.points.size() - 1; i < loop.points.size(); j = i++) {
                loop.area += loop.points[j][0] * loop.points[i][1] - loop.points[i][0] * loop.points[j][1];
            }
            loop.area *= 0.5;
            loops.push_back(std::move(loop));
        }

        // A loop inside an even number of others bounds a filled region; inside an odd number,
        // a hole of the smallest loop around it. That needs no assumption on how the surface is
        // wound.
        for (size_t i = 0; i < loops.size(); ++i) {
            // A point of the loop that is not on another loop: any, the loops being disjoint.
            const auto& probe = loops[i].points[0];
            double parentArea = std::numeric_limits<double>::infinity();
            for (size_t j = 0; j < loops.size(); ++j) {
                if (j != i && loops[j].contains(probe[0], probe[1])) {
                    ++loops[i].depth;
                    if (std::abs(loops[j].area) < parentArea) {
                        parentArea = std::abs(loops[j].area);
                        loops[i].parent = static_cast<int>(j);
                    }
                }
            }
        }
        auto oriented = [](CutLoop& loop, const bool counterClockwise) {
            if ((loop.area > 0.0) != counterClockwise) {
                std::reverse(loop.points.begin(), loop.points.end());
                std::reverse(loop.ids.begin(), loop.ids.end());
                loop.area = -loop.area;
            }
        };
        for (size_t i = 0; i < loops.size(); ++i) {
            if (loops[i].depth % 2 != 0) {
                continue;
            }
            EarClipper clipper;
            oriented(loops[i], true);
            const int outer = clipper.addRing(loops[i].points, loops[i].ids);
            // Holes from the left, as the bridging wants them.
            std::vector<size_t> holes;
            for (size_t j = 0; j < loops.size(); ++j) {
                if (loops[j].depth % 2 == 1 && loops[j].parent == static_cast<int>(i)) {
                    holes.push_back(j);
                }
            }
            std::sort(holes.begin(), holes.end(), [&](const size_t a, const size_t b) { return loops[a].box[0] < loops[b].box[0]; });
            for (const size_t j : holes) {
                oriented(loops[j], false);
                clipper.joinHole(outer, clipper.addRing(loops[j].points, loops[j].ids));
            }
            // Counter-clockwise about n is facing along n; the cap faces against it.
            clipper.triangulate(outer, [&](const uint32_t a, const uint32_t b, const uint32_t c) {
                out.indices.insert(out.indices.end(), {a, c, b});
            });
        }
        return out;
    }

    // ── Smoothing ───────────────────────────────────────────────────────

    struct MeshSmoothParams
    {
        /// Passes, each a shrinking step and an inflating one. More smooth more.
        int iterations = 20;
        /// What is kept: detail coarser than this (a spatial frequency, 0 to 2) stays, finer is
        /// smoothed away. Lower smooths more for each pass. Taubin's k_PB.
        float passBand = 0.1f;
        /// The shrinking step's size, 0 to 1.
        float lambda = 0.5f;
        /// Vertices on an open edge slide along it; off, they stay where they are.
        bool smoothBoundary = true;
    };

    /// Smooths a mesh in place (Taubin's lambda|mu): each pass moves every vertex toward the
    /// mean of its neighbours, then away from it a little further, which takes out the fine
    /// roughness (a marching-cubes surface's steps) without the shrinking plain averaging gives.
    /// The triangles stay as they are; the normals are recomputed.
    inline void smoothMesh(IsosurfaceMesh& mesh, const MeshSmoothParams& params = MeshSmoothParams{})
    {
        using namespace detail_mesh;
        if (mesh.indices.size() < 3 || params.iterations < 1) {
            return;
        }
        const Classes classes = positionClasses(mesh);
        // Every edge once for each triangle on it, sorted: an edge seen once is an open one.
        std::vector<uint64_t> edges;
        edges.reserve(mesh.indices.size());
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const uint32_t a = classes.of[mesh.indices[t]], b = classes.of[mesh.indices[t + 1]], c = classes.of[mesh.indices[t + 2]];
            if (a != b && b != c && a != c) {   // not a triangle with no area
                edges.insert(edges.end(), {edgeKey(a, b), edgeKey(b, c), edgeKey(c, a)});
            }
        }
        std::sort(edges.begin(), edges.end());
        std::vector<uint8_t> onBoundary(classes.count, 0);
        std::vector<std::pair<uint64_t, bool>> unique;   // the edge, and whether it is open
        for (size_t i = 0; i < edges.size();) {
            size_t j = i;
            while (j < edges.size() && edges[j] == edges[i]) {
                ++j;
            }
            const bool open = j - i == 1;
            unique.emplace_back(edges[i], open);
            if (open) {
                onBoundary[edges[i] >> 32] = 1;
                onBoundary[edges[i] & 0xFFFFFFFFu] = 1;
            }
            i = j;
        }
        // Neighbours of each class: all of them inside the surface, those along the open edge
        // on it.
        std::vector<uint32_t> first(classes.count + 1, 0);
        auto linked = [&](const std::pair<uint64_t, bool>& e, const uint32_t v) { return !onBoundary[v] || e.second; };
        for (const auto& e : unique) {
            const auto a = static_cast<uint32_t>(e.first >> 32), b = static_cast<uint32_t>(e.first & 0xFFFFFFFFu);
            first[a + 1] += linked(e, a);
            first[b + 1] += linked(e, b);
        }
        std::partial_sum(first.begin(), first.end(), first.begin());
        std::vector<uint32_t> neighbours(first.back());
        std::vector<uint32_t> fill(first.begin(), first.end() - 1);
        for (const auto& e : unique) {
            const auto a = static_cast<uint32_t>(e.first >> 32), b = static_cast<uint32_t>(e.first & 0xFFFFFFFFu);
            if (linked(e, a)) neighbours[fill[a]++] = b;
            if (linked(e, b)) neighbours[fill[b]++] = a;
        }

        std::vector<Vec3f> position(classes.count), moved(classes.count);
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            position[classes.of[i]] = mesh.vertices[i].position;
        }
        const float lambda = std::clamp(params.lambda, 0.01f, 1.0f);
        const float passBand = std::clamp(params.passBand, 1.0e-3f, 1.0f / lambda - 1.0e-3f);
        const float mu = 1.0f / (passBand - 1.0f / lambda);   // negative, a little larger than lambda
        auto step = [&](const float factor) {
            parallelFor(classes.count, [&](const size_t c) {
                const uint32_t begin = first[c], end = first[c + 1];
                if (begin == end || (onBoundary[c] && !params.smoothBoundary)) {
                    moved[c] = position[c];
                    return;
                }
                Vec3f mean{0, 0, 0};
                for (uint32_t k = begin; k < end; ++k) {
                    mean = add(mean, position[neighbours[k]]);
                }
                mean = scale(mean, 1.0f / static_cast<float>(end - begin));
                moved[c] = add(position[c], scale(sub(mean, position[c]), factor));
            }, 4096);
            position.swap(moved);
        };
        for (int i = 0; i < params.iterations; ++i) {
            step(lambda);
            step(mu);
        }
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            mesh.vertices[i].position = position[classes.of[i]];
        }
        computeVertexNormals(mesh);
    }

    // ── Decimation ──────────────────────────────────────────────────────

    struct MeshDecimateParams
    {
        /// The share of the triangles to take away, 0 to 1 (0.9 leaves a tenth).
        float reduction = 0.5f;
        /// Stops earlier, when the cheapest collapse left would move the surface further than
        /// this (a distance, in the mesh's units); infinite for no such limit.
        float maxError = std::numeric_limits<float>::infinity();
        /// How strongly open edges are held in place, against the surface's own shape.
        float boundaryWeight = 10.0f;
    };

    /// The mesh with fewer triangles: edges are collapsed, cheapest first by the quadric error
    /// (how far the new vertex is from the planes of the triangles it stands for), each to the
    /// point that keeps that error least. A collapse that would fold a triangle over or pinch
    /// the surface is left out, so the result may keep more than asked. The result is welded and
    /// its normals are recomputed.
    [[nodiscard]] inline IsosurfaceMesh decimateMesh(const IsosurfaceMesh& input, const MeshDecimateParams& params = MeshDecimateParams{})
    {
        using namespace detail_mesh;
        using D3 = std::array<double, 3>;
        IsosurfaceMesh mesh = weldVertices(input);
        const size_t vertexCount = mesh.vertices.size();
        const size_t triangleCount = mesh.triangleCount();
        const auto target = static_cast<size_t>(std::llround(double(triangleCount) * (1.0 - double(std::clamp(params.reduction, 0.0f, 1.0f)))));
        if (triangleCount == 0 || target >= triangleCount) {
            return mesh;
        }

        // A quadric: v' A v + 2 b' v + c, with A symmetric (xx xy xz yy yz zz).
        struct Quadric
        {
            double a[6]{}, b[3]{}, c = 0.0;
            void addPlane(const D3& n, const double d, const double w)
            {
                a[0] += w * n[0] * n[0]; a[1] += w * n[0] * n[1]; a[2] += w * n[0] * n[2];
                a[3] += w * n[1] * n[1]; a[4] += w * n[1] * n[2]; a[5] += w * n[2] * n[2];
                b[0] += w * n[0] * d; b[1] += w * n[1] * d; b[2] += w * n[2] * d;
                c += w * d * d;
            }
            void add(const Quadric& q)
            {
                for (int i = 0; i < 6; ++i) a[i] += q.a[i];
                for (int i = 0; i < 3; ++i) b[i] += q.b[i];
                c += q.c;
            }
            [[nodiscard]] double at(const D3& p) const
            {
                return a[0] * p[0] * p[0] + 2 * a[1] * p[0] * p[1] + 2 * a[2] * p[0] * p[2] + a[3] * p[1] * p[1] +
                       2 * a[4] * p[1] * p[2] + a[5] * p[2] * p[2] + 2 * (b[0] * p[0] + b[1] * p[1] + b[2] * p[2]) + c;
            }
        };
        auto subD = [](const D3& p, const D3& q) { return D3{p[0] - q[0], p[1] - q[1], p[2] - q[2]}; };
        auto crossD = [](const D3& p, const D3& q) {
            return D3{p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]};
        };
        auto dotD = [](const D3& p, const D3& q) { return p[0] * q[0] + p[1] * q[1] + p[2] * q[2]; };

        std::vector<D3> position(vertexCount);
        for (size_t i = 0; i < vertexCount; ++i) {
            position[i] = {mesh.vertices[i].position[0], mesh.vertices[i].position[1], mesh.vertices[i].position[2]};
        }
        std::vector<std::array<uint32_t, 3>> triangles(triangleCount);
        std::vector<uint8_t> triangleAlive(triangleCount, 1);
        std::vector<std::vector<uint32_t>> trianglesOf(vertexCount);
        std::vector<Quadric> quadric(vertexCount);
        std::vector<uint64_t> edgeUses;
        edgeUses.reserve(triangleCount * 3);
        for (size_t t = 0; t < triangleCount; ++t) {
            triangles[t] = {mesh.indices[t * 3], mesh.indices[t * 3 + 1], mesh.indices[t * 3 + 2]};
            const auto& tri = triangles[t];
            const D3 cr = crossD(subD(position[tri[1]], position[tri[0]]), subD(position[tri[2]], position[tri[0]]));
            const double twiceArea = std::sqrt(dotD(cr, cr));
            for (int k = 0; k < 3; ++k) {
                trianglesOf[tri[size_t(k)]].push_back(static_cast<uint32_t>(t));
                edgeUses.push_back(edgeKey(tri[size_t(k)], tri[size_t((k + 1) % 3)]));
            }
            if (twiceArea > 0.0) {
                const D3 n{cr[0] / twiceArea, cr[1] / twiceArea, cr[2] / twiceArea};
                const double d = -dotD(n, position[tri[0]]);
                for (const uint32_t v : tri) {
                    quadric[v].addPlane(n, d, 0.5 * twiceArea);
                }
            }
        }
        // Open edges: a plane through each, square to its triangle, holds the outline.
        std::sort(edgeUses.begin(), edgeUses.end());
        std::vector<uint8_t> onBoundary(vertexCount, 0);
        std::vector<uint64_t> edges;
        for (size_t i = 0; i < edgeUses.size();) {
            size_t j = i;
            while (j < edgeUses.size() && edgeUses[j] == edgeUses[i]) {
                ++j;
            }
            edges.push_back(edgeUses[i]);
            if (j - i == 1) {
                const auto a = static_cast<uint32_t>(edgeUses[i] >> 32), b = static_cast<uint32_t>(edgeUses[i] & 0xFFFFFFFFu);
                onBoundary[a] = onBoundary[b] = 1;
                for (const uint32_t t : trianglesOf[a]) {
                    const auto& tri = triangles[t];
                    if (std::find(tri.begin(), tri.end(), b) == tri.end()) {
                        continue;
                    }
                    const D3 faceNormal = crossD(subD(position[tri[1]], position[tri[0]]), subD(position[tri[2]], position[tri[0]]));
                    const D3 along = subD(position[b], position[a]);
                    D3 n = crossD(along, faceNormal);
                    const double len = std::sqrt(dotD(n, n));
                    if (len > 0.0) {
                        n = {n[0] / len, n[1] / len, n[2] / len};
                        const double w = double(params.boundaryWeight) * dotD(along, along);
                        quadric[a].addPlane(n, -dotD(n, position[a]), w);
                        quadric[b].addPlane(n, -dotD(n, position[a]), w);
                    }
                }
            }
            i = j;
        }
        edgeUses = {};

        // Where collapsing an edge puts the vertex, and what it costs.
        auto best = [&](const uint32_t u, const uint32_t v, D3& where) {
            Quadric q = quadric[u];
            q.add(quadric[v]);
            const D3 &pu = position[u], &pv = position[v];
            const D3 mid{(pu[0] + pv[0]) * 0.5, (pu[1] + pv[1]) * 0.5, (pu[2] + pv[2]) * 0.5};
            double cost = std::numeric_limits<double>::infinity();
            // The least point of the quadric: A x = -b, about the midpoint for accuracy.
            const double *a = q.a;
            const double det = a[0] * (a[3] * a[5] - a[4] * a[4]) - a[1] * (a[1] * a[5] - a[4] * a[2]) + a[2] * (a[1] * a[4] - a[3] * a[2]);
            const double size = std::abs(a[0]) + std::abs(a[3]) + std::abs(a[5]);
            if (std::abs(det) > 1.0e-9 * size * size * size) {
                const D3 r{-(q.b[0] + a[0] * mid[0] + a[1] * mid[1] + a[2] * mid[2]),
                    -(q.b[1] + a[1] * mid[0] + a[3] * mid[1] + a[4] * mid[2]),
                    -(q.b[2] + a[2] * mid[0] + a[4] * mid[1] + a[5] * mid[2])};
                const D3 x{
                    (r[0] * (a[3] * a[5] - a[4] * a[4]) - a[1] * (r[1] * a[5] - a[4] * r[2]) + a[2] * (r[1] * a[4] - a[3] * r[2])) / det,
                    (a[0] * (r[1] * a[5] - a[4] * r[2]) - r[0] * (a[1] * a[5] - a[4] * a[2]) + a[2] * (a[1] * r[2] - r[1] * a[2])) / det,
                    (a[0] * (a[3] * r[2] - r[1] * a[4]) - a[1] * (a[1] * r[2] - r[1] * a[2]) + r[0] * (a[1] * a[4] - a[3] * a[2])) / det};
                const D3 edge = subD(pv, pu);
                // Not far off the edge: an ill-conditioned quadric's least point can be anywhere.
                if (dotD(x, x) <= 4.0 * dotD(edge, edge)) {
                    where = {mid[0] + x[0], mid[1] + x[1], mid[2] + x[2]};
                    cost = q.at(where);
                }
            }
            for (const D3& candidate : {mid, pu, pv}) {
                if (const double c = q.at(candidate); c < cost) {
                    cost = c;
                    where = candidate;
                }
            }
            return std::max(cost, 0.0);
        };

        struct Candidate
        {
            double cost;
            uint32_t u, v, stampU, stampV;
            bool operator<(const Candidate& other) const { return cost > other.cost; }   // least first
        };
        std::priority_queue<Candidate> queue;
        std::vector<uint32_t> stamp(vertexCount, 0);
        std::vector<uint8_t> vertexAlive(vertexCount, 1);
        auto push = [&](const uint32_t u, const uint32_t v) {
            D3 where;
            queue.push({best(u, v, where), u, v, stamp[u], stamp[v]});
        };
        for (const uint64_t e : edges) {
            push(static_cast<uint32_t>(e >> 32), static_cast<uint32_t>(e & 0xFFFFFFFFu));
        }
        edges = {};

        auto neighboursOf = [&](const uint32_t v, std::vector<uint32_t>& out) {
            out.clear();
            for (const uint32_t t : trianglesOf[v]) {
                for (const uint32_t w : triangles[t]) {
                    if (w != v) out.push_back(w);
                }
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        };

        // The surface's area is the scale an error is read against: a mean triangle's quadric
        // error for a displacement e is its area times e squared.
        const double maxCost = std::isfinite(params.maxError)
            ? double(params.maxError) * double(params.maxError) : std::numeric_limits<double>::infinity();
        size_t alive = triangleCount;
        std::vector<uint32_t> nu, nv, common;
        while (alive > target && !queue.empty()) {
            const Candidate c = queue.top();
            queue.pop();
            const uint32_t u = c.u, v = c.v;
            if (!vertexAlive[u] || !vertexAlive[v] || stamp[u] != c.stampU || stamp[v] != c.stampV) {
                continue;
            }
            D3 where;
            const double cost = best(u, v, where);
            // The error as a distance: the quadric sums area-weighted squared distances.
            double weight = 0.0;
            for (const uint32_t w : {u, v}) {
                weight += quadric[w].a[0] + quadric[w].a[3] + quadric[w].a[5];   // the trace: the summed weights
            }
            if (weight > 0.0 && cost / weight > maxCost) {
                break;
            }
            // The triangles on the edge, and the link condition: the ends share exactly the
            // vertices opposite the edge, or the collapse would pinch the surface.
            int shared = 0;
            for (const uint32_t t : trianglesOf[u]) {
                const auto& tri = triangles[t];
                shared += std::find(tri.begin(), tri.end(), v) != tri.end();
            }
            neighboursOf(u, nu);
            neighboursOf(v, nv);
            common.clear();
            std::set_intersection(nu.begin(), nu.end(), nv.begin(), nv.end(), std::back_inserter(common));
            if (shared < 1 || shared > 2 || static_cast<int>(common.size()) != shared ||
                (shared == 2 && onBoundary[u] && onBoundary[v])) {
                continue;
            }
            // No triangle that stays may turn over.
            bool folds = false;
            for (const uint32_t end : {u, v}) {
                for (const uint32_t t : trianglesOf[end]) {
                    const auto& tri = triangles[t];
                    const bool hasU = std::find(tri.begin(), tri.end(), u) != tri.end();
                    const bool hasV = std::find(tri.begin(), tri.end(), v) != tri.end();
                    if (hasU && hasV) {
                        continue;
                    }
                    std::array<D3, 3> before, after;
                    for (int k = 0; k < 3; ++k) {
                        before[size_t(k)] = position[tri[size_t(k)]];
                        after[size_t(k)] = tri[size_t(k)] == end ? where : before[size_t(k)];
                    }
                    const D3 n0 = crossD(subD(before[1], before[0]), subD(before[2], before[0]));
                    const D3 n1 = crossD(subD(after[1], after[0]), subD(after[2], after[0]));
                    // Nor become a sliver (unless it was a worse one): twice its area against its
                    // edges' squares, 0.29 for an equilateral triangle.
                    auto shape = [&](const std::array<D3, 3>& p, const D3& n) {
                        const D3 e0 = subD(p[1], p[0]), e1 = subD(p[2], p[1]), e2 = subD(p[0], p[2]);
                        const double edges = dotD(e0, e0) + dotD(e1, e1) + dotD(e2, e2);
                        return edges > 0.0 ? std::sqrt(dotD(n, n)) / edges : 0.0;
                    };
                    const double shapeAfter = shape(after, n1);
                    if (dotD(n0, n1) <= 0.2 * std::sqrt(dotD(n0, n0) * dotD(n1, n1)) ||
                        (shapeAfter < 1.0e-3 && shapeAfter < shape(before, n0))) {
                        folds = true;
                        break;
                    }
                }
                if (folds) break;
            }
            if (folds) {
                continue;
            }
            // v into u.
            position[u] = where;
            quadric[u].add(quadric[v]);
            onBoundary[u] = onBoundary[u] || onBoundary[v];
            vertexAlive[v] = 0;
            std::vector<uint32_t>& ofU = trianglesOf[u];
            ofU.erase(std::remove_if(ofU.begin(), ofU.end(), [&](const uint32_t t) {
                const auto& tri = triangles[t];
                return std::find(tri.begin(), tri.end(), v) != tri.end();
            }), ofU.end());
            for (const uint32_t t : trianglesOf[v]) {
                auto& tri = triangles[t];
                if (std::find(tri.begin(), tri.end(), u) != tri.end()) {
                    triangleAlive[t] = 0;
                    --alive;
                    // Off the opposite vertex's list too.
                    for (const uint32_t w : tri) {
                        if (w != u && w != v) {
                            auto& list = trianglesOf[w];
                            list.erase(std::remove(list.begin(), list.end(), t), list.end());
                        }
                    }
                } else {
                    std::replace(tri.begin(), tri.end(), v, u);
                    ofU.push_back(t);
                }
            }
            trianglesOf[v] = {};
            ++stamp[u];
            neighboursOf(u, nu);
            for (const uint32_t w : nu) {
                push(u, w);
            }
        }

        IsosurfaceMesh out;
        std::vector<uint32_t> remap(vertexCount, UINT32_MAX);
        for (size_t t = 0; t < triangleCount; ++t) {
            if (!triangleAlive[t]) {
                continue;
            }
            for (const uint32_t v : triangles[t]) {
                if (remap[v] == UINT32_MAX) {
                    remap[v] = static_cast<uint32_t>(out.vertices.size());
                    IsosurfaceVertex vertex;
                    vertex.position = {static_cast<float>(position[v][0]), static_cast<float>(position[v][1]),
                        static_cast<float>(position[v][2])};
                    out.vertices.push_back(vertex);
                }
                out.indices.push_back(remap[v]);
            }
        }
        computeVertexNormals(out);
        return out;
    }
}
