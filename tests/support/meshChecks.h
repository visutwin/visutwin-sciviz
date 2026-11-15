// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// What the filter tests measure of a triangle mesh: whether it is a closed, consistently wound
// surface, its area, and the volume it encloses.

#pragma once

#include <cmath>
#include <cstdint>
#include <map>
#include <utility>

#include "viz/algorithms/meshFilters.h"
#include "viz/types/gridHelpers3d.h"

namespace vis::test
{
    /// Every edge (between vertex positions) on exactly two triangles, once each way.
    inline bool isClosed(const IsosurfaceMesh& mesh)
    {
        const auto classes = detail_mesh::positionClasses(mesh);
        std::map<std::pair<uint32_t, uint32_t>, int> directed;
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const uint32_t c0 = classes.of[mesh.indices[t]], c1 = classes.of[mesh.indices[t + 1]], c2 = classes.of[mesh.indices[t + 2]];
            if (c0 == c1 || c1 == c2 || c0 == c2) {
                continue;   // a triangle with no area
            }
            ++directed[{c0, c1}];
            ++directed[{c1, c2}];
            ++directed[{c2, c0}];
        }
        if (directed.empty()) {
            return false;
        }
        for (const auto& [edge, count] : directed) {
            const auto back = directed.find({edge.second, edge.first});
            if (count != 1 || back == directed.end() || back->second != 1) {
                return false;
            }
        }
        return true;
    }

    /// How many edges are on one triangle only.
    inline size_t openEdges(const IsosurfaceMesh& mesh)
    {
        const auto classes = detail_mesh::positionClasses(mesh);
        std::map<uint64_t, int> uses;
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const uint32_t c0 = classes.of[mesh.indices[t]], c1 = classes.of[mesh.indices[t + 1]], c2 = classes.of[mesh.indices[t + 2]];
            if (c0 == c1 || c1 == c2 || c0 == c2) {
                continue;
            }
            ++uses[detail_mesh::edgeKey(c0, c1)];
            ++uses[detail_mesh::edgeKey(c1, c2)];
            ++uses[detail_mesh::edgeKey(c2, c0)];
        }
        size_t open = 0;
        for (const auto& [edge, count] : uses) {
            open += count == 1;
        }
        return open;
    }

    inline double meshArea(const IsosurfaceMesh& mesh)
    {
        using namespace vecmath;
        double area = 0.0;
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const Vec3f& a = mesh.vertices[mesh.indices[t]].position;
            area += 0.5 * double(length(cross(sub(mesh.vertices[mesh.indices[t + 1]].position, a),
                sub(mesh.vertices[mesh.indices[t + 2]].position, a))));
        }
        return area;
    }

    /// The volume a closed mesh encloses: positive when its triangles face out.
    inline double meshVolume(const IsosurfaceMesh& mesh)
    {
        double volume = 0.0;
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const Vec3f& a = mesh.vertices[mesh.indices[t]].position;
            const Vec3f& b = mesh.vertices[mesh.indices[t + 1]].position;
            const Vec3f& c = mesh.vertices[mesh.indices[t + 2]].position;
            volume += (double(a[0]) * (double(b[1]) * c[2] - double(b[2]) * c[1]) -
                       double(a[1]) * (double(b[0]) * c[2] - double(b[2]) * c[0]) +
                       double(a[2]) * (double(b[0]) * c[1] - double(b[1]) * c[0])) / 6.0;
        }
        return volume;
    }

    /// The share of the triangles whose front agrees with their vertices' normals.
    inline double normalsAgree(const IsosurfaceMesh& mesh)
    {
        using namespace vecmath;
        size_t agree = 0, total = 0;
        for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
            const auto& a = mesh.vertices[mesh.indices[t]];
            const auto& b = mesh.vertices[mesh.indices[t + 1]];
            const auto& c = mesh.vertices[mesh.indices[t + 2]];
            const Vec3f n = cross(sub(b.position, a.position), sub(c.position, a.position));
            if (length(n) == 0.0f) {
                continue;
            }
            ++total;
            agree += dot(n, add(add(a.normal, b.normal), c.normal)) > 0.0f;
        }
        return total ? double(agree) / double(total) : 0.0;
    }
}
