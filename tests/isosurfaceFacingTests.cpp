// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Which way an extracted isosurface faces (MarchingCubesParams::flipNormals), for both CPU
// extractors: its normals and its triangles' counter-clockwise fronts must point the same way,
// toward lower values by default and toward higher ones flipped. A renderer lights the front with
// the normal and culls the back, so a mesh whose fronts and normals disagree is drawn inside out:
// the near side culled, the far side lit as if seen from outside.
//
// Two fields, so "lower" is checked both ways: a peak (a density: high inside the surface), whose
// default surface faces outward, and a distance (low inside), whose default surface faces inward.

#include <cmath>
#include <functional>
#include <iostream>
#include <string>

#include "support/check.h"
#include "viz/algorithms/contourExtractor3d.h"
#include "viz/algorithms/flyingEdges3d.h"
#include "viz/algorithms/marchingCubes.h"

using namespace vis;
using namespace vis::test;

namespace
{
    Volume3D field(const std::function<float(float)>& ofRadius)
    {
        Volume3D v;
        v.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        v.resize({33, 33, 33});
        for (int z = 0; z < 33; ++z) {
            for (int y = 0; y < 33; ++y) {
                for (int x = 0; x < 33; ++x) {
                    const float px = -1.0f + x / 16.0f, py = -1.0f + y / 16.0f, pz = -1.0f + z / 16.0f;
                    v.at(x, y, z) = ofRadius(std::sqrt(px * px + py * py + pz * pz));
                }
            }
        }
        v.touch();
        return v;
    }

    struct Facing
    {
        float normalsOut = 0.0f;   // share of normals pointing away from the origin
        float frontsOut = 0.0f;    // share of counter-clockwise fronts facing away from it
        bool agree = false;        // every triangle with an area faces as its normals point
    };

    Facing facing(const IsosurfaceMesh& m)
    {
        Facing f;
        size_t normalsOut = 0, frontsOut = 0, faces = 0, disagree = 0;
        for (const auto& v : m.vertices) {
            normalsOut += v.position[0] * v.normal[0] + v.position[1] * v.normal[1] + v.position[2] * v.normal[2] > 0 ? 1 : 0;
        }
        for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
            const auto& a = m.vertices[m.indices[t]];
            const auto& b = m.vertices[m.indices[t + 1]];
            const auto& c = m.vertices[m.indices[t + 2]];
            const float e1[3] = {b.position[0] - a.position[0], b.position[1] - a.position[1], b.position[2] - a.position[2]};
            const float e2[3] = {c.position[0] - a.position[0], c.position[1] - a.position[1], c.position[2] - a.position[2]};
            const float n[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            if (n[0] * n[0] + n[1] * n[1] + n[2] * n[2] < 1e-14f) {
                continue;   // marching cubes' zero-area slivers have no front
            }
            ++faces;
            frontsOut += n[0] * a.position[0] + n[1] * a.position[1] + n[2] * a.position[2] > 0 ? 1 : 0;
            disagree += n[0] * a.normal[0] + n[1] * a.normal[1] + n[2] * a.normal[2] > 0 ? 0 : 1;
        }
        f.normalsOut = m.vertices.empty() ? 0.0f : float(normalsOut) / float(m.vertices.size());
        f.frontsOut = faces ? float(frontsOut) / float(faces) : 0.0f;
        f.agree = faces > 0 && disagree == 0;
        return f;
    }

    // Checks one extractor on one field: `outward` is whether the default surface faces out.
    void checkFacing(const std::string& name, const std::function<IsosurfaceMesh(const MarchingCubesParams&)>& extract,
        const float iso, const bool outward)
    {
        MarchingCubesParams params;
        params.isovalue = iso;
        const Facing byDefault = facing(extract(params));
        params.flipNormals = true;
        const Facing flipped = facing(extract(params));
        const float out = outward ? 1.0f : 0.0f;
        check(byDefault.normalsOut == out && byDefault.frontsOut == out && byDefault.agree,
            name + ": by default normals and fronts face toward lower values, " + (outward ? "out" : "in"));
        check(flipped.normalsOut == 1.0f - out && flipped.frontsOut == 1.0f - out && flipped.agree,
            name + ": flipped, both toward higher values, " + (outward ? "in" : "out"));
    }
}

int main()
{
    std::cout << std::unitbuf;
    const Volume3D peak = field([](const float r) { return std::exp(-r * r / 0.18f); });   // high inside
    const Volume3D distance = field([](const float r) { return r; });                      // low inside

    std::cout << "a peak (a density): its surface faces out by default\n";
    checkFacing("marching cubes", [&](const MarchingCubesParams& p) { return MarchingCubes::extract(peak, p); }, 0.5f, true);
    checkFacing("flying edges", [&](const MarchingCubesParams& p) { return FlyingEdges::extract(peak, p); }, 0.5f, true);

    std::cout << "\na distance: its surface faces in by default\n";
    checkFacing("marching cubes", [&](const MarchingCubesParams& p) { return MarchingCubes::extract(distance, p); }, 0.5f, false);
    checkFacing("flying edges", [&](const MarchingCubesParams& p) { return FlyingEdges::extract(distance, p); }, 0.5f, false);

    std::cout << "\nwithout normals\n";
    {
        MarchingCubesParams params;
        params.isovalue = 0.5f;
        params.computeNormals = false;
        // The fronts alone still follow the rule: the winding does not depend on the normals.
        check(facing(MarchingCubes::extract(peak, params)).frontsOut == 1.0f &&
                  facing(FlyingEdges::extract(peak, params)).frontsOut == 1.0f,
            "the fronts face toward lower values without them too");
    }

    std::cout << "\nthrough the contour extractor\n";
    {
        ContourParams params;
        params.isovalues = {0.3f, 0.7f};
        const auto shells = ContourExtractor3D::extractIsosurfaces(peak, params);
        bool outward = shells.size() == 2;
        for (const auto& shell : shells) {
            const Facing f = facing(shell.mesh);
            outward = outward && f.normalsOut == 1.0f && f.frontsOut == 1.0f && f.agree;
        }
        check(outward, "its isosurfaces face out of the peak too");
    }

    return finish("isosurface-facing");
}
