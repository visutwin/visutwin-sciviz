// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 15.11.2026
//
// The triangle-mesh filters (viz/algorithms/meshFilters.h) on surfaces whose measures are known:
// spheres and a spherical shell extracted from volumes, so that what a filter leaves can be
// checked against geometry (an area, an enclosed volume, a radius) and against topology (a
// closed surface stays closed and wound one way).

#include <cmath>
#include <iostream>
#include <random>

#include "support/check.h"
#include "support/meshChecks.h"
#include "viz/algorithms/flyingEdges3d.h"
#include "viz/algorithms/marchingCubes.h"
#include "viz/algorithms/meshFilters.h"

using namespace vis;
using namespace vis::test;

namespace
{
    constexpr double pi = 3.14159265358979323846;

    /// f(p) on an n^3 grid over [-1, 1]^3.
    template <class F>
    Volume3D volumeOf(const int n, F&& f)
    {
        Volume3D v;
        v.domain = {{-1.0f, -1.0f, -1.0f}, {1.0f, 1.0f, 1.0f}};
        v.resize({n, n, n});
        for (int z = 0; z < n; ++z)
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    v.at(x, y, z) = f(Vec3f{-1.0f + 2.0f * x / (n - 1), -1.0f + 2.0f * y / (n - 1), -1.0f + 2.0f * z / (n - 1)});
                }
        v.touch();
        return v;
    }

    float dist(const Vec3f& p, const Vec3f& c) { return vecmath::length(vecmath::sub(p, c)); }

    /// The sphere of radius r about the origin, facing out (the surface of r - |p| at 0).
    IsosurfaceMesh sphere(const float r, const int n = 49, const bool marchingCubes = false)
    {
        const Volume3D v = volumeOf(n, [r](const Vec3f& p) { return r - dist(p, {0, 0, 0}); });
        MarchingCubesParams params;
        params.isovalue = 0.0f;
        return marchingCubes ? MarchingCubes::extract(v, params) : FlyingEdges::extract(v, params);
    }

    bool rel(const double value, const double expected, const double tolerance)
    {
        return std::abs(value - expected) <= tolerance * std::abs(expected);
    }

    /// The mean and the spread of the vertices' distance from the origin.
    std::pair<double, double> radius(const IsosurfaceMesh& mesh)
    {
        double sum = 0.0, sum2 = 0.0;
        for (const auto& v : mesh.vertices) {
            const double r = dist(v.position, {0, 0, 0});
            sum += r;
            sum2 += r * r;
        }
        const double mean = sum / double(mesh.vertices.size());
        return {mean, std::sqrt(std::max(sum2 / double(mesh.vertices.size()) - mean * mean, 0.0))};
    }
}

int main()
{
    std::cout << "welding\n";
    {
        const IsosurfaceMesh raw = sphere(0.7f, 33, true);
        check(raw.vertexCount() == raw.triangleCount() * 3, "marching cubes gives every triangle vertices of its own");
        const IsosurfaceMesh welded = weldVertices(raw);
        check(welded.triangleCount() <= raw.triangleCount() && welded.triangleCount() > raw.triangleCount() * 9 / 10,
            "welding keeps the triangles (but those with no area)");
        // A closed surface like a sphere: V - E + F = 2 with E = 3F / 2.
        check(welded.vertexCount() == welded.triangleCount() / 2 + 2, "and leaves the vertices of a sphere: F / 2 + 2");
        check(isClosed(raw) && isClosed(welded), "closed before and after");
        check(normalsAgree(welded) == 1.0, "the merged normals face as the triangles do");
        IsosurfaceMesh recomputed = welded;
        for (auto& v : recomputed.vertices) v.normal = {0, 0, 0};
        computeVertexNormals(recomputed);
        double worst = 1.0;
        for (const auto& v : recomputed.vertices) {
            worst = std::min(worst, double(vecmath::dot(v.normal, vecmath::normalize(v.position))));
        }
        check(worst > 0.97, "computeVertexNormals gives a sphere's vertices normals along their radius");
    }

    std::cout << "\nregions\n";
    {
        // A ball of radius 0.5, one of 0.25, and a speck.
        const Vec3f a{-0.4f, 0.0f, 0.0f}, b{0.61f, 0.29f, 0.03f}, c{0.6f, -0.6f, 0.5f};
        const Volume3D v = volumeOf(65, [&](const Vec3f& p) {
            return std::max({0.5f - dist(p, a), 0.25f - dist(p, b), 0.06f - dist(p, c)});
        });
        MarchingCubesParams params;
        params.isovalue = 0.0f;
        for (const bool marching : {false, true}) {
            const IsosurfaceMesh mesh = marching ? MarchingCubes::extract(v, params) : FlyingEdges::extract(v, params);
            const MeshRegions regions = meshRegions(mesh);
            const char* which = marching ? " (marching cubes, unwelded)" : " (flying edges)";
            if (!check(regions.count() == 3, std::string("three pieces") + which)) {
                continue;
            }
            check(regions.area[0] > regions.area[1] && regions.area[1] > regions.area[2] &&
                      rel(regions.area[0], 4 * pi * 0.25, 0.03) && rel(regions.area[1], 4 * pi * 0.0625, 0.05),
                "largest first, with the balls' areas");
            check(regions.triangles[0] + regions.triangles[1] + regions.triangles[2] == mesh.triangleCount(),
                "every triangle in one");
            const IsosurfaceMesh largest = keepLargestRegions(mesh);
            check(isClosed(largest) && rel(meshArea(largest), 4 * pi * 0.25, 0.03) && largest.vertexCount() < mesh.vertexCount(),
                "keepLargestRegions keeps the large ball, with its vertices only");
            check(meshRegions(keepLargestRegions(mesh, 2)).count() == 2, "or the two largest");
            const IsosurfaceMesh seeded = keepRegionNearest(mesh, b);
            check(isClosed(seeded) && rel(meshArea(seeded), 4 * pi * 0.0625, 0.05), "keepRegionNearest the piece by the seed");
            const IsosurfaceMesh cleaned = dropSmallRegions(mesh, regions.triangles[2] + 1);
            check(meshRegions(cleaned).count() == 2, "dropSmallRegions takes the speck away");
        }
        check(meshRegions({}).count() == 0 && keepLargestRegions({}).empty(), "an empty mesh has none");
    }

    std::cout << "\nclip by a plane\n";
    {
        const float r = 0.7f, h = 0.2f;
        for (const bool marching : {false, true}) {
            const IsosurfaceMesh mesh = sphere(r, 49, marching);
            const Plane3D plane{{0.0f, 0.0f, h}, {0.0f, 0.0f, 1.0f}};
            const IsosurfaceMesh open = clipMesh(mesh, plane);
            float lowest = 1.0f;
            for (const auto& v : open.vertices) lowest = std::min(lowest, v.position[2]);
            // The cap of a sphere above z = h: area 2 pi r (r - h).
            check(lowest >= h - 1e-5f && rel(meshArea(open), 2 * pi * r * (r - h), 0.02) && openEdges(open) > 0,
                marching ? "keeps the cap above the plane, cut along it (marching cubes)" : "keeps the cap above the plane, cut along it");
            const IsosurfaceMesh capped = clipMesh(mesh, plane, true);
            const double disc = pi * (r * r - h * h);
            check(isClosed(capped), "capped, it is closed and wound one way");
            check(rel(meshArea(capped) - meshArea(open), disc, 0.02), "the cap is the disc the plane cuts from the ball");
            // A spherical cap of height r - h.
            const double capHeight = r - h;
            check(rel(meshVolume(capped), pi * capHeight * capHeight * (3 * r - capHeight) / 3, 0.03),
                "and encloses the cap's volume, facing out");
            bool capFaces = true;
            for (size_t i = open.vertices.size(); i < capped.vertices.size(); ++i) {
                capFaces = capFaces && capped.vertices[i].normal == Vec3f{0.0f, 0.0f, -1.0f} &&
                           near(capped.vertices[i].position[2], h, 1e-5f);
            }
            check(capFaces && capped.vertices.size() > open.vertices.size(), "the cap's vertices lie on the plane, their normals against its");
        }
        const IsosurfaceMesh mesh = sphere(r);
        const Vec3f n = vecmath::normalize(Vec3f{1.0f, 2.0f, -1.5f});
        const IsosurfaceMesh half = clipMesh(mesh, {{0, 0, 0}, n}, true);
        check(isClosed(half) && rel(meshVolume(half), 2 * pi * r * r * r / 3, 0.03), "an oblique plane through the centre leaves half the ball");
        check(clipMesh(mesh, {{0, 0, 2}, {0, 0, 1}}, true).empty(), "a plane past the surface leaves nothing");
        const IsosurfaceMesh all = clipMesh(mesh, {{0, 0, -2}, {0, 0, 1}}, true);
        check(all.triangleCount() == mesh.triangleCount(), "one before it, everything");
    }

    std::cout << "\ncaps with holes and several pieces\n";
    {
        // A shell between radii 0.4 and 0.8: the cut is a ring, its hole the inner sphere's.
        const Volume3D shell = volumeOf(65, [](const Vec3f& p) { return 0.2f - std::abs(dist(p, {0, 0, 0}) - 0.6f); });
        MarchingCubesParams params;
        params.isovalue = 0.0f;
        const IsosurfaceMesh mesh = FlyingEdges::extract(shell, params);
        check(meshRegions(mesh).count() == 2 && isClosed(mesh), "a shell: two closed surfaces");
        const IsosurfaceMesh open = clipMesh(mesh, {{0, 0, 0.05f}, {0, 0, 1}});
        const IsosurfaceMesh capped = clipMesh(mesh, {{0, 0, 0.05f}, {0, 0, 1}}, true);
        const double h = 0.05;
        const double ring = pi * ((0.64 - h * h) - (0.16 - h * h));
        check(isClosed(capped), "cut and capped, one closed surface");
        check(rel(meshArea(capped) - meshArea(open), ring, 0.02), "the cap is the ring, the hole left open");
        auto capVolume = [](const double r, const double hh) { const double c = r - hh; return pi * c * c * (3 * r - c) / 3; };
        check(rel(meshVolume(capped), capVolume(0.8, h) - capVolume(0.4, h), 0.03), "enclosing the shell's upper part");

        // Two balls side by side, a plane through both: two discs.
        const Volume3D two = volumeOf(65, [](const Vec3f& p) {
            return std::max(0.4f - dist(p, {-0.5f, 0, 0}), 0.3f - dist(p, {0.5f, 0, 0}));
        });
        const IsosurfaceMesh balls = FlyingEdges::extract(two, params);
        const IsosurfaceMesh cut = clipMesh(balls, {{0, 0.02f, 0}, {0, 1, 0}}, true);
        check(isClosed(cut) && meshRegions(cut).count() == 2, "two balls cut by one plane: two closed halves");
        check(rel(meshArea(cut) - meshArea(clipMesh(balls, {{0, 0.02f, 0}, {0, 1, 0}})),
                  pi * (0.16 - 0.0004) + pi * (0.09 - 0.0004), 0.03),
            "capped by two discs");

        // A ball inside the shell's hollow: a disc inside the ring's hole.
        const Volume3D nested = volumeOf(81, [](const Vec3f& p) {
            const float r = dist(p, {0, 0, 0});
            return std::max(0.15f - std::abs(r - 0.7f), 0.3f - r);
        });
        const IsosurfaceMesh nest = FlyingEdges::extract(nested, params);
        const IsosurfaceMesh nestCut = clipMesh(nest, {{0, 0, 0}, {0, 0, 1}}, true);
        check(isClosed(nestCut) && meshRegions(nestCut).count() == 2, "a ball inside a shell: both halves closed");
        check(rel(meshArea(nestCut) - meshArea(clipMesh(nest, {{0, 0, 0}, {0, 0, 1}})), pi * (0.7225 - 0.3025) + pi * 0.09, 0.03),
            "capped by a ring and the disc inside its hole");
    }

    std::cout << "\nclip by a scalar\n";
    {
        const IsosurfaceMesh mesh = sphere(0.7f);
        std::vector<float> x(mesh.vertices.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] = mesh.vertices[i].position[0];
        const IsosurfaceMesh above = clipMeshByScalar(mesh, x, 0.1f);
        const IsosurfaceMesh below = clipMeshByScalar(mesh, x, 0.1f, false);
        bool sides = true;
        for (const auto& v : above.vertices) sides = sides && v.position[0] >= 0.1f - 1e-5f;
        for (const auto& v : below.vertices) sides = sides && v.position[0] <= 0.1f + 1e-5f;
        check(sides && !above.empty() && !below.empty(), "each side of the threshold holds its own vertices only");
        check(rel(meshArea(above) + meshArea(below), meshArea(mesh), 1e-4), "and the two make up the whole area");
        check(clipMeshByScalar(mesh, std::span<const float>(x).first(3), 0.0f).empty(), "too few values: nothing");
    }

    std::cout << "\nsmoothing\n";
    {
        const float r = 0.7f;
        IsosurfaceMesh mesh = sphere(r);
        const auto [meanBefore, spreadBefore] = radius(mesh);
        // Rough: every vertex pushed along its radius by up to 2%.
        std::mt19937 random(7);
        std::uniform_real_distribution<float> noise(-0.02f, 0.02f);
        IsosurfaceMesh rough = mesh;
        for (auto& v : rough.vertices) v.position = vecmath::scale(v.position, 1.0f + noise(random));
        const auto [meanRough, spreadRough] = radius(rough);
        IsosurfaceMesh smooth = rough;
        smoothMesh(smooth);
        const auto [meanSmooth, spreadSmooth] = radius(smooth);
        check(spreadRough > 5 * spreadBefore && spreadSmooth < spreadRough / 2.5, "takes most of the roughness out");
        check(rel(meanSmooth, meanRough, 0.005), "without shrinking the sphere");
        check(smooth.indices == rough.indices && isClosed(smooth), "the triangles as they were");
        check(normalsAgree(smooth) == 1.0, "normals recomputed, facing as the triangles do");
        IsosurfaceMesh unwelded = sphere(r, 33, true);
        smoothMesh(unwelded);
        check(isClosed(unwelded), "a mesh with repeated vertices does not come apart");

        // An open surface: the cut's edge.
        const IsosurfaceMesh open = clipMesh(mesh, {{0, 0, 0.1f}, {0, 0, 1}});
        IsosurfaceMesh fixed = open;
        MeshSmoothParams params;
        params.smoothBoundary = false;
        smoothMesh(fixed, params);
        IsosurfaceMesh sliding = open;
        smoothMesh(sliding);
        float lowestFixed = 1.0f, lowestSliding = 1.0f, moved = 0.0f;
        for (const auto& v : fixed.vertices) lowestFixed = std::min(lowestFixed, v.position[2]);
        for (const auto& v : sliding.vertices) lowestSliding = std::min(lowestSliding, v.position[2]);
        for (size_t i = 0; i < open.vertices.size(); ++i) {
            if (near(open.vertices[i].position[2], 0.1f, 1e-6f)) {
                moved = std::max(moved, dist(open.vertices[i].position, fixed.vertices[i].position));
            }
        }
        check(moved == 0.0f && near(lowestFixed, 0.1f, 1e-5f), "smoothBoundary off leaves the open edge where it is");
        check(near(lowestSliding, 0.1f, 0.01f), "on, it stays an edge at the cut");
        IsosurfaceMesh untouched = mesh;
        params.iterations = 0;
        smoothMesh(untouched, params);
        check(untouched.vertices[5].position == mesh.vertices[5].position, "no iterations, no change");
    }

    std::cout << "\ndecimation\n";
    {
        const float r = 0.7f;
        const IsosurfaceMesh mesh = sphere(r);
        MeshDecimateParams params;
        params.reduction = 0.9f;
        const IsosurfaceMesh small = decimateMesh(mesh, params);
        std::cout << "  " << mesh.triangleCount() << " -> " << small.triangleCount() << " triangles\n";
        check(small.triangleCount() <= mesh.triangleCount() / 10 + 2 && small.triangleCount() > mesh.triangleCount() / 20,
            "a tenth of the triangles left");
        check(isClosed(small), "still a closed surface wound one way");
        const auto [mean, spread] = radius(small);
        check(rel(mean, r, 0.01) && spread < 0.01, "its vertices on the sphere");
        check(rel(meshVolume(small), meshVolume(mesh), 0.02), "enclosing the volume it did");
        check(normalsAgree(small) == 1.0, "normals facing as the triangles do");
        const IsosurfaceMesh fromRaw = decimateMesh(sphere(r, 33, true), params);
        check(isClosed(fromRaw) && fromRaw.vertexCount() == fromRaw.triangleCount() / 2 + 2,
            "an unwelded mesh comes out welded, a sphere still");

        params.reduction = 0.99f;
        params.maxError = 1e-4f;
        const IsosurfaceMesh limited = decimateMesh(mesh, params);
        check(limited.triangleCount() > mesh.triangleCount() / 50 && limited.triangleCount() < mesh.triangleCount(),
            "maxError stops it before the reduction asked for");

        // A flat square of 40 x 40 quads: everything but the outline can go.
        IsosurfaceMesh flat;
        const int n = 40;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                flat.vertices.push_back({{float(i) / n, float(j) / n, 0.0f}, {0, 0, 1}});
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                const uint32_t a = uint32_t(j * (n + 1) + i), b = a + 1, c = a + uint32_t(n + 1), d = c + 1;
                flat.indices.insert(flat.indices.end(), {a, b, d, a, d, c});
            }
        params = {};
        params.reduction = 0.95f;
        const IsosurfaceMesh flatSmall = decimateMesh(flat, params);
        check(flatSmall.triangleCount() <= flat.triangleCount() / 10, "a flat square loses nearly all its triangles");
        check(rel(meshArea(flatSmall), 1.0, 1e-4), "and keeps its area: the outline held, nothing folded");
        bool up = true;
        for (const auto& v : flatSmall.vertices) up = up && v.normal[2] > 0.999f && std::abs(v.position[2]) < 1e-6f;
        check(up && normalsAgree(flatSmall) == 1.0, "flat and facing up still");

        params.reduction = 0.0f;
        check(decimateMesh(mesh, params).triangleCount() == mesh.triangleCount(), "no reduction, no change");
        check(decimateMesh({}, {}).empty(), "an empty mesh stays empty");
    }

    return finish("mesh filters");
}
