// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Core-type regressions: NaN positions and values, one-sample axes, missing voxels, degenerate
// cells and capacity changes must not read or write out of bounds, nor emit garbage.

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#include "support/check.h"
#include "viz/algorithms/contourExtractor3d.h"
#include "viz/algorithms/flyingEdges3d.h"
#include "viz/algorithms/lic3d.h"
#include "viz/algorithms/marchingCubes.h"
#include "viz/algorithms/particleSystem3d.h"
#include "viz/algorithms/surfaceLIC.h"
#include "viz/algorithms/unstructuredContour3d.h"
#include "viz/data/transferFunction.h"
#include "viz/dataFlow.h"
#include "viz/nodes/sensorDataNode.h"
#include "viz/types/heightfield2d.h"
#include "viz/types/rectilinearGrid3d.h"
#include "viz/types/tensorField3d.h"
#include "viz/types/timeVaryingSampler3d.h"
#include "viz/types/unstructuredGrid3d.h"
#include "viz/types/vectorField2d.h"
#include "viz/types/vectorField3d.h"
#include "viz/volume.h"

using namespace vis;
using namespace vis::test;

namespace
{
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

    /// One hexahedron over the given corners (shape-function order), valued by x.
    UnstructuredScalarField3D oneHex(const std::array<Vec3f, 8>& corners)
    {
        UnstructuredScalarField3D grid;
        grid.cells.push_back({CellType::Hexahedron, 0});
        for (uint32_t i = 0; i < 8; ++i) {
            grid.positions.push_back(corners[i]);
            grid.values.push_back(corners[i][0]);
            grid.connectivity.push_back(i);
        }
        grid.updateDomain();
        return grid;
    }

    bool finiteMesh(const IsosurfaceMesh& mesh)
    {
        std::vector<uint8_t> referenced(mesh.vertices.size(), 0);
        for (const uint32_t i : mesh.indices) {
            if (i >= mesh.vertices.size()) return false;
            referenced[i] = 1;
        }
        for (size_t i = 0; i < mesh.vertices.size(); ++i) {
            const auto& p = mesh.vertices[i].position;
            if (!referenced[i] || !std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) return false;
        }
        return true;
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "particles\n";
    {
        ParticleSystemParams params;
        params.maxParticles = 4;
        params.minLifetime = params.maxLifetime = 100.0f;
        ParticleSystem3D system(params);
        params.maxParticles = 64;
        system.setParams(params);
        system.seedInitial(64);
        check(system.particles().size() == 64 && system.aliveCount() == 64, "setParams grows the pool with maxParticles");

        system.params().maxParticles = 128;
        system.params().emitRate = 1000.0f;
        system.emit(1.0f);
        check(system.particles().size() == 128 && system.aliveCount() == 128 && system.aliveIndices().size() == 128,
            "a maxParticles raised through params() is honoured by emit, which counts what it emits");
        system.advect([](const Vec3f&) { return Vec3f{0.0f, 0.0f, 0.0f}; }, Domain3D{{-1, -1, -1}, {1, 1, 1}}, 0.1f);
        check(system.aliveCount() == 128 && system.generateRenderData().size() == 128, "advect and render cover the grown pool");

        system.params().maxParticles = 8;
        check(system.aliveIndices().size() == 8 && system.aliveCount() == 8, "and a lowered one shrinks it");
    }
    {
        ParticleSystemParams params;
        params.maxParticles = 1;
        params.minLifetime = params.maxLifetime = 100.0f;
        params.emitRate = 1.0f;
        params.scheme = AdvectionScheme::Euler;
        params.seeding = SeedStrategy::Manual;
        params.boundary = BoundaryBehavior::Reflect;
        ParticleSystem3D system(params);
        system.setManualSeed({{Vec3f{0.9f, 0.5f, 0.5f}}});
        system.emit(1.0f);
        system.advect([](const Vec3f&) { return Vec3f{1.0f, 0.0f, 0.0f}; }, Domain3D{{0, 0, 0}, {1, 1, 1}}, 0.3f);
        check(system.aliveCount() == 1 && near(system.particles()[0].position[0], 0.8f, 1.0e-5f),
            "Reflect mirrors the overshoot back inside (0.9 + 0.3 lands at 0.8, not on the wall)");
    }

    std::cout << "\nsampling\n";
    {
        TensorField3D point;
        point.dims = {1, 1, 1};
        point.domain = Domain3D{{0, 0, 0}, {1, 1, 1}};
        point.values = {Vec6f{1, 2, 3, 4, 5, 6}};
        check(point.sampleTrilinear({0.3f, 0.6f, 0.9f}) == Vec6f{1, 2, 3, 4, 5, 6}, "a one-sample tensor field samples as that sample");

        TensorField3D slab;
        slab.dims = {2, 1, 2};
        slab.domain = Domain3D{{0, 0, 0}, {1, 1, 1}};
        slab.values = {Vec6f{0, 0, 0, 0, 0, 0}, Vec6f{2, 0, 0, 0, 0, 0}, Vec6f{0, 0, 0, 0, 0, 0}, Vec6f{2, 0, 0, 0, 0, 0}};
        check(near(slab.sampleTrilinear({0.25f, 0.5f, 0.5f})[0], 0.5f, 1.0e-6f), "an axis of one sample is interpolated across the others");
        check(slab.sampleTrilinear({kNaN, 0.5f, 0.5f}) == Vec6f{} && slab.sampleNearest({kNaN, 0.5f, 0.2f}) == slab.values[0],
            "a NaN position: zero trilinear, the first sample nearest");
        check(slab.sampleNearest({1.0e30f, 0.5f, 0.5f})[0] == 2.0f && slab.sampleNearest({-1.0e30f, 0.5f, 0.5f})[0] == 0.0f,
            "nearest far outside (past int) clamps to the boundary");
    }
    {
        Volume3D volume;
        volume.resize({4, 4, 4});
        std::fill(volume.data.begin(), volume.data.end(), 7.0f);
        check(volume.sampleTrilinear({kNaN, 0.5f, 0.5f}) == 0.0f && volume.sampleTrilinear({0.5f, 0.5f, kNaN}) == 0.0f &&
                  volume.sampleTrilinear({0.5f, 0.5f, 0.5f}) == 7.0f,
            "Volume3D: 0 at a NaN position");

        VectorField3D field;
        field.domain = Domain3D{{0, 0, 0}, {1, 1, 1}};
        field.resize({4, 4, 4});
        std::fill(field.values.begin(), field.values.end(), Vec3f{1, 2, 3});
        check(field.sampleTrilinear({0.5f, kNaN, 0.5f}) == Vec3f{0, 0, 0} && field.sampleNearest({kNaN, kNaN, kNaN}) == Vec3f{0, 0, 0} &&
                  field.sampleTrilinear({0.5f, 0.5f, 0.5f}) == Vec3f{1, 2, 3},
            "VectorField3D: zero at a NaN position");

        RectilinearScalarField3D grid;
        grid.xCoords = grid.yCoords = grid.zCoords = {0.0f, 1.0f, 3.0f};
        grid.values.assign(27, 5.0f);
        grid.updateDomain();
        check(grid.sampleTrilinear({kNaN, 1.0f, 1.0f}) == 0.0f && grid.sampleNearest({1.0f, kNaN, 1.0f}) == 0.0f &&
                  grid.sampleTrilinear({1.0f, 1.0f, 1.0f}) == 5.0f,
            "rectilinear grid: zero at a NaN position");
    }
    {
        VectorField2D field;
        field.domain = Domain2D{{0, 0}, {1, 1}};
        field.resize({4, 4});
        std::fill(field.values.begin(), field.values.end(), Vec2f{1, 2});
        check(field.sampleNearest({kNaN, 0.5f}) == Vec2f{0, 0} && field.sampleNearest({0.5f, 0.5f}) == Vec2f{1, 2},
            "VectorField2D: zero at a NaN position");

        Heightfield2D terrain;
        terrain.cols = terrain.rows = 3;
        terrain.data.assign(9, 4.0f);
        check(terrain.sampleBilinear(std::nan(""), 1.0) == terrain.nodata && terrain.sampleBilinear(1.0, 1.0) == 4.0f,
            "heightfield: nodata at a NaN position");

        auto a = std::make_shared<VectorField3D>();
        a->domain = Domain3D{{0, 0, 0}, {1, 1, 1}};
        a->resize({2, 2, 2});
        std::fill(a->values.begin(), a->values.end(), Vec3f{1, 0, 0});
        auto b = std::make_shared<VectorField3D>(*a);
        std::fill(b->values.begin(), b->values.end(), Vec3f{3, 0, 0});
        const auto sampler = makeTimeVaryingSampler(std::vector<std::shared_ptr<const VectorField3D>>{a, b});
        check(sampler({0.5f, 0.5f, 0.5f}, kNaN) == Vec3f{1, 0, 0} && near(sampler({0.5f, 0.5f, 0.5f}, 0.5f)[0], 2.0f, 1.0e-6f),
            "snapshot sampler: a NaN time samples the first timestep");
    }
    {
        const TransferFunction1D tf({{0.2f, Vec4f{1, 0, 0, 1}}, {0.8f, Vec4f{0, 0, 1, 1}}});
        check(tf.sample(kNaN) == Vec4f{1, 0, 0, 1} && tf.sample(0.5f)[0] > 0.0f && tf.sample(0.5f)[2] > 0.0f,
            "transfer function: NaN takes the first stop");

        SensorTimeSeries series;
        series.addSample(1.0, {10, 0, 0, 0});
        series.addSample(2.0, {20, 0, 0, 0});
        check(series.sampleAt(std::numeric_limits<double>::quiet_NaN()) == Vec4f{10, 0, 0, 0} &&
                  near(series.sampleAt(1.5)[0], 15.0f, 1.0e-5f),
            "sensor series: NaN time takes the first sample");
    }

    std::cout << "\nline integral convolution\n";
    {
        VelocityImage2D velocity;
        velocity.resize(32, 24);
        for (int y = 0; y < 24; ++y) {
            for (int x = 0; x < 32; ++x) {
                velocity.at(x, y) = (x + y) % 5 == 0 ? Vec2f{kNaN, 1.0f}
                                  : (x + y) % 7 == 0 ? Vec2f{std::numeric_limits<float>::infinity(), 0.0f}
                                                     : Vec2f{1.0f, 0.5f};
            }
        }
        const auto noise = SurfaceLIC::generateNoise(16);
        const auto image = SurfaceLIC::compute(velocity, noise, LICParams{});
        bool finite = image.valid();
        for (const float v : image.data) {
            finite = finite && std::isfinite(v);
        }
        check(finite, "surface LIC over NaN and infinite velocities: a finite image");
        check(noise.sampleWrapped(kNaN, 1.0f) == 0.0f && velocity.sample(kNaN, kNaN) == Vec2f{0, 0},
            "the image samplers take NaN coordinates");

        const float n = lic3d::noise({4096, 4096, 4096}, 4095, 4095, 4095);
        check(n >= 0.0f && n <= 1.0f, "3D LIC noise index at 4096^3 (past int)");
    }

    std::cout << "\nisosurfaces\n";
    {
        // A sphere with a block of missing (NaN) samples through its surface.
        Volume3D volume;
        volume.domain = Domain3D{{-1, -1, -1}, {1, 1, 1}};
        volume.resize({17, 17, 17});
        for (int z = 0; z < 17; ++z) {
            for (int y = 0; y < 17; ++y) {
                for (int x = 0; x < 17; ++x) {
                    const float px = float(x) / 8.0f - 1.0f, py = float(y) / 8.0f - 1.0f, pz = float(z) / 8.0f - 1.0f;
                    const bool gap = x >= 10 && y >= 6 && y <= 10 && z >= 6 && z <= 10;
                    volume.at(x, y, z) = gap ? kNaN : std::sqrt(px * px + py * py + pz * pz);
                }
            }
        }
        volume.markMissing(-999.0f);
        MarchingCubesParams params;
        params.isovalue = 0.6f;
        const auto flying = FlyingEdges::extract(volume, params);
        const auto marching = MarchingCubes::extract(volume, params);
        check(!flying.empty() && finiteMesh(flying), "flying edges with missing voxels: every vertex finite and used");
        check(flying.triangleCount() == marching.triangleCount(), "and the same triangles as marching cubes");

        Volume3D whole = volume;
        for (float& v : whole.data) {
            if (std::isnan(v)) v = 0.9f;
        }
        whole.missing.clear();
        check(finiteMesh(FlyingEdges::extract(whole, params)), "without missing voxels nothing is orphaned either");
    }
    {
        const std::array<Vec3f, 8> cube{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        auto grid = oneHex(cube);
        MarchingCubesParams params;
        params.isovalue = 0.5f;
        const auto clean = UnstructuredContour3D::isosurface(grid, params);
        grid.values[6] = kNaN;
        const auto holed = UnstructuredContour3D::isosurface(grid, params);
        check(!clean.empty() && finiteMesh(clean) && finiteMesh(holed) && holed.triangleCount() < clean.triangleCount(),
            "unstructured isosurface: tetrahedra with a NaN value are skipped");
    }

    std::cout << "\ncells\n";
    {
        const std::array<Vec3f, 8> cube{{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        const auto good = oneHex(cube);
        check(good.cellContains(0, {0.25f, 0.5f, 0.75f}) && !good.cellContains(0, {1.5f, 0.5f, 0.5f}), "a unit hexahedron contains its inside");

        // Collapsed onto the diagonal of the unit square: no volume, yet its box is the square.
        std::array<Vec3f, 8> line;
        for (size_t i = 0; i < 8; ++i) {
            const float s = float(i) / 7.0f;
            line[i] = {s, s, 0.0f};
        }
        const auto flat = oneHex(line);
        check(!flat.cellContains(0, {0.9f, 0.1f, 0.0f}), "a degenerate hexahedron (singular Jacobian) contains nothing off itself");
    }

    std::cout << "\ncontour chaining\n";
    {
        // A circle on a 65 x 65 slice: one closed ring however many segments it takes.
        SliceImage2D slice;
        slice.resize(65, 65);
        for (int y = 0; y < 65; ++y) {
            for (int x = 0; x < 65; ++x) {
                const float px = float(x) - 32.0f, py = float(y) - 32.0f;
                slice.at(x, y) = std::sqrt(px * px + py * py);
                slice.positions[static_cast<size_t>(y) * 65 + x] = {float(x), float(y), 0.0f};
            }
        }
        ContourParams params;
        params.isovalues = {20.3f, 9.7f};
        const auto lines = ContourExtractor3D::extractContours(slice, params);
        bool rings = lines.size() == 2;
        for (const auto& line : lines.lines) {
            rings = rings && line.closed && line.points.size() > 40;
            for (size_t i = 1; i < line.points.size(); ++i) {
                const float dx = line.points[i][0] - line.points[i - 1][0], dy = line.points[i][1] - line.points[i - 1][1];
                rings = rings && dx * dx + dy * dy < 2.5f;   // consecutive points share a cell
            }
        }
        check(rings, "each circle chains into one closed ring of neighbouring points");
    }

    std::cout << "\ndataflow ports\n";
    {
        check(FieldDataNode{}.inputPorts().empty() && FieldDataNode{}.outputPorts().size() == 1 &&
                  StructuredGridSource{}.inputPorts().empty() && StructuredGridSource{}.outputPorts().size() == 1 &&
                  SensorDataSourceNode{}.inputPorts().empty() && SensorDataSourceNode{}.outputPorts().size() == 1,
            "source nodes have no inputs and one output");
    }

    return finish("coreTypesRegression");
}
