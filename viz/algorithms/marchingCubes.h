//
// CPU-side Marching Cubes isosurface extraction.
//
// Classic algorithm with 256-entry edge/triangle lookup tables.
// Produces an IsosurfaceMesh from a Volume3D at a given isovalue.
// Vertex positions are mapped to world coordinates via the volume's Domain3D.
// Optional central-difference gradient normals.
//
// No vertex deduplication — duplicate vertices on shared cell edges
// are acceptable for rendering and keep the algorithm simple.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../volume.h"
#include "../types/vectorTypes.h"
#include "marchingCubesTables.h"
#include "parallel.h"

namespace vis
{
    // ── Output types ────────────────────────────────────────────────────

    struct IsosurfaceVertex
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f normal{0.0f, 0.0f, 0.0f};
    };

    struct IsosurfaceMesh
    {
        std::vector<IsosurfaceVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    // ── Parameters ──────────────────────────────────────────────────────

    struct MarchingCubesParams
    {
        float isovalue = 0.5f;
        bool computeNormals = true;    // central-difference gradient normals
        /// Which way the surface faces: its normals and its triangles' counter-clockwise front,
        /// always together. By default toward lower values, out of where the field is high (a
        /// density's surface faces out of the dense region); flipped, toward higher values (a
        /// distance's surface faces out of the near region). The lookup table winds triangles
        /// toward higher values, so the extractors reverse them unless flipped.
        bool flipNormals = false;
    };

    // ── Marching Cubes implementation ───────────────────────────────────

    class MarchingCubes
    {
    public:
        /// Extract an isosurface mesh from a scalar volume.
        /// Returns an empty mesh if the volume is invalid or no surface is found.
        static IsosurfaceMesh extract(
            const Volume3D& volume,
            const MarchingCubesParams& params = MarchingCubesParams{});

    private:
        // ── Grid to world coordinate mapping ────────────────────────────

        static Vec3f gridToWorld(
            const int gx, const int gy, const int gz,
            const Domain3D& domain,
            const float sx, const float sy, const float sz);

        // ── Linear interpolation along an edge ─────────────────────────

        static Vec3f interpolateEdge(
            const Vec3f& p0, const Vec3f& p1,
            const float val0, const float val1,
            const float iso);

        // ── Central-difference gradient normal at a world position ──────

        static Vec3f computeGradientNormal(
            const Volume3D& volume,
            const Vec3f& worldPos,
            const bool flipNormals);
    };
}  // namespace vis
