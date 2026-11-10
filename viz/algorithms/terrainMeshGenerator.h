//
// Terrain mesh generator — Heightfield2D → colored triangle mesh.
//
// Produces a standard heightfield triangulation (2 tris per cell) with
// central-difference normals and per-vertex elevation coloring via a
// viridis-style scientific colormap.
//
// Output uses the GlyphVertex-compatible layout (position, normal, uv, color)
// for bridging via the 18-float vertex-color path (terrainMeshBridge.h).
//
// Optional skirt geometry creates vertical walls at the grid boundary to
// prevent seeing underneath the terrain from oblique camera angles.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <spdlog/spdlog.h>

#include "../data/colormaps.h"
#include "../types/heightfield2d.h"
#include "../types/vectorTypes.h"

namespace vis
{
    // ── Output types ─────────────────────────────────────────────────

    struct TerrainVertex
    {
        Vec3f position{0, 0, 0};
        Vec3f normal{0, 0, 0};
        Vec2f uv{0, 0};
        Vec4f color{1, 1, 1, 1};
    };

    struct TerrainMesh
    {
        std::vector<TerrainVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    // ── Parameters ───────────────────────────────────────────────────

    struct TerrainMeshParams
    {
        int downsampleFactor = 1;       ///< Reduce resolution before meshing.
        float verticalScale = 1.0f;     ///< Vertical exaggeration.
        float colorMinElev = 0.0f;      ///< Transfer function min (auto if min >= max).
        float colorMaxElev = 0.0f;      ///< Transfer function max.
        bool generateSkirt = true;      ///< Vertical walls at edges.
        float skirtDrop = 5.0f;         ///< Skirt depth below lowest elevation (meters).
    };

    namespace detail_terrain
    {
        /// Compute surface normal via central differences on the heightfield.
        inline Vec3f computeNormal(
            const Heightfield2D& hf,
            const int col, const int row,
            const float cellSize,
            const float verticalScale)
        {
            const int c0 = std::max(col - 1, 0);
            const int c1 = std::min(col + 1, hf.cols - 1);
            const int r0 = std::max(row - 1, 0);
            const int r1 = std::min(row + 1, hf.rows - 1);

            const float dzdx = (hf.at(c1, row) - hf.at(c0, row)) * verticalScale / (cellSize * static_cast<float>(c1 - c0));
            const float dzdy = (hf.at(col, r1) - hf.at(col, r0)) * verticalScale / (cellSize * static_cast<float>(r1 - r0));

            // Normal = normalize(-dzdx, -dzdy, 1)
            const float nx = -dzdx;
            const float ny = -dzdy;
            constexpr float nz = 1.0f;
            const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
            const float inv = (len > 1.0e-8f) ? (1.0f / len) : 1.0f;

            return {nx * inv, ny * inv, nz * inv};
        }
    }

    // ── Generator ────────────────────────────────────────────────────

    /// Generate a triangle mesh from a heightfield with per-vertex viridis coloring.
    inline TerrainMesh generateTerrainMesh(
        const Heightfield2D& srcHf,
        const TerrainMeshParams& params = TerrainMeshParams{})
    {
        TerrainMesh result;

        if (!srcHf.valid()) {
            spdlog::warn("[TerrainMesh] Invalid heightfield");
            return result;
        }

        // Optionally downsample
        const Heightfield2D hf = (params.downsampleFactor > 1)
            ? srcHf.downsample(params.downsampleFactor)
            : srcHf;

        const int nx = hf.cols;
        const int ny = hf.rows;

        if (nx < 2 || ny < 2) {
            spdlog::warn("[TerrainMesh] Heightfield too small: {}x{}", nx, ny);
            return result;
        }

        const auto cellSize = static_cast<float>(hf.cellsize);
        const float vs = params.verticalScale;

        // Auto-detect elevation range if not specified
        float colorMin = params.colorMinElev;
        float colorMax = params.colorMaxElev;
        if (colorMin >= colorMax) {
            const auto [eMin, eMax] = hf.elevationRange();
            colorMin = eMin;
            colorMax = eMax;
        }
        const float colorRange = std::max(colorMax - colorMin, 0.01f);

        spdlog::info("[TerrainMesh] Generating {}x{} mesh (downsample={}), elev=[{:.1f}, {:.1f}]",
            nx, ny, params.downsampleFactor, colorMin, colorMax);

        // ── Allocate vertices ────────────────────────────────────────

        const size_t vertCount = static_cast<size_t>(nx) * static_cast<size_t>(ny);
        const size_t triCount = static_cast<size_t>(nx - 1) * static_cast<size_t>(ny - 1) * 2;

        result.vertices.resize(vertCount);
        result.indices.reserve(triCount * 3);

        // ── Fill vertices ────────────────────────────────────────────

        const auto originX = static_cast<float>(hf.xllcorner);
        const auto originY = static_cast<float>(hf.yllcorner);

        for (int row = 0; row < ny; ++row) {
            for (int col = 0; col < nx; ++col) {
                const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(nx) +
                                   static_cast<size_t>(col);

                float elev = hf.at(col, row);
                if (elev == hf.nodata) {
                    elev = colorMin;  // render NODATA as lowest elevation
                }

                const float wx = originX + static_cast<float>(col) * cellSize;
                const float wy = originY + static_cast<float>(row) * cellSize;
                const float wz = elev * vs;

                auto& v = result.vertices[idx];
                v.position = {wx, wy, wz};
                v.normal = detail_terrain::computeNormal(hf, col, row, cellSize, vs);
                v.uv = {
                    static_cast<float>(col) / static_cast<float>(nx - 1),
                    static_cast<float>(row) / static_cast<float>(ny - 1)
                };

                const float t = std::clamp((elev - colorMin) / colorRange, 0.0f, 1.0f);
                v.color = colormaps::viridis(t);
            }
        }

        // ── Fill indices (2 triangles per cell) ──────────────────────

        for (int row = 0; row < ny - 1; ++row) {
            for (int col = 0; col < nx - 1; ++col) {
                const auto i00 = static_cast<uint32_t>(row * nx + col);
                const auto i10 = static_cast<uint32_t>(row * nx + col + 1);
                const auto i01 = static_cast<uint32_t>((row + 1) * nx + col);
                const auto i11 = static_cast<uint32_t>((row + 1) * nx + col + 1);

                // Triangle 1: (00, 10, 01)
                result.indices.push_back(i00);
                result.indices.push_back(i10);
                result.indices.push_back(i01);

                // Triangle 2: (10, 11, 01)
                result.indices.push_back(i10);
                result.indices.push_back(i11);
                result.indices.push_back(i01);
            }
        }

        // ── Optional skirt geometry ──────────────────────────────────

        if (params.generateSkirt) {
            const auto [eMin, eMax] = hf.elevationRange();
            const float skirtZ = (eMin - params.skirtDrop) * vs;

            auto addSkirtEdge = [&](uint32_t topIdx0, uint32_t topIdx1, const Vec3f& outNormal) {
                const auto& p0 = result.vertices[topIdx0].position;
                const auto& p1 = result.vertices[topIdx1].position;

                const auto baseIdx = static_cast<uint32_t>(result.vertices.size());

                TerrainVertex v0bot, v1bot;
                v0bot.position = {p0[0], p0[1], skirtZ};
                v0bot.normal = outNormal;
                v0bot.uv = {0, 0};
                v0bot.color = {0.15f, 0.15f, 0.15f, 1.0f};  // dark gray skirt

                v1bot.position = {p1[0], p1[1], skirtZ};
                v1bot.normal = outNormal;
                v1bot.uv = {0, 0};
                v1bot.color = {0.15f, 0.15f, 0.15f, 1.0f};

                // Duplicate top vertices with skirt normal
                TerrainVertex v0top = result.vertices[topIdx0];
                v0top.normal = outNormal;
                TerrainVertex v1top = result.vertices[topIdx1];
                v1top.normal = outNormal;

                result.vertices.push_back(v0top);   // baseIdx + 0
                result.vertices.push_back(v1top);   // baseIdx + 1
                result.vertices.push_back(v0bot);   // baseIdx + 2
                result.vertices.push_back(v1bot);   // baseIdx + 3

                result.indices.push_back(baseIdx + 0);
                result.indices.push_back(baseIdx + 1);
                result.indices.push_back(baseIdx + 2);
                result.indices.push_back(baseIdx + 1);
                result.indices.push_back(baseIdx + 3);
                result.indices.push_back(baseIdx + 2);
            };

            // South edge (row 0, normal pointing -Y)
            for (int col = 0; col < nx - 1; ++col) {
                addSkirtEdge(
                    static_cast<uint32_t>(col),
                    static_cast<uint32_t>(col + 1),
                    {0, -1, 0});
            }

            // North edge (row ny-1, normal pointing +Y)
            for (int col = 0; col < nx - 1; ++col) {
                addSkirtEdge(
                    static_cast<uint32_t>((ny - 1) * nx + col + 1),
                    static_cast<uint32_t>((ny - 1) * nx + col),
                    {0, 1, 0});
            }

            // West edge (col 0, normal pointing -X)
            for (int row = 0; row < ny - 1; ++row) {
                addSkirtEdge(
                    static_cast<uint32_t>((row + 1) * nx),
                    static_cast<uint32_t>(row * nx),
                    {-1, 0, 0});
            }

            // East edge (col nx-1, normal pointing +X)
            for (int row = 0; row < ny - 1; ++row) {
                addSkirtEdge(
                    static_cast<uint32_t>(row * nx + (nx - 1)),
                    static_cast<uint32_t>((row + 1) * nx + (nx - 1)),
                    {1, 0, 0});
            }
        }

        spdlog::info("[TerrainMesh] Generated: {} vertices, {} triangles",
            result.vertexCount(), result.triangleCount());

        return result;
    }

}  // namespace vis
