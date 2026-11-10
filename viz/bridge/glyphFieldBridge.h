//
// Bridge: vis::GlyphMesh / GlyphLineMesh → VisuTwin Canvas engine Mesh.
//
// Converts batched glyph geometry into engine-compatible GPU resources.
//
// Two output types:
//   1. Triangle glyphs (arrows, ellipsoids) → PRIMITIVE_TRIANGLES
//      Uses 18-float vertex layout with vertex colors.
//
//   2. Line glyphs (hedgehog plots) → PRIMITIVE_LINES
//      Uses 18-float vertex layout with vertex colors.
//
// Follows the TubeMeshBridge pattern exactly:
//   - 18-float interleaved vertex layout (72 bytes/vertex)
//   - PC_FEATURE_VERTEX_COLORS via shader variant bit 21
//   - StandardMaterial with configurable PBR properties
//
#pragma once

#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../algorithms/glyphGenerator3d.h"

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "core/shape/boundingBox.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/indexBuffer.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/materials/material.h"
#include "scene/materials/standardMaterial.h"

namespace vis
{
    /// Material parameters for glyph rendering.
    struct GlyphMaterialParams
    {
        visutwin::canvas::Color baseColor{1.0f, 1.0f, 1.0f, 1.0f};
        float metalness = 0.0f;
        float gloss     = 0.5f;    // arrows/ellipsoids benefit from some specular
        bool  twoSidedLighting = true;
    };

    /// Result of bridging a GlyphMesh to the engine.
    struct GlyphBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        std::shared_ptr<visutwin::canvas::IndexBuffer> indexBuffer;  ///< Null for line meshes.
        uint32_t glyphCount = 0;
    };

    // ─── Helper: pack GlyphVertex into 18-float interleaved layout ────

    namespace detail
    {
        inline void packGlyphVertex(std::vector<float>& out, const GlyphVertex& gv)
        {
            // attribute(0) float3 position
            out.push_back(gv.position[0]);
            out.push_back(gv.position[1]);
            out.push_back(gv.position[2]);
            // attribute(1) float3 normal
            out.push_back(gv.normal[0]);
            out.push_back(gv.normal[1]);
            out.push_back(gv.normal[2]);
            // attribute(2) float2 uv0
            out.push_back(gv.uv[0]);
            out.push_back(gv.uv[1]);
            // attribute(3) float4 tangent — not meaningful for glyphs
            out.push_back(0.0f);
            out.push_back(0.0f);
            out.push_back(0.0f);
            out.push_back(1.0f);
            // attribute(4) float2 uv1
            out.push_back(0.0f);
            out.push_back(0.0f);
            // attribute(5) float4 color
            out.push_back(gv.color[0]);
            out.push_back(gv.color[1]);
            out.push_back(gv.color[2]);
            out.push_back(gv.color[3]);
        }
    } // namespace detail

    // ═══════════════════════════════════════════════════════════════════
    // Triangle Glyph Mesh (arrows, ellipsoids)
    // ═══════════════════════════════════════════════════════════════════

    /// Create an engine Mesh from a batched triangle GlyphMesh.
    inline GlyphBridgeResult createGlyphMesh(
        visutwin::canvas::GraphicsDevice* device,
        const GlyphMesh& glyphMesh,
        const GlyphMaterialParams& matParams = GlyphMaterialParams{})
    {
        using namespace visutwin::canvas;

        GlyphBridgeResult result;
        if (!device || glyphMesh.empty()) return result;

        constexpr int floatsPerVertex = 18;
        constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float));

        // ── Pack interleaved vertex data ──────────────────────────────
        std::vector<float> interleaved;
        interleaved.reserve(glyphMesh.vertexCount() * floatsPerVertex);

        float bboxMinX = std::numeric_limits<float>::max();
        float bboxMinY = std::numeric_limits<float>::max();
        float bboxMinZ = std::numeric_limits<float>::max();
        float bboxMaxX = -std::numeric_limits<float>::max();
        float bboxMaxY = -std::numeric_limits<float>::max();
        float bboxMaxZ = -std::numeric_limits<float>::max();

        for (const auto& gv : glyphMesh.vertices) {
            bboxMinX = std::min(bboxMinX, gv.position[0]);
            bboxMinY = std::min(bboxMinY, gv.position[1]);
            bboxMinZ = std::min(bboxMinZ, gv.position[2]);
            bboxMaxX = std::max(bboxMaxX, gv.position[0]);
            bboxMaxY = std::max(bboxMaxY, gv.position[1]);
            bboxMaxZ = std::max(bboxMaxZ, gv.position[2]);

            detail::packGlyphVertex(interleaved, gv);
        }

        // ── Create vertex buffer ──────────────────────────────────────
        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(vertexBytes);

        auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
        result.vertexBuffer = device->createVertexBuffer(
            vertexFormat, static_cast<int>(glyphMesh.vertexCount()), vbOptions);
        if (!result.vertexBuffer) return result;

        // ── Create index buffer ───────────────────────────────────────
        const auto indexCount = static_cast<int>(glyphMesh.indexCount());
        // Use 32-bit indices (glyph meshes can exceed 65K vertices)
        result.indexBuffer = device->createIndexBuffer(INDEXFORMAT_UINT32, indexCount);
        if (result.indexBuffer) {
            std::vector<uint8_t> indexBytes(indexCount * sizeof(uint32_t));
            std::memcpy(indexBytes.data(), glyphMesh.indices.data(), indexBytes.size());
            result.indexBuffer->setData(indexBytes);
        }

        // ── Create mesh ───────────────────────────────────────────────
        result.mesh = std::make_shared<Mesh>();
        result.mesh->setVertexBuffer(result.vertexBuffer);
        if (result.indexBuffer) {
            result.mesh->setIndexBuffer(result.indexBuffer, 0);
        }

        Primitive primitive;
        primitive.type = PRIMITIVE_TRIANGLES;
        primitive.base = 0;
        primitive.baseVertex = 0;
        primitive.count = indexCount;
        primitive.indexed = true;
        result.mesh->setPrimitive(primitive, 0);

        // AABB
        BoundingBox bounds;
        bounds.setCenter(Vector3(
            (bboxMinX + bboxMaxX) * 0.5f,
            (bboxMinY + bboxMaxY) * 0.5f,
            (bboxMinZ + bboxMaxZ) * 0.5f));
        bounds.setHalfExtents(Vector3(
            (bboxMaxX - bboxMinX) * 0.5f + 0.01f,
            (bboxMaxY - bboxMinY) * 0.5f + 0.01f,
            (bboxMaxZ - bboxMinZ) * 0.5f + 0.01f));
        result.mesh->setAabb(bounds);

        // ── Create material ───────────────────────────────────────────
        result.material = std::make_shared<StandardMaterial>();
        result.material->setName("glyphMaterial");
        result.material->setDiffuse(matParams.baseColor);
        result.material->setMetalness(matParams.metalness);
        result.material->setUseMetalness(true);
        result.material->setGloss(matParams.gloss);
        result.material->setTwoSidedLighting(matParams.twoSidedLighting);

        constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
        result.material->setShaderVariantKey(
            result.material->shaderVariantKey() | VERTEX_COLORS_BIT);
        // Its colours are authored in gamma space (sRGB colormaps), so the vertex stage decodes them.
        result.material->setVertexColorGamma(true);

        result.glyphCount = glyphMesh.glyphCount;
        return result;
    }

    // ═══════════════════════════════════════════════════════════════════
    // Line Glyph Mesh (hedgehog plots)
    // ═══════════════════════════════════════════════════════════════════

    /// Create an engine Mesh from a hedgehog GlyphLineMesh.
    /// Renders as PRIMITIVE_LINES (non-indexed).
    inline GlyphBridgeResult createHedgehogMesh(
        visutwin::canvas::GraphicsDevice* device,
        const GlyphLineMesh& lineMesh,
        const GlyphMaterialParams& matParams = GlyphMaterialParams{})
    {
        using namespace visutwin::canvas;

        GlyphBridgeResult result;
        if (!device || lineMesh.empty()) return result;

        constexpr int floatsPerVertex = 18;
        constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float));

        // ── Pack interleaved vertex data ──────────────────────────────
        std::vector<float> interleaved;
        interleaved.reserve(lineMesh.vertexCount() * floatsPerVertex);

        float bboxMinX = std::numeric_limits<float>::max();
        float bboxMinY = std::numeric_limits<float>::max();
        float bboxMinZ = std::numeric_limits<float>::max();
        float bboxMaxX = -std::numeric_limits<float>::max();
        float bboxMaxY = -std::numeric_limits<float>::max();
        float bboxMaxZ = -std::numeric_limits<float>::max();

        for (const auto& gv : lineMesh.vertices) {
            bboxMinX = std::min(bboxMinX, gv.position[0]);
            bboxMinY = std::min(bboxMinY, gv.position[1]);
            bboxMinZ = std::min(bboxMinZ, gv.position[2]);
            bboxMaxX = std::max(bboxMaxX, gv.position[0]);
            bboxMaxY = std::max(bboxMaxY, gv.position[1]);
            bboxMaxZ = std::max(bboxMaxZ, gv.position[2]);

            detail::packGlyphVertex(interleaved, gv);
        }

        // ── Create vertex buffer ──────────────────────────────────────
        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(vertexBytes);

        auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
        result.vertexBuffer = device->createVertexBuffer(
            vertexFormat, static_cast<int>(lineMesh.vertexCount()), vbOptions);
        if (!result.vertexBuffer) return result;

        // ── Create mesh (non-indexed lines) ───────────────────────────
        result.mesh = std::make_shared<Mesh>();
        result.mesh->setVertexBuffer(result.vertexBuffer);

        Primitive primitive;
        primitive.type = PRIMITIVE_LINES;
        primitive.base = 0;
        primitive.baseVertex = 0;
        primitive.count = static_cast<int>(lineMesh.vertexCount());
        primitive.indexed = false;
        result.mesh->setPrimitive(primitive, 0);

        BoundingBox bounds;
        bounds.setCenter(Vector3(
            (bboxMinX + bboxMaxX) * 0.5f,
            (bboxMinY + bboxMaxY) * 0.5f,
            (bboxMinZ + bboxMaxZ) * 0.5f));
        bounds.setHalfExtents(Vector3(
            (bboxMaxX - bboxMinX) * 0.5f + 0.01f,
            (bboxMaxY - bboxMinY) * 0.5f + 0.01f,
            (bboxMaxZ - bboxMinZ) * 0.5f + 0.01f));
        result.mesh->setAabb(bounds);

        // ── Create material ───────────────────────────────────────────
        result.material = std::make_shared<StandardMaterial>();
        result.material->setName("hedgehogMaterial");
        result.material->setDiffuse(matParams.baseColor);
        result.material->setMetalness(matParams.metalness);
        result.material->setUseMetalness(true);
        result.material->setGloss(0.1f);  // lines look better with low gloss
        result.material->setTwoSidedLighting(true);

        constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
        result.material->setShaderVariantKey(
            result.material->shaderVariantKey() | VERTEX_COLORS_BIT);
        // Its colours are authored in gamma space (sRGB colormaps), so the vertex stage decodes them.
        result.material->setVertexColorGamma(true);

        result.glyphCount = lineMesh.lineCount;
        return result;
    }

    /// Create a MeshInstance from a glyph bridge result for entity attachment.
    inline visutwin::canvas::MeshInstance* createGlyphMeshInstance(
        const GlyphBridgeResult& result,
        visutwin::canvas::Entity* node = nullptr)
    {
        if (!result.mesh || !result.material) return nullptr;
        auto* mi = new visutwin::canvas::MeshInstance(
            result.mesh.get(), result.material.get(), node);
        mi->setCastShadows(false);
        return mi;
    }

} // namespace vis
