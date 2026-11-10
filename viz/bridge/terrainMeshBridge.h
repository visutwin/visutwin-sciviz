//
// Bridge: vis::TerrainMesh → VisuTwin Canvas engine Mesh.
//
// Converts terrain mesh geometry with per-vertex elevation coloring into
// engine-compatible GPU resources.  Uses the 18-float vertex layout with
// vertex colors, identical to glyphFieldBridge.h.
//
// Vertex layout (18 floats = 72 bytes, interleaved):
//   attribute(0) float3  position    offset  0
//   attribute(1) float3  normal      offset 12
//   attribute(2) float2  uv0         offset 24
//   attribute(3) float4  tangent     offset 32
//   attribute(4) float2  uv1         offset 48
//   attribute(5) float4  color       offset 56
//   stride = 72
//

#pragma once

#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../algorithms/terrainMeshGenerator.h"

#include "core/math/color.h"
#include "core/math/vector3.h"
#include "core/shape/boundingBox.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/indexBuffer.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/materials/standardMaterial.h"

namespace vis
{
    struct TerrainMaterialParams
    {
        visutwin::canvas::Color baseColor{1.0f, 1.0f, 1.0f, 1.0f};
        float metalness = 0.0f;
        float gloss = 0.3f;            ///< Terrain is generally matte.
        bool twoSidedLighting = false;
    };

    struct TerrainBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        std::shared_ptr<visutwin::canvas::IndexBuffer> indexBuffer;
    };

    /// Convert a TerrainMesh into engine Mesh + StandardMaterial with vertex colors.
    inline TerrainBridgeResult createTerrainEngineMesh(
        visutwin::canvas::GraphicsDevice* device,
        const TerrainMesh& terrainMesh,
        const TerrainMaterialParams& matParams = TerrainMaterialParams{})
    {
        using namespace visutwin::canvas;

        TerrainBridgeResult result;
        if (!device || terrainMesh.empty()) return result;

        constexpr int floatsPerVertex = 18;
        constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float));

        // ── Pack interleaved vertex data ────────────────────────────

        std::vector<float> interleaved;
        interleaved.reserve(terrainMesh.vertexCount() * floatsPerVertex);

        float bboxMinX = std::numeric_limits<float>::max();
        float bboxMinY = std::numeric_limits<float>::max();
        float bboxMinZ = std::numeric_limits<float>::max();
        float bboxMaxX = -std::numeric_limits<float>::max();
        float bboxMaxY = -std::numeric_limits<float>::max();
        float bboxMaxZ = -std::numeric_limits<float>::max();

        for (const auto& tv : terrainMesh.vertices) {
            bboxMinX = std::min(bboxMinX, tv.position[0]);
            bboxMinY = std::min(bboxMinY, tv.position[1]);
            bboxMinZ = std::min(bboxMinZ, tv.position[2]);
            bboxMaxX = std::max(bboxMaxX, tv.position[0]);
            bboxMaxY = std::max(bboxMaxY, tv.position[1]);
            bboxMaxZ = std::max(bboxMaxZ, tv.position[2]);

            // position
            interleaved.push_back(tv.position[0]);
            interleaved.push_back(tv.position[1]);
            interleaved.push_back(tv.position[2]);
            // normal
            interleaved.push_back(tv.normal[0]);
            interleaved.push_back(tv.normal[1]);
            interleaved.push_back(tv.normal[2]);
            // uv0
            interleaved.push_back(tv.uv[0]);
            interleaved.push_back(tv.uv[1]);
            // tangent (computed from normal × up)
            float tx, ty, tz;
            {
                const float nx = tv.normal[0];
                const float nz = tv.normal[2];
                const float ny = tv.normal[1];
                float cx = -nz;
                float cy = 0.0f;
                float cz = nx;
                float len = std::sqrt(cx * cx + cy * cy + cz * cz);
                if (len < 1.0e-6f) {
                    cx = 0.0f;
                    cy = -nz;
                    cz = ny;
                    len = std::sqrt(cx * cx + cy * cy + cz * cz);
                }
                if (len > 1.0e-6f) {
                    const float inv = 1.0f / len;
                    tx = cx * inv; ty = cy * inv; tz = cz * inv;
                } else {
                    tx = 1.0f; ty = 0.0f; tz = 0.0f;
                }
            }
            interleaved.push_back(tx);
            interleaved.push_back(ty);
            interleaved.push_back(tz);
            interleaved.push_back(1.0f);   // tangent handedness
            // uv1
            interleaved.push_back(0.0f);
            interleaved.push_back(0.0f);
            // color
            interleaved.push_back(tv.color[0]);
            interleaved.push_back(tv.color[1]);
            interleaved.push_back(tv.color[2]);
            interleaved.push_back(tv.color[3]);
        }

        // ── Create vertex buffer ────────────────────────────────────

        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(vertexBytes);

        auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
        result.vertexBuffer = device->createVertexBuffer(
            vertexFormat, static_cast<int>(terrainMesh.vertexCount()), vbOptions);
        if (!result.vertexBuffer) return result;

        // ── Create index buffer ─────────────────────────────────────

        const auto indexCount = static_cast<int>(terrainMesh.indices.size());
        std::vector<uint8_t> indexBytes(terrainMesh.indices.size() * sizeof(uint32_t));
        std::memcpy(indexBytes.data(), terrainMesh.indices.data(), indexBytes.size());
        result.indexBuffer = device->createIndexBuffer(INDEXFORMAT_UINT32, indexCount, indexBytes);

        // ── Create mesh ─────────────────────────────────────────────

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

        // ── Create material (with vertex colors) ────────────────────

        result.material = std::make_shared<StandardMaterial>();
        result.material->setName("terrainMaterial");
        result.material->setDiffuse(matParams.baseColor);
        result.material->setMetalness(matParams.metalness);
        result.material->setUseMetalness(true);
        result.material->setGloss(matParams.gloss);
        result.material->setTwoSidedLighting(matParams.twoSidedLighting);

        // Enable vertex colors via shader variant bit 21
        constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
        result.material->setShaderVariantKey(
            result.material->shaderVariantKey() | VERTEX_COLORS_BIT);
        // Its colours are authored in gamma space (sRGB colormaps), so the vertex stage decodes them.
        result.material->setVertexColorGamma(true);

        return result;
    }

    /// Create a MeshInstance for the terrain, attached to a graph node.
    inline visutwin::canvas::MeshInstance* createTerrainMeshInstance(
        const TerrainBridgeResult& bridgeResult,
        visutwin::canvas::GraphNode* node = nullptr)
    {
        if (!bridgeResult.mesh || !bridgeResult.material) return nullptr;

        auto* mi = new visutwin::canvas::MeshInstance(
            bridgeResult.mesh.get(),
            bridgeResult.material.get(),
            node);
        mi->setCastShadows(true);
        return mi;
    }

}  // namespace vis
