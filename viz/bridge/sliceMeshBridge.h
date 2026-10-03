//
// Bridge between vis::SliceMesh and the Canvas engine.
//
// Converts a cutting-plane SliceMesh (with per-vertex transfer-function
// colors) into engine Mesh + Material ready for rendering.
//
// Uses the same 18-float vertex layout as TubeMeshBridge:
//   attribute(0) float3  position    offset  0
//   attribute(1) float3  normal      offset 12
//   attribute(2) float2  uv0         offset 24
//   attribute(3) float4  tangent     offset 32
//   attribute(4) float2  uv1         offset 48
//   attribute(5) float4  color       offset 56
//   stride = 72 bytes
//
// The material has PC_FEATURE_VERTEX_COLORS enabled (shader variant bit 21).
//

#pragma once

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../algorithms/cuttingPlane3d.h"

#include "scene/graphNode.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "scene/materials/standardMaterial.h"
#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/indexBuffer.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "core/math/vector3.h"
#include "core/shape/boundingBox.h"

namespace vis
{
    /// Parameters for the slice mesh material.
    struct SliceMaterialParams
    {
        visutwin::canvas::Color baseColor{1.0f, 1.0f, 1.0f, 1.0f};
        float metalness = 0.0f;
        float gloss = 0.3f;     // Slightly rough for readability
        bool twoSidedLighting = true;
    };

    /// Result of bridging a SliceMesh to the engine.
    struct SliceMeshBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        std::shared_ptr<visutwin::canvas::IndexBuffer> indexBuffer;
    };

    /// Convert a vis::SliceMesh into engine Mesh + StandardMaterial.
    inline SliceMeshBridgeResult createSliceMesh(
        visutwin::canvas::GraphicsDevice* device,
        const SliceMesh& sliceMesh,
        const SliceMaterialParams& matParams = SliceMaterialParams{})
    {
        using namespace visutwin::canvas;

        SliceMeshBridgeResult result;

        if (!device || sliceMesh.empty()) {
            return result;
        }

        const int vertexCount = static_cast<int>(sliceMesh.vertexCount());
        constexpr int floatsPerVertex = 18;  // pos3+normal3+uv02+tangent4+uv12+color4
        constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float)); // 72

        // ── Pack interleaved vertex data ────────────────────────────────
        std::vector<float> interleaved;
        interleaved.reserve(static_cast<size_t>(vertexCount) * floatsPerVertex);

        Vector3 minBounds(
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max());
        Vector3 maxBounds(
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest());

        for (int i = 0; i < vertexCount; ++i) {
            const auto& sv = sliceMesh.vertices[static_cast<size_t>(i)];

            const float px = sv.position[0];
            const float py = sv.position[1];
            const float pz = sv.position[2];
            const float nx = sv.normal[0];
            const float ny = sv.normal[1];
            const float nz = sv.normal[2];
            const float u0 = sv.uv[0];
            const float v0 = sv.uv[1];

            // Tangent from normal (cross with up, fallback to right)
            float tx, ty, tz;
            {
                float cx = -nz;
                float cy = 0.0f;
                float cz = nx;
                float len = std::sqrt(cx*cx + cy*cy + cz*cz);

                if (len < 1.0e-6f) {
                    cx = 0.0f;
                    cy = -nz;
                    cz = ny;
                    len = std::sqrt(cx*cx + cy*cy + cz*cz);
                }

                if (len > 1.0e-6f) {
                    const float inv = 1.0f / len;
                    tx = cx*inv;  ty = cy*inv;  tz = cz*inv;
                } else {
                    tx = 1.0f;  ty = 0.0f;  tz = 0.0f;
                }
            }
            constexpr float tw = 1.0f;

            const float u1 = u0;
            const float v1 = v0;

            const float cr = sv.color[0];
            const float cg = sv.color[1];
            const float cb = sv.color[2];
            const float ca = sv.color[3];

            minBounds = Vector3(
                std::min(minBounds.getX(), px),
                std::min(minBounds.getY(), py),
                std::min(minBounds.getZ(), pz));
            maxBounds = Vector3(
                std::max(maxBounds.getX(), px),
                std::max(maxBounds.getY(), py),
                std::max(maxBounds.getZ(), pz));

            interleaved.insert(interleaved.end(), {
                px, py, pz,         // attribute(0) position
                nx, ny, nz,         // attribute(1) normal
                u0, v0,             // attribute(2) uv0
                tx, ty, tz, tw,     // attribute(3) tangent
                u1, v1,             // attribute(4) uv1
                cr, cg, cb, ca      // attribute(5) color
            });
        }

        // ── Create vertex buffer ────────────────────────────────────────
        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(vertexBytes);

        auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
        auto vertexBuffer = device->createVertexBuffer(vertexFormat, vertexCount, vbOptions);

        // ── Create index buffer ─────────────────────────────────────────
        const int indexCount = static_cast<int>(sliceMesh.indices.size());
        std::vector<uint8_t> indexBytes(sliceMesh.indices.size() * sizeof(uint32_t));
        std::memcpy(indexBytes.data(), sliceMesh.indices.data(), indexBytes.size());
        auto indexBuffer = device->createIndexBuffer(INDEXFORMAT_UINT32, indexCount, indexBytes);

        // ── Create mesh ─────────────────────────────────────────────────
        auto mesh = std::make_shared<Mesh>();
        mesh->setVertexBuffer(vertexBuffer);
        mesh->setIndexBuffer(indexBuffer, 0);

        Primitive primitive;
        primitive.type = PRIMITIVE_TRIANGLES;
        primitive.base = 0;
        primitive.baseVertex = 0;
        primitive.count = indexCount;
        primitive.indexed = true;
        mesh->setPrimitive(primitive, 0);

        const auto center = (minBounds + maxBounds) * 0.5f;
        const auto halfExtents = (maxBounds - minBounds) * 0.5f;
        BoundingBox bounds;
        bounds.setCenter(center);
        bounds.setHalfExtents(halfExtents);
        mesh->setAabb(bounds);

        // ── Create material with vertex colors enabled ──────────────────
        auto material = std::make_shared<StandardMaterial>();
        material->setName("sliceMeshMaterial");
        material->setDiffuse(matParams.baseColor);
        material->setMetalness(matParams.metalness);
        material->setUseMetalness(true);
        material->setGloss(matParams.gloss);
        material->setTwoSidedLighting(matParams.twoSidedLighting);

        constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
        material->setShaderVariantKey(material->shaderVariantKey() | VERTEX_COLORS_BIT);
        // Its colours are authored in gamma space (sRGB colormaps), so the vertex stage decodes them.
        material->setVertexColorGamma(true);

        // ── Assemble result ─────────────────────────────────────────────
        result.mesh = std::move(mesh);
        result.material = std::move(material);
        result.vertexBuffer = std::move(vertexBuffer);
        result.indexBuffer = std::move(indexBuffer);

        return result;
    }

    /// Create a MeshInstance from a slice bridge result.
    inline visutwin::canvas::MeshInstance* createSliceMeshInstance(
        const SliceMeshBridgeResult& bridgeResult,
        visutwin::canvas::GraphNode* node = nullptr)
    {
        if (!bridgeResult.mesh || !bridgeResult.material) {
            return nullptr;
        }

        return new visutwin::canvas::MeshInstance(
            bridgeResult.mesh.get(),
            bridgeResult.material.get(),
            node
        );
    }
}
