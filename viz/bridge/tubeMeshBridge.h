//
// Bridge: vis::TubeMesh -> VisuTwin Canvas engine Mesh/MeshInstance/Entity.
//
// Packs TubeVertex data into the engine's interleaved vertex layout (with vertex colors)
// and creates GPU buffers, mesh, material, and MeshInstance ready for the forward renderer.
//
// Vertex layout (18 floats = 72 bytes, interleaved):
//   attribute(0) float3  position    offset  0
//   attribute(1) float3  normal      offset 12
//   attribute(2) float2  uv0         offset 24
//   attribute(3) float4  tangent     offset 32
//   attribute(4) float2  uv1         offset 48   (aux scalar, ring radius)
//   attribute(5) float4  color       offset 56
//   stride = 72
//

#pragma once

#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../generators/tubeMeshGenerator.h"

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
    /// Parameters for creating the engine-side material for tube meshes.
    struct TubeMaterialParams
    {
        visutwin::canvas::Color baseColor{1.0f, 1.0f, 1.0f, 1.0f};
        float metalness = 0.0f;
        float gloss = 0.5f;     // 0 = rough, 1 = mirror
        bool twoSidedLighting = false;
    };

    /// Result of bridging a TubeMesh to the engine.
    struct TubeMeshBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        std::shared_ptr<visutwin::canvas::IndexBuffer> indexBuffer;
    };

    /// Convert a vis::TubeMesh into an engine Mesh + StandardMaterial ready for rendering.
    /// The vertex buffer uses an 18-float interleaved layout with vertex colors at attribute(5).
    /// The material has shaderVariantKey bit 21 set to enable PC_FEATURE_VERTEX_COLORS in the shader.
    inline TubeMeshBridgeResult createEngineMesh(
        visutwin::canvas::GraphicsDevice* device,
        const TubeMesh& tubeMesh,
        const TubeMaterialParams& matParams = TubeMaterialParams{})
    {
        using namespace visutwin::canvas;

        TubeMeshBridgeResult result;

        if (!device || tubeMesh.empty()) {
            return result;
        }

        const int vertexCount = static_cast<int>(tubeMesh.vertexCount());
        constexpr int floatsPerVertex = 18; // pos3 + normal3 + uv02 + tangent4 + uv12 + color4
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
            const auto& tv = tubeMesh.vertices[static_cast<size_t>(i)];

            const float px = tv.position[0];
            const float py = tv.position[1];
            const float pz = tv.position[2];
            const float nx = tv.normal[0];
            const float ny = tv.normal[1];
            const float nz = tv.normal[2];
            const float u0 = tv.uv[0];
            const float v0 = tv.uv[1];

            // Compute tangent from normal (cross with up or right)
            // For tubes, the tangent is perpendicular to the normal in the surface plane.
            // We derive it from the normal: T = normalize(N x up), with fallback to right.
            float tx, ty, tz;
            {
                // Cross normal with world-up (0,1,0)
                float cx = ny * 0.0f - nz * 1.0f;   // = -nz
                float cy = nz * 0.0f - nx * 0.0f;    // = 0 (simplified)
                float cz = nx * 1.0f - ny * 0.0f;    // = nx
                cx = -nz;
                cy = 0.0f;
                cz = nx;
                float len = std::sqrt(cx * cx + cy * cy + cz * cz);

                if (len < 1.0e-6f) {
                    // Normal is parallel to up — use right axis instead
                    cx = 0.0f;
                    cy = -nz;
                    cz = ny;
                    len = std::sqrt(cx * cx + cy * cy + cz * cz);
                }

                if (len > 1.0e-6f) {
                    const float inv = 1.0f / len;
                    tx = cx * inv;
                    ty = cy * inv;
                    tz = cz * inv;
                } else {
                    tx = 1.0f;
                    ty = 0.0f;
                    tz = 0.0f;
                }
            }
            constexpr float tw = 1.0f; // tangent handedness

            // uv1 is the tube's second channel, not a second texture coordinate:
            // x is whatever the generator's aux scalar produced, y the radius the
            // ring was swept at. A shader that has to move the curve rather than
            // the surface reads them; nothing else does, and a mesh built without
            // an aux scalar leaves x at zero.
            const float u1 = tv.uv1[0];
            const float v1 = tv.uv1[1];

            // Vertex color (RGBA)
            const float cr = tv.color[0];
            const float cg = tv.color[1];
            const float cb = tv.color[2];
            const float ca = tv.color[3];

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
        const int indexCount = static_cast<int>(tubeMesh.indices.size());
        std::vector<uint8_t> indexBytes(tubeMesh.indices.size() * sizeof(uint32_t));
        std::memcpy(indexBytes.data(), tubeMesh.indices.data(), indexBytes.size());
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
        material->setName("tubeMeshMaterial");
        material->setDiffuse(matParams.baseColor);
        material->setMetalness(matParams.metalness);
        material->setUseMetalness(true);
        material->setGloss(matParams.gloss);
        material->setTwoSidedLighting(matParams.twoSidedLighting);

        // Enable vertex colors via shader variant key bit 21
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

    /// Create a MeshInstance from a bridge result, attached to a graph node.
    /// Caller owns the returned MeshInstance pointer.
    inline visutwin::canvas::MeshInstance* createMeshInstance(
        const TubeMeshBridgeResult& bridgeResult,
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
