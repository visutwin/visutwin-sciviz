//
// Bridge: vis::IsosurfaceMesh -> VisuTwin Canvas engine Mesh/MeshInstance/Entity.
//
// Packs IsosurfaceVertex data into the engine's standard interleaved vertex layout
// and creates GPU buffers, mesh, material, and MeshInstance ready for the forward renderer.
//
// Vertex layout (14 floats = 56 bytes, interleaved):
//   attribute(0) float3  position    offset  0
//   attribute(1) float3  normal      offset 12
//   attribute(2) float2  uv0         offset 24
//   attribute(3) float4  tangent     offset 32
//   attribute(4) float2  uv1         offset 48
//   stride = 56
//
// Unlike tubeMeshBridge (18 floats, 72 bytes with vertex colors), isosurfaces
// use the standard 14-float layout without vertex colors.
//

#pragma once

#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "../algorithms/marchingCubes.h"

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
    /// Parameters for creating the engine-side material for isosurface meshes.
    struct IsosurfaceMaterialParams
    {
        visutwin::canvas::Color baseColor{0.8f, 0.8f, 0.8f, 1.0f};
        float metalness = 0.0f;
        float gloss = 0.6f;        // 0 = rough, 1 = mirror
        bool twoSidedLighting = true;  // isosurfaces often viewed from both sides
        /// If < 1.0, the material is rendered with alpha blending and the given
        /// opacity. Useful for overlaying an isosurface on top of other geometry
        /// (e.g. FTLE ridges over streamline tubes).
        float opacity = 1.0f;
    };

    /// Result of bridging an IsosurfaceMesh to the engine.
    struct IsosurfaceBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        std::shared_ptr<visutwin::canvas::IndexBuffer> indexBuffer;
    };

    /// Convert a vis::IsosurfaceMesh into an engine Mesh + StandardMaterial ready for rendering.
    /// The vertex buffer uses a 14-float interleaved layout (standard, no vertex colors).
    inline IsosurfaceBridgeResult createIsosurfaceMesh(
        visutwin::canvas::GraphicsDevice* device,
        const IsosurfaceMesh& isoMesh,
        const IsosurfaceMaterialParams& matParams = IsosurfaceMaterialParams{})
    {
        using namespace visutwin::canvas;

        IsosurfaceBridgeResult result;

        if (!device || isoMesh.empty()) {
            return result;
        }

        const int vertexCount = static_cast<int>(isoMesh.vertexCount());
        constexpr int floatsPerVertex = 14; // pos3 + normal3 + uv02 + tangent4 + uv12
        constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float)); // 56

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
            const auto& iv = isoMesh.vertices[static_cast<size_t>(i)];

            const float px = iv.position[0];
            const float py = iv.position[1];
            const float pz = iv.position[2];
            const float nx = iv.normal[0];
            const float ny = iv.normal[1];
            const float nz = iv.normal[2];

            // Isosurfaces don't have natural UV parameterization
            constexpr float u0 = 0.0f;
            constexpr float v0 = 0.0f;

            // Compute tangent from normal (cross with up or right)
            // Same approach as tubeMeshBridge: T = normalize(N x up), fallback to right.
            float tx, ty, tz;
            {
                // Cross normal with world-up (0,1,0)
                float cx = -nz;
                float cy = 0.0f;
                float cz = nx;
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

            // Mirror UV0 into UV1
            constexpr float u1 = 0.0f;
            constexpr float v1 = 0.0f;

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
                u1, v1              // attribute(4) uv1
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
        const int indexCount = static_cast<int>(isoMesh.indices.size());
        std::vector<uint8_t> indexBytes(isoMesh.indices.size() * sizeof(uint32_t));
        std::memcpy(indexBytes.data(), isoMesh.indices.data(), indexBytes.size());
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

        // ── Create material ─────────────────────────────────────────────
        auto material = std::make_shared<StandardMaterial>();
        material->setName("isosurfaceMeshMaterial");
        material->setDiffuse(matParams.baseColor);
        material->setMetalness(matParams.metalness);
        material->setUseMetalness(true);
        material->setGloss(matParams.gloss);
        material->setTwoSidedLighting(matParams.twoSidedLighting);

        // Enable alpha blending if requested (FTLE / density envelope
        // overlay use cases). setAlphaMode(BLEND) wires up the proper
        // GPU blend state AND disables depth-write, which matters because
        // otherwise overlapping translucent surfaces occlude each other
        // instead of blending. Just calling setTransparent() flips a flag
        // without configuring the pipeline.
        if (matParams.opacity < 1.0f) {
            material->setOpacity(matParams.opacity);
            material->setAlphaMode(visutwin::canvas::AlphaMode::BLEND);
        }

        // No vertex colors bit — standard 14-float layout

        // ── Assemble result ─────────────────────────────────────────────
        result.mesh = std::move(mesh);
        result.material = std::move(material);
        result.vertexBuffer = std::move(vertexBuffer);
        result.indexBuffer = std::move(indexBuffer);

        return result;
    }

    /// Create a MeshInstance from a bridge result, attached to a graph node.
    /// Caller owns the returned MeshInstance pointer.
    inline visutwin::canvas::MeshInstance* createIsosurfaceMeshInstance(
        const IsosurfaceBridgeResult& bridgeResult,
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
