// Bridges a TubeMesh to an engine Mesh/MeshInstance with vertex colours.
//
// Vertex layout, 18 floats (72 bytes): position3, normal3, uv0 2, tangent4,
// uv1 2 (aux scalar, ring radius), color4.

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
    struct TubeMaterialParams
    {
        visutwin::canvas::Color baseColor{1.0f, 1.0f, 1.0f, 1.0f};
        float metalness = 0.0f;
        float gloss = 0.5f;
        bool twoSidedLighting = false;
    };

    struct TubeMeshBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        std::shared_ptr<visutwin::canvas::IndexBuffer> indexBuffer;
    };

    /// Converts a TubeMesh to an engine Mesh + StandardMaterial; shaderVariantKey bit 21 enables vertex colours.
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
        constexpr int floatsPerVertex = 18;
        constexpr int bytesPerVertex = floatsPerVertex * static_cast<int>(sizeof(float));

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

            // Tangent = normalize(N x up), falling back to right when N is parallel to up.
            float tx, ty, tz;
            {
                float cx = ny * 0.0f - nz * 1.0f;
                float cy = nz * 0.0f - nx * 0.0f;
                float cz = nx * 1.0f - ny * 0.0f;
                cx = -nz;
                cy = 0.0f;
                cz = nx;
                float len = std::sqrt(cx * cx + cy * cy + cz * cz);

                if (len < 1.0e-6f) {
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
            constexpr float tw = 1.0f; // handedness

            // uv1 is not a texture coordinate: x is the generator's aux scalar (0 if none), y the ring radius.
            // Read by shaders that move the curve rather than the surface.
            const float u1 = tv.uv1[0];
            const float v1 = tv.uv1[1];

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

        std::vector<uint8_t> vertexBytes(interleaved.size() * sizeof(float));
        std::memcpy(vertexBytes.data(), interleaved.data(), vertexBytes.size());

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(vertexBytes);

        auto vertexFormat = std::make_shared<VertexFormat>(bytesPerVertex, true, false);
        auto vertexBuffer = device->createVertexBuffer(vertexFormat, vertexCount, vbOptions);

        const int indexCount = static_cast<int>(tubeMesh.indices.size());
        std::vector<uint8_t> indexBytes(tubeMesh.indices.size() * sizeof(uint32_t));
        std::memcpy(indexBytes.data(), tubeMesh.indices.data(), indexBytes.size());
        auto indexBuffer = device->createIndexBuffer(INDEXFORMAT_UINT32, indexCount, indexBytes);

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

        auto material = std::make_shared<StandardMaterial>();
        material->setName("tubeMeshMaterial");
        material->setDiffuse(matParams.baseColor);
        material->setMetalness(matParams.metalness);
        material->setUseMetalness(true);
        material->setGloss(matParams.gloss);
        material->setTwoSidedLighting(matParams.twoSidedLighting);

        // Shader variant key bit 21: vertex colours.
        constexpr uint64_t VERTEX_COLORS_BIT = 1ull << 21;
        material->setShaderVariantKey(material->shaderVariantKey() | VERTEX_COLORS_BIT);
        // Its colours are authored in gamma space (sRGB colormaps), so the vertex stage decodes them.
        material->setVertexColorGamma(true);

        result.mesh = std::move(mesh);
        result.material = std::move(material);
        result.vertexBuffer = std::move(vertexBuffer);
        result.indexBuffer = std::move(indexBuffer);

        return result;
    }

    /// Creates a MeshInstance attached to a graph node; caller owns the returned pointer.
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
