// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
// Uploads an IsosurfaceMesh as an engine mesh and material, in the standard 14-float layout
// (position, normal, uv0, tangent, uv1; no vertex colours).

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "vertexFormats.h"
#include "floatBytes.h"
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
    struct IsosurfaceMaterialParams
    {
        visutwin::canvas::Color baseColor{0.8f, 0.8f, 0.8f, 1.0f};
        float metalness = 0.0f;
        float gloss = 0.6f;        // 0 = rough, 1 = mirror
        bool twoSidedLighting = true;
        /// Below 1, the material is alpha-blended (for overlays such as FTLE ridges).
        float opacity = 1.0f;
    };

    struct IsosurfaceBridgeResult
    {
        std::shared_ptr<visutwin::canvas::Mesh> mesh;
        std::shared_ptr<visutwin::canvas::StandardMaterial> material;
        std::shared_ptr<visutwin::canvas::VertexBuffer> vertexBuffer;
        std::shared_ptr<visutwin::canvas::IndexBuffer> indexBuffer;
    };

    /// The buffers of a mesh as the engine takes them.
    struct PackedIsosurface
    {
        std::vector<uint8_t> vertices, indices;
        int vertexCount = 0, indexCount = 0;
        visutwin::canvas::Vector3 minBounds, maxBounds;

        [[nodiscard]] bool empty() const { return vertexCount == 0; }
    };

    /// Needs no device: for a worker thread, as a large mesh takes a while.
    [[nodiscard]] inline PackedIsosurface packIsosurface(const IsosurfaceMesh& isoMesh)
    {
        using namespace visutwin::canvas;
        PackedIsosurface out;
        if (isoMesh.empty()) {
            return out;
        }

        const int vertexCount = static_cast<int>(isoMesh.vertexCount());
        constexpr int floatsPerVertex = 14; // pos3 + normal3 + uv02 + tangent4 + uv12

        FloatBytes interleaved;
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

            constexpr float u0 = 0.0f;
            constexpr float v0 = 0.0f;

            // T = normalize(N x up), falling back to right when N is parallel to up.
            float tx, ty, tz;
            {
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

        out.vertices = interleaved.take();
        out.indices.resize(isoMesh.indices.size() * sizeof(uint32_t));
        std::memcpy(out.indices.data(), isoMesh.indices.data(), out.indices.size());
        out.vertexCount = vertexCount;
        out.indexCount = static_cast<int>(isoMesh.indices.size());
        out.minBounds = minBounds;
        out.maxBounds = maxBounds;
        return out;
    }

    /// The same in parts of at most `triangles`, to upload one after another. A vertex is in each part that uses it.
    [[nodiscard]] inline std::vector<PackedIsosurface> packIsosurfaceParts(const IsosurfaceMesh& isoMesh, const size_t triangles)
    {
        std::vector<PackedIsosurface> out;
        if (isoMesh.empty()) {
            return out;
        }
        if (isoMesh.triangleCount() <= triangles) {
            out.push_back(packIsosurface(isoMesh));
            return out;
        }
        constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();
        std::vector<uint32_t> to(isoMesh.vertices.size(), kNone);
        IsosurfaceMesh part;
        for (size_t begin = 0; begin < isoMesh.indices.size(); begin += triangles * 3) {
            const size_t end = std::min(begin + triangles * 3, isoMesh.indices.size());
            part.vertices.clear();
            part.indices.clear();
            for (size_t i = begin; i < end; ++i) {
                const uint32_t vertex = isoMesh.indices[i];
                if (to[vertex] == kNone) {
                    to[vertex] = static_cast<uint32_t>(part.vertices.size());
                    part.vertices.push_back(isoMesh.vertices[vertex]);
                }
                part.indices.push_back(to[vertex]);
            }
            for (size_t i = begin; i < end; ++i) to[isoMesh.indices[i]] = kNone;
            out.push_back(packIsosurface(part));
        }
        return out;
    }

    inline IsosurfaceBridgeResult createIsosurfaceMesh(
        visutwin::canvas::GraphicsDevice* device,
        PackedIsosurface packed,
        const IsosurfaceMaterialParams& matParams = IsosurfaceMaterialParams{})
    {
        using namespace visutwin::canvas;

        IsosurfaceBridgeResult result;

        if (!device || packed.empty()) {
            return result;
        }

        VertexBufferOptions vbOptions;
        vbOptions.data = std::move(packed.vertices);

        auto vertexFormat = standardVertexFormat();
        auto vertexBuffer = device->createVertexBuffer(vertexFormat, packed.vertexCount, vbOptions);
        auto indexBuffer = device->createIndexBuffer(INDEXFORMAT_UINT32, packed.indexCount, packed.indices);

        auto mesh = std::make_shared<Mesh>();
        mesh->setVertexBuffer(vertexBuffer);
        mesh->setIndexBuffer(indexBuffer, 0);

        Primitive primitive;
        primitive.type = PRIMITIVE_TRIANGLES;
        primitive.base = 0;
        primitive.baseVertex = 0;
        primitive.count = packed.indexCount;
        primitive.indexed = true;
        mesh->setPrimitive(primitive, 0);

        const auto center = (packed.minBounds + packed.maxBounds) * 0.5f;
        const auto halfExtents = (packed.maxBounds - packed.minBounds) * 0.5f;
        BoundingBox bounds;
        bounds.setCenter(center);
        bounds.setHalfExtents(halfExtents);
        mesh->setAabb(bounds);

        auto material = std::make_shared<StandardMaterial>();
        material->setName("isosurfaceMeshMaterial");
        material->setDiffuse(matParams.baseColor);
        material->setMetalness(matParams.metalness);
        material->setUseMetalness(true);
        material->setGloss(matParams.gloss);
        material->setTwoSidedLighting(matParams.twoSidedLighting);
        // Lit on both sides only if both are drawn.
        material->setCullMode(matParams.twoSidedLighting ? visutwin::canvas::CullMode::CULLFACE_NONE : visutwin::canvas::CullMode::CULLFACE_BACK);

        // setAlphaMode(BLEND), not setTransparent(): it also sets blend state and disables depth
        // write, so overlapping translucent surfaces blend instead of occluding.
        if (matParams.opacity < 1.0f) {
            material->setOpacity(matParams.opacity);
            material->setAlphaMode(visutwin::canvas::AlphaMode::BLEND);
        }


        result.mesh = std::move(mesh);
        result.material = std::move(material);
        result.vertexBuffer = std::move(vertexBuffer);
        result.indexBuffer = std::move(indexBuffer);

        return result;
    }

    inline IsosurfaceBridgeResult createIsosurfaceMesh(
        visutwin::canvas::GraphicsDevice* device,
        const IsosurfaceMesh& isoMesh,
        const IsosurfaceMaterialParams& matParams = IsosurfaceMaterialParams{})
    {
        return device ? createIsosurfaceMesh(device, packIsosurface(isoMesh), matParams) : IsosurfaceBridgeResult{};
    }

    /// Caller owns the returned MeshInstance.
    inline visutwin::canvas::MeshInstance* createIsosurfaceMeshInstance(
        const IsosurfaceBridgeResult& bridgeResult,
        visutwin::canvas::GraphNode* node = nullptr)
    {
        if (!bridgeResult.mesh || !bridgeResult.material) {
            return nullptr;
        }

        return new visutwin::canvas::MeshInstance(bridgeResult.mesh, bridgeResult.material, node);
    }
}
