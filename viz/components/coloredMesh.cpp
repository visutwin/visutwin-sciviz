// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
#include "../bridge/vertexFormats.h"
#include "coloredMesh.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"
#include "platform/graphics/indexBuffer.h"
#include "platform/graphics/vertexBuffer.h"
#include "platform/graphics/vertexFormat.h"
#include "scene/mesh.h"
#include "scene/meshInstance.h"
#include "spdlog/spdlog.h"

#include "../bridge/tubeMeshBridge.h"
#include "../bridge/engineShaderBits.h"

namespace vis::detail_components
{
    using namespace visutwin::canvas;

    std::shared_ptr<StandardMaterial> vertexColorMaterial(const char* name, const float gloss, const bool twoSided)
    {
        auto material = std::make_shared<StandardMaterial>();
        material->setName(name);
        material->setDiffuse(Color(1.0f, 1.0f, 1.0f, 1.0f));   // vertex colours carry the colour
        material->setMetalness(0.0f);
        material->setUseMetalness(true);
        material->setGloss(gloss);
        material->setShaderVariantKey(material->shaderVariantKey() | kShaderVariantVertexColors);
        material->setVertexColorGamma(true);
        material->setTwoSidedLighting(twoSided);
        material->setCullMode(twoSided ? CullMode::CULLFACE_NONE : CullMode::CULLFACE_BACK);
        return material;
    }

    void setOpacity(StandardMaterial& material, const float value)
    {
        const float opacity = std::clamp(value, 0.0f, 1.0f);
        const bool blend = opacity < 1.0f;
        material.setOpacity(opacity);
        if (blend != (material.alphaMode() == AlphaMode::BLEND)) {
            material.setAlphaMode(blend ? AlphaMode::BLEND : AlphaMode::OPAQUE);
        }
    }

    void removeDrawn(RenderComponent& render, const Material* material)
    {
        // A copy: removing rebuilds the component's view.
        const std::vector<MeshInstance*> instances = render.meshInstances();
        for (const MeshInstance* instance : instances) {
            if (instance && instance->material() == material) {
                render.removeMeshInstance(instance);
            }
        }
    }

    void show(Entity* e, const TubeMesh& mesh, const std::shared_ptr<StandardMaterial>& material, bool& ownsRender, const char* who)
    {
        if (!e) {
            return;
        }
        auto* render = e->findComponent<RenderComponent>();
        std::shared_ptr<Mesh> drawn;
        if (!mesh.empty()) {
            Engine* engine = e->findEngine();
            GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
            if (!device) {
                spdlog::warn("[{}] entity '{}' has no engine with a graphics device; nothing drawn", who, e->name());
            } else {
                drawn = createEngineMesh(device, mesh).mesh;
            }
        }
        if (!drawn) {
            if (render) {
                removeDrawn(*render, material.get());
            }
            return;
        }
        if (!render) {
            render = static_cast<RenderComponent*>(e->addComponent<RenderComponent>());
            if (!render) {
                spdlog::warn("[{}] entity '{}' cannot have a render component; nothing drawn", who, e->name());
                return;
            }
            ownsRender = true;
        }
        render->setType("asset");
        removeDrawn(*render, material.get());
        render->addMeshInstance(std::make_unique<MeshInstance>(std::move(drawn), material, e));
    }

    std::shared_ptr<StandardMaterial> instanceColorMaterial(const char* name, const float gloss)
    {
        auto material = std::make_shared<StandardMaterial>();
        material->setName(name);
        material->setDiffuse(Color(1.0f, 1.0f, 1.0f, 1.0f));   // replaced by each instance's colour
        material->setMetalness(0.0f);
        material->setUseMetalness(true);
        material->setGloss(gloss);
        material->setShaderVariantKey(material->shaderVariantKey() | kShaderVariantInstancing);
        return material;
    }

    namespace
    {
        /// Position, normal, uv0, tangent, uv1: the layout the instanced vertex stage reads.
        std::shared_ptr<Mesh> uploadShape(GraphicsDevice* device, const GlyphTemplate& shape)
        {
            constexpr size_t kFloats = 14;
            const size_t count = shape.positions.size();
            if (count == 0 || shape.normals.size() != count || shape.indices.empty()) {
                return nullptr;
            }
            std::vector<uint8_t> bytes(count * kFloats * sizeof(float));
            Vector3 low(shape.positions[0][0], shape.positions[0][1], shape.positions[0][2]), high = low;
            for (size_t i = 0; i < count; ++i) {
                const Vec3f& p = shape.positions[i];
                const Vec3f& n = shape.normals[i];
                // Any unit tangent across the normal: nothing here is normal-mapped.
                float tx = -n[2], ty = 0.0f, tz = n[0];
                float length = std::sqrt(tx * tx + tz * tz);
                if (length < 1.0e-6f) {
                    tx = 1.0f, tz = 0.0f, length = 1.0f;
                }
                const float v[kFloats] = {p[0], p[1], p[2], n[0], n[1], n[2], 0.0f, 0.0f, tx / length, ty, tz / length, 1.0f, 0.0f, 0.0f};
                std::memcpy(bytes.data() + i * sizeof(v), v, sizeof(v));
                low = Vector3(std::min(low.getX(), p[0]), std::min(low.getY(), p[1]), std::min(low.getZ(), p[2]));
                high = Vector3(std::max(high.getX(), p[0]), std::max(high.getY(), p[1]), std::max(high.getZ(), p[2]));
            }
            VertexBufferOptions options;
            options.data = std::move(bytes);
            auto vertices = device->createVertexBuffer(standardVertexFormat(),
                static_cast<int>(count), options);
            std::vector<uint8_t> indexBytes(shape.indices.size() * sizeof(uint32_t));
            std::memcpy(indexBytes.data(), shape.indices.data(), indexBytes.size());
            auto indices = device->createIndexBuffer(INDEXFORMAT_UINT32, static_cast<int>(shape.indices.size()), indexBytes);
            if (!vertices || !indices) {
                return nullptr;
            }

            auto mesh = std::make_shared<Mesh>();
            mesh->setVertexBuffer(vertices);
            mesh->setIndexBuffer(indices, 0);
            Primitive primitive;
            primitive.type = PRIMITIVE_TRIANGLES;
            primitive.base = 0;
            primitive.baseVertex = 0;
            primitive.count = static_cast<int>(shape.indices.size());
            primitive.indexed = true;
            mesh->setPrimitive(primitive, 0);
            BoundingBox bounds;
            bounds.setCenter((low + high) * 0.5f);
            bounds.setHalfExtents((high - low) * 0.5f);
            mesh->setAabb(bounds);
            return mesh;
        }
    }

    void showInstanced(Entity* e, const GlyphTemplate& shape, std::shared_ptr<Mesh>& mesh, const std::vector<GlyphInstance>& instances,
        const std::shared_ptr<StandardMaterial>& material, bool& ownsRender, const char* who, InstanceBuffers* reuse)
    {
        if (!e) {
            return;
        }
        auto* render = e->findComponent<RenderComponent>();
        std::shared_ptr<VertexBuffer> buffer;
        if (!instances.empty()) {
            Engine* engine = e->findEngine();
            GraphicsDevice* device = engine ? engine->graphicsDevice().get() : nullptr;
            if (!device) {
                spdlog::warn("[{}] entity '{}' has no engine with a graphics device; nothing drawn", who, e->name());
            } else {
                if (!mesh) {
                    mesh = uploadShape(device, shape);
                }
                const size_t bytes = instances.size() * sizeof(GlyphInstance);
                if (mesh && reuse) {
                    // As the engine's own per-frame buffers: the next slot once a frame has drawn this one.
                    const size_t slots = static_cast<size_t>(std::max(device->maxFramesInFlight(), 1));
                    if (reuse->buffers.size() != slots) {
                        *reuse = {};
                        reuse->buffers.resize(slots);
                    }
                    const int frame = device->renderVersion();
                    if (reuse->written && frame != reuse->lastFrame) {
                        reuse->slot = (reuse->slot + 1) % slots;
                    }
                    reuse->written = true;
                    reuse->lastFrame = frame;
                    auto& kept = reuse->buffers[reuse->slot];
                    if (kept && static_cast<size_t>(kept->numVertices()) >= instances.size()) {
                        kept->writeRange(0, instances.data(), bytes);
                    } else {
                        // Room to grow: a particle count creeps up frame by frame.
                        size_t capacity = 256;
                        while (capacity < instances.size()) capacity *= 2;
                        VertexBufferOptions options;
                        options.usage = BUFFER_DYNAMIC;
                        options.data.assign(capacity * sizeof(GlyphInstance), 0);
                        std::memcpy(options.data.data(), instances.data(), bytes);
                        kept = device->createVertexBuffer(colorInstanceFormat(), static_cast<int>(capacity), options);
                    }
                    buffer = kept;
                } else if (mesh) {
                    VertexBufferOptions options;
                    options.data.resize(bytes);
                    std::memcpy(options.data.data(), instances.data(), bytes);
                    buffer = device->createVertexBuffer(colorInstanceFormat(),
                        static_cast<int>(instances.size()), options);
                }
            }
        }
        if (!buffer) {
            if (render) {
                removeDrawn(*render, material.get());
            }
            return;
        }
        if (!render) {
            render = static_cast<RenderComponent*>(e->addComponent<RenderComponent>());
            if (!render) {
                spdlog::warn("[{}] entity '{}' cannot have a render component; nothing drawn", who, e->name());
                return;
            }
            ownsRender = true;
        }
        render->setType("asset");
        if (reuse) {
            // The instance drawn last time takes the new buffer and count.
            for (MeshInstance* drawn : render->meshInstances()) {
                if (drawn && drawn->material() == material.get() && drawn->mesh() == mesh.get()) {
                    drawn->setInstancing(buffer, static_cast<int>(instances.size()));
                    return;
                }
            }
        }
        removeDrawn(*render, material.get());
        auto instance = std::make_unique<MeshInstance>(mesh, material, e);
        instance->setInstancing(buffer, static_cast<int>(instances.size()));
        render->addMeshInstance(std::move(instance));
    }
}
