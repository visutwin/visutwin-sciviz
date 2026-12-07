// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
#include "coloredMesh.h"

#include <algorithm>
#include <string>

#include "framework/components/componentSystem.h"
#include "framework/components/render/renderComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"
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
}
