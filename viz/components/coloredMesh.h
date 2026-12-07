// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// Shared by vertex-coloured mesh components (slice, glyphs, unstructuredGrid): the material and render-component setup.
#pragma once

#include <memory>

#include "../generators/tubeMeshGenerator.h"   // TubeMesh: position, normal, colour

namespace visutwin::canvas
{
    class Entity;
    class Material;
    class RenderComponent;
    class StandardMaterial;
}

namespace vis::detail_components
{
    /// A material whose colour is the mesh's vertex colours (authored sRGB, as the presets are).
    [[nodiscard]] std::shared_ptr<visutwin::canvas::StandardMaterial> vertexColorMaterial(const char* name, float gloss,
        bool twoSided);

    /// Opacity below 1 blends (and stops depth writes); the mode is switched only when it changes.
    void setOpacity(visutwin::canvas::StandardMaterial& material, float opacity);

    /// Removes the instances drawn with `material`; others on the entity stay.
    void removeDrawn(visutwin::canvas::RenderComponent& render, const visutwin::canvas::Material* material);

    /// Draws `mesh` with `material` via the entity's render component, adding one if absent (sets
    /// `ownsRender`). Empty mesh or no graphics device draws nothing; `who` names the component in warnings.
    void show(visutwin::canvas::Entity* entity, const TubeMesh& mesh,
        const std::shared_ptr<visutwin::canvas::StandardMaterial>& material, bool& ownsRender, const char* who);
}
