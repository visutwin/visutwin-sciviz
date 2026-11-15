// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// What the components that draw one mesh coloured at its vertices share (slice, glyphs,
// unstructuredGrid): the material that shows vertex colours, and putting the mesh on the entity's
// render component (added when the entity has none).
//
#pragma once

#include <memory>

#include "../generators/tubeMeshGenerator.h"   // TubeMesh: position, normal, colour

namespace visutwin::canvas
{
    class Entity;
    class StandardMaterial;
}

namespace vis::detail_components
{
    /// A material whose colour is the mesh's vertex colours (authored sRGB, as the presets are).
    [[nodiscard]] std::shared_ptr<visutwin::canvas::StandardMaterial> vertexColorMaterial(const char* name, float gloss,
        bool twoSided);

    /// Opacity below 1 blends (and stops depth writes); the mode is switched only when it changes.
    void setOpacity(visutwin::canvas::StandardMaterial& material, float opacity);

    /// Draws `mesh` on the entity with `material`, through its render component, which is added
    /// when it has none (`ownsRender` then set). An empty mesh, or an entity with no graphics
    /// device, draws nothing. `who` names the component in warnings.
    void show(visutwin::canvas::Entity* entity, const TubeMesh& mesh,
        const std::shared_ptr<visutwin::canvas::StandardMaterial>& material, bool& ownsRender, const char* who);
}
