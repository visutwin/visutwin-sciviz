// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// Shared by vertex-coloured mesh components (slice, glyphs, unstructuredGrid): the material and render-component setup.
#pragma once

#include <memory>
#include <vector>

#include "../algorithms/glyphGenerator3d.h"    // GlyphTemplate, GlyphInstance
#include "../generators/tubeMeshGenerator.h"   // TubeMesh: position, normal, colour

namespace visutwin::canvas
{
    class Entity;
    class Material;
    class Mesh;
    class RenderComponent;
    class StandardMaterial;
    class VertexBuffer;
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

    /// A material whose colour is each instance's (authored sRGB), alpha included.
    [[nodiscard]] std::shared_ptr<visutwin::canvas::StandardMaterial> instanceColorMaterial(const char* name, float gloss);

    /// Instance buffers kept between draws, for what is drawn anew every frame: one per frame in
    /// flight, since a buffer a frame still draws must not be rewritten.
    struct InstanceBuffers
    {
        std::vector<std::shared_ptr<visutwin::canvas::VertexBuffer>> buffers;
        size_t slot = 0;
        int lastFrame = 0;
        bool written = false;
    };

    /// Draws `shape` once per instance, in one draw call. The shape is uploaded when `mesh` is
    /// null and kept there; no instances or no graphics device draws nothing. With `reuse`, the
    /// instances are written into buffers kept there and the mesh instance stays, instead of both
    /// being made anew.
    void showInstanced(visutwin::canvas::Entity* entity, const GlyphTemplate& shape, std::shared_ptr<visutwin::canvas::Mesh>& mesh,
        const std::vector<GlyphInstance>& instances, const std::shared_ptr<visutwin::canvas::StandardMaterial>& material,
        bool& ownsRender, const char* who, InstanceBuffers* reuse = nullptr);
}
