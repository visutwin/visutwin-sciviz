// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Places its entity by the origin of the data drawn on it ("originPlacement"), so data sets
// with different origins line up: the entity's position is the data's origin less the scene's,
// taken in doubles. The scene's origin is that of the data on an anchor entity, or one given.
#pragma once

#include <optional>

#include "framework/entityId.h"
#include "framework/script/script.h"

#include "parkable.h"

#include "../types/vectorTypes.h"

namespace visutwin::canvas
{
    class Material;
}

namespace vis
{
    class OriginPlacement : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("originPlacement")

        /// The entity whose data's origin is the scene's; this one is placed from the anchor's
        /// position, so both belong under one unrotated, unscaled parent. Wins over a reference.
        [[nodiscard]] visutwin::canvas::EntityId anchor() const { return _anchor; }
        void setAnchor(visutwin::canvas::EntityId id) { _anchor = id; }

        /// The scene's origin in the data's coordinates; none (and no anchor) leaves the entity alone.
        [[nodiscard]] const std::optional<Vec3d>& reference() const { return _reference; }
        void setReference(std::optional<Vec3d> origin) { _reference = origin; }

        /// Whether the entity was placed at the last update, and where.
        [[nodiscard]] bool placed() const { return _placed; }
        [[nodiscard]] const Vec3f& offset() const { return _offset; }

        // What the property table's removal asks of a viz component: this one draws nothing.
        [[nodiscard]] bool ownsRenderComponent() const { return false; }
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const { return nullptr; }

        /// Places the entity now.
        void place();
        void postUpdate(float dt) override;

    private:
        visutwin::canvas::EntityId _anchor{};
        std::optional<Vec3d> _reference;
        bool _placed = false;
        Vec3f _offset{0.0f, 0.0f, 0.0f};
    };
}
