// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "originPlacement.h"

#include "framework/engine.h"
#include "framework/entity.h"

#include "dataBox.h"

namespace vis
{
    using namespace visutwin::canvas;

    void OriginPlacement::postUpdate(float) { place(); }

    void OriginPlacement::place()
    {
        _placed = false;
        Entity* e = entity();
        const auto own = e ? dataBoxOf(*e) : std::nullopt;
        if (!own) {
            return;
        }
        Vec3d zero;
        Vec3f from{0.0f, 0.0f, 0.0f};
        Engine* engine = e->findEngine();
        Entity* anchor = engine && _anchor ? engine->entityById(_anchor) : nullptr;
        if (const auto anchored = anchor && anchor != e ? dataBoxOf(*anchor) : std::nullopt) {
            zero = anchored->box.origin;
            const Vector3& at = anchor->localPosition();
            from = {at.getX(), at.getY(), at.getZ()};
        } else if (_reference) {
            zero = *_reference;
        } else {
            return;
        }
        for (size_t a = 0; a < 3; ++a) {
            _offset[a] = from[a] + float(own->box.origin[a] - zero[a]);
        }
        e->setLocalPosition(_offset[0], _offset[1], _offset[2]);
        _placed = true;
    }
}
