// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Finding a viz component on an entity, as the components do among themselves.
#pragma once

#include "framework/components/script/scriptComponent.h"
#include "framework/entity.h"

namespace vis::detail_components
{
    /// The entity's script S, or null: a parked one counts as removed.
    template <class S>
    [[nodiscard]] S* scriptOf(visutwin::canvas::Entity& entity)
    {
        auto* scripts = entity.script();
        S* script = scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
        return script && !script->parked() ? script : nullptr;
    }
}
