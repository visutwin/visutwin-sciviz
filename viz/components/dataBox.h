// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The box of the data an entity's viz component draws.
#pragma once

#include <array>
#include <optional>
#include <string>

#include "../types/vectorTypes.h"

namespace visutwin::canvas
{
    class Entity;
}

namespace vis
{
    struct DataBox
    {
        Domain3D box;
        /// The data's axis names and units; empty where it has none.
        std::array<std::string, 3> names, units;
    };

    /// Of the first that has data: volumeRender, isosurface, slice, streamlines, pathlines,
    /// streamSurface, hyperstreamlines, glyphs, unstructuredGrid. Nothing for no data or a box
    /// that is not finite.
    [[nodiscard]] std::optional<DataBox> dataBoxOf(visutwin::canvas::Entity& entity);
}
