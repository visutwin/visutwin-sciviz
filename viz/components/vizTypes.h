// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// viz's component types (isosurface, volumeRender, colorLegend), registered with the engine's
// property table so entities get them by name and expose their properties by name.
#pragma once

namespace vis
{
    /// Registers viz's types with the engine's property table. Call once before creating
    /// entities that use them; later calls do nothing.
    void registerVizTypes();
}
