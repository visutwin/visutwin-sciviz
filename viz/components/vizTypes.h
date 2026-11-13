// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// viz's component types, made known to visutwin-canvas through its property table
// (framework/properties/propertyTable.h); each one's script is registered with an engine's
// script registry the first time an entity of that engine is given the component. After the call, an
// entity is given one by name like any engine component ("isosurface", through the table's
// addTo or vt_component_add), and its properties are read and written by name
// ("isosurface.isovalue"), listed by describeEntityProperties and the C API's schema calls.
//
//   isosurface     vis::Isosurface: the surface where a scalar volume crosses a value
//   volumeRender   vis::VolumeRender: direct volume rendering through a transfer function
//   colorLegend    vis::ColorLegend: what another entity's colours mean, in a corner of the screen
//
#pragma once

namespace vis
{
    /// Registers viz's types with the engine's property table. Call once before creating
    /// entities that use them; later calls do nothing.
    void registerVizTypes();
}
