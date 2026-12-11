// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "dataBox.h"
#include "scriptLookup.h"

#include <cmath>

#include "framework/components/script/scriptComponent.h"
#include "framework/entity.h"

#include "glyphs.h"
#include "hyperstreamlines.h"
#include "isosurface.h"
#include "particles.h"
#include "pathlines.h"
#include "slice.h"
#include "streaklines.h"
#include "streamSurface.h"
#include "streamlines.h"
#include "unstructuredGrid.h"
#include "volumeRender.h"

namespace vis
{
    using namespace visutwin::canvas;
    using detail_components::scriptOf;

    std::optional<DataBox> dataBoxOf(Entity& entity)
    {
        DataBox out;
        const Volume3D* volume = nullptr;
        if (const auto* render = scriptOf<VolumeRender>(entity); render && render->volume()) {
            volume = render->volume().get();
        } else if (const auto* surface = scriptOf<Isosurface>(entity); surface && surface->volume()) {
            volume = surface->volume().get();
        } else if (const auto* slice = scriptOf<Slice>(entity); slice && slice->volume()) {
            volume = slice->volume().get();
        }
        const Domain3D* domain = nullptr;
        if (volume) {
            domain = &volume->domain;
            out.names = volume->axisNames;
            out.units = volume->axisUnits;
        } else {
            const VectorField3D* field = nullptr;
            if (const auto* lines = scriptOf<Streamlines>(entity); lines && lines->fieldBox()) {
                domain = lines->fieldBox();
                field = lines->fieldTraced();
            } else if (const auto* paths = scriptOf<Pathlines>(entity); paths && paths->fieldBox()) {
                domain = paths->fieldBox();
                field = paths->fieldTraced();
            } else if (const auto* streaks = scriptOf<Streaklines>(entity); streaks && streaks->fieldBox()) {
                domain = streaks->fieldBox();
                field = streaks->fieldTraced();
            } else if (const auto* particles = scriptOf<Particles>(entity); particles && particles->field()) {
                domain = &particles->field()->domain;
                field = particles->field().get();
            } else if (const auto* sheet = scriptOf<StreamSurfaceComponent>(entity); sheet && sheet->field()) {
                domain = &sheet->field()->domain;
                field = sheet->field().get();
            } else if (const auto* hyper = scriptOf<HyperStreamlines>(entity); hyper && hyper->field()) {
                domain = &hyper->field()->domain;   // a tensor field's axes have no names
            } else if (const auto* glyphs = scriptOf<Glyphs>(entity); glyphs && glyphs->field()) {
                domain = &glyphs->field()->domain;
                field = glyphs->field().get();
            } else if (const auto* glyphs = scriptOf<Glyphs>(entity); glyphs && glyphs->tensorField()) {
                domain = &glyphs->tensorField()->domain;
            } else if (const auto* grid = scriptOf<UnstructuredGrid>(entity); grid && grid->field()) {
                domain = &grid->field()->domain;    // nor an unstructured grid's
            }
            if (field) {
                out.names = field->axisNames;
                out.units = field->axisUnits;
            }
        }
        if (!domain) {
            return std::nullopt;
        }
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(domain->min[a]) || !std::isfinite(domain->max[a])) {
                return std::nullopt;
            }
        }
        out.box = *domain;
        return out;
    }
}
