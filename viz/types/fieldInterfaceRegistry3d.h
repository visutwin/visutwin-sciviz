// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Converts a type-erased AnyData into IVectorField3D / IScalarField3D. AnyData tags values by exact
// typeid, so each registered type is tried explicitly; register new grid types here.

#pragma once

#include <cmath>
#include <memory>

#include "../dataFlow.h"
#include "../volume.h"
#include "curvilinearGrid3d.h"
#include "fieldInterface3d.h"
#include "rectilinearGrid3d.h"
#include "timeVaryingSampler3d.h"
#include "unstructuredGrid3d.h"
#include "vectorField3d.h"

namespace vis
{
    /// nullptr if empty or not a registered vector-field type.
    [[nodiscard]] inline std::shared_ptr<const IVectorField3D>
    asVectorField3D(const AnyData& any)
    {
        if (any.empty()) {
            return nullptr;
        }

        if (any.is<VectorField3D>()) {
            return any.get<VectorField3D>();
        }
        if (any.is<AnalyticVectorField3D>()) {
            return any.get<AnalyticVectorField3D>();
        }
        if (any.is<RectilinearVectorField3D>()) {
            return any.get<RectilinearVectorField3D>();
        }
        if (any.is<CurvilinearVectorField3D>()) {
            return any.get<CurvilinearVectorField3D>();
        }
        if (any.is<UnstructuredVectorField3D>()) {
            return any.get<UnstructuredVectorField3D>();
        }
        return nullptr;
    }

    /// nullptr if empty or not a registered scalar-field type.
    [[nodiscard]] inline std::shared_ptr<const IScalarField3D>
    asScalarField3D(const AnyData& any)
    {
        if (any.empty()) {
            return nullptr;
        }

        if (any.is<Volume3D>()) {
            return any.get<Volume3D>();
        }
        if (any.is<RectilinearScalarField3D>()) {
            return any.get<RectilinearScalarField3D>();
        }
        if (any.is<CurvilinearScalarField3D>()) {
            return any.get<CurvilinearScalarField3D>();
        }
        if (any.is<UnstructuredScalarField3D>()) {
            return any.get<UnstructuredScalarField3D>();
        }
        return nullptr;
    }

    // v = f(x, t) for pathline/FTLE nodes. Only AnalyticVectorField3D depends on t; others are steady.
    // Empty sampler if no registered type matches; `outBounds` gets the field's bounds.

    [[nodiscard]] inline TimeVaryingSampler3D
    asTimeVaryingSampler3D(const AnyData& any,
                           Domain3D* outBounds = nullptr,
                           const bool normalize = false)
    {
        if (any.is<AnalyticVectorField3D>()) {
            auto field = any.get<AnalyticVectorField3D>();
            if (!field || !field->valid()) {
                return {};
            }
            if (outBounds) {
                *outBounds = field->domain;
            }
            return makeTimeVaryingSampler(*field, normalize);
        }

        // The shared_ptr capture keeps the field alive as long as the sampler.
        auto field = asVectorField3D(any);
        if (!field || !field->isValid()) {
            return {};
        }
        if (outBounds) {
            *outBounds = field->bounds();
        }
        return [field, normalize](const Vec3f& pos, float /*t*/) -> Vec3f {
            Vec3f v = field->sampleAt(pos);
            if (normalize) {
                const float l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (l > 0.0f) { v[0] /= l; v[1] /= l; v[2] /= l; }
            }
            return v;
        };
    }

} // namespace vis
