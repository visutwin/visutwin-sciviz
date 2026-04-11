// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Registry helpers that convert a type-erased AnyData into an abstract
// IVectorField3D / IScalarField3D.
//
// Why a helper rather than a polymorphic AnyData::get<Base>():
//   AnyData stores values tagged by exact typeid (no RTTI walk). A
//   polymorphic lookup would require either storing the base-class
//   pointer alongside every value or adding a type-info table. The
//   helpers below are a simpler, zero-cost alternative — each branch
//   tests an exact type tag and the resulting shared_ptr is implicitly
//   converted to the base class pointer (UB-free because we go through
//   the concrete shared_ptr<Derived> before the upcast).
//
// Adding a new grid type is now a one-line edit here instead of a new
// branch in every consumer node.
//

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
    /// Convert an AnyData value holding any registered vector-field type
    /// into a `shared_ptr<const IVectorField3D>`.
    ///
    /// Returns nullptr if the AnyData is empty, invalid, or holds a type
    /// not registered below.
    [[nodiscard]] inline std::shared_ptr<const IVectorField3D>
    asVectorField3D(const AnyData& any)
    {
        if (any.empty()) {
            return nullptr;
        }

        // Exact-tag dispatch. Each branch retrieves the concrete
        // shared_ptr<Derived> and relies on the implicit derived-to-base
        // shared_ptr conversion to return the interface view.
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

    /// Convert an AnyData value holding any registered scalar-field type
    /// into a `shared_ptr<const IScalarField3D>`.
    ///
    /// Returns nullptr if the AnyData is empty, invalid, or holds a type
    /// not registered below.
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

    // ── Time-varying sampler registry ─────────────────────────────────
    //
    // Pathline / streakline / FTLE nodes integrate through physical time
    // and need a sampler of the form v = f(x, t). Only AnalyticVectorField3D
    // truly varies velocity with `t` — every other concrete field is
    // steady (time parameter ignored). This helper encodes that once so
    // the consumer nodes never have to special-case analytic fields.
    //
    // On success the optional `outBounds` receives the source field's
    // bounding box and an empty sampler is returned if no registered
    // type matches.

    [[nodiscard]] inline TimeVaryingSampler3D
    asTimeVaryingSampler3D(const AnyData& any,
                           Domain3D* outBounds = nullptr,
                           const bool normalize = false)
    {
        // Analytic fields: forward time to the procedural sampleFn so
        // features like a swaying tornado centre actually move with t.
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

        // Every other registered type is steady — wrap its sampleAt()
        // into a sampler that ignores the time parameter. The shared_ptr
        // capture keeps the field alive for the lifetime of the sampler.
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
