// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "dataSetSource.h"

#include <algorithm>
#include <cmath>

#include "framework/components/script/scriptComponent.h"
#include "framework/entity.h"

#include "derivedField.h"
#include "glyphs.h"
#include "particles.h"
#include "hyperstreamlines.h"
#include "isosurface.h"
#include "probe.h"
#include "slice.h"
#include "streamSurface.h"
#include "streamlines.h"
#include "unstructuredGrid.h"
#include "volumeRender.h"
#include "../algorithms/lic3d.h"
#include "../temporal/frameBlend.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        /// The entity's script S, unless removed beside its siblings.
        template <class S>
        S* sibling(Entity& entity)
        {
            auto* scripts = entity.script();
            S* script = scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
            return script && !script->parked() ? script : nullptr;
        }
    }

    std::string DataSetSource::names(const DataSet::Kind kind) const
    {
        std::string out;
        if (_set) {
            for (const std::string& name : _set->names(kind)) {
                if (!out.empty()) out += ' ';
                out += name;
            }
        }
        return out;
    }

    void DataSetSource::setBlend(std::shared_ptr<const DataSet> next, const float alpha)
    {
        _next = std::move(next);
        _alpha = std::isfinite(alpha) ? std::clamp(alpha, 0.0f, 1.0f) : 0.0f;
    }

    DataSet::Scalar DataSetSource::scalarOf(const DataSet& set, const std::string& name, const VectorField3D* keep)
    {
        if (DataSet::Scalar scalar = set.scalar(name)) {
            return scalar;
        }
        const DataSet::Vector of = set.vector(name);
        if (!of) {
            return nullptr;
        }
        for (const Magnitude& m : _magnitudes) {
            if (m.of == of.get() && m.version == of->version && m.volume) {
                return m.volume;
            }
        }
        // Not over the other frame's.
        Magnitude& m = _magnitudes[keep && _magnitudes[0].of == keep ? 1 : 0];
        m = {lic3d::speedVolume(*of), of.get(), of->version};
        return m.volume;
    }

    template <class T>
    std::shared_ptr<const T> DataSetSource::mixedOf(const std::shared_ptr<const T>& from, const std::shared_ptr<const T>& to,
        Mixed<T>& mixed) const
    {
        if (!from || !to || to == from) {
            mixed = {};
            return from;
        }
        if (mixed.a != from.get() || mixed.b != to.get() || mixed.versionA != from->version || mixed.versionB != to->version ||
            mixed.alpha != _alpha || !mixed.data) {
            mixed = {from.get(), to.get(), from->version, to->version, _alpha, blendFrames(*from, *to, _alpha)};
        }
        // Arrays not sampled alike cannot be mixed: the set's own.
        return mixed.data ? mixed.data : from;
    }

    void DataSetSource::initialize() { refresh(); }

    void DataSetSource::update(float) { refresh(); }

    void DataSetSource::refresh()
    {
        _activeScalar.clear();
        _activeVector.clear();
        _activeTensor.clear();
        _activeGrid.clear();
        Entity* e = entity();
        if (!_set || !e) {
            return;
        }

        const std::string vectorName = _vector.empty() ? _set->first(DataSet::Kind::Vector) : _vector;
        const DataSet::Vector vector = _set->vector(vectorName);
        const std::string tensorName = _tensor.empty() ? _set->first(DataSet::Kind::Tensor) : _tensor;
        const DataSet::Tensor tensor = _set->tensor(tensorName);

        const std::string scalarName = _scalar.empty() ? _set->first(DataSet::Kind::Scalar) : _scalar;
        // Between two sets: the same arrays of the next one.
        const DataSet* next = _next && _alpha > 0.0f && _next != _set ? _next.get() : nullptr;
        const DataSet::Vector nextMagnitudeOf = next ? next->vector(scalarName) : nullptr;
        const DataSet::Scalar scalar = scalarOf(*_set, scalarName, nextMagnitudeOf.get());
        const DataSet::Scalar nextScalar = next && scalar ? scalarOf(*next, scalarName, _set->vector(scalarName).get()) : nullptr;
        const DataSet::Vector nextVector = next && vector ? next->vector(vectorName) : nullptr;
        auto* probe = sibling<Probe>(*e);
        auto* derived = sibling<DerivedField>(*e);

        // A derivedField hands out its own scalar in the set's place.
        if (scalar && !derived) {
            _activeScalar = scalarName;
            // These two mix the frames as they draw: nothing is copied or uploaded for a time between.
            if (auto* s = sibling<VolumeRender>(*e)) {
                s->setVolume(scalar);
                s->setBlend(nextScalar, _alpha);
            }
            if (auto* s = sibling<Slice>(*e)) {
                s->setVolume(scalar);
                s->setBlend(nextScalar, _alpha);
            }
            auto* surface = sibling<Isosurface>(*e);
            if (surface || probe) {
                const DataSet::Scalar mixed = mixedOf(scalar, nextScalar, _mixedScalar);
                if (surface) surface->setVolume(mixed);
                if (probe) probe->setVolume(mixed);     // a probe reads the scalar when there are both
            } else {
                _mixedScalar = {};
            }
        }
        if (vector) {
            _activeVector = vectorName;
            auto* lines = sibling<Streamlines>(*e);
            auto* surface = sibling<StreamSurfaceComponent>(*e);
            auto* glyphs = sibling<Glyphs>(*e);
            const bool probed = probe && !scalar && !derived;
            if (derived) derived->setField(vector);   // the set's own frame: derived again only when it changes
            if (auto* slice = sibling<Slice>(*e)) slice->setLicField(vector);   // likewise, for its LIC
            if (auto* iso = sibling<Isosurface>(*e)) iso->setLicField(vector);
            auto* particles = sibling<Particles>(*e);
            if (lines || surface || glyphs || probed || particles) {
                const DataSet::Vector mixed = mixedOf(vector, nextVector, _mixedVector);
                if (particles) particles->setField(mixed);
                if (lines) lines->setField(mixed);
                if (surface) surface->setField(mixed);
                if (glyphs) glyphs->setField(mixed);
                if (probed) probe->setField(mixed);
            } else {
                _mixedVector = {};
            }
        }
        if (tensor) {
            _activeTensor = tensorName;
            if (auto* s = sibling<HyperStreamlines>(*e)) s->setField(tensor);
            if (!vector) {
                if (auto* s = sibling<Glyphs>(*e)) s->setTensorField(tensor);
            }
        }
        const std::string gridName = _grid.empty() ? _set->first(DataSet::Kind::Grid) : _grid;
        if (const DataSet::Grid grid = _set->grid(gridName)) {
            _activeGrid = gridName;
            // A grid says nothing of its scalars: the array's name stands for the quantity.
            if (auto* s = sibling<UnstructuredGrid>(*e)) {
                if (s->field() != grid) s->setField(grid, gridName);
            }
        }
    }
}
