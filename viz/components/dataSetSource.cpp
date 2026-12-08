// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
#include "dataSetSource.h"

#include "framework/components/script/scriptComponent.h"
#include "framework/entity.h"

#include "glyphs.h"
#include "hyperstreamlines.h"
#include "isosurface.h"
#include "probe.h"
#include "slice.h"
#include "streamSurface.h"
#include "streamlines.h"
#include "unstructuredGrid.h"
#include "volumeRender.h"
#include "../algorithms/lic3d.h"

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
        DataSet::Scalar scalar = _set->scalar(scalarName);
        if (!scalar) {
            if (const DataSet::Vector of = _set->vector(scalarName)) {
                if (of.get() != _magnitudeOf || of->version != _magnitudeVersion || !_magnitude) {
                    _magnitude = lic3d::speedVolume(*of);
                    _magnitudeOf = of.get();
                    _magnitudeVersion = of->version;
                }
                scalar = _magnitude;
            }
        }

        if (scalar) {
            _activeScalar = scalarName;
            if (auto* s = sibling<Isosurface>(*e)) s->setVolume(scalar);
            if (auto* s = sibling<VolumeRender>(*e)) s->setVolume(scalar);
            if (auto* s = sibling<Slice>(*e)) s->setVolume(scalar);
        }
        if (vector) {
            _activeVector = vectorName;
            if (auto* s = sibling<Streamlines>(*e)) s->setField(vector);
            if (auto* s = sibling<StreamSurfaceComponent>(*e)) s->setField(vector);
            if (auto* s = sibling<Glyphs>(*e)) s->setField(vector);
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
        // A probe reads the scalar when there are both.
        if (auto* probe = sibling<Probe>(*e)) {
            if (scalar) probe->setVolume(scalar);
            else if (vector) probe->setField(vector);
        }
    }
}
