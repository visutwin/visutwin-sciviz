// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A data set component ("dataSet"): holds a DataSet and, at every update, hands the arrays picked
// by name to the other viz components on its entity: the scalar to isosurface, volumeRender, slice
// and probe (unless a derivedField is there, which takes its place); the vector to streamlines,
// streamSurface, glyphs, probe, particles, derivedField, slice and isosurface (for their LIC); the tensor to
// hyperstreamlines, and to glyphs when no vector is picked; the grid to unstructuredGrid.
//
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "framework/script/script.h"

#include "parkable.h"

#include "../types/dataSet.h"

namespace visutwin::canvas
{
    class Material;
}

namespace vis
{
    class DataSetSource : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("dataSet")

        /// Null stops handing arrays out; what the components hold stays.
        void setDataSet(std::shared_ptr<const DataSet> set) { _set = std::move(set); }
        [[nodiscard]] const std::shared_ptr<const DataSet>& dataSet() const { return _set; }

        /// Hands the arrays out `alpha` (0-1) of the way to `next`'s of the same names, as between
        /// two frames of a time series: the slice and the volume renderer mix as they draw, the
        /// rest get a mixed copy. Tensors and grids stay the set's own. Null or 0: the set alone.
        void setBlend(std::shared_ptr<const DataSet> next, float alpha);
        [[nodiscard]] const std::shared_ptr<const DataSet>& blendDataSet() const { return _next; }
        [[nodiscard]] float blendAlpha() const { return _alpha; }

        /// The array shown as a scalar: empty for the set's first; a vector array's name gives
        /// its magnitude. A name the set does not hold hands nothing out.
        [[nodiscard]] const std::string& scalar() const { return _scalar; }
        void setScalar(std::string name) { _scalar = std::move(name); }
        /// Empty for the set's first vector array.
        [[nodiscard]] const std::string& vector() const { return _vector; }
        void setVector(std::string name) { _vector = std::move(name); }
        /// Empty for the set's first tensor array.
        [[nodiscard]] const std::string& tensor() const { return _tensor; }
        void setTensor(std::string name) { _tensor = std::move(name); }
        /// Empty for the set's first array on an unstructured grid.
        [[nodiscard]] const std::string& grid() const { return _grid; }
        void setGrid(std::string name) { _grid = std::move(name); }

        /// What was handed out at the last update; empty for none.
        [[nodiscard]] const std::string& activeScalar() const { return _activeScalar; }
        [[nodiscard]] const std::string& activeVector() const { return _activeVector; }
        [[nodiscard]] const std::string& activeTensor() const { return _activeTensor; }
        [[nodiscard]] const std::string& activeGrid() const { return _activeGrid; }
        [[nodiscard]] int arrayCount() const { return _set ? static_cast<int>(_set->size()) : 0; }
        /// Space-separated, in the order added.
        [[nodiscard]] std::string names(DataSet::Kind kind) const;

        // What the property table's removal asks of a viz component: this one draws nothing.
        [[nodiscard]] bool ownsRenderComponent() const { return false; }
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const { return nullptr; }

        /// Picks the arrays and hands them out now.
        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        std::shared_ptr<const DataSet> _set;
        std::string _scalar, _vector, _tensor, _grid;
        std::string _activeScalar, _activeVector, _activeTensor, _activeGrid;

        std::shared_ptr<const DataSet> _next;
        float _alpha = 0.0f;

        [[nodiscard]] DataSet::Scalar scalarOf(const DataSet& set, const std::string& name, const VectorField3D* keep);
        // The magnitudes last derived (one for each of two frames), and of which field at which version.
        struct Magnitude
        {
            std::shared_ptr<const Volume3D> volume;
            const VectorField3D* of = nullptr;
            uint64_t version = 0;
        };
        Magnitude _magnitudes[2];

        // The last arrays mixed for the components that cannot, kept while the time stays.
        template <class T>
        struct Mixed
        {
            const T* a = nullptr;
            const T* b = nullptr;
            uint64_t versionA = 0, versionB = 0;
            float alpha = 0.0f;
            std::shared_ptr<const T> data;
        };
        template <class T>
        std::shared_ptr<const T> mixedOf(const std::shared_ptr<const T>& from, const std::shared_ptr<const T>& to, Mixed<T>& mixed) const;
        mutable Mixed<Volume3D> _mixedScalar;
        mutable Mixed<VectorField3D> _mixedVector;
    };
}
