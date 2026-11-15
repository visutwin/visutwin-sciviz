// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// An unstructured scalar field (tetrahedra, pyramids, wedges and hexahedra with a value at every
// vertex: what a finite-element or finite-volume solver writes), as a component of an entity.
// What is drawn is the grid's outer surface coloured by the field, or an isosurface of it
// (`show`), after the grid has been narrowed down, in this order:
//
//   threshold   only the cells whose values lie from thresholdMin to thresholdMax
//   clip        only the part on the far side of a plane (clipPosition, as fractions of the box,
//               and clipNormal), the cells it crosses cut along it
//
// so that a clipped grid shows the field on the cut, and a threshold the cells of a range, in
// the middle of the mesh where its outer surface says nothing. Worked out on the CPU
// (algorithms/unstructuredFilters.h, unstructuredContour3d.h), and only when the grid or what
// shapes the picture change. Registered as "unstructuredGrid".
//
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "../data/colorScale.h"
#include "../types/unstructuredGrid3d.h"

namespace visutwin::canvas
{
    class StandardMaterial;
}

namespace vis
{
    class UnstructuredGrid : public visutwin::canvas::Script
    {
    public:
        SCRIPT_NAME("unstructuredGrid")

        enum class Show
        {
            Surface = 0,        ///< The outer faces of what the threshold and the clip leave, coloured by the field.
            Isosurface = 1      ///< The surface where the field crosses `isovalue`, within what they leave.
        };

        UnstructuredGrid();
        ~UnstructuredGrid() override;

        /// The field; null draws nothing. Changing it in place must be followed by a change of
        /// its `version`. `quantity` and `unit`, when given, title a colour legend.
        void setField(std::shared_ptr<const UnstructuredScalarField3D> field, std::string quantity = {}, std::string unit = {});
        [[nodiscard]] const std::shared_ptr<const UnstructuredScalarField3D>& field() const { return _field; }

        [[nodiscard]] Show show() const { return _show; }
        void setShow(Show value) { _show = value; }
        /// The value the isosurface is drawn at.
        [[nodiscard]] float isovalue() const { return _isovalue; }
        void setIsovalue(float value) { _isovalue = value; }

        /// Keeps only the cells whose every vertex has a value from thresholdMin to thresholdMax.
        [[nodiscard]] bool threshold() const { return _threshold; }
        void setThreshold(bool value) { _threshold = value; }
        [[nodiscard]] float thresholdMin() const { return _thresholdMin; }
        void setThresholdMin(float value) { _thresholdMin = value; }
        [[nodiscard]] float thresholdMax() const { return _thresholdMax; }
        void setThresholdMax(float value) { _thresholdMax = value; }

        /// Keeps only the part on the side of a plane its normal points to.
        [[nodiscard]] bool clip() const { return _clip; }
        void setClip(bool value) { _clip = value; }
        /// A point the plane passes through, as fractions (0 to 1) of the grid's box.
        [[nodiscard]] visutwin::canvas::Vector3 clipPosition() const { return {_clipPosition[0], _clipPosition[1], _clipPosition[2]}; }
        void setClipPosition(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 clipNormal() const { return {_clipNormal[0], _clipNormal[1], _clipNormal[2]}; }
        void setClipNormal(const visutwin::canvas::Vector3& value);

        /// The colours: an index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        /// The value window follows the field's range; off, windowMin / windowMax hold.
        [[nodiscard]] bool autoWindow() const { return _autoWindow; }
        void setAutoWindow(bool value) { _autoWindow = value; }
        [[nodiscard]] float windowMin() const { return _windowMin; }
        void setWindowMin(float value) { _windowMin = value; _autoWindow = false; }
        [[nodiscard]] float windowMax() const { return _windowMax; }
        void setWindowMax(float value) { _windowMax = value; _autoWindow = false; }
        [[nodiscard]] float opacity() const;
        void setOpacity(float value);
        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        /// What the colours mean now. Not valid with no field.
        [[nodiscard]] ColorScale colorScale() const;

        /// The field's smallest and largest value.
        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }
        /// The grid's cells, and those the threshold and the clip left (cut cells counted as the
        /// tetrahedra they became).
        [[nodiscard]] int cellCount() const { return _cellCount; }
        [[nodiscard]] int shownCellCount() const { return _shownCellCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }

        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        void compute();
        [[nodiscard]] std::pair<float, float> window() const;

        std::shared_ptr<const UnstructuredScalarField3D> _field;
        std::string _quantity, _unit;
        Show _show = Show::Surface;
        float _isovalue = 0.0f;
        bool _threshold = false;
        float _thresholdMin = 0.0f, _thresholdMax = 1.0f;
        bool _clip = false;
        Vec3f _clipPosition{0.5f, 0.5f, 0.5f};
        Vec3f _clipNormal{1.0f, 0.0f, 0.0f};
        int _transferFunction = 0;
        bool _autoWindow = true;
        float _windowMin = 0.0f, _windowMax = 1.0f;

        std::shared_ptr<visutwin::canvas::StandardMaterial> _material;

        struct Key
        {
            const UnstructuredScalarField3D* field = nullptr;
            uint64_t version = 0;
            Show show = Show::Surface;
            float isovalue = 0.0f;
            bool threshold = false;
            float thresholdMin = 0.0f, thresholdMax = 0.0f;
            bool clip = false;
            Vec3f clipPosition{};
            Vec3f clipNormal{};
            int transferFunction = 0;
            bool autoWindow = true;
            float windowMin = 0.0f, windowMax = 0.0f;
            bool operator==(const Key&) const = default;
        };
        Key _computed;
        bool _hasComputed = false;

        const UnstructuredScalarField3D* _rangeOf = nullptr;
        uint64_t _rangeVersion = 0;
        float _valueMin = 0.0f, _valueMax = 0.0f;
        int _cellCount = 0;
        int _shownCellCount = 0;
        int _triangleCount = 0;
        uint64_t _computeCount = 0;
        bool _ownsRenderComponent = false;
    };
}
