// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
// Unstructured scalar field (tets, pyramids, wedges, hexes) as an entity component: draws the outer
// surface coloured by the field, or an isosurface, after an optional threshold and then a plane clip
// (so interior values show on the cut). Computed on the CPU only when inputs change: for a small grid
// in update(), for a larger one on a worker thread.
// Registered as "unstructuredGrid".
//
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "core/math/vector3.h"
#include "framework/script/script.h"

#include "parkable.h"
#include "surfaceWorker.h"

#include "../data/colorScale.h"
#include "../generators/tubeMeshGenerator.h"   // TubeMesh
#include "../types/unstructuredGrid3d.h"

namespace visutwin::canvas
{
    class Material;
    class StandardMaterial;
}

namespace vis
{
    class UnstructuredGrid : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("unstructuredGrid")

        enum class Show
        {
            Surface = 0,        ///< Outer faces of what threshold and clip leave, coloured by the field.
            Isosurface = 1      ///< Surface at `isovalue`, within what they leave.
        };

        UnstructuredGrid();
        ~UnstructuredGrid() override;

        /// Null draws nothing. Change it in place only after waitForBackgroundReads()
        /// (backgroundReads.h), then bump its `version`. `quantity` and
        /// `unit` title a colour legend.
        void setField(std::shared_ptr<const UnstructuredScalarField3D> field, std::string quantity = {}, std::string unit = {});
        [[nodiscard]] const std::shared_ptr<const UnstructuredScalarField3D>& field() const { return _field; }

        [[nodiscard]] Show show() const { return _show; }
        void setShow(Show value) { _show = value; }
        [[nodiscard]] float isovalue() const { return _isovalue; }
        void setIsovalue(float value) { if (!std::isfinite(value)) return; _isovalue = value; }

        /// Keeps only cells whose every vertex lies in [thresholdMin, thresholdMax].
        [[nodiscard]] bool threshold() const { return _threshold; }
        void setThreshold(bool value) { _threshold = value; }
        [[nodiscard]] float thresholdMin() const { return _thresholdMin; }
        void setThresholdMin(float value) { if (!std::isfinite(value)) return; _thresholdMin = value; }
        [[nodiscard]] float thresholdMax() const { return _thresholdMax; }
        void setThresholdMax(float value) { if (!std::isfinite(value)) return; _thresholdMax = value; }

        /// Keeps the side of the plane its normal points to; crossed cells are cut.
        [[nodiscard]] bool clip() const { return _clip; }
        void setClip(bool value) { _clip = value; }
        /// As fractions (0 to 1) of the grid's box.
        [[nodiscard]] visutwin::canvas::Vector3 clipPosition() const { return {_clipPosition[0], _clipPosition[1], _clipPosition[2]}; }
        void setClipPosition(const visutwin::canvas::Vector3& value);
        [[nodiscard]] visutwin::canvas::Vector3 clipNormal() const { return {_clipNormal[0], _clipNormal[1], _clipNormal[2]}; }
        void setClipNormal(const visutwin::canvas::Vector3& value);

        /// Index into presets::names().
        [[nodiscard]] int transferFunction() const { return _transferFunction; }
        void setTransferFunction(int value);
        /// The value window follows the field's range; off, windowMin / windowMax hold.
        [[nodiscard]] bool autoWindow() const { return _autoWindow; }
        void setAutoWindow(bool value) { _autoWindow = value; }
        [[nodiscard]] float windowMin() const { return _windowMin; }
        void setWindowMin(float value) { if (!std::isfinite(value)) return; _windowMin = value; _autoWindow = false; }
        [[nodiscard]] float windowMax() const { return _windowMax; }
        void setWindowMax(float value) { if (!std::isfinite(value)) return; _windowMax = value; _autoWindow = false; }
        [[nodiscard]] float opacity() const;
        void setOpacity(float value);
        [[nodiscard]] float gloss() const;
        void setGloss(float value);

        /// Not valid with no field.
        [[nodiscard]] ColorScale colorScale() const;

        [[nodiscard]] float valueMin() const { return _valueMin; }
        [[nodiscard]] float valueMax() const { return _valueMax; }
        /// A surface is being made on a worker thread, as for all but small grids; the last one is
        /// drawn meanwhile, and the counts are its.
        [[nodiscard]] bool computing() const { return _worker.running(); }
        /// Makes the surface now if it is due, waiting for it: for tests, scripts and still pictures.
        void computeNow() { refresh(true); }

        /// Cut cells count as the tetrahedra they became.
        [[nodiscard]] int cellCount() const { return _cellCount; }
        [[nodiscard]] int shownCellCount() const { return _shownCellCount; }
        [[nodiscard]] int triangleCount() const { return _triangleCount; }
        [[nodiscard]] uint64_t computeCount() const { return _computeCount; }
        [[nodiscard]] bool ownsRenderComponent() const { return _ownsRenderComponent; }
        /// The material of the instances this component drew.
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const;

        /// What update() does every frame: draws a surface that is done, and starts on one that is due.
        void refresh() { refresh(false); }
        void initialize() override;
        void update(float dt) override;

    private:
        struct Key;
        struct Surface
        {
            TubeMesh mesh;
            int cellCount = 0, shownCellCount = 0;
        };
        void refresh(bool wait);
        [[nodiscard]] static Surface compute(const UnstructuredScalarField3D& field, const Key& key,
            std::pair<float, float> window, const std::atomic<bool>& cancel);
        void draw(const Surface& surface);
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
        detail_components::SurfaceWorker<Surface> _worker;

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
