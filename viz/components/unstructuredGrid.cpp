// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
#include "unstructuredGrid.h"
#include "finite.h"

#include <cmath>
#include <limits>
#include <tuple>

#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"

#include "../algorithms/unstructuredContour3d.h"
#include "../algorithms/unstructuredFilters.h"
#include "../data/transferFunctionPresets.h"
#include "coloredMesh.h"

namespace vis
{
    using namespace visutwin::canvas;

    namespace
    {
        // Up to this many cells take a few milliseconds: less than the frame of delay a worker adds.
        constexpr size_t kInlineCells = size_t{1} << 14;
    }

    UnstructuredGrid::UnstructuredGrid()
        : _material(detail_components::vertexColorMaterial("unstructuredGrid", 0.25f, true))
    {
        const auto names = presets::names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "viridis") _transferFunction = static_cast<int>(i);
        }
    }

    UnstructuredGrid::~UnstructuredGrid() = default;

    void UnstructuredGrid::setField(std::shared_ptr<const UnstructuredScalarField3D> field, std::string quantity, std::string unit)
    {
        _field = std::move(field);
        _quantity = std::move(quantity);
        _unit = std::move(unit);
    }

    void UnstructuredGrid::setClipPosition(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _clipPosition = {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f),
            std::clamp(value.getZ(), 0.0f, 1.0f)};
    }

    void UnstructuredGrid::setClipNormal(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        const Vec3f n{value.getX(), value.getY(), value.getZ()};
        if (const float length = vecmath::length(n); std::isfinite(length) && length > 1.0e-12f) {
            _clipNormal = n;
        }
    }

    void UnstructuredGrid::setTransferFunction(const int value)
    {
        _transferFunction = std::clamp(value, 0, static_cast<int>(presets::names().size()) - 1);
    }

    float UnstructuredGrid::opacity() const { return _material->opacity(); }
    void UnstructuredGrid::setOpacity(const float value) { if (!std::isfinite(value)) return; detail_components::setOpacity(*_material, value); }
    float UnstructuredGrid::gloss() const { return _material->gloss(); }
    void UnstructuredGrid::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    std::pair<float, float> UnstructuredGrid::window() const
    {
        return _autoWindow ? std::pair{_valueMin, _valueMax} : std::pair{_windowMin, _windowMax};
    }

    ColorScale UnstructuredGrid::colorScale() const
    {
        ColorScale scale;
        if (!_field || !_field->valid()) {
            return scale;
        }
        scale.colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        std::tie(scale.min, scale.max) = window();
        scale.quantity = _quantity;
        scale.unit = _unit;
        scale.valid = true;
        return scale;
    }

    void UnstructuredGrid::initialize() { refresh(); }
    void UnstructuredGrid::update(float /*dt*/) { refresh(); }

    void UnstructuredGrid::refresh(const bool wait)
    {
        if (const auto surface = _worker.take(wait, "unstructuredGrid")) {
            draw(*surface);
        }
        if (!_field || !_field->valid()) {
            _worker.discard();
            if (_hasComputed) {
                _hasComputed = false;
                _cellCount = _shownCellCount = _triangleCount = 0;
                _valueMin = _valueMax = 0.0f;
                _rangeOf = nullptr;
                detail_components::show(entity(), TubeMesh{}, _material, _ownsRenderComponent, "unstructuredGrid");
            }
            return;
        }
        if (_rangeOf != _field.get() || _rangeVersion != _field->version) {
            float lo = std::numeric_limits<float>::infinity(), hi = -lo;
            for (const float v : _field->values) {
                if (std::isfinite(v)) {
                    lo = std::min(lo, v);
                    hi = std::max(hi, v);
                }
            }
            _valueMin = lo <= hi ? lo : 0.0f;
            _valueMax = lo <= hi ? hi : 0.0f;
            _rangeOf = _field.get();
            _rangeVersion = _field->version;
        }
        const Key key{_field.get(), _field->version, _show, _isovalue, _threshold, _thresholdMin, _thresholdMax, _clip,
            _clipPosition, _clipNormal, _transferFunction, _autoWindow, _windowMin, _windowMax};
        // One at a time; a change meanwhile starts the next when it is done.
        if ((_hasComputed && key == _computed) || _worker.running()) {
            return;
        }
        _computed = key;
        _hasComputed = true;
        if (wait || _field->cellCount() <= kInlineCells) {
            draw(compute(*_field, key, window(), std::atomic<bool>{false}));
            return;
        }
        _worker.start(_field, [field = _field, key, window = window()](const std::atomic<bool>& cancel) {
            return compute(*field, key, window, cancel);
        });
    }

    UnstructuredGrid::Surface UnstructuredGrid::compute(const UnstructuredScalarField3D& field, const Key& key,
        const std::pair<float, float> window, const std::atomic<bool>& cancel)
    {
        Surface out;
        out.cellCount = static_cast<int>(field.cellCount());

        const UnstructuredScalarField3D* grid = &field;
        UnstructuredScalarField3D thresholded, clipped;
        if (key.threshold) {
            thresholded = thresholdCells(*grid, std::min(key.thresholdMin, key.thresholdMax), std::max(key.thresholdMin, key.thresholdMax));
            grid = &thresholded;
        }
        if (key.clip && grid->valid() && !cancel) {
            const Domain3D& d = field.domain;
            Plane3D plane;
            for (size_t a = 0; a < 3; ++a) {
                plane.point[a] = d.min[a] + key.clipPosition[a] * (d.max[a] - d.min[a]);
            }
            plane.normal = vecmath::normalize(key.clipNormal);
            clipped = clipByPlane(*grid, plane);
            grid = &clipped;
        }
        out.shownCellCount = grid->valid() ? static_cast<int>(grid->cellCount()) : 0;
        if (!grid->valid() || cancel) {
            return out;
        }

        const auto [lo, hi] = window;
        const float span = hi > lo ? hi - lo : 1.0f;
        const TransferFunction1D colors = presets::byName(presets::names()[static_cast<size_t>(key.transferFunction)]);
        TubeMesh& mesh = out.mesh;
        if (key.show == Show::Surface) {
            const UnstructuredSlice surface = boundarySurface(*grid);
            mesh.vertices.resize(surface.positions.size());
            for (size_t i = 0; i < surface.positions.size(); ++i) {
                TubeVertex& v = mesh.vertices[i];
                v.position = surface.positions[i];
                v.normal = surface.normals[i];
                v.color = colors.sample(std::clamp((surface.values[i] - lo) / span, 0.0f, 1.0f));
                v.uv1 = {surface.values[i], 0.0f};
            }
            mesh.indices = surface.indices;
        } else {
            MarchingCubesParams params;
            params.isovalue = key.isovalue;
            const IsosurfaceMesh surface = UnstructuredContour3D::isosurface(*grid, params);
            const Vec4f color = colors.sample(std::clamp((key.isovalue - lo) / span, 0.0f, 1.0f));
            mesh.vertices.resize(surface.vertices.size());
            for (size_t i = 0; i < surface.vertices.size(); ++i) {
                mesh.vertices[i].position = surface.vertices[i].position;
                mesh.vertices[i].normal = surface.vertices[i].normal;
                mesh.vertices[i].color = color;
                mesh.vertices[i].uv1 = {key.isovalue, 0.0f};
            }
            mesh.indices = surface.indices;
        }
        return out;
    }

    void UnstructuredGrid::draw(const Surface& surface)
    {
        ++_computeCount;
        _cellCount = surface.cellCount;
        _shownCellCount = surface.shownCellCount;
        _triangleCount = static_cast<int>(surface.mesh.triangleCount());
        detail_components::show(entity(), surface.mesh, _material, _ownsRenderComponent, "unstructuredGrid");
    }

    const Material* UnstructuredGrid::drawnMaterial() const { return _material.get(); }
}
