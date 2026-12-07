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

    void UnstructuredGrid::refresh()
    {
        if (!_field || !_field->valid()) {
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
        if (_hasComputed && key == _computed) {
            return;
        }
        _computed = key;
        _hasComputed = true;
        compute();
    }

    void UnstructuredGrid::compute()
    {
        ++_computeCount;
        _cellCount = static_cast<int>(_field->cellCount());

        const UnstructuredScalarField3D* grid = _field.get();
        UnstructuredScalarField3D thresholded, clipped;
        if (_threshold) {
            thresholded = thresholdCells(*grid, std::min(_thresholdMin, _thresholdMax), std::max(_thresholdMin, _thresholdMax));
            grid = &thresholded;
        }
        if (_clip && grid->valid()) {
            const Domain3D& d = _field->domain;
            Plane3D plane;
            for (size_t a = 0; a < 3; ++a) {
                plane.point[a] = d.min[a] + _clipPosition[a] * (d.max[a] - d.min[a]);
            }
            plane.normal = vecmath::normalize(_clipNormal);
            clipped = clipByPlane(*grid, plane);
            grid = &clipped;
        }
        _shownCellCount = grid->valid() ? static_cast<int>(grid->cellCount()) : 0;

        const auto [lo, hi] = window();
        const float span = hi > lo ? hi - lo : 1.0f;
        const TransferFunction1D colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        TubeMesh mesh;
        if (grid->valid() && _show == Show::Surface) {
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
        } else if (grid->valid()) {
            MarchingCubesParams params;
            params.isovalue = _isovalue;
            const IsosurfaceMesh surface = UnstructuredContour3D::isosurface(*grid, params);
            const Vec4f color = colors.sample(std::clamp((_isovalue - lo) / span, 0.0f, 1.0f));
            mesh.vertices.resize(surface.vertices.size());
            for (size_t i = 0; i < surface.vertices.size(); ++i) {
                mesh.vertices[i].position = surface.vertices[i].position;
                mesh.vertices[i].normal = surface.vertices[i].normal;
                mesh.vertices[i].color = color;
                mesh.vertices[i].uv1 = {_isovalue, 0.0f};
            }
            mesh.indices = surface.indices;
        }
        _triangleCount = static_cast<int>(mesh.triangleCount());
        detail_components::show(entity(), mesh, _material, _ownsRenderComponent, "unstructuredGrid");
    }

    const Material* UnstructuredGrid::drawnMaterial() const { return _material.get(); }
}
