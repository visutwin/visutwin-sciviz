// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
#include "slice.h"
#include "finite.h"

#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"

#include "../algorithms/contourExtractor3d.h"
#include "../algorithms/cuttingPlane3d.h"
#include "../algorithms/meshFilters.h"
#include "../data/transferFunctionPresets.h"
#include "../types/gridHelpers3d.h"
#include "coloredMesh.h"

namespace vis
{
    using namespace visutwin::canvas;

    Slice::Slice()
        : _material(detail_components::vertexColorMaterial("slice", 0.2f, true))
    {
        const auto names = presets::names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "viridis") _transferFunction = static_cast<int>(i);
        }
    }

    Slice::~Slice() = default;

    void Slice::setPosition(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        _position = {std::clamp(value.getX(), 0.0f, 1.0f), std::clamp(value.getY(), 0.0f, 1.0f), std::clamp(value.getZ(), 0.0f, 1.0f)};
    }

    void Slice::setNormal(const Vector3& value)
    {
        if (!detail_components::finite(value)) return;
        const Vec3f n{value.getX(), value.getY(), value.getZ()};
        // A zero or non-finite direction is ignored.
        if (const float length = vecmath::length(n); std::isfinite(length) && length > 1.0e-12f) {
            _normal = n;
        }
    }

    void Slice::setTransferFunction(const int value)
    {
        _transferFunction = std::clamp(value, 0, static_cast<int>(presets::names().size()) - 1);
    }

    float Slice::opacity() const { return _material->opacity(); }
    void Slice::setOpacity(const float value) { if (!std::isfinite(value)) return; detail_components::setOpacity(*_material, value); }
    float Slice::gloss() const { return _material->gloss(); }
    void Slice::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    std::pair<float, float> Slice::window() const
    {
        if (!_autoWindow) {
            return {_windowMin, _windowMax};
        }
        if (_volume && (_rangeOf != _volume.get() || _rangeVersion != _volume->version)) {
            std::tie(_rangeMin, _rangeMax) = _volume->valueRange();
            _rangeOf = _volume.get();
            _rangeVersion = _volume->version;
        }
        return {_rangeMin, _rangeMax};
    }

    ColorScale Slice::colorScale() const
    {
        ColorScale scale;
        if (!_volume || !_volume->valid()) {
            return scale;
        }
        scale.colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        std::tie(scale.min, scale.max) = window();
        scale.quantity = _volume->quantity;
        scale.unit = _volume->unit;
        scale.valid = true;
        return scale;
    }

    void Slice::initialize() { refresh(); }
    void Slice::update(float /*dt*/) { refresh(); }

    void Slice::refresh()
    {
        if (!_volume || !_volume->valid()) {
            if (_hasComputed) {
                _hasComputed = false;
                _triangleCount = _contourLineCount = 0;
                _valueMin = _valueMax = 0.0f;
                detail_components::show(entity(), TubeMesh{}, _material, _ownsRenderComponent, "slice");
            }
            return;
        }
        const Key key{_volume.get(), _volume->version, _position, _normal, _resolution, _transferFunction, _autoWindow,
            _windowMin, _windowMax, _contours, _contourColor.r, _contourColor.g, _contourColor.b, _contourWidth};
        if (_hasComputed && key == _computed) {
            return;
        }
        _computed = key;
        _hasComputed = true;
        compute();
    }

    void Slice::compute()
    {
        using namespace vecmath;
        ++_computeCount;
        const Domain3D& d = _volume->domain;
        Plane3D plane;
        for (size_t a = 0; a < 3; ++a) {
            plane.point[a] = d.min[a] + _position[a] * (d.max[a] - d.min[a]);
        }
        plane.normal = vecmath::normalize(_normal);
        CuttingPlaneParams sampling;
        sampling.resolution = _resolution;
        const SliceImage2D image = CuttingPlane3D::extractSlice(*_volume, plane, sampling);

        TubeMesh mesh;
        _triangleCount = _contourLineCount = 0;
        _valueMin = _valueMax = 0.0f;
        if (image.valid()) {
            // The sampled rectangle overshoots oblique planes; cut to the box so each face is a clean edge.
            IsosurfaceMesh sheet;
            sheet.vertices.resize(image.positions.size());
            for (size_t i = 0; i < image.positions.size(); ++i) {
                sheet.vertices[i].position = image.positions[i];
                sheet.vertices[i].normal = plane.normal;
            }
            for (int y = 0; y + 1 < image.height; ++y) {
                for (int x = 0; x + 1 < image.width; ++x) {
                    const auto a = static_cast<uint32_t>(y * image.width + x), b = a + 1,
                               c = a + static_cast<uint32_t>(image.width), e = c + 1;
                    sheet.indices.insert(sheet.indices.end(), {a, b, e, a, e, c});
                }
            }
            for (size_t a = 0; a < 3; ++a) {
                Vec3f axis{0.0f, 0.0f, 0.0f};
                axis[a] = 1.0f;
                sheet = clipMesh(sheet, Plane3D{d.min, axis});
                sheet = clipMesh(sheet, Plane3D{d.max, scale(axis, -1.0f)});
            }

            const auto [lo, hi] = window();
            const float span = hi > lo ? hi - lo : 1.0f;
            const TransferFunction1D colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
            float least = std::numeric_limits<float>::max(), largest = std::numeric_limits<float>::lowest();
            mesh.vertices.resize(sheet.vertices.size());
            for (size_t i = 0; i < sheet.vertices.size(); ++i) {
                const float value = _volume->sampleTrilinear(sheet.vertices[i].position);
                least = std::min(least, value);
                largest = std::max(largest, value);
                TubeVertex& v = mesh.vertices[i];
                v.position = sheet.vertices[i].position;
                v.normal = plane.normal;
                v.color = colors.sample(std::clamp((value - lo) / span, 0.0f, 1.0f));
                v.uv1 = {value, 0.0f};
            }
            mesh.indices = sheet.indices;
            _triangleCount = static_cast<int>(mesh.triangleCount());
            if (!sheet.vertices.empty()) {
                _valueMin = least;
                _valueMax = largest;
            }

            if (_contours > 0 && hi > lo) {
                ContourParams levels;
                for (int i = 0; i < _contours; ++i) {
                    levels.isovalues.push_back(lo + (hi - lo) * static_cast<float>(i + 1) / static_cast<float>(_contours + 1));
                }
                LineSet3D lines;
                for (const ContourLine3D& contour : ContourExtractor3D::extractContours(image, levels).lines) {
                    Polyline3D run;
                    auto close = [&] {
                        if (run.vertices.size() >= 2) {
                            lines.add(std::move(run));
                        }
                        run = {};
                    };
                    for (const Vec3f& p : contour.points) {
                        if (d.contains(p)) {
                            LineVertex3D v;
                            v.position = p;
                            run.vertices.push_back(v);
                        } else {
                            close();
                        }
                    }
                    close();
                }
                _contourLineCount = static_cast<int>(lines.size());
                if (!lines.empty()) {
                    TubeMeshParams tube;
                    tube.radius = _contourWidth * std::max({d.extentX(), d.extentY(), d.extentZ()});
                    tube.segments = 6;
                    const Vec4f color{_contourColor.r, _contourColor.g, _contourColor.b, 1.0f};
                    tube.transferFn = TransferFunction1D({{0.0f, color}, {1.0f, color}});
                    const TubeMesh tubes = TubeMeshGenerator{}.generate(lines, tube);
                    const auto base = static_cast<uint32_t>(mesh.vertices.size());
                    mesh.vertices.insert(mesh.vertices.end(), tubes.vertices.begin(), tubes.vertices.end());
                    for (const uint32_t index : tubes.indices) {
                        mesh.indices.push_back(base + index);
                    }
                }
            }
        }
        detail_components::show(entity(), mesh, _material, _ownsRenderComponent, "slice");
    }

    const Material* Slice::drawnMaterial() const { return _material.get(); }
}
