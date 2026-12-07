// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 16.11.2026
//
#include "glyphs.h"

#include <cmath>
#include <limits>
#include <utility>

#include "framework/entity.h"
#include "scene/materials/standardMaterial.h"

#include "../algorithms/glyphGenerator3d.h"
#include "../data/transferFunctionPresets.h"
#include "coloredMesh.h"

namespace vis
{
    using namespace visutwin::canvas;

    Glyphs::Glyphs()
        : _material(detail_components::vertexColorMaterial("glyphs", 0.4f, false))
    {
        const auto names = presets::names();
        for (size_t i = 0; i < names.size(); ++i) {
            if (names[i] == "viridis") _transferFunction = static_cast<int>(i);
        }
    }

    Glyphs::~Glyphs() = default;

    void Glyphs::setField(std::shared_ptr<const VectorField3D> field)
    {
        _field = std::move(field);
        if (_field) {
            _tensors.reset();
        }
    }

    void Glyphs::setTensorField(std::shared_ptr<const TensorField3D> field)
    {
        _tensors = std::move(field);
        if (_tensors) {
            _field.reset();
        }
    }

    void Glyphs::setTransferFunction(const int value)
    {
        _transferFunction = std::clamp(value, 0, static_cast<int>(presets::names().size()) - 1);
    }

    float Glyphs::opacity() const { return _material->opacity(); }
    void Glyphs::setOpacity(const float value) { if (!std::isfinite(value)) return; detail_components::setOpacity(*_material, value); }
    float Glyphs::gloss() const { return _material->gloss(); }
    void Glyphs::setGloss(const float value) { if (!std::isfinite(value)) return; _material->setGloss(value); }

    ColorScale Glyphs::colorScale() const
    {
        ColorScale scale;
        if (!_hasComputed) {
            return scale;
        }
        scale.colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        scale.min = _valueMin;
        scale.max = _valueMax;
        if (_tensors) {
            scale.quantity = "von Mises equivalent";
        } else if (_field) {
            scale.quantity = _field->quantity.empty() ? std::string("speed") : _field->quantity;
            scale.unit = _field->unit;
        }
        scale.valid = true;
        return scale;
    }

    void Glyphs::initialize() { refresh(); }
    void Glyphs::update(float /*dt*/) { refresh(); }

    void Glyphs::refresh()
    {
        const bool tensors = _tensors && _tensors->valid();
        const bool vectors = !tensors && _field && _field->valid();
        if (!tensors && !vectors) {
            if (_hasComputed) {
                _hasComputed = false;
                _glyphCount = _triangleCount = 0;
                _valueMin = _valueMax = 0.0f;
                detail_components::show(entity(), TubeMesh{}, _material, _ownsRenderComponent, "glyphs");
            }
            return;
        }
        const Key key{tensors ? static_cast<const void*>(_tensors.get()) : static_cast<const void*>(_field.get()),
            tensors ? _tensors->version : _field->version, tensors, _stride, _scale, _scaleByMagnitude, _transferFunction};
        if (_hasComputed && key == _computed) {
            return;
        }
        _computed = key;
        _hasComputed = true;
        compute();
    }

    void Glyphs::compute()
    {
        ++_computeCount;
        const bool tensors = _tensors && _tensors->valid();
        const Domain3D& d = tensors ? _tensors->domain : _field->domain;
        const float size = _scale * std::max({d.extentX(), d.extentY(), d.extentZ()});
        const TransferFunction1D colors = presets::byName(presets::names()[static_cast<size_t>(_transferFunction)]);
        GlyphPlacement placement;
        placement.stride = {_stride, _stride, _stride};

        GlyphMesh glyphs;
        if (tensors) {
            // Sized against the largest eigenvalue of the field, which the colours' range ends at too.
            float largest = 0.0f;
            for (const Vec6f& t : _tensors->values) {
                const auto e = tensor::eigendecompose(t).eigenvalues;
                largest = std::max({largest, std::abs(e[0]), std::abs(e[1]), std::abs(e[2])});
            }
            TensorGlyphParams params;
            params.scale = size;
            params.subdivisions = 2;
            params.scaleByEigen = _scaleByMagnitude;
            params.minRadius = 0.05f * size;
            params.eigenvalueMax = largest > 0.0f ? largest : 1.0f;
            glyphs = generateTensorGlyphs(*_tensors, params, placement, colors);
            _valueMin = 0.0f;
            _valueMax = params.eigenvalueMax;
        } else {
            float slowest = std::numeric_limits<float>::max(), fastest = 0.0f;
            for (const Vec3f& v : _field->values) {
                const float speed = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                if (std::isfinite(speed)) {
                    slowest = std::min(slowest, speed);
                    fastest = std::max(fastest, speed);
                }
            }
            if (slowest > fastest) {
                slowest = fastest = 0.0f;
            }
            ArrowGlyphParams params;
            params.scale = size;
            params.shaftRadius = 0.05f;
            params.coneRadius = 0.14f;
            params.coneFraction = 0.35f;
            params.segments = 10;
            params.scaleByMagnitude = _scaleByMagnitude;
            params.speedMin = slowest;
            params.speedMax = fastest > slowest ? fastest : slowest + 1.0f;
            glyphs = generateArrowGlyphs(*_field, params, placement, colors);
            _valueMin = slowest;
            _valueMax = fastest;
        }
        _glyphCount = static_cast<int>(glyphs.glyphCount);

        TubeMesh mesh;
        mesh.vertices.resize(glyphs.vertices.size());
        for (size_t i = 0; i < glyphs.vertices.size(); ++i) {
            mesh.vertices[i].position = glyphs.vertices[i].position;
            mesh.vertices[i].normal = glyphs.vertices[i].normal;
            mesh.vertices[i].uv = glyphs.vertices[i].uv;
            mesh.vertices[i].color = glyphs.vertices[i].color;
        }
        mesh.indices = std::move(glyphs.indices);
        _triangleCount = static_cast<int>(mesh.triangleCount());
        detail_components::show(entity(), mesh, _material, _ownsRenderComponent, "glyphs");
    }

    const Material* Glyphs::drawnMaterial() const { return _material.get(); }
}
