// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Glyphs for vector and tensor fields: arrows, eigenvector-oriented ellipsoids and hedgehog
// lines, each batched into one mesh coloured through a transfer function (upload via GlyphFieldBridge).
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../data/transferFunction.h"
#include "../data/transferFunctionPresets.h"
#include "../types/tensorField3d.h"
#include "../types/vectorField3d.h"
#include "../types/vectorTypes.h"
#include "parallel.h"

namespace vis
{
/// Per-vertex data for glyph geometry (matches TubeVertex layout).
struct GlyphVertex
{
    Vec3f position{0.0f, 0.0f, 0.0f};
    Vec3f normal{0.0f, 1.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
    Vec4f color{1.0f, 1.0f, 1.0f, 1.0f};
};

struct GlyphMesh
{
    std::vector<GlyphVertex> vertices;
    std::vector<uint32_t> indices;
    uint32_t glyphCount = 0;

    [[nodiscard]] bool empty() const { return vertices.empty(); }
    [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
    [[nodiscard]] size_t indexCount() const { return indices.size(); }
};

/// One glyph of an instanced draw: the column-major matrix placing the template, then its
/// colour (the engine's 80-byte instance record).
struct GlyphInstance
{
    std::array<float, 16> model{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    Vec4f color{1.0f, 1.0f, 1.0f, 1.0f};
};
static_assert(sizeof(GlyphInstance) == 80);

/// The mesh every instance draws.
struct GlyphTemplate
{
    std::vector<Vec3f> positions;
    std::vector<Vec3f> normals;
    std::vector<uint32_t> indices;
};

/// Line-based glyph mesh (for hedgehog plots — PRIMITIVE_LINES).
struct GlyphLineMesh
{
    std::vector<GlyphVertex> vertices;  ///< 2 vertices per line segment.
    uint32_t lineCount = 0;

    [[nodiscard]] bool empty() const { return vertices.empty(); }
    [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
};

struct ArrowGlyphParams
{
    float scale         = 0.1f;    ///< Base arrow length in world units.
    float shaftRadius   = 0.015f;  ///< Shaft cylinder radius.
    float coneRadius    = 0.03f;   ///< Cone base radius.
    float coneFraction  = 0.3f;    ///< Fraction of total length for cone tip.
    int   segments      = 8;       ///< Circumferential resolution.
    bool  scaleByMagnitude = true; ///< Scale arrow length by |V|.
    float speedMin      = 0.0f;    ///< Minimum speed for normalization.
    float speedMax      = 10.0f;   ///< Maximum speed for normalization.
};

struct TensorGlyphParams
{
    float scale          = 0.08f;  ///< Base ellipsoid size.
    int   subdivisions   = 1;      ///< Icosphere subdivisions (0=20, 1=80, 2=320 tris).
    bool  scaleByEigen   = true;   ///< Scale axes by eigenvalue magnitude.
    float minRadius      = 0.01f;  ///< Minimum semi-axis (prevents degenerate ellipsoids).
    float eigenvalueMax  = 10.0f;  ///< Maximum eigenvalue for normalization.
};

struct HedgehogParams
{
    float scale          = 0.1f;   ///< Line length multiplier.
    bool  scaleByMagnitude = true; ///< Scale line length by |V|.
    float speedMin       = 0.0f;
    float speedMax       = 10.0f;
    float lineWidth      = 1.0f;   ///< Visual hint (actual width depends on GPU).
};

/// Glyph placement: which grid points to generate glyphs at.
struct GlyphPlacement
{
    Vec3i stride{1, 1, 1};        ///< Sample every Nth grid point per axis.
    bool  jitter = false;          ///< Add random offset to regular positions.
    float jitterAmount = 0.3f;     ///< Jitter as fraction of grid spacing.
};

/// One arrow per sampled grid point along the local velocity, coloured by speed.
GlyphMesh generateArrowGlyphs(
    const VectorField3D& field,
    const ArrowGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo());

/// The unit arrow along +Y that generateArrowInstances places (shape from `params`, not its scale).
GlyphTemplate arrowGlyphTemplate(const ArrowGlyphParams& params = {});

/// A unit sphere about the origin (subdivisions: 0 = 20 triangles, 1 = 80, 2 = 320).
GlyphTemplate sphereGlyphTemplate(int subdivisions = 2);

/// The arrows of generateArrowGlyphs as instances of arrowGlyphTemplate, in the same order.
std::vector<GlyphInstance> generateArrowInstances(
    const VectorField3D& field,
    const ArrowGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo());

/// The ellipsoids of generateTensorGlyphs as instances of sphereGlyphTemplate, in the same order.
/// Their matrices scale unevenly: the shader has to carry normals by the inverse transpose.
std::vector<GlyphInstance> generateTensorInstances(
    const TensorField3D& field,
    const TensorGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo());

/// Ellipsoids with eigenvalue-scaled semi-axes along the eigenvectors, coloured by Von Mises stress.
GlyphMesh generateTensorGlyphs(
    const TensorField3D& field,
    const TensorGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::plasma());

/// Hedgehog line segments: grid position to position + velocity * scale (PRIMITIVE_LINES).
GlyphLineMesh generateHedgehogPlot(
    const VectorField3D& field,
    const HedgehogParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo());
} // namespace vis
