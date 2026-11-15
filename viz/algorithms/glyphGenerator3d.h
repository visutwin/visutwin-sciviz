//
// Glyph-based visualization algorithms for vector and tensor fields.
//
// Three glyph types:
//
//   1. Arrow glyphs   — shaft (cylinder) + cone tip, oriented along vector
//                        direction, optionally scaled by magnitude.
//
//   2. Tensor glyphs  — ellipsoids oriented by eigenvectors, scaled by
//                        eigenvalues.  For symmetric 3×3 stress/strain tensors.
//
//   3. Hedgehog plots — line segments at grid points: start = grid position,
//                        end = position + direction * scale.
//
// All generators produce batched geometry: one large vertex + index array
// containing all glyphs.  Per-glyph coloring is applied via vertex colors
// mapped through a transfer function.
//
// Geometry is output in the GlyphMesh format which can be fed to the
// GlyphFieldBridge for GPU upload.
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
// ═══════════════════════════════════════════════════════════════════════
// Glyph Vertex & Mesh
// ═══════════════════════════════════════════════════════════════════════

/// Per-vertex data for glyph geometry (matches TubeVertex layout).
struct GlyphVertex
{
    Vec3f position{0.0f, 0.0f, 0.0f};
    Vec3f normal{0.0f, 1.0f, 0.0f};
    Vec2f uv{0.0f, 0.0f};
    Vec4f color{1.0f, 1.0f, 1.0f, 1.0f};
};

/// Batched glyph mesh containing all glyphs in one draw call.
struct GlyphMesh
{
    std::vector<GlyphVertex> vertices;
    std::vector<uint32_t> indices;
    uint32_t glyphCount = 0;

    [[nodiscard]] bool empty() const { return vertices.empty(); }
    [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
    [[nodiscard]] size_t indexCount() const { return indices.size(); }
};

/// Line-based glyph mesh (for hedgehog plots — PRIMITIVE_LINES).
struct GlyphLineMesh
{
    std::vector<GlyphVertex> vertices;  ///< 2 vertices per line segment.
    uint32_t lineCount = 0;

    [[nodiscard]] bool empty() const { return vertices.empty(); }
    [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
};

// ═══════════════════════════════════════════════════════════════════════
// Glyph Parameters
// ═══════════════════════════════════════════════════════════════════════

/// Arrow glyph configuration.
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

/// Tensor (ellipsoid) glyph configuration.
struct TensorGlyphParams
{
    float scale          = 0.08f;  ///< Base ellipsoid size.
    int   subdivisions   = 1;      ///< Icosphere subdivisions (0=20, 1=80, 2=320 tris).
    bool  scaleByEigen   = true;   ///< Scale axes by eigenvalue magnitude.
    float minRadius      = 0.01f;  ///< Minimum semi-axis (prevents degenerate ellipsoids).
    float eigenvalueMax  = 10.0f;  ///< Maximum eigenvalue for normalization.
};

/// Hedgehog plot configuration.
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

// ═══════════════════════════════════════════════════════════════════════
// Arrow Glyph Generator
// ═══════════════════════════════════════════════════════════════════════

/// Generate arrow glyphs for a vector field.
///
/// Places one arrow at each sampled grid point, oriented along the
/// local velocity vector and optionally scaled by speed magnitude.
/// Per-glyph color is determined by speed → transfer function mapping.
GlyphMesh generateArrowGlyphs(
    const VectorField3D& field,
    const ArrowGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo());

// ═══════════════════════════════════════════════════════════════════════
// Tensor (Ellipsoid) Glyph Generator
// ═══════════════════════════════════════════════════════════════════════

/// Generate ellipsoid glyphs for a symmetric tensor field.
///
/// Each glyph's semi-axes are proportional to the eigenvalues, and the
/// orientation matches the eigenvectors.  Color is mapped from Von Mises
/// equivalent stress.
GlyphMesh generateTensorGlyphs(
    const TensorField3D& field,
    const TensorGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::plasma());

// ═══════════════════════════════════════════════════════════════════════
// Hedgehog Plot Generator
// ═══════════════════════════════════════════════════════════════════════

/// Generate hedgehog plot line segments for a vector field.
///
/// Each line: start = grid position, end = position + velocity * scale.
/// Output is a line mesh (2 vertices per segment, PRIMITIVE_LINES).
GlyphLineMesh generateHedgehogPlot(
    const VectorField3D& field,
    const HedgehogParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo());
} // namespace vis
