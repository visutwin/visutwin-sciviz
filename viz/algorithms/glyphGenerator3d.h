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

namespace detail
{
    /// body(mesh, iz) for each z plane iz = 0, stride, 2 stride ... below dimZ, in parallel, every
    /// thread into its own mesh; the meshes are joined in plane order, so the result is the serial
    /// one.
    template <class Body>
    GlyphMesh glyphPlanes(const int dimZ, const int stride, Body&& body)
    {
        const int step = std::max(stride, 1);
        const auto planes = static_cast<size_t>((dimZ + step - 1) / step);
        const unsigned chunks = parallelThreads(planes);
        std::vector<GlyphMesh> parts(chunks);
        parallelChunks(planes, chunks, [&](const unsigned chunk, const size_t begin, const size_t end) {
            for (size_t plane = begin; plane < end; ++plane) {
                body(parts[chunk], static_cast<int>(plane) * step);
            }
        });
        // Joined in parallel too: glyph meshes are large (tens of bytes a vertex, dozens of
        // vertices a glyph), and a serial copy would cost as much as building them.
        std::vector<size_t> vertexAt(chunks + 1, 0), indexAt(chunks + 1, 0);
        GlyphMesh result;
        for (unsigned c = 0; c < chunks; ++c) {
            vertexAt[c + 1] = vertexAt[c] + parts[c].vertices.size();
            indexAt[c + 1] = indexAt[c] + parts[c].indices.size();
            result.glyphCount += parts[c].glyphCount;
        }
        result.vertices.resize(vertexAt[chunks]);
        result.indices.resize(indexAt[chunks]);
        parallelChunks(chunks, chunks, [&](const unsigned, const size_t begin, const size_t end) {
            for (size_t c = begin; c < end; ++c) {
                std::copy(parts[c].vertices.begin(), parts[c].vertices.end(), result.vertices.begin() + static_cast<ptrdiff_t>(vertexAt[c]));
                const auto offset = static_cast<uint32_t>(vertexAt[c]);
                auto out = result.indices.begin() + static_cast<ptrdiff_t>(indexAt[c]);
                for (const uint32_t index : parts[c].indices) {
                    *out++ = index + offset;
                }
                std::vector<GlyphVertex>().swap(parts[c].vertices);   // free as we go
            }
        });
        return result;
    }
}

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
// Template Geometry Generation
// ═══════════════════════════════════════════════════════════════════════

namespace detail
{
    /// Unit arrow template: shaft along +Y from 0 to (1-coneFraction), cone tip to 1.
    inline void generateArrowTemplate(
        std::vector<Vec3f>& positions,
        std::vector<Vec3f>& normals,
        std::vector<uint32_t>& indices,
        int segments, float shaftRadius, float coneRadius, float coneFraction)
    {
        positions.clear();
        normals.clear();
        indices.clear();

        const float shaftLen = 1.0f - coneFraction;
        const float pi2 = 2.0f * 3.14159265358979f;

        // ── Shaft cylinder ──────────────────────────────────────────
        // Bottom ring (y = 0) + top ring (y = shaftLen)
        for (int ring = 0; ring < 2; ++ring) {
            const float y = (ring == 0) ? 0.0f : shaftLen;
            for (int i = 0; i <= segments; ++i) {
                const float angle = static_cast<float>(i) / segments * pi2;
                const float cx = std::cos(angle) * shaftRadius;
                const float cz = std::sin(angle) * shaftRadius;
                positions.push_back({cx, y, cz});
                normals.push_back({std::cos(angle), 0.0f, std::sin(angle)});
            }
        }

        // Shaft quads
        const int ringVerts = segments + 1;
        for (int i = 0; i < segments; ++i) {
            const uint32_t bl = static_cast<uint32_t>(i);
            const uint32_t br = bl + 1;
            const uint32_t tl = bl + ringVerts;
            const uint32_t tr = tl + 1;
            indices.push_back(bl); indices.push_back(tl); indices.push_back(br);
            indices.push_back(br); indices.push_back(tl); indices.push_back(tr);
        }

        // ── Cone tip ────────────────────────────────────────────────
        const auto coneBaseStart = static_cast<uint32_t>(positions.size());
        // Cone base ring (y = shaftLen)
        for (int i = 0; i <= segments; ++i) {
            const float angle = static_cast<float>(i) / segments * pi2;
            const float cx = std::cos(angle) * coneRadius;
            const float cz = std::sin(angle) * coneRadius;
            // Cone normal: outward + upward
            const float ny = coneRadius / coneFraction; // slope
            const float nLen = std::sqrt(1.0f + ny * ny);
            positions.push_back({cx, shaftLen, cz});
            normals.push_back({std::cos(angle) / nLen, ny / nLen, std::sin(angle) / nLen});
        }

        // Cone apex (y = 1.0)
        const auto apexIdx = static_cast<uint32_t>(positions.size());
        positions.push_back({0.0f, 1.0f, 0.0f});
        normals.push_back({0.0f, 1.0f, 0.0f});

        // Cone triangles
        for (int i = 0; i < segments; ++i) {
            indices.push_back(coneBaseStart + i);
            indices.push_back(apexIdx);
            indices.push_back(coneBaseStart + i + 1);
        }

        // ── Shaft bottom cap ────────────────────────────────────────
        const auto capCenter = static_cast<uint32_t>(positions.size());
        positions.push_back({0.0f, 0.0f, 0.0f});
        normals.push_back({0.0f, -1.0f, 0.0f});
        for (int i = 0; i < segments; ++i) {
            indices.push_back(capCenter);
            indices.push_back(static_cast<uint32_t>(i + 1));
            indices.push_back(static_cast<uint32_t>(i));
        }
    }

    /// Unit icosphere template centered at origin with radius 1.
    inline void generateIcosphereTemplate(
        std::vector<Vec3f>& positions,
        std::vector<Vec3f>& normals,
        std::vector<uint32_t>& indices,
        int subdivisions)
    {
        positions.clear();
        normals.clear();
        indices.clear();

        // ── Base icosahedron ────────────────────────────────────────
        const float phi = (1.0f + std::sqrt(5.0f)) / 2.0f;
        const float invLen = 1.0f / std::sqrt(1.0f + phi * phi);
        const float a = invLen;
        const float b = phi * invLen;

        positions = {
            {-a,  b, 0}, { a,  b, 0}, {-a, -b, 0}, { a, -b, 0},
            { 0, -a,  b}, { 0,  a,  b}, { 0, -a, -b}, { 0,  a, -b},
            { b,  0, -a}, { b,  0,  a}, {-b,  0, -a}, {-b,  0,  a}
        };

        indices = {
            0,11,5,  0,5,1,   0,1,7,   0,7,10,  0,10,11,
            1,5,9,   5,11,4,  11,10,2,  10,7,6,  7,1,8,
            3,9,4,   3,4,2,   3,2,6,   3,6,8,   3,8,9,
            4,9,5,   2,4,11,  6,2,10,  8,6,7,   9,8,1
        };

        // ── Subdivision ─────────────────────────────────────────────
        for (int sub = 0; sub < subdivisions; ++sub) {
            std::vector<uint32_t> newIndices;
            newIndices.reserve(indices.size() * 4);

            // Edge midpoint cache: key = min(i,j)*N + max(i,j)
            std::unordered_map<uint64_t, uint32_t> midpointCache;

            auto getMidpoint = [&](uint32_t i0, uint32_t i1) -> uint32_t {
                const uint64_t key = (std::min(i0, i1) * 0x100000ull) + std::max(i0, i1);
                const auto it = midpointCache.find(key);
                if (it != midpointCache.end()) return it->second;

                const auto& p0 = positions[i0];
                const auto& p1 = positions[i1];
                Vec3f mid{(p0[0]+p1[0])*0.5f, (p0[1]+p1[1])*0.5f, (p0[2]+p1[2])*0.5f};
                // Project onto unit sphere
                const float len = std::sqrt(mid[0]*mid[0] + mid[1]*mid[1] + mid[2]*mid[2]);
                if (len > 1e-8f) { mid[0]/=len; mid[1]/=len; mid[2]/=len; }

                const auto idx = static_cast<uint32_t>(positions.size());
                positions.push_back(mid);
                midpointCache[key] = idx;
                return idx;
            };

            for (size_t t = 0; t < indices.size(); t += 3) {
                const uint32_t v0 = indices[t], v1 = indices[t+1], v2 = indices[t+2];
                const uint32_t a = getMidpoint(v0, v1);
                const uint32_t b2 = getMidpoint(v1, v2);
                const uint32_t c = getMidpoint(v2, v0);

                newIndices.push_back(v0); newIndices.push_back(a);  newIndices.push_back(c);
                newIndices.push_back(a);  newIndices.push_back(v1); newIndices.push_back(b2);
                newIndices.push_back(c);  newIndices.push_back(b2); newIndices.push_back(v2);
                newIndices.push_back(a);  newIndices.push_back(b2); newIndices.push_back(c);
            }
            indices = std::move(newIndices);
        }

        // Normals = positions (for unit sphere, position = normal)
        normals.resize(positions.size());
        for (size_t i = 0; i < positions.size(); ++i) {
            normals[i] = positions[i];
        }
    }

    /// Transform a template vertex by rotation matrix R, scale s, and translation t.
    /// R is column-major: R[col][row] — columns are the rotated basis vectors.
    inline Vec3f transformVertex(const Vec3f& v, const std::array<Vec3f, 3>& R,
                                 const Vec3f& scale, const Vec3f& translate)
    {
        return {
            (R[0][0]*v[0]*scale[0] + R[1][0]*v[1]*scale[1] + R[2][0]*v[2]*scale[2]) + translate[0],
            (R[0][1]*v[0]*scale[0] + R[1][1]*v[1]*scale[1] + R[2][1]*v[2]*scale[2]) + translate[1],
            (R[0][2]*v[0]*scale[0] + R[1][2]*v[1]*scale[1] + R[2][2]*v[2]*scale[2]) + translate[2]
        };
    }

    /// Transform a normal by rotation matrix R (scale is not applied to normals
    /// for uniform scaling; for non-uniform, inverse-transpose would be needed,
    /// but for glyphs this approximation is acceptable).
    inline Vec3f transformNormal(const Vec3f& n, const std::array<Vec3f, 3>& R)
    {
        Vec3f result{
            R[0][0]*n[0] + R[1][0]*n[1] + R[2][0]*n[2],
            R[0][1]*n[0] + R[1][1]*n[1] + R[2][1]*n[2],
            R[0][2]*n[0] + R[1][2]*n[1] + R[2][2]*n[2]
        };
        const float len = std::sqrt(result[0]*result[0] + result[1]*result[1] + result[2]*result[2]);
        if (len > 1e-8f) { result[0]/=len; result[1]/=len; result[2]/=len; }
        return result;
    }

    /// Build a rotation matrix that maps +Y to the given direction.
    inline std::array<Vec3f, 3> rotationFromDirection(const Vec3f& dir)
    {
        const float len = std::sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
        if (len < 1e-8f) {
            return {Vec3f{1,0,0}, Vec3f{0,1,0}, Vec3f{0,0,1}};
        }
        const Vec3f y{dir[0]/len, dir[1]/len, dir[2]/len};

        // Find a non-parallel reference vector
        Vec3f ref{0.0f, 0.0f, 1.0f};
        if (std::abs(y[0]*ref[0] + y[1]*ref[1] + y[2]*ref[2]) > 0.99f) {
            ref = {1.0f, 0.0f, 0.0f};
        }

        // Cross product: x = y × ref
        Vec3f x{
            y[1]*ref[2] - y[2]*ref[1],
            y[2]*ref[0] - y[0]*ref[2],
            y[0]*ref[1] - y[1]*ref[0]
        };
        float xLen = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        if (xLen > 1e-8f) { x[0]/=xLen; x[1]/=xLen; x[2]/=xLen; }

        // z = x × y
        Vec3f z{
            x[1]*y[2] - x[2]*y[1],
            x[2]*y[0] - x[0]*y[2],
            x[0]*y[1] - x[1]*y[0]
        };

        return {x, y, z}; // columns of rotation matrix
    }

} // namespace detail

// ═══════════════════════════════════════════════════════════════════════
// Arrow Glyph Generator
// ═══════════════════════════════════════════════════════════════════════

/// Generate arrow glyphs for a vector field.
///
/// Places one arrow at each sampled grid point, oriented along the
/// local velocity vector and optionally scaled by speed magnitude.
/// Per-glyph color is determined by speed → transfer function mapping.
inline GlyphMesh generateArrowGlyphs(
    const VectorField3D& field,
    const ArrowGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo())
{
    GlyphMesh result;
    if (!field.valid()) return result;

    // Generate template arrow
    std::vector<Vec3f> templatePos, templateNrm;
    std::vector<uint32_t> templateIdx;
    detail::generateArrowTemplate(templatePos, templateNrm, templateIdx,
        params.segments, params.shaftRadius, params.coneRadius, params.coneFraction);

    const auto templateVertCount = static_cast<uint32_t>(templatePos.size());
    const auto templateIdxCount = templateIdx.size();


    const float speedRange = std::max(params.speedMax - params.speedMin, 1e-6f);

    result = detail::glyphPlanes(field.dims[2], placement.stride[2], [&](GlyphMesh& result, const int iz) {
        for (int iy = 0; iy < field.dims[1]; iy += std::max(placement.stride[1], 1)) {
            for (int ix = 0; ix < field.dims[0]; ix += std::max(placement.stride[0], 1)) {
                // Grid position
                const float px = field.domain.min[0] + (static_cast<float>(ix) + 0.5f) /
                    field.dims[0] * field.domain.extentX();
                const float py = field.domain.min[1] + (static_cast<float>(iy) + 0.5f) /
                    field.dims[1] * field.domain.extentY();
                const float pz = field.domain.min[2] + (static_cast<float>(iz) + 0.5f) /
                    field.dims[2] * field.domain.extentZ();
                const Vec3f pos{px, py, pz};

                // Sample velocity
                const Vec3f vel = field.values[field.index(ix, iy, iz)];
                const float speed = std::sqrt(vel[0]*vel[0] + vel[1]*vel[1] + vel[2]*vel[2]);

                if (speed < 1e-8f) continue; // skip zero-velocity points

                // Arrow scale
                float arrowScale = params.scale;
                if (params.scaleByMagnitude) {
                    const float t = std::clamp((speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                    arrowScale *= (0.3f + 0.7f * t); // 30-100% of base scale
                }

                // Rotation: +Y → velocity direction
                const auto R = detail::rotationFromDirection(vel);
                const Vec3f scale{arrowScale, arrowScale, arrowScale};

                // Color from TF
                const float tNorm = std::clamp((speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                const Vec4f color = tf.sample(tNorm);

                // Instantiate template
                const auto baseVertex = static_cast<uint32_t>(result.vertices.size());
                for (uint32_t vi = 0; vi < templateVertCount; ++vi) {
                    GlyphVertex gv;
                    gv.position = detail::transformVertex(templatePos[vi], R, scale, pos);
                    gv.normal = detail::transformNormal(templateNrm[vi], R);
                    gv.uv = {tNorm, 0.0f};
                    gv.color = color;
                    result.vertices.push_back(gv);
                }

                for (size_t ti = 0; ti < templateIdxCount; ++ti) {
                    result.indices.push_back(baseVertex + templateIdx[ti]);
                }

                ++result.glyphCount;
            }
        }
    });

    return result;
}

// ═══════════════════════════════════════════════════════════════════════
// Tensor (Ellipsoid) Glyph Generator
// ═══════════════════════════════════════════════════════════════════════

/// Generate ellipsoid glyphs for a symmetric tensor field.
///
/// Each glyph's semi-axes are proportional to the eigenvalues, and the
/// orientation matches the eigenvectors.  Color is mapped from Von Mises
/// equivalent stress.
inline GlyphMesh generateTensorGlyphs(
    const TensorField3D& field,
    const TensorGlyphParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::plasma())
{
    GlyphMesh result;
    if (!field.valid()) return result;

    // Generate template icosphere
    std::vector<Vec3f> templatePos, templateNrm;
    std::vector<uint32_t> templateIdx;
    detail::generateIcosphereTemplate(templatePos, templateNrm, templateIdx, params.subdivisions);

    const auto templateVertCount = static_cast<uint32_t>(templatePos.size());
    const auto templateIdxCount = templateIdx.size();


    const float eigenRange = std::max(params.eigenvalueMax, 1e-6f);

    result = detail::glyphPlanes(field.dims[2], placement.stride[2], [&](GlyphMesh& result, const int iz) {
        for (int iy = 0; iy < field.dims[1]; iy += std::max(placement.stride[1], 1)) {
            for (int ix = 0; ix < field.dims[0]; ix += std::max(placement.stride[0], 1)) {
                const float px = field.domain.min[0] + (static_cast<float>(ix) + 0.5f) /
                    field.dims[0] * field.domain.extentX();
                const float py = field.domain.min[1] + (static_cast<float>(iy) + 0.5f) /
                    field.dims[1] * field.domain.extentY();
                const float pz = field.domain.min[2] + (static_cast<float>(iz) + 0.5f) /
                    field.dims[2] * field.domain.extentZ();
                const Vec3f pos{px, py, pz};

                // Sample tensor and decompose
                const Vec6f t = field.values[field.index(ix, iy, iz)];
                const auto eigen = tensor::eigendecompose(t);

                // Ellipsoid semi-axes from eigenvalues
                Vec3f scale;
                if (params.scaleByEigen) {
                    for (int d = 0; d < 3; ++d) {
                        float ev = std::abs(eigen.eigenvalues[d]);
                        float s = std::clamp(ev / eigenRange, 0.0f, 1.0f) * params.scale;
                        scale[d] = std::max(s, params.minRadius);
                    }
                } else {
                    scale = {params.scale, params.scale, params.scale};
                }

                // Rotation from eigenvectors (columns of rotation matrix)
                const auto& R = eigen.eigenvectors; // already orthonormal

                // Color from Von Mises stress
                const float vm = tensor::vonMises(t);
                const float tNorm = std::clamp(vm / eigenRange, 0.0f, 1.0f);
                const Vec4f color = tf.sample(tNorm);

                // Instantiate template
                const auto baseVertex = static_cast<uint32_t>(result.vertices.size());
                for (uint32_t vi = 0; vi < templateVertCount; ++vi) {
                    GlyphVertex gv;
                    gv.position = detail::transformVertex(templatePos[vi], R, scale, pos);
                    gv.normal = detail::transformNormal(templateNrm[vi], R);
                    gv.uv = {tNorm, 0.0f};
                    gv.color = color;
                    result.vertices.push_back(gv);
                }

                for (size_t ti = 0; ti < templateIdxCount; ++ti) {
                    result.indices.push_back(baseVertex + templateIdx[ti]);
                }

                ++result.glyphCount;
            }
        }
    });

    return result;
}

// ═══════════════════════════════════════════════════════════════════════
// Hedgehog Plot Generator
// ═══════════════════════════════════════════════════════════════════════

/// Generate hedgehog plot line segments for a vector field.
///
/// Each line: start = grid position, end = position + velocity * scale.
/// Output is a line mesh (2 vertices per segment, PRIMITIVE_LINES).
inline GlyphLineMesh generateHedgehogPlot(
    const VectorField3D& field,
    const HedgehogParams& params = {},
    const GlyphPlacement& placement = {},
    const TransferFunction1D& tf = presets::turbo())
{
    GlyphLineMesh result;
    if (!field.valid()) return result;

    const float speedRange = std::max(params.speedMax - params.speedMin, 1e-6f);

    // Count sample points for reservation
    int countX = (field.dims[0] + std::max(placement.stride[0], 1) - 1) / std::max(placement.stride[0], 1);
    int countY = (field.dims[1] + std::max(placement.stride[1], 1) - 1) / std::max(placement.stride[1], 1);
    int countZ = (field.dims[2] + std::max(placement.stride[2], 1) - 1) / std::max(placement.stride[2], 1);
    result.vertices.reserve(static_cast<size_t>(countX) * countY * countZ * 2);

    for (int iz = 0; iz < field.dims[2]; iz += std::max(placement.stride[2], 1)) {
        for (int iy = 0; iy < field.dims[1]; iy += std::max(placement.stride[1], 1)) {
            for (int ix = 0; ix < field.dims[0]; ix += std::max(placement.stride[0], 1)) {
                const float px = field.domain.min[0] + (static_cast<float>(ix) + 0.5f) /
                    field.dims[0] * field.domain.extentX();
                const float py = field.domain.min[1] + (static_cast<float>(iy) + 0.5f) /
                    field.dims[1] * field.domain.extentY();
                const float pz = field.domain.min[2] + (static_cast<float>(iz) + 0.5f) /
                    field.dims[2] * field.domain.extentZ();

                const Vec3f vel = field.values[field.index(ix, iy, iz)];
                const float speed = std::sqrt(vel[0]*vel[0] + vel[1]*vel[1] + vel[2]*vel[2]);

                if (speed < 1e-8f) continue;

                // Line scale
                float lineScale = params.scale;
                if (params.scaleByMagnitude) {
                    const float t = std::clamp((speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                    lineScale *= (0.2f + 0.8f * t);
                }

                // Color from TF
                const float tNorm = std::clamp((speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                const Vec4f color = tf.sample(tNorm);

                // Direction normalized
                const Vec3f dir{vel[0]/speed, vel[1]/speed, vel[2]/speed};

                // Start vertex (at grid point)
                GlyphVertex start;
                start.position = {px, py, pz};
                start.normal = {0.0f, 1.0f, 0.0f};
                start.uv = {tNorm, 0.0f};
                start.color = color;

                // End vertex (at grid point + direction * scale)
                GlyphVertex end;
                end.position = {
                    px + dir[0] * lineScale,
                    py + dir[1] * lineScale,
                    pz + dir[2] * lineScale
                };
                end.normal = {0.0f, 1.0f, 0.0f};
                end.uv = {tNorm, 1.0f};
                // Slightly dimmer at tip for visual arrow-like effect
                end.color = {color[0] * 0.6f, color[1] * 0.6f, color[2] * 0.6f, color[3]};

                result.vertices.push_back(start);
                result.vertices.push_back(end);
                ++result.lineCount;
            }
        }
    }

    return result;
}

} // namespace vis
