// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
#include "glyphGenerator3d.h"

namespace vis
{
namespace detail
{
    /// Runs body(mesh, iz) for each z plane in parallel, one mesh per thread, then joins them in
    /// plane order so the result matches a serial run.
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
        // Joined in parallel too: a serial copy of large glyph meshes costs as much as building them.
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

        // Shaft: bottom ring (y = 0) + top ring (y = shaftLen).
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

        const int ringVerts = segments + 1;
        for (int i = 0; i < segments; ++i) {
            const uint32_t bl = static_cast<uint32_t>(i);
            const uint32_t br = bl + 1;
            const uint32_t tl = bl + ringVerts;
            const uint32_t tr = tl + 1;
            indices.push_back(bl); indices.push_back(tl); indices.push_back(br);
            indices.push_back(br); indices.push_back(tl); indices.push_back(tr);
        }

        // Cone tip.
        const auto coneBaseStart = static_cast<uint32_t>(positions.size());
        for (int i = 0; i <= segments; ++i) {
            const float angle = static_cast<float>(i) / segments * pi2;
            const float cx = std::cos(angle) * coneRadius;
            const float cz = std::sin(angle) * coneRadius;
            const float ny = coneRadius / coneFraction; // slope
            const float nLen = std::sqrt(1.0f + ny * ny);
            positions.push_back({cx, shaftLen, cz});
            normals.push_back({std::cos(angle) / nLen, ny / nLen, std::sin(angle) / nLen});
        }

        const auto apexIdx = static_cast<uint32_t>(positions.size());
        positions.push_back({0.0f, 1.0f, 0.0f});
        normals.push_back({0.0f, 1.0f, 0.0f});

        for (int i = 0; i < segments; ++i) {
            indices.push_back(coneBaseStart + i);
            indices.push_back(apexIdx);
            indices.push_back(coneBaseStart + i + 1);
        }

        // Shaft bottom cap.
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

        for (int sub = 0; sub < subdivisions; ++sub) {
            std::vector<uint32_t> newIndices;
            newIndices.reserve(indices.size() * 4);

            // Edge midpoint cache: key = min(i,j)*N + max(i,j).
            std::unordered_map<uint64_t, uint32_t> midpointCache;

            auto getMidpoint = [&](uint32_t i0, uint32_t i1) -> uint32_t {
                const uint64_t key = (std::min(i0, i1) * 0x100000ull) + std::max(i0, i1);
                const auto it = midpointCache.find(key);
                if (it != midpointCache.end()) return it->second;

                const auto& p0 = positions[i0];
                const auto& p1 = positions[i1];
                Vec3f mid{(p0[0]+p1[0])*0.5f, (p0[1]+p1[1])*0.5f, (p0[2]+p1[2])*0.5f};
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

        // On a unit sphere the normal equals the position.
        normals.resize(positions.size());
        for (size_t i = 0; i < positions.size(); ++i) {
            normals[i] = positions[i];
        }
    }

    /// p' = R*(s*p) + t, with R column-major (R[col][row]; columns are the rotated basis).
    inline Vec3f transformVertex(const Vec3f& v, const std::array<Vec3f, 3>& R,
                                 const Vec3f& scale, const Vec3f& translate)
    {
        return {
            (R[0][0]*v[0]*scale[0] + R[1][0]*v[1]*scale[1] + R[2][0]*v[2]*scale[2]) + translate[0],
            (R[0][1]*v[0]*scale[0] + R[1][1]*v[1]*scale[1] + R[2][1]*v[2]*scale[2]) + translate[1],
            (R[0][2]*v[0]*scale[0] + R[1][2]*v[1]*scale[1] + R[2][2]*v[2]*scale[2]) + translate[2]
        };
    }

    /// Turned and made unit length.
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

    /// Rotation matrix mapping +Y to `dir`.
    inline std::array<Vec3f, 3> rotationFromDirection(const Vec3f& dir)
    {
        const float len = std::sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2]);
        if (len < 1e-8f) {
            return {Vec3f{1,0,0}, Vec3f{0,1,0}, Vec3f{0,0,1}};
        }
        const Vec3f y{dir[0]/len, dir[1]/len, dir[2]/len};

        Vec3f ref{0.0f, 0.0f, 1.0f};
        if (std::abs(y[0]*ref[0] + y[1]*ref[1] + y[2]*ref[2]) > 0.99f) {
            ref = {1.0f, 0.0f, 0.0f};
        }

        Vec3f x{
            y[1]*ref[2] - y[2]*ref[1],
            y[2]*ref[0] - y[0]*ref[2],
            y[0]*ref[1] - y[1]*ref[0]
        };
        float xLen = std::sqrt(x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        if (xLen > 1e-8f) { x[0]/=xLen; x[1]/=xLen; x[2]/=xLen; }

        Vec3f z{
            x[1]*y[2] - x[2]*y[1],
            x[2]*y[0] - x[0]*y[2],
            x[0]*y[1] - x[1]*y[0]
        };

        return {x, y, z};
    }

    struct PlacedArrow
    {
        Vec3f position;
        std::array<Vec3f, 3> rotation;   // +Y to the field's direction
        float scale = 1.0f;
        float t = 0.0f;                  // speed in the range, 0 to 1
    };

    /// False where the field has no velocity, or none that is a number.
    inline bool arrowAt(const VectorField3D& field, const ArrowGlyphParams& params, const int ix, const int iy, const int iz,
        PlacedArrow& out)
    {
        const Vec3f vel = field.values[field.index(ix, iy, iz)];
        const float speed = std::sqrt(vel[0]*vel[0] + vel[1]*vel[1] + vel[2]*vel[2]);
        if (!(speed >= 1e-8f)) return false;

        out.position = {
            field.domain.min[0] + (static_cast<float>(ix) + 0.5f) / field.dims[0] * field.domain.extentX(),
            field.domain.min[1] + (static_cast<float>(iy) + 0.5f) / field.dims[1] * field.domain.extentY(),
            field.domain.min[2] + (static_cast<float>(iz) + 0.5f) / field.dims[2] * field.domain.extentZ()};
        const float speedRange = std::max(params.speedMax - params.speedMin, 1e-6f);
        out.t = std::clamp((speed - params.speedMin) / speedRange, 0.0f, 1.0f);
        out.scale = params.scaleByMagnitude ? params.scale * (0.3f + 0.7f * out.t) : params.scale;
        out.rotation = rotationFromDirection(vel);
        return true;
    }

} // namespace detail

GlyphMesh generateArrowGlyphs(
    const VectorField3D& field,
    const ArrowGlyphParams& params,
    const GlyphPlacement& placement,
    const TransferFunction1D& tf)
{
    GlyphMesh result;
    if (!field.valid()) return result;

    std::vector<Vec3f> templatePos, templateNrm;
    std::vector<uint32_t> templateIdx;
    detail::generateArrowTemplate(templatePos, templateNrm, templateIdx,
        params.segments, params.shaftRadius, params.coneRadius, params.coneFraction);

    const auto templateVertCount = static_cast<uint32_t>(templatePos.size());
    const auto templateIdxCount = templateIdx.size();

    result = detail::glyphPlanes(field.dims[2], placement.stride[2], [&](GlyphMesh& result, const int iz) {
        for (int iy = 0; iy < field.dims[1]; iy += std::max(placement.stride[1], 1)) {
            for (int ix = 0; ix < field.dims[0]; ix += std::max(placement.stride[0], 1)) {
                detail::PlacedArrow arrow;
                if (!detail::arrowAt(field, params, ix, iy, iz, arrow)) continue;
                const Vec3f scale{arrow.scale, arrow.scale, arrow.scale};
                const Vec4f color = tf.sample(arrow.t);

                const auto baseVertex = static_cast<uint32_t>(result.vertices.size());
                for (uint32_t vi = 0; vi < templateVertCount; ++vi) {
                    GlyphVertex gv;
                    gv.position = detail::transformVertex(templatePos[vi], arrow.rotation, scale, arrow.position);
                    gv.normal = detail::transformNormal(templateNrm[vi], arrow.rotation);
                    gv.uv = {arrow.t, 0.0f};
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

GlyphTemplate arrowGlyphTemplate(const ArrowGlyphParams& params)
{
    GlyphTemplate result;
    detail::generateArrowTemplate(result.positions, result.normals, result.indices,
        params.segments, params.shaftRadius, params.coneRadius, params.coneFraction);
    return result;
}

GlyphTemplate sphereGlyphTemplate(const int subdivisions)
{
    GlyphTemplate result;
    detail::generateIcosphereTemplate(result.positions, result.normals, result.indices, std::clamp(subdivisions, 0, 5));
    return result;
}

std::vector<GlyphInstance> generateArrowInstances(
    const VectorField3D& field,
    const ArrowGlyphParams& params,
    const GlyphPlacement& placement,
    const TransferFunction1D& tf)
{
    if (!field.valid()) return {};

    const int stepZ = std::max(placement.stride[2], 1);
    const auto planes = static_cast<size_t>((field.dims[2] + stepZ - 1) / stepZ);
    const unsigned chunks = parallelThreads(planes);
    std::vector<std::vector<GlyphInstance>> parts(chunks);
    parallelChunks(planes, chunks, [&](const unsigned chunk, const size_t begin, const size_t end) {
        for (size_t plane = begin; plane < end; ++plane) {
            const int iz = static_cast<int>(plane) * stepZ;
            for (int iy = 0; iy < field.dims[1]; iy += std::max(placement.stride[1], 1)) {
                for (int ix = 0; ix < field.dims[0]; ix += std::max(placement.stride[0], 1)) {
                    detail::PlacedArrow arrow;
                    if (!detail::arrowAt(field, params, ix, iy, iz, arrow)) continue;
                    GlyphInstance instance;
                    for (size_t c = 0; c < 3; ++c) {
                        for (size_t r = 0; r < 3; ++r) {
                            instance.model[c * 4 + r] = arrow.rotation[c][r] * arrow.scale;
                        }
                        instance.model[12 + c] = arrow.position[c];
                    }
                    instance.color = tf.sample(arrow.t);
                    parts[chunk].push_back(instance);
                }
            }
        }
    });
    // In plane order, as a serial run gives.
    std::vector<GlyphInstance> result;
    size_t total = 0;
    for (const auto& part : parts) total += part.size();
    result.reserve(total);
    for (const auto& part : parts) result.insert(result.end(), part.begin(), part.end());
    return result;
}

namespace detail
{
    struct PlacedEllipsoid
    {
        Vec3f position;
        std::array<Vec3f, 3> axes;  // unit columns, right-handed
        Vec3f scale;
        float t = 0.0f;             // von Mises over the largest eigenvalue, 0-1
    };

    inline PlacedEllipsoid ellipsoidAt(const TensorField3D& field, const TensorGlyphParams& params, const int ix, const int iy,
        const int iz)
    {
        PlacedEllipsoid out;
        out.position = {field.domain.min[0] + (static_cast<float>(ix) + 0.5f) / field.dims[0] * field.domain.extentX(),
            field.domain.min[1] + (static_cast<float>(iy) + 0.5f) / field.dims[1] * field.domain.extentY(),
            field.domain.min[2] + (static_cast<float>(iz) + 0.5f) / field.dims[2] * field.domain.extentZ()};
        const float eigenRange = std::max(params.eigenvalueMax, 1e-6f);
        const Vec6f t = field.values[field.index(ix, iy, iz)];
        const auto eigen = tensor::eigendecompose(t);
        if (params.scaleByEigen) {
            for (int d = 0; d < 3; ++d) {
                const float s = std::clamp(std::abs(eigen.eigenvalues[d]) / eigenRange, 0.0f, 1.0f) * params.scale;
                out.scale[d] = std::max(s, params.minRadius);
            }
        } else {
            out.scale = {params.scale, params.scale, params.scale};
        }
        out.axes = eigen.eigenvectors;
        // An eigenvector's sign is free: a left-handed set would turn the triangles inside out.
        const Vec3f& a = out.axes[0];
        const Vec3f& b = out.axes[1];
        Vec3f& c = out.axes[2];
        const float det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        if (det < 0.0f) {
            c = {-c[0], -c[1], -c[2]};
        }
        out.t = std::clamp(tensor::vonMises(t) / eigenRange, 0.0f, 1.0f);
        return out;
    }
}

std::vector<GlyphInstance> generateTensorInstances(
    const TensorField3D& field,
    const TensorGlyphParams& params,
    const GlyphPlacement& placement,
    const TransferFunction1D& tf)
{
    std::vector<GlyphInstance> result;
    if (!field.valid()) return result;
    for (int iz = 0; iz < field.dims[2]; iz += std::max(placement.stride[2], 1)) {
        for (int iy = 0; iy < field.dims[1]; iy += std::max(placement.stride[1], 1)) {
            for (int ix = 0; ix < field.dims[0]; ix += std::max(placement.stride[0], 1)) {
                const detail::PlacedEllipsoid e = detail::ellipsoidAt(field, params, ix, iy, iz);
                GlyphInstance instance;
                for (size_t c = 0; c < 3; ++c) {
                    for (size_t r = 0; r < 3; ++r) {
                        instance.model[c * 4 + r] = e.axes[c][r] * e.scale[c];
                    }
                    instance.model[12 + c] = e.position[c];
                }
                instance.color = tf.sample(e.t);
                result.push_back(instance);
            }
        }
    }
    return result;
}

GlyphMesh generateTensorGlyphs(
    const TensorField3D& field,
    const TensorGlyphParams& params,
    const GlyphPlacement& placement,
    const TransferFunction1D& tf)
{
    GlyphMesh result;
    if (!field.valid()) return result;

    std::vector<Vec3f> templatePos, templateNrm;
    std::vector<uint32_t> templateIdx;
    detail::generateIcosphereTemplate(templatePos, templateNrm, templateIdx, params.subdivisions);

    const auto templateVertCount = static_cast<uint32_t>(templatePos.size());
    const auto templateIdxCount = templateIdx.size();

    result = detail::glyphPlanes(field.dims[2], placement.stride[2], [&](GlyphMesh& result, const int iz) {
        for (int iy = 0; iy < field.dims[1]; iy += std::max(placement.stride[1], 1)) {
            for (int ix = 0; ix < field.dims[0]; ix += std::max(placement.stride[0], 1)) {
                const detail::PlacedEllipsoid e = detail::ellipsoidAt(field, params, ix, iy, iz);
                const Vec4f color = tf.sample(e.t);

                const auto baseVertex = static_cast<uint32_t>(result.vertices.size());
                for (uint32_t vi = 0; vi < templateVertCount; ++vi) {
                    GlyphVertex gv;
                    gv.position = detail::transformVertex(templatePos[vi], e.axes, e.scale, e.position);
                    // An ellipsoid's normal: the sphere's over the half-axes, then turned.
                    const Vec3f& n = templateNrm[vi];
                    gv.normal = detail::transformNormal({n[0] / e.scale[0], n[1] / e.scale[1], n[2] / e.scale[2]}, e.axes);
                    gv.uv = {e.t, 0.0f};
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

GlyphLineMesh generateHedgehogPlot(
    const VectorField3D& field,
    const HedgehogParams& params,
    const GlyphPlacement& placement,
    const TransferFunction1D& tf)
{
    GlyphLineMesh result;
    if (!field.valid()) return result;

    const float speedRange = std::max(params.speedMax - params.speedMin, 1e-6f);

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

                if (!(speed >= 1e-8f)) continue;

                float lineScale = params.scale;
                if (params.scaleByMagnitude) {
                    const float t = std::clamp((speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                    lineScale *= (0.2f + 0.8f * t);
                }

                const float tNorm = std::clamp((speed - params.speedMin) / speedRange, 0.0f, 1.0f);
                const Vec4f color = tf.sample(tNorm);

                const Vec3f dir{vel[0]/speed, vel[1]/speed, vel[2]/speed};

                GlyphVertex start;
                start.position = {px, py, pz};
                start.normal = {0.0f, 1.0f, 0.0f};
                start.uv = {tNorm, 0.0f};
                start.color = color;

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
