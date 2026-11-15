//
// Tube mesh generator: converts 3D polylines into cylindrical tube geometry.
// Produces indexed triangle meshes with positions, normals, UVs, and per-vertex
// colors (for velocity-mapped coloring via transfer functions).
//
// Inspired by Inviwo TubeRendering / StreamRibbon processors.
//

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "../data/colormaps.h"
#include "../data/transferFunction.h"
#include "../types/lineSet3d.h"
#include "../types/lineScalars.h"
#include "../types/vectorTypes.h"

namespace vis
{
    /// Per-vertex data for a generated tube mesh.
    struct TubeVertex
    {
        Vec3f position{0.0f, 0.0f, 0.0f};
        Vec3f normal{0.0f, 0.0f, 0.0f};
        Vec2f uv{0.0f, 0.0f};
        Vec4f color{1.0f, 1.0f, 1.0f, 1.0f}; // RGBA vertex color

        /// A second channel a custom shader can read, carried through to the
        /// engine's uv1 attribute. The first component is whatever `auxScalarFn`
        /// returned at this ring; the second is the ring's radius.
        ///
        /// The radius is always written, because it is what lets a shader undo
        /// the sweep: the centre of the ring is `position - uv1.y * normal`, the
        /// normal being the outward direction the point was offset along. A
        /// shader that has to move the curve rather than the surface — bending a
        /// trajectory without shearing the tube drawn around it — needs the two
        /// apart, and this is the only place they can still be separated.
        Vec2f uv1{0.0f, 0.0f};
    };

    /// A complete tube mesh ready for GPU upload.
    struct TubeMesh
    {
        std::vector<TubeVertex> vertices;
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return vertices.empty() || indices.empty(); }
        [[nodiscard]] size_t vertexCount() const { return vertices.size(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    /// Legacy transfer function type: maps a normalized scalar [0,1] to RGBA.
    /// Kept for backward compatibility.  Prefer TransferFunction1D for new code.
    using TransferFunction = Vec4f(*)(float t);

    /// Per-line color function: maps a line's seed/line index to a single RGBA.
    /// When set on TubeMeshParams::lineColorFn, overrides per-vertex speed-based
    /// coloring with a flat color per line. Useful for per-neuron or
    /// per-streamline palette visualizations (pastel rainbow, cell-type coloring,
    /// etc.).
    using LineColorFunction = Vec4f(*)(size_t lineIndex);

    /// The default line colouring: viridis (function pointer form).
    inline Vec4f defaultTransferFunction(const float t)
    {
        return colormaps::viridis(t);
    }

    /// Legacy: heat colormap (function pointer form).
    Vec4f heatTransferFunction(const float t);

    struct TubeMeshParams
    {
        float radius = 0.02f;
        int segments = 8;          // circumferential segments per ring
        bool capEnds = true;       // add flat caps at start/end

        /// Transfer function for mapping normalized speed to vertex color.
        /// If `transferFn` has stops, it is used.  Otherwise, falls back to
        /// the legacy `colorFn` function pointer.
        TransferFunction1D transferFn;

        /// Legacy function pointer (backward compatible).
        /// Used only when `transferFn` has no stops.
        TransferFunction colorFn = &defaultTransferFunction;

        /// Optional per-line color override. When non-null, each line is given
        /// a single flat color from this function (indexed by the line's seed
        /// index), and speed-based coloring via `transferFn`/`colorFn` is
        /// bypassed. Leave null for the default speed ramp.
        LineColorFunction lineColorFn = nullptr;

        float speedMin = 0.0f;     // for normalizing speed → [0,1]
        float speedMax = 1.0f;

        /// Colour by something other than speed. When set, this scalar is
        /// evaluated at every point, its range resolved across the whole line set
        /// under `scalarRange`, and the normalized result fed to the transfer
        /// function in place of normalized speed. Angular rotation rate is the
        /// motivating case: two points of a vortex can share a speed and still be
        /// turning at completely different rates.
        LineScalarFn scalarFn = nullptr;
        ScalarRangeParams scalarRange{};

        /// A second per-point scalar, written to each vertex's `uv1.x` raw —
        /// no range resolution, no normalization, no ramp. It is not a colour
        /// source but a quantity a custom shader needs at full precision, so
        /// mapping it to [0, 1] here would throw away exactly what it is for.
        LineScalarFn auxScalarFn = nullptr;

        /// Shrink the radius to nothing over this fraction of the line at each
        /// end, so a tube ends in a point rather than a cut-off cylinder. Zero
        /// keeps the full radius all the way to the tip. Tapered ends need no
        /// caps, and `capEnds` is ignored while this is positive.
        float endTaper = 0.0f;

        /// Radius at the widest point, as a multiple of `radius`, when the scalar
        /// is at the top of its range. One keeps every tube the same thickness.
        float radiusScalarGain = 1.0f;

        /// Sample the active transfer function at parameter t ∈ [0,1].
        [[nodiscard]] Vec4f sampleColor(float t) const
        {
            if (transferFn.stopCount() > 0) {
                return transferFn.sample(t);
            }
            return colorFn ? colorFn(t) : Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
    };

    class TubeMeshGenerator
    {
    public:
        /// Generate tube meshes for all lines in a LineSet3D.
        [[nodiscard]] TubeMesh generate(const LineSet3D& lineSet, const TubeMeshParams& params) const;

        /// Generate a tube mesh for a single polyline.
        [[nodiscard]] TubeMesh generate(const Polyline3D& line, const TubeMeshParams& params) const;

    private:
        void appendTube(TubeMesh& mesh, const Polyline3D& line,
                        const TubeMeshParams& params, const int segs,
                        const size_t lineIndex, const ScalarMapping& mapping) const;

        // ── Math helpers ───────────────────────────────────────────────

        [[nodiscard]] static Vec3f sub(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static Vec3f add(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static Vec3f scale(const Vec3f& v, const float s);

        [[nodiscard]] static float dot(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static Vec3f cross(const Vec3f& a, const Vec3f& b);

        [[nodiscard]] static float length(const Vec3f& v);

        [[nodiscard]] static Vec3f normalize(const Vec3f& v);

        /// Find a vector perpendicular to the given tangent.
        [[nodiscard]] static Vec3f findPerpendicular(const Vec3f& tangent);

        /// Parallel transport: rotate a reference frame from one tangent to the next.
        /// This prevents the tube from twisting as the curve bends.
        static void parallelTransport(const Vec3f& prevNormal, const Vec3f& prevBinormal,
                                       const Vec3f& prevTangent, const Vec3f& currTangent,
                                       Vec3f& outNormal, Vec3f& outBinormal);

        /// Rodrigues' rotation: rotate v around axis by angle (given cos/sin).
        [[nodiscard]] static Vec3f rotateRodrigues(const Vec3f& v, const Vec3f& axis,
                                                    const float cosAngle, const float sinAngle);
    };
}
