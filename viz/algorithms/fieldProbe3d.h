//
// Field probing for 3D scalar and vector fields.
//
// Samples field values at discrete locations:
//   - Point probes:  sample at individual world positions
//   - Line probes:   sample along a 3D ray/segment at N points
//   - Plane probes:  sample on a 2D grid in a plane (see also CuttingPlane3D)
//
// Supports both scalar (Volume3D) and vector (VectorField3D) fields.
//
// Output is a ProbeResult containing:
//   - Sample positions (world space)
//   - Scalar values (from Volume3D or velocity magnitude)
//   - Vector values (from VectorField3D)
//   - Derived quantities (speed, divergence, curl magnitude)
//
// References:
//   - VTK vtkProbeFilter, vtkProbeLineFilter
//   - Inviwo Volume/Field probing processors
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../types/vectorField3d.h"
#include "../types/vectorTypes.h"
#include "../volume.h"

namespace vis
{
    // ── Probe sample types ──────────────────────────────────────────────

    /// A single probed sample with position and values.
    struct ProbeSample3D
    {
        Vec3f position{0,0,0};
        float scalar = 0.0f;         ///< Scalar value (volume) or speed.
        Vec3f vector{0,0,0};         ///< Vector value (velocity).
        float speed = 0.0f;          ///< |vector|.
        float parameter = 0.0f;      ///< Parametric position [0, 1] along probe line.
        bool  insideDomain = false;  ///< Whether position is inside the field domain.
    };

    /// Collection of probe samples along a line or at points.
    struct ProbeResult3D
    {
        std::vector<ProbeSample3D> samples;
        std::string description;     ///< Human-readable description.

        // ── Statistics ───────────────────────────────────────────────
        float scalarMin = 0.0f;
        float scalarMax = 0.0f;
        float scalarMean = 0.0f;
        float speedMin = 0.0f;
        float speedMax = 0.0f;
        float speedMean = 0.0f;

        [[nodiscard]] bool empty() const { return samples.empty(); }
        [[nodiscard]] size_t size() const { return samples.size(); }

        /// Recompute statistics from samples.
        void computeStatistics()
        {
            if (samples.empty()) return;

            scalarMin = std::numeric_limits<float>::max();
            scalarMax = std::numeric_limits<float>::lowest();
            speedMin  = std::numeric_limits<float>::max();
            speedMax  = std::numeric_limits<float>::lowest();
            float scalarSum = 0.0f;
            float speedSum  = 0.0f;
            int count = 0;

            for (const auto& s : samples) {
                if (!s.insideDomain) continue;
                scalarMin = std::min(scalarMin, s.scalar);
                scalarMax = std::max(scalarMax, s.scalar);
                speedMin  = std::min(speedMin,  s.speed);
                speedMax  = std::max(speedMax,  s.speed);
                scalarSum += s.scalar;
                speedSum  += s.speed;
                ++count;
            }

            if (count > 0) {
                scalarMean = scalarSum / static_cast<float>(count);
                speedMean  = speedSum  / static_cast<float>(count);
            }
        }
    };

    // ── Probe line definition ───────────────────────────────────────────

    struct ProbeLine
    {
        Vec3f start{0,0,0};
        Vec3f end{1,0,0};
        int   numSamples = 100;

        /// Convenience: axis-aligned probe lines through domain center.
        static ProbeLine axisX(const Domain3D& dom, int n = 100)
        {
            const Vec3f c = dom.center();
            return {{dom.min[0], c[1], c[2]}, {dom.max[0], c[1], c[2]}, n};
        }
        static ProbeLine axisY(const Domain3D& dom, int n = 100)
        {
            const Vec3f c = dom.center();
            return {{c[0], dom.min[1], c[2]}, {c[0], dom.max[1], c[2]}, n};
        }
        static ProbeLine axisZ(const Domain3D& dom, int n = 100)
        {
            const Vec3f c = dom.center();
            return {{c[0], c[1], dom.min[2]}, {c[0], c[1], dom.max[2]}, n};
        }
    };

    // ── FieldProbe3D ────────────────────────────────────────────────────

    class FieldProbe3D
    {
    public:
        // ── Point probing ────────────────────────────────────────────

        /// Probe a scalar field (Volume3D) at a single point.
        [[nodiscard]] static ProbeSample3D probePoint(
            const Volume3D& volume,
            const Vec3f& position)
        {
            ProbeSample3D s;
            s.position = position;
            s.insideDomain = volume.domain.contains(position);
            s.parameter = 0.0f;

            if (s.insideDomain && volume.valid()) {
                s.scalar = volume.sampleTrilinear(position);
            }
            return s;
        }

        /// Probe a vector field at a single point.
        [[nodiscard]] static ProbeSample3D probePoint(
            const VectorField3D& field,
            const Vec3f& position)
        {
            ProbeSample3D s;
            s.position = position;
            s.insideDomain = field.domain.contains(position);
            s.parameter = 0.0f;

            if (s.insideDomain && field.valid()) {
                s.vector = field.sampleTrilinear(position);
                s.speed = std::sqrt(
                    s.vector[0]*s.vector[0] +
                    s.vector[1]*s.vector[1] +
                    s.vector[2]*s.vector[2]);
                s.scalar = s.speed;
            }
            return s;
        }

        // ── Multi-point probing ──────────────────────────────────────

        /// Probe a scalar field at multiple points.
        [[nodiscard]] static ProbeResult3D probePoints(
            const Volume3D& volume,
            const std::vector<Vec3f>& positions)
        {
            ProbeResult3D result;
            result.samples.reserve(positions.size());
            result.description = "Point probe (scalar)";

            for (size_t i = 0; i < positions.size(); ++i) {
                auto s = probePoint(volume, positions[i]);
                s.parameter = (positions.size() > 1)
                    ? static_cast<float>(i) / static_cast<float>(positions.size() - 1)
                    : 0.0f;
                result.samples.push_back(s);
            }

            result.computeStatistics();
            return result;
        }

        /// Probe a vector field at multiple points.
        [[nodiscard]] static ProbeResult3D probePoints(
            const VectorField3D& field,
            const std::vector<Vec3f>& positions)
        {
            ProbeResult3D result;
            result.samples.reserve(positions.size());
            result.description = "Point probe (vector)";

            for (size_t i = 0; i < positions.size(); ++i) {
                auto s = probePoint(field, positions[i]);
                s.parameter = (positions.size() > 1)
                    ? static_cast<float>(i) / static_cast<float>(positions.size() - 1)
                    : 0.0f;
                result.samples.push_back(s);
            }

            result.computeStatistics();
            return result;
        }

        // ── Line probing ─────────────────────────────────────────────

        /// Probe a scalar field along a line segment.
        [[nodiscard]] static ProbeResult3D probeLine(
            const Volume3D& volume,
            const ProbeLine& line)
        {
            ProbeResult3D result;
            const int n = std::max(2, line.numSamples);
            result.samples.reserve(static_cast<size_t>(n));
            result.description = "Line probe (scalar)";

            for (int i = 0; i < n; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(n - 1);
                const Vec3f pos = {
                    line.start[0] + t * (line.end[0] - line.start[0]),
                    line.start[1] + t * (line.end[1] - line.start[1]),
                    line.start[2] + t * (line.end[2] - line.start[2])
                };

                auto s = probePoint(volume, pos);
                s.parameter = t;
                result.samples.push_back(s);
            }

            result.computeStatistics();
            return result;
        }

        /// Probe a vector field along a line segment.
        [[nodiscard]] static ProbeResult3D probeLine(
            const VectorField3D& field,
            const ProbeLine& line)
        {
            ProbeResult3D result;
            const int n = std::max(2, line.numSamples);
            result.samples.reserve(static_cast<size_t>(n));
            result.description = "Line probe (vector)";

            for (int i = 0; i < n; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(n - 1);
                const Vec3f pos = {
                    line.start[0] + t * (line.end[0] - line.start[0]),
                    line.start[1] + t * (line.end[1] - line.start[1]),
                    line.start[2] + t * (line.end[2] - line.start[2])
                };

                auto s = probePoint(field, pos);
                s.parameter = t;
                result.samples.push_back(s);
            }

            result.computeStatistics();
            return result;
        }

        // ── Derived field probing ────────────────────────────────────

        /// Probe divergence along a line.
        [[nodiscard]] static ProbeResult3D probeDivergence(
            const VectorField3D& field,
            const ProbeLine& line)
        {
            ProbeResult3D result;
            const int n = std::max(2, line.numSamples);
            result.samples.reserve(static_cast<size_t>(n));
            result.description = "Line probe (divergence)";

            for (int i = 0; i < n; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(n - 1);
                const Vec3f pos = {
                    line.start[0] + t * (line.end[0] - line.start[0]),
                    line.start[1] + t * (line.end[1] - line.start[1]),
                    line.start[2] + t * (line.end[2] - line.start[2])
                };

                ProbeSample3D s;
                s.position = pos;
                s.parameter = t;
                s.insideDomain = field.domain.contains(pos);

                if (s.insideDomain && field.valid()) {
                    s.scalar = field.sampleDivergence(pos);
                    s.vector = field.sampleTrilinear(pos);
                    s.speed = std::sqrt(
                        s.vector[0]*s.vector[0] +
                        s.vector[1]*s.vector[1] +
                        s.vector[2]*s.vector[2]);
                }

                result.samples.push_back(s);
            }

            result.computeStatistics();
            return result;
        }

        /// Probe curl magnitude along a line.
        [[nodiscard]] static ProbeResult3D probeCurlMagnitude(
            const VectorField3D& field,
            const ProbeLine& line)
        {
            ProbeResult3D result;
            const int n = std::max(2, line.numSamples);
            result.samples.reserve(static_cast<size_t>(n));
            result.description = "Line probe (vorticity)";

            for (int i = 0; i < n; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(n - 1);
                const Vec3f pos = {
                    line.start[0] + t * (line.end[0] - line.start[0]),
                    line.start[1] + t * (line.end[1] - line.start[1]),
                    line.start[2] + t * (line.end[2] - line.start[2])
                };

                ProbeSample3D s;
                s.position = pos;
                s.parameter = t;
                s.insideDomain = field.domain.contains(pos);

                if (s.insideDomain && field.valid()) {
                    const Vec3f curl = field.sampleCurl(pos);
                    s.scalar = std::sqrt(
                        curl[0]*curl[0] + curl[1]*curl[1] + curl[2]*curl[2]);
                    s.vector = field.sampleTrilinear(pos);
                    s.speed = std::sqrt(
                        s.vector[0]*s.vector[0] +
                        s.vector[1]*s.vector[1] +
                        s.vector[2]*s.vector[2]);
                }

                result.samples.push_back(s);
            }

            result.computeStatistics();
            return result;
        }
    };

} // namespace vis
