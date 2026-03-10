//
// Procedural 3D volume generators for visualization demos.
//
// Provides analytic scalar-field functions that fill a Volume3D,
// inspired by common scientific visualization test datasets:
//   - Gaussian thermal plume (rising hot gas column with turbulence)
//   - Multi-blob metaball field
//   - Tangle (implicit algebraic surface)
//   - Nucleon (electron density proxy)
//
// All generators produce a Volume3D with values typically in [0,1].
//

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>

#include "../volume.h"
#include "../types/vectorTypes.h"

namespace vis::volumeGenerators3d
{
    // ── Parameters ───────────────────────────────────────────────────────

    struct GaussianPlumeParams
    {
        float coreRadius    = 0.15f;   // radius of the central hot column
        float riseRate      = 0.6f;    // how strongly plume narrows toward top
        float turbulence    = 3.0f;    // frequency of sine-based perturbation
        float turbAmplitude = 0.12f;   // amplitude of spatial perturbation
        float baseIntensity = 1.0f;    // peak density at core
        float verticalDecay = 0.3f;    // exponential decay of intensity toward top
    };

    struct MetaballParams
    {
        struct Ball { Vec3f center; float radius; float strength; };
        std::vector<Ball> balls = {
            {{0.3f, 0.4f, 0.5f}, 0.2f, 1.0f},
            {{0.6f, 0.5f, 0.4f}, 0.18f, 0.9f},
            {{0.5f, 0.7f, 0.6f}, 0.15f, 0.8f},
            {{0.4f, 0.3f, 0.7f}, 0.22f, 1.1f}
        };
        float threshold = 0.5f;  // isovalue where surface appears
    };

    struct TangleParams
    {
        float scale = 1.0f;   // domain scale factor
    };

    struct NucleonParams
    {
        int shellCount       = 3;       // number of electron shells
        float shellSpacing   = 0.25f;   // distance between shells
        float shellThickness = 0.08f;   // Gaussian width of each shell
        float coreRadius     = 0.1f;    // central nucleus Gaussian radius
        float coreStrength   = 1.0f;    // nucleus peak intensity
        float shellStrength  = 0.6f;    // shell peak intensity
    };

    // ── Generators ───────────────────────────────────────────────────────

    /// Gaussian thermal plume: a rising column of hot gas with turbulent edges.
    /// Domain should be roughly [-1,1]^3 (or similar aspect).
    /// Values in [0, baseIntensity].
    inline std::shared_ptr<Volume3D> makeGaussianPlume(
        const Vec3i& dims,
        const Domain3D& domain,
        float time = 0.0f,
        const GaussianPlumeParams& params = {})
    {
        auto vol = std::make_shared<Volume3D>();
        vol->resize(dims);
        vol->spacing = {
            domain.extentX() / static_cast<float>(dims[0] - 1),
            domain.extentY() / static_cast<float>(dims[1] - 1),
            domain.extentZ() / static_cast<float>(dims[2] - 1)
        };
        vol->domain = domain;

        const float cx = (domain.min[0] + domain.max[0]) * 0.5f;
        const float cz = (domain.min[2] + domain.max[2]) * 0.5f;
        const float yMin = domain.min[1];
        const float yMax = domain.max[1];
        const float yRange = yMax - yMin;

        for (int iz = 0; iz < dims[2]; ++iz) {
            const float wz = domain.min[2] + static_cast<float>(iz) / static_cast<float>(dims[2] - 1) * domain.extentZ();
            for (int iy = 0; iy < dims[1]; ++iy) {
                const float wy = domain.min[1] + static_cast<float>(iy) / static_cast<float>(dims[1] - 1) * domain.extentY();
                for (int ix = 0; ix < dims[0]; ++ix) {
                    const float wx = domain.min[0] + static_cast<float>(ix) / static_cast<float>(dims[0] - 1) * domain.extentX();

                    // Normalized height [0,1]
                    const float h = (wy - yMin) / yRange;

                    // Plume core center with time-dependent sway
                    const float sway = params.turbAmplitude *
                        std::sin(params.turbulence * h + time * 2.0f) *
                        std::cos(params.turbulence * 0.7f * h + time * 1.3f);

                    const float dx = wx - (cx + sway);
                    const float dz = wz - (cz + sway * 0.6f);

                    // Radius narrows toward top (inverted funnel)
                    const float r = params.coreRadius * (1.0f + params.riseRate * (1.0f - h));
                    const float dist2 = (dx * dx + dz * dz) / (r * r);

                    // Gaussian radial profile
                    float val = std::exp(-dist2 * 2.0f);

                    // Vertical decay: strongest at bottom, fading at top
                    val *= params.baseIntensity * std::exp(-params.verticalDecay * h);

                    // Add turbulent wisps
                    const float wisp = 0.15f * std::exp(-dist2 * 0.5f) *
                        std::sin(params.turbulence * 2.0f * wx + time) *
                        std::cos(params.turbulence * 1.5f * wz + time * 0.7f) *
                        std::sin(params.turbulence * wy + time * 0.5f);
                    val += std::max(0.0f, wisp);

                    vol->data[vol->index(ix, iy, iz)] = std::clamp(val, 0.0f, params.baseIntensity);
                }
            }
        }

        return vol;
    }

    /// Metaball field: sum of inverse-distance Gaussian blobs.
    /// Good for testing isosurface extraction (organic-looking shapes).
    /// Values in [0, ~sum of strengths].
    inline std::shared_ptr<Volume3D> makeMetaballs(
        const Vec3i& dims,
        const Domain3D& domain,
        const MetaballParams& params = {})
    {
        auto vol = std::make_shared<Volume3D>();
        vol->resize(dims);
        vol->spacing = {
            domain.extentX() / static_cast<float>(dims[0] - 1),
            domain.extentY() / static_cast<float>(dims[1] - 1),
            domain.extentZ() / static_cast<float>(dims[2] - 1)
        };
        vol->domain = domain;

        for (int iz = 0; iz < dims[2]; ++iz) {
            const float wz = domain.min[2] + static_cast<float>(iz) / static_cast<float>(dims[2] - 1) * domain.extentZ();
            for (int iy = 0; iy < dims[1]; ++iy) {
                const float wy = domain.min[1] + static_cast<float>(iy) / static_cast<float>(dims[1] - 1) * domain.extentY();
                for (int ix = 0; ix < dims[0]; ++ix) {
                    const float wx = domain.min[0] + static_cast<float>(ix) / static_cast<float>(dims[0] - 1) * domain.extentX();

                    float val = 0.0f;
                    for (const auto& ball : params.balls) {
                        const float dx = wx - ball.center[0];
                        const float dy = wy - ball.center[1];
                        const float dz = wz - ball.center[2];
                        const float r2 = (dx * dx + dy * dy + dz * dz) / (ball.radius * ball.radius);
                        val += ball.strength * std::exp(-r2 * 2.0f);
                    }

                    vol->data[vol->index(ix, iy, iz)] = val;
                }
            }
        }

        return vol;
    }

    /// Tangle field: implicit algebraic surface (x^4 - 5x^2 + y^4 - 5y^2 + z^4 - 5z^2 + c).
    /// Classic test for marching cubes. Values centered around 0; isovalue 0 gives the surface.
    /// Domain should be roughly [-2.5, 2.5]^3.
    inline std::shared_ptr<Volume3D> makeTangle(
        const Vec3i& dims,
        const Domain3D& domain,
        const TangleParams& params = {})
    {
        auto vol = std::make_shared<Volume3D>();
        vol->resize(dims);
        vol->spacing = {
            domain.extentX() / static_cast<float>(dims[0] - 1),
            domain.extentY() / static_cast<float>(dims[1] - 1),
            domain.extentZ() / static_cast<float>(dims[2] - 1)
        };
        vol->domain = domain;

        const float s = params.scale;
        float minVal = 1e30f, maxVal = -1e30f;

        for (int iz = 0; iz < dims[2]; ++iz) {
            const float wz = domain.min[2] + static_cast<float>(iz) / static_cast<float>(dims[2] - 1) * domain.extentZ();
            for (int iy = 0; iy < dims[1]; ++iy) {
                const float wy = domain.min[1] + static_cast<float>(iy) / static_cast<float>(dims[1] - 1) * domain.extentY();
                for (int ix = 0; ix < dims[0]; ++ix) {
                    const float wx = domain.min[0] + static_cast<float>(ix) / static_cast<float>(dims[0] - 1) * domain.extentX();

                    const float x = wx * s;
                    const float y = wy * s;
                    const float z = wz * s;

                    const float x2 = x * x;
                    const float y2 = y * y;
                    const float z2 = z * z;

                    // Tangle implicit function: x^4 - 5x^2 + y^4 - 5y^2 + z^4 - 5z^2 + 11.8
                    const float val = x2 * x2 - 5.0f * x2 +
                                      y2 * y2 - 5.0f * y2 +
                                      z2 * z2 - 5.0f * z2 + 11.8f;

                    vol->data[vol->index(ix, iy, iz)] = val;
                    minVal = std::min(minVal, val);
                    maxVal = std::max(maxVal, val);
                }
            }
        }

        // Normalize to [0, 1] for consistent transfer function mapping
        if (maxVal > minVal) {
            const float invRange = 1.0f / (maxVal - minVal);
            for (auto& v : vol->data) {
                v = (v - minVal) * invRange;
            }
        }

        return vol;
    }

    /// Nucleon field: concentric electron-shell-like structure with a dense core.
    /// Inspired by quantum chemistry visualizations (electron density).
    /// Domain should be roughly [-1,1]^3.
    inline std::shared_ptr<Volume3D> makeNucleon(
        const Vec3i& dims,
        const Domain3D& domain,
        const NucleonParams& params = {})
    {
        auto vol = std::make_shared<Volume3D>();
        vol->resize(dims);
        vol->spacing = {
            domain.extentX() / static_cast<float>(dims[0] - 1),
            domain.extentY() / static_cast<float>(dims[1] - 1),
            domain.extentZ() / static_cast<float>(dims[2] - 1)
        };
        vol->domain = domain;

        const float cx = (domain.min[0] + domain.max[0]) * 0.5f;
        const float cy = (domain.min[1] + domain.max[1]) * 0.5f;
        const float cz = (domain.min[2] + domain.max[2]) * 0.5f;

        for (int iz = 0; iz < dims[2]; ++iz) {
            const float wz = domain.min[2] + static_cast<float>(iz) / static_cast<float>(dims[2] - 1) * domain.extentZ();
            for (int iy = 0; iy < dims[1]; ++iy) {
                const float wy = domain.min[1] + static_cast<float>(iy) / static_cast<float>(dims[1] - 1) * domain.extentY();
                for (int ix = 0; ix < dims[0]; ++ix) {
                    const float wx = domain.min[0] + static_cast<float>(ix) / static_cast<float>(dims[0] - 1) * domain.extentX();

                    const float dx = wx - cx;
                    const float dy = wy - cy;
                    const float dz = wz - cz;
                    const float r = std::sqrt(dx * dx + dy * dy + dz * dz);

                    // Central nucleus
                    float val = params.coreStrength * std::exp(-(r * r) / (params.coreRadius * params.coreRadius));

                    // Concentric shells (Gaussian rings)
                    for (int s = 1; s <= params.shellCount; ++s) {
                        const float shellR = static_cast<float>(s) * params.shellSpacing;
                        const float dr = r - shellR;
                        val += params.shellStrength * std::exp(-(dr * dr) / (params.shellThickness * params.shellThickness));
                    }

                    vol->data[vol->index(ix, iy, iz)] = val;
                }
            }
        }

        return vol;
    }

    /// Procedural cloud layer: a flat horizontal sheet with time-varying
    /// turbulent density blobs.  Y is the altitude (thin) axis.
    /// Produces values in [0, 1], suitable for multi-layer isosurface extraction.
    /// Domain should have Y much smaller than X/Z (e.g. 20×3×20).
    inline std::shared_ptr<Volume3D> makeCloudLayer(
        const Vec3i& dims,
        const Domain3D& domain,
        float time = 0.0f)
    {
        auto vol = std::make_shared<Volume3D>();
        vol->resize(dims);
        vol->spacing = {
            domain.extentX() / static_cast<float>(dims[0] - 1),
            domain.extentY() / static_cast<float>(dims[1] - 1),
            domain.extentZ() / static_cast<float>(dims[2] - 1)
        };
        vol->domain = domain;

        const float cx = (domain.min[0] + domain.max[0]) * 0.5f;
        const float cy = (domain.min[1] + domain.max[1]) * 0.5f;
        const float cz = (domain.min[2] + domain.max[2]) * 0.5f;
        const float yHalf = domain.extentY() * 0.5f;
        const float xzRadius = std::max(domain.extentX(), domain.extentZ()) * 0.45f;

        for (int iz = 0; iz < dims[2]; ++iz) {
            const float wz = domain.min[2] + static_cast<float>(iz) / static_cast<float>(dims[2] - 1) * domain.extentZ();
            for (int iy = 0; iy < dims[1]; ++iy) {
                const float wy = domain.min[1] + static_cast<float>(iy) / static_cast<float>(dims[1] - 1) * domain.extentY();
                for (int ix = 0; ix < dims[0]; ++ix) {
                    const float wx = domain.min[0] + static_cast<float>(ix) / static_cast<float>(dims[0] - 1) * domain.extentX();

                    const float dx = wx - cx;
                    const float dy = wy - cy;
                    const float dz = wz - cz;

                    // Vertical Gaussian envelope — density concentrated at mid-altitude
                    const float hNorm = dy / std::max(yHalf, 1.0e-6f);
                    const float vEnv = std::exp(-hNorm * hNorm * 2.0f);

                    // Radial falloff — cloud has finite horizontal extent
                    const float rXZ = std::sqrt(dx * dx + dz * dz) / xzRadius;
                    const float rEnv = std::max(0.0f, 1.0f - rXZ * rXZ);

                    // Spiral arm structure — the dominant visual feature.
                    // Two wide arms that wind outward, rotating slowly with time.
                    const float angle = std::atan2(dz, dx);
                    const float r = std::sqrt(dx * dx + dz * dz);
                    const float rNorm = r / std::max(xzRadius, 1.0e-6f);

                    // Logarithmic spiral: angle - k*ln(r) gives even winding
                    const float spiralPhase = 2.0f * angle
                        - 6.0f * rNorm           // tighter winding
                        + time * 0.5f;            // slow rotation
                    // Raw sine → sharpen with power function for crisp arms
                    const float spiralRaw = 0.5f + 0.5f * std::sin(spiralPhase);
                    const float spiralMask = spiralRaw * spiralRaw;  // sharpen: [0,1]→[0,1]

                    // Small-scale turbulent texture within the arms
                    const float freq = 1.2f;
                    const float n1 = std::sin(freq * wx + time * 0.8f) *
                                     std::cos(freq * 0.7f * wz + time * 0.6f);
                    const float n2 = std::sin(freq * 1.3f * wz - time * 0.5f) *
                                     std::cos(freq * 0.9f * wx + time * 0.4f);
                    const float turb = 0.5f + 0.3f * (n1 + n2);  // [~0.2, ~0.8]

                    // Spiral arms modulate the density multiplicatively,
                    // with turbulence providing texture inside the arms.
                    // A small base (0.08) keeps faint inter-arm haze.
                    const float density = (0.08f + 0.92f * spiralMask) * turb;

                    float val = vEnv * rEnv * density;
                    vol->data[vol->index(ix, iy, iz)] = std::clamp(val, 0.0f, 1.0f);
                }
            }
        }

        ++vol->version;
        return vol;
    }

    // ── Utility ──────────────────────────────────────────────────────────

    /// Compute min/max value range of a volume.
    inline std::pair<float, float> valueRange(const Volume3D& vol)
    {
        if (vol.data.empty()) return {0.0f, 0.0f};
        float mn = vol.data[0];
        float mx = vol.data[0];
        for (const float v : vol.data) {
            mn = std::min(mn, v);
            mx = std::max(mx, v);
        }
        return {mn, mx};
    }

} // namespace vis::volumeGenerators3d
