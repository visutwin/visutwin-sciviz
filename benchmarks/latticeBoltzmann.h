// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A multithreaded 3D flow solver for the in-situ benchmark: lattice Boltzmann, D3Q19, two
// relaxation times (Ginzburg et al., 2008), single precision. tests/latticeBoltzmannTests.cpp
// checks it against exact solutions and the published drag of a sphere array.
//
// Lattice units: cell size, time step and density are 1, the speed of sound is 1 / sqrt(3), so
// speeds stay well below that.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "threadTeam.h"

namespace bench
{
    class LatticeBoltzmann
    {
    public:
        static constexpr int Q = 19;
        using Vec = std::array<float, 3>;

        enum class Ends { Periodic, Tunnel };   ///< Tunnel: inflow at x = 0, outflow at the other end.

        struct Config
        {
            int nx = 64, ny = 64, nz = 64;   ///< y and z are periodic.
            float viscosity = 0.01f;
            Ends ends = Ends::Periodic;
            float inflow = 0.05f;
            float push = 0.0f;   ///< A force along x on every fluid cell.
        };

        /// Below this the flow around an obstacle blows up at the speeds used here.
        static constexpr float kMinViscosity = 0.002f;

        /// Bytes per cell: two copies of the distributions, and the solid mask.
        static constexpr uint64_t kBytesPerCell = 2 * Q * sizeof(float) + 1;

        LatticeBoltzmann(const Config& config, ThreadTeam& team)
            : _c(config), _team(team), _cells(static_cast<size_t>(config.nx) * config.ny * config.nz)
        {
            if (config.nx < 4 || config.ny < 1 || config.nz < 1 || !(config.viscosity >= kMinViscosity)) throw std::invalid_argument("lattice");
            for (auto& f : _f) f.resize(Q * _cells);
            _solid.assign(_cells, 0);
            _nearSolid.assign(static_cast<size_t>(config.ny) * config.nz, 0);
            // "Magic" 3/16 puts a wall exactly half way between cells. At low viscosity it would leave
            // the odd part almost undamped, and the flow unstable: hence the limit, which
            // adds a few per cent to the drag there.
            const float even = 3.0f * config.viscosity;
            _omegaEven = 1.0f / (even + 0.5f);
            _omegaOdd = 1.0f / std::min(3.0f / 16.0f / even + 0.5f, 1.0f);
            const Vec u = config.ends == Ends::Tunnel ? Vec{config.inflow, 0.0f, 0.0f} : Vec{};
            setVelocity([u](int, int, int) { return u; });
        }

        [[nodiscard]] const Config& config() const { return _c; }
        [[nodiscard]] float inflow() const { return _c.inflow; }
        void setInflow(const float speed) { _c.inflow = speed; }

        /// Starts over from velocity(x, y, z) at density 1.
        template <class Velocity>
        void setVelocity(Velocity&& velocity)
        {
            _team.forEach(_c.nz, [&](const int z) {
                for (int y = 0; y < _c.ny; ++y)
                    for (int x = 0; x < _c.nx; ++x) {
                        const size_t c = cell(x, y, z);
                        put(c, _solid[c] ? Vec{} : velocity(x, y, z));
                    }
            });
        }

        /// Makes the cells where solid(x, y, z) holds a wall at rest. Cells it uncovers start at rest.
        template <class Solid>
        void setSolid(Solid&& solid)
        {
            _team.forEach(_c.nz, [&](const int z) {
                for (int y = 0; y < _c.ny; ++y)
                    for (int x = 0; x < _c.nx; ++x) {
                        const size_t c = cell(x, y, z);
                        const uint8_t now = solid(x, y, z) ? 1 : 0;
                        if (now != _solid[c]) put(c, Vec{});
                        _solid[c] = now;
                    }
            });
            _team.forEach(_c.nz, [&](const int z) {
                for (int y = 0; y < _c.ny; ++y) {
                    uint8_t near = 0;
                    for (int dz = -1; dz <= 1; ++dz)
                        for (int dy = -1; dy <= 1; ++dy) {
                            const uint8_t* row = &_solid[cell(0, wrap(y + dy, _c.ny), wrap(z + dz, _c.nz))];
                            near |= std::memchr(row, 1, static_cast<size_t>(_c.nx)) != nullptr;
                        }
                    _nearSolid[static_cast<size_t>(z) * _c.ny + y] = near;
                }
            });
        }

        void setSphere(const Vec& centre, const float radius)
        {
            setSolid([&](const int x, const int y, const int z) {
                const float dx = x - centre[0], dy = y - centre[1], dz = z - centre[2];
                return dx * dx + dy * dy + dz * dz < radius * radius;
            });
        }

        /// One time step. With `speed` (one float per cell), also writes |u| * scale there, 0 in solids.
        void step(float* speed = nullptr, const float scale = 1.0f)
        {
            _team.forEach(_c.nz, [&](const int z) {
                thread_local std::vector<float> scratch;
                scratch.resize(static_cast<size_t>(Q + 4) * _c.nx);
                for (int y = 0; y < _c.ny; ++y) stepRow(y, z, scratch.data(), speed, scale);
            });
            _now ^= 1;
        }

        /// Density and velocity, between steps.
        [[nodiscard]] std::pair<double, Vec> macroscopic(const int x, const int y, const int z) const
        {
            double rho = 1.0, m[3] = {};
            for (int q = 0; q < Q; ++q) {
                const double f = _f[_now][q * _cells + cell(x, y, z)];
                rho += f;
                for (int a = 0; a < 3; ++a) m[a] += f * kC[q][a];
            }
            return {rho, {static_cast<float>(m[0] / rho), static_cast<float>(m[1] / rho), static_cast<float>(m[2] / rho)}};
        }

        /// What the flow's momentum loses to the solids per step (momentum exchange).
        [[nodiscard]] std::array<double, 3> force() const
        {
            std::array<double, 3> total{};
            for (int z = 0; z < _c.nz; ++z)
                for (int y = 0; y < _c.ny; ++y) {
                    if (!_nearSolid[static_cast<size_t>(z) * _c.ny + y]) continue;
                    for (int x = 0; x < _c.nx; ++x) {
                        const size_t c = cell(x, y, z);
                        if (_solid[c]) continue;
                        for (int q = 1; q < Q; ++q) {
                            if (!_solid[cell(wrap(x + kC[q][0], _c.nx), wrap(y + kC[q][1], _c.ny), wrap(z + kC[q][2], _c.nz))]) continue;
                            const double f = 2.0 * (static_cast<double>(_f[_now][q * _cells + c]) + kW[q]);
                            for (int a = 0; a < 3; ++a) total[a] += f * kC[q][a];
                        }
                    }
                }
            return total;
        }

    private:
        // Opposite directions are neighbours: 1 and 2, 3 and 4, ...
        static constexpr int kC[Q][3] = {{0, 0, 0},
            {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1},
            {1, 1, 0}, {-1, -1, 0}, {1, -1, 0}, {-1, 1, 0}, {1, 0, 1}, {-1, 0, -1},
            {1, 0, -1}, {-1, 0, 1}, {0, 1, 1}, {0, -1, -1}, {0, 1, -1}, {0, -1, 1}};
        static constexpr float kW[Q] = {1.0f / 3,
            1.0f / 18, 1.0f / 18, 1.0f / 18, 1.0f / 18, 1.0f / 18, 1.0f / 18,
            1.0f / 36, 1.0f / 36, 1.0f / 36, 1.0f / 36, 1.0f / 36, 1.0f / 36,
            1.0f / 36, 1.0f / 36, 1.0f / 36, 1.0f / 36, 1.0f / 36, 1.0f / 36};
        static constexpr int opposite(const int q) { return q == 0 ? 0 : ((q - 1) ^ 1) + 1; }
        static int wrap(const int i, const int n) { return i < 0 ? i + n : i >= n ? i - n : i; }
        [[nodiscard]] size_t cell(const int x, const int y, const int z) const
        {
            return (static_cast<size_t>(z) * _c.ny + y) * _c.nx + x;
        }

        /// Equilibrium less its weight: what is stored, as single precision loses digits otherwise.
        static float equilibrium(const int q, const float density, const Vec& u)
        {
            const float cu = kC[q][0] * u[0] + kC[q][1] * u[1] + kC[q][2] * u[2];
            const float uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
            return kW[q] * (density - 1.0f + density * (3.0f * cu + 4.5f * cu * cu - 1.5f * uu));
        }
        void put(const size_t c, const Vec& u)
        {
            for (int q = 0; q < Q; ++q) _f[_now][q * _cells + c] = equilibrium(q, 1.0f, u);
        }

        void stepRow(const int y, const int z, float* scratch, float* speed, const float scale)
        {
            const size_t n = static_cast<size_t>(_c.nx), row = cell(0, y, z);
            const float* from = _f[_now].data();
            float* to = _f[_now ^ 1].data();
            const auto in = [&](const int q) { return scratch + static_cast<size_t>(q) * n; };
            const bool walls = _nearSolid[static_cast<size_t>(z) * _c.ny + y] != 0;

            // Streaming: each distribution comes from the cell it was heading away from, or back
            // from the wall in between.
            for (int q = 0; q < Q; ++q) {
                const size_t source = cell(0, wrap(y - kC[q][1], _c.ny), wrap(z - kC[q][2], _c.nz));
                const float* f = from + q * _cells + source;
                float* g = in(q);
                const int cx = kC[q][0];
                if (cx == 0) std::memcpy(g, f, n * sizeof(float));
                else if (cx > 0) { std::memcpy(g + 1, f, (n - 1) * sizeof(float)); g[0] = f[n - 1]; }
                else { std::memcpy(g, f + 1, (n - 1) * sizeof(float)); g[n - 1] = f[0]; }
                if (!walls) continue;
                const float* back = from + opposite(q) * _cells + row;
                for (int x = 0; x < _c.nx; ++x) {
                    if (_solid[source + static_cast<size_t>(wrap(x - cx, _c.nx))]) g[x] = back[x];
                }
            }

            float* __restrict drho = in(Q);   // density - 1
            float* __restrict mx = drho + n;
            float* __restrict my = mx + n;
            float* __restrict mz = my + n;
            std::memset(drho, 0, 4 * n * sizeof(float));
            for (int q = 0; q < Q; ++q) {
                const float* __restrict g = in(q);
                const float cx = static_cast<float>(kC[q][0]), cy = static_cast<float>(kC[q][1]), cz = static_cast<float>(kC[q][2]);
                for (size_t i = 0; i < n; ++i) {
                    drho[i] += g[i];
                    mx[i] += cx * g[i];
                    my[i] += cy * g[i];
                    mz[i] += cz * g[i];
                }
            }

            {
                const float* __restrict g = in(0);
                float* __restrict out = to + row;
                for (size_t i = 0; i < n; ++i) {
                    const float mm = (mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i]) / (1.0f + drho[i]);
                    out[i] = g[i] - _omegaEven * (g[i] - kW[0] * (drho[i] - 1.5f * mm));
                }
            }
            for (int q = 1; q < Q; q += 2) {
                const float* __restrict a = in(q);
                const float* __restrict b = in(q + 1);
                float* __restrict outA = to + q * _cells + row;
                float* __restrict outB = to + (q + 1) * _cells + row;
                const float w = kW[q], omegaEven = _omegaEven, omegaOdd = _omegaOdd;
                const float push = 3.0f * w * static_cast<float>(kC[q][0]) * _c.push;
                const float cx = static_cast<float>(kC[q][0]), cy = static_cast<float>(kC[q][1]), cz = static_cast<float>(kC[q][2]);
                for (size_t i = 0; i < n; ++i) {
                    const float inverse = 1.0f / (1.0f + drho[i]);
                    const float cm = cx * mx[i] + cy * my[i] + cz * mz[i];
                    const float mm = mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i];
                    const float even = omegaEven * (0.5f * (a[i] + b[i]) - w * (drho[i] + (4.5f * cm * cm - 1.5f * mm) * inverse));
                    const float odd = omegaOdd * (0.5f * (a[i] - b[i]) - 3.0f * w * cm);
                    outA[i] = a[i] - even - odd + push;
                    outB[i] = b[i] - even + odd - push;
                }
            }
            if (speed) {
                float* __restrict out = speed + row;
                for (size_t i = 0; i < n; ++i) {
                    out[i] = scale * std::sqrt(mx[i] * mx[i] + my[i] * my[i] + mz[i] * mz[i]) / (1.0f + drho[i]);
                }
            }
            if (_c.ends == Ends::Tunnel) {
                const size_t last = n - 2;
                const float inverse = 1.0f / (1.0f + drho[last]);
                const Vec left{_c.inflow, 0.0f, 0.0f}, right{mx[last] * inverse, my[last] * inverse, mz[last] * inverse};
                for (int q = 0; q < Q; ++q) {
                    to[q * _cells + row] = equilibrium(q, 1.0f, left);
                    to[q * _cells + row + n - 1] = equilibrium(q, 1.0f, right);
                }
            }
            if (walls) {
                for (size_t i = 0; i < n; ++i) {
                    if (!_solid[row + i]) continue;
                    for (int q = 0; q < Q; ++q) to[q * _cells + row + i] = 0.0f;
                    if (speed) speed[row + i] = 0.0f;
                }
            }
        }

        Config _c;
        ThreadTeam& _team;
        size_t _cells;
        float _omegaEven = 1.0f, _omegaOdd = 1.0f;
        std::vector<float> _f[2];   // by direction, then cell
        int _now = 0;
        std::vector<uint8_t> _solid;
        std::vector<uint8_t> _nearSolid;   // per row: whether it or a neighbour has a solid cell
    };
}
