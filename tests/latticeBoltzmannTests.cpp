// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The in-situ benchmark's flow solver against flows whose solution is known.

#include <atomic>
#include <cmath>
#include <iostream>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include "benchmarks/latticeBoltzmann.h"
#include "support/check.h"

using namespace bench;
using namespace vis::test;

namespace
{
    constexpr double pi = std::numbers::pi;
    using Ends = LatticeBoltzmann::Ends;

    double mass(const LatticeBoltzmann& flow)
    {
        double sum = 0.0;
        const auto& c = flow.config();
        for (int z = 0; z < c.nz; ++z)
            for (int y = 0; y < c.ny; ++y)
                for (int x = 0; x < c.nx; ++x) sum += flow.macroscopic(x, y, z).first;
        return sum / (static_cast<double>(c.nx) * c.ny * c.nz);
    }

    void testTeam()
    {
        std::cout << "the thread team\n";
        ThreadTeam team(7);
        std::atomic<int> wrong{0};
        std::vector<int> hits(1000);
        for (int round = 0; round < 2000; ++round) {
            const int count = round % 1000;
            team.forEach(count, [&](const int i) { ++hits[i]; });
            for (int i = 0; i < 1000; ++i) wrong += hits[i] != (i < count ? 1 : 0);
            std::fill(hits.begin(), hits.end(), 0);
        }
        check(team.size() == 7 && wrong == 0, "every index once, in 2000 loops");
    }

    /// The error of a Taylor-Green vortex, turned to lie in the plane of axes a and b, after its
    /// energy has fallen to about a third: the largest, over the initial speed.
    double vortexError(ThreadTeam& team, const int n, const int a, const int b)
    {
        // Speed as 1 / n: the compressibility error then falls with the resolution too.
        const float u0 = 0.64f / n;
        const double viscosity = 0.02, k = 2.0 * pi / n;
        int size[3] = {4, 4, 4};
        size[a] = size[b] = n;
        LatticeBoltzmann flow({.nx = size[0], .ny = size[1], .nz = size[2], .viscosity = static_cast<float>(viscosity)}, team);
        const auto exact = [&](const int x, const int y, const int z, const double t) {
            const int at[3] = {x, y, z};
            const double decay = u0 * std::exp(-2.0 * viscosity * k * k * t);
            LatticeBoltzmann::Vec u{};
            u[a] = static_cast<float>(-decay * std::cos(k * at[a]) * std::sin(k * at[b]));
            u[b] = static_cast<float>(decay * std::sin(k * at[a]) * std::cos(k * at[b]));
            return u;
        };
        flow.setVelocity([&](const int x, const int y, const int z) { return exact(x, y, z, 0.0); });
        const int steps = static_cast<int>(0.5 / (2.0 * viscosity * k * k));
        for (int i = 0; i < steps; ++i) flow.step();
        double worst = 0.0;
        for (int z = 0; z < size[2]; ++z)
            for (int y = 0; y < size[1]; ++y)
                for (int x = 0; x < size[0]; ++x) {
                    const auto u = flow.macroscopic(x, y, z).second, e = exact(x, y, z, steps);
                    for (int i = 0; i < 3; ++i) worst = std::max(worst, std::abs(double(u[i]) - e[i]) / u0);
                }
        check(std::abs(mass(flow) - 1.0) < 1e-5, "mass is kept over " + std::to_string(steps) + " steps");
        return worst;
    }

    void testVortex(ThreadTeam& team)
    {
        std::cout << "a decaying Taylor-Green vortex\n";
        const double coarse = vortexError(team, 16, 0, 1), fine = vortexError(team, 32, 0, 1);
        check(fine < 0.01, "32 cells: within 1 % of the exact flow (" + std::to_string(fine) + ")");
        check(coarse / fine > 3.0, "second order: twice the cells, about a quarter of the error (" + std::to_string(coarse / fine) + "x)");
        const double xz = vortexError(team, 32, 0, 2), yz = vortexError(team, 32, 1, 2);
        check(std::abs(xz - fine) < 1e-3 && std::abs(yz - fine) < 1e-3, "the same in the xz and yz planes");
    }

    void testWalls(ThreadTeam& team)
    {
        std::cout << "a shear flow between two walls\n";
        for (const float viscosity : {0.01f, 0.1f}) {
            // Solid at y = 0 and h + 1: the walls lie half a cell inside, h apart.
            constexpr int h = 16;
            constexpr float u0 = 0.02f;
            LatticeBoltzmann flow({.nx = 4, .ny = h + 2, .nz = 4, .viscosity = viscosity}, team);
            flow.setSolid([](int, const int y, int) { return y == 0 || y == h + 1; });
            const auto shape = [](const int y) { return std::sin(pi * (y - 0.5) / h); };
            flow.setVelocity([&](int, const int y, int) { return LatticeBoltzmann::Vec{static_cast<float>(u0 * shape(y)), 0.0f, 0.0f}; });
            const double rate = viscosity * pi * pi / (h * h);
            const int steps = static_cast<int>(1.0 / rate);
            for (int i = 0; i < steps; ++i) flow.step();
            double worst = 0.0;
            for (int y = 1; y <= h; ++y) {
                worst = std::max(worst, std::abs(flow.macroscopic(1, y, 1).second[0] / u0 - shape(y) * std::exp(-rate * steps)));
            }
            check(worst < 0.005, "viscosity " + std::to_string(viscosity) + ": decays as it must (" + std::to_string(worst) + ")");
        }
    }

    /// Slow flow through a cubic array of spheres, L cells apart: its drag over Stokes' for one
    /// sphere, over the value of Zick and Homsy (1982) for that share of solid, less 1.
    double arrayError(ThreadTeam& team, const int L, const double share, const double known)
    {
        constexpr double viscosity = 0.1;
        const double diameter = L * std::cbrt(6.0 * share / pi), cells = static_cast<double>(L) * L * L;
        const double speed = 0.2 * viscosity / diameter;   // Reynolds number 0.2
        const double push = known * 3.0 * pi * viscosity * diameter * speed / cells;
        LatticeBoltzmann flow({.nx = L, .ny = L, .nz = L, .viscosity = static_cast<float>(viscosity),
            .push = static_cast<float>(push)}, team);
        const float middle = (L - 1) / 2.0f;
        flow.setSphere({middle, middle, middle}, static_cast<float>(diameter / 2));
        for (int i = 0; i < static_cast<int>(0.6 * L * L / viscosity); ++i) flow.step();
        double flux = 0.0;
        int fluid = 0;
        for (int z = 0; z < L; ++z)
            for (int y = 0; y < L; ++y)
                for (int x = 0; x < L; ++x) {
                    const double r = std::hypot(x - middle, y - middle, z - middle);
                    fluid += r >= diameter / 2;
                    flux += flow.macroscopic(x, y, z).second[0];
                }
        const auto force = flow.force();
        check(std::abs(force[0] / (push * fluid) - 1.0) < 0.003, "the sphere takes up what drives the flow");
        check(std::abs(force[1]) + std::abs(force[2]) < 0.001 * force[0], "and no force sideways");
        const double mean = flux / cells + push / 2.0 * fluid / cells;   // half a step's push is still to come
        return push * cells / (3.0 * pi * viscosity * diameter * mean) / known - 1.0;
    }

    void testSpheres(ThreadTeam& team)
    {
        std::cout << "the drag of an array of spheres\n";
        for (const auto& [share, known] : {std::pair{0.064, 2.810}, {0.125, 4.292}, {0.216, 7.442}}) {
            const double coarse = arrayError(team, 16, share, known), fine = arrayError(team, 32, share, known);
            check(std::abs(fine) < 0.06, "solid share " + std::to_string(share) + ": within 6 % (" + std::to_string(100 * fine) + " %)");
            check(std::abs(fine) < std::abs(coarse), "closer than with half the cells (" + std::to_string(100 * coarse) + " %)");
        }
    }

    void testStability(ThreadTeam& team)
    {
        std::cout << "a long run at the lowest viscosity\n";
        constexpr int n = 32;
        LatticeBoltzmann flow({.nx = n, .ny = n, .nz = n, .viscosity = LatticeBoltzmann::kMinViscosity,
            .ends = Ends::Tunnel, .inflow = 0.05f}, team);
        std::vector<float> speed(n * n * n);
        flow.setSphere({10.0f, 16.0f, 16.0f}, 4.0f);
        bool bounded = true;
        for (int i = 0; i < 6000; ++i) {
            if (i == 300) {
                flow.setSphere({14.0f, 13.0f, 17.0f}, 4.0f);
                flow.setInflow(0.08f);
            }
            flow.step(speed.data());
            if (i % 100 == 99) for (const float v : speed) bounded = bounded && v < 0.2f;   // false for NaN too
        }
        check(bounded, "bounded for 6000 steps, the sphere moved and the inflow raised");
    }

    void testSteering(ThreadTeam& team)
    {
        std::cout << "changes while it runs\n";
        const auto run = [](ThreadTeam& with) {
            constexpr int n = 32;
            LatticeBoltzmann flow({.nx = n, .ny = n, .nz = n, .viscosity = 0.005f, .ends = Ends::Tunnel, .inflow = 0.05f}, with);
            std::vector<float> speed(n * n * n);
            flow.setSphere({10.0f, 16.0f, 16.0f}, 4.0f);
            for (int i = 0; i < 300; ++i) flow.step();
            flow.setSphere({14.0f, 13.0f, 17.0f}, 4.0f);
            flow.setInflow(0.08f);
            for (int i = 0; i < 300; ++i) flow.step(speed.data(), 1.0f / 0.08f);
            return speed;
        };
        const auto speed = run(team);
        const auto at = [&](const int x, const int y, const int z) { return speed[(z * 32 + y) * 32 + x]; };
        check(at(14, 13, 17) == 0.0f && at(8, 18, 14) > 0.3f, "the obstacle is where it was moved, and the flow where it was");
        check(std::abs(at(0, 5, 5) - 1.0f) < 0.1f, "the inflow has the new speed");
        bool finite = true;
        for (const float v : speed) finite = finite && std::isfinite(v) && v < 3.0f;
        check(finite, "and the flow stays bounded");
        ThreadTeam one(1);
        check(run(one) == speed, "one thread computes the same bits as " + std::to_string(team.size()));
    }
}

int main()
{
    ThreadTeam team;
    testTeam();
    testVortex(team);
    testWalls(team);
    testSpheres(team);
    testStability(team);
    testSteering(team);
    return finish("lattice Boltzmann");
}
