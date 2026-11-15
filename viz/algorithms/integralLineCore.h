// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// What integral-line tracing is in any dimension, written once: the explicit Runge-Kutta steps,
// the loop that traces one direction from a seed (and the reason it stops, a LineEnd), and the joining of
// a backward and a forward half into one line. The 2D and 3D tracers (integralLineTracer2d.h,
// integralLineTracer3d.h) and integrators (odeIntegrator2d.h, odeIntegrator3d.h) are thin
// wrappers over it, so a fix to the loop reaches both.
//
// Vectors are std::array<float, N> (Vec2f, Vec3f). A sampler is f(x, t) -> v; a steady field
// ignores t.
//
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "../types/lineEnd.h"

namespace vis::lines
{
    template <size_t N>
    using Vec = std::array<float, N>;

    /// x + h v
    template <size_t N>
    [[nodiscard]] inline Vec<N> axpy(const Vec<N>& x, const Vec<N>& v, const float h)
    {
        Vec<N> r;
        for (size_t i = 0; i < N; ++i) r[i] = x[i] + h * v[i];
        return r;
    }

    template <size_t N>
    [[nodiscard]] inline float length(const Vec<N>& v)
    {
        float s = 0.0f;
        for (size_t i = 0; i < N; ++i) s += v[i] * v[i];
        return std::sqrt(s);
    }

    template <size_t N>
    [[nodiscard]] inline float distance(const Vec<N>& a, const Vec<N>& b)
    {
        float s = 0.0f;
        for (size_t i = 0; i < N; ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
        return std::sqrt(s);
    }

    /// Explicit Euler: first order, one sample.
    template <size_t N, class F>
    [[nodiscard]] Vec<N> eulerStep(F&& f, const Vec<N>& x, const float t, const float h)
    {
        return axpy(x, f(x, t), h);
    }

    /// Midpoint (RK2): second order, two samples.
    template <size_t N, class F>
    [[nodiscard]] Vec<N> midpointStep(F&& f, const Vec<N>& x, const float t, const float h)
    {
        const Vec<N> k1 = f(x, t);
        return axpy(x, f(axpy(x, k1, 0.5f * h), t + 0.5f * h), h);
    }

    /// Classical fourth-order Runge-Kutta: four samples.
    template <size_t N, class F>
    [[nodiscard]] Vec<N> rk4Step(F&& f, const Vec<N>& x, const float t, const float h)
    {
        const float h2 = 0.5f * h;
        const Vec<N> k1 = f(x, t);
        const Vec<N> k2 = f(axpy(x, k1, h2), t + h2);
        const Vec<N> k3 = f(axpy(x, k2, h2), t + h2);
        const Vec<N> k4 = f(axpy(x, k3, h), t + h);
        Vec<N> r;
        for (size_t i = 0; i < N; ++i) r[i] = x[i] + (k1[i] + 2.0f * (k2[i] + k3[i]) + k4[i]) * h / 6.0f;
        return r;
    }

    /// What ends a line traced one way.
    struct LoopParams
    {
        int steps = 200;                    ///< At most this many steps.
        float stepSize = 0.01f;             ///< The step h (positive; the direction gives its sign).
        float minVelocity = 1.0e-8f;        ///< A sample slower than this ends the line.
        /// A step that advances less than this fraction of stepSize ends the line: RK4 slopes
        /// cancelling near a stagnation point, or steps below a float's resolution, which would
        /// otherwise pile up coincident vertices. 0 turns it off.
        float minProgressFraction = 1.0e-4f;
        /// A step landing back within a step's length of the seed, after the line has gone more
        /// than four steps away, closes it there (the seed is its last point).
        bool closeLoops = false;
    };

    /// One direction from a seed. `sample(x)` gives the velocity at x, `step(x, h)` the next
    /// point, `inside(x)` whether x is in the field's domain. Vertex has position, velocity,
    /// speed and time; time is the arc length (h a step). `end`, when given, says why the line
    /// ended (LineEnd::Closed: it closed on its seed).
    ///
    /// `stepScale(x)`, when given, scales the step taken from x: the size of the grid's cell
    /// there, for a step that is a fraction of a cell wherever cells are small or large. Where
    /// it gives nothing (0: no cell) the scale before is kept.
    template <class Vertex, size_t N, class Sample, class Step, class Inside, class StepScale = std::nullptr_t>
    [[nodiscard]] std::vector<Vertex> traceOneDirection(Sample&& sample, Step&& step, Inside&& inside,
        const Vec<N>& seed, const LoopParams& params, const float sign, LineEnd* end = nullptr, StepScale&& stepScale = nullptr)
    {
        LineEnd why = LineEnd::StepLimit;   // what it is when no step below says otherwise
        const auto ended = [&](const LineEnd reason) { if (end) *end = reason; };
        std::vector<Vertex> out;
        if (!inside(seed)) { ended(LineEnd::SeedOutside); return out; }

        Vec<N> pos = seed;
        float t = 0.0f;
        const Vec<N> v0 = sample(pos);
        const float speed0 = length(v0);
        if (speed0 < params.minVelocity) { ended(LineEnd::SlowSample); return out; }
        out.push_back(Vertex{.position = pos, .velocity = v0, .speed = speed0, .time = t});

        float stepLength = params.stepSize;
        float farthest = 0.0f;
        for (int i = 0; i < params.steps; ++i) {
            if constexpr (!std::is_null_pointer_v<std::remove_cvref_t<StepScale>>) {
                if (const float scale = stepScale(pos); scale > 0.0f) {
                    stepLength = params.stepSize * scale;
                }
            }
            const float h = sign * stepLength;
            const float minProgress = std::max(params.minProgressFraction, 0.0f) * stepLength;
            const Vec<N> next = step(pos, h);
            if (!inside(next)) { why = LineEnd::LeftDomain; break; }
            const float advanced = distance(next, pos);
            if (minProgress > 0.0f && advanced < minProgress) { why = LineEnd::Stalled; break; }
            if (params.closeLoops) {
                const float toSeed = distance(next, seed);
                farthest = std::max(farthest, toSeed);
                if (farthest > 4.0f * advanced && toSeed <= advanced) {
                    out.push_back(Vertex{.position = seed, .velocity = out.front().velocity, .speed = out.front().speed,
                        .time = t + toSeed});
                    why = LineEnd::Closed;
                    break;
                }
            }
            const Vec<N> v = sample(next);
            const float speed = length(v);
            if (speed < params.minVelocity) { why = LineEnd::SlowSample; break; }
            t += stepLength;   // arc length: unsigned, whichever way it runs
            out.push_back(Vertex{.position = next, .velocity = v, .speed = speed, .time = t});
            pos = next;
        }
        ended(why);
        return out;
    }

    /// A line from its two halves: the backward one reversed, then the forward one, the seed
    /// (their common first point) once. `seedVertex`, when given, is where the seed is in it.
    template <class Vertex>
    [[nodiscard]] std::vector<Vertex> joinHalves(std::vector<Vertex> backward, const std::vector<Vertex>& forward,
        size_t* seedVertex = nullptr)
    {
        if (seedVertex) *seedVertex = backward.empty() ? 0 : backward.size() - 1;
        std::reverse(backward.begin(), backward.end());
        if (!backward.empty() && !forward.empty()) backward.pop_back();
        backward.insert(backward.end(), forward.begin(), forward.end());
        return backward;
    }
}
