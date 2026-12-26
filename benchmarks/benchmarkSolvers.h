// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The simulations of the in-situ benchmark, the same for every way of coupling them.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "insituBenchmarkShared.h"
#include "latticeBoltzmann.h"

namespace bench
{
    class Solver
    {
    public:
        virtual ~Solver() = default;

        /// `value` is about 1; `side` is 0 or 1.
        virtual void steer(float value, int side) = 0;

        /// From now on a block in the middle holds this value after every step.
        void setMarker(const float value) { _marker = value; }

        void advance(const int sweeps)
        {
            compute(sweeps);
            const auto f = field();
            const int n = f->dims[0];
            if (_marker) {
                for (int k = n * 3 / 8; k < n * 5 / 8; ++k)
                    for (int j = n * 3 / 8; j < n * 5 / 8; ++j)
                        for (int i = n * 3 / 8; i < n * 5 / 8; ++i) f->at(i, j, k) = *_marker;
            }
            f->touch();
        }

        [[nodiscard]] virtual std::shared_ptr<Volume3D> field() const = 0;

        /// FNV-1a over the samples: equal runs end in equal fields.
        [[nodiscard]] std::string checksum() const
        {
            uint64_t h = 14695981039346656037ull;
            for (const float v : field()->data) {
                if (!std::isfinite(v)) throw std::runtime_error("the simulation blew up");
                uint32_t bits = 0;
                std::memcpy(&bits, &v, sizeof bits);
                h = (h ^ bits) * 1099511628211ull;
            }
            char text[17];
            std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(h));
            return text;
        }

    protected:
        virtual void compute(int sweeps) = 0;

    private:
        std::optional<float> _marker;
    };

    /// Explicit diffusion with a source in the middle, one thread: `sweeps` 7-point sweeps a step.
    class Diffusion final : public Solver
    {
    public:
        explicit Diffusion(const int n) : _n(n)
        {
            for (auto& field : _fields) {
                field = std::make_shared<Volume3D>();
                field->resize({n, n, n});
            }
            // Away from zero, so that no sample becomes a (slow) denormal.
            for (size_t i = 0; i < _fields[0]->data.size(); ++i) {
                _fields[0]->data[i] = _fields[1]->data[i] = 1.0f + 0.001f * static_cast<float>(i * 2654435761u % 1000);
            }
        }

        void steer(const float value, int) override { _source = value; }
        [[nodiscard]] std::shared_ptr<Volume3D> field() const override { return _fields[0]; }

    private:
        void compute(const int sweeps) override
        {
            for (int s = 0; s < sweeps; ++s) {
                sweep(_fields[0]->data.data(), _fields[1]->data.data());
                std::swap(_fields[0], _fields[1]);
                _fields[0]->at(_n / 2, _n / 2, _n / 2) += _source;
            }
        }

        void sweep(const float* __restrict in, float* __restrict out) const
        {
            const ptrdiff_t n = _n, slab = n * n;
            for (ptrdiff_t k = 1; k < n - 1; ++k) {
                for (ptrdiff_t j = 1; j < n - 1; ++j) {
                    const ptrdiff_t row = k * slab + j * n;
                    for (ptrdiff_t c = row + 1; c < row + n - 1; ++c) {
                        out[c] = in[c] + 0.1f * (in[c - 1] + in[c + 1] + in[c - n] + in[c + n] + in[c - slab] +
                                                 in[c + slab] - 6.0f * in[c]);
                    }
                }
            }
        }

        int _n;
        float _source = 1.0f;
        std::shared_ptr<Volume3D> _fields[2];
    };

    /// Flow past a sphere on all cores, at a Reynolds number of about 100: `sweeps` time steps a
    /// step, which publishes the speed over the first inflow's.
    class Flow final : public Solver
    {
    public:
        Flow(const int n, const int threads)
            : _n(n), _team(threads),
              _lattice({.nx = n, .ny = n, .nz = n,
                  .viscosity = std::max(kInflow * n / 5.0f / 100.0f, LatticeBoltzmann::kMinViscosity),
                  .ends = LatticeBoltzmann::Ends::Tunnel, .inflow = kInflow}, _team)
        {
            _speed->resize({n, n, n});
            place(1);
        }

        void steer(const float value, const int side) override
        {
            _lattice.setInflow(kInflow * value);
            place(side);
        }
        [[nodiscard]] std::shared_ptr<Volume3D> field() const override { return _speed; }

    private:
        static constexpr float kInflow = 0.05f;

        void place(const int side)
        {
            const float n = static_cast<float>(_n);
            _lattice.setSphere({0.3f * n, (side ? 0.55f : 0.45f) * n, 0.5f * n}, 0.1f * n);
        }
        void compute(const int sweeps) override
        {
            for (int s = 1; s < sweeps; ++s) _lattice.step();
            _lattice.step(_speed->data.data(), 1.0f / kInflow);
        }

        int _n;
        ThreadTeam _team;
        LatticeBoltzmann _lattice;
        std::shared_ptr<Volume3D> _speed = std::make_shared<Volume3D>();
    };

    inline std::unique_ptr<Solver> makeSolver(const Run& run)
    {
        if (run.solver == "flow") return std::make_unique<Flow>(run.n, run.threads);
        return std::make_unique<Diffusion>(run.n);
    }
}
