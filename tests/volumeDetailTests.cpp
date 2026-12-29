// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 28.12.2026
//
// Volumes read in parts (volumeOverview.h, brickSelection.h), against the same volume in memory.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>

#include "support/check.h"
#include "viz/algorithms/brickSelection.h"
#include "viz/algorithms/columnVolume.h"
#include "viz/algorithms/detailProbe.h"
#include "viz/algorithms/detailSlice.h"
#include "viz/algorithms/detailSurface.h"
#include "viz/algorithms/flyingEdges3d.h"
#include "viz/algorithms/volumeOverview.h"
#include "viz/temporal/frameBlend.h"

using namespace vis;
using namespace vis::test;

namespace
{
    struct InMemory final : VolumeDetail
    {
        explicit InMemory(Volume3D v) : volume(std::move(v))
        {
            dims = volume.dims;
            domain = volume.domain;
        }

        [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
        {
            ++reads;
            samples += out.size();
            size_t o = 0;
            for (int z = 0; z < count[2]; ++z) for (int y = 0; y < count[1]; ++y) for (int x = 0; x < count[0]; ++x) {
                const size_t i = volume.index(first[0] + x, first[1] + y, first[2] + z);
                out[o++] = volume.isMissing(i) ? NAN : volume.data[i];
            }
            return !broken;
        }

        Volume3D volume;
        mutable std::atomic<int> reads{0};
        mutable std::atomic<size_t> samples{0};
        bool broken = false;
    };

    /// Columns over a turned grid, on ground that rises to a third of the height; some have no place.
    struct Hills final : ColumnSource
    {
        explicit Hills(const bool falling) : down(falling)
        {
            dims = {70, 55, 23};
            for (int j = 0; j < dims[1]; ++j) for (int i = 0; i < dims[0]; ++i) {
                const bool gone = i > 50 && j < 12;
                x.push_back(gone ? NAN : xOf(i, j));
                y.push_back(yOf(i, j));
            }
        }

        [[nodiscard]] static double xOf(const int i, const int j) { return 1000.0 + 0.9 * i - 0.4 * j; }
        [[nodiscard]] static double yOf(const int i, const int j) { return 0.4 * i + 0.9 * j + 0.003 * i * j; }

        [[nodiscard]] double height(const int i, const int j, const int k) const
        {
            const double ground = 30.0 * std::exp(-0.004 * ((i - 30) * (i - 30) + (j - 25) * (j - 25)));
            const double t = double(down ? dims[2] - 1 - k : k) / (dims[2] - 1);
            return (ground + (100.0 - ground) * t * t) * (1.0 + lift);
        }
        [[nodiscard]] static float value(const int i, const int j, const int k)
        {
            return i % 17 == 3 && k > 8 && j > 30 ? NAN : float(std::sin(0.3 * i) + 0.1 * j + 0.2 * k);
        }

        template <class T, class Of>
        void each(const Vec3i& first, const Vec3i& count, const std::span<T> out, const Of& of) const
        {
            size_t n = 0;
            for (int k = 0; k < count[2]; ++k) for (int j = 0; j < count[1]; ++j) for (int i = 0; i < count[0]; ++i) {
                out[n++] = T(of(first[0] + i, first[1] + j, first[2] + k));
            }
        }
        [[nodiscard]] bool heights(const Vec3i& first, const Vec3i& count, const std::span<double> out) const override
        {
            each(first, count, out, [&](const int i, const int j, const int k) { return bent && k == 7 ? 500.0 : height(i, j, k); });
            placed += out.size();
            return true;
        }
        [[nodiscard]] bool values(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
        {
            each(first, count, out, [&](const int i, const int j, const int k) {
                return linear ? float(xOf(i, j) + 2.0 * yOf(i, j) + 3.0 * height(i, j, k)) : value(i, j, k);
            });
            read += out.size();
            return !broken;
        }

        [[nodiscard]] CurvilinearScalarField3D grid(const Vec3d& origin) const
        {
            CurvilinearScalarField3D g;
            g.dims = dims;
            g.domain.origin = origin;
            const Hills own(down);
            for (int k = 0; k < dims[2]; ++k) for (int j = 0; j < dims[1]; ++j) for (int i = 0; i < dims[0]; ++i) {
                const size_t c = size_t(j) * size_t(dims[0]) + size_t(i);
                g.positions.push_back({float(own.x[c] - origin[0]), float(own.y[c] - origin[1]), float(height(i, j, k) - origin[2])});
                g.values.push_back(value(i, j, k));
            }
            g.updateDomain();
            return g;
        }

        bool down, bent = false, broken = false, linear = false;
        double lift = 0.0;
        mutable std::atomic<size_t> read{0}, placed{0};
    };

    Volume3D noise(const Vec3i dims, const bool gaps)
    {
        Volume3D v;
        v.domain = {{0, 0, 0}, {float(dims[0] - 1), float(dims[1] - 1), float(dims[2] - 1)}};
        v.resize(dims);
        std::mt19937 rng(3);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);
        for (size_t i = 0; i < v.data.size(); ++i) v.data[i] = unit(rng) + 0.01f * float(i % size_t(dims[0]));
        if (gaps) {
            v.missing.assign(v.data.size(), 0);
            for (size_t i = 0; i < v.data.size(); ++i) v.missing[i] = i % size_t(dims[0]) > size_t(dims[0]) * 2 / 3 || unit(rng) < 0.3f ? 1 : 0;
        }
        return v;
    }

    bool sameValues(const Volume3D& a, const Volume3D& b, const float tolerance)
    {
        if (a.dims != b.dims) return false;
        for (size_t i = 0; i < a.data.size(); ++i) {
            if (a.isMissing(i) != b.isMissing(i) || (!a.isMissing(i) && std::abs(a.data[i] - b.data[i]) > tolerance)) return false;
        }
        return true;
    }

    /// Points and lines read by themselves, against the volume in memory.
    void probesOfDetail()
    {
        Volume3D v;
        v.resize({181, 97, 64});
        v.domain = {{-3.0f, 10.0f, 0.0f}, {5.0f, 11.0f, 400.0f}};
        for (size_t i = 0; i < v.data.size(); ++i) v.data[i] = std::sin(0.7f * float(i % 181)) + float(i % 97) * 0.01f;
        v.missing.assign(v.data.size(), 0);
        for (size_t i = 0; i < v.data.size(); i += 23) v.missing[i] = 1;
        const InMemory detail(v);
        const auto alike = [&](const Vec3f& from, const Vec3f& to, const int count) {
            const ProbeProfile here = probeDetail(detail, v.domain, from, to, count), want = probeLine(v, from, to, count);
            bool same = here.samples.size() == want.samples.size() && here.validCount == want.validCount && near(here.min, want.min, 1.0e-3f) &&
                near(here.max, want.max, 1.0e-3f) && near(here.mean, want.mean, 1.0e-3f) && here.length == want.length;
            for (size_t i = 0; same && i < here.samples.size(); ++i) {
                const ProbeSample &a = here.samples[i], &b = want.samples[i];
                same = a.valid == b.valid && near(a.value, b.value, 2.0e-3f) && a.position == b.position && a.distance == b.distance;
            }
            return same;
        };
        check(alike({-2.9f, 10.013f, 3.0f}, {4.87f, 10.97f, 391.0f}, 500), "a line through it: the volume's values, missing ones left out");
        check(alike({-3.0f, 10.0f, 0.0f}, {5.0f, 11.0f, 400.0f}, 64), "from corner to corner");
        check(alike({-9.0f, 10.5f, 100.0f}, {9.0f, 10.5f, 100.0f}, 90), "from outside it to outside");
        check(alike({-9.0f, 10.5f, 100.0f}, {-8.0f, 10.5f, 100.0f}, 4), "wholly outside");
        bool points = true;
        for (int i = 0; i < 200; ++i) {
            const Vec3f at{-3.0f + 0.0391f * float(i), 10.0f + 0.005f * float(i), 2.0f * float(i)};
            const ProbeProfile one = probeDetail(detail, v.domain, at, at, 1);
            const ProbeSample want = probeAt(v, at);
            points = points && one.samples.size() == 1 && one.samples[0].valid == want.valid && near(one.samples[0].value, want.value, 2.0e-3f) &&
                one.validCount == (want.valid ? 1u : 0u) && one.mean == one.samples[0].value;
        }
        check(points, "single points");

        // Far less than the box about a slanting line.
        struct Counted final : VolumeDetail
        {
            Counted() { dims = {2000, 2000, 2000}; }
            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
            {
                samples += out.size();
                size_t o = 0;
                for (int z = 0; z < count[2]; ++z) for (int y = 0; y < count[1]; ++y) for (int x = 0; x < count[0]; ++x) {
                    out[o++] = float(first[0] + x + first[1] + y + first[2] + z);
                }
                return true;
            }
            mutable std::atomic<size_t> samples{0};
        } large;
        const ProbeProfile slanting = probeDetail(large, {{0, 0, 0}, {1, 1, 1}}, {0, 0, 0}, {1, 1, 1}, 1000);
        check(slanting.validCount == 1000 && near(slanting.max, 5997.0f, 0.1f) && near(slanting.mean, 2998.5f, 0.5f) && large.samples < 10'000'000,
            "a slanting line reads little of 8 billion samples");

        InMemory broken(v);
        broken.broken = true;
        const std::atomic<bool> stop{true};
        check(probeDetail(broken, v.domain, {0, 10.5f, 9}, {0, 10.5f, 9}, 1).samples.empty() &&
                  probeDetail(detail, v.domain, {0, 10.5f, 9}, {0, 10.5f, 9}, 1, &stop).samples.empty(),
            "none when it cannot be read, or is given up");
    }

    /// Surfaces read by themselves, against the volume in memory.
    void surfacesOfDetail()
    {
        const auto wavesOf = [](const Domain3D& domain, const float shift, const bool gaps) {
            Volume3D v;
            v.resize({181, 97, 70});
            v.domain = domain;
            for (int z = 0; z < 70; ++z) for (int y = 0; y < 97; ++y) for (int x = 0; x < 181; ++x) {
                v.at(x, y, z) = std::sin(0.13f * float(x) + shift) + std::cos(0.11f * float(y)) * std::sin(0.17f * float(z));
            }
            if (gaps) {
                v.missing.assign(v.data.size(), 0);
                for (size_t i = 0; i < v.data.size(); i += 1201) v.missing[i] = 1;
            }
            return v;
        };
        const auto surfaceOf = [](const VolumeDetail& d, const float iso, const size_t most = 8'000'000) {
            DetailSurfaceParams p;
            p.isovalue = iso;
            p.box = p.keep = d.domain;
            p.maxTriangles = most;
            return extractDetail(d, p);
        };
        // The same vertices and as many triangles, whatever their order.
        const auto alike = [](const IsosurfaceMesh& a, const IsosurfaceMesh& b) {
            if (a.vertexCount() != b.vertexCount() || a.triangleCount() != b.triangleCount() || a.empty()) return false;
            const auto sorted = [](const IsosurfaceMesh& m) {
                std::vector<IsosurfaceVertex> v = m.vertices;
                std::sort(v.begin(), v.end(), [](const auto& p, const auto& q) { return p.position < q.position; });
                return v;
            };
            const auto p = sorted(a), q = sorted(b);
            for (size_t i = 0; i < p.size(); ++i) {
                float turn = 0.0f;
                for (size_t k = 0; k < 3; ++k) {
                    if (std::abs(p[i].position[k] - q[i].position[k]) > 1.0e-4f) return false;
                    turn += p[i].normal[k] * q[i].normal[k];
                }
                if (turn < 0.999f) return false;
            }
            return true;
        };
        const auto areaVector = [](const IsosurfaceMesh& m) {
            double area = 0.0, facing = 0.0;
            for (size_t t = 0; t < m.indices.size(); t += 3) {
                const auto &a = m.vertices[m.indices[t]], &b = m.vertices[m.indices[t + 1]], &c = m.vertices[m.indices[t + 2]];
                Vec3f u{}, w{};
                for (size_t k = 0; k < 3; ++k) {
                    u[k] = b.position[k] - a.position[k];
                    w[k] = c.position[k] - a.position[k];
                }
                const Vec3f n{u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]};
                area += 0.5 * std::sqrt(double(n[0]) * n[0] + double(n[1]) * n[1] + double(n[2]) * n[2]);
                facing += 0.5 * (double(n[0]) * a.normal[0] + double(n[1]) * a.normal[1] + double(n[2]) * a.normal[2]);
            }
            return std::pair{area, facing};
        };
        const auto detailOf = [](const Volume3D& v) {
            auto d = std::make_shared<InMemory>(v);
            check(makeOverview(d, v.data.size() / 60) != nullptr, "  an overview");
            return d;
        };
        const Domain3D box{{0, 0, 0}, {180, 96, 69}};
        for (const bool gaps : {false, true}) {
            const Volume3D v = wavesOf(box, 0.0f, gaps);
            const auto d = detailOf(v);
            MarchingCubesParams p;
            p.isovalue = 0.3f;
            const IsosurfaceMesh want = FlyingEdges::extract(v, p);
            const DetailSurface here = surfaceOf(*d, 0.3f);
            check(here.status == DetailSurface::Status::Done && here.level == 0 && alike(here.mesh, want),
                gaps ? "with samples missing too" : "the surface of the whole, each vertex once");
            const auto [area, facing] = areaVector(here.mesh);
            const auto [wantArea, wantFacing] = areaVector(want);
            check(std::abs(area - wantArea) < 1.0e-3 * wantArea && facing > 0.97 * area && std::abs(facing - wantFacing) < 1.0e-3 * wantArea,
                "  as large, and facing as its normals do");
            p.flipNormals = true;
            DetailSurfaceParams q;
            q.isovalue = 0.3f;
            q.flipNormals = true;
            q.box = q.keep = v.domain;
            const DetailSurface flipped = extractDetail(*d, q);
            check(alike(flipped.mesh, FlyingEdges::extract(v, p)) && areaVector(flipped.mesh).second > 0.97 * area, "  and flipped");
        }

        // Between two of them.
        {
            const Volume3D a = wavesOf(box, 0.0f, true), b = wavesOf(box, 0.9f, false);
            const auto from = detailOf(a), to = detailOf(b);
            DetailSurfaceParams q;
            q.isovalue = 0.3f;
            q.box = q.keep = box;
            q.next = to.get();
            q.alpha = 0.4f;
            MarchingCubesParams p;
            p.isovalue = 0.3f;
            check(alike(extractDetail(*from, q).mesh, FlyingEdges::extract(*blendFrames(a, b, 0.4f), p)), "part of the way to another volume");
        }

        // A ball, closed at every level.
        Volume3D ball;
        ball.resize({150, 141, 133});
        ball.domain = {{0, 0, 0}, {149, 140, 132}};
        for (int z = 0; z < 133; ++z) for (int y = 0; y < 141; ++y) for (int x = 0; x < 150; ++x) {
            ball.at(x, y, z) = std::hypot(float(x) - 74.3f, float(y) - 70.1f, float(z) - 65.7f);
        }
        const auto round = std::make_shared<InMemory>(ball);
        check(makeOverview(round, 3000) != nullptr && round->coarseLevel >= 4, "a ball");
        const auto closed = [](const IsosurfaceMesh& m) {
            std::map<std::pair<uint32_t, uint32_t>, int> sides;
            for (size_t t = 0; t < m.indices.size(); t += 3) for (size_t k = 0; k < 3; ++k) ++sides[{m.indices[t + k], m.indices[t + (k + 1) % 3]}];
            return !m.empty() && std::all_of(sides.begin(), sides.end(), [&](const auto& s) {
                const auto back = sides.find({s.first.second, s.first.first});
                return s.second == 1 && back != sides.end() && back->second == 1;
            });
        };
        size_t before = 0;
        for (int level = 0; level < 3; ++level) {
            const DetailSurface s = surfaceOf(*round, 60.2f, level == 0 ? 8'000'000 : before - 1);
            float worst = 0.0f;
            for (const auto& v : s.mesh.vertices) {
                worst = std::max(worst, std::abs(std::hypot(v.position[0] - 74.3f, v.position[1] - 70.1f, v.position[2] - 65.7f) - 60.2f));
            }
            check(s.level == level && closed(s.mesh) && worst < 0.05f * float(1 << (2 * level)) && (level == 0 || s.mesh.triangleCount() < before),
                "  closed and round of every " + std::to_string(1 << level) + ". sample, when fewer triangles are allowed");
            before = s.mesh.triangleCount();
        }
        check(surfaceOf(*round, 60.2f, 10).status == DetailSurface::Status::TooLarge, "  none finer than the overview when hardly any are");
        const DetailSurface none = surfaceOf(*round, 1.0e6f);
        check(none.mesh.empty() && none.status == DetailSurface::Status::Done, "  nothing at a value it does not have");

        // Only the bricks it passes through, and of those the ones that are kept.
        round->samples = 0;
        const DetailSurface small = surfaceOf(*round, 9.0f);
        check(!small.mesh.empty() && round->samples < ball.data.size() / 4, "a small surface reads little");
        DetailSurfaceParams part;
        part.isovalue = 60.2f;
        part.box = ball.domain;
        part.keep = {{100, 0, 0}, {149, 60, 132}};
        round->samples = 0;
        const DetailSurface corner = extractDetail(*round, part);
        const size_t cornerRead = round->samples;
        const bool within = std::all_of(corner.mesh.vertices.begin(), corner.mesh.vertices.end(), [](const auto& v) {
            return v.position[0] >= 100.0f && v.position[1] <= 60.0f;
        });
        check(!corner.mesh.empty() && within && cornerRead < ball.data.size() / 2, "  as does a part of a large one");

        round->broken = true;
        const std::atomic<bool> stop{true};
        check(surfaceOf(*round, 60.2f).status == DetailSurface::Status::Unreadable &&
                  extractDetail(*round, part, &stop).status == DetailSurface::Status::Stopped,
            "none when it cannot be read, or is given up");
    }

    /// Planes read by themselves, against the volume in memory.
    void slicesOfDetail()
    {
        Volume3D v;
        v.resize({181, 97, 64});
        v.domain = {{-3.0f, 10.0f, 0.0f}, {5.0f, 11.0f, 400.0f}};
        for (int z = 0; z < 64; ++z) for (int y = 0; y < 97; ++y) for (int x = 0; x < 181; ++x) {
            v.at(x, y, z) = std::sin(0.31f * float(x)) + std::cos(0.23f * float(y)) * std::sin(0.4f * float(z));
        }
        const InMemory detail(v);
        const auto placeOf = [&](const DetailSlice& s, const int x, const int y) {
            const auto p = s.at(x, y);
            Vec3f out;
            for (size_t a = 0; a < 3; ++a) {
                out[a] = v.domain.min[a] + float(std::clamp(p[a] / double(v.dims[a] - 1), 0.0, 1.0)) * (v.domain.max[a] - v.domain.min[a]);
            }
            return out;
        };
        const auto alike = [&](const DetailSlice& s, const float within) {
            float worst = 0.0f;
            for (int y = 0; y < s.height; ++y) for (int x = 0; x < s.width; ++x) {
                worst = std::max(worst, std::abs(s.samples[size_t(y) * size_t(s.width) + size_t(x)] - v.sampleTrilinear(placeOf(s, x, y))));
            }
            return s.valid() && worst < within;
        };
        const Vec3f middle{0.5f, 0.5f, 0.5f};
        for (int axis = 0; axis < 3; ++axis) {
            Vec3f normal{0.0f, 0.0f, 0.0f}, at = middle;
            normal[size_t(axis)] = 1.0f;
            at[size_t(axis)] = 0.37f;
            const DetailSlice s = readSlice(detail, v.domain, at, normal);
            const std::multiset<int> sides{s.width, s.height};
            std::multiset<int> want{v.dims[0], v.dims[1], v.dims[2]};
            want.erase(want.find(v.dims[size_t(axis)]));
            check(sides == want && alike(s, 1.0e-3f), "a plane across axis " + std::to_string(axis) + ": a pixel for each sample");
            at[size_t(axis)] = 1.0f;
            check(alike(readSlice(detail, v.domain, at, normal), 1.0e-3f), "  and in the last face");
        }
        // Tilted, in a box of another shape than the samples.
        const DetailSlice tilted = readSlice(detail, v.domain, middle, {0.3f, 2.0f, 0.004f});
        check(alike(tilted, 2.0e-2f), "an oblique plane");
        float lo = 1.0e9f, hi = -1.0e9f;
        for (int y = 0; y < tilted.height; ++y) for (int x = 0; x < tilted.width; ++x) if (tilted.inBox(x, y)) {
            lo = std::min(lo, v.sampleTrilinear(placeOf(tilted, x, y)));
            hi = std::max(hi, v.sampleTrilinear(placeOf(tilted, x, y)));
        }
        const auto range = rangeOf(tilted);
        check(near(range.first, lo, 2.0e-2f) && near(range.second, hi, 2.0e-2f), "  and its range, in the box alone");

        const DetailSlice small = readSlice(detail, v.domain, middle, {0.0f, 0.0f, 1.0f}, 50);
        const DetailSlice few = readSlice(detail, v.domain, middle, {0.0f, 0.0f, 1.0f}, 8192, 3000);
        check(std::max(small.width, small.height) == 50 && alike(small, 1.0e-2f), "no longer than a texture can be");
        check(size_t(few.width) * size_t(few.height) <= 3000 && few.width > 25 && few.height > 25 && alike(few, 1.0e-2f), "nor larger than asked");

        // More than is read at once, and only at the plane.
        struct Counted final : VolumeDetail
        {
            Counted() { dims = {3000, 1500, 900}; }
            [[nodiscard]] bool read(const Vec3i& first, const Vec3i& count, const std::span<float> out) const override
            {
                samples += out.size();
                size_t o = 0;
                for (int z = 0; z < count[2]; ++z) for (int y = 0; y < count[1]; ++y) for (int x = 0; x < count[0]; ++x) {
                    out[o++] = float(first[0] + x) + 2.0f * float(first[1] + y) - float(first[2] + z);
                }
                return true;
            }
            mutable std::atomic<size_t> samples{0};
        } large;
        const DetailSlice wide = readSlice(large, {{0, 0, 0}, {1, 1, 1}}, {0.5f, 0.5f, 0.5003f}, {0.0f, 0.0f, 1.0f});
        bool linear = wide.valid() && size_t(wide.width) * size_t(wide.height) == size_t(3000) * 1500;
        for (int y = 0; linear && y < wide.height; y += 7) for (int x = 0; x < wide.width; ++x) {
            const auto p = wide.at(x, y);
            linear = linear && std::abs(double(wide.samples[size_t(y) * size_t(wide.width) + size_t(x)]) - (p[0] + 2.0 * p[1] - p[2])) < 2.0e-2;
        }
        check(linear && large.samples < size_t(3000) * 1500 * 2 + 100000, "read in pieces, two layers of 900");

        // Missing where a sample that counts is.
        v.missing.assign(v.data.size(), 0);
        v.missing[v.index(40, 30, 20)] = 1;
        const InMemory holed(v);
        const auto holes = [&](const float layer) {
            const DetailSlice s = readSlice(holed, v.domain, {0.5f, 0.5f, layer / 63.0f}, {0.0f, 0.0f, 1.0f});
            return std::count(s.samples.begin(), s.samples.end(), kVolumeMissingValue);
        };
        check(holes(20.0f) == 1 && holes(20.5f) == 1 && holes(19.5f) == 1 && holes(21.0f) == 0 && holes(19.0f) == 0, "a missing sample");

        InMemory broken(v);
        broken.broken = true;
        const std::atomic<bool> stop{true};
        check(!readSlice(broken, v.domain, middle, {1, 0, 0}).valid() && !readSlice(detail, v.domain, middle, {1, 0, 0}, 8192, 1 << 24, &stop).valid(),
            "none when it cannot be read, or is given up");
    }
}

int main()
{
    for (const bool gaps : {false, true}) {
        std::cout << (gaps ? "\nan overview, with gaps\n" : "an overview\n");
        const Volume3D whole = noise({150, 71, 98}, gaps);
        for (const int slab : {1, 7, 40}) {
            auto detail = std::make_shared<InMemory>(whole);
            detail->slabDepth = slab;
            const auto overview = makeOverview(detail, whole.data.size() / 8 + 20000);
            if (!check(overview && overview->detail == detail, "made in slabs")) continue;
            check(sameValues(*overview, coarseVolume(whole, 2), 1.0e-5f) && overview->domain.max == whole.domain.max, "  the volume at half resolution");
            const VolumeRangeGrid want = brickRanges(whole);
            const auto [lo, hi] = whole.valueRange();
            check(detail->ranges.lo == want.lo && detail->ranges.hi == want.hi && detail->min == lo && detail->max == hi && detail->gaps == gaps,
                "  the ranges of its bricks, and its own");
        }
        auto detail = std::make_shared<InMemory>(whole);
        (void)makeOverview(detail, 1000);
        check(detail->coarseLevel >= 4 && levelDims(whole.dims, 1) == Vec3i{76, 36, 50} && levelDims(whole.dims, 3) == Vec3i{20, 10, 14}, "levels");

        const Volume3D one = nextLevel(whole), two = nextLevel(one);
        bool same = true;
        auto kept = std::make_shared<InMemory>(whole);
        (void)makeOverview(kept, whole.data.size() / 8 + 20000);
        check(kept->coarseLevel == 1 && sameValues(kept->coarse[0], one, 1.0e-5f), "the levels from the overview's on are kept");
        const int before = kept->reads;
        for (const int level : {0, 1, 2}) {
            const Volume3D& at = level == 0 ? whole : level == 1 ? one : two;
            if (level == 2) detail = kept;      // from memory
            if (level == 2 && kept->levels() < 3) break;
            const Vec3i bricks = brickCounts(at.dims);
            for (int z = 0; z < bricks[2]; ++z) for (int y = 0; y < bricks[1]; ++y) for (int x = 0; x < bricks[0]; ++x) {
                const auto brick = readBrick(*detail, level, {x, y, z});
                for (size_t i = 0; same && i < brick.size(); ++i) {
                    const size_t n = at.index(std::min(x * kBrickCells + int(i % kBrickSamples), at.dims[0] - 1),
                        std::min(y * kBrickCells + int(i / kBrickSamples % kBrickSamples), at.dims[1] - 1),
                        std::min(z * kBrickCells + int(i / (kBrickSamples * kBrickSamples)), at.dims[2] - 1));
                    same = at.isMissing(n) ? brick[i] == kVolumeMissingValue : std::abs(brick[i] - at.data[n]) < 1.0e-5f;
                }
            }
        }
        check(same && two.dims == levelDims(whole.dims, 2), "bricks of the full volume and of the next level");
        check(!readBrick(*kept, 1, {0, 0, 0}).empty() && kept->reads == before, "those of a level kept are not read again");
        kept->nearest = true;
        auto far = std::make_shared<InMemory>(whole);
        (void)makeOverview(far, 1000);
        for (int level = 0; level < 3; ++level) {       // averaged as they are read
            const Vec3i cells = brickCounts(levelDims(far->dims, level));
            const Vec3i from{cells[0] / 2, 0, 0}, n{cells[0] - from[0], std::min(cells[1], 2), std::min(cells[2], 3)};
            const auto together = readBricks(*far, level, from, n);
            bool same = together.size() == size_t(n[0]) * size_t(n[1]) * size_t(n[2]);
            for (size_t b = 0; same && b < together.size(); ++b) {
                same = together[b] == readBrick(*far, level, {from[0] + int(b % size_t(n[0])), int(b / size_t(n[0]) % size_t(n[1])),
                    int(b / (size_t(n[0]) * size_t(n[1])))});
            }
            check(same, "neighbours read together are as read alone, level " + std::to_string(level));
        }
        const auto kinds = makeOverview(kept, 40000);
        {
            Volume3D moved = *kinds;
            moved.place({{0, 0, 0}, {2, 4, 8}});
            check(moved.detail == kinds->detail && moved.version != kinds->version && moved.domain.max[2] == 8.0f &&
                std::abs(moved.spacing[0] * float(moved.dims[0] - 1) - 2.0f) < 1.0e-5f, "placed in another box it keeps its detail");
            moved.touch();
            check(!moved.detail, "changed, it does not");
        }
        const auto among = [&](const float v) { return v == 0.0f || std::find(whole.data.begin(), whole.data.end(), v) != whole.data.end(); };
        check(kinds && among(kinds->data[1234]) && among(kinds->data[777]) && among(kept->coarse[0].data[555]), "kinds are not averaged");

        const Vec3i cells = occupancyCells(coarseVolume(whole, 2).dims);
        const VolumeRangeGrid wide = detailRangeGrid(*detail, cells), exact = volumeRangeGrid(whole, cells);
        bool holds = wide.size() == exact.size();
        for (size_t i = 0; holds && i < wide.size(); ++i) holds = wide.lo[i] <= exact.lo[i] && wide.hi[i] >= exact.hi[i];
        check(holds, "ranges over other cells leave nothing out");
    }

    for (const bool down : {false, true}) {
        std::cout << (down ? "\nthe same, downwards\n" : "\na grid of columns, against the whole of it resampled\n");
        std::string error;
        const size_t layer = 70 * 55;
        for (const Resampling how : {Resampling::Linear, Resampling::Nearest}) for (const size_t layers : {size_t(1), size_t(5), size_t(40)}) {
            auto source = std::make_shared<Hills>(down);
            source->atOnce = layers * layer;
            source->layerDepth = 2;
            const auto detail = columnVolume(source, {}, how, error);
            if (!check(detail != nullptr, std::to_string(layers) + " layers at a time" + (error.empty() ? "" : ": " + error))) continue;
            const auto grid = source->grid(detail->domain.origin);
            const Vec3i own = resampleDims(grid, size_t{1} << 38);     // to rounding
            check(detail->dims[0] == own[0] && detail->dims[1] == own[1] && std::abs(detail->dims[2] - own[2]) <= 1 &&
                detail->domain.max == grid.domain.max && detail->domain.min == grid.domain.min, "  its size and box");
            const auto whole = resampleToVolume(grid, detail->dims, how);
            const auto overview = makeOverview(detail, whole->data.size() / 7);
            if (!check(overview && detail->coarseLevel == 1, "  gone through")) continue;
            check(source->read == layer * 23, "  each value once");
            const auto reads = detail_bricks::levelReads(whole->dims, 1, detail->nearest);
            const Volume3D means = detail_bricks::meansOf(*whole, reads, levelDims(whole->dims, 1));
            const VolumeRangeGrid ranges = brickRanges(*whole);
            check(sameValues(detail->coarse[0], means, 1.0e-5f) && detail->ranges.lo == ranges.lo && detail->ranges.hi == ranges.hi && detail->gaps,
                "  the means and ranges of the whole");
            check(how == Resampling::Nearest || sameValues(*overview, coarseVolume(*whole, 2), 1.0e-5f), "  the overview");
            source->read = 0;
            std::mt19937 rng(9);
            bool same = true;
            size_t asked = 0;
            for (int n = 0; n < 60 && same; ++n) {
                Vec3i first, count;
                for (size_t a = 0; a < 3; ++a) {
                    first[a] = int(rng() % unsigned(whole->dims[a]));
                    count[a] = 1 + int(rng() % unsigned(std::min(whole->dims[a] - first[a], 20)));
                }
                std::vector<float> box(size_t(count[0]) * size_t(count[1]) * size_t(count[2]));
                asked += layer * 23;
                same = detail->read(first, count, box);
                for (size_t i = 0; same && i < box.size(); ++i) {
                    const size_t at = whole->index(first[0] + int(i % size_t(count[0])), first[1] + int(i / size_t(count[0]) % size_t(count[1])),
                        first[2] + int(i / (size_t(count[0]) * size_t(count[1]))));
                    same = whole->isMissing(at) ? std::isnan(box[i]) : box[i] == whole->data[at];
                }
            }
            check(same && source->read < asked / 20, "  boxes out of it, from a few of its samples");
        }
        auto source = std::make_shared<Hills>(down);
        source->broken = true;
        const auto unread = columnVolume(source, {}, Resampling::Linear, error);
        check(unread && !makeOverview(unread, 1000), "no overview when its values cannot be read");
        source = std::make_shared<Hills>(down);
        source->bent = true;
        check(!columnVolume(source, {}, Resampling::Linear, error) && error.find("neither") != std::string::npos, "heights that turn back are refused");
    }

    std::cout << "\nthe steps of a series\n";
    {
        std::string error;
        std::shared_ptr<const ColumnLayout> layout;
        const auto step = [&](const double lift, const bool wider, std::shared_ptr<Hills>& source) {
            source = std::make_shared<Hills>(false);
            source->linear = true;
            source->lift = lift;
            source->atOnce = 5 * 70 * 55;
            return columnVolume(source, {}, Resampling::Linear, error, &layout, wider);
        };
        // Its values say where they stand.
        const auto right = [](const VolumeDetail& d, const double lift) {
            std::vector<float> box(size_t(d.dims[0]) * size_t(d.dims[1]) * size_t(d.dims[2]));
            if (!d.read({0, 0, 0}, d.dims, box)) return false;
            size_t n = 0, present = 0, wrong = 0;
            for (int k = 0; k < d.dims[2]; ++k) for (int j = 0; j < d.dims[1]; ++j) for (int i = 0; i < d.dims[0]; ++i, ++n) {
                if (std::isnan(box[n])) continue;
                ++present;
                const auto at = [&](const size_t a, const int m) { return d.domain.origin[a] + d.domain.min[a] + double(d.domain.max[a] - d.domain.min[a]) * m / (d.dims[a] - 1); };
                const double z = std::min(at(2, k), 100.0 * (1.0 + lift));
                wrong += std::abs(box[n] - (at(0, i) + 2.0 * at(1, j) + 3.0 * z)) > 2.0;   // half a step below the ground: its value
            }
            return present > box.size() / 3 && wrong == 0;
        };
        std::shared_ptr<Hills> source;
        constexpr size_t all = 70 * 55 * 23;
        const auto first = step(0.0, false, source);
        check(first && makeOverview(first, 20000) && layout && source->placed == 2 * all && right(*first, 0.0), "the first looks at the heights, then reads them");
        const auto kept = layout;
        const auto second = step(0.003, false, source);
        check(second && makeOverview(second, 20000) && layout == kept && source->placed == all && second->dims == first->dims &&
            second->domain.max == first->domain.max && right(*second, 0.003), "one a little higher keeps to its box, the heights read once");
        const auto third = step(0.2, false, source);
        check(third && !makeOverview(third, 20000), "one far higher does not fit");
        const auto again = step(0.2, true, source);
        check(again && makeOverview(again, 20000) && layout != kept && again->domain.max[2] > 120.0f && again->domain.min[2] == first->domain.min[2] &&
            right(*again, 0.2), "a wider box holds both");
        const auto lower = step(0.0, false, source);
        check(lower && makeOverview(lower, 20000) && lower->domain.max == again->domain.max && right(*lower, 0.0), "  and the step before");
        auto moved = std::make_shared<Hills>(false);
        moved->x[10] += 0.1;
        auto other = layout;
        check(columnVolume(moved, {}, Resampling::Linear, error, &other) && other != layout, "columns that moved are placed anew");
        moved = std::make_shared<Hills>(false);
        moved->bent = true;
        const auto bent = columnVolume(moved, {}, Resampling::Linear, error, &other);
        check(!bent || !makeOverview(bent, 20000), "heights that turn back are found in a later step too");
    }

    std::cout << "\nwhat cannot be read\n";
    {
        auto detail = std::make_shared<InMemory>(noise({40, 40, 40}, false));
        detail->broken = true;
        check(!makeOverview(detail, 100) && readBrick(*detail, 0, {0, 0, 0}).empty(), "no overview, no brick");
        check(!makeOverview(std::make_shared<InMemory>(noise({40, 40, 1}, false)), 100), "a flat map is refused");
    }

    std::cout << "\nbricks for a view\n";
    {
        // 16 x 4 x 4 bricks, all of one range.
        VolumeRangeGrid ranges;
        ranges.cells = {16, 4, 4};
        ranges.lo.assign(256, 0.0f);
        ranges.hi.assign(256, 1.0f);
        const BrickTree tree(ranges, 3);
        check(tree.level(2).cells == Vec3i{4, 1, 1} && tree.parentOf({0, 17}) == BrickId{1, 0} && tree.place({0, 85}) == Vec3i{5, 1, 1}, "a tree of them");
        VolumeVisibility look;
        const auto all = tree.select(look, {}, 1000);
        check(all.size() == 256 && std::all_of(all.begin(), all.end(), [](const BrickId& b) { return b.level == 0; }), "with room for all, every finest one");
        const auto levelsOf = [](const std::vector<BrickId>& ids) {
            std::set<int> levels;
            for (const BrickId& b : ids) levels.insert(b.level);
            return levels;
        };
        const auto few = tree.select(look, {}, 40);
        check(few.size() <= 40 && few.size() >= 32 && *levelsOf(few).rbegin() == 1, "with less, coarser ones in between");
        check(tree.select(look, {}, 0).empty(), "with none, only the coarsest");

        // An eye at the low end of x looking along it: w = x + 64, 90 degrees wide.
        BrickView view;
        view.known = true;
        view.toClip = {0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, -64, -64, 0, 64};
        view.pixels = 200.0f;
        const auto seen = tree.select(look, view, 1000);
        // A level 1 sample is a pixel at w = 400: past the 6th brick of that level.
        bool nearer = !seen.empty() && seen[0].level == 0 && levelsOf(seen).size() == 2;
        for (const BrickId& b : seen) {
            const int x = tree.place(b)[0] << b.level;
            nearer = nearer && (b.level == 0 ? x < 12 : x >= 12);
        }
        check(nearer, "fine ones near the eye, coarser ones far away");
        view.toClip[12] = -5000.0f;
        check(tree.select(look, view, 1000).empty(), "none out of sight");

        for (size_t b = 0; b < 256; ++b) ranges.hi[b] = b == 70 ? 1.0f : 0.1f;
        look.threshold = 0.5f;
        const auto one = BrickTree(ranges, 3).select(look, {}, 1000);
        check(one.size() == 1 && one[0] == BrickId{0, 70}, "only those that show");
    }
    slicesOfDetail();
    probesOfDetail();
    std::cout << "\nsurfaces of detail\n";
    surfacesOfDetail();
    return finish("volume-detail");
}
