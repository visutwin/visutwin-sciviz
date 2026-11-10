// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// Stream surfaces: the surface a curve of seeds sweeps through a steady vector field, built as
// an advancing front (Hultquist). Each step advances every front point by one RK4 step and
// stitches the old front to the new one with triangles; where two neighbours on the new front
// are farther apart than maxGap, a new streamline is started from the midpoint of the pair they
// came from, so the surface keeps its resolution as the flow spreads. A point that leaves the
// field's domain or stagnates ends its part of the front, and the surface tears there.
//
// Triangles are wound one way throughout: counter-clockwise seen from the side the cross product
// (along the seed curve) x (along the flow) points to, which is where the normals point.
//
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include "../types/fieldInterface3d.h"
#include "../types/gridHelpers3d.h"
#include "../types/vectorTypes.h"

namespace vis
{
    struct StreamSurfaceParams
    {
        int steps = 200;              ///< Front advances.
        float stepSize = 0.01f;       ///< Integration step, in the field's time units.
        float maxGap = 0.05f;         ///< World distance past which the front is refined.
        float minSpeed = 1.0e-6f;     ///< Below this a point is stagnant and stops.
        int maxFrontPoints = 4096;    ///< No refinement beyond this many front points.
    };

    struct StreamSurface
    {
        std::vector<Vec3f> positions;
        std::vector<Vec3f> normals;
        std::vector<float> times;     ///< Integration time at each vertex (0 on the seed curve).
        std::vector<uint32_t> indices;

        [[nodiscard]] bool empty() const { return indices.empty(); }
        [[nodiscard]] size_t triangleCount() const { return indices.size() / 3; }
    };

    class StreamSurface3D
    {
    public:
        [[nodiscard]] static StreamSurface compute(const IVectorField3D& field, const std::vector<Vec3f>& seeds,
            const StreamSurfaceParams& params = {})
        {
            using namespace vecmath;
            StreamSurface out;
            if (!field.isValid() || seeds.size() < 2) {
                return out;
            }
            const Domain3D& domain = field.bounds();
            const float h = params.stepSize;

            auto vertex = [&](const Vec3f& p, const float t) {
                out.positions.push_back(p);
                out.times.push_back(t);
                return static_cast<uint32_t>(out.positions.size() - 1);
            };
            // One RK4 step; false when it leaves the domain or the flow stagnates.
            auto advance = [&](const Vec3f& p, Vec3f& next) {
                const Vec3f k1 = field.sampleAt(p);
                if (length(k1) < params.minSpeed) {
                    return false;
                }
                const Vec3f k2 = field.sampleAt(add(p, scale(k1, 0.5f * h)));
                const Vec3f k3 = field.sampleAt(add(p, scale(k2, 0.5f * h)));
                const Vec3f k4 = field.sampleAt(add(p, scale(k3, h)));
                next = add(p, scale(add(add(k1, scale(add(k2, k3), 2.0f)), k4), h / 6.0f));
                return domain.contains(next);
            };

            struct Node
            {
                Vec3f p;
                uint32_t id = 0;
                bool alive = false;
            };
            std::vector<Node> front;
            for (const auto& s : seeds) {
                const bool inside = domain.contains(s);
                front.push_back({s, inside ? vertex(s, 0.0f) : 0u, inside});
            }

            for (int step = 1; step <= params.steps; ++step) {
                const float t = static_cast<float>(step) * h;
                std::vector<Node> next(front.size());
                bool anyAlive = false;
                for (size_t i = 0; i < front.size(); ++i) {
                    next[i] = front[i];
                    next[i].alive = false;
                    Vec3f q;
                    if (front[i].alive && advance(front[i].p, q)) {
                        next[i] = {q, vertex(q, t), true};
                        anyAlive = true;
                    }
                }
                if (!anyAlive) {
                    break;
                }

                std::vector<Node> refined;
                refined.reserve(next.size() * 2);
                refined.push_back(next[0]);
                for (size_t i = 0; i + 1 < front.size(); ++i) {
                    const Node& a = front[i];
                    const Node& b = front[i + 1];
                    const Node& A = next[i];
                    const Node& B = next[i + 1];
                    if (a.alive && b.alive && A.alive && B.alive) {
                        Node M;
                        const bool split = length(sub(A.p, B.p)) > params.maxGap &&
                                           static_cast<int>(refined.size() + (next.size() - i)) < params.maxFrontPoints &&
                                           advance(scale(add(a.p, b.p), 0.5f), M.p);
                        if (split) {
                            M.id = vertex(M.p, t);
                            M.alive = true;
                            out.indices.insert(out.indices.end(), {a.id, b.id, M.id, a.id, M.id, A.id, b.id, B.id, M.id});
                            refined.push_back(M);
                        } else {
                            out.indices.insert(out.indices.end(), {a.id, b.id, B.id, a.id, B.id, A.id});
                        }
                    }
                    refined.push_back(B);
                }
                // A run of stopped points is one tear; one of them is enough to mark it.
                front.clear();
                for (const Node& n : refined) {
                    if (n.alive || front.empty() || front.back().alive) {
                        front.push_back(n);
                    }
                }
            }

            // Area-weighted vertex normals.
            out.normals.assign(out.positions.size(), Vec3f{0, 0, 0});
            for (size_t i = 0; i + 2 < out.indices.size(); i += 3) {
                const Vec3f& a = out.positions[out.indices[i]];
                const Vec3f n = cross(sub(out.positions[out.indices[i + 1]], a), sub(out.positions[out.indices[i + 2]], a));
                for (int k = 0; k < 3; ++k) {
                    out.normals[out.indices[i + k]] = add(out.normals[out.indices[i + k]], n);
                }
            }
            for (auto& n : out.normals) {
                n = vecmath::normalize(n);
            }
            return out;
        }
    };
}
