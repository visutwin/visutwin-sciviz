// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 14.11.2026
//
// 3D LIC: output correlates along the flow but not across it, is deterministic, and a zero
// field leaves the noise unchanged.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>

#include "support/check.h"
#include "viz/algorithms/lic3d.h"

using namespace vis;
using namespace vis::test;

namespace
{
    constexpr int N = 24;

    VectorField3D uniform(const Vec3f& v)
    {
        VectorField3D field;
        field.domain = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        field.resize({N, N, N});
        for (auto& value : field.values) value = v;
        field.touch();
        return field;
    }

    /// Mean absolute neighbour difference along `axis`, excluding the faces.
    double roughness(const Volume3D& v, const int axis)
    {
        double sum = 0.0;
        size_t count = 0;
        for (int z = 4; z < v.dims[2] - 5; ++z) {
            for (int y = 4; y < v.dims[1] - 5; ++y) {
                for (int x = 4; x < v.dims[0] - 5; ++x) {
                    sum += std::abs(v.at(x + (axis == 0), y + (axis == 1), z + (axis == 2)) - v.at(x, y, z));
                    ++count;
                }
            }
        }
        return sum / static_cast<double>(count);
    }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "a field along x\n";
    {
        const VectorField3D field = uniform({2.0f, 0.0f, 0.0f});
        const auto lic = lic3d::compute(field);
        if (check(lic && lic->valid() && lic->dims == Vec3i{N, N, N}, "a volume of the field's own sample count")) {
            const auto [low, high] = lic->valueRange();
            check(low >= 0.0f && high <= 1.0f && high - low > 0.5f, "over 0 to 1, with most of that range used");
            check(lic->domain.min == field.domain.min && lic->domain.max == field.domain.max &&
                      lic->quantity == "line integral convolution", "over the field's box, named for what it is");
            const double along = roughness(*lic, 0), acrossY = roughness(*lic, 1), acrossZ = roughness(*lic, 2);
            std::cout << "  roughness along " << along << ", across " << acrossY << " and " << acrossZ << "\n";
            check(along * 4.0 < acrossY && along * 4.0 < acrossZ, "alike along the flow, unlike across it: streaks along x");

            const auto again = lic3d::compute(field);
            check(again && again->data == lic->data, "computed again, the same volume");
            const auto other = lic3d::compute(field, {.seed = 7});
            check(other && other->data != lic->data, "another seed, other streaks");
            const auto backward = lic3d::compute(uniform({-0.01f, 0.0f, 0.0f}));
            float worst = 0.0f;
            for (size_t i = 0; backward && i < lic->data.size(); ++i) {
                worst = std::max(worst, std::abs(backward->data[i] - lic->data[i]));
            }
            check(backward && worst < 1.0e-4f, "the field's sign and speed change nothing: direction alone");
        }
    }

    std::cout << "\nthe streaks' length and the result's size\n";
    {
        const VectorField3D field = uniform({0.0f, 1.0f, 0.0f});
        const auto shortLines = lic3d::compute(field, {.steps = 3});
        const auto longLines = lic3d::compute(field, {.steps = 40});
        if (check(shortLines && longLines, "few steps and many")) {
            check(roughness(*longLines, 1) < roughness(*shortLines, 1), "more steps, smoother along the flow");
            check(roughness(*longLines, 1) * 4.0 < roughness(*longLines, 0), "streaks along y for a field along y");
        }
        const auto fine = lic3d::compute(field, {.dims = {48, 30, 12}});
        check(fine && fine->dims == Vec3i{48, 30, 12} && fine->domain.max == field.domain.max,
            "a sample count of its own, over the same box");
        check(!lic3d::compute(field, {.dims = {1, 8, 8}}) && !lic3d::compute(VectorField3D{}),
            "a result one sample thick, or a field that is not valid, gives nothing");
    }

    std::cout << "\nwhere the field goes nowhere\n";
    {
        VectorField3D still = uniform({0.0f, 0.0f, 0.0f});
        const auto lic = lic3d::compute(still);
        // No line to follow: each sample is its own noise, stretched about its mean.
        if (check(lic && lic->valid(), "a field of zeros still gives a volume")) {
            bool ordered = true;
            for (int i = 0; i + 1 < N && ordered; ++i) {
                const bool noiseLess = lic3d::noise({N, N, N}, i, 5, 5) < lic3d::noise({N, N, N}, i + 1, 5, 5);
                const bool licLess = lic->at(i, 5, 5) < lic->at(i + 1, 5, 5);
                ordered = noiseLess == licLess;
            }
            check(ordered, "which is the noise itself: no line was followed");
            check(std::abs(roughness(*lic, 0) - roughness(*lic, 1)) < 0.2 * roughness(*lic, 0), "as rough one way as another");
        }

        VectorField3D half = uniform({1.0f, 0.0f, 0.0f});
        for (int z = 0; z < N; ++z) {
            for (int y = 0; y < N; ++y) {
                for (int x = N / 2; x < N; ++x) half.at(x, y, z) = {std::nanf(""), 0.0f, 0.0f};
            }
        }
        const auto gap = lic3d::compute(half);
        bool finite = gap != nullptr;
        for (size_t i = 0; finite && i < gap->data.size(); ++i) finite = std::isfinite(gap->data[i]);
        check(finite, "a field with no number in half of it gives numbers everywhere: lines stop at the gap");
    }

    std::cout << "\nthe speed to colour it by\n";
    {
        VectorField3D field = uniform({3.0f, 4.0f, 0.0f});
        field.unit = "m/s";
        field.at(2, 2, 2) = {std::nanf(""), 0.0f, 0.0f};
        const auto speed = lic3d::speedVolume(field);
        check(speed && speed->dims == field.dims && speed->at(1, 1, 1) == 5.0f && speed->quantity == "speed" && speed->unit == "m/s",
            "the length of each vector, in the field's unit");
        check(speed && speed->hasMissing() && speed->isMissing(speed->index(2, 2, 2)) && !speed->isMissing(0),
            "a vector that is no number is a missing sample");
    }

    std::cout << "\nalong the level sets of a scalar\n";
    {
        // Level sets z = const; the flow (1, 0, 1) rises through them, so only its x part is followed.
        Volume3D height;
        height.domain = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        height.resize({8, 8, 8});
        for (int z = 0; z < 8; ++z)
            for (int y = 0; y < 8; ++y)
                for (int x = 0; x < 8; ++x) height.at(x, y, z) = z / 7.0f;
        height.touch();
        const VectorField3D rising = uniform({1.0f, 0.0f, 1.0f});
        const auto lic = lic3d::alongLevelSets(height, rising, N);
        if (check(lic && lic->dims == Vec3i{N, N, N} && lic->domain.max == height.domain.max, "over the scalar's box, at the size asked")) {
            const double x = roughness(*lic, 0), y = roughness(*lic, 1), z = roughness(*lic, 2);
            std::cout << "  roughness along x " << x << ", y " << y << ", z " << z << "\n";
            check(x * 3.0 < y && x * 3.0 < z, "streaks along x only: the part through the level sets is dropped");
        }
        Volume3D flat = height;
        for (float& v : flat.data) v = 1.0f;
        flat.touch();
        const VectorField3D up = uniform({0.0f, 0.0f, 1.0f});
        const auto plain = lic3d::alongLevelSets(flat, up, N);
        check(plain && roughness(*plain, 2) * 3.0 < roughness(*plain, 1), "a scalar with no gradient keeps the whole flow");
        const auto across = lic3d::alongLevelSets(height, up, N);
        check(across && roughness(*across, 2) > 0.5 * roughness(*across, 1), "a flow straight through the level sets leaves no streaks");
        Volume3D wide = height;
        wide.domain.max = {2.0f, 1.0f, 0.5f};
        const auto sized = lic3d::alongLevelSets(wide, rising, 40);
        check(sized && sized->dims == Vec3i{40, 20, 10}, "the longest side gets the samples asked, the others in proportion");
        check(!lic3d::alongLevelSets(height, rising, 1) && !lic3d::alongLevelSets(Volume3D{}, rising, N), "nothing for invalid inputs");
    }
    return finish("lic3d");
}
