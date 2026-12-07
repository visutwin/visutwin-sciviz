// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A frame between two of a time series: the samples of `a` and `b` mixed linearly, the rest
// (box, names, units) as `a` has them. Null when the two are not sampled alike.
#pragma once

#include <algorithm>
#include <memory>
#include <string>

#include "../types/dataSet.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace vis
{
    /// A sample missing in either is missing in the result.
    [[nodiscard]] inline std::shared_ptr<Volume3D> blendFrames(const Volume3D& a, const Volume3D& b, const float alpha)
    {
        if (a.dims != b.dims || a.data.size() != b.data.size() || !a.valid()) {
            return nullptr;
        }
        auto out = std::make_shared<Volume3D>(a);
        const float t = std::clamp(alpha, 0.0f, 1.0f);
        for (size_t i = 0; i < out->data.size(); ++i) {
            out->data[i] = a.data[i] + (b.data[i] - a.data[i]) * t;
        }
        if (b.hasMissing()) {
            if (out->missing.empty()) {
                out->missing = b.missing;
            } else {
                for (size_t i = 0; i < out->missing.size(); ++i) out->missing[i] |= b.missing[i];
            }
        }
        out->touch();
        return out;
    }

    [[nodiscard]] inline std::shared_ptr<VectorField3D> blendFrames(const VectorField3D& a, const VectorField3D& b, const float alpha)
    {
        if (a.dims != b.dims || a.values.size() != b.values.size() || !a.valid()) {
            return nullptr;
        }
        auto out = std::make_shared<VectorField3D>(a);
        const float t = std::clamp(alpha, 0.0f, 1.0f);
        for (size_t i = 0; i < out->values.size(); ++i) {
            for (size_t k = 0; k < 3; ++k) {
                out->values[i][k] = a.values[i][k] + (b.values[i][k] - a.values[i][k]) * t;
            }
        }
        out->touch();
        return out;
    }

    /// Each scalar and vector array of `a` mixed with `b`'s of the same name where they are
    /// sampled alike; every other array as `a` has it. Never null.
    [[nodiscard]] inline std::shared_ptr<DataSet> blendFrames(const DataSet& a, const DataSet& b, const float alpha)
    {
        auto out = std::make_shared<DataSet>(a);
        for (const std::string& name : a.names(DataSet::Kind::Scalar)) {
            const DataSet::Scalar from = a.scalar(name), to = b.scalar(name);
            if (std::shared_ptr<Volume3D> mixed = to ? blendFrames(*from, *to, alpha) : nullptr) {
                out->set(name, DataSet::Scalar(std::move(mixed)));
            }
        }
        for (const std::string& name : a.names(DataSet::Kind::Vector)) {
            const DataSet::Vector from = a.vector(name), to = b.vector(name);
            if (std::shared_ptr<VectorField3D> mixed = to ? blendFrames(*from, *to, alpha) : nullptr) {
                out->set(name, DataSet::Vector(std::move(mixed)));
            }
        }
        return out;
    }
}
