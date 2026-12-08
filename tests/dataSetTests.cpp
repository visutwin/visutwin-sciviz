// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A data set (viz/types/dataSet.h): arrays by name and kind, their order, the box and the version.

#include <iostream>
#include <memory>

#include "support/check.h"
#include "viz/temporal/timeSeries.h"
#include "viz/types/dataSet.h"

using namespace vis;
using namespace vis::test;

namespace
{
    std::shared_ptr<Volume3D> volume(const Domain3D& box)
    {
        auto v = std::make_shared<Volume3D>();
        v->domain = box;
        v->resize({2, 2, 2});
        return v;
    }

    std::shared_ptr<VectorField3D> vectors(const Domain3D& box)
    {
        auto f = std::make_shared<VectorField3D>();
        f->domain = box;
        f->resize({2, 2, 2});
        f->touch();
        return f;
    }

    std::shared_ptr<TensorField3D> tensors(const Domain3D& box)
    {
        auto f = std::make_shared<TensorField3D>();
        f->dims = {2, 2, 2};
        f->domain = box;
        f->values.resize(8);
        return f;
    }
}

int main()
{
    const Domain3D unit{{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
    const Domain3D wide{{-2.0f, 0.25f, 0.0f}, {0.5f, 0.75f, 3.0f}};

    DataSet set;
    check(set.empty() && set.version() == 0 && set.first(DataSet::Kind::Scalar).empty() && set.bounds().max[0] == 0.0f,
        "a new set holds nothing");
    const auto pressure = volume(unit);
    const auto velocity = vectors(wide);
    const auto stress = tensors(unit);
    check(set.set("pressure", pressure) && set.set("velocity", velocity) && set.set("stress", stress) && set.size() == 3,
        "arrays of each kind are added by name");
    check(set.scalar("pressure") == pressure && set.vector("velocity") == velocity && set.tensor("stress") == stress,
        "and found again by name and kind");
    check(!set.scalar("velocity") && !set.vector("pressure") && !set.tensor("nothing") && set.kind("velocity") == DataSet::Kind::Vector &&
              set.kind("nothing") == DataSet::Kind::None,
        "a name of another kind, or of nothing, gives null");

    const uint64_t before = set.version();
    check(!set.set("", pressure) && !set.set("empty", DataSet::Scalar{}) && set.size() == 3 && set.version() == before,
        "an empty name or a null array is refused, and nothing changes");

    const auto temperature = volume(unit);
    set.set("temperature", temperature);
    const auto names = set.names();
    check(names.size() == 4 && names[0] == "pressure" && names[3] == "temperature" && set.names(DataSet::Kind::Scalar).size() == 2 &&
              set.first(DataSet::Kind::Scalar) == "pressure" && set.first(DataSet::Kind::Tensor) == "stress",
        "names come in the order added, all or of one kind");
    check(set.version() != before && set.version() != 0, "the version changes with the arrays");

    const Domain3D box = set.bounds();
    check(box.min[0] == -2.0f && box.max[0] == 1.0f && box.min[1] == 0.0f && box.max[2] == 3.0f, "the box holds every array");

    // The same name as another kind: replaced where it stood.
    const auto speed = volume(unit);
    set.set("velocity", speed);
    check(set.size() == 4 && set.kind("velocity") == DataSet::Kind::Scalar && set.scalar("velocity") == speed && !set.vector("velocity") &&
              set.names()[1] == "velocity",
        "a name is held once: set again as another kind, it is replaced in its place");

    // Scalars on an unstructured grid are a kind of their own.
    {
        auto mesh = std::make_shared<UnstructuredScalarField3D>();
        mesh->positions = {{0.0f, 0.0f, 0.0f}, {5.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}};
        mesh->values = {0.0f, 1.0f, 2.0f, 3.0f};
        mesh->cells = {{CellType::Tetrahedron, 0}};
        mesh->connectivity = {0, 1, 2, 3};
        mesh->updateDomain();
        check(set.set("mesh", DataSet::Grid(mesh)) && set.kind("mesh") == DataSet::Kind::Grid && set.grid("mesh") == mesh &&
                  !set.scalar("mesh") && set.first(DataSet::Kind::Grid) == "mesh" && set.names(DataSet::Kind::Grid).size() == 1 &&
                  set.bounds().max[0] == 5.0f,
            "an unstructured grid is held by name too, and the box grows to it");
        set.remove("mesh");
    }

    const uint64_t held = set.version();
    check(set.remove("velocity") && !set.remove("velocity") && !set.has("velocity") && set.size() == 3 && set.version() != held,
        "an array is removed once");
    set.clear();
    check(set.empty(), "and all of them at once");

    // Whole results over time.
    TimeSeries<DataSet> series;
    auto first = std::make_shared<DataSet>();
    first->set("pressure", pressure);
    auto second = std::make_shared<DataSet>();
    second->set("pressure", temperature);
    series.push(0.0, first);
    series.push(1.0, second);
    check(series.size() == 2 && series.at(0.5).data == first && series.latest().data->scalar("pressure") == temperature,
        "data sets make a time series like any field");

    return finish("data-set");
}
