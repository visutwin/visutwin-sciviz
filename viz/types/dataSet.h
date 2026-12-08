// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A data set: the named arrays of one result (scalar volumes, vector fields, tensor fields,
// scalars on an unstructured grid) held together, so what is shown is picked by name. Each array keeps its own sampling; the set's box
// is the union of theirs. A name is held once, whatever its kind.
//
//   DataSet set;
//   set.set("pressure", pressure);
//   set.set("velocity", velocity);
//   auto p = set.scalar("pressure");
//
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "../volume.h"
#include "tensorField3d.h"
#include "unstructuredGrid3d.h"
#include "vectorField3d.h"

namespace vis
{
    class DataSet
    {
    public:
        enum class Kind
        {
            None = 0,
            Scalar = 1,
            Vector = 2,
            Tensor = 3,
            Grid = 4    ///< Scalars on an unstructured grid.
        };

        using Scalar = std::shared_ptr<const Volume3D>;
        using Vector = std::shared_ptr<const VectorField3D>;
        using Tensor = std::shared_ptr<const TensorField3D>;
        using Grid = std::shared_ptr<const UnstructuredScalarField3D>;

        /// Display metadata only.
        std::string name;

        /// Adds the array, or replaces the one of that name (of any kind) in its place. An empty
        /// name or a null array is refused.
        bool set(const std::string_view array, Scalar data) { return put(array, std::move(data)); }
        bool set(const std::string_view array, Vector data) { return put(array, std::move(data)); }
        bool set(const std::string_view array, Tensor data) { return put(array, std::move(data)); }
        bool set(const std::string_view array, Grid data) { return put(array, std::move(data)); }

        bool remove(const std::string_view array)
        {
            const auto it = find(array);
            if (it == _arrays.end()) {
                return false;
            }
            _arrays.erase(it);
            touch();
            return true;
        }

        void clear()
        {
            if (!_arrays.empty()) {
                _arrays.clear();
                touch();
            }
        }

        [[nodiscard]] bool empty() const { return _arrays.empty(); }
        [[nodiscard]] size_t size() const { return _arrays.size(); }
        [[nodiscard]] bool has(const std::string_view array) const { return find(array) != _arrays.end(); }

        [[nodiscard]] Kind kind(const std::string_view array) const
        {
            const auto it = find(array);
            return it == _arrays.end() ? Kind::None : static_cast<Kind>(it->data.index() + 1);
        }

        /// Null when there is no array of that name and kind.
        [[nodiscard]] Scalar scalar(const std::string_view array) const { return get<Scalar>(array); }
        [[nodiscard]] Vector vector(const std::string_view array) const { return get<Vector>(array); }
        [[nodiscard]] Tensor tensor(const std::string_view array) const { return get<Tensor>(array); }
        [[nodiscard]] Grid grid(const std::string_view array) const { return get<Grid>(array); }

        /// In the order added; Kind::None for all.
        [[nodiscard]] std::vector<std::string> names(const Kind kind = Kind::None) const
        {
            std::vector<std::string> out;
            for (const Entry& entry : _arrays) {
                if (kind == Kind::None || static_cast<Kind>(entry.data.index() + 1) == kind) {
                    out.push_back(entry.name);
                }
            }
            return out;
        }

        /// The first array of `kind` added, or empty.
        [[nodiscard]] std::string first(const Kind kind) const
        {
            for (const Entry& entry : _arrays) {
                if (static_cast<Kind>(entry.data.index() + 1) == kind) {
                    return entry.name;
                }
            }
            return {};
        }

        /// The box holding every array, about the first array's origin; all zero when empty.
        [[nodiscard]] Domain3D bounds() const
        {
            Domain3D box{{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
            bool any = false;
            for (const Entry& entry : _arrays) {
                const Domain3D& own = std::visit([](const auto& data) -> const Domain3D& { return data->domain; }, entry.data);
                if (!any) {
                    box = own;
                    any = true;
                    continue;
                }
                const Domain3D d = own.origin == box.origin ? own : own.rebased(box.origin);
                for (size_t a = 0; a < 3; ++a) {
                    box.min[a] = std::min(box.min[a], d.min[a]);
                    box.max[a] = std::max(box.max[a], d.max[a]);
                }
            }
            return box;
        }

        /// Changes whenever an array is added, replaced or removed; unique in the process
        /// (0 = never changed). An array changed in place tells by its own version.
        [[nodiscard]] uint64_t version() const { return _version; }

    private:
        struct Entry
        {
            std::string name;
            std::variant<Scalar, Vector, Tensor, Grid> data;
        };

        [[nodiscard]] std::vector<Entry>::const_iterator find(const std::string_view array) const
        {
            return std::find_if(_arrays.begin(), _arrays.end(), [array](const Entry& e) { return e.name == array; });
        }

        template <class T>
        bool put(const std::string_view array, T data)
        {
            if (array.empty() || !data) {
                return false;
            }
            const auto it = find(array);
            if (it == _arrays.end()) {
                _arrays.push_back({std::string(array), std::move(data)});
            } else {
                _arrays[static_cast<size_t>(it - _arrays.begin())].data = std::move(data);
            }
            touch();
            return true;
        }

        template <class T>
        [[nodiscard]] T get(const std::string_view array) const
        {
            const auto it = find(array);
            const T* held = it == _arrays.end() ? nullptr : std::get_if<T>(&it->data);
            return held ? *held : T{};
        }

        void touch() { _version = Volume3D::nextVersion(); }

        std::vector<Entry> _arrays;
        uint64_t _version = 0;
    };
}
