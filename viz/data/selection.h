// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// A selection shared between views: which of a set of numbered things (the lines traced from
// seeds 0, 1, 2 ..., the rows of a table, the sensors of a plant) are selected, which are
// highlighted, and which are filtered out. Every component given the same Selection shows the
// same state, so picking a line in one view marks it in every other; that is all "linking" is.
//
//   selected      chosen, and staying so: a view draws them as they are and mutes the rest
//   highlighted   pointed at for the moment (under the cursor): a view makes them stand out
//   filtered      taken out: a view does not draw them
//
// Filtering is kept apart for each source that filters (a view, a range slider, a query), under
// a key the source chooses; a thing is filtered when any source filters it. So a source changes
// or withdraws its own filter without knowing, or undoing, what the others took out.
//
// What a number means is the business of whoever shares the Selection: for traced lines it is
// the seed's index (Polyline3D::seedIndex). Things with different numberings want different
// Selections.
//
// `version` moves on every change that changes something, for the views' caches. Not safe to use
// from several threads at once.
//
// Follows the model of Inviwo's brushing and linking (filter, select and highlight actions, a
// filter for each source, their union in effect); no Inviwo code is included.
//
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <vector>

namespace vis
{
    /// A set of indices: a bit for each, as many as the largest one set needs.
    class IndexSet
    {
    public:
        IndexSet() = default;
        explicit IndexSet(const std::span<const uint32_t> indices) { add(indices); }

        [[nodiscard]] bool test(const uint32_t index) const
        {
            const size_t word = index / 64;
            return word < _words.size() && ((_words[word] >> (index % 64)) & 1u) != 0;
        }

        void set(const uint32_t index)
        {
            const size_t word = index / 64;
            if (word >= _words.size()) _words.resize(word + 1, 0);
            _words[word] |= uint64_t{1} << (index % 64);
        }

        void reset(const uint32_t index)
        {
            const size_t word = index / 64;
            if (word < _words.size()) _words[word] &= ~(uint64_t{1} << (index % 64));
        }

        void add(const std::span<const uint32_t> indices)
        {
            for (const uint32_t index : indices) set(index);
        }

        void remove(const std::span<const uint32_t> indices)
        {
            for (const uint32_t index : indices) reset(index);
        }

        void unite(const IndexSet& other)
        {
            if (other._words.size() > _words.size()) _words.resize(other._words.size(), 0);
            for (size_t i = 0; i < other._words.size(); ++i) _words[i] |= other._words[i];
        }

        void clear() { _words.clear(); }

        [[nodiscard]] bool empty() const
        {
            return std::all_of(_words.begin(), _words.end(), [](const uint64_t w) { return w == 0; });
        }

        [[nodiscard]] size_t count() const
        {
            size_t n = 0;
            for (uint64_t w : _words) {
                for (; w != 0; w &= w - 1) ++n;
            }
            return n;
        }

        /// The indices in it, in order.
        [[nodiscard]] std::vector<uint32_t> indices() const
        {
            std::vector<uint32_t> out;
            for (size_t i = 0; i < _words.size(); ++i) {
                for (uint64_t w = _words[i]; w != 0; w &= w - 1) {
                    uint32_t bit = 0;
                    while (((w >> bit) & 1u) == 0) ++bit;
                    out.push_back(static_cast<uint32_t>(i * 64 + bit));
                }
            }
            return out;
        }

        /// The same indices in both, whatever room each has set aside.
        [[nodiscard]] bool operator==(const IndexSet& other) const
        {
            const size_t shared = std::min(_words.size(), other._words.size());
            for (size_t i = 0; i < shared; ++i) {
                if (_words[i] != other._words[i]) return false;
            }
            const auto& longer = _words.size() > shared ? _words : other._words;
            return std::all_of(longer.begin() + static_cast<std::ptrdiff_t>(shared), longer.end(),
                [](const uint64_t w) { return w == 0; });
        }

    private:
        std::vector<uint64_t> _words;
    };

    class Selection
    {
    public:
        // ── Selected and highlighted ───────────────────────────────────

        [[nodiscard]] const IndexSet& selected() const { return _selected; }
        [[nodiscard]] const IndexSet& highlighted() const { return _highlighted; }
        [[nodiscard]] bool isSelected(const uint32_t index) const { return _selected.test(index); }
        [[nodiscard]] bool isHighlighted(const uint32_t index) const { return _highlighted.test(index); }
        /// Whether anything is selected: when it is, a view mutes what is not.
        [[nodiscard]] bool hasSelection() const { return !_selected.empty(); }

        /// Selects these and no others; none clears the selection.
        void select(const std::span<const uint32_t> indices) { replace(_selected, IndexSet(indices)); }
        /// Adds these to the selection, or takes them out of it.
        void addSelected(const std::span<const uint32_t> indices) { change(_selected, indices, true); }
        void removeSelected(const std::span<const uint32_t> indices) { change(_selected, indices, false); }
        /// In the selection if it was out of it, out if it was in: what a click with a modifier does.
        void toggleSelected(const uint32_t index)
        {
            if (_selected.test(index)) {
                _selected.reset(index);
            } else {
                _selected.set(index);
            }
            ++_version;
        }

        /// Highlights these and no others; none clears the highlight.
        void highlight(const std::span<const uint32_t> indices) { replace(_highlighted, IndexSet(indices)); }

        // ── Filtered ───────────────────────────────────────────────────

        /// What `source` filters out, in place of what it filtered before; none withdraws its
        /// filter. Other sources' filters stay as they are.
        void setFilter(const uint64_t source, const std::span<const uint32_t> indices)
        {
            IndexSet next(indices);
            const auto it = _filters.find(source);
            if (next.empty()) {
                if (it == _filters.end()) return;
                _filters.erase(it);
            } else {
                if (it != _filters.end() && it->second == next) return;
                _filters[source] = std::move(next);
            }
            _filtered.clear();
            for (const auto& [key, filter] : _filters) _filtered.unite(filter);
            ++_version;
        }

        /// What `source` filters out now; nothing when it filters nothing.
        [[nodiscard]] IndexSet filter(const uint64_t source) const
        {
            const auto it = _filters.find(source);
            return it == _filters.end() ? IndexSet{} : it->second;
        }

        /// Everything filtered out, by any source.
        [[nodiscard]] const IndexSet& filtered() const { return _filtered; }
        [[nodiscard]] bool isFiltered(const uint32_t index) const { return _filtered.test(index); }
        [[nodiscard]] size_t filterSourceCount() const { return _filters.size(); }

        /// Nothing selected, highlighted or filtered.
        void clear()
        {
            if (_selected.empty() && _highlighted.empty() && _filters.empty()) return;
            _selected.clear();
            _highlighted.clear();
            _filters.clear();
            _filtered.clear();
            ++_version;
        }

        [[nodiscard]] uint64_t version() const { return _version; }

    private:
        void replace(IndexSet& set, IndexSet next)
        {
            if (set == next) return;
            set = std::move(next);
            ++_version;
        }

        void change(IndexSet& set, const std::span<const uint32_t> indices, const bool add)
        {
            IndexSet next = set;
            if (add) {
                next.add(indices);
            } else {
                next.remove(indices);
            }
            replace(set, std::move(next));
        }

        IndexSet _selected;
        IndexSet _highlighted;
        std::map<uint64_t, IndexSet> _filters;
        IndexSet _filtered;     // the union of _filters
        uint64_t _version = 1;
    };
}
