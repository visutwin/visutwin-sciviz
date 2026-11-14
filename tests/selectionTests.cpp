// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// A selection shared between views (viz/data/selection.h): what is selected, what is
// highlighted, and what each source filters out, with a version that moves when, and only when,
// something changes.

#include <iostream>
#include <vector>

#include "support/check.h"
#include "viz/data/selection.h"

using namespace vis;
using namespace vis::test;

namespace
{
    using V = std::vector<uint32_t>;
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "index sets\n";
    {
        IndexSet set;
        check(set.empty() && set.count() == 0 && !set.test(0) && !set.test(1000000), "an empty set holds nothing, however far one asks");
        set.add(V{3, 64, 200, 3});
        check(set.test(3) && set.test(64) && set.test(200) && !set.test(4) && set.count() == 3 && set.indices() == V{3, 64, 200},
            "indices given are in it, once each, and come back in order");
        set.reset(64);
        set.reset(5000);
        check(set.indices() == V{3, 200}, "one taken out is out; taking out what was never in changes nothing");
        IndexSet other(V{3, 7});
        other.unite(set);
        check(other.indices() == V{3, 7, 200}, "a union holds both");
        IndexSet wide(V{1, 900});
        wide.reset(900);
        check(wide == IndexSet(V{1}) && !(wide == IndexSet(V{2})), "two sets are equal by what they hold, not by the room they keep");
    }

    std::cout << "\nselected and highlighted\n";
    {
        Selection s;
        const auto v0 = s.version();
        check(!s.hasSelection() && s.selected().empty() && s.highlighted().empty() && s.filtered().empty(), "a new selection is empty");
        s.select(V{2, 5});
        const auto v1 = s.version();
        check(s.isSelected(2) && s.isSelected(5) && !s.isSelected(3) && s.hasSelection() && v1 != v0, "select: these, and the version moves");
        s.select(V{5, 2});
        check(s.version() == v1, "selecting the same again changes nothing, and the version stays");
        s.select(V{7});
        check(s.selected().indices() == V{7}, "select replaces what was selected");
        s.addSelected(V{1, 9});
        s.removeSelected(V{7});
        check(s.selected().indices() == V{1, 9}, "adding and removing change it a part at a time");
        s.toggleSelected(9);
        s.toggleSelected(4);
        check(s.selected().indices() == V{1, 4}, "toggling takes out what was in and puts in what was out");
        s.highlight(V{4});
        check(s.isHighlighted(4) && !s.isHighlighted(1) && s.selected().indices() == V{1, 4}, "highlighting is apart from selecting");
        s.highlight({});
        s.select({});
        check(!s.hasSelection() && s.highlighted().empty(), "none clears each");
    }

    std::cout << "\nfilters, a source at a time\n";
    {
        Selection s;
        s.setFilter(10, V{1, 2});
        s.setFilter(20, V{2, 3});
        check(s.filtered().indices() == V{1, 2, 3} && s.isFiltered(2) && !s.isFiltered(4) && s.filterSourceCount() == 2,
            "a thing is filtered when any source filters it");
        const auto v = s.version();
        s.setFilter(10, V{2, 1});
        check(s.version() == v, "a source giving the same filter again changes nothing");
        s.setFilter(10, V{5});
        check(s.filtered().indices() == V{2, 3, 5} && s.filter(10).indices() == V{5} && s.filter(20).indices() == V{2, 3},
            "a source replaces its own filter and leaves the other's");
        s.setFilter(20, {});
        check(s.filtered().indices() == V{5} && s.filterSourceCount() == 1 && s.filter(20).empty(),
            "none withdraws a source's filter; what the other took out stays out");
        const auto before = s.version();
        s.setFilter(99, {});
        check(s.version() == before, "withdrawing a filter that was never set changes nothing");
        s.select(V{5});
        check(s.isSelected(5) && s.isFiltered(5), "what is filtered can still be selected: the two are told apart by the view");
        s.clear();
        check(s.filtered().empty() && !s.hasSelection() && s.filterSourceCount() == 0 && s.version() != before, "clear empties it all");
    }
    return finish("selection");
}
