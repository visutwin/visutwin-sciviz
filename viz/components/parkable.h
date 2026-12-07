// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The engine cannot remove one script from a script component, so a viz component removed
// beside sibling scripts is parked: disabled, hidden, and absent to every lookup until re-added.
#pragma once

namespace vis::detail_components
{
    class Parkable
    {
    public:
        [[nodiscard]] bool parked() const { return _parked; }
        void setParked(const bool parked) { _parked = parked; }

    private:
        bool _parked = false;
    };
}
