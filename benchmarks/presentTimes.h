// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// When each frame reached the screen, from a CAMetalLayer: MTLDrawable's presentedTime.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace bench
{
    class PresentTimes
    {
    public:
        /// Watches every drawable the layer hands out from now on. Throws when it cannot.
        explicit PresentTimes(void* metalLayer);

        /// Drawables handed out so far; the engine takes one for each frame.
        [[nodiscard]] size_t acquired() const;

        /// By drawable, steady_clock nanoseconds: 0 when it never reached the screen, -1 while
        /// that is not known.
        [[nodiscard]] std::vector<int64_t> times() const;

        struct State;

    private:
        std::shared_ptr<State> _state;
    };
}
