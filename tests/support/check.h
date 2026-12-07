// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The unit tests' check() and exit code, mirroring visutwin-engine's (uninstalled) tests/support/check.h.
// finish() prints "<suite>: <n> passed, <m> failed" and returns the exit code.

#pragma once

#include <cmath>
#include <iostream>
#include <string_view>

namespace vis::test
{
    namespace detail
    {
        inline int checks = 0;
        inline int failures = 0;
        inline bool printPasses = true;
    }

    /// Print failures only, from here on.
    inline void quietPasses() { detail::printPasses = false; }

    /// Counts and prints the check (failures only after quietPasses()); returns `condition`.
    inline bool check(const bool condition, const std::string_view what)
    {
        ++detail::checks;
        if (!condition) {
            ++detail::failures;
        }
        if (!condition || detail::printPasses) {
            std::cout << (condition ? "  ok   " : "  FAIL ") << what << '\n';
        }
        return condition;
    }

    /// |a - b| <= tolerance.
    [[nodiscard]] inline bool near(const float a, const float b, const float tolerance)
    {
        return std::abs(a - b) <= tolerance;
    }

    /// Prints the summary and returns the exit code (1 if anything failed).
    inline int finish(const std::string_view suite)
    {
        std::cout << suite << ": " << (detail::checks - detail::failures) << " passed, "
                  << detail::failures << " failed\n";
        return detail::failures == 0 ? 0 : 1;
    }
}
