// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The unit tests' one check and their exit code, in the shape of visutwin-canvas's
// tests/support/check.h (which is not installed, so viz keeps its own).
//
// check() counts every call and prints "  ok   <what>" or "  FAIL <what>"; a suite whose
// checks run in loops calls quietPasses() first, and then only failures print. finish()
// prints one summary line ("<suite>: <n> passed, <m> failed") and returns the process
// exit code, so every suite reports the same way.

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

    /// Counts the check; prints it (passes only unless quietPasses() was called).
    /// Returns `condition`, so a caller can stop when what follows depends on it.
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

    /// Prints "<suite>: <n> passed, <m> failed" and returns the exit code (0 when nothing
    /// failed, 1 otherwise).
    inline int finish(const std::string_view suite)
    {
        std::cout << suite << ": " << (detail::checks - detail::failures) << " passed, "
                  << detail::failures << " failed\n";
        return detail::failures == 0 ? 0 : 1;
    }
}
