// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// What the engine-free code has to say while it works (a file read, a stream refused): one
// line at a time to a sink the program sets. Standard error until then; visutwin::viz sends
// it to spdlog (registerVizTypes).
//
//   vis::report::setSink([](vis::report::Level, std::string_view line) { ... });
//
#pragma once

#include <atomic>
#include <cstdio>
#include <format>
#include <string>
#include <string_view>
#include <utility>

namespace vis::report
{
    enum class Level
    {
        Info,
        Warn,
        Error
    };

    /// Called from whichever thread reports.
    using Sink = void (*)(Level level, std::string_view line);

    namespace detail
    {
        inline void toStandardError(const Level level, const std::string_view line)
        {
            static constexpr const char* kNames[] = {"info", "warning", "error"};
            std::fprintf(stderr, "[%s] %.*s\n", kNames[static_cast<int>(level)], static_cast<int>(line.size()), line.data());
        }

        inline std::atomic<Sink> sink{&toStandardError};
    }

    /// Null puts standard error back.
    inline void setSink(const Sink sink) { detail::sink.store(sink ? sink : &detail::toStandardError); }

    inline void write(const Level level, const std::string_view line) { detail::sink.load()(level, line); }

    template <class... Args>
    void info(std::format_string<Args...> format, Args&&... args)
    {
        write(Level::Info, std::format(format, std::forward<Args>(args)...));
    }

    template <class... Args>
    void warn(std::format_string<Args...> format, Args&&... args)
    {
        write(Level::Warn, std::format(format, std::forward<Args>(args)...));
    }

    template <class... Args>
    void error(std::format_string<Args...> format, Args&&... args)
    {
        write(Level::Error, std::format(format, std::forward<Args>(args)...));
    }
}
