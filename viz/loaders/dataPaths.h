// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 12.11.2026
//
// Where the loaders look for sample data (the Isabel hurricane, Inviwo's PVM volumes), without a
// path baked into the build: every directory in VISUTWIN_DATA_PATH (':'-separated, ';' on
// Windows), and in each its `kind` subfolder, then data/<kind> below the working directory and
// its parent.
//
//   export VISUTWIN_DATA_PATH=~/sources/visualization/inviwo/data:~/data
//
#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace vis
{
    /// The directories searched for data of a `kind` ("volumes", "isabel"), in order.
    [[nodiscard]] inline std::vector<std::filesystem::path> dataSearchPaths(const std::string& kind)
    {
        std::vector<std::filesystem::path> dirs;
#if defined(_WIN32)
        constexpr char separator = ';';
#else
        constexpr char separator = ':';
#endif
        if (const char* env = std::getenv("VISUTWIN_DATA_PATH"); env && *env) {
            std::string list = env;
            size_t start = 0;
            while (start <= list.size()) {
                const size_t end = std::min(list.find(separator, start), list.size());
                std::string dir = list.substr(start, end - start);
                if (!dir.empty() && dir[0] == '~') {
                    if (const char* home = std::getenv("HOME")) dir = home + dir.substr(1);
                }
                if (!dir.empty()) {
                    dirs.emplace_back(dir);
                    dirs.emplace_back(std::filesystem::path(dir) / kind);
                }
                start = end + 1;
            }
        }
        dirs.emplace_back(std::filesystem::path("data") / kind);
        dirs.emplace_back(std::filesystem::path("..") / "data" / kind);
        return dirs;
    }

    /// The first search path holding `file`, joined with it; empty when none does.
    [[nodiscard]] inline std::string findDataFile(const std::string& kind, const std::string& file)
    {
        for (const auto& dir : dataSearchPaths(kind)) {
            std::error_code ec;
            if (std::filesystem::is_regular_file(dir / file, ec)) {
                return (dir / file).string();
            }
        }
        return {};
    }
}
