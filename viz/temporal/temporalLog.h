// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 07.12.2026
//
// Logging for viz/temporal, which is engine-free and so cannot require a logging library: through
// spdlog where the build has it (with visutwin-engine, always), and nowhere otherwise.
//
#pragma once

#if __has_include(<spdlog/spdlog.h>)
#include <spdlog/spdlog.h>
#define VIS_TEMPORAL_LOG_DEBUG(...) spdlog::debug(__VA_ARGS__)
#define VIS_TEMPORAL_LOG_INFO(...) spdlog::info(__VA_ARGS__)
#define VIS_TEMPORAL_LOG_WARN(...) spdlog::warn(__VA_ARGS__)
#else
#define VIS_TEMPORAL_LOG_DEBUG(...) ((void)0)
#define VIS_TEMPORAL_LOG_INFO(...) ((void)0)
#define VIS_TEMPORAL_LOG_WARN(...) ((void)0)
#endif
