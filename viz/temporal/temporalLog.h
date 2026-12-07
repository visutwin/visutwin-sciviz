// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 07.12.2026
//
// Logging for the engine-free viz/temporal: through spdlog when the build has it, otherwise nothing.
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
