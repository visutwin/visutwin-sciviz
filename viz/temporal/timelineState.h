// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Timeline playback and scrub state. Call update(dt) each frame and fillContext(ctx) to fill
// EvalContext's temporal fields.
//

#pragma once

#include <algorithm>
#include <cmath>
#include <string>

#include "../dataFlow.h"
#include "temporalInterpolator.h"
#include "temporalStatistics.h"

namespace vis
{
    struct TimelineState
    {
        int totalTimesteps = 48;
        double timestepDuration = 1.0;  ///< Physical time between consecutive steps.

        double currentTime = 0.0;       ///< Continuous time in timestep units.
        bool playing = true;
        float playbackSpeed = 4.0f;     ///< Timesteps per wall-clock second.
        int direction = 1;              ///< +1 forward, -1 reverse.
        bool looping = true;            ///< Wrap around at boundaries.

        TemporalInterpolation interpMode = TemporalInterpolation::Linear;

        bool showStats = false;
        TemporalStatType statType = TemporalStatType::Mean;
        int statsWindowSize = 10;

        [[nodiscard]] double maxTime() const
        {
            return static_cast<double>(totalTimesteps - 1);
        }

        /// Advance playback by wall-clock delta (seconds).
        void update(double deltaTime)
        {
            if (!playing) return;

            currentTime += static_cast<double>(direction) *
                           static_cast<double>(playbackSpeed) * deltaTime;

            if (looping) {
                if (currentTime > maxTime()) {
                    currentTime -= maxTime();
                } else if (currentTime < 0.0) {
                    currentTime += maxTime();
                }
            } else {
                currentTime = std::clamp(currentTime, 0.0, maxTime());
                // Only the end being played towards stops it, else t = 0 would on the first frame.
                if (direction >= 0 ? currentTime >= maxTime() : currentTime <= 0.0) {
                    playing = false;
                }
            }
        }

        void togglePlayback()
        {
            playing = !playing;
            // Restarting at the end of the playback direction rewinds to the other end.
            if (playing && currentTime >= maxTime() && direction > 0) {
                currentTime = 0.0;
            } else if (playing && currentTime <= 0.0 && direction < 0) {
                currentTime = maxTime();
            }
        }

        void stepForward()
        {
            playing = false;
            currentTime = std::min(currentTime + 1.0, maxTime());
        }

        void stepBackward()
        {
            playing = false;
            currentTime = std::max(currentTime - 1.0, 0.0);
        }

        void jumpTo(double t)
        {
            currentTime = std::clamp(t, 0.0, maxTime());
        }

        void jumpToStart()
        {
            currentTime = 0.0;
            playing = false;
        }

        void jumpToEnd()
        {
            currentTime = maxTime();
            playing = false;
        }

        void increaseSpeed()
        {
            playbackSpeed = std::min(playbackSpeed * 2.0f, 32.0f);
        }

        void decreaseSpeed()
        {
            playbackSpeed = std::max(playbackSpeed * 0.5f, 0.125f);
        }

        void cycleInterpolation()
        {
            auto m = static_cast<int>(interpMode);
            interpMode = static_cast<TemporalInterpolation>((m + 1) % 3);
        }

        void cycleStatType()
        {
            auto m = static_cast<int>(statType);
            statType = static_cast<TemporalStatType>((m + 1) % 8);
        }

        void fillContext(EvalContext& ctx) const
        {
            ctx.timestep = currentTime;
            ctx.timestepIndex = std::clamp(
                static_cast<int>(std::floor(currentTime)), 0, totalTimesteps - 1);
            ctx.timestepFraction = static_cast<float>(currentTime - std::floor(currentTime));
            ctx.playbackDirection = playing ? direction : 0;
            ctx.playbackSpeed = playbackSpeed;
            ctx.computeTemporalStats = showStats;
            ctx.statsWindowSize = statsWindowSize;
        }

        [[nodiscard]] std::string statusString() const
        {
            const int idx = std::clamp(
                static_cast<int>(std::floor(currentTime)), 0, totalTimesteps - 1);

            std::string s;
            s += playing ? "PLAY" : "PAUSE";
            s += " t=" + std::to_string(idx + 1) + "/" + std::to_string(totalTimesteps);
            s += " speed=" + std::to_string(playbackSpeed) + "x";

            if (looping) s += " LOOP";

            switch (interpMode) {
                case TemporalInterpolation::Nearest:    s += " [nearest]"; break;
                case TemporalInterpolation::Linear:     s += " [linear]"; break;
                case TemporalInterpolation::CatmullRom: s += " [catmull-rom]"; break;
            }

            if (showStats) {
                s += " STATS:" + temporalStatName(statType);
            }

            return s;
        }
    };

} // namespace vis
