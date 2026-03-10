//
// Playback and scrub state for temporal navigation.
//
// Manages continuous time position, play/pause, speed, direction,
// looping, interpolation mode, and statistics toggle.
//
// Call update(dt) each frame to advance playback.
// Call fillContext(ctx) to populate EvalContext temporal fields.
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
        // ── Dataset properties ───────────────────────────────────────

        int totalTimesteps = 48;        ///< Total timesteps in dataset.
        double timestepDuration = 1.0;  ///< Physical time between consecutive steps.

        // ── Playback state ───────────────────────────────────────────

        double currentTime = 0.0;       ///< Continuous time in timestep units.
        bool playing = true;            ///< Auto-start playback.
        float playbackSpeed = 4.0f;     ///< Timesteps per wall-clock second.
        int direction = 1;              ///< +1 forward, -1 reverse.
        bool looping = true;            ///< Wrap around at boundaries.

        // ── Interpolation ────────────────────────────────────────────

        TemporalInterpolation interpMode = TemporalInterpolation::Linear;

        // ── Statistics ───────────────────────────────────────────────

        bool showStats = false;
        TemporalStatType statType = TemporalStatType::Mean;
        int statsWindowSize = 10;

        // ── Methods ──────────────────────────────────────────────────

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
                // Auto-pause at boundaries
                if (currentTime >= maxTime() || currentTime <= 0.0) {
                    playing = false;
                }
            }
        }

        void togglePlayback()
        {
            playing = !playing;
            // If at boundary and playing forward/backward, reset direction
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

        /// Populate EvalContext with current temporal state.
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

        /// Get a display string for current state.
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
