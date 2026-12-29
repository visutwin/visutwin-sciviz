// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A time series component ("timeSeries"): holds a series of volumes, of vector fields, or both,
// and at every update hands the frame in force at its time to the other viz components on its
// entity (isosurface, volumeRender, slice, probe; streamlines, streamSurface, glyphs, particles),
// and the whole series of fields to pathlines and streaklines (with its time, for the latter). A series of data sets goes to the entity's dataSet. Following the latest frame, they track a simulation as
// it publishes; otherwise the time is set, or played.
//
#pragma once

#include <cmath>
#include <cstdint>
#include <memory>

#include "framework/script/script.h"

#include "parkable.h"

#include "../temporal/timeSeries.h"
#include "../types/dataSet.h"
#include "../types/vectorField3d.h"
#include "../volume.h"

namespace visutwin::canvas
{
    class Material;
}

namespace vis
{
    class TimeSeriesSource : public visutwin::canvas::Script, public detail_components::Parkable
    {
    public:
        SCRIPT_NAME("timeSeries")

        using Volumes = TimeSeries<Volume3D>;
        using Fields = TimeSeries<VectorField3D>;
        using DataSets = TimeSeries<DataSet>;

        /// Null stops handing volumes out; what the components hold stays.
        void setVolumes(std::shared_ptr<Volumes> series) { _volumes = std::move(series); }
        [[nodiscard]] const std::shared_ptr<Volumes>& volumes() const { return _volumes; }
        void setFields(std::shared_ptr<Fields> series) { _fields = std::move(series); }
        [[nodiscard]] const std::shared_ptr<Fields>& fields() const { return _fields; }
        /// Handed to the entity's dataSet component, which picks the arrays.
        void setDataSets(std::shared_ptr<DataSets> series) { _dataSets = std::move(series); }
        [[nodiscard]] const std::shared_ptr<DataSets>& dataSets() const { return _dataSets; }

        /// The time shown stays at the series' end as it grows.
        [[nodiscard]] bool followLatest() const { return _followLatest; }
        void setFollowLatest(const bool value) { _followLatest = value; }
        /// The time shown; setting it stops following the latest.
        [[nodiscard]] float time() const { return static_cast<float>(_time); }
        void setTime(float value);
        /// The time advances by `speed` a second (not while following the latest).
        [[nodiscard]] bool playing() const { return _playing; }
        void setPlaying(const bool value) { _playing = value; }
        [[nodiscard]] float speed() const { return _speed; }
        void setSpeed(const float value) { if (std::isfinite(value)) _speed = value; }
        /// Between two frames, their samples are mixed for the time shown (where they are sampled
        /// alike), so playing flows where it would step. Each new time makes and uploads a frame
        /// of its own; pathlines take the series as it is either way.
        [[nodiscard]] bool interpolate() const { return _interpolate; }
        void setInterpolate(const bool value) { _interpolate = value; }
        /// At an end, playing starts again from the other; off, it stops there.
        [[nodiscard]] bool loop() const { return _loop; }
        void setLoop(const bool value) { _loop = value; }

        /// Over all the series; 0 with no frames.
        [[nodiscard]] float timeMin() const { return static_cast<float>(_timeMin); }
        [[nodiscard]] float timeMax() const { return static_cast<float>(_timeMax); }
        /// Of the volumes, else of the fields, else of the data sets.
        [[nodiscard]] int frameCount() const { return _frameCount; }
        /// The frame handed out: its place in the series (-1 for none) and its time.
        [[nodiscard]] int frameIndex() const { return _frameIndex; }
        [[nodiscard]] float frameTime() const { return static_cast<float>(_frameTime); }

        // What the property table's removal asks of a viz component: this one draws nothing.
        [[nodiscard]] bool ownsRenderComponent() const { return false; }
        [[nodiscard]] const visutwin::canvas::Material* drawnMaterial() const { return nullptr; }

        /// Takes the series as they are now and hands the frames out, the time not advanced.
        void refresh();
        void initialize() override;
        void update(float dt) override;

    private:
        std::shared_ptr<Volumes> _volumes;
        std::shared_ptr<Fields> _fields;
        std::shared_ptr<DataSets> _dataSets;
        bool _followLatest = true;
        bool _interpolate = false;
        bool _playing = false;
        bool _loop = true;
        float _speed = 1.0f;
        double _time = 0.0;

        double _timeMin = 0.0, _timeMax = 0.0, _frameTime = 0.0;
        int _frameCount = 0, _frameIndex = -1;

        // The last frame mixed of each kind, kept while the time stays.
        template <class T>
        struct Mixed
        {
            const T* a = nullptr;
            const T* b = nullptr;
            float alpha = 0.0f;
            std::shared_ptr<const T> data;
        };
        /// The frames around the time; `to` is null on a frame or when not interpolating.
        template <class T>
        struct Between
        {
            std::shared_ptr<const T> from, to;
            float alpha = 0.0f;
        };
        template <class T>
        Between<T> between(const TimeSeries<T>& series);
        /// The frame after the one in force, while playing.
        [[nodiscard]] std::shared_ptr<const Volume3D> comingVolume() const;
        /// The two mixed on the CPU, for what cannot mix them itself.
        template <class T>
        std::shared_ptr<const T> mixedOf(const Between<T>& pair, Mixed<T>& mixed);
        Mixed<Volume3D> _mixedVolume;
        Mixed<VectorField3D> _mixedField;
    };
}
