// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The viz C API over the engine C API. Handles resolve via vt_engine_native (which checks the
// thread), errors go through vt_set_error, per-engine state is dropped by a vt_engine_on_destroy
// callback, and no exception crosses the boundary.
//
#include "visutwin/viz.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>

#include "core/math/matrix4.h"
#include "core/math/vector3.h"
#include "framework/components/script/scriptComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/entityId.h"

#include "viz/components/backgroundReads.h"
#include "viz/components/isosurface.h"
#include "viz/components/particles.h"
#include "viz/components/pathlines.h"
#include "viz/components/streaklines.h"
#include "viz/components/glyphs.h"
#include "viz/components/probe.h"
#include "viz/components/timeSeriesSource.h"
#include "viz/components/dataSetSource.h"
#include "viz/components/derivedField.h"
#include "viz/components/originPlacement.h"
#include "viz/components/hyperstreamlines.h"
#include "viz/components/slice.h"
#include "viz/components/unstructuredGrid.h"
#include "viz/components/streamSurface.h"
#include "viz/components/streamlines.h"
#include "viz/components/volumeRender.h"
#include "viz/algorithms/lic3d.h"
#include "viz/algorithms/resampleGrid3d.h"
#include "viz/components/vizTypes.h"
#include "viz/data/transferFunctionPresets.h"
#include "viz/io/volumeFiles.h"
#include "viz/io/vtkLegacy.h"
#include "viz/io/vtkXml.h"
#include "viz/loaders/pvmLoader.h"
#ifdef VTV_HAS_NETCDF
#include "viz/io/netcdfFiles.h"
#endif
#include "viz/volume.h"

using namespace visutwin::canvas;

namespace
{
    // One engine's objects by id: the caller's references.
    struct EngineVolumes
    {
        std::unordered_map<vtv_volume, std::shared_ptr<vis::Volume3D>> volumes;
        std::unordered_map<vtv_vector_field, std::shared_ptr<vis::VectorField3D>> fields;
        std::unordered_map<vtv_selection, std::shared_ptr<vis::Selection>> selections;
        std::unordered_map<vtv_tensor_field, std::shared_ptr<vis::TensorField3D>> tensors;
        struct Grid
        {
            std::shared_ptr<vis::UnstructuredScalarField3D> field;
            std::string quantity, unit;     // what a file said the scalars are
        };
        std::unordered_map<vtv_unstructured_grid, Grid> grids;
        struct Series
        {
            std::shared_ptr<vis::TimeSeries<vis::Volume3D>> volumes;
            std::shared_ptr<vis::TimeSeries<vis::VectorField3D>> fields;
            std::shared_ptr<vis::TimeSeries<vis::DataSet>> dataSets;
        };
        std::unordered_map<vtv_time_series, Series> series;
        std::unordered_map<vtv_dataset, std::shared_ptr<vis::DataSet>> dataSets;
#ifdef VTV_HAS_NETCDF
        struct NetcdfFile
        {
            std::string path;
            std::shared_ptr<const vis::io::NetcdfContents> contents;
            /// The selections read ahead, their steps left out.
            struct Steps
            {
                vis::io::NetcdfSelection select;
                std::unique_ptr<vis::io::NetcdfSteps> steps;
            };
            std::shared_ptr<std::vector<Steps>> steps = std::make_shared<std::vector<Steps>>();
        };
        std::unordered_map<vtv_netcdf, NetcdfFile> netcdfFiles;
#endif
    };

    // Per engine; entries are only touched from their engine's thread, but the map is shared.
    std::mutex enginesMutex;
    std::unordered_map<vt_engine*, EngineVolumes> engines;
    // Ids unique across volumes and vector fields in the process, never reused.
    std::atomic<vtv_volume> nextVolume{1};

    vt_status fail(const vt_status status, const std::string& message)
    {
        return vt_set_error(status, message.c_str());
    }

    template <class Body>
    vt_status guarded(Body&& body)
    {
        vt_set_error(VT_OK, nullptr);
        try {
            return body();
        } catch (const std::exception& exception) {
            return fail(VT_ERROR_INTERNAL, std::string("viz error: ") + exception.what());
        } catch (...) {
            return fail(VT_ERROR_INTERNAL, "viz error");
        }
    }

    void onEngineDestroyed(vt_engine* engine, void* /*user*/)
    {
        const std::lock_guard lock(enginesMutex);
        engines.erase(engine);
    }

    // The engine (handle and thread checked by the engine library), or a status.
    vt_status nativeEngine(vt_engine* engine, Engine*& out)
    {
        void* native = nullptr;
        if (const vt_status status = vt_engine_native(engine, &native); status != VT_OK) {
            return status;
        }
        out = static_cast<Engine*>(native);
        return VT_OK;
    }

    // Registers the destroy callback the first time.
    vt_status volumesOf(vt_engine* engine, EngineVolumes*& out)
    {
        Engine* native = nullptr;
        if (const vt_status status = nativeEngine(engine, native); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        auto [it, added] = engines.try_emplace(engine);
        if (added) {
            if (const vt_status status = vt_engine_on_destroy(engine, onEngineDestroyed, nullptr); status != VT_OK) {
                engines.erase(it);
                return status;
            }
        }
        out = &it->second;
        return VT_OK;
    }

    // Unit box when both corners are zero; a status when the box is empty.
    vt_status domainFrom(const vt_vec3& lo, const vt_vec3& hi, vis::Domain3D& out, const char* what)
    {
        vis::Domain3D domain{{lo.x, lo.y, lo.z}, {hi.x, hi.y, hi.z}};
        if (domain.min == vis::Vec3f{0.0f, 0.0f, 0.0f} && domain.max == vis::Vec3f{0.0f, 0.0f, 0.0f}) {
            domain = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        }
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(domain.min[axis]) || !std::isfinite(domain.max[axis]) ||
                !(domain.max[axis] > domain.min[axis])) {
                return fail(VT_ERROR_INVALID_ARGUMENT,
                    std::string("the ") + what + "'s domain_max must be above domain_min on every axis");
            }
        }
        out = domain;
        return VT_OK;
    }

    vt_status volumeFrom(const vtv_volume_desc* desc, vis::Volume3D& out)
    {
        if (!desc) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no volume desc");
        }
        if (desc->size < sizeof(vtv_volume_desc)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_volume_desc.size is " + std::to_string(desc->size) +
                ", less than this library's " + std::to_string(sizeof(vtv_volume_desc)));
        }
        uint64_t count = 1;
        for (int axis = 0; axis < 3; ++axis) {
            if (desc->dims[axis] < 1) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "volume dims must each be at least 1");
            }
            count *= static_cast<uint64_t>(desc->dims[axis]);
            if (count > std::numeric_limits<size_t>::max() / sizeof(float)) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "volume dims too large");
            }
        }
        if (!desc->data) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no volume data");
        }
        if (desc->count != count) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "volume data holds " + std::to_string(desc->count) +
                " samples, the dims need " + std::to_string(count));
        }

        vis::Domain3D domain;
        if (const vt_status status = domainFrom(desc->domain_min, desc->domain_max, domain, "volume"); status != VT_OK) {
            return status;
        }

        out.dims = {desc->dims[0], desc->dims[1], desc->dims[2]};
        out.domain = domain;
        for (int axis = 0; axis < 3; ++axis) {
            out.spacing[axis] = (domain.max[axis] - domain.min[axis]) /
                static_cast<float>(std::max(desc->dims[axis] - 1, 1));
        }
        out.data.assign(desc->data, desc->data + count);
        // As vtv_volume_load: non-finite samples are missing (also touches).
        out.markMissing([](const float v) { return !std::isfinite(v); });
        return VT_OK;
    }

    vt_status fieldFrom(const vtv_vector_field_desc* desc, vis::VectorField3D& out)
    {
        if (!desc) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no vector field desc");
        }
        if (desc->size < sizeof(vtv_vector_field_desc)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_vector_field_desc.size is " + std::to_string(desc->size) +
                ", less than this library's " + std::to_string(sizeof(vtv_vector_field_desc)));
        }
        uint64_t count = 1;
        for (int axis = 0; axis < 3; ++axis) {
            if (desc->dims[axis] < 1) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "vector field dims must each be at least 1");
            }
            count *= static_cast<uint64_t>(desc->dims[axis]);
            if (count > std::numeric_limits<size_t>::max() / (3 * sizeof(float))) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "vector field dims too large");
            }
        }
        if (!desc->data) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no vector field data");
        }
        if (desc->count != 3 * count) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vector field data holds " + std::to_string(desc->count) +
                " floats, the dims need " + std::to_string(3 * count) + " (three per sample)");
        }
        vis::Domain3D domain;
        if (const vt_status status = domainFrom(desc->domain_min, desc->domain_max, domain, "vector field");
            status != VT_OK) {
            return status;
        }
        out.dims = {desc->dims[0], desc->dims[1], desc->dims[2]};
        out.domain = domain;
        out.values.resize(static_cast<size_t>(count));
        for (size_t i = 0; i < static_cast<size_t>(count); ++i) {
            out.values[i] = {desc->data[3 * i], desc->data[3 * i + 1], desc->data[3 * i + 2]};
        }
        out.touch();
        return VT_OK;
    }

    // Ids are unique across volumes and vector fields. The pointers are into the object `keep` holds.
    vt_status quantityOf(vt_engine* engine, const uint64_t data, std::shared_ptr<void>& keep, std::string*& quantity,
        std::string*& unit)
    {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (const auto it = volumes->volumes.find(data); it != volumes->volumes.end()) {
            keep = it->second;
            quantity = &it->second->quantity;
            unit = &it->second->unit;
            return VT_OK;
        }
        if (const auto it = volumes->fields.find(data); it != volumes->fields.end()) {
            keep = it->second;
            quantity = &it->second->quantity;
            unit = &it->second->unit;
            return VT_OK;
        }
        return fail(VT_ERROR_NOT_FOUND, "no volume or vector field " + std::to_string(data) + " in this engine");
    }

    // Engine-library two-call pattern: a null buffer only reports the length.
    vt_status writeString(const std::string& text, char* buffer, const size_t capacity, size_t* length)
    {
        if (length) {
            *length = text.size();
        }
        if (!buffer) {
            return VT_OK;
        }
        if (capacity == 0) {
            return fail(VT_ERROR_BUFFER_TOO_SMALL, "a buffer of capacity 0");
        }
        const size_t copied = std::min(text.size(), capacity - 1);
        std::memcpy(buffer, text.data(), copied);
        buffer[copied] = '\0';
        if (copied < text.size()) {
            return fail(VT_ERROR_BUFFER_TOO_SMALL, "the text needs " + std::to_string(text.size() + 1) + " bytes");
        }
        return VT_OK;
    }

    bool isNetcdf(const std::string& extension)
    {
        return extension == ".nc" || extension == ".nc4" || extension == ".cdf" || extension == ".h5" || extension == ".hdf5";
    }

#ifdef VTV_HAS_NETCDF
    vt_status netcdfOf(vt_engine* engine, const vtv_netcdf file, EngineVolumes*& volumes, EngineVolumes::NetcdfFile& out)
    {
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        const auto it = volumes->netcdfFiles.find(file);
        if (it == volumes->netcdfFiles.end()) {
            return fail(VT_ERROR_NOT_FOUND, "no NetCDF file " + std::to_string(file) + " in this engine");
        }
        out = it->second;
        return VT_OK;
    }

    vt_status netcdfVariableOf(vt_engine* engine, const vtv_netcdf file, const size_t variable, EngineVolumes::NetcdfFile& keep,
        const vis::io::NetcdfVariable*& out)
    {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = netcdfOf(engine, file, volumes, keep); status != VT_OK) {
            return status;
        }
        const auto& variables = keep.contents->variables;
        if (variable >= variables.size()) {
            return fail(VT_ERROR_NOT_FOUND, keep.path + " has " + std::to_string(variables.size()) + " variables, no variable " +
                std::to_string(variable));
        }
        out = &variables[variable];
        return VT_OK;
    }

    vt_status netcdfSelectionFrom(const vtv_netcdf_read_desc* desc, vis::io::NetcdfSelection& out)
    {
        if (!desc) {
            return VT_OK;
        }
        constexpr size_t kFirstSize = offsetof(vtv_netcdf_read_desc, max_samples);   // as of 0.12
        if (desc->size < kFirstSize) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_netcdf_read_desc.size is " + std::to_string(desc->size) +
                ", less than " + std::to_string(kFirstSize));
        }
        if (desc->index_count > 0 && (!desc->index_dimensions || !desc->indices)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "index_count without index_dimensions or indices");
        }
        if (desc->variable) out.variable = desc->variable;
        out.step = static_cast<size_t>(desc->step);
        out.coordinates = desc->sample_numbers == 0;
        if (desc->size >= offsetof(vtv_netcdf_read_desc, read_ahead)) out.maxSamples = static_cast<size_t>(desc->max_samples);
        if (desc->size >= offsetof(vtv_netcdf_read_desc, keep_bytes) + sizeof(desc->keep_bytes) && desc->keep_bytes != 0) {
            out.keepBytes = static_cast<size_t>(desc->keep_bytes);
        }
        for (size_t i = 0; i < desc->index_count; ++i) {
            if (!desc->index_dimensions[i]) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "index_dimensions[" + std::to_string(i) + "] is NULL");
            }
            out.at[desc->index_dimensions[i]] = static_cast<size_t>(desc->indices[i]);
        }
        return VT_OK;
    }

    bool readsAhead(const vtv_netcdf_read_desc* desc)
    {
        return desc && desc->size >= offsetof(vtv_netcdf_read_desc, read_ahead) + sizeof(desc->read_ahead) && desc->read_ahead != 0;
    }

    /// The steps read ahead of a selection; null when none are yet.
    vis::io::NetcdfSteps* netcdfStepsOf(const EngineVolumes::NetcdfFile& file, const vis::io::NetcdfSelection& select)
    {
        for (const auto& s : *file.steps) {
            if (s.select.variable == select.variable && s.select.at == select.at && s.select.coordinates == select.coordinates &&
                s.select.maxSamples == select.maxSamples && s.select.keepBytes == select.keepBytes) return s.steps.get();
        }
        return nullptr;
    }

    vt_status netcdfDescriptionOf(vt_engine* engine, const vtv_netcdf file, const vtv_netcdf_read_desc* desc,
        std::shared_ptr<vis::io::NetcdfData>& out)
    {
        EngineVolumes* volumes = nullptr;
        EngineVolumes::NetcdfFile source;
        if (const vt_status status = netcdfOf(engine, file, volumes, source); status != VT_OK) {
            return status;
        }
        vis::io::NetcdfSelection select;
        if (const vt_status status = netcdfSelectionFrom(desc, select); status != VT_OK) {
            return status;
        }
        auto r = vis::io::readNetcdfDescription(source.path, select);
        if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
        out = r.value;
        return VT_OK;
    }
#else
    vt_status noNetcdf()
    {
        return fail(VT_ERROR_UNSUPPORTED, "this library was built without NetCDF and HDF5 (VISUTWIN_VIZ_NETCDF)");
    }
#endif

    vt_status selectionOf(vt_engine* engine, const vtv_selection selection, std::shared_ptr<vis::Selection>& out)
    {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        const auto it = volumes->selections.find(selection);
        if (it == volumes->selections.end()) {
            return fail(VT_ERROR_NOT_FOUND, "no selection " + std::to_string(selection) + " in this engine");
        }
        out = it->second;
        return VT_OK;
    }

    vt_status entityOf(vt_engine* engine, const vt_entity entity, Entity*& out)
    {
        Engine* native = nullptr;
        if (const vt_status status = nativeEngine(engine, native); status != VT_OK) {
            return status;
        }
        out = native->entityById(EntityId{entity});
        if (!out) {
            return fail(VT_ERROR_NOT_FOUND, "no entity " + std::to_string(entity) + " in this engine");
        }
        return VT_OK;
    }

    vis::Streamlines* streamlinesOf(Entity& entity)
    {
        auto* scripts = entity.script();
        return scripts ? dynamic_cast<vis::Streamlines*>(scripts->get(vis::Streamlines::scriptName())) : nullptr;
    }

    template <class S>
    S* viz(Entity& entity)
    {
        auto* scripts = entity.script();
        return scripts ? dynamic_cast<S*>(scripts->get(S::scriptName())) : nullptr;
    }

    // Streaklines are pathlines released over time: the same series, seeds and colours.
    vis::Pathlines* pathsOf(Entity& entity)
    {
        if (auto* paths = viz<vis::Pathlines>(entity)) return paths;
        return viz<vis::Streaklines>(entity);
    }

    // The streaklines pathsOf() passed over, on an entity with both: setters reach them too.
    vis::Streaklines* alsoStreaks(Entity& entity, const vis::Pathlines* paths)
    {
        auto* streaks = viz<vis::Streaklines>(entity);
        return streaks && streaks != paths ? streaks : nullptr;
    }

    // 0 means none.
    vt_status fieldOf(EngineVolumes& volumes, const vtv_vector_field field, std::shared_ptr<vis::VectorField3D>& out)
    {
        out.reset();
        if (field == 0) {
            return VT_OK;
        }
        const std::lock_guard lock(enginesMutex);
        const auto it = volumes.fields.find(field);
        if (it == volumes.fields.end()) {
            return fail(VT_ERROR_NOT_FOUND, "no vector field " + std::to_string(field) + " in this engine");
        }
        out = it->second;
        return VT_OK;
    }

    vis::Isosurface* isosurfaceOf(Entity& entity)
    {
        auto* scripts = entity.script();
        return scripts ? dynamic_cast<vis::Isosurface*>(scripts->get(vis::Isosurface::scriptName())) : nullptr;
    }
}

uint32_t vtv_api_version(void)
{
    return (static_cast<uint32_t>(VTV_API_VERSION_MAJOR) << 16) | VTV_API_VERSION_MINOR;
}

vt_status vtv_register_types(void)
{
    return guarded([]() -> vt_status {
        vis::registerVizTypes();
        return VT_OK;
    });
}

vt_status vtv_volume_create(vt_engine* engine, const vtv_volume_desc* desc, vtv_volume* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        auto volume = std::make_shared<vis::Volume3D>();
        if (const vt_status status = volumeFrom(desc, *volume); status != VT_OK) {
            return status;
        }
        const vtv_volume id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->volumes.emplace(id, std::move(volume));
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_volume_update(vt_engine* engine, const vtv_volume volume, const vtv_volume_desc* desc)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        std::shared_ptr<vis::Volume3D> target;
        {
            const std::lock_guard lock(enginesMutex);
            if (const auto it = volumes->volumes.find(volume); it != volumes->volumes.end()) {
                target = it->second;
            }
        }
        if (!target) {
            return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
        }
        // Decoded aside first, so a refused desc leaves the volume unchanged.
        vis::Volume3D replacement;
        if (const vt_status status = volumeFrom(desc, replacement); status != VT_OK) {
            return status;
        }
        vis::waitForBackgroundReads(target.get());
        // In place, so isosurfaces holding this object see the new version and re-extract.
        // Quantity, unit and axes are not the desc's to change.
        replacement.quantity = std::move(target->quantity);
        replacement.unit = std::move(target->unit);
        replacement.axisNames = std::move(target->axisNames);
        replacement.axisUnits = std::move(target->axisUnits);
        replacement.domain.origin = target->domain.origin;   // set by vtv_data_set_origin
        *target = std::move(replacement);
        return VT_OK;
    });
}

vt_status vtv_volume_release(vt_engine* engine, const vtv_volume volume)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (volumes->volumes.erase(volume) == 0) {
            return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_isosurface_set_volume(vt_engine* engine, const vt_entity entity, const vtv_volume volume)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Engine* native = nullptr;
        nativeEngine(engine, native);
        Entity* e = native->entityById(EntityId{entity});
        if (!e) {
            return fail(VT_ERROR_NOT_FOUND, "no entity " + std::to_string(entity) + " in this engine");
        }
        vis::Isosurface* isosurface = isosurfaceOf(*e);
        if (!isosurface) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) +
                " has no isosurface (vt_component_add(engine, entity, \"isosurface\"))");
        }
        std::shared_ptr<vis::Volume3D> source;
        if (volume != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->volumes.find(volume);
            if (it == volumes->volumes.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
            }
            source = it->second;
        }
        isosurface->setVolume(std::move(source));
        return VT_OK;
    });
}

vt_status vtv_entity_set_volume(vt_engine* engine, const vt_entity entity, const vtv_volume volume)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Engine* native = nullptr;
        nativeEngine(engine, native);
        Entity* e = native->entityById(EntityId{entity});
        if (!e) {
            return fail(VT_ERROR_NOT_FOUND, "no entity " + std::to_string(entity) + " in this engine");
        }
        auto* scripts = e->script();
        auto* isosurface = scripts ? dynamic_cast<vis::Isosurface*>(scripts->get(vis::Isosurface::scriptName())) : nullptr;
        auto* render = scripts ? dynamic_cast<vis::VolumeRender*>(scripts->get(vis::VolumeRender::scriptName())) : nullptr;
        auto* slice = viz<vis::Slice>(*e);
        auto* probe = viz<vis::Probe>(*e);
        if (!isosurface && !render && !slice && !probe) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no isosurface, volumeRender, slice or probe");
        }
        std::shared_ptr<vis::Volume3D> source;
        if (volume != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->volumes.find(volume);
            if (it == volumes->volumes.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
            }
            source = it->second;
        }
        if (isosurface) isosurface->setVolume(source);
        if (render) render->setVolume(source);
        if (slice) slice->setVolume(source);
        if (probe) probe->setVolume(source);
        return VT_OK;
    });
}

vt_status vtv_entity_set_blend(vt_engine* engine, const vt_entity entity, const vtv_volume next, const float alpha)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Engine* native = nullptr;
        nativeEngine(engine, native);
        Entity* e = native->entityById(EntityId{entity});
        if (!e) {
            return fail(VT_ERROR_NOT_FOUND, "no entity " + std::to_string(entity) + " in this engine");
        }
        auto* isosurface = viz<vis::Isosurface>(*e);
        auto* render = viz<vis::VolumeRender>(*e);
        auto* slice = viz<vis::Slice>(*e);
        auto* probe = viz<vis::Probe>(*e);
        if (!isosurface && !render && !slice && !probe) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no isosurface, volumeRender, slice or probe");
        }
        if (!std::isfinite(alpha)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "alpha is not a number");
        }
        std::shared_ptr<vis::Volume3D> source;
        if (next != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->volumes.find(next);
            if (it == volumes->volumes.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(next) + " in this engine");
            }
            source = it->second;
        }
        if (render) render->setBlend(source, alpha);
        if (slice) slice->setBlend(source, alpha);
        if (isosurface) isosurface->setBlend(source, alpha);
        if (probe) probe->setBlend(source, alpha);
        return VT_OK;
    });
}

namespace
{
    /// A file's scalars as a uniform volume: its own, or its rectilinear or curvilinear grid's
    /// resampled over the grid's box.
    std::shared_ptr<vis::Volume3D> uniformScalars(const vis::io::VtkData& d)
    {
        std::shared_ptr<vis::Volume3D> v = d.volume;
        if (!v && d.rectilinearScalars) v = vis::resampleToVolume(*d.rectilinearScalars);
        if (!v && d.curvilinearScalars) v = vis::resampleToVolume(*d.curvilinearScalars);
        if (v && v != d.volume) v->quantity = vis::io::detail_vtk::quantityOf(d.scalarName);
        return v;
    }
}

vt_status vtv_volume_load(vt_engine* engine, const char* path, vtv_volume* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!path || !out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no path or no output");
        }
        const std::string file = path;
        if (!std::filesystem::is_regular_file(file)) {
            return fail(VT_ERROR_NOT_FOUND, "no file " + file);
        }
        std::string extension = std::filesystem::path(file).extension().string();
        for (auto& c : extension) c = char(std::tolower(static_cast<unsigned char>(c)));

        std::shared_ptr<vis::Volume3D> volume;
        if (extension == ".nrrd" || extension == ".nhdr") {
            auto r = vis::io::readNrrd(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            volume = r.value;
        } else if (extension == ".dat") {
            auto r = vis::io::readInviwoDat(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            volume = r.value;
        } else if (extension == ".vtk") {
            auto r = vis::io::readVtk(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            volume = uniformScalars(*r.value);
            if (!volume) {
                return fail(VT_ERROR_INVALID_ARGUMENT, file + " holds no scalars on a structured grid (it is " + r.value->dataset + ")");
            }
        } else if (extension == ".vti" || extension == ".vtr" || extension == ".vts") {
            auto r = vis::io::readVtkXml(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            volume = uniformScalars(*r.value);
            if (!volume) {
                return fail(VT_ERROR_INVALID_ARGUMENT, file + " holds no point or cell scalars");
            }
            volume->unit = r.value->scalarUnit;
        } else if (extension == ".pvm") {
            auto r = vis::loadPvm(file);
            if (!r.success || !r.volume) return fail(VT_ERROR_INVALID_ARGUMENT, r.error.empty() ? file + " is not a PVM volume" : r.error);
            volume = r.volume;
            volume->touch();
        } else if (isNetcdf(extension)) {
#ifdef VTV_HAS_NETCDF
            auto r = vis::io::readNetcdf(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            volume = vis::io::asVolume(*r.value);
            if (!volume) return fail(VT_ERROR_INVALID_ARGUMENT, file + ": its grid could not be resampled");
#else
            return noNetcdf();
#endif
        } else {
            return fail(VT_ERROR_INVALID_ARGUMENT, "unknown volume file type '" + extension +
                "' (.nrrd, .nhdr, .dat, .vtk, .vti, .vtr, .vts, .pvm, .nc, .nc4, .cdf, .h5, .hdf5)");
        }
        const vtv_volume id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->volumes.emplace(id, std::move(volume));
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_volume_get_info(vt_engine* engine, const vtv_volume volume, vtv_volume_info* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out || out->size < sizeof(vtv_volume_info)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output, or vtv_volume_info.size too small");
        }
        std::shared_ptr<vis::Volume3D> v;
        {
            const std::lock_guard lock(enginesMutex);
            if (const auto it = volumes->volumes.find(volume); it != volumes->volumes.end()) v = it->second;
        }
        if (!v) {
            return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
        }
        const auto [lo, hi] = v->valueRange();
        uint64_t missing = 0;
        for (const uint8_t m : v->missing) missing += m ? 1 : 0;
        out->dims[0] = v->dims[0];
        out->dims[1] = v->dims[1];
        out->dims[2] = v->dims[2];
        out->domain_min = {v->domain.min[0], v->domain.min[1], v->domain.min[2]};
        out->domain_max = {v->domain.max[0], v->domain.max[1], v->domain.max[2]};
        out->value_min = lo;
        out->value_max = hi;
        out->missing_count = missing;
        return VT_OK;
    });
}

// Vector fields and streamlines

vt_status vtv_vector_field_create(vt_engine* engine, const vtv_vector_field_desc* desc, vtv_vector_field* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        auto field = std::make_shared<vis::VectorField3D>();
        if (const vt_status status = fieldFrom(desc, *field); status != VT_OK) {
            return status;
        }
        const vtv_vector_field id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->fields.emplace(id, std::move(field));
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_vector_field_load(vt_engine* engine, const char* path, vtv_vector_field* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!path || !out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no path or no output");
        }
        const std::string file = path;
        if (!std::filesystem::is_regular_file(file)) {
            return fail(VT_ERROR_NOT_FOUND, "no file " + file);
        }
        std::string extension = std::filesystem::path(file).extension().string();
        for (auto& c : extension) c = char(std::tolower(static_cast<unsigned char>(c)));

        // A file's vectors as a uniform field: its own, or its grid's resampled over the grid's box.
        const auto uniformVectors = [](const vis::io::VtkData& d) {
            std::shared_ptr<vis::VectorField3D> f = d.vectorField;
            if (!f && d.rectilinearVectors) f = vis::resampleToVectorField(*d.rectilinearVectors);
            if (!f && d.curvilinearVectors) f = vis::resampleToVectorField(*d.curvilinearVectors);
            if (f && f != d.vectorField) f->quantity = vis::io::detail_vtk::quantityOf(d.vectorName);
            return f;
        };
        std::shared_ptr<vis::VectorField3D> field;
        if (extension == ".vtk") {
            auto r = vis::io::readVtk(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            field = uniformVectors(*r.value);
            if (!field) {
                return fail(VT_ERROR_INVALID_ARGUMENT, file + " holds no vectors on a structured grid (it is " + r.value->dataset + ")");
            }
        } else if (extension == ".vti" || extension == ".vtr" || extension == ".vts") {
            auto r = vis::io::readVtkXml(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            field = uniformVectors(*r.value);
            if (!field) {
                return fail(VT_ERROR_INVALID_ARGUMENT, file + " holds no point or cell vectors");
            }
            field->unit = r.value->vectorUnit;
        } else if (isNetcdf(extension)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "name a NetCDF or HDF5 file's components: vtv_netcdf_read_vector_field");
        } else {
            return fail(VT_ERROR_INVALID_ARGUMENT, "unknown vector field file type '" + extension + "' (.vtk, .vti, .vtr, .vts)");
        }
        field->touch();
        const vtv_vector_field id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->fields.emplace(id, std::move(field));
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_netcdf_open(vt_engine* engine, const char* path, vtv_netcdf* out)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!path || !out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no path or no output");
        }
        if (!std::filesystem::is_regular_file(path)) {
            return fail(VT_ERROR_NOT_FOUND, std::string("no file ") + path);
        }
        auto r = vis::io::readNetcdfContents(path);
        if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
        // Absolute: the program may change its working directory between reads.
        EngineVolumes::NetcdfFile opened{std::filesystem::absolute(path).string(), r.value};
        const uint64_t id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->netcdfFiles.emplace(id, std::move(opened));
        *out = id;
        return VT_OK;
    });
#else
    (void)engine; (void)path; (void)out;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_release(vt_engine* engine, const vtv_netcdf file)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        EngineVolumes::NetcdfFile gone;     // may wait for a step being read, outside the lock
        const std::lock_guard lock(enginesMutex);
        const auto it = volumes->netcdfFiles.find(file);
        if (it == volumes->netcdfFiles.end()) {
            return fail(VT_ERROR_NOT_FOUND, "no NetCDF file " + std::to_string(file) + " in this engine");
        }
        gone = std::move(it->second);
        volumes->netcdfFiles.erase(it);
        return VT_OK;
    });
#else
    (void)engine; (void)file;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_get_info(vt_engine* engine, const vtv_netcdf file, vtv_netcdf_info* out)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        EngineVolumes::NetcdfFile source;
        if (const vt_status status = netcdfOf(engine, file, volumes, source); status != VT_OK) {
            return status;
        }
        if (!out || out->size < sizeof(vtv_netcdf_info)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output, or its size is not set");
        }
        const auto& variables = source.contents->variables;
        out->variable_count = variables.size();
        out->default_variable = -1;
        for (size_t i = 0; i < variables.size(); ++i) {
            if (variables[i].name == source.contents->defaultVariable) out->default_variable = static_cast<int32_t>(i);
        }
        return VT_OK;
    });
#else
    (void)engine; (void)file; (void)out;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_get_variable_info(vt_engine* engine, const vtv_netcdf file, const size_t variable,
    vtv_netcdf_variable_info* out)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes::NetcdfFile keep;
        const vis::io::NetcdfVariable* v = nullptr;
        if (const vt_status status = netcdfVariableOf(engine, file, variable, keep, v); status != VT_OK) {
            return status;
        }
        if (!out || out->size < sizeof(vtv_netcdf_variable_info)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output, or its size is not set");
        }
        out->dimension_count = static_cast<int32_t>(v->dims.size());
        out->is_field = v->field ? 1 : 0;
        out->is_helper = v->helper ? 1 : 0;
        return VT_OK;
    });
#else
    (void)engine; (void)file; (void)variable; (void)out;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_get_variable_text(vt_engine* engine, const vtv_netcdf file, const size_t variable, const vtv_netcdf_text what, char* buffer,
    const size_t capacity, size_t* length)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes::NetcdfFile keep;
        const vis::io::NetcdfVariable* v = nullptr;
        if (const vt_status status = netcdfVariableOf(engine, file, variable, keep, v); status != VT_OK) {
            return status;
        }
        switch (what) {
        case VTV_NETCDF_NAME: return writeString(v->name, buffer, capacity, length);
        case VTV_NETCDF_DESCRIPTION: return writeString(v->description, buffer, capacity, length);
        case VTV_NETCDF_UNIT: return writeString(v->unit, buffer, capacity, length);
        }
        return fail(VT_ERROR_INVALID_ARGUMENT, "no such text of a variable");
    });
#else
    (void)engine; (void)file; (void)variable; (void)what; (void)buffer; (void)capacity; (void)length;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_get_dimension(vt_engine* engine, const vtv_netcdf file, const size_t variable, const size_t dimension,
    uint64_t* samples, char* buffer, const size_t capacity, size_t* length)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes::NetcdfFile keep;
        const vis::io::NetcdfVariable* v = nullptr;
        if (const vt_status status = netcdfVariableOf(engine, file, variable, keep, v); status != VT_OK) {
            return status;
        }
        if (dimension >= v->dims.size()) {
            return fail(VT_ERROR_NOT_FOUND, "'" + v->name + "' has " + std::to_string(v->dims.size()) + " dimensions, no dimension " +
                std::to_string(dimension));
        }
        if (samples) *samples = v->shape[dimension];
        return writeString(v->dims[dimension], buffer, capacity, length);
    });
#else
    (void)engine; (void)file; (void)variable; (void)dimension; (void)samples; (void)buffer; (void)capacity; (void)length;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_read_volume(vt_engine* engine, const vtv_netcdf file, const vtv_netcdf_read_desc* desc,
    vtv_volume* out)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        EngineVolumes::NetcdfFile source;
        if (const vt_status status = netcdfOf(engine, file, volumes, source); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        vis::io::NetcdfSelection select;
        if (const vt_status status = netcdfSelectionFrom(desc, select); status != VT_OK) {
            return status;
        }
        vis::io::Result<vis::io::NetcdfData> r;
        if (readsAhead(desc)) {
            vis::io::NetcdfSteps* steps = netcdfStepsOf(source, select);
            if (!steps) {
                auto made = std::make_unique<vis::io::NetcdfSteps>(source.path, select);
                r = made->read(select.step);
                if (r) source.steps->push_back({select, std::move(made)});
            } else {
                r = steps->read(select.step);
            }
        } else {
            r = vis::io::readNetcdf(source.path, select);
        }
        if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
        auto volume = vis::io::asVolume(*r.value);
        if (!volume) return fail(VT_ERROR_INVALID_ARGUMENT, source.path + ": its grid could not be resampled");
        const uint64_t id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->volumes.emplace(id, std::move(volume));
        *out = id;
        return VT_OK;
    });
#else
    (void)engine; (void)file; (void)desc; (void)out;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_step_ready(vt_engine* engine, const vtv_netcdf file, const vtv_netcdf_read_desc* desc, int32_t* ready)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        EngineVolumes::NetcdfFile source;
        if (const vt_status status = netcdfOf(engine, file, volumes, source); status != VT_OK) {
            return status;
        }
        if (!ready) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        vis::io::NetcdfSelection select;
        if (const vt_status status = netcdfSelectionFrom(desc, select); status != VT_OK) {
            return status;
        }
        const vis::io::NetcdfSteps* steps = readsAhead(desc) ? netcdfStepsOf(source, select) : nullptr;
        *ready = steps && steps->ready(select.step) ? 1 : 0;
        return VT_OK;
    });
#else
    (void)engine; (void)file; (void)desc; (void)ready;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_read_vector_field(vt_engine* engine, const vtv_netcdf file, const char* x, const char* y,
    const char* z, const vtv_netcdf_read_desc* desc, vtv_vector_field* out)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        EngineVolumes::NetcdfFile source;
        if (const vt_status status = netcdfOf(engine, file, volumes, source); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        if (!x) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no variable is named for the x component");
        }
        vis::io::NetcdfSelection select;
        if (const vt_status status = netcdfSelectionFrom(desc, select); status != VT_OK) {
            return status;
        }
        auto r = vis::io::readNetcdfVectors(source.path, {x, y ? y : "", z ? z : ""}, select);
        if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
        auto field = vis::io::asVectorField(*r.value);
        if (!field) return fail(VT_ERROR_INVALID_ARGUMENT, source.path + ": its grid could not be resampled");
        const uint64_t id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->fields.emplace(id, std::move(field));
        *out = id;
        return VT_OK;
    });
#else
    (void)engine; (void)file; (void)x; (void)y; (void)z; (void)desc; (void)out;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_get_times(vt_engine* engine, const vtv_netcdf file, const vtv_netcdf_read_desc* desc,
    double* times, const size_t capacity, size_t* count)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        std::shared_ptr<vis::io::NetcdfData> d;
        if (const vt_status status = netcdfDescriptionOf(engine, file, desc, d); status != VT_OK) {
            return status;
        }
        if (count) *count = d->times.size();
        if (times) std::copy_n(d->times.begin(), std::min(capacity, d->times.size()), times);
        return VT_OK;
    });
#else
    (void)engine; (void)file; (void)desc; (void)times; (void)capacity; (void)count;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_get_time_unit(vt_engine* engine, const vtv_netcdf file, const vtv_netcdf_read_desc* desc, char* buffer,
    const size_t capacity, size_t* length)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        std::shared_ptr<vis::io::NetcdfData> d;
        if (const vt_status status = netcdfDescriptionOf(engine, file, desc, d); status != VT_OK) {
            return status;
        }
        return writeString(d->timeUnit, buffer, capacity, length);
    });
#else
    (void)engine; (void)file; (void)desc; (void)buffer; (void)capacity; (void)length;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_netcdf_get_z_down(vt_engine* engine, const vtv_netcdf file, const vtv_netcdf_read_desc* desc, int32_t* out)
{
#ifdef VTV_HAS_NETCDF
    return guarded([&]() -> vt_status {
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        std::shared_ptr<vis::io::NetcdfData> d;
        if (const vt_status status = netcdfDescriptionOf(engine, file, desc, d); status != VT_OK) {
            return status;
        }
        *out = d->zDown ? 1 : 0;
        return VT_OK;
    });
#else
    (void)engine; (void)file; (void)desc; (void)out;
    return guarded([] { return noNetcdf(); });
#endif
}

vt_status vtv_vector_field_update(vt_engine* engine, const vtv_vector_field field, const vtv_vector_field_desc* desc)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        std::shared_ptr<vis::VectorField3D> target;
        {
            const std::lock_guard lock(enginesMutex);
            if (const auto it = volumes->fields.find(field); it != volumes->fields.end()) {
                target = it->second;
            }
        }
        if (!target) {
            return fail(VT_ERROR_NOT_FOUND, "no vector field " + std::to_string(field) + " in this engine");
        }
        // Decoded aside, then replaced in place with a new version so the streamlines retrace.
        vis::VectorField3D replacement;
        if (const vt_status status = fieldFrom(desc, replacement); status != VT_OK) {
            return status;
        }
        vis::waitForBackgroundReads(target.get());
        replacement.quantity = std::move(target->quantity);   // not the desc's to say: they stay
        replacement.unit = std::move(target->unit);
        replacement.axisNames = std::move(target->axisNames);
        replacement.axisUnits = std::move(target->axisUnits);
        replacement.domain.origin = target->domain.origin;   // set by vtv_data_set_origin
        *target = std::move(replacement);
        return VT_OK;
    });
}

vt_status vtv_vector_field_release(vt_engine* engine, const vtv_vector_field field)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (volumes->fields.erase(field) == 0) {
            return fail(VT_ERROR_NOT_FOUND, "no vector field " + std::to_string(field) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_streamlines_set_field(vt_engine* engine, const vt_entity entity, const vtv_vector_field field)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        vis::Streamlines* lines = streamlinesOf(*e);
        if (!lines) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) +
                " has no streamlines (vt_component_add(engine, entity, \"streamlines\"))");
        }
        std::shared_ptr<vis::VectorField3D> source;
        if (field != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->fields.find(field);
            if (it == volumes->fields.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no vector field " + std::to_string(field) + " in this engine");
            }
            source = it->second;
        }
        lines->setField(std::move(source));
        return VT_OK;
    });
}

vt_status vtv_streamlines_set_seeds(vt_engine* engine, const vt_entity entity, const vt_vec3* seeds, const size_t count)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        vis::Streamlines* lines = streamlinesOf(*e);
        if (!lines) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no streamlines");
        }
        if (count > 0 && !seeds) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no seeds");
        }
        std::vector<vis::Vec3f> points;
        points.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(seeds[i].x) || !std::isfinite(seeds[i].y) || !std::isfinite(seeds[i].z)) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "seed " + std::to_string(i) + " is not a finite point");
            }
            points.push_back({seeds[i].x, seeds[i].y, seeds[i].z});
        }
        lines->setSeeds(std::move(points));
        return VT_OK;
    });
}

// Pathlines, stream surfaces and seeds

vt_status vtv_entity_set_vector_field(vt_engine* engine, const vt_entity entity, const vtv_vector_field field)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::Streamlines>(*e);
        auto* surface = viz<vis::StreamSurfaceComponent>(*e);
        auto* glyphs = viz<vis::Glyphs>(*e);
        auto* probe = viz<vis::Probe>(*e);
        auto* derived = viz<vis::DerivedField>(*e);
        auto* particles = viz<vis::Particles>(*e);
        auto* slice = viz<vis::Slice>(*e);
        auto* iso = viz<vis::Isosurface>(*e);
        if (!lines && !surface && !glyphs && !probe && !derived && !particles && !slice && !iso) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no streamlines, streamSurface, glyphs, probe, derivedField, particles, slice or isosurface" +
                (pathsOf(*e) ? " (pathlines and streaklines take a series: vtv_pathlines_set_fields)" : ""));
        }
        std::shared_ptr<vis::VectorField3D> source;
        if (const vt_status status = fieldOf(*volumes, field, source); status != VT_OK) {
            return status;
        }
        if (lines) lines->setField(source);
        if (surface) surface->setField(source);
        if (glyphs) glyphs->setField(source);
        if (probe) probe->setField(source);
        if (derived) derived->setField(source);
        if (particles) particles->setField(source);
        if (slice) slice->setLicField(source);
        if (iso) iso->setLicField(source);
        return VT_OK;
    });
}

vt_status vtv_derived_field_compute(vt_engine* engine, const vt_entity entity)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* derived = viz<vis::DerivedField>(*e);
        if (!derived) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no derivedField");
        }
        derived->computeNow();
        return VT_OK;
    });
}

vt_status vtv_entity_compute_surfaces(vt_engine* engine, const vt_entity entity)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* surface = viz<vis::Isosurface>(*e);
        auto* grid = viz<vis::UnstructuredGrid>(*e);
        if (!surface && !grid) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no isosurface or unstructuredGrid");
        }
        if (surface) surface->computeNow();
        if (grid) grid->computeNow();
        return VT_OK;
    });
}

vt_status vtv_isosurface_compute_lic(vt_engine* engine, const vt_entity entity)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* surface = viz<vis::Isosurface>(*e);
        if (!surface) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no isosurface");
        }
        surface->computeLicNow();
        return VT_OK;
    });
}

vt_status vtv_particles_reset(vt_engine* engine, const vt_entity entity)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* particles = viz<vis::Particles>(*e);
        if (!particles) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no particles");
        }
        particles->reset();
        return VT_OK;
    });
}

vt_status vtv_particles_step(vt_engine* engine, const vt_entity entity, const float field_time)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* particles = viz<vis::Particles>(*e);
        if (!particles) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no particles");
        }
        if (!std::isfinite(field_time) || field_time < 0.0f) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "a step is a finite time of 0 or more");
        }
        particles->step(field_time);
        return VT_OK;
    });
}

vt_status vtv_derived_field_get_volume(vt_engine* engine, const vt_entity entity, vtv_volume* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* derived = viz<vis::DerivedField>(*e);
        if (!derived) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no derivedField");
        }
        if (!derived->volume()) {
            return fail(VT_ERROR_NOT_FOUND, "entity " + std::to_string(entity) + "'s derivedField has no result yet");
        }
        // A copy: the caller may update it, and the component replaces its own.
        auto volume = std::make_shared<vis::Volume3D>(*derived->volume());
        const vtv_volume id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->volumes.emplace(id, std::move(volume));
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_probe_profile(vt_engine* engine, const vt_entity entity, float* distances, float* values, const size_t capacity,
    size_t* count)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* probe = viz<vis::Probe>(*e);
        if (!probe) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no probe");
        }
        if (!count) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_probe_profile: count is null");
        }
        const auto& samples = probe->profile().samples;
        *count = samples.size();
        const size_t n = std::min(capacity, samples.size());
        for (size_t i = 0; i < n; ++i) {
            if (distances) distances[i] = samples[i].distance;
            if (values) values[i] = samples[i].valid ? samples[i].value : std::numeric_limits<float>::quiet_NaN();
        }
        return VT_OK;
    });
}

namespace
{
    // The series of a handle (copied: the map may be rehashed by another engine's call).
    vt_status seriesOf(vt_engine* engine, const vtv_time_series id, EngineVolumes::Series& out)
    {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        const auto it = volumes->series.find(id);
        if (it == volumes->series.end()) {
            return fail(VT_ERROR_NOT_FOUND, "no time series " + std::to_string(id) + " in this engine");
        }
        out = it->second;
        return VT_OK;
    }
}

vt_status vtv_time_series_create(vt_engine* engine, const size_t capacity, vtv_time_series* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        EngineVolumes::Series series{std::make_shared<vis::TimeSeries<vis::Volume3D>>(capacity),
            std::make_shared<vis::TimeSeries<vis::VectorField3D>>(capacity),
            std::make_shared<vis::TimeSeries<vis::DataSet>>(capacity)};
        const vtv_time_series id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->series.emplace(id, std::move(series));
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_time_series_push_volume(vt_engine* engine, const vtv_time_series series, const double time, const vtv_volume_desc* desc)
{
    return guarded([&]() -> vt_status {
        EngineVolumes::Series target;
        if (const vt_status status = seriesOf(engine, series, target); status != VT_OK) {
            return status;
        }
        auto volume = std::make_shared<vis::Volume3D>();
        if (const vt_status status = volumeFrom(desc, *volume); status != VT_OK) {
            return status;
        }
        if (!target.volumes->push(time, std::move(volume))) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the time is not a number, or is before the series' last frame");
        }
        return VT_OK;
    });
}

vt_status vtv_time_series_push_vector_field(vt_engine* engine, const vtv_time_series series, const double time,
    const vtv_vector_field_desc* desc)
{
    return guarded([&]() -> vt_status {
        EngineVolumes::Series target;
        if (const vt_status status = seriesOf(engine, series, target); status != VT_OK) {
            return status;
        }
        auto field = std::make_shared<vis::VectorField3D>();
        if (const vt_status status = fieldFrom(desc, *field); status != VT_OK) {
            return status;
        }
        if (!target.fields->push(time, std::move(field))) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the time is not a number, or is before the series' last frame");
        }
        return VT_OK;
    });
}

vt_status vtv_time_series_clear(vt_engine* engine, const vtv_time_series series)
{
    return guarded([&]() -> vt_status {
        EngineVolumes::Series target;
        if (const vt_status status = seriesOf(engine, series, target); status != VT_OK) {
            return status;
        }
        target.volumes->clear();
        target.fields->clear();
        target.dataSets->clear();
        return VT_OK;
    });
}

vt_status vtv_time_series_get_info(vt_engine* engine, const vtv_time_series series, vtv_time_series_info* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes::Series target;
        if (const vt_status status = seriesOf(engine, series, target); status != VT_OK) {
            return status;
        }
        // A caller built before dataset_count has the struct up to it.
        if (!out || out->size < offsetof(vtv_time_series_info, dataset_count)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output, or its size is not set");
        }
        out->volume_count = target.volumes->size();
        out->vector_field_count = target.fields->size();
        if (out->size >= sizeof(vtv_time_series_info)) {
            out->dataset_count = target.dataSets->size();
        }
        bool any = false;
        out->time_min = out->time_max = 0.0;
        const auto span = [&](const bool has, const double from, const double to) {
            if (has) {
                out->time_min = any ? std::min(out->time_min, from) : from;
                out->time_max = any ? std::max(out->time_max, to) : to;
                any = true;
            }
        };
        span(!target.volumes->empty(), target.volumes->timeMin(), target.volumes->timeMax());
        span(!target.fields->empty(), target.fields->timeMin(), target.fields->timeMax());
        span(!target.dataSets->empty(), target.dataSets->timeMin(), target.dataSets->timeMax());
        return VT_OK;
    });
}

vt_status vtv_time_series_release(vt_engine* engine, const vtv_time_series series)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (volumes->series.erase(series) == 0) {
            return fail(VT_ERROR_NOT_FOUND, "no time series " + std::to_string(series) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_entity_set_time_series(vt_engine* engine, const vt_entity entity, const vtv_time_series series)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* source = viz<vis::TimeSeriesSource>(*e);
        if (!source) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no timeSeries");
        }
        EngineVolumes::Series target;
        if (series != 0) {
            if (const vt_status status = seriesOf(engine, series, target); status != VT_OK) {
                return status;
            }
        }
        source->setVolumes(target.volumes);
        source->setFields(target.fields);
        source->setDataSets(target.dataSets);
        return VT_OK;
    });
}

// Data sets

namespace
{
    vt_status dataSetOf(vt_engine* engine, const vtv_dataset id, EngineVolumes*& volumes, std::shared_ptr<vis::DataSet>& out)
    {
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        const auto it = volumes->dataSets.find(id);
        if (it == volumes->dataSets.end()) {
            return fail(VT_ERROR_NOT_FOUND, "no data set " + std::to_string(id) + " in this engine");
        }
        out = it->second;
        return VT_OK;
    }
}

vt_status vtv_dataset_create(vt_engine* engine, vtv_dataset* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        const vtv_dataset id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->dataSets.emplace(id, std::make_shared<vis::DataSet>());
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_dataset_set_array(vt_engine* engine, const vtv_dataset set, const char* name, const uint64_t data)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        std::shared_ptr<vis::DataSet> target;
        if (const vt_status status = dataSetOf(engine, set, volumes, target); status != VT_OK) {
            return status;
        }
        if (!name || !*name) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an array needs a name");
        }
        const std::lock_guard lock(enginesMutex);
        if (const auto it = volumes->volumes.find(data); it != volumes->volumes.end()) {
            target->set(name, vis::DataSet::Scalar(it->second));
        } else if (const auto field = volumes->fields.find(data); field != volumes->fields.end()) {
            target->set(name, vis::DataSet::Vector(field->second));
        } else if (const auto tensor = volumes->tensors.find(data); tensor != volumes->tensors.end()) {
            target->set(name, vis::DataSet::Tensor(tensor->second));
        } else if (const auto grid = volumes->grids.find(data); grid != volumes->grids.end()) {
            target->set(name, vis::DataSet::Grid(grid->second.field));
        } else {
            return fail(VT_ERROR_NOT_FOUND, "no volume, field or grid " + std::to_string(data) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_dataset_remove_array(vt_engine* engine, const vtv_dataset set, const char* name)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        std::shared_ptr<vis::DataSet> target;
        if (const vt_status status = dataSetOf(engine, set, volumes, target); status != VT_OK) {
            return status;
        }
        if (!name || !target->remove(name)) {
            return fail(VT_ERROR_NOT_FOUND, std::string("the data set holds no array '") + (name ? name : "") + "'");
        }
        return VT_OK;
    });
}

vt_status vtv_dataset_array_count(vt_engine* engine, const vtv_dataset set, size_t* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        std::shared_ptr<vis::DataSet> target;
        if (const vt_status status = dataSetOf(engine, set, volumes, target); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        *out = target->size();
        return VT_OK;
    });
}

vt_status vtv_dataset_release(vt_engine* engine, const vtv_dataset set)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (volumes->dataSets.erase(set) == 0) {
            return fail(VT_ERROR_NOT_FOUND, "no data set " + std::to_string(set) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_entity_set_dataset(vt_engine* engine, const vt_entity entity, const vtv_dataset set)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* source = viz<vis::DataSetSource>(*e);
        if (!source) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no dataSet");
        }
        std::shared_ptr<vis::DataSet> target;
        if (set != 0) {
            EngineVolumes* volumes = nullptr;
            if (const vt_status status = dataSetOf(engine, set, volumes, target); status != VT_OK) {
                return status;
            }
        }
        source->setDataSet(std::move(target));
        return VT_OK;
    });
}

vt_status vtv_time_series_push_dataset(vt_engine* engine, const vtv_time_series series, const double time, const vtv_dataset set)
{
    return guarded([&]() -> vt_status {
        EngineVolumes::Series target;
        if (const vt_status status = seriesOf(engine, series, target); status != VT_OK) {
            return status;
        }
        EngineVolumes* volumes = nullptr;
        std::shared_ptr<vis::DataSet> source;
        if (const vt_status status = dataSetOf(engine, set, volumes, source); status != VT_OK) {
            return status;
        }
        // A copy: the caller's set goes on to the next timestep.
        if (!target.dataSets->push(time, std::make_shared<const vis::DataSet>(*source))) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the time is before the series' last, or not a number");
        }
        return VT_OK;
    });
}

vt_status vtv_pathlines_set_fields(vt_engine* engine, const vt_entity entity, const vtv_vector_field* fields,
    const float* times, const size_t count)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* paths = pathsOf(*e);
        if (!paths) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) +
                " has no pathlines or streaklines (vt_component_add(engine, entity, \"pathlines\"))");
        }
        if (count > 0 && (!fields || !times)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no fields or no times");
        }
        std::vector<std::shared_ptr<const vis::VectorField3D>> series;
        std::vector<float> at;
        for (size_t i = 0; i < count; ++i) {
            std::shared_ptr<vis::VectorField3D> f;
            if (const vt_status status = fieldOf(*volumes, fields[i], f); status != VT_OK) {
                return status;
            }
            if (!f) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "field " + std::to_string(i) + " of the series is 0");
            }
            series.push_back(std::move(f));
            at.push_back(times[i]);
        }
        if (auto* streaks = alsoStreaks(*e, paths)) streaks->setFields(series, at);
        if (!paths->setFields(std::move(series), std::move(at))) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the series' times must be finite and strictly increasing");
        }
        return VT_OK;
    });
}

vt_status vtv_entity_set_seeds(vt_engine* engine, const vt_entity entity, const vt_vec3* seeds, const size_t count,
    const vtv_seed_space space)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::Streamlines>(*e);
        auto* paths = pathsOf(*e);
        auto* surface = viz<vis::StreamSurfaceComponent>(*e);
        auto* particles = viz<vis::Particles>(*e);
        if (!lines && !paths && !surface && !particles) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) +
                " has no streamlines, pathlines, streaklines, streamSurface or particles");
        }
        if (count > 0 && !seeds) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no seeds");
        }
        if (space != VTV_SEEDS_FIELD && space != VTV_SEEDS_WORLD) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "unknown seed space " + std::to_string(static_cast<int>(space)));
        }
        if (surface && count == 1) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "a stream surface's seed curve needs two points at least");
        }
        // World points into the entity's own space, through its transform as it is now.
        const Matrix4 toLocal = space == VTV_SEEDS_WORLD ? e->worldTransform().inverse() : Matrix4();
        std::vector<vis::Vec3f> points;
        points.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(seeds[i].x) || !std::isfinite(seeds[i].y) || !std::isfinite(seeds[i].z)) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "seed " + std::to_string(i) + " is not a finite point");
            }
            Vector3 p(seeds[i].x, seeds[i].y, seeds[i].z);
            if (space == VTV_SEEDS_WORLD) {
                p = toLocal.transformPoint(p);
            }
            points.push_back({p.getX(), p.getY(), p.getZ()});
        }
        if (lines) lines->setSeeds(points);
        if (paths) paths->setSeeds(points);
        if (auto* streaks = alsoStreaks(*e, paths)) streaks->setSeeds(points);
        if (particles) particles->setSeeds(points);
        if (surface) surface->setSeeds(points);
        return VT_OK;
    });
}

// Quantities and units

vt_status vtv_data_set_quantity(vt_engine* engine, const uint64_t data, const char* quantity, const char* unit)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        std::string* q = nullptr;
        std::string* u = nullptr;
        if (const vt_status status = quantityOf(engine, data, keep, q, u); status != VT_OK) {
            return status;
        }
        if (quantity) *q = quantity;
        if (unit) *u = unit;
        return VT_OK;
    });
}

vt_status vtv_data_get_quantity(vt_engine* engine, const uint64_t data, char* buffer, const size_t capacity,
    size_t* length)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        std::string* q = nullptr;
        std::string* u = nullptr;
        if (const vt_status status = quantityOf(engine, data, keep, q, u); status != VT_OK) {
            return status;
        }
        return writeString(*q, buffer, capacity, length);
    });
}

vt_status vtv_data_get_unit(vt_engine* engine, const uint64_t data, char* buffer, const size_t capacity, size_t* length)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        std::string* q = nullptr;
        std::string* u = nullptr;
        if (const vt_status status = quantityOf(engine, data, keep, q, u); status != VT_OK) {
            return status;
        }
        return writeString(*u, buffer, capacity, length);
    });
}

// Axes of a box of data

namespace
{
    // Ids are unique across volumes and vector fields. The pointers are into the object `keep` holds.
    vt_status axisOf(vt_engine* engine, const uint64_t data, const int axis, std::shared_ptr<void>& keep,
        std::string*& name, std::string*& unit)
    {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (axis < 0 || axis > 2) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an axis is 0, 1 or 2 (x, y, z); got " + std::to_string(axis));
        }
        const auto a = static_cast<size_t>(axis);
        const std::lock_guard lock(enginesMutex);
        if (const auto it = volumes->volumes.find(data); it != volumes->volumes.end()) {
            keep = it->second;
            name = &it->second->axisNames[a];
            unit = &it->second->axisUnits[a];
            return VT_OK;
        }
        if (const auto it = volumes->fields.find(data); it != volumes->fields.end()) {
            keep = it->second;
            name = &it->second->axisNames[a];
            unit = &it->second->axisUnits[a];
            return VT_OK;
        }
        return fail(VT_ERROR_NOT_FOUND, "no volume or vector field " + std::to_string(data) + " in this engine");
    }
}

namespace
{
    vt_status domainOf(vt_engine* engine, const uint64_t data, std::shared_ptr<void>& keep, vis::Domain3D*& domain,
        std::function<void()>& touch)
    {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (const auto it = volumes->volumes.find(data); it != volumes->volumes.end()) {
            keep = it->second;
            domain = &it->second->domain;
            touch = [v = it->second] { v->touch(); };
            return VT_OK;
        }
        if (const auto it = volumes->fields.find(data); it != volumes->fields.end()) {
            keep = it->second;
            domain = &it->second->domain;
            touch = [f = it->second] { f->touch(); };
            return VT_OK;
        }
        if (const auto it = volumes->tensors.find(data); it != volumes->tensors.end()) {
            keep = it->second;
            domain = &it->second->domain;
            touch = [t = it->second] { ++t->version; };
            return VT_OK;
        }
        if (const auto it = volumes->grids.find(data); it != volumes->grids.end()) {
            keep = it->second.field;
            domain = &it->second.field->domain;
            touch = [g = it->second.field] { ++g->version; };
            return VT_OK;
        }
        return fail(VT_ERROR_NOT_FOUND, "no volume, field or grid " + std::to_string(data) + " in this engine");
    }
}

vt_status vtv_data_set_origin(vt_engine* engine, const uint64_t data, const double origin[3])
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        vis::Domain3D* domain = nullptr;
        std::function<void()> touch;
        if (const vt_status status = domainOf(engine, data, keep, domain, touch); status != VT_OK) {
            return status;
        }
        if (!origin || !std::isfinite(origin[0]) || !std::isfinite(origin[1]) || !std::isfinite(origin[2])) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an origin is three finite numbers");
        }
        vis::waitForBackgroundReads(keep.get());
        domain->origin = {origin[0], origin[1], origin[2]};
        touch();
        return VT_OK;
    });
}

vt_status vtv_data_get_origin(vt_engine* engine, const uint64_t data, double origin[3])
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        vis::Domain3D* domain = nullptr;
        std::function<void()> touch;
        if (const vt_status status = domainOf(engine, data, keep, domain, touch); status != VT_OK) {
            return status;
        }
        if (!origin) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        for (size_t a = 0; a < 3; ++a) origin[a] = domain->origin[a];
        return VT_OK;
    });
}

vt_status vtv_entity_set_reference_origin(vt_engine* engine, const vt_entity entity, const double origin[3])
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* placement = viz<vis::OriginPlacement>(*e);
        if (!placement) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no originPlacement");
        }
        if (origin && (!std::isfinite(origin[0]) || !std::isfinite(origin[1]) || !std::isfinite(origin[2]))) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an origin is three finite numbers");
        }
        placement->setReference(origin ? std::optional<vis::Vec3d>{{origin[0], origin[1], origin[2]}} : std::nullopt);
        return VT_OK;
    });
}

vt_status vtv_data_set_axis(vt_engine* engine, const uint64_t data, const int axis, const char* name, const char* unit)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        std::string* n = nullptr;
        std::string* u = nullptr;
        if (const vt_status status = axisOf(engine, data, axis, keep, n, u); status != VT_OK) {
            return status;
        }
        if (name) *n = name;
        if (unit) *u = unit;
        return VT_OK;
    });
}

vt_status vtv_data_get_axis_name(vt_engine* engine, const uint64_t data, const int axis, char* buffer,
    const size_t capacity, size_t* length)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        std::string* n = nullptr;
        std::string* u = nullptr;
        if (const vt_status status = axisOf(engine, data, axis, keep, n, u); status != VT_OK) {
            return status;
        }
        return writeString(*n, buffer, capacity, length);
    });
}

vt_status vtv_data_get_axis_unit(vt_engine* engine, const uint64_t data, const int axis, char* buffer,
    const size_t capacity, size_t* length)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<void> keep;
        std::string* n = nullptr;
        std::string* u = nullptr;
        if (const vt_status status = axisOf(engine, data, axis, keep, n, u); status != VT_OK) {
            return status;
        }
        return writeString(*u, buffer, capacity, length);
    });
}

// Lines coloured by a volume

vt_status vtv_entity_set_color_volume(vt_engine* engine, const vt_entity entity, const vtv_volume volume)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::Streamlines>(*e);
        auto* paths = pathsOf(*e);
        if (!lines && !paths) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no streamlines, pathlines or streaklines");
        }
        std::shared_ptr<vis::Volume3D> source;
        if (volume != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->volumes.find(volume);
            if (it == volumes->volumes.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
            }
            source = it->second;
        }
        if (lines) lines->setColorVolume(source);
        if (paths) paths->setColorVolume(source);
        if (auto* streaks = alsoStreaks(*e, paths)) streaks->setColorVolume(source);
        return VT_OK;
    });
}

// Transfer functions given by hand

namespace
{
    vt_status stopsFrom(const vtv_color_stop* stops, const size_t count, const vtv_stop_space space,
        std::vector<vis::TFStop>& placed, vis::VolumeRender::StopSpace& placedSpace)
    {
        if (count > 0 && !stops) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no stops");
        }
        if (space != VTV_STOPS_WINDOW && space != VTV_STOPS_VALUES) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "unknown stop space " + std::to_string(static_cast<int>(space)));
        }
        placed.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const vt_color& color = stops[i].color;
            if (!std::isfinite(stops[i].position) || !std::isfinite(color.r) || !std::isfinite(color.g) ||
                !std::isfinite(color.b) || !std::isfinite(color.a)) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "stop " + std::to_string(i) + " is not all finite numbers");
            }
            placed.push_back({stops[i].position, {color.r, color.g, color.b, color.a}});
        }
        placedSpace = space == VTV_STOPS_VALUES ? vis::VolumeRender::StopSpace::Values : vis::VolumeRender::StopSpace::Window;
        return VT_OK;
    }

    // The entity's volumeRender, with `channel` checked; or a status.
    vt_status channelOf(vt_engine* engine, const vt_entity entity, const int channel, vis::VolumeRender*& render)
    {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        render = viz<vis::VolumeRender>(*e);
        if (!render) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no volumeRender");
        }
        if (channel < 1 || channel > vis::VolumeRender::kMaxChannels) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "a channel is 1 to " + std::to_string(vis::VolumeRender::kMaxChannels) +
                "; got " + std::to_string(channel));
        }
        return VT_OK;
    }

    // Kept for the process's lifetime so a C caller can hold the pointers.
    const std::vector<std::string>& presetNames()
    {
        static const std::vector<std::string> names = vis::presets::names();
        return names;
    }
}

vt_status vtv_volume_render_set_transfer_function(vt_engine* engine, const vt_entity entity,
    const vtv_color_stop* stops, const size_t count, const vtv_stop_space space)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* render = viz<vis::VolumeRender>(*e);
        if (!render) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no volumeRender");
        }
        std::vector<vis::TFStop> placed;
        vis::VolumeRender::StopSpace placedSpace{};
        if (const vt_status status = stopsFrom(stops, count, space, placed, placedSpace); status != VT_OK) {
            return status;
        }
        render->setTransferStops(std::move(placed), placedSpace);
        return VT_OK;
    });
}

namespace
{
    template <class Set>
    vt_status opacityStops(vt_engine* engine, const vt_entity entity, const vtv_opacity_stop* stops, const size_t count,
        const vtv_stop_space space, Set&& set)
    {
        return guarded([&]() -> vt_status {
            Entity* e = nullptr;
            if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
                return status;
            }
            auto* render = viz<vis::VolumeRender>(*e);
            if (!render) {
                return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no volumeRender");
            }
            if (count > 0 && !stops) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "no stops");
            }
            if (space != VTV_STOPS_WINDOW && space != VTV_STOPS_VALUES) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "unknown stop space " + std::to_string(static_cast<int>(space)));
            }
            std::vector<vis::OpacityStop> placed;
            placed.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                if (!std::isfinite(stops[i].position) || !std::isfinite(stops[i].opacity)) {
                    return fail(VT_ERROR_INVALID_ARGUMENT, "stop " + std::to_string(i) + " is not all finite numbers");
                }
                placed.push_back({stops[i].position, stops[i].opacity});
            }
            set(*render, std::move(placed),
                space == VTV_STOPS_VALUES ? vis::VolumeRender::StopSpace::Values : vis::VolumeRender::StopSpace::Window);
            return VT_OK;
        });
    }
}

vt_status vtv_volume_render_set_opacity_function(vt_engine* engine, const vt_entity entity,
    const vtv_opacity_stop* stops, const size_t count, const vtv_stop_space space)
{
    return opacityStops(engine, entity, stops, count, space,
        [](vis::VolumeRender& render, std::vector<vis::OpacityStop> placed, const vis::VolumeRender::StopSpace placedSpace) {
            render.setOpacityStops(std::move(placed), placedSpace);
        });
}

vt_status vtv_volume_render_set_gradient_opacity_function(vt_engine* engine, const vt_entity entity,
    const vtv_opacity_stop* stops, const size_t count, const vtv_stop_space space)
{
    return opacityStops(engine, entity, stops, count, space,
        [](vis::VolumeRender& render, std::vector<vis::OpacityStop> placed, const vis::VolumeRender::StopSpace placedSpace) {
            render.setGradientOpacityStops(std::move(placed), placedSpace);
        });
}

// Tensor fields and hyperstreamlines

vt_status vtv_tensor_field_create(vt_engine* engine, const vtv_tensor_field_desc* desc, vtv_tensor_field* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        if (!desc) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no tensor field desc");
        }
        if (desc->size < sizeof(vtv_tensor_field_desc)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_tensor_field_desc.size is " + std::to_string(desc->size) +
                ", less than this library's " + std::to_string(sizeof(vtv_tensor_field_desc)));
        }
        uint64_t count = 1;
        for (int axis = 0; axis < 3; ++axis) {
            if (desc->dims[axis] < 2) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "tensor field dims must each be at least 2");
            }
            count *= static_cast<uint64_t>(desc->dims[axis]);
            if (count > std::numeric_limits<size_t>::max() / (6 * sizeof(float))) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "tensor field dims too large");
            }
        }
        if (!desc->data) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no tensor field data");
        }
        if (desc->count != 6 * count) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "tensor field data holds " + std::to_string(desc->count) +
                " floats, the dims need " + std::to_string(6 * count) + " (six per sample)");
        }
        vis::Domain3D domain;
        if (const vt_status status = domainFrom(desc->domain_min, desc->domain_max, domain, "tensor field"); status != VT_OK) {
            return status;
        }
        auto field = std::make_shared<vis::TensorField3D>();
        field->dims = {desc->dims[0], desc->dims[1], desc->dims[2]};
        field->domain = domain;
        field->values.resize(static_cast<size_t>(count));
        for (size_t i = 0; i < static_cast<size_t>(count); ++i) {
            for (size_t k = 0; k < 6; ++k) {
                const float value = desc->data[6 * i + k];
                if (!std::isfinite(value)) {
                    return fail(VT_ERROR_INVALID_ARGUMENT, "tensor " + std::to_string(i) + " is not all finite numbers");
                }
                field->values[i][k] = value;
            }
        }
        const vtv_tensor_field id = nextVolume.fetch_add(1);
        field->version = id;    // no two fields of the process share one
        const std::lock_guard lock(enginesMutex);
        volumes->tensors.emplace(id, std::move(field));
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_tensor_field_release(vt_engine* engine, const vtv_tensor_field field)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (volumes->tensors.erase(field) == 0) {
            return fail(VT_ERROR_NOT_FOUND, "no tensor field " + std::to_string(field) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_hyperstreamlines_set_field(vt_engine* engine, const vt_entity entity, const vtv_tensor_field field)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::HyperStreamlines>(*e);
        if (!lines) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no hyperstreamlines");
        }
        std::shared_ptr<vis::TensorField3D> source;
        if (field != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->tensors.find(field);
            if (it == volumes->tensors.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no tensor field " + std::to_string(field) + " in this engine");
            }
            source = it->second;
        }
        lines->setField(source);
        return VT_OK;
    });
}

vt_status vtv_hyperstreamlines_set_seeds(vt_engine* engine, const vt_entity entity, const vt_vec3* seeds, const size_t count)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::HyperStreamlines>(*e);
        if (!lines) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no hyperstreamlines");
        }
        if (count > 0 && !seeds) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no seeds");
        }
        std::vector<vis::Vec3f> points;
        points.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(seeds[i].x) || !std::isfinite(seeds[i].y) || !std::isfinite(seeds[i].z)) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "seed " + std::to_string(i) + " is not finite numbers");
            }
            points.push_back({seeds[i].x, seeds[i].y, seeds[i].z});
        }
        lines->setSeeds(std::move(points));
        return VT_OK;
    });
}

// Slices, glyphs and unstructured grids

vt_status vtv_entity_set_tensor_field(vt_engine* engine, const vt_entity entity, const vtv_tensor_field field)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::HyperStreamlines>(*e);
        auto* glyphs = viz<vis::Glyphs>(*e);
        if (!lines && !glyphs) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no hyperstreamlines or glyphs");
        }
        std::shared_ptr<vis::TensorField3D> source;
        if (field != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->tensors.find(field);
            if (it == volumes->tensors.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no tensor field " + std::to_string(field) + " in this engine");
            }
            source = it->second;
        }
        if (lines) lines->setField(source);
        if (glyphs) glyphs->setTensorField(source);
        return VT_OK;
    });
}

namespace
{
    vt_status keepGrid(EngineVolumes& volumes, std::shared_ptr<vis::UnstructuredScalarField3D> field, std::string quantity,
        std::string unit, vtv_unstructured_grid* out)
    {
        const vtv_unstructured_grid id = nextVolume.fetch_add(1);
        field->version = id;    // no two grids of the process share one
        const std::lock_guard lock(enginesMutex);
        volumes.grids.emplace(id, EngineVolumes::Grid{std::move(field), std::move(quantity), std::move(unit)});
        *out = id;
        return VT_OK;
    }
}

vt_status vtv_unstructured_grid_create(vt_engine* engine, const vtv_unstructured_grid_desc* desc, vtv_unstructured_grid* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        if (!desc) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no unstructured grid desc");
        }
        // A desc from before positions_f64 ends there.
        const size_t before = offsetof(vtv_unstructured_grid_desc, positions_f64);
        if (desc->size < before) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_unstructured_grid_desc.size is " + std::to_string(desc->size) +
                ", less than this library's " + std::to_string(sizeof(vtv_unstructured_grid_desc)));
        }
        const double* doubles = desc->size >= sizeof(vtv_unstructured_grid_desc) ? desc->positions_f64 : nullptr;
        if (desc->point_count == 0 || desc->cell_count == 0 || (!desc->positions && !doubles) || !desc->values || !desc->cell_types ||
            !desc->connectivity) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an unstructured grid needs points, values, cells and their connectivity");
        }
        if (desc->positions && doubles) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an unstructured grid's points are given as floats or as doubles, not both");
        }
        if (desc->point_count > std::numeric_limits<uint32_t>::max() || desc->connectivity_count > std::numeric_limits<uint32_t>::max()) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an unstructured grid holds at most 2^32 points and indices");
        }
        auto field = std::make_shared<vis::UnstructuredScalarField3D>();
        field->positions.resize(desc->point_count);
        field->values.resize(desc->point_count);
        for (size_t i = 0; i < desc->point_count; ++i) {
            const bool placed = doubles
                ? std::isfinite(doubles[3 * i]) && std::isfinite(doubles[3 * i + 1]) && std::isfinite(doubles[3 * i + 2])
                : std::isfinite(desc->positions[3 * i]) && std::isfinite(desc->positions[3 * i + 1]) &&
                      std::isfinite(desc->positions[3 * i + 2]);
            if (!placed || !std::isfinite(desc->values[i])) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "point " + std::to_string(i) + " is not all finite numbers");
            }
            if (!doubles) {
                field->positions[i] = {desc->positions[3 * i], desc->positions[3 * i + 1], desc->positions[3 * i + 2]};
            }
            field->values[i] = desc->values[i];
        }
        if (doubles) {
            // As the file readers do: floats about an origin where floats alone would lose them.
            field->domain.origin = vis::localPoints(std::span<const double>(doubles, 3 * desc->point_count), field->positions);
        }
        size_t at = 0;
        field->cells.reserve(desc->cell_count);
        for (size_t c = 0; c < desc->cell_count; ++c) {
            const auto type = vis::cellTypeFromVtk(desc->cell_types[c]);
            if (!type) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "cell " + std::to_string(c) + " is of type " +
                    std::to_string(desc->cell_types[c]) + ": tetrahedra 10, hexahedra 12, wedges 13 and pyramids 14 are taken");
            }
            const auto count = static_cast<size_t>(vis::cellVertexCount(*type));
            if (at + count > desc->connectivity_count) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "the connectivity ends inside cell " + std::to_string(c));
            }
            field->cells.push_back({*type, static_cast<uint32_t>(at)});
            for (size_t k = 0; k < count; ++k) {
                if (desc->connectivity[at + k] >= desc->point_count) {
                    return fail(VT_ERROR_INVALID_ARGUMENT, "cell " + std::to_string(c) + " names point " +
                        std::to_string(desc->connectivity[at + k]) + " of " + std::to_string(desc->point_count));
                }
            }
            at += count;
        }
        if (at != desc->connectivity_count) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the connectivity holds " + std::to_string(desc->connectivity_count) +
                " indices, the cells need " + std::to_string(at));
        }
        field->connectivity.assign(desc->connectivity, desc->connectivity + desc->connectivity_count);
        field->updateDomain();
        return keepGrid(*volumes, std::move(field), {}, {}, out);
    });
}

vt_status vtv_unstructured_grid_load(vt_engine* engine, const char* path, vtv_unstructured_grid* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!path || !out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no path or no output");
        }
        const std::string file = path;
        if (!std::filesystem::is_regular_file(file)) {
            return fail(VT_ERROR_NOT_FOUND, "no file " + file);
        }
        std::string extension = std::filesystem::path(file).extension().string();
        for (auto& c : extension) c = char(std::tolower(static_cast<unsigned char>(c)));
        std::shared_ptr<vis::UnstructuredScalarField3D> field;
        std::string quantity, unit, dataset;
        if (extension == ".vtk") {
            auto r = vis::io::readVtk(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            field = r.value->unstructuredScalars;
            quantity = r.value->scalarName;
            dataset = r.value->dataset;
        } else if (extension == ".vtu") {
            auto r = vis::io::readVtkXml(file);
            if (!r) return fail(VT_ERROR_INVALID_ARGUMENT, r.error);
            field = r.value->unstructuredScalars;
            quantity = r.value->scalarName;
            unit = r.value->scalarUnit;
            dataset = r.value->dataset;
        } else {
            return fail(VT_ERROR_INVALID_ARGUMENT, "an unstructured grid is read from .vtk or .vtu, not " + extension);
        }
        if (!field || !field->valid()) {
            return fail(VT_ERROR_INVALID_ARGUMENT, file + " holds no unstructured grid with point scalars (it is " + dataset + ")");
        }
        if (quantity == "scalars") {
            quantity.clear();   // the writers' placeholder says nothing
        }
        return keepGrid(*volumes, std::move(field), std::move(quantity), std::move(unit), out);
    });
}

vt_status vtv_unstructured_grid_get_info(vt_engine* engine, const vtv_unstructured_grid grid, vtv_unstructured_grid_info* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out || out->size < sizeof(vtv_unstructured_grid_info)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output, or vtv_unstructured_grid_info.size too small");
        }
        std::shared_ptr<vis::UnstructuredScalarField3D> field;
        {
            const std::lock_guard lock(enginesMutex);
            if (const auto it = volumes->grids.find(grid); it != volumes->grids.end()) field = it->second.field;
        }
        if (!field) {
            return fail(VT_ERROR_NOT_FOUND, "no unstructured grid " + std::to_string(grid) + " in this engine");
        }
        float lo = std::numeric_limits<float>::infinity(), hi = -lo;
        for (const float v : field->values) {
            if (std::isfinite(v)) {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
        out->point_count = field->vertexCount();
        out->cell_count = field->cellCount();
        out->domain_min = {field->domain.min[0], field->domain.min[1], field->domain.min[2]};
        out->domain_max = {field->domain.max[0], field->domain.max[1], field->domain.max[2]};
        out->value_min = lo <= hi ? lo : 0.0f;
        out->value_max = lo <= hi ? hi : 0.0f;
        return VT_OK;
    });
}

vt_status vtv_unstructured_grid_release(vt_engine* engine, const vtv_unstructured_grid grid)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (volumes->grids.erase(grid) == 0) {
            return fail(VT_ERROR_NOT_FOUND, "no unstructured grid " + std::to_string(grid) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_entity_set_unstructured_grid(vt_engine* engine, const vt_entity entity, const vtv_unstructured_grid grid)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* component = viz<vis::UnstructuredGrid>(*e);
        if (!component) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no unstructuredGrid");
        }
        EngineVolumes::Grid source;
        if (grid != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->grids.find(grid);
            if (it == volumes->grids.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no unstructured grid " + std::to_string(grid) + " in this engine");
            }
            source = it->second;
        }
        component->setField(source.field, source.quantity, source.unit);
        return VT_OK;
    });
}

// Several volumes in one march

vt_status vtv_volume_render_set_channel(vt_engine* engine, const vt_entity entity, const int channel, const vtv_volume volume)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        vis::VolumeRender* render = nullptr;
        if (const vt_status status = channelOf(engine, entity, channel, render); status != VT_OK) {
            return status;
        }
        std::shared_ptr<vis::Volume3D> source;
        if (volume != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->volumes.find(volume);
            if (it == volumes->volumes.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
            }
            source = it->second;
        }
        render->setChannelVolume(channel, std::move(source));
        return VT_OK;
    });
}

vt_status vtv_volume_render_get_channel_look(vt_engine* engine, const vt_entity entity, const int channel, vtv_channel_look* out)
{
    return guarded([&]() -> vt_status {
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no vtv_channel_look to write");
        }
        if (out->size < sizeof(vtv_channel_look)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_channel_look.size is " + std::to_string(out->size) +
                ", less than this library's " + std::to_string(sizeof(vtv_channel_look)));
        }
        vis::VolumeRender* render = nullptr;
        if (const vt_status status = channelOf(engine, entity, channel, render); status != VT_OK) {
            return status;
        }
        const vis::VolumeRender::ChannelLook look = render->channelLook(channel);
        const auto& names = presetNames();
        out->enabled = look.enabled ? 1 : 0;
        out->transfer_function = names[static_cast<size_t>(std::clamp(look.transferFunction, 0, static_cast<int>(names.size()) - 1))].c_str();
        out->opacity_from = look.opacityFrom == vis::VolumeRender::OpacityFrom::TransferFunction ? 1 : 0;
        out->density = look.density;
        out->threshold = look.threshold;
        out->auto_window = look.autoWindow ? 1 : 0;
        out->window_min = look.windowMin;
        out->window_max = look.windowMax;
        out->isosurface = look.isosurface ? 1 : 0;
        out->isovalue = look.isovalue;
        out->iso_color = vt_color{look.isoColor[0], look.isoColor[1], look.isoColor[2], look.isoColor[3]};
        return VT_OK;
    });
}

vt_status vtv_volume_render_set_channel_look(vt_engine* engine, const vt_entity entity, const int channel,
    const vtv_channel_look* look)
{
    return guarded([&]() -> vt_status {
        if (!look) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no vtv_channel_look");
        }
        if (look->size < sizeof(vtv_channel_look)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_channel_look.size is " + std::to_string(look->size) +
                ", less than this library's " + std::to_string(sizeof(vtv_channel_look)));
        }
        vis::VolumeRender* render = nullptr;
        if (const vt_status status = channelOf(engine, entity, channel, render); status != VT_OK) {
            return status;
        }
        if (!std::isfinite(look->density) || !std::isfinite(look->threshold) || !std::isfinite(look->window_min) ||
            !std::isfinite(look->window_max) || !std::isfinite(look->isovalue) || !std::isfinite(look->iso_color.r) ||
            !std::isfinite(look->iso_color.g) || !std::isfinite(look->iso_color.b) || !std::isfinite(look->iso_color.a)) {
            return fail(VT_ERROR_INVALID_ARGUMENT,
                "a channel's density, threshold, window, isovalue and isosurface colour must be finite numbers");
        }
        if (look->opacity_from != 0 && look->opacity_from != 1) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "unknown opacity_from " + std::to_string(look->opacity_from));
        }
        vis::VolumeRender::ChannelLook next = render->channelLook(channel);
        if (look->transfer_function) {
            const auto& names = presetNames();
            const auto it = std::find(names.begin(), names.end(), std::string(look->transfer_function));
            if (it == names.end()) {
                return fail(VT_ERROR_INVALID_ARGUMENT, std::string("no transfer function preset '") + look->transfer_function + "'");
            }
            next.transferFunction = static_cast<int>(it - names.begin());
        }
        next.enabled = look->enabled != 0;
        next.opacityFrom = look->opacity_from == 1 ? vis::VolumeRender::OpacityFrom::TransferFunction
                                                   : vis::VolumeRender::OpacityFrom::Ramp;
        next.density = look->density;
        next.threshold = look->threshold;
        next.autoWindow = look->auto_window != 0;
        next.windowMin = look->window_min;
        next.windowMax = look->window_max;
        next.isosurface = look->isosurface != 0;
        next.isovalue = look->isovalue;
        next.isoColor = {look->iso_color.r, look->iso_color.g, look->iso_color.b, look->iso_color.a};
        render->setChannelLook(channel, next);
        return VT_OK;
    });
}

vt_status vtv_volume_render_set_channel_transfer_function(vt_engine* engine, const vt_entity entity, const int channel,
    const vtv_color_stop* stops, const size_t count, const vtv_stop_space space)
{
    return guarded([&]() -> vt_status {
        vis::VolumeRender* render = nullptr;
        if (const vt_status status = channelOf(engine, entity, channel, render); status != VT_OK) {
            return status;
        }
        std::vector<vis::TFStop> placed;
        vis::VolumeRender::StopSpace placedSpace{};
        if (const vt_status status = stopsFrom(stops, count, space, placed, placedSpace); status != VT_OK) {
            return status;
        }
        render->setChannelTransferStops(channel, std::move(placed), placedSpace);
        return VT_OK;
    });
}

// Line integral convolution

namespace
{
    vt_status fieldOf(vt_engine* engine, const uint64_t field, EngineVolumes*& volumes, std::shared_ptr<vis::VectorField3D>& out)
    {
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        const auto it = volumes->fields.find(field);
        if (it == volumes->fields.end()) {
            return fail(VT_ERROR_NOT_FOUND, "no vector field " + std::to_string(field) + " in this engine");
        }
        out = it->second;
        return VT_OK;
    }

    vt_status keepVolume(EngineVolumes* volumes, std::shared_ptr<vis::Volume3D> volume, vtv_volume* out)
    {
        const vtv_volume id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->volumes.emplace(id, std::move(volume));
        *out = id;
        return VT_OK;
    }
}

vt_status vtv_vector_field_lic(vt_engine* engine, const uint64_t field, const vtv_lic_desc* desc, vtv_volume* out)
{
    return guarded([&]() -> vt_status {
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "nowhere to write the volume");
        }
        vis::Lic3DOptions options;
        if (desc) {
            if (desc->size < sizeof(vtv_lic_desc)) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "vtv_lic_desc.size is " + std::to_string(desc->size) +
                    ", less than this library's " + std::to_string(sizeof(vtv_lic_desc)));
            }
            if (!std::isfinite(desc->step_size) || !std::isfinite(desc->contrast) || desc->step_size < 0.0f ||
                desc->contrast < 0.0f || desc->steps < 0) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "a LIC's steps, step size and contrast must be finite and not negative");
            }
            for (int a = 0; a < 3; ++a) {
                if (desc->dims[a] < 0 || desc->dims[a] == 1 || desc->dims[a] > 4096) {
                    return fail(VT_ERROR_INVALID_ARGUMENT, "a LIC's dims are each 0 (the field's own) or 2 to 4096");
                }
                options.dims[a] = desc->dims[a];
            }
            if (desc->steps > 0) options.steps = desc->steps;
            if (desc->step_size > 0.0f) options.stepSize = desc->step_size;
            if (desc->contrast > 0.0f) options.contrast = desc->contrast;
            options.seed = desc->seed;
        }
        EngineVolumes* volumes = nullptr;
        std::shared_ptr<vis::VectorField3D> source;
        if (const vt_status status = fieldOf(engine, field, volumes, source); status != VT_OK) {
            return status;
        }
        auto volume = vis::lic3d::compute(*source, options);
        if (!volume) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the field holds no vectors, or the result would be too large");
        }
        return keepVolume(volumes, std::move(volume), out);
    });
}

vt_status vtv_vector_field_speed(vt_engine* engine, const uint64_t field, vtv_volume* out)
{
    return guarded([&]() -> vt_status {
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "nowhere to write the volume");
        }
        EngineVolumes* volumes = nullptr;
        std::shared_ptr<vis::VectorField3D> source;
        if (const vt_status status = fieldOf(engine, field, volumes, source); status != VT_OK) {
            return status;
        }
        auto volume = vis::lic3d::speedVolume(*source);
        if (!volume) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the field holds no vectors");
        }
        return keepVolume(volumes, std::move(volume), out);
    });
}

vt_status vtv_volume_render_set_detail(vt_engine* engine, const vt_entity entity, const vtv_volume volume)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* render = viz<vis::VolumeRender>(*e);
        if (!render) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no volumeRender");
        }
        std::shared_ptr<vis::Volume3D> source;
        if (volume != 0) {
            const std::lock_guard lock(enginesMutex);
            const auto it = volumes->volumes.find(volume);
            if (it == volumes->volumes.end()) {
                return fail(VT_ERROR_NOT_FOUND, "no volume " + std::to_string(volume) + " in this engine");
            }
            source = it->second;
        }
        render->setDetailVolume(std::move(source));
        return VT_OK;
    });
}

// Selections

vt_status vtv_selection_create(vt_engine* engine, vtv_selection* out)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        if (!out) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        const vtv_selection id = nextVolume.fetch_add(1);
        const std::lock_guard lock(enginesMutex);
        volumes->selections.emplace(id, std::make_shared<vis::Selection>());
        *out = id;
        return VT_OK;
    });
}

vt_status vtv_selection_release(vt_engine* engine, const vtv_selection selection)
{
    return guarded([&]() -> vt_status {
        EngineVolumes* volumes = nullptr;
        if (const vt_status status = volumesOf(engine, volumes); status != VT_OK) {
            return status;
        }
        const std::lock_guard lock(enginesMutex);
        if (volumes->selections.erase(selection) == 0) {
            return fail(VT_ERROR_NOT_FOUND, "no selection " + std::to_string(selection) + " in this engine");
        }
        return VT_OK;
    });
}

vt_status vtv_selection_set(vt_engine* engine, const vtv_selection selection, const vtv_selection_kind kind,
    const uint32_t* indices, const size_t count)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<vis::Selection> target;
        if (const vt_status status = selectionOf(engine, selection, target); status != VT_OK) {
            return status;
        }
        if (count > 0 && !indices) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no indices");
        }
        const std::span<const uint32_t> given(indices, count);
        if (kind == VTV_SELECTED) {
            target->select(given);
        } else if (kind == VTV_HIGHLIGHTED) {
            target->highlight(given);
        } else if (kind == VTV_FILTERED) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "what is filtered is set a source at a time: vtv_selection_set_filter");
        } else {
            return fail(VT_ERROR_INVALID_ARGUMENT, "unknown selection kind " + std::to_string(static_cast<int>(kind)));
        }
        return VT_OK;
    });
}

vt_status vtv_selection_set_filter(vt_engine* engine, const vtv_selection selection, const uint64_t source,
    const uint32_t* indices, const size_t count)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<vis::Selection> target;
        if (const vt_status status = selectionOf(engine, selection, target); status != VT_OK) {
            return status;
        }
        if (count > 0 && !indices) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no indices");
        }
        target->setFilter(source, std::span<const uint32_t>(indices, count));
        return VT_OK;
    });
}

vt_status vtv_selection_get(vt_engine* engine, const vtv_selection selection, const vtv_selection_kind kind,
    uint32_t* buffer, const size_t capacity, size_t* count)
{
    return guarded([&]() -> vt_status {
        std::shared_ptr<vis::Selection> target;
        if (const vt_status status = selectionOf(engine, selection, target); status != VT_OK) {
            return status;
        }
        if (kind != VTV_SELECTED && kind != VTV_HIGHLIGHTED && kind != VTV_FILTERED) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "unknown selection kind " + std::to_string(static_cast<int>(kind)));
        }
        const std::vector<uint32_t> indices =
            (kind == VTV_SELECTED ? target->selected() : kind == VTV_HIGHLIGHTED ? target->highlighted() : target->filtered())
                .indices();
        if (count) {
            *count = indices.size();
        }
        if (!buffer) {
            return VT_OK;
        }
        const size_t written = std::min(indices.size(), capacity);
        std::copy_n(indices.begin(), written, buffer);
        if (written < indices.size()) {
            return fail(VT_ERROR_BUFFER_TOO_SMALL, "the selection holds " + std::to_string(indices.size()) + " indices");
        }
        return VT_OK;
    });
}

vt_status vtv_entity_set_selection(vt_engine* engine, const vt_entity entity, const vtv_selection selection)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::Streamlines>(*e);
        auto* paths = pathsOf(*e);
        if (!lines && !paths) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no streamlines, pathlines or streaklines");
        }
        std::shared_ptr<vis::Selection> source;
        if (selection != 0) {
            if (const vt_status status = selectionOf(engine, selection, source); status != VT_OK) {
                return status;
            }
        }
        if (lines) lines->setSelection(source);
        if (paths) paths->setSelection(source);
        if (auto* streaks = alsoStreaks(*e, paths)) streaks->setSelection(source);
        return VT_OK;
    });
}

vt_status vtv_entity_line_at(vt_engine* engine, const vt_entity entity, const vt_vec3 point, int32_t* found, uint32_t* index)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::Streamlines>(*e);
        auto* paths = pathsOf(*e);
        if (!lines && !paths) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no streamlines, pathlines or streaklines");
        }
        if (!found || !index) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "no output");
        }
        if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
            return fail(VT_ERROR_INVALID_ARGUMENT, "the point is not finite");
        }
        // The lines are in the entity's own space: the point goes there through its transform.
        const Vector3 local = e->worldTransform().inverse().transformPoint(Vector3(point.x, point.y, point.z));
        const vis::Vec3f p{local.getX(), local.getY(), local.getZ()};
        // The nearer of the two kinds' nearest hits.
        float best = std::numeric_limits<float>::max();
        *found = 0;
        for (const vis::TracedLines* traced : {static_cast<const vis::TracedLines*>(lines), static_cast<const vis::TracedLines*>(paths)}) {
            uint32_t seed = 0;
            float distance = 0.0f;
            if (traced && traced->nearestLine(p, seed, &distance) && distance < best) {
                best = distance;
                *index = seed;
                *found = 1;
            }
        }
        return VT_OK;
    });
}

// Why lines end

vt_status vtv_entity_lines_ending(vt_engine* engine, const vt_entity entity, const vtv_line_end reason, uint32_t* buffer,
    const size_t capacity, size_t* count)
{
    return guarded([&]() -> vt_status {
        Entity* e = nullptr;
        if (const vt_status status = entityOf(engine, entity, e); status != VT_OK) {
            return status;
        }
        auto* lines = viz<vis::Streamlines>(*e);
        auto* paths = pathsOf(*e);
        if (!lines && !paths) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no streamlines, pathlines or streaklines");
        }
        vis::LineEnd end;
        switch (reason) {
            case VTV_LINE_END_STEP_LIMIT: end = vis::LineEnd::StepLimit; break;
            case VTV_LINE_END_LEFT_DOMAIN: end = vis::LineEnd::LeftDomain; break;
            case VTV_LINE_END_SLOW_SAMPLE: end = vis::LineEnd::SlowSample; break;
            case VTV_LINE_END_STALLED: end = vis::LineEnd::Stalled; break;
            case VTV_LINE_END_CLOSED: end = vis::LineEnd::Closed; break;
            case VTV_LINE_END_TIME_LIMIT: end = vis::LineEnd::TimeLimit; break;
            default:
                return fail(VT_ERROR_INVALID_ARGUMENT, "unknown line end " + std::to_string(static_cast<int>(reason)));
        }
        // Both kinds' lines, each index once, in order.
        std::vector<uint32_t> indices;
        if (lines) indices = lines->linesEnding(end);
        if (paths) {
            const std::vector<uint32_t> more = paths->linesEnding(end);
            indices.insert(indices.end(), more.begin(), more.end());
            std::sort(indices.begin(), indices.end());
            indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
        }
        if (count) {
            *count = indices.size();
        }
        if (!buffer) {
            return VT_OK;
        }
        const size_t written = std::min(indices.size(), capacity);
        std::copy_n(indices.begin(), written, buffer);
        if (written < indices.size()) {
            return fail(VT_ERROR_BUFFER_TOO_SMALL, std::to_string(indices.size()) + " lines end that way");
        }
        return VT_OK;
    });
}
