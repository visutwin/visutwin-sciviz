// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 10.11.2026
//
// The viz C API over the canvas C API. The engine behind a vt_engine handle comes from
// vt_engine_native (which also checks the thread), failures are reported through vt_set_error so
// vt_last_error describes them, and what is kept per engine is dropped by a vt_engine_on_destroy
// callback. Every entry point catches whatever is thrown, so no exception crosses the boundary.
//
#include "visutwin/viz.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "framework/components/script/scriptComponent.h"
#include "framework/engine.h"
#include "framework/entity.h"
#include "framework/entityId.h"

#include "viz/components/isosurface.h"
#include "viz/components/volumeRender.h"
#include "viz/components/vizTypes.h"
#include "viz/volume.h"

using namespace visutwin::canvas;

namespace
{
    // The volumes of one engine, by id: the caller's references.
    struct EngineVolumes
    {
        std::unordered_map<vtv_volume, std::shared_ptr<vis::Volume3D>> volumes;
    };

    // Per engine handle; an entry goes when its engine is destroyed (onEngineDestroyed). Only
    // touched from an engine's own thread, and engines on different threads have different
    // entries, but the map itself is shared, so it is guarded.
    std::mutex enginesMutex;
    std::unordered_map<vt_engine*, EngineVolumes> engines;
    // Volume ids, unique in the process and never reused.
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

    // The engine (checked by the canvas library: the handle, the thread), or a status.
    vt_status nativeEngine(vt_engine* engine, Engine*& out)
    {
        void* native = nullptr;
        if (const vt_status status = vt_engine_native(engine, &native); status != VT_OK) {
            return status;
        }
        out = static_cast<Engine*>(native);
        return VT_OK;
    }

    // This engine's volumes, registering the destroy callback the first time.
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

    // A volume from a desc, or a status (with the reason in vt_last_error).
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

        vis::Domain3D domain{{desc->domain_min.x, desc->domain_min.y, desc->domain_min.z},
            {desc->domain_max.x, desc->domain_max.y, desc->domain_max.z}};
        const bool unset = domain.min == vis::Vec3f{0.0f, 0.0f, 0.0f} && domain.max == vis::Vec3f{0.0f, 0.0f, 0.0f};
        if (unset) {
            domain = {{0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}};
        }
        for (int axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(domain.min[axis]) || !std::isfinite(domain.max[axis]) ||
                !(domain.max[axis] > domain.min[axis])) {
                return fail(VT_ERROR_INVALID_ARGUMENT, "the volume's domain_max must be above domain_min on every axis");
            }
        }

        out.dims = {desc->dims[0], desc->dims[1], desc->dims[2]};
        out.domain = domain;
        for (int axis = 0; axis < 3; ++axis) {
            out.spacing[axis] = (domain.max[axis] - domain.min[axis]) /
                static_cast<float>(std::max(desc->dims[axis] - 1, 1));
        }
        out.data.assign(desc->data, desc->data + count);
        out.touch();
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
        // Decoded aside first, so a desc that is refused leaves the volume as it was.
        vis::Volume3D replacement;
        if (const vt_status status = volumeFrom(desc, replacement); status != VT_OK) {
            return status;
        }
        // In place: the isosurfaces extracting from it hold this same object, and its new
        // version (volumeFrom touched it) tells them to re-extract.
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
        if (!isosurface && !render) {
            return fail(VT_ERROR_NO_TARGET, "entity " + std::to_string(entity) + " has no isosurface or volumeRender");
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
        return VT_OK;
    });
}
