// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Marker base and concept for GPU representations held by DataHandle (a much simplified take on
// Inviwo's DataRepresentation).
//

#pragma once

#include <concepts>
#include <memory>

namespace visutwin::canvas { class GraphicsDevice; }

namespace vis
{
    /// Exists only for type-erased shared_ptr<GpuRepresentationBase> storage.
    struct GpuRepresentationBase
    {
        virtual ~GpuRepresentationBase() = default;
    };

    /// Must derive from GpuRepresentationBase and provide static `createFrom(cpuData, device)`.
    template <typename Repr, typename CpuData>
    concept GpuRepresentation =
        std::derived_from<Repr, GpuRepresentationBase> &&
        requires(const CpuData& cpu, visutwin::canvas::GraphicsDevice* dev) {
            { Repr::createFrom(cpu, dev) } -> std::convertible_to<std::shared_ptr<Repr>>;
        };

}  // namespace vis
