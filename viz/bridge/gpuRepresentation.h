//
// Marker base and concept for GPU representations used by DataHandle.
// Inspired by Inviwo's DataRepresentation<Owner> but vastly simplified:
// no owner back-pointer, no validity tracking, no factory registration.
//

#pragma once

#include <concepts>
#include <memory>

namespace visutwin::canvas { class GraphicsDevice; }

namespace vis
{
    /// Marker base for GPU representations stored in DataHandle.
    /// Exists only for type-erased shared_ptr<GpuRepresentationBase> storage.
    struct GpuRepresentationBase
    {
        virtual ~GpuRepresentationBase() = default;
    };

    /// Concept: a GPU representation must inherit GpuRepresentationBase and
    /// provide a static factory method `createFrom(cpuData, device)`.
    template <typename Repr, typename CpuData>
    concept GpuRepresentation =
        std::derived_from<Repr, GpuRepresentationBase> &&
        requires(const CpuData& cpu, visutwin::canvas::GraphicsDevice* dev) {
            { Repr::createFrom(cpu, dev) } -> std::convertible_to<std::shared_ptr<Repr>>;
        };

}  // namespace vis
