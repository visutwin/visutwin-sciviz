// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// A handle to shared CPU data (Volume3D, VectorField3D, ...) that lazily creates GPU
// representations and recreates them when the data's `version` advances. A much simplified take on
// Inviwo's Data<Self, Repr>; not thread-safe.
//
//   auto handle = DataHandle<Volume3D>(volumePtr);
//   const auto* gpuTex = handle.gpu<VolumeTexture3D>(device);   // null for an invalid volume
//

#pragma once

#include <cassert>
#include <memory>
#include <typeindex>
#include <unordered_map>

#include "gpuRepresentation.h"

namespace visutwin::canvas { class GraphicsDevice; }

namespace vis
{
    template <typename CpuData>
    class DataHandle
    {
    public:
        DataHandle() = default;

        explicit DataHandle(std::shared_ptr<CpuData> cpu)
            : _cpu(std::move(cpu))
        {}

        [[nodiscard]] bool valid() const { return _cpu != nullptr; }

        [[nodiscard]] const CpuData& cpu() const
        {
            assert(_cpu);
            return *_cpu;
        }

        /// Bump `version` after mutating so gpu<>() recreates representations.
        [[nodiscard]] CpuData& cpuMut()
        {
            assert(_cpu);
            return *_cpu;
        }

        [[nodiscard]] std::shared_ptr<CpuData> cpuShared() const { return _cpu; }

        /// The GPU representation, (re)created when missing or stale; null when there is no data or
        /// device, or createFrom refuses the data (an invalid volume). Repr must satisfy
        /// GpuRepresentation (static createFrom(cpu, device)).
        template <typename Repr>
            requires GpuRepresentation<Repr, CpuData>
        [[nodiscard]] const Repr* gpu(visutwin::canvas::GraphicsDevice* device) const
        {
            if (!_cpu || !device) {
                return nullptr;
            }

            const auto key = std::type_index(typeid(Repr));
            const uint64_t cpuVersion = _cpu->version;

            auto reprIt    = _representations.find(key);
            auto versionIt = _reprVersions.find(key);

            const bool needsCreate =
                reprIt == _representations.end() ||
                versionIt == _reprVersions.end() ||
                versionIt->second != cpuVersion;

            if (needsCreate) {
                // A null result is cached too, so refused data is not retried until it changes.
                std::shared_ptr<Repr> repr = Repr::createFrom(*_cpu, device);
                _representations[key] = repr;
                _reprVersions[key]    = cpuVersion;
                return repr.get();
            }

            return static_cast<const Repr*>(reprIt->second.get());
        }

        /// Whether a representation of this type exists and is current.
        template <typename Repr>
        [[nodiscard]] bool hasUpToDate() const
        {
            if (!_cpu) return false;
            const auto key = std::type_index(typeid(Repr));
            auto rIt = _representations.find(key);
            auto vIt = _reprVersions.find(key);
            return rIt != _representations.end() && rIt->second &&
                   vIt != _reprVersions.end() && vIt->second == _cpu->version;
        }

        /// Drops all cached GPU representations.
        void invalidateGpu() const
        {
            _representations.clear();
            _reprVersions.clear();
        }

    private:
        std::shared_ptr<CpuData> _cpu;

        // Mutable: the GPU cache is derived state, so gpu<>() is const.
        mutable std::unordered_map<std::type_index, std::shared_ptr<GpuRepresentationBase>> _representations;
        mutable std::unordered_map<std::type_index, uint64_t> _reprVersions;
    };

}  // namespace vis
