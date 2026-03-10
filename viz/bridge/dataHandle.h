//
// Non-invasive multi-representation data handle.
//
// Wraps a shared_ptr to CPU data (Volume3D, VectorField3D, etc.) and lazily
// materializes GPU representations on demand.  Uses the CPU data's `version`
// field to detect staleness and re-upload.
//
// Inspired by Inviwo's Data<Self, Repr> pattern, but vastly simplified:
//   - No CRTP, no factory registry, no converter graphs
//   - Single template parameter (CPU data type)
//   - GPU representations created via static Repr::createFrom(cpu, device)
//   - Thread safety not required (single-threaded rendering pipeline)
//
// Usage:
//   auto handle = DataHandle<Volume3D>(volumePtr);
//   const auto& cpuData = handle.cpu();                          // CPU access
//   const auto& gpuTex  = handle.gpu<VolumeTexture3D>(device);  // lazy GPU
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

        // ── CPU access ────────────────────────────────────────────────────

        /// True if the handle wraps a non-null CPU object.
        [[nodiscard]] bool valid() const { return _cpu != nullptr; }

        /// Read-only access to the CPU data.
        [[nodiscard]] const CpuData& cpu() const
        {
            assert(_cpu);
            return *_cpu;
        }

        /// Mutable access to the CPU data (e.g. for writing new field values).
        /// Mutating the data and incrementing `version` will cause GPU
        /// representations to be re-created on the next gpu<>() call.
        [[nodiscard]] CpuData& cpuMut()
        {
            assert(_cpu);
            return *_cpu;
        }

        /// The underlying shared_ptr, for passing through AnyData or keeping
        /// shared ownership.
        [[nodiscard]] std::shared_ptr<CpuData> cpuShared() const { return _cpu; }

        // ── GPU access (lazy materialization) ─────────────────────────────

        /// Obtain a GPU representation, creating or re-creating it if:
        ///   - it has never been created, or
        ///   - the CPU data's version has advanced since last creation.
        ///
        /// The Repr type must satisfy the GpuRepresentation concept (inherits
        /// GpuRepresentationBase, provides static createFrom(cpu, device)).
        template <typename Repr>
            requires GpuRepresentation<Repr, CpuData>
        [[nodiscard]] const Repr& gpu(visutwin::canvas::GraphicsDevice* device) const
        {
            assert(_cpu && device);

            const auto key = std::type_index(typeid(Repr));
            const uint64_t cpuVersion = _cpu->version;

            auto reprIt    = _representations.find(key);
            auto versionIt = _reprVersions.find(key);

            const bool needsCreate =
                reprIt == _representations.end() ||
                !reprIt->second ||
                versionIt == _reprVersions.end() ||
                versionIt->second != cpuVersion;

            if (needsCreate) {
                auto repr = Repr::createFrom(*_cpu, device);
                _representations[key] = repr;
                _reprVersions[key]    = cpuVersion;
                return *std::static_pointer_cast<Repr>(repr);
            }

            return *std::static_pointer_cast<Repr>(reprIt->second);
        }

        /// Check whether a GPU representation of the given type exists and
        /// is up-to-date with the CPU data's current version.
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

        /// Discard all cached GPU representations.  The next gpu<>() call
        /// will re-create them from the current CPU data.
        void invalidateGpu() const
        {
            _representations.clear();
            _reprVersions.clear();
        }

    private:
        std::shared_ptr<CpuData> _cpu;

        // Mutable because GPU materialization is conceptually const —
        // it derives a GPU cache from CPU data without modifying it.
        mutable std::unordered_map<std::type_index, std::shared_ptr<GpuRepresentationBase>> _representations;
        mutable std::unordered_map<std::type_index, uint64_t> _reprVersions;
    };

}  // namespace vis
