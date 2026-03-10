//
// Volume shader composer — assembles MSL source from a base raycaster template
// and a set of ShaderComponent instances via segment injection markers.
//
// Follows the ProgramLibrary FNV-1a hashing + per-variant caching pattern.
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "shaderComponent.h"

namespace visutwin::canvas
{
    class GraphicsDevice;
    class Shader;
}

namespace vis
{
    /// Layout metadata produced by the composer after assembling a shader variant.
    struct VolumeShaderConfig
    {
        /// Total size of the ComponentUniforms buffer (0 if no component uniforms).
        uint32_t totalUniformSize = 0;

        /// Byte offset where component uniform fields begin in the buffer.
        uint32_t componentUniformOffset = 0;

        /// Per-field layout information for packing CPU-side uniform data.
        struct ResolvedField
        {
            std::string componentId;
            std::string name;
            std::string type;
            uint32_t offset = 0;     ///< byte offset within the ComponentUniforms buffer
            uint32_t sizeBytes = 0;
        };
        std::vector<ResolvedField> resolvedFields;

        /// All texture slots declared by components (for binding beyond slot 0).
        std::vector<ComponentTextureSlot> allTextureSlots;

        /// FNV-1a variant key (same algorithm as ProgramLibrary).
        uint64_t variantKey = 0;
    };

    /**
     * Assembles complete MSL source from a base raycaster template and
     * ShaderComponent instances.  Caches compiled shaders by variant key.
     *
     * The base template provides:
     *   - Vertex input/output structs
     *   - Base VolumeRaycastUniforms struct (256 bytes at buffer(5))
     *   - intersectAABB() helper
     *   - Full-screen triangle vertex shader
     *   - Fragment shader skeleton (ray reconstruction, local-space transform,
     *     ray-AABB, scene depth clip, setup, march loop, return)
     *
     * Seven injection markers:
     *   @COMPONENT_DEFINES    — preprocessor #defines from components
     *   @COMPONENT_UNIFORMS   — MSL struct declaration for component uniforms
     *   @HELPER_FUNCTIONS     — component helper functions (after intersectAABB)
     *   @TEXTURE_PARAMS       — additional fragment function texture parameters
     *   @UNIFORM_PARAMS       — additional fragment function buffer parameters
     *   @SEGMENT_SETUP        — per-ray initialization (before march loop)
     *   @SEGMENT_LOOP         — per-sample processing (inside loop)
     *   @SEGMENT_POST         — final output computation (after loop)
     */
    class VolumeShaderComposer
    {
    public:
        /// Compose final MSL source from the base template and the given components.
        /// Populates configOut with uniform layout, texture slots, and variant key.
        [[nodiscard]] std::string compose(
            const std::vector<std::shared_ptr<ShaderComponent>>& components,
            VolumeShaderConfig& configOut) const;

        /// Get or compile a shader for the given component set.
        /// Returns a cached shader if the variant key matches a previous call.
        [[nodiscard]] std::shared_ptr<visutwin::canvas::Shader> getOrCreateShader(
            visutwin::canvas::GraphicsDevice* device,
            const std::vector<std::shared_ptr<ShaderComponent>>& components,
            VolumeShaderConfig& configOut);

        /// Clear the shader cache (e.g., on device reset).
        void clearCache();

    private:
        /// Compute FNV-1a variant key from component identifiers.
        [[nodiscard]] static uint64_t computeVariantKey(
            const std::vector<std::shared_ptr<ShaderComponent>>& components);

        /// Return the base raycaster MSL template with injection markers.
        [[nodiscard]] static std::string baseTemplate();

        /// Build the ComponentUniforms MSL struct from all component fields.
        /// Updates configOut with resolved field offsets.
        [[nodiscard]] static std::string buildComponentUniformsStruct(
            const std::vector<std::shared_ptr<ShaderComponent>>& components,
            VolumeShaderConfig& configOut);

        /// Replace a marker in source with the given replacement string.
        static void replaceMarker(std::string& source,
            const std::string& marker, const std::string& replacement);

        /// Per-variant shader cache (variant key -> compiled shader).
        std::unordered_map<uint64_t, std::shared_ptr<visutwin::canvas::Shader>> _cache;
    };

}  // namespace vis
