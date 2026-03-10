//
// Shader component base class for Inviwo-inspired segment injection.
//
// Components provide MSL snippets that are injected into a base shader template
// at well-defined markers.  Each component can declare helper functions,
// uniform fields, texture slots, and preprocessor defines in addition to
// the three code segments: Setup, Loop, and Post.
//
// Designed to work with VolumeShaderComposer, which assembles the final MSL
// source from a base raycaster template and a set of ShaderComponent instances.
//

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vis
{
    /// Injection point in the base shader template.
    enum class ShaderSegment
    {
        Setup,  ///< Before the ray march loop (per-ray initialization)
        Loop,   ///< Inside the march loop, after volume sample
        Post    ///< After the march loop (final output computation)
    };

    /// Describes a single field in the component's uniform struct.
    struct ComponentUniformField
    {
        std::string name;       ///< MSL field name (e.g., "isovalue")
        std::string type;       ///< MSL type ("float", "float3", etc.)
        uint32_t sizeBytes;     ///< Size in bytes (4 for float, 16 for float3 padded, etc.)
        uint32_t alignment;     ///< Alignment requirement (typically 4 or 16)
    };

    /// Describes a texture slot required by the component.
    struct ComponentTextureSlot
    {
        std::string name;       ///< MSL parameter name (e.g., "tfTexture")
        std::string type;       ///< MSL type ("texture2d<float>", "texture3d<float>")
        uint32_t slotIndex;     ///< Metal texture binding index
    };

    /**
     * Abstract base for shader components that inject MSL code into a raycaster template.
     *
     * Components are composable: multiple components can be combined by a
     * VolumeShaderComposer to produce a complete shader variant.  Each component
     * provides:
     *   - A unique identifier (used for variant key computation)
     *   - MSL code segments (Setup, Loop, Post)
     *   - Optional helper functions (placed after intersectAABB)
     *   - Optional uniform field declarations (packed into ComponentUniforms struct)
     *   - Optional texture slot declarations (added to fragment function signature)
     *   - Optional preprocessor defines
     *
     * Follows the Inviwo ShaderSegment/ShaderObject pattern adapted for Metal.
     */
    class ShaderComponent
    {
    public:
        virtual ~ShaderComponent() = default;

        /// Unique string identifier for this component (used in variant key hashing).
        [[nodiscard]] virtual std::string identifier() const = 0;

        /// Return MSL code for the given injection segment.
        /// May return an empty string if the component does not contribute to that segment.
        [[nodiscard]] virtual std::string segmentCode(ShaderSegment segment) const = 0;

        /// Optional MSL helper functions (placed after intersectAABB, before the fragment shader).
        [[nodiscard]] virtual std::string helperFunctions() const { return {}; }

        /// Optional uniform fields to be packed into the ComponentUniforms struct at buffer(6).
        [[nodiscard]] virtual std::vector<ComponentUniformField> uniformFields() const { return {}; }

        /// Optional texture slots beyond the base volume texture (slot 0).
        [[nodiscard]] virtual std::vector<ComponentTextureSlot> textureSlots() const { return {}; }

        /// Optional preprocessor #define directives (e.g., "#define VOL_USE_TF 1\n").
        [[nodiscard]] virtual std::string defines() const { return {}; }
    };

}  // namespace vis
