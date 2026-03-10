//
// Volume shader composer — assembles MSL source from base template + components.
//
#include "volumeShaderComposer.h"

#include <algorithm>
#include <cassert>
#include <sstream>

#include "platform/graphics/graphicsDevice.h"
#include "platform/graphics/shader.h"
#include "spdlog/spdlog.h"

namespace vis
{
    namespace
    {
        /// FNV-1a 64-bit hash — same algorithm as ProgramLibrary::fnv1a64().
        uint64_t fnv1a64(const std::string& text)
        {
            uint64_t hash = 1469598103934665603ull;
            for (const char c : text) {
                hash ^= static_cast<uint8_t>(c);
                hash *= 1099511628211ull;
            }
            return hash;
        }

        /// Round up to next multiple of alignment.
        uint32_t alignUp(const uint32_t value, const uint32_t alignment)
        {
            return (value + alignment - 1) & ~(alignment - 1);
        }
    }

    // ── Base template ───────────────────────────────────────────────────────────
    //
    // This is the refactored VOLUME_RAYCAST_SOURCE with all compositing, lighting,
    // and TF code extracted into injection markers.  The template provides the ray
    // marching skeleton that all volume rendering modes share.

    std::string VolumeShaderComposer::baseTemplate()
    {
        return R"(#include <metal_stdlib>
using namespace metal;

// ── Component defines (injected) ────────────────────────────────────────────
// @COMPONENT_DEFINES

// ── Vertex input / varying ──────────────────────────────────────────────────

struct VolumeVertexIn {
    float3 position [[attribute(0)]];
    float3 normal   [[attribute(1)]];
    float2 uv0      [[attribute(2)]];
    float4 tangent   [[attribute(3)]];
    float2 uv1      [[attribute(4)]];
};

struct VolumeVarying {
    float4 position [[position]];
    float2 uv;
};

// ── Base uniforms (256 bytes at buffer(5)) ──────────────────────────────────

struct VolumeRaycastUniforms {
    float4x4 invViewProj;       // 64 bytes
    float4x4 invModel;          // 64 bytes
    float3 volumeMin;           // 12 + 4 pad = 16 bytes
    float3 volumeMax;           // 12 + 4 pad = 16 bytes
    float3 cameraPos;           // 12 + 4 pad = 16 bytes
    float stepSize;             // 4 bytes
    uint maxSteps;              // 4 bytes
    float opacityThreshold;     // 4 bytes
    float densityScale;         // 4 bytes  = 16 bytes total
    float3 lightDir;            // 12 + 4 pad = 16 bytes
    float3 lightColor;          // 12 + 4 pad = 16 bytes
    float ambient;              // 4 bytes
    float specularPower;        // 4 bytes
    float specularIntensity;    // 4 bytes
    float _pad0;                // 4 bytes  = 16 bytes total
    float3 volumeDims;          // 12 + 4 pad = 16 bytes
};                              // Grand total: 256 bytes

// ── Component uniforms (injected) ───────────────────────────────────────────
// @COMPONENT_UNIFORMS

// ── Helper functions ────────────────────────────────────────────────────────

// Ray-AABB intersection using the slab method.
// Returns float2(tNear, tFar).  If tNear > tFar the ray misses the box.
float2 intersectAABB(float3 origin, float3 invDir, float3 boxMin, float3 boxMax)
{
    float3 t0 = (boxMin - origin) * invDir;
    float3 t1 = (boxMax - origin) * invDir;
    float3 tmin = min(t0, t1);
    float3 tmax = max(t0, t1);
    float tNear = max(max(tmin.x, tmin.y), tmin.z);
    float tFar  = min(min(tmax.x, tmax.y), tmax.z);
    return float2(max(tNear, 0.0), tFar);
}

// @HELPER_FUNCTIONS

// ── Vertex shader ───────────────────────────────────────────────────────────

vertex VolumeVarying volumeRaycastVertex(VolumeVertexIn in [[stage_in]])
{
    VolumeVarying out;
    out.position = float4(in.position, 1.0);
    out.uv = in.uv0;
    return out;
}

// ── Fragment shader ─────────────────────────────────────────────────────────

fragment float4 FRAGMENT_ENTRY(
    VolumeVarying in [[stage_in]],
    texture3d<float>  volumeTexture [[texture(0)]],
    // @TEXTURE_PARAMS
    sampler           linearSampler [[sampler(0)]],
    constant VolumeRaycastUniforms& u [[buffer(5)]]
    // @UNIFORM_PARAMS
)
{
    // 1. Reconstruct world-space ray from screen UV
    float2 uv = clamp(in.uv, float2(0.0), float2(1.0));

    // Clip-space position: UV -> NDC.  Metal NDC: x,y in [-1,1], z in [0,1].
    float2 ndc = uv * 2.0 - 1.0;
    ndc.y = -ndc.y;  // flip Y for Metal's clip-space convention

    // Near plane point (z=0 in Metal NDC) and far plane point (z=1)
    float4 nearClip = float4(ndc, 0.0, 1.0);
    float4 farClip  = float4(ndc, 1.0, 1.0);

    float4 nearWorld = u.invViewProj * nearClip;
    float4 farWorld  = u.invViewProj * farClip;
    nearWorld /= nearWorld.w;
    farWorld  /= farWorld.w;

    float3 rayOrigin = nearWorld.xyz;
    float3 rayDir    = normalize(farWorld.xyz - nearWorld.xyz);

    // 2. Transform ray into volume local space
    float3 localOrigin = (u.invModel * float4(rayOrigin, 1.0)).xyz;
    float3 localDir    = normalize((u.invModel * float4(rayDir, 0.0)).xyz);
    float3 invDir      = 1.0 / (localDir + float3(1e-10));  // avoid division by zero

    // 3. Ray-AABB intersection
    float2 tHit = intersectAABB(localOrigin, invDir, u.volumeMin, u.volumeMax);
    if (tHit.x >= tHit.y) {
        return float4(0.0);  // ray misses the volume
    }

#if VOL_HAS_DEPTH_TEXTURE
    // 4. Scene depth integration — convert depth buffer value to ray distance
    float sceneDepth = depthTexture.sample(linearSampler, uv).r;
    // Reconstruct the world-space position at scene depth
    float4 sceneClip = float4(ndc, sceneDepth, 1.0);
    float4 sceneWorld = u.invViewProj * sceneClip;
    sceneWorld /= sceneWorld.w;
    // Project the scene world position into local space and find the ray parameter
    float3 localScenePos = (u.invModel * float4(sceneWorld.xyz, 1.0)).xyz;
    float tScene = dot(localScenePos - localOrigin, localDir);
    // Clamp tFar to scene depth (don't render behind opaque geometry)
    if (sceneDepth < 1.0) {  // 1.0 = far plane = no geometry
        tHit.y = min(tHit.y, tScene);
    }
    if (tHit.x >= tHit.y) {
        return float4(0.0);
    }
#endif

    // 5. Ray marching setup
    float3 volumeExtent = u.volumeMax - u.volumeMin;
    float3 texelSize = 1.0 / u.volumeDims;
    float3 viewDir = normalize(u.cameraPos - rayOrigin);  // world-space view direction

    // @SEGMENT_SETUP
    float4 result = float4(0.0);
    float t = tHit.x;

    // 6. Front-to-back ray marching
    for (uint i = 0; i < u.maxSteps && t < tHit.y; ++i) {
        float3 localPos = localOrigin + localDir * t;

        // Normalized texture coordinates [0, 1]^3
        float3 uvw = (localPos - u.volumeMin) / volumeExtent;

        // Sample volume density
        float scalar = volumeTexture.sample(linearSampler, uvw).r;

        // @SEGMENT_LOOP

        t += u.stepSize;
    }

    // @SEGMENT_POST
    return result;
}
)";
    }

    // ── compose() ───────────────────────────────────────────────────────────────

    std::string VolumeShaderComposer::compose(
        const std::vector<std::shared_ptr<ShaderComponent>>& components,
        VolumeShaderConfig& configOut) const
    {
        configOut = {};
        configOut.variantKey = computeVariantKey(components);

        std::string source = baseTemplate();

        // 1. Collect defines
        std::string allDefines;
        allDefines.reserve(512);

        // Check if any component declares a depth texture (slot 2)
        bool hasDepthTexture = false;
        for (const auto& comp : components) {
            for (const auto& slot : comp->textureSlots()) {
                if (slot.slotIndex == 2 && slot.name == "depthTexture") {
                    hasDepthTexture = true;
                }
            }
        }
        allDefines += "#define VOL_HAS_DEPTH_TEXTURE ";
        allDefines += hasDepthTexture ? "1" : "0";
        allDefines += "\n";

        for (const auto& comp : components) {
            const auto d = comp->defines();
            if (!d.empty()) {
                allDefines += d;
                if (allDefines.back() != '\n') {
                    allDefines += '\n';
                }
            }
        }

        // 2. Collect helper functions
        std::string allHelpers;
        allHelpers.reserve(2048);
        for (const auto& comp : components) {
            const auto h = comp->helperFunctions();
            if (!h.empty()) {
                allHelpers += h;
                if (allHelpers.back() != '\n') {
                    allHelpers += '\n';
                }
                allHelpers += '\n';
            }
        }

        // 3. Build ComponentUniforms struct
        std::string uniformsStruct = buildComponentUniformsStruct(components, configOut);

        // 4. Build texture parameter list
        std::string textureParams;
        std::string uniformParams;
        configOut.allTextureSlots.clear();
        for (const auto& comp : components) {
            for (const auto& slot : comp->textureSlots()) {
                configOut.allTextureSlots.push_back(slot);
                textureParams += "    ";
                textureParams += slot.type;
                textureParams += " ";
                textureParams += slot.name;
                textureParams += " [[texture(";
                textureParams += std::to_string(slot.slotIndex);
                textureParams += ")]],\n";
            }
        }

        if (configOut.totalUniformSize > 0) {
            uniformParams += ",\n    constant ComponentUniforms& comp [[buffer(6)]]";
        }

        // 5. Collect segment code
        std::string setupCode, loopCode, postCode;
        for (const auto& comp : components) {
            const auto s = comp->segmentCode(ShaderSegment::Setup);
            if (!s.empty()) {
                setupCode += "    // [" + comp->identifier() + " setup]\n";
                setupCode += s;
                if (setupCode.back() != '\n') {
                    setupCode += '\n';
                }
            }
            const auto l = comp->segmentCode(ShaderSegment::Loop);
            if (!l.empty()) {
                loopCode += "        // [" + comp->identifier() + " loop]\n";
                loopCode += l;
                if (loopCode.back() != '\n') {
                    loopCode += '\n';
                }
            }
            const auto p = comp->segmentCode(ShaderSegment::Post);
            if (!p.empty()) {
                postCode += "    // [" + comp->identifier() + " post]\n";
                postCode += p;
                if (postCode.back() != '\n') {
                    postCode += '\n';
                }
            }
        }

        // 6. Replace markers
        replaceMarker(source, "// @COMPONENT_DEFINES", allDefines);
        replaceMarker(source, "// @COMPONENT_UNIFORMS", uniformsStruct);
        replaceMarker(source, "// @HELPER_FUNCTIONS", allHelpers);
        replaceMarker(source, "// @TEXTURE_PARAMS", textureParams);
        replaceMarker(source, "// @UNIFORM_PARAMS", uniformParams);
        replaceMarker(source, "// @SEGMENT_SETUP", setupCode);
        replaceMarker(source, "// @SEGMENT_LOOP", loopCode);
        replaceMarker(source, "// @SEGMENT_POST", postCode);

        // 7. Replace fragment entry name with variant-keyed name
        const std::string entryName = "volumeRaycastFragment_" + std::to_string(configOut.variantKey);
        replaceMarker(source, "FRAGMENT_ENTRY", entryName);

        return source;
    }

    // ── getOrCreateShader() ─────────────────────────────────────────────────────

    std::shared_ptr<visutwin::canvas::Shader> VolumeShaderComposer::getOrCreateShader(
        visutwin::canvas::GraphicsDevice* device,
        const std::vector<std::shared_ptr<ShaderComponent>>& components,
        VolumeShaderConfig& configOut)
    {
        assert(device);

        const uint64_t key = computeVariantKey(components);

        const auto it = _cache.find(key);
        if (it != _cache.end()) {
            // Still populate configOut for callers that need layout info.
            configOut.variantKey = key;
            // Re-compose to get layout (cheap — only field iteration).
            // Alternatively, we could cache configOut as well, but compose()
            // is not performance-critical (called once per variant change).
            (void)compose(components, configOut);
            return it->second;
        }

        const std::string source = compose(components, configOut);
        if (source.empty()) {
            spdlog::error("VolumeShaderComposer: compose() returned empty source");
            return nullptr;
        }

        const std::string entryName = "volumeRaycastFragment_" + std::to_string(configOut.variantKey);

        visutwin::canvas::ShaderDefinition definition;
        definition.name = "VolumeRaycast_" + std::to_string(key);
        definition.vshader = "volumeRaycastVertex";
        definition.fshader = entryName;

        auto shader = visutwin::canvas::createShader(device, definition, source);
        if (!shader) {
            spdlog::error("VolumeShaderComposer: failed to compile shader variant {}", key);
            return nullptr;
        }

        _cache[key] = shader;
        spdlog::info("VolumeShaderComposer: compiled variant {} ({} components)", key, components.size());
        return shader;
    }

    void VolumeShaderComposer::clearCache()
    {
        _cache.clear();
    }

    // ── computeVariantKey() ─────────────────────────────────────────────────────

    uint64_t VolumeShaderComposer::computeVariantKey(
        const std::vector<std::shared_ptr<ShaderComponent>>& components)
    {
        // Concatenate all component identifiers and hash.
        // Order matters — different orderings produce different keys.
        std::string combined = "VolumeRaycast";
        for (const auto& comp : components) {
            combined += "|";
            combined += comp->identifier();
        }
        return fnv1a64(combined);
    }

    // ── buildComponentUniformsStruct() ──────────────────────────────────────────

    std::string VolumeShaderComposer::buildComponentUniformsStruct(
        const std::vector<std::shared_ptr<ShaderComponent>>& components,
        VolumeShaderConfig& configOut)
    {
        // Collect all uniform fields from all components.
        std::vector<ComponentUniformField> allFields;
        std::vector<std::string> fieldComponentIds;
        for (const auto& comp : components) {
            for (const auto& field : comp->uniformFields()) {
                allFields.push_back(field);
                fieldComponentIds.push_back(comp->identifier());
            }
        }

        if (allFields.empty()) {
            configOut.totalUniformSize = 0;
            configOut.componentUniformOffset = 0;
            configOut.resolvedFields.clear();
            return {};
        }

        // Build MSL struct with proper alignment (Metal std140-like rules).
        std::string msl;
        msl += "struct ComponentUniforms {\n";

        uint32_t offset = 0;
        configOut.resolvedFields.clear();
        configOut.resolvedFields.reserve(allFields.size());

        for (size_t i = 0; i < allFields.size(); ++i) {
            const auto& field = allFields[i];

            // Align the current offset
            offset = alignUp(offset, field.alignment);

            msl += "    ";
            msl += field.type;
            msl += " ";
            msl += field.name;
            msl += ";\n";

            // Add padding comment for clarity
            const uint32_t paddedSize = alignUp(field.sizeBytes, field.alignment);
            if (paddedSize > field.sizeBytes) {
                // Metal std140 pads float3 to 16 bytes, etc.
                // We rely on the MSL compiler's layout rules matching our offset computation.
            }

            VolumeShaderConfig::ResolvedField resolved;
            resolved.componentId = fieldComponentIds[i];
            resolved.name = field.name;
            resolved.type = field.type;
            resolved.offset = offset;
            resolved.sizeBytes = field.sizeBytes;
            configOut.resolvedFields.push_back(std::move(resolved));

            offset += paddedSize;
        }

        // Align total size to 16 bytes (Metal buffer alignment requirement)
        offset = alignUp(offset, 16);

        msl += "};\n";

        configOut.totalUniformSize = offset;
        configOut.componentUniformOffset = 0;  // starts at beginning of buffer(6)

        return msl;
    }

    // ── replaceMarker() ─────────────────────────────────────────────────────────

    void VolumeShaderComposer::replaceMarker(
        std::string& source,
        const std::string& marker,
        const std::string& replacement)
    {
        size_t pos = 0;
        while ((pos = source.find(marker, pos)) != std::string::npos) {
            source.replace(pos, marker.length(), replacement);
            pos += replacement.length();
        }
    }
}
