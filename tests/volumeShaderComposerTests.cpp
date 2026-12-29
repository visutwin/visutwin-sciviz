// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// Text-level checks of the volume raymarch shader composer (slot placement by priority, uniforms);
// compilation and rendering are covered by vizCapiGpuTests.c.

#include <clocale>
#include <iostream>
#include <locale>
#include <memory>
#include <string>
#include <vector>

#include "support/check.h"
#include "viz/rendering/sliceShader.h"
#include "viz/rendering/volumeShaderComponents.h"
#include "viz/rendering/volumeShaderComposer.h"

using namespace vis;
using namespace vis::test;

namespace
{
    /// A component of one Sample piece, "// <mark>", at a priority, with `uniformCount` uniforms
    /// that it fills with `fill`.
    class Marked final : public VolumeShaderComponent
    {
    public:
        Marked(std::string id, const int priority, const int uniformCount = 0, const float fill = 0.0f)
            : _id(std::move(id)), _priority(priority), _uniformCount(uniformCount), _fill(fill)
        {
        }

        [[nodiscard]] std::string id() const override { return _id; }
        [[nodiscard]] std::vector<VolumeShaderSegment> segments() const override
        {
            return {{VolumeShaderSlot::Sample, _priority, "// mark " + _id + "\n"}};
        }
        [[nodiscard]] std::vector<std::string> uniforms() const override
        {
            std::vector<std::string> names;
            for (int i = 0; i < _uniformCount; ++i) names.push_back(_id + "U" + std::to_string(i));
            return names;
        }
        void writeUniforms(const std::span<float> out) const override
        {
            for (auto& v : out) v = _fill;
        }

    private:
        std::string _id;
        int _priority;
        int _uniformCount;
        float _fill;
    };

    using List = std::vector<std::shared_ptr<VolumeShaderComponent>>;

    size_t at(const std::string& text, const std::string& what) { return text.find(what); }
    bool has(const std::string& text, const std::string& what) { return at(text, what) != std::string::npos; }
}

int main()
{
    std::cout << std::unitbuf;

    std::cout << "the template\n";
    {
        const auto bare = composeVolumeShader(List{});
        check(bare.key.empty() && bare.uniformFloatCount == 0 && !has(bare.source, "//@"),
            "with no components every slot is filled (with nothing): no marker is left");
        check(has(bare.source, "volumeRenderFragment") && has(bare.source, "value < -1.0e30"),
            "what every variant shares is there: the march, missing samples skipped");
    }

    std::cout << "\nfloat textures the device cannot filter\n";
    {
        const List list{std::make_shared<VolumeCompositeComponent>(), std::make_shared<VolumeDetailComponent>(),
            std::make_shared<VolumeSkipComponent>()};
        const auto filtered = composeVolumeShader(list);
        const auto blended = composeVolumeShader(list, true);
        check(!has(filtered.source, "GetDimensions") && has(filtered.source, "#define vizSampleVolume(lane, uvw, decode)"),
            "filtered by the sampler, a sample is one read");
        check(has(blended.source, "float vizSampleVolume(uint lane, float3 uvw, float4 decode)") && has(blended.source, "float4 vizSampleFlat(uint lane, float2 uv)") &&
                  !has(blended.source, "//@"),
            "blended in the shader, the volume and the lookup tables are read texel by texel");
        check(has(blended.source, "#define VIZ_TEXTURE_OCCUPANCY(uvw) VT_MAP_VOLUME_SAMPLE_LEVEL") &&
                  has(blended.source, "#define VIZ_TEXTURE_DETAIL(uvw) vizSampleVolume("),
            "the occupancy grid stays one read a cell; a component's own volume is blended");
        check(blended.key == filtered.key + "+blend", "and the variant's key says so");
        check(!has(sliceShaderSource(), "GetDimensions") && has(sliceShaderSource(true), "GetDimensions") &&
                  !has(sliceShaderSource(true), "//@"),
            "the slice shader has the same two forms");
        check(!has(sliceShaderSource(), "//@") && !has(sliceShaderSource(false, true), "//@") &&
                  !has(sliceShaderSource(false, true), "SV_Target") && has(sliceShaderSource(false, true), "discard"),
            "and one for its depth, which writes no colour but discards");
    }

    std::cout << "\norder\n";
    {
        const List list{std::make_shared<Marked>("late", 900), std::make_shared<Marked>("first", 100),
            std::make_shared<Marked>("tieA", 500), std::make_shared<Marked>("tieB", 500)};
        const auto shader = composeVolumeShader(list);
        const std::string& s = shader.source;
        check(at(s, "// mark first") < at(s, "// mark tieA") && at(s, "// mark tieA") < at(s, "// mark tieB") &&
                  at(s, "// mark tieB") < at(s, "// mark late"),
            "pieces run by priority, lowest first; equal priorities in the order the components were given");
        check(shader.key == "late+first+tieA+tieB", "the key is the ids in the order given");
        check(composeVolumeShader(list).source == s, "composed again, the same text");
        const size_t loop = at(s, "for (int i = 0; i < steps; i = next)");
        check(loop < at(s, "// mark first") && at(s, "// mark late") < at(s, "previousValue = value;"),
            "Sample pieces sit inside the march, before the sample becomes the previous one");

        List twice = list;
        twice.push_back(std::make_shared<Marked>("first", 100));
        twice.push_back(nullptr);
        check(composeVolumeShader(twice).source == s, "a component given twice counts once, and none (null) is passed over");
    }

    std::cout << "\nuniforms\n";
    {
        const List list{std::make_shared<Marked>("a", 500, 1, 1.0f), std::make_shared<Marked>("b", 500),
            std::make_shared<Marked>("c", 500, 2, 3.0f)};
        const auto shader = composeVolumeShader(list);
        const std::string& s = shader.source;
        check(shader.uniformFloatCount == 12 && shader.uniforms.size() == 2,
            "three float4s from the two components that have any: twelve floats");
        check(at(s, "float4 clipMax;") < at(s, "float4 aU0;") && at(s, "float4 aU0;") < at(s, "float4 cU0;") &&
                  at(s, "float4 cU0;") < at(s, "float4 cU1;") && at(s, "float4 cU1;") < at(s, "VT_DECLARE_MATERIAL_UNIFORMS"),
            "declared in volumeData after the template's own, in the components' order");
        std::vector<float> values(shader.uniformFloatCount, -1.0f);
        shader.writeUniforms(values);
        check(values == std::vector<float>{1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3}, "and each writes its own, where its fields are");
    }

    std::cout << "\nthe components\n";
    {
        auto shading = std::make_shared<VolumeShadingComponent>();
        auto iso = std::make_shared<VolumeIsosurfaceComponent>();
        shading->ambient = 0.25f;
        shading->specular = 0.5f;
        shading->shininess = 16.0f;
        iso->isovalue = 7.0f;
        iso->color = {1.0f, 0.5f, 0.25f, 0.75f};
        const List list{iso, std::make_shared<VolumeCompositeComponent>(), std::make_shared<VolumeLitComponent>(), shading};
        const auto shader = composeVolumeShader(list);
        const std::string& s = shader.source;
        check(shader.key == "isosurface+composite+lit+shading", "the full composite variant");
        const size_t surface = at(s, "// -- isosurface (300)"), classify = at(s, "// -- composite (400)"),
                     lit = at(s, "// -- lit (450)"), over = at(s, "// -- composite (500)");
        check(surface < classify && classify < lit && lit < over && over != std::string::npos,
            "a sample: the surface crossed before it, then its colour, then lit, then laid over the ray");
        check(at(s, "float3 volumeGradient(float3 uvw)") < at(s, "[shader(\"vertex\")]") &&
                  at(s, "VT_DECLARE_MAP_LANES") < at(s, "float3 volumeGradient(float3 uvw)"),
            "the shared gradient and shading are declared after the bindings and before the shaders");
        std::vector<float> values(shader.uniformFloatCount, -1.0f);
        shader.writeUniforms(values);
        check(values == std::vector<float>{7, 0, 0, 0, 1, 0.5f, 0.25f, 0.75f, 0.25f, 0.5f, 16, 0},
            "the isosurface's value and colour, then the light's numbers");

        const auto maximum = composeVolumeShader(List{std::make_shared<VolumeMaximumComponent>()});
        check(maximum.key == "maximum" && maximum.uniformFloatCount == 0 &&
                  at(maximum.source, "float best = -1.0;") < at(maximum.source, "best = max(best, s);") &&
                  at(maximum.source, "best = max(best, s);") < at(maximum.source, "VIZ_TRANSFER(best)"),
            "maximum: set up before the march, kept in it, mapped after it");
    }
    std::cout << "\ntextures of the components' own\n";
    {
        auto channels = std::make_shared<VolumeChannelsComponent>(2);
        channels->channels[0] = {.windowMin = 1.0f, .windowMax = 3.0f, .density = 5.0f, .threshold = 0.25f,
            .alphaFromTransfer = true, .dims = {4.0f, 5.0f, 6.0f}};
        const auto shader = composeVolumeShader(List{std::make_shared<VolumeCompositeComponent>(), channels});
        const std::string& s = shader.source;
        check(shader.key == "composite+channels2" && shader.error.empty() && shader.textures.size() == 3,
            "two channels: a volume each and one lookup texture between them");
        check(shader.textureSlot("CHANNEL1") == 1 && shader.textureSlot("CHANNEL2") == 3 &&
                  shader.textureSlot("CHANNELS_TRANSFER") == 4 && shader.textureSlot("NONE") == -1,
            "each is given a material slot the template leaves free, in the order asked");
        check(has(s, "#define VIZ_TEXTURE_CHANNEL1(uvw) vizSampleVolume(VT_MAP_LANE_normalMap, uvw, volumeData.decode[2])") &&
                  has(s, "#define VIZ_TEXTURE_CHANNELS_TRANSFER(uv) vizSampleFlat(VT_MAP_LANE_occlusionMap, uv)") &&
                  at(s, "#define VIZ_TRANSFER") < at(s, "#define VIZ_TEXTURE_CHANNEL1") &&
                  at(s, "#define VIZ_TEXTURE_CHANNEL1") < at(s, "struct VertexIn"),
            "and a macro to read it by, declared with the template's own");
        const size_t classify = at(s, "// -- composite (400)"), mix = at(s, "// -- channels2 (420)"),
                     over = at(s, "// -- composite (500)");
        check(classify < mix && mix < over && over != std::string::npos && has(s, "float2(sC, 0.250000)") &&
                  has(s, "float2(sC, 0.750000)"),
            "the channels are mixed into a sample between its colour and its laying over the ray, each from its own row");
        std::vector<float> values(shader.uniformFloatCount, -1.0f);
        shader.writeUniforms(values);
        check(shader.uniformFloatCount == 32 && values[0] == 1.0f && values[1] == 0.5f && values[2] == 5.0f && values[3] == 1.0f &&
                  values[4] == 4.0f && values[5] == 5.0f && values[6] == 6.0f && values[7] == 0.25f,
            "a channel's window, density and opacity rule, then its sample counts and threshold");

        // Shaded: each field lit by its own gradient, and a channel's own surface in the march.
        auto shadedChannels = std::make_shared<VolumeChannelsComponent>(2, true);
        shadedChannels->lit = true;
        shadedChannels->channels[1].isosurface = true;
        shadedChannels->channels[1].isovalue = 6.0f;
        shadedChannels->channels[1].isoColor = {0.1f, 0.2f, 0.3f, 0.4f};
        const List shadedList{std::make_shared<VolumeCompositeComponent>(), shadedChannels, std::make_shared<VolumeShadingComponent>()};
        const auto shaded = composeVolumeShader(shadedList);
        const std::string& t = shaded.source;
        std::vector<float> shadedValues(shaded.uniformFloatCount, -1.0f);
        shaded.writeUniforms(shadedValues);
        check(shaded.key == "composite+channels2s+shading" && has(t, "float3 vizChannelGradient2(float3 f)") &&
                  at(t, "float3 volumeShade(") < at(t, "float3 vizChannelGradient1(float3 f)") &&
                  at(t, "float3 vizChannelGradient2(float3 f)") < at(t, "[shader(\"vertex\")]"),
            "shaded channels declare a gradient each, after the shared shading");
        check(at(t, "float channelPrevious2 = 0.0;") < at(t, "for (int i = 0; i < steps; i = next)") &&
                  at(t, "// -- channels2s (250)") < at(t, "// -- channels2s (310)") &&
                  at(t, "// -- channels2s (310)") < at(t, "// -- composite (400)") &&
                  at(t, "// -- composite (500)") < at(t, "// -- channels2s (900)") &&
                  at(t, "// -- channels2s (900)") < at(t, "previousValue = value;"),
            "a channel's value is read first, its surface drawn before the sample's colour, its value kept after");
        check(has(t, "volumeShade(colorC, vizChannelGradient1(f), viewDir, eye + rayDir * t)") &&
                  has(t, "sampleColor = volumeShade(sampleColor, volumeGradient(uvw), viewDir, eye + rayDir * t);"),
            "lit, every field is shaded by its own gradient before the mixing");
        check(shadedValues[9] == 0.0f && shadedValues[10] == 1.0f && shadedValues[16 + 8] == 6.0f && shadedValues[16 + 9] == 1.0f &&
                  shadedValues[16 + 12] == 0.1f && shadedValues[16 + 15] == 0.4f,
            "a channel's isovalue, whether its surface is drawn, whether the fields are lit, and its colour");
        check(!has(s, "vizChannelGradient1") && !has(s, "channelPrevious1") && values[9] == 0.0f && values[10] == 0.0f,
            "channels not shaded carry none of that");

        // The scene's lights in place of the headlight.
        auto scene = std::make_shared<VolumeSceneShadingComponent>(true);
        scene->ambient = 0.1f;
        scene->lights.resize(9);
        scene->lights[1].kind = VolumeSceneShadingComponent::LightKind::Spot;
        scene->lights[1].range = 7.0f;
        scene->lights[1].sun = 1;
        scene->suns[1].cascades = 3.0f;
        const List sceneList{std::make_shared<VolumeCompositeComponent>(), std::make_shared<VolumeLitComponent>(), scene};
        const auto sceneLit = composeVolumeShader(sceneList);
        std::vector<float> sceneValues(sceneLit.uniformFloatCount, -1.0f);
        sceneLit.writeUniforms(sceneValues);
        const auto lightTexels = scene->lightTexels();
        check(sceneLit.key == "composite+lit+sceneShadingReceiving" && has(sceneLit.source, "float4 vizSuns[18];") &&
                  has(sceneLit.source, "float4 vizLamps[2];") &&
                  sceneLit.uniformFloatCount == VolumeSceneShadingComponent::sunsAt() + 72 + 8,
            "array uniforms are declared and counted whole");
        check(sceneValues[0] == 0.1f && sceneValues[3] == 8.0f && lightTexels[24 + 3] == 2.0f && lightTexels[24 + 7] == 7.0f &&
                  lightTexels[24 + 15] == 1.0f && lightTexels[24 + 20] == -1.0f && sceneValues[VolumeSceneShadingComponent::sunsAt() + 36 + 32] == 3.0f,
            "eight lights at most, a kind, a range and a shadow map each");
        const auto unshadowed = composeVolumeShader(List{std::make_shared<VolumeCompositeComponent>(), std::make_shared<VolumeLitComponent>(),
            std::make_shared<VolumeSceneShadingComponent>()});
        check(has(sceneLit.source, "shadowMap1") && has(sceneLit.source, "clusterShadowAtlas") && !has(unshadowed.source, "shadowMap0") &&
                  !has(unshadowed.source, "clusterShadowAtlas") && unshadowed.key != sceneLit.key &&
                  has(sceneLit.source, "#define VIZ_TEXTURE_LIGHT(uvw) VT_MAP_VOLUME_SAMPLE_LEVEL("),
            "shadow maps are read only by the variant that receives them");

        // A lamp's place in the atlas, two floats of it, read back as the shader does.
        {
            scene->lamps[1] = {0.25f, 0.6875f, 0.125f};
            scene->lamps[2] = {0.0f, 0.0f, 1.0f};
            std::array<float, 8> packed{};
            scene->writeLamps(packed);
            const auto unpacked = [&packed](const size_t i) {
                const float x = packed[i * 2], y = packed[i * 2 + 1], hx = std::floor(x / 65536.0f), hy = std::floor(y / 65536.0f);
                return std::array<float, 3>{(x - hx * 65536.0f) / 65536.0f, (y - hy * 65536.0f) / 65536.0f, (hx * 256.0f + hy + 1.0f) / 65536.0f};
            };
            check(packed[0] == -1.0f && packed[6] == -1.0f && unpacked(1) == std::array<float, 3>{0.25f, 0.6875f, 0.125f} &&
                      unpacked(2) == std::array<float, 3>{0.0f, 0.0f, 1.0f},
                "a place in the shadow atlas survives its packing, and none is told apart");
        }

        // A later cascade, from the first by its scale and offset.
        {
            auto& sun = scene->suns[0];
            sun.cascades = 2.0f;
            const float turn[3][3] = {{0.8f, 0.0f, -0.6f}, {0.36f, 0.8f, 0.48f}, {0.48f, -0.6f, 0.64f}};
            const float scale[2][3] = {{0.05f, 0.05f, 0.01f}, {0.0125f, 0.0125f, 0.004f}};
            const float offset[2][3] = {{0.2f, 0.3f, 0.5f}, {0.7f, 0.21f, 0.45f}};
            for (size_t c = 0; c < 2; ++c) {
                for (size_t axis = 0; axis < 3; ++axis) {
                    for (size_t k = 0; k < 3; ++k) sun.matrices[c * 16 + k * 4 + axis] = turn[axis][k] * scale[c][axis];
                    sun.matrices[c * 16 + 12 + axis] = offset[c][axis];
                }
            }
            std::vector<float> packed(72);
            scene->writeSuns(packed);
            const float p[3] = {3.0f, -2.0f, 7.0f};
            bool same = true;
            for (size_t axis = 0; axis < 3; ++axis) {
                float first = packed[axis * 4 + 3], want = offset[1][axis];
                for (size_t k = 0; k < 3; ++k) {
                    first += packed[axis * 4 + k] * p[k];
                    want += turn[axis][k] * scale[1][axis] * p[k];
                }
                const float got = axis < 2 ? first * packed[12] + packed[13 + axis] : first * packed[15] + packed[24];
                same = same && near(got, want, 1.0e-5f);
            }
            check(same, "a later cascade is the first one scaled and moved");
        }

        // The most a volume can be drawn with fits what a draw can pass: 1104 bytes, 464 of them the template's.
        {
            const auto most = std::make_shared<VolumeChannelsComponent>(3, true);
            for (const bool bricks : {false, true}) {
                const auto all = composeVolumeShader(List{std::make_shared<VolumeIsosurfaceComponent>(), std::make_shared<VolumeCompositeComponent>(), most,
                    std::make_shared<VolumeDetailComponent>(), std::make_shared<VolumeGradientOpacityComponent>(), scene, std::make_shared<VolumeSkipComponent>()},
                    false, bricks);
                check(all.error.empty() && 464 + all.uniformFloatCount * 4 <= 1104, "everything at once has its textures and its uniforms");
            }
        }

        // A volume in bricks.
        const auto bricked = composeVolumeShader(List{std::make_shared<VolumeCompositeComponent>()}, false, true);
        const auto plain = composeVolumeShader(List{std::make_shared<VolumeCompositeComponent>()});
        check(bricked.key == "composite+bricks" && has(bricked.source, "volumeData.brickAtlas.xyz") && !has(plain.source, "volumeData.brickAtlas.xyz") &&
                  has(plain.source, "vizNext(uvw) vizSampleVolume(") && has(bricked.source, "vizNext(uvw) vizBricks("),
            "read through the index, the next frame's too");

        // More textures than there are lanes: composed, with the reason, the rest reading nothing.
        List many;
        for (int i = 0; i < 4; ++i) {
            struct Greedy final : VolumeShaderComponent
            {
                int n;
                explicit Greedy(const int n) : n(n) {}
                std::string id() const override { return "greedy" + std::to_string(n); }
                std::vector<VolumeShaderSegment> segments() const override { return {}; }
                std::vector<VolumeShaderTexture> textures() const override
                {
                    return {{"G" + std::to_string(n) + "A"}, {"G" + std::to_string(n) + "B"}, {"G" + std::to_string(n) + "C",
                        VolumeShaderTexture::Kind::Flat}};
                }
            };
            many.push_back(std::make_shared<Greedy>(i));
        }
        const auto crowded = composeVolumeShader(many);
        check(crowded.textures.size() == 12 && crowded.textureSlot("G2C") >= 0 && crowded.textureSlot("G3C") == -1 &&
                  !crowded.error.empty() && has(crowded.source, "#define VIZ_TEXTURE_G3C(uv) float4(0.0, 0.0, 0.0, 0.0)"),
            "a tenth texture has no lane: the shader says so and that one reads nothing");
        auto detail = std::make_shared<VolumeDetailComponent>();
        detail->windowMin = 2.0f;
        detail->windowMax = 4.0f;
        detail->colorStrength = 0.75f;
        detail->opacityStrength = 0.25f;
        detail->dims = {8.0f, 9.0f, 10.0f};
        // Kept: the composed shader points at its components.
        const List streakedList{std::make_shared<VolumeCompositeComponent>(), channels, detail,
            std::make_shared<VolumeLitComponent>(), std::make_shared<VolumeShadingComponent>()};
        const auto streaked = composeVolumeShader(streakedList);
        std::vector<float> detailValues(streaked.uniformFloatCount, -1.0f);
        streaked.writeUniforms(detailValues);
        check(streaked.key == "composite+channels2+detail+lit+shading" && streaked.textureSlot("DETAIL") == 7 &&
                  at(streaked.source, "// -- channels2 (420)") < at(streaked.source, "// -- detail (430)") &&
                  at(streaked.source, "// -- detail (430)") < at(streaked.source, "// -- lit (450)") &&
                  detailValues[32] == 2.0f && detailValues[33] == 0.5f && detailValues[34] == 0.75f && detailValues[35] == 0.25f &&
                  detailValues[36] == 8.0f,
            "a detail volume scales the mixed sample before it is lit, from the next free slot");
        check(composeVolumeShader(List{std::make_shared<VolumeCompositeComponent>()}).textures.empty(),
            "a shader with no such component has none");

        // Empty-space skipping, given last: before the volume is read, and the others' slots kept.
        auto skip = std::make_shared<VolumeSkipComponent>();
        skip->cells = {6.0f, 5.0f, 4.0f};
        List skippedList = streakedList;
        skippedList.push_back(skip);
        const auto skipped = composeVolumeShader(skippedList);
        std::vector<float> skipValues(skipped.uniformFloatCount, -1.0f);
        skipped.writeUniforms(skipValues);
        const std::string& k = skipped.source;
        check(skipped.key == "composite+channels2+detail+lit+shading+skip" && skipped.error.empty() &&
                  skipped.textureSlot("DETAIL") == 7 && skipped.textureSlot("OCCUPANCY") == 13,
            "skipping takes the slot after the others', which keep theirs");
        check(at(k, "for (int i = 0; i < steps; i = next)") < at(k, "// -- skip (500)") &&
                  at(k, "// -- skip (500)") < at(k, "const float value = VIZ_VOLUME(uvw);") && has(k, "next = max(next,") &&
                  !has(streaked.source, "VIZ_TEXTURE_OCCUPANCY"),
            "its piece runs once a sample, before the volume is read, and may raise the sample marched to next");
        check(skipValues[skipValues.size() - 4] == 6.0f && skipValues[skipValues.size() - 3] == 5.0f &&
                  skipValues[skipValues.size() - 2] == 4.0f, "its uniform is the grid's cells");

        // Gradient opacity: the first volume's opacity scaled before anything is mixed into it.
        auto gradient = std::make_shared<VolumeGradientOpacityComponent>();
        gradient->gradientMax = 8.0f;
        const List gradientList{std::make_shared<VolumeCompositeComponent>(), std::make_shared<VolumeLitComponent>(), gradient,
            std::make_shared<VolumeShadingComponent>()};
        const auto graded = composeVolumeShader(gradientList);
        std::vector<float> gradientValues(graded.uniformFloatCount, -1.0f);
        graded.writeUniforms(gradientValues);
        const std::string& g = graded.source;
        check(graded.key == "composite+lit+gradientOpacity+shading" && graded.error.empty() &&
                  graded.textureSlot("GRADIENT_OPACITY") == 1 && has(g, "float4 vizGradientOpacity;"),
            "gradient opacity adds a lookup texture and a uniform");
        check(at(g, "// -- composite (400)") < at(g, "// -- gradientOpacity (410)") &&
                  at(g, "// -- gradientOpacity (410)") < at(g, "// -- lit (450)") && at(g, "// -- lit (450)") < at(g, "// -- composite (500)") &&
                  has(g, "sampleOpacity *= VIZ_TEXTURE_GRADIENT_OPACITY("),
            "its piece scales the sample's opacity after it is classified, before it is lit and composited");
        check(gradientValues[0] == 0.125f && gradientValues[1] == 256.0f, "its uniform is 1 / the largest gradient and the table's size");
    }

    std::cout << "locale and empty channels\n";
    {
        // Under a decimal-comma locale the transfer row must still be written with a point.
        const std::locale before;
        const std::string cBefore = std::setlocale(LC_ALL, nullptr);
        bool comma = false;
        for (const char* name : {"de_DE.UTF-8", "de_DE", "fr_FR.UTF-8", "lv_LV.UTF-8"}) {
            try {
                std::locale::global(std::locale(name));
                comma = std::to_string(0.5).find(',') != std::string::npos;
            } catch (const std::exception&) {
            }
            if (comma) break;
        }
        const auto shader = composeVolumeShader(List{std::make_shared<VolumeCompositeComponent>(), std::make_shared<VolumeChannelsComponent>(2)});
        std::locale::global(before);
        std::setlocale(LC_ALL, cBefore.c_str());
        if (!comma) {
            std::cout << "  (no decimal-comma locale here: checked under the default one)\n";
        }
        check(has(shader.source, "VIZ_TEXTURE_CHANNELS_TRANSFER(float2(sC, 0.250000))") &&
                  has(shader.source, "VIZ_TEXTURE_CHANNELS_TRANSFER(float2(sC, 0.750000))") && !has(shader.source, "0,250000"),
            "numbers in the shader text are written with a decimal point under a decimal-comma locale");

        // A shaded component with no channels declares no vizChannelIso1, so must not read it.
        const auto empty = std::make_shared<VolumeChannelsComponent>(0, true);
        const auto none = composeVolumeShader(List{std::make_shared<VolumeCompositeComponent>(), empty, std::make_shared<VolumeShadingComponent>()});
        check(none.error.empty() && empty->uniforms().empty() && !has(none.source, "vizChannelIso1"),
            "a shaded channels component without channels reads no channel uniform");
    }
    return finish("volume-shader-composer");
}
