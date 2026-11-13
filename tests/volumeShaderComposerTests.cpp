// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Created by Arnis Lektauers on 13.11.2026
//
// The volume raymarch shader is put together from components (viz/rendering/
// volumeShaderComposer.h): pieces of Slang placed into a template's slots by priority, and float4
// uniforms added after the template's own. This checks the putting together, as text; that the
// variants compile and draw what they should is the GPU test's (vizCapiGpuTests.c).

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "support/check.h"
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
        const size_t loop = at(s, "for (int i = 0; i < steps; i++)");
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
    return finish("volume-shader-composer");
}
