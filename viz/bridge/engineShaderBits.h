// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// Material::shaderVariantKey bits the engine exports no names for. They mirror visutwin-engine's
// scene/shader-lib/programLibrary.cpp (applyVariantKeyOptions, applyDrawOptions): keep in step with it.
#pragma once

#include <cstdint>

namespace vis
{
    /// The mesh's vertex colours tint the material.
    inline constexpr uint64_t kShaderVariantVertexColors = 1ull << 21;
    /// Per-instance model matrix and colour, from the instance buffer (MeshInstance::setInstancing).
    inline constexpr uint64_t kShaderVariantInstancing = 1ull << 33;
}
