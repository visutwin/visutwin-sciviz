// SPDX-License-Identifier: Apache-2.0
// Copyright 2025-2026 Arnis Lektauers
//
// The vertex layouts the bridges and components write, with their attributes declared: Metal
// infers a layout from its stride, Vulkan needs the elements.

#pragma once

#include <memory>

#include "platform/graphics/vertexFormat.h"

namespace vis
{
    /// 56 bytes: position, normal, uv0, tangent, uv1.
    inline std::shared_ptr<visutwin::canvas::VertexFormat> standardVertexFormat()
    {
        using visutwin::canvas::VertexFormat;
        return std::make_shared<VertexFormat>(56, VertexFormat::standardElements(), true, false);
    }

    /// 72 bytes: the standard vertex followed by a float4 colour.
    inline std::shared_ptr<visutwin::canvas::VertexFormat> coloredVertexFormat()
    {
        using namespace visutwin::canvas;
        auto elements = VertexFormat::standardElements();
        elements.push_back({VertexSemantic::SEMANTIC_COLOR, VertexDataType::TYPE_FLOAT32, 4, 56});
        return std::make_shared<VertexFormat>(72, std::move(elements), true, false);
    }

    /// 80 bytes an instance: the model matrix and a base colour.
    inline std::shared_ptr<visutwin::canvas::VertexFormat> colorInstanceFormat()
    {
        using namespace visutwin::canvas;
        auto elements = VertexFormat::instanceMatrixElements();
        // The colour follows the matrix columns' locations (forward-vertex.slang).
        elements.push_back({VertexSemantic::SEMANTIC_ATTR9, VertexDataType::TYPE_FLOAT32, 4, 64});
        return std::make_shared<VertexFormat>(VertexFormat::INSTANCING_MATRIX_COLOR_SIZE, std::move(elements), false, true);
    }
}
