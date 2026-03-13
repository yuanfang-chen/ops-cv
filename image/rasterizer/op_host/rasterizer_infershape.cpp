/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rasterizer_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeRasterizer(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeRasterizer");

    constexpr size_t IDX_0 = 0;
    constexpr size_t IDX_1 = 1;

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const int64_t *width = attrs->GetAttrPointer<int64_t>(IDX_0);
    const int64_t *height = attrs->GetAttrPointer<int64_t>(IDX_1);

    // get output shapes
    gert::Shape *findicesShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, findicesShape);
    gert::Shape *baryShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, baryShape);

    // findices shape (height, width)
    findicesShape->SetDimNum(2);
    findicesShape->SetDim(0, *height);
    findicesShape->SetDim(1, *width);

    // barycentric shape (height, width, 3)
    baryShape->SetDimNum(3);
    baryShape->SetDim(0, *height);
    baryShape->SetDim(1, *width);
    baryShape->SetDim(2, 3);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeRasterizer");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Rasterizer).InferShape(InferShapeRasterizer);
} // namespace ops
