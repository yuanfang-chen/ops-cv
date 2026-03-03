/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file roi_pooling_grad_with_arg_max_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "util/math_util.h"
#include "util/shape_util.h"
#include "infershape_utils.h"

using namespace ge;

namespace {
constexpr uint32_t MAX_DIM_NUM = 4;
constexpr uint32_t GRADIN_IDX = 0;
constexpr uint32_t INPUT_X_IDX = 1;
constexpr uint32_t GRADOUT_IDX = 0;
constexpr int64_t DIM0 = 0;
constexpr int64_t DIM1 = 1;
constexpr int64_t DIM2 = 2;
constexpr int64_t DIM3 = 3;
constexpr int64_t DIMS_FOUR = 4;
} // namespace

namespace ops {

static ge::graphStatus InferShape4RoiPoolingGradWithArgMax(gert::InferShapeContext* context)
{
    OP_LOGI(context->GetNodeName(), "begin to do InferShape4RoiPoolingGradWithArgMax.");
    auto x_shape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    OP_LOGD(context->GetNodeName(), "input x shape = %s", Ops::Base::ToString(*x_shape).c_str());
    auto y_shape = context->GetOutputShape(GRADOUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);

    if (Ops::Base::IsUnknownRank(*x_shape)) {
        OP_LOGD(context->GetNodeName(), "input is UnknownRank, set output as UnknownRank.");
        OP_LOGI(context->GetNodeName(), "Do InferShape4RoiPoolingGradWithArgMax success.");
        Ops::Base::SetUnknownRank(*y_shape);
        return GRAPH_SUCCESS;
    }

    auto x_shape_size = x_shape->GetDimNum();
    OP_CHECK_IF((x_shape_size != DIMS_FOUR),
            OP_LOGE(
                context->GetNodeName(), "x's dim length should be 4, but got %s.", Ops::Base::ToString(*x_shape).c_str()),
            return ge::GRAPH_FAILED);
    y_shape->SetDimNum(x_shape_size);

    y_shape->SetDim(DIM0, x_shape->GetDim(DIM0));
    y_shape->SetDim(DIM1, x_shape->GetDim(DIM1));
    y_shape->SetDim(DIM2, x_shape->GetDim(DIM2));
    y_shape->SetDim(DIM3, x_shape->GetDim(DIM3));
    OP_LOGD(context->GetNodeName(), "output y shape = %s", Ops::Base::ToString(*y_shape).c_str());

    OP_LOGI(context->GetNodeName(), "Do InferShape4Col2im success.");
    return GRAPH_SUCCESS;
}


graphStatus InferDtype4RoiPoolingGradWithArgMax(gert::InferDataTypeContext *context)
{
    OP_LOGI(context->GetNodeName(), "begin to do InferDtype4RoiPoolingGradWithArgMax.");
    const auto gradInDTypeInfer = context->GetInputDataType(GRADIN_IDX);
    context->SetOutputDataType(GRADOUT_IDX, gradInDTypeInfer);
    OP_LOGI(context->GetNodeName(), "Do InferDtype4RoiPoolingGradWithArgMax success.");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RoiPoolingGradWithArgMax).InferShape(InferShape4RoiPoolingGradWithArgMax).InferDataType(InferDtype4RoiPoolingGradWithArgMax);
} // namespace ops