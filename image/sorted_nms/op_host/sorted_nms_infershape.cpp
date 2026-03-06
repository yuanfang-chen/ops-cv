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
 * \file sorted_nms_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/shape_util.h"

#define SortedNMS_SORTED_OUTPUT_SELECTED_INDICES 0

using namespace ge;
using namespace Ops::Base;
namespace ops {
// ---------------- SortedNMS Op-------------------
constexpr int OUTPUT_SHAPE_RANK = 1;

static graphStatus InferShape4SortedNMS(gert::InferShapeContext* context)
{
    OP_LOGI(context->GetNodeName(), "Begin to do SortedNMS InferShape RT2.0");

    const gert::Shape* boxes_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, boxes_shape);

    gert::Shape* selected_indices_shape = context->GetOutputShape(SortedNMS_SORTED_OUTPUT_SELECTED_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, selected_indices_shape);

    selected_indices_shape->SetDimNum(OUTPUT_SHAPE_RANK);
    selected_indices_shape->SetDim(0, UNKNOWN_DIM);

    OP_LOGI("SortedNMS", "boxes_shape: (%ld, %ld). ", boxes_shape->GetDim(0), boxes_shape->GetDim(1));
    OP_LOGI("SortedNMS", "selected_indices_shape dim: %zu. ", selected_indices_shape->GetDimNum());
    OP_LOGI("SortedNMS", "selected_indices_shape shape: (%ld, )", selected_indices_shape->GetDim(0));

    OP_LOGI(context->GetNodeName(), "End to do SortedNMS InferShape");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeRange4SortedNMS(gert::InferShapeRangeContext* context)
{
    OP_LOGI(context->GetNodeName(), "Begin to do SortedNMS InferShapeRange RT2.0");

    auto boxes_range = context->GetInputShapeRange(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, boxes_range);
    auto selected_indices_range = context->GetOutputShapeRange(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, selected_indices_range);

    OP_CHECK_NULL_WITH_CONTEXT(context, boxes_range->GetMax());
    OP_CHECK_NULL_WITH_CONTEXT(context, selected_indices_range->GetMax());
    OP_CHECK_NULL_WITH_CONTEXT(context, selected_indices_range->GetMin());

    int64_t boxes_num = boxes_range->GetMax()->GetDim(0);

    selected_indices_range->GetMax()->SetDimNum(OUTPUT_SHAPE_RANK);
    selected_indices_range->GetMax()->SetDim(0, boxes_num);
    selected_indices_range->GetMin()->SetDimNum(OUTPUT_SHAPE_RANK);
    selected_indices_range->GetMin()->SetDim(0, 0);

    OP_LOGI(
        context->GetNodeName(), "Get selected_indices range MAX %s, MIN %s. ",
        ops::ToString(selected_indices_range->GetMax()).c_str(),
        ops::ToString(selected_indices_range->GetMin()).c_str());

    OP_LOGI(context->GetNodeName(), "End to do SortedNMS InferShapeRange");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SortedNMS).InferShape(InferShape4SortedNMS).InferShapeRange(InferShapeRange4SortedNMS);
// ---------------- SortedNMS Op END---------------------
} //  namespace ops
