/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file nms_with_mask_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/shape_util.h"

using namespace ge;
namespace ops {
// ---------------- NMSWithMask Op-------------------
static graphStatus InferShape4NMSWithMask(gert::InferShapeContext* context) {
    OP_LOGD(context->GetNodeName(), "Begin to do NMSWithMaskInferShape");
    const gert::Shape *input_scores_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_scores_shape);

    constexpr size_t output_num = 3;
    for (size_t i = 0; i < output_num; i++) {
        gert::Shape *output_shape = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);
        if (i == 0) {
            constexpr int OUTPUT_DIM_NUM = 2;
            output_shape->SetDimNum(OUTPUT_DIM_NUM);
            output_shape->SetDim(0, input_scores_shape->GetDim(0));
            constexpr int OUTPUT_DIM_VALUE = 5;
            output_shape->SetDim(1, OUTPUT_DIM_VALUE);
        } else {
            output_shape->SetDimNum(1);
            output_shape->SetDim(0, input_scores_shape->GetDim(0));
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do NMSWithMaskInferShape");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4NMSWithMask(gert::InferDataTypeContext* context) {
    OP_LOGD(context->GetNodeName(), "NMSWithMask InferDataType begin");
    auto inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    context->SetOutputDataType(1, ge::DT_INT32);
    context->SetOutputDataType(2, ge::DT_UINT8);
    OP_LOGD(context->GetNodeName(), "NMSWithMask InferDataType end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(NMSWithMask)
    .InferShape(InferShape4NMSWithMask)
    .InferDataType(InferDataType4NMSWithMask);
// ---------------- NMSWithMask Op END---------------------
}  //  namespace ops

