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
 * \file roi_pooling_with_argmax_infershape.cpp
 * \brief roi_pooling_with_argmax infershape implementation
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
using namespace std;

namespace
{
    const uint32_t INPUT_INDEX = 0;
    const uint32_t ROIS_INDEX = 1;
    const uint32_t OUTPUT_Y_INDEX = 0;
    const uint32_t OUTPUT_ARGMAX_INDEX = 1;

    const uint32_t BS_INDEX = 0;
    const uint32_t C_INDEX = 1;
    const uint32_t H_INDEX = 2;
    const uint32_t W_INDEX = 3;

    const uint32_t POOL_H_INDEX = 0;
    const uint32_t POOL_W_INDEX = 1;
    const uint32_t SPATIAL_H_INDEX = 2;
    const uint32_t SPATIAL_W_INDEX = 3;
    const uint32_t POOL_CHANNEL_INDEX = 4;

    const uint32_t DIM_NUM_ZERO = 0;
    const uint32_t DIM_NUM_ONE = 1;
    const uint32_t DIM_NUM_TWO = 2;
    const uint32_t DIM_NUM_THREE = 3;
}

namespace ops
{
    static ge::graphStatus InferShape(gert::InferShapeContext *context)
    {
        auto input_shape = context->GetInputShape(INPUT_INDEX);
        auto rois_shape = context->GetInputShape(ROIS_INDEX);
        auto output_y_shape = context->GetOutputShape(OUTPUT_Y_INDEX);
        auto output_argmax_shape = context->GetOutputShape(OUTPUT_ARGMAX_INDEX);
        if (input_shape == nullptr || rois_shape == nullptr || output_y_shape == nullptr || output_argmax_shape == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        int32_t rois_num = rois_shape->GetDim(0);
        int32_t channels = input_shape->GetDim(C_INDEX);

        auto attrsPtr = context->GetAttrs();
        if (attrsPtr == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        const int32_t *pooled_height = attrsPtr->GetAttrPointer<int32_t>(POOL_H_INDEX);
        const int32_t *pooled_width = attrsPtr->GetAttrPointer<int32_t>(POOL_W_INDEX);

        auto output_shape_length = 4;
        output_y_shape->SetDimNum(output_shape_length);
        output_y_shape->SetDim(DIM_NUM_ZERO, rois_num);
        output_y_shape->SetDim(DIM_NUM_ONE, channels);
        output_y_shape->SetDim(DIM_NUM_TWO, *pooled_height);
        output_y_shape->SetDim(DIM_NUM_THREE, *pooled_width);

        output_argmax_shape->SetDimNum(output_shape_length);
        output_argmax_shape->SetDim(DIM_NUM_ZERO, rois_num);
        output_argmax_shape->SetDim(DIM_NUM_ONE, channels);
        output_argmax_shape->SetDim(DIM_NUM_TWO, *pooled_height);
        output_argmax_shape->SetDim(DIM_NUM_THREE, *pooled_width);

        return GRAPH_SUCCESS;
    }
    static ge::graphStatus InferDataTypeRoiPoolingWithArgMax(gert::InferDataTypeContext *context)
    {
        const ge::DataType value_dtype = context->GetInputDataType(INPUT_INDEX);
        context->SetOutputDataType(OUTPUT_Y_INDEX, value_dtype);
        context->SetOutputDataType(OUTPUT_ARGMAX_INDEX, ge::DT_INT32);
        return GRAPH_SUCCESS;
    }

    IMPL_OP_INFERSHAPE(RoiPoolingWithArgMax).InferShape(InferShape).InferDataType(InferDataTypeRoiPoolingWithArgMax);
}
