/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file roi_pooling_with_argmax_infershape.cpp
 * \brief ROI Pooling With Argmax 算子推理形状与数据类型实现（风格对齐 col2im_infershape）
 */
 #include <numeric>
 #include "register/op_impl_registry.h"
 #include "log/log.h"
 #include "register/tilingdata_base.h"
 #include "util/math_util.h"
 #include "util/shape_util.h"
 #include "infershape_utils.h"

using namespace ge;

namespace ops {

constexpr int64_t INPUT_X_IDX = 0;
constexpr int64_t INPUT_ROIS_IDX = 1;
constexpr int64_t OUTPUT_Y_IDX = 0;
constexpr int64_t OUTPUT_ARGMAX_IDX = 1;
constexpr int64_t ATTR_POOLED_H_IDX = 0;
constexpr int64_t ATTR_POOLED_W_IDX = 1;
constexpr int64_t ROIPOOL_DIM_NUM = 4;
constexpr int64_t OUT_DIM_NUM_ROIS = 0;
constexpr int64_t OUT_DIM_C = 1;
constexpr int64_t OUT_DIM_POOL_H = 2;
constexpr int64_t OUT_DIM_POOL_W = 3;

static ge::graphStatus InferShape4RoiPoolingWithArgmax(gert::InferShapeContext *context)
{
    OP_LOGI(context->GetNodeName(), "begin to do InferShape4RoiPoolingWithArgmax.");

    auto x_shape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    auto rois_shape = context->GetInputShape(INPUT_ROIS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, rois_shape);
    auto y_shape = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    auto argmax_shape = context->GetOutputShape(OUTPUT_ARGMAX_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, argmax_shape);

    if (Ops::Base::IsUnknownRank(*x_shape) || Ops::Base::IsUnknownRank(*rois_shape)) {
        OP_LOGD(context->GetNodeName(), "input is UnknownRank, set output as UnknownRank.");
        Ops::Base::SetUnknownRank(*y_shape);
        Ops::Base::SetUnknownRank(*argmax_shape);
        OP_LOGI(context->GetNodeName(), "Do InferShape4RoiPoolingWithArgmax success.");
        return ge::GRAPH_SUCCESS;
    }

    auto x_dim_num = x_shape->GetDimNum();
    OP_CHECK_IF(x_dim_num != 4,
                OP_LOGE(context->GetNodeName(), "x's dim length should be 4, but got %ld.", x_dim_num),
                return ge::GRAPH_FAILED);

    auto rois_dim_num = rois_shape->GetDimNum();
    OP_CHECK_IF(rois_dim_num != 2,
                OP_LOGE(context->GetNodeName(), "rois's dim length should be 2, but got %ld.", rois_dim_num),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(rois_shape->GetDim(1) != 5,
                OP_LOGE(context->GetNodeName(), "rois's dim[1] should be 5, but got %ld.", rois_shape->GetDim(1)),
                return ge::GRAPH_FAILED);

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t *pool_h_ptr = attrs->GetAttrPointer<int64_t>(ATTR_POOLED_H_IDX);
    const int64_t *pool_w_ptr = attrs->GetAttrPointer<int64_t>(ATTR_POOLED_W_IDX);
    OP_CHECK_IF(pool_h_ptr == nullptr || pool_w_ptr == nullptr,
                OP_LOGE(context->GetNodeName(), "pooled_h or pooled_w attr is null."),
                return ge::GRAPH_FAILED);
    const int64_t pooled_h = *pool_h_ptr;
    const int64_t pooled_w = *pool_w_ptr;
    OP_CHECK_IF(pooled_h <= 0 || pooled_w <= 0,
                OP_LOGE(context->GetNodeName(), "pooled_h and pooled_w must be positive, got %ld, %ld.",
                        pooled_h, pooled_w),
                return ge::GRAPH_FAILED);

    y_shape->SetDimNum(ROIPOOL_DIM_NUM);
    y_shape->SetDim(OUT_DIM_NUM_ROIS, rois_shape->GetDim(0));
    y_shape->SetDim(OUT_DIM_C, x_shape->GetDim(1));
    y_shape->SetDim(OUT_DIM_POOL_H, pooled_h);
    y_shape->SetDim(OUT_DIM_POOL_W, pooled_w);

    argmax_shape->SetDimNum(ROIPOOL_DIM_NUM);
    argmax_shape->SetDim(OUT_DIM_NUM_ROIS, rois_shape->GetDim(0));
    argmax_shape->SetDim(OUT_DIM_C, x_shape->GetDim(1));
    argmax_shape->SetDim(OUT_DIM_POOL_H, pooled_h);
    argmax_shape->SetDim(OUT_DIM_POOL_W, pooled_w);

    OP_LOGI(context->GetNodeName(), "Do InferShape4RoiPoolingWithArgmax success.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDtype4RoiPoolingWithArgmax(gert::InferDataTypeContext *context)
{
    const auto input_dtype = context->GetInputDataType(INPUT_X_IDX);
    context->SetOutputDataType(OUTPUT_Y_IDX, input_dtype);
    context->SetOutputDataType(OUTPUT_ARGMAX_IDX, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RoiPoolingWithArgmax).InferShape(InferShape4RoiPoolingWithArgmax).InferDataType(InferDtype4RoiPoolingWithArgmax);

}  // namespace ops
