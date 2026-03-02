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
 * \brief roi_pooling_with_argmax_infershape
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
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
constexpr int64_t N_DIM = 0;
constexpr int64_t C_DIM = 1;
constexpr int64_t H_DIM = 2;
constexpr int64_t W_DIM = 3;

static ge::graphStatus InferShape4RoiPoolingWithArgmax(gert::InferShapeContext *context) {
  OP_LOGI(context->GetNodeName(), "begin to do InferShape4RoiPoolingWithArgmax.");
  auto x_shape = context->GetInputShape(INPUT_X_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
  auto rois_shape = context->GetInputShape(INPUT_ROIS_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, rois_shape);
  auto y_shape = context->GetOutputShape(OUTPUT_Y_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
  auto argmax_shape = context->GetOutputShape(OUTPUT_ARGMAX_IDX);
  OP_CHECK_NULL_WITH_CONTEXT(context, argmax_shape);

  OP_LOGD(context->GetNodeName(), "input x shape = %s", Ops::Base::ToString(*x_shape).c_str());
  OP_LOGD(context->GetNodeName(), "input rois shape = %s", Ops::Base::ToString(*rois_shape).c_str());

  if (Ops::Base::IsUnknownRank(*x_shape) || Ops::Base::IsUnknownRank(*rois_shape)) {
    OP_LOGD(context->GetNodeName(), "input is UnknownRank, set output as UnknownRank.");
    Ops::Base::SetUnknownRank(*y_shape);
    Ops::Base::SetUnknownRank(*argmax_shape);
    OP_LOGI(context->GetNodeName(), "Do InferShape4RoiPoolingWithArgmax success.");
    return GRAPH_SUCCESS;
  }

  auto x_dim_num = x_shape->GetDimNum();
  OP_CHECK_IF((x_dim_num != ROIPOOL_DIM_NUM),
              OP_LOGE(context->GetNodeName(), "x's dim length should be 4, but got %s.",
                      Ops::Base::ToString(*x_shape).c_str()),
              return ge::GRAPH_FAILED);

  auto rois_dim_num = rois_shape->GetDimNum();
  OP_CHECK_IF((rois_dim_num < 1),
              OP_LOGE(context->GetNodeName(), "rois dim num invalid, rois_shape = %s.",
                      Ops::Base::ToString(*rois_shape).c_str()),
              return ge::GRAPH_FAILED);

  const gert::RuntimeAttrs *attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  const int64_t *pool_h_ptr = attrs->GetAttrPointer<int64_t>(ATTR_POOLED_H_IDX);
  const int64_t *pool_w_ptr = attrs->GetAttrPointer<int64_t>(ATTR_POOLED_W_IDX);
  const int64_t pool_h = (pool_h_ptr == nullptr) ? ge::UNKNOWN_DIM : *pool_h_ptr;
  const int64_t pool_w = (pool_w_ptr == nullptr) ? ge::UNKNOWN_DIM : *pool_w_ptr;

  const int64_t output_dim0 = rois_shape->GetDim(N_DIM);
  const int64_t output_dim1 = x_shape->GetDim(C_DIM);

  y_shape->SetDimNum(ROIPOOL_DIM_NUM);
  y_shape->SetDim(N_DIM, output_dim0);
  y_shape->SetDim(C_DIM, output_dim1);
  y_shape->SetDim(H_DIM, pool_h);
  y_shape->SetDim(W_DIM, pool_w);

  argmax_shape->SetDimNum(ROIPOOL_DIM_NUM);
  argmax_shape->SetDim(N_DIM, output_dim0);
  argmax_shape->SetDim(C_DIM, output_dim1);
  argmax_shape->SetDim(H_DIM, pool_h);
  argmax_shape->SetDim(W_DIM, pool_w);

  OP_LOGD(context->GetNodeName(), "output y shape = %s", Ops::Base::ToString(*y_shape).c_str());
  OP_LOGD(context->GetNodeName(), "output argmax shape = %s", Ops::Base::ToString(*argmax_shape).c_str());
  OP_LOGI(context->GetNodeName(), "Do InferShape4RoiPoolingWithArgmax success.");
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4RoiPoolingWithArgmax(gert::InferDataTypeContext *context) {
  const auto input_x_dtype = context->GetInputDataType(INPUT_X_IDX);
  context->SetOutputDataType(OUTPUT_Y_IDX, input_x_dtype);
  context->SetOutputDataType(OUTPUT_ARGMAX_IDX, ge::DT_INT32);
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RoiPoolingWithArgmax)
    .InferShape(InferShape4RoiPoolingWithArgmax)
    .InferDataType(InferDataType4RoiPoolingWithArgmax);
}  // namespace ops
