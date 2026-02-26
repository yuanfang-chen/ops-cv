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
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include <iostream>

using namespace ge;

namespace ops {
// ROI Pooling With ArgMax
static constexpr size_t INPUT_FEATURES_IDX = 0;
static constexpr size_t INPUT_ROIS_IDX = 1;
static constexpr size_t ATTR_POOLED_HEIGHT_IDX = 0;
static constexpr size_t ATTR_POOLED_WIDTH_IDX = 1;
static constexpr size_t OUTPUT_Y_IDX = 0;
static constexpr size_t OUTPUT_ARGMAX_IDX = 1;
static constexpr size_t ROIPOOL_DIM_SIZE = 4;

static constexpr size_t OUTPUT_DIM0 = 0;
static constexpr size_t OUTPUT_DIM1 = 1;
static constexpr size_t OUTPUT_DIM2 = 2;
static constexpr size_t OUTPUT_DIM3 = 3;

ge::graphStatus InferShape4RoiPoolingWithArgmax(gert::InferShapeContext* context) {
  // auto x_shape = context->GetInputShape(INPUT_FEATURES_IDX);
  // OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
  // auto rois_shape = context->GetInputShape(INPUT_ROIS_IDX);
  // OP_CHECK_NULL_WITH_CONTEXT(context, rois_shape);
  // auto output_shape = context->GetOutputShape(OUTPUT_Y_IDX);
  // OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);
  // auto argmax_shape = context->GetOutputShape(OUTPUT_ARGMAX_IDX);
  // OP_CHECK_NULL_WITH_CONTEXT(context, argmax_shape);

  // const gert::RuntimeAttrs* attrs = context->GetAttrs();
  // OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  // const int64_t* pool_h_ptr = attrs->GetAttrPointer<int64_t>(ATTR_POOLED_HEIGHT_IDX);
  // const int64_t* pool_w_ptr = attrs->GetAttrPointer<int64_t>(ATTR_POOLED_WIDTH_IDX);

  // const int64_t pool_h_shape = pool_h_ptr == nullptr ? ge::UNKNOWN_DIM : *pool_h_ptr;
  // const int64_t pool_w_shape = pool_w_ptr == nullptr ? ge::UNKNOWN_DIM : *pool_w_ptr;

  // int64_t output_dim0;
  // int64_t output_dim1;
  // if (Ops::Base::IsUnknownRank(*rois_shape)) {
  //   output_dim0 = ge::UNKNOWN_DIM;
  // } else {
  //   int64_t length_rois = rois_shape->GetDimNum();
  //   OP_CHECK_IF(length_rois <= 0,
  //               OP_LOGE(context->GetNodeName(), "rois_shape dim invalid, length_rois = %ld", length_rois),
  //               return ge::GRAPH_FAILED);
  //   output_dim0 = rois_shape->GetDim(0);
  // }

  // if (Ops::Base::IsUnknownRank(*x_shape)) {
  //   output_dim1 = ge::UNKNOWN_DIM;
  // } else {
  //   int64_t length_features = x_shape->GetDimNum();
  //   OP_CHECK_IF(length_features < 2,
  //               OP_LOGE(context->GetNodeName(), "x_shape dim invalid, length_features = %ld", length_features),
  //               return ge::GRAPH_FAILED);
  //   output_dim1 = x_shape->GetDim(1);
  // }

  // output_shape->SetDimNum(ROIPOOL_DIM_SIZE);
  // output_shape->SetDim(OUTPUT_DIM0, output_dim0);
  // output_shape->SetDim(OUTPUT_DIM1, output_dim1);
  // output_shape->SetDim(OUTPUT_DIM2, pool_h_shape);
  // output_shape->SetDim(OUTPUT_DIM3, pool_w_shape);

  // argmax_shape->SetDimNum(ROIPOOL_DIM_SIZE);
  // argmax_shape->SetDim(OUTPUT_DIM0, output_dim0);
  // argmax_shape->SetDim(OUTPUT_DIM1, output_dim1);
  // argmax_shape->SetDim(OUTPUT_DIM2, pool_h_shape);
  // argmax_shape->SetDim(OUTPUT_DIM3, pool_w_shape);
  std::cout<<"RoiPoolingWithArgmax InferShape"<<std::endl;
  (void)context;

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4RoiPoolingWithArgmax(gert::InferDataTypeContext *context) {
  // OP_LOGD(context->GetNodeName(), "InferDataType4RoiPoolingWithArgmax start");
  // auto input_x_dtype = context->GetInputDataType(INPUT_FEATURES_IDX);
  // context->SetOutputDataType(OUTPUT_Y_IDX, input_x_dtype);
  // context->SetOutputDataType(OUTPUT_ARGMAX_IDX, ge::DT_INT32);
  // OP_LOGD(context->GetNodeName(), "InferDataType4RoiPoolingWithArgmax end");
  (void)context;
  std::cout<<"RoiPoolingWithArgmax InferDataType"<<std::endl;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(RoiPoolingWithArgmax).InferShape(InferShape4RoiPoolingWithArgmax)
                             .InferDataType(InferDataType4RoiPoolingWithArgmax);
} // namespace ops