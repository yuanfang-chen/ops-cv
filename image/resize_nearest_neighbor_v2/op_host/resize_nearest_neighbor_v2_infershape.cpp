/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file resize_nearest_neighbor_v2_infershap.cpp
 * \brief resize_nearest_neighbor_v2_infershap
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "infershape_utils.h"

using namespace ge;
namespace ops {
static constexpr size_t IN_X = 0;
static constexpr size_t IN_SIZE = 1;
static constexpr size_t ATTR_2_IDX = 2;
static constexpr size_t OUT_Y = 0;
static constexpr size_t SIZE_NUM_2D = 2;
static const int64_t OUTPUT_DIM_NUM = 4;
static constexpr size_t IDX_DEPENDCY = 1;
static ge::graphStatus InferShape4Resize2DWithConstSize(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "begin to do InferShape4Resize2DWithConstSize");
  const gert::Shape* x_shape = context->GetInputShape(IN_X);
  OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
  gert::Shape* y_shape = context->GetOutputShape(OUT_Y);
  OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
  const gert::Tensor* size_tensor = context->GetInputTensor(IN_SIZE);
  OP_CHECK_NULL_WITH_CONTEXT(context, size_tensor);

  OutInfo out_size;
  OP_LOGD(context->GetNodeName(), "begin to get size from input %ld.", IN_SIZE);
  OP_CHECK_IF(!GetSizeFor2D(context, size_tensor, out_size),
           VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context->GetNodeName(), "Get size const failed!"),
           return ge::GRAPH_FAILED);

  auto x_rutime_desc = context->GetInputDesc(IN_X);
  OP_CHECK_NULL_WITH_CONTEXT(context, x_rutime_desc);
  ge::Format input_format = x_rutime_desc->GetOriginFormat();
  OP_CHECK_IF(!ResizeInfershapeFor2D(context, x_shape, input_format, out_size, y_shape),
           VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context->GetNodeName(), "Do ResizeInfershape failed!"),
           return ge::GRAPH_FAILED);

  OP_LOGD(context->GetNodeName(), "Do InferShape4Resize2DWithConstSize success");

  return ge::GRAPH_SUCCESS;
}

static graphStatus InferDtype4ResizeNearestNeighborV2(gert::InferDataTypeContext *context)
{
    auto xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ResizeNearestNeighborV2).InferShape(InferShape4Resize2DWithConstSize)
                                           .InputsDataDependency({IN_SIZE})
                                           .InferDataType(InferDtype4ResizeNearestNeighborV2);

}  // namespace ops
