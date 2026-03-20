/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * The code snippet comes from Huawei's open-source Mindspore project.
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 */

/*!
 * \file scale_and_translate_infershape.cpp
 * \brief
 */

#include "scale_and_translate_proto.h"
#include "util/util.h"
#include "error_util.h"
#include "op_log.h"
#include "op_const.h"
#include "graph/utils/op_desc_utils.h"

namespace ge {
IMPLEMT_INFERFUNC(ScaleAndTranslate, ScaleAndTranslateInfer) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);

  auto images_desc = op_desc->MutableInputDesc(0);
  auto size_desc = op_desc->MutableInputDesc(1);
  auto scale_desc = op_desc->MutableInputDesc(2);
  auto translation_desc = op_desc->MutableInputDesc(3);

  GeShape images_shape;
  if (WithRank(images_desc, 4, images_shape, op) != GRAPH_SUCCESS) {
    std::string err_msg = GetShapeErrMsg(
        0, DebugString(images_desc->GetShape().GetDims()), "4D");
    err_msg = string("failed to call WithRank, ") + err_msg;
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  GeShape size_shape;
  if (WithRank(size_desc, 1, size_shape, op) != GRAPH_SUCCESS) {
    std::string err_msg = GetShapeErrMsg(
        1, DebugString(size_desc->GetShape().GetDims()), "1D");
    err_msg = string("failed to call WithRank, ") + err_msg;
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  auto size_dims = size_shape.GetDims();
  if (size_dims[0] != 2 && size_dims[0] != UNKNOWN_DIM) {
    {
      std::string err_msg = ConcatString(
          "The 1st input[size] must be a 1-D tensor containing 2 elements,"
          " current shape is ", DebugString(size_dims));
      AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
      return GRAPH_FAILED;
    }
  }

  GeShape scale_shape;
  if (WithRank(scale_desc, 1, scale_shape, op) != GRAPH_SUCCESS) {
    std::string err_msg = GetShapeErrMsg(
        2, DebugString(scale_desc->GetShape().GetDims()), "1D");
    err_msg = string("failed to call WithRank, ") + err_msg;
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  auto scale_dims = scale_shape.GetDims();
  if (scale_dims[0] != 2 && scale_dims[0] != UNKNOWN_DIM) {
    {
      std::string err_msg = ConcatString(
          "The 2nd input[scale] must be a 1-D tensor containing 2 elements,"
          " current shape is ", DebugString(scale_dims));
      AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
      return GRAPH_FAILED;
    }
  }

  GeShape translation_shape;
  if (WithRank(translation_desc, 1, translation_shape, op) != GRAPH_SUCCESS) {
    std::string err_msg = GetShapeErrMsg(
        3, DebugString(translation_desc->GetShape().GetDims()), "1D");
    err_msg = string("failed to call WithRank, ") + err_msg;
    AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
    return GRAPH_FAILED;
  }

  auto translation_dims = translation_shape.GetDims();
  if (translation_dims[0] != 2 && translation_dims[0] != UNKNOWN_DIM) {
    {
      std::string err_msg = ConcatString(
          "The 3rd input[translation] must be a 1-D tensor containing 2 elements,"
          " current shape is ", DebugString(translation_dims));
      AICPU_INFER_SHAPE_CALL_ERR_REPORT(TbeGetName(op), err_msg);
      return GRAPH_FAILED;
    }
  }

  auto images_dims = images_shape.GetDims();

  int64_t output_height = UNKNOWN_DIM;
  int64_t output_width = UNKNOWN_DIM;
  Tensor size_tensor;
  if (op.GetInputConstData("size", size_tensor) == GRAPH_SUCCESS) {
    auto size_data = reinterpret_cast<const int32_t*>(size_tensor.GetData());
    output_height = static_cast<int64_t>(size_data[0]);
    output_width = static_cast<int64_t>(size_data[1]);
  }

  vector<int64_t> y_dims;
  y_dims.push_back(images_dims[0]);
  y_dims.push_back(output_height);
  y_dims.push_back(output_width);
  y_dims.push_back(images_dims[3]);

  auto y_desc = op_desc->MutableOutputDesc(0);
  GeShape y_shape(y_dims);
  if (!ShapeFullyDefined(y_shape)) {
    std::vector<std::pair<int64_t, int64_t>> y_range;
    MakeUpShapeRange(y_dims, y_range);
    y_desc->SetShapeRange(y_range);
  }
  y_desc->SetShape(y_shape);
  y_desc->SetDataType(DT_FLOAT);

  return GRAPH_SUCCESS;
}

INFER_FUNC_REG(ScaleAndTranslate, ScaleAndTranslateInfer);
}
