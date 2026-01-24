/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "roi_pooling_grad_with_arg_max.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op
{
  OP_TYPE_REGISTER(RoiPoolingGradWithArgMax);

  const aclTensor *RoiPoolingGradWithArgMax(const aclTensor *grad, const aclTensor *x, const aclTensor *rois,
                                              const aclTensor *roi_actual_num, const aclTensor *argmax,
                                              int32_t pooled_h, int32_t pooled_w, float spatial_scale_h,
                                              float spatial_scale_w, int32_t pool_channel, aclOpExecutor *executor)
  {
    L0_DFX(RoiPoolingGradWithArgMax, grad, x, rois, roi_actual_num, argmax, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel);

    // 根据算子语义，推导算子输出shape
    // 输入x的shape为(N, C, H, W)，输出y的shape与x一致
    op::Shape outShape = x->GetViewShape();

    auto y = executor->AllocTensor(outShape, x->GetDataType(), op::Format::FORMAT_ND);
    if (y == nullptr)
    {
      OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RoiPoolingGradWithArgMax alloc y tensor failed");
      return nullptr;
    }

    // 调用device的RoiPoolingGradWithArgMax算子
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(RoiPoolingGradWithArgMax,
                                           OP_INPUT(grad, x, rois, roi_actual_num, argmax),
                                           OP_OUTPUT(y),
                                           OP_ATTR(pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel));
    OP_LOGI("RoiPoolingGradWithArgMax ret:%d, y:%p\n", ret, y);

    return y;
  }
} // namespace l0op
