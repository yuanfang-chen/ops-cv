/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "roi_pooling_with_arg_max.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op
{
  OP_TYPE_REGISTER(RoiPoolingWithArgMax);

  const aclTensor *RoiPoolingWithArgMax(const aclTensor *x, const aclTensor *rois,
                                        const aclTensor *roi_actual_num, int32_t pooled_h,
                                        int32_t pooled_w, float spatial_scale_h,
                                        float spatial_scale_w, int32_t pool_channel,
                                        aclOpExecutor *executor)
  {
    L0_DFX(RoiPoolingWithArgMax, x, rois, roi_actual_num, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel);

    // 根据算子语义，推导算子输出shape
    // 输入x的shape为(N, C, H, W)，rois的shape为(batch, 5)
    // 输出y和argmax的shape为(batch, C, pooled_h, pooled_w)
    int64_t batch = rois->GetViewShape().GetDim(0);
    int64_t C = x->GetViewShape().GetDim(1);

    op::Shape outShape = {batch, C, static_cast<int64_t>(pooled_h), static_cast<int64_t>(pooled_w)};

    auto y = executor->AllocTensor(outShape, x->GetDataType(), op::Format::FORMAT_NHWC);
    if (y == nullptr)
    {
      OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RoiPoolingWithArgMax alloc y tensor failed");
      return nullptr;
    }

    auto argmax = executor->AllocTensor(outShape, op::DataType::DT_INT32, op::Format::FORMAT_NHWC);
    if (argmax == nullptr)
    {
      OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RoiPoolingWithArgMax alloc argmax tensor failed");
      return nullptr;
    }

    // 调用device的RoiPoolingWithArgMax算子
    // 注意：这里需要根据实际的算子接口调整，可能需要返回两个tensor或者使用其他方式
    // 当前实现假设算子返回y，argmax需要单独处理
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(RoiPoolingWithArgMax,
                                           OP_INPUT(x, rois, roi_actual_num),
                                           OP_OUTPUT(y, argmax),
                                           OP_ATTR(pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel));
    OP_LOGI("RoiPoolingWithArgMax ret:%d, y:%p, argmax:%p\n", ret, y, argmax);

    // 返回y，argmax需要通过其他方式获取
    // 实际实现中可能需要返回一个包含两个输出的结构，或者使用executor来管理多个输出
    return y;
  }
} // namespace l0op
