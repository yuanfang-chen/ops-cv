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
 * \file roi_pooling_with_argmax.cpp
 * \brief Level0：调用 RoiPoolingWithArgmax 算子，aclnn 不暴露 roi_actual_num / pool_channel，此处用占位与 x 通道数补全
 */
#include "roi_pooling_with_argmax.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "common/aclnn_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(RoiPoolingWithArgmax);

const aclTensor* RoiPoolingWithArgmax(const aclTensor* x, const aclTensor* rois, int64_t pooled_h, int64_t pooled_w,
    double spatial_scale_h, double spatial_scale_w, const aclTensor* y, const aclTensor* argmax,
    aclOpExecutor* executor)
{
    L0_DFX(RoiPoolingWithArgmax, x, rois, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w);
    OP_CHECK_NULL(x, return nullptr);
    OP_CHECK_NULL(rois, return nullptr);
    OP_CHECK_NULL(y, return nullptr);
    OP_CHECK_NULL(argmax, return nullptr);
    OP_CHECK_NULL(executor, return nullptr);

    // 算子定义保留 roi_actual_num（optional）与 pool_channel（attr）；aclnn 不暴露，此处补全
    int64_t pool_channel = static_cast<int64_t>(x->GetViewShape().GetDim(1));
    op::Shape roiActualNumShape;
    roiActualNumShape.AppendDim(1);
    aclTensor* roi_actual_num_placeholder =
        executor->AllocTensor(roiActualNumShape, op::DataType::DT_INT32, op::Format::FORMAT_ND);
    if (roi_actual_num_placeholder == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RoiPoolingWithArgmax: alloc roi_actual_num placeholder failed.");
        return nullptr;
    }

    float spatial_h = static_cast<float>(spatial_scale_h);
    float spatial_w = static_cast<float>(spatial_scale_w);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(RoiPoolingWithArgmax,
        OP_INPUT(x, rois, roi_actual_num_placeholder),
        OP_OUTPUT(y, argmax),
        OP_ATTR(pooled_h, pooled_w, spatial_h, spatial_w, pool_channel));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "RoiPoolingWithArgmax ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return y;
}
}  // namespace l0op
