/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_ROI_POOLING_WITH_ARGMAX_H_
#define OP_API_INC_ACLNN_ROI_POOLING_WITH_ARGMAX_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnRoiPoolingWithArgmax 第一段接口：获取 workspace 大小并生成执行器（aclnn 不暴露 roi_actual_num / pool_channel）
 * @domain aclnn_ops
 */
ACLNN_API aclnnStatus aclnnRoiPoolingWithArgmaxGetWorkspaceSize(
    const aclTensor* x, const aclTensor* rois, int64_t pooled_h, int64_t pooled_w, double spatial_scale_h,
    double spatial_scale_w, const aclTensor* y, const aclTensor* argmax, uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnRoiPoolingWithArgmax 第二段接口：执行计算
 */
ACLNN_API aclnnStatus aclnnRoiPoolingWithArgmax(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_ACLNN_ROI_POOLING_WITH_ARGMAX_H_
