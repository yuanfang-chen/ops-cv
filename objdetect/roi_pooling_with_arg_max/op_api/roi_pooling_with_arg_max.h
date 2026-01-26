/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_ROI_POOLING_WITH_ARG_MAX_H_
#define OP_API_INC_LEVEL0_ROI_POOLING_WITH_ARG_MAX_H_

#include "opdev/op_executor.h"

namespace l0op
{
    // used in aclnnRoiPoolingWithArgMax
    // 返回y，argmax通过输出参数返回
    const aclTensor *RoiPoolingWithArgMax(const aclTensor *x, const aclTensor *rois,
                                           const aclTensor *roi_actual_num, int32_t pooled_h,
                                           int32_t pooled_w, float spatial_scale_h,
                                           float spatial_scale_w, int32_t pool_channel,
                                           aclOpExecutor *executor, const aclTensor **argmax);
} // l0op

#endif // OP_API_INC_LEVEL0_ROI_POOLING_WITH_ARG_MAX_H_
