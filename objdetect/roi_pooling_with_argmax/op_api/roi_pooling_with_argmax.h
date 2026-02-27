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
 * \file roi_pooling_with_argmax.h
 * \brief Level0 封装：RoiPoolingWithArgmax，内部补全 roi_actual_num（占位）与 pool_channel（取自 x 通道数）
 */
#ifndef OP_API_INC_LEVEL0_OP_ROI_POOLING_WITH_ARGMAX_H_
#define OP_API_INC_LEVEL0_OP_ROI_POOLING_WITH_ARGMAX_H_

#include "opdev/op_executor.h"

namespace l0op {
const aclTensor* RoiPoolingWithArgmax(const aclTensor* x, const aclTensor* rois, int64_t pooled_h, int64_t pooled_w,
    double spatial_scale_h, double spatial_scale_w, const aclTensor* y, const aclTensor* argmax,
    aclOpExecutor* executor);
}

#endif  // OP_API_INC_LEVEL0_OP_ROI_POOLING_WITH_ARGMAX_H_
