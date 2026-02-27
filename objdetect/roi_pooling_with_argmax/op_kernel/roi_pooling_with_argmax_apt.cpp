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
 * \file roi_pooling_with_argmax_apt.cpp
 * \brief roi_pooling_with_argmax kernel entry (template by dType, align with col2im_apt)
 */

#include "arch35/roi_pooling_with_argmax_simt.h"
#include "arch35/roi_pooling_with_argmax_tiling_data.h"
#include "arch35/roi_pooling_with_argmax_tiling_key.h"
using namespace AscendC;
using namespace RoiPoolingWithArgmaxOps;

template <uint64_t dType>
__global__ __aicore__ void roi_pooling_with_argmax(
    GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y, GM_ADDR argmax, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)roi_actual_num;  // 算子定义保留该输入，kernel 内未使用，由 aclnn 层传占位
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(RoiPoolingWithArgmaxRegBaseTilingData);
    GET_TILING_DATA(tilingDataIn, tiling);

    if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_FP32) {
        const RoiPoolingWithArgmaxRegBaseTilingData *__restrict tilingData = &tilingDataIn;
        RoiPoolingWithArgmaxSimt<float> kernel;
        kernel.Init(x, rois, y, argmax, workspace, tilingData);
        kernel.Process();
    } else if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_FP16) {
        const RoiPoolingWithArgmaxRegBaseTilingData *__restrict tilingData = &tilingDataIn;
        RoiPoolingWithArgmaxSimt<half> kernel;
        kernel.Init(x, rois, y, argmax, workspace, tilingData);
        kernel.Process();
    }
}
