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
 * \brief roi_pooling_with_argmax kernel entry (Ascend950 arch35)，与 resize_nearest_neighbor_v2_apt.cpp 对齐
 * \note 若编译报 undeclared 'tilingData'，在 GET_TILING_DATA 前增加：RoiPoolingWithArgmaxTilingData tilingData;
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#if !defined(ROI_POOLING_WITH_ARGMAX_USE_GEN_HEADER)
#include "./arch35/roi_pooling_with_argmax_tiling_data.h"
#endif
#include "./arch35/roi_pooling_with_argmax_simt.h"
#include "./arch35/roi_pooling_with_argmax_tiling_key.h"

template <uint64_t schId>
__global__ __aicore__ void roi_pooling_with_argmax(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y,
                                                  GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling) {
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if constexpr (schId == TPL_SCH_MODE_SIMT_INT32) {
        RoiPoolingWithArgmax<DTYPE_X, int32_t> op(&tilingData);
        op.Init(x, rois, roi_actual_num, y, indices);
        op.Process();
    }
}

template __global__ __aicore__ void roi_pooling_with_argmax<TPL_SCH_MODE_SIMT_INT32>(
    GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling);
