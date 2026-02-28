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
 * \file roi_pooling_with_argmax.cpp
 * \brief roi_pooling_with_argmax kernel entry (Ascend950 arch35), aligned with col2im template + REGISTER_TILING_DEFAULT
 */

#include "./arch35/roi_pooling_with_argmax_simt.h"
#include "./arch35/roi_pooling_with_argmax_tiling_data.h"
#include "./arch35/roi_pooling_with_argmax_tiling_key.h"
using namespace AscendC;

template <uint64_t dType>
__global__ __aicore__ void roi_pooling_with_argmax(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y,
                                                   GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(RoiPoolingWithArgmaxRegBaseTilingData);
    GET_TILING_DATA(tilingDataIn, tiling);
    const RoiPoolingWithArgmaxRegBaseTilingData* __restrict tilingData = &tilingDataIn;

    if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_FP32) {
        Simt::VF_CALL<RoiPoolingWithArgmaxCompute<float>>(
            dim3{1024, 1, 1},
            (__gm__ float*)x, (__gm__ float*)rois, (__gm__ float*)roi_actual_num, (__gm__ float*)y,
            (__gm__ int32_t*)indices,
            static_cast<int32_t>(tilingData->channels),
            static_cast<int32_t>(tilingData->fmHeight),
            static_cast<int32_t>(tilingData->fmWidth),
            static_cast<int32_t>(tilingData->roiNumber),
            static_cast<int32_t>(tilingData->poolH),
            static_cast<int32_t>(tilingData->poolW),
            tilingData->spatialH,
            tilingData->spatialW);
    } else if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_FP16) {
        Simt::VF_CALL<RoiPoolingWithArgmaxCompute<half>>(
            dim3{1024, 1, 1},
            (__gm__ half*)x, (__gm__ half*)rois, (__gm__ half*)roi_actual_num, (__gm__ half*)y,
            (__gm__ int32_t*)indices,
            static_cast<int32_t>(tilingData->channels),
            static_cast<int32_t>(tilingData->fmHeight),
            static_cast<int32_t>(tilingData->fmWidth),
            static_cast<int32_t>(tilingData->roiNumber),
            static_cast<int32_t>(tilingData->poolH),
            static_cast<int32_t>(tilingData->poolW),
            tilingData->spatialH,
            tilingData->spatialW);
    } else if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_BF16) {
        Simt::VF_CALL<RoiPoolingWithArgmaxCompute<bfloat16_t>>(
            dim3{1024, 1, 1},
            (__gm__ bfloat16_t*)x, (__gm__ bfloat16_t*)rois, (__gm__ bfloat16_t*)roi_actual_num,
            (__gm__ bfloat16_t*)y, (__gm__ int32_t*)indices,
            static_cast<int32_t>(tilingData->channels),
            static_cast<int32_t>(tilingData->fmHeight),
            static_cast<int32_t>(tilingData->fmWidth),
            static_cast<int32_t>(tilingData->roiNumber),
            static_cast<int32_t>(tilingData->poolH),
            static_cast<int32_t>(tilingData->poolW),
            tilingData->spatialH,
            tilingData->spatialW);
    }
}
