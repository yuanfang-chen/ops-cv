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

#include "./arch35/roi_pooling_with_argmax_simt.h"
using namespace AscendC;
// Kernel 入口：从 tiling 解析 TilingData，按 TilingKey 选择 SIMT 实现并传入 TilingData 中的参数
extern "C" __global__ __aicore__ void roi_pooling_with_argmax(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y,
                                                  GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling) {

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);  // 与 Host 侧 TilingData 布局一致，解析出 channels/fmHeight/fmWidth 等
    if (TILING_KEY_IS(1)) {               // TILING_KEY_SIMT_INT32 = 1，走 SIMT 分支
        Simt::VF_CALL<RoiPoolingWithArgmaxCompute<float> >(dim3{1024, 1, 1},
        (__gm__ float*)x, (__gm__ float*)rois, (__gm__ float*)roi_actual_num, (__gm__ float*)y, (__gm__ int32_t*)indices,
        static_cast<int32_t>(tilingData.threadNums), static_cast<int32_t>(tilingData.blockNums), tilingData);
    }
}
