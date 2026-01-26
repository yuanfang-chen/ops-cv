/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file roi_pooling_with_argmax.cpp
 * \brief roi_pooling_with_argmax kernel entry
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/roi_pooling_with_argmax_simt.h"
#include "../../op_host/roi_pooling_with_argmax_tiling.h"

#define ROI_POOLING_WITH_ARGMAX_TILING_KEY_SIMT_INT32 500001

extern "C" __global__ __aicore__ void roi_pooling_with_argmax(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num,
                                                               GM_ADDR y, GM_ADDR argmax, 
                                                               GM_ADDR workspace, GM_ADDR tiling) {
    TPipe pipeBase;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RoiPoolingWithArgMaxSimtTilingData);
    if (TILING_KEY_IS(ROI_POOLING_WITH_ARGMAX_TILING_KEY_SIMT_INT32)) {
        REGISTER_TILING_FOR_TILINGKEY("TILING_KEY_VAR == 500001", RoiPoolingWithArgMaxSimtTilingData);
        GET_TILING_DATA_WITH_STRUCT(RoiPoolingWithArgMaxSimtTilingData, tilingDataIn, tiling);
        RoiPoolingWithArgmaxSimtNamespace::RoiPoolingWithArgmaxSimt<DTYPE_X, int32_t> op(&tilingDataIn);
        op.Init(x, rois, roi_actual_num, y, argmax);
        op.Process();
    }
}
