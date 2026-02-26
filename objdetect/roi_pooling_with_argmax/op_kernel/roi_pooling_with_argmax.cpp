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
 * \brief
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "roi_pooling_with_argmax.h"
#include "roi_pooling_with_argmax_tiling_data.h"
#include "roi_pooling_with_argmax_tiling_key.h"

extern "C" __global__ __aicore__ void roi_pooling_with_argmax(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num,
                                                               GM_ADDR y, GM_ADDR indices, 
                                                               GM_ADDR workspace, GM_ADDR tiling) {
    AscendC::TPipe pipeBase;
    if (TILING_KEY_IS(SIMT_NCHW_TILING_KEY_INT32)) {
        GET_TILING_DATA_WITH_STRUCT(RoiPoolingWithArgmaxTilingData, tilingDataIn, tiling);
        const RoiPoolingWithArgmaxTilingData* __restrict tilingData = &tilingDataIn;
        RoiPoolingWithArgmax<DTYPE_X, int32_t> op(tilingData);
        op.Init(x, rois, roi_actual_num, y, indices);
        op.Process();
    }
}
