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
 * \file col2im_apt.cpp
 * \brief
 */

#include "arch35/col2im_simt.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void col2im(GM_ADDR gradOut, GM_ADDR outputSize, GM_ADDR gradIn, GM_ADDR workspace, GM_ADDR tiling)
{
    // 仅AIV支持simt，此处限制之用V核
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);

    if (TILING_KEY_IS(1)) {
        Simt::VF_CALL<Col2imCompute<float, float> >(dim3{512, 1, 1},
                (__gm__ float*)gradIn, (__gm__ float*)gradOut, tilingData.totalLength, tilingData.outputSizeH, tilingData.outputSizeW, tilingData.kernelSizeH, tilingData.kernelSizeW, tilingData.paddingH, tilingData.paddingW, tilingData.strideH, tilingData.strideW, tilingData.dilationH, tilingData.dilationW, tilingData.colH, tilingData.colW);
    } else if (TILING_KEY_IS(2)) {
        Simt::VF_CALL<Col2imCompute<float, half> >(dim3{512, 1, 1},
                (__gm__ half*)gradIn, (__gm__ half*)gradOut, tilingData.totalLength, tilingData.outputSizeH, tilingData.outputSizeW, tilingData.kernelSizeH, tilingData.kernelSizeW, tilingData.paddingH, tilingData.paddingW, tilingData.strideH, tilingData.strideW, tilingData.dilationH, tilingData.dilationW, tilingData.colH, tilingData.colW);
    } else if (TILING_KEY_IS(3)) {
        Simt::VF_CALL<Col2imCompute<float, bfloat16_t> >(dim3{512, 1, 1},
                (__gm__ bfloat16_t*)gradIn, (__gm__ bfloat16_t*)gradOut, tilingData.totalLength, tilingData.outputSizeH, tilingData.outputSizeW, tilingData.kernelSizeH, tilingData.kernelSizeW, tilingData.paddingH, tilingData.paddingW, tilingData.strideH, tilingData.strideW, tilingData.dilationH, tilingData.dilationW, tilingData.colH, tilingData.colW);
    }
}


