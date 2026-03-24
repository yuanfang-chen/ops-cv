/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sorted_nms.cpp
 * \brief sorted_nms
 */

#include "arch35/sorted_nms_regbase_multiprocess.h"
#include "kernel_operator.h"

using namespace AscendC;
using namespace SortedNMSOp;

#define TILING_KEY_FOR_REGBASE 10000

extern "C" __global__ __aicore__ void sorted_nms(
    GM_ADDR boxes, GM_ADDR sortedScores, GM_ADDR inputIndices, GM_ADDR maxOutputSize, GM_ADDR iouThreshold,
    GM_ADDR scoreThreshold, GM_ADDR selectedIndices, GM_ADDR selectedIndicesShape, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(SortedNMSTilingData);
    GET_TILING_DATA_WITH_STRUCT(SortedNMSTilingData, tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(TILING_KEY_FOR_REGBASE)) {
        SortedNMSRegbase<DTYPE_BOXES, DTYPE_SORTED_SCORES> op(&pipe);
        op.Init(
            boxes, sortedScores, inputIndices, maxOutputSize, iouThreshold, scoreThreshold, selectedIndices,
            selectedIndicesShape, workspace, tilingData);
        op.Process();
        return;
    }
}