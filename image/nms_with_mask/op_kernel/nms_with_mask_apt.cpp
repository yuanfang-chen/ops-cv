/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file nms_with_mask.cpp
 * \brief nms_with_mask
 */

#include "arch35/nms_with_mask_regbase_multiprocess.h"
#include "arch35/nms_with_mask_regbase_serial.h"

using namespace AscendC;
using namespace NMSWithMaskOp;

#define TILING_KEY_FOR_MULTICORE 10000
#define TILING_KEY_FOR_SINGLECORE 10001

extern "C" __global__ __aicore__ void nms_with_mask(
    GM_ADDR box_scores, GM_ADDR selected_boxes, GM_ADDR selected_idx, 
    GM_ADDR selected_mask, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    if (TILING_KEY_IS(TILING_KEY_FOR_MULTICORE)) {
        NMSWithMaskRegbaseMultiProcess<DTYPE_BOX_SCORES> op(&pipe);
        op.Init(box_scores, selected_boxes, selected_idx, selected_mask, workspace, tilingData);
        op.Process();
        return;
    } else if (TILING_KEY_IS(TILING_KEY_FOR_SINGLECORE)) {
        NMSWithMaskRegbaseSerial<DTYPE_BOX_SCORES> op(&pipe);
        op.Init(box_scores, selected_boxes, selected_idx, selected_mask, workspace, tilingData);
        op.Process();
        return;
    }
}