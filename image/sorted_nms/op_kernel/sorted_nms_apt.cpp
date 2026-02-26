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
 * \file sorted_nms.cpp
 * \brief sorted_nms
 */

#include "arch35/sorted_nms_regbase_base.h"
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
        op.Init(boxes, sortedScores, inputIndices, maxOutputSize, iouThreshold, scoreThreshold, selectedIndices, selectedIndicesShape, workspace, tilingData);
        op.Process();
        return;
    }
}