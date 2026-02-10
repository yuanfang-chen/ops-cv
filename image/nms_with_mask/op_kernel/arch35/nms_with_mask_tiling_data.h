/* *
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

 /* !
 * \file nms_with_mask_tiling_data.h
 * \brief nms_with_mask_tiling_data info
 */

#ifndef NMS_WITH_MASK_REGBASE_TILING_DATA_H_
#define NMS_WITH_MASK_REGBASE_TILING_DATA_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// BEGIN_TILING_DATA_DEF(NMSWithMaskRegbaseTilingData)

// TILING_DATA_FIELD_DEF(int64_t, boxesNum);
// TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
// TILING_DATA_FIELD_DEF(int64_t, groupSize);
// TILING_DATA_FIELD_DEF(int64_t, groupNum);
// TILING_DATA_FIELD_DEF(int64_t, blockNum);
// TILING_DATA_FIELD_DEF(int64_t, headCoreNum);
// TILING_DATA_FIELD_DEF(int64_t, blockPerHead);
// TILING_DATA_FIELD_DEF(float, iouThreshold);
// TILING_DATA_FIELD_DEF(float, magicNum);

// END_TILING_DATA_DEF;
// REGISTER_TILING_DATA_CLASS(NMSWithMask, NMSWithMaskRegbaseTilingData)


struct NMSWithMaskTilingData {
    int64_t boxesNum{0};
    int64_t usedCoreNum{0};
    int64_t groupSize{0};
    int64_t groupNum{0};
    int64_t blockNum{0};
    int64_t headCoreNum{0};
    int64_t blockPerHead{0};
    float iouThreshold{0};
    // float magicNum{0};
};

#endif 