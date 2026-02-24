/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /* !
 * \file sorted_nms_tiling_data.h
 * \brief sorted_nms_tiling_data info
 */

#ifndef SORTED_NMS_TILING_DATA_H_
#define SORTED_NMS_TILING_DATA_H_

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

struct SortedNMSTilingData {
    int64_t boxesNum{0};
    int64_t usedCoreNum{0};
    int64_t groupSize{0};
    int64_t groupNum{0};
    int64_t blockNum{0};
    int64_t headCoreNum{0};
    int64_t blockPerHead{0};
    int32_t vectorCoreNum{0};
    int32_t offset{0};
    // 以下三项和workspace有关，三项之和即为总共所需的workspace大小
    int64_t selectedMaskGmBytes{0};     // 存uint8类型的selecedMask所需的字节数，会有冗余，按最大可能需要的字节数计算
    int64_t iouMaskGmBytes{0};          // 存压缩后的iouMask矩阵所需的总字节数
    int64_t sortedBoxesGmBytes{0};      // 存按index重新排列后的boxes所需的字节数
};

#endif // SORTED_NMS_TILING_DATA_H_