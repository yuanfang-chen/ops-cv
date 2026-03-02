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
 * \file roi_pooling_with_argmax_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __ROI_POOLING_WITH_ARGMAX_TILING_DATA_H__
#define __ROI_POOLING_WITH_ARGMAX_TILING_DATA_H__

#include "kernel_tiling/kernel_tiling.h"

BEGIN_TILING_DATA_DEF(RoiPoolingWithArgmaxTilingData)
TILING_DATA_FIELD_DEF(uint64_t, threadNums);
TILING_DATA_FIELD_DEF(uint64_t, blockNums);
TILING_DATA_FIELD_DEF(uint64_t, fmBatch);
TILING_DATA_FIELD_DEF(uint64_t, channels);
TILING_DATA_FIELD_DEF(uint64_t, fmHeight);
TILING_DATA_FIELD_DEF(uint64_t, fmWidth);
TILING_DATA_FIELD_DEF(uint64_t, roiNumber);
TILING_DATA_FIELD_DEF(int64_t, poolH);
TILING_DATA_FIELD_DEF(int64_t, poolW);
TILING_DATA_FIELD_DEF(float, spatialH);
TILING_DATA_FIELD_DEF(float, spatialW);
TILING_DATA_FIELD_DEF(int64_t, poolChannel);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoiPoolingWithArgmax, RoiPoolingWithArgmaxTilingData);

#endif // __ROI_POOLING_WITH_ARGMAX_TILING_DATA_H__
