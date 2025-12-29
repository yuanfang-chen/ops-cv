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
 * \file roi_align_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __ROI_ALIGN_V2_TILLING_DATA_H__
#define __ROI_ALIGN_V2_TILLING_DATA_H__
// #ifndef _ROTARY_POSITION_EMBEDDING_GRAD_TILING_DATA_H_
// #define _ROTARY_POSITION_EMBEDDING_GRAD_TILING_DATA_H_

struct RoiAlignV2TilingData {
    uint32_t baseRoisPerCore;
    uint32_t bigTotalRois;
    uint32_t tailRoiNum;
    uint32_t featureTotalSize;
    uint32_t roiLength;
    uint32_t featureMapSize;
    uint32_t outRoiSize;
    uint32_t numRois;
    uint32_t batch;
    uint32_t channels;
    uint32_t height;
    uint32_t width;
    int32_t pooledHeight;
    int32_t pooledWidth;
    float spatialScale;
    int32_t samplingRatio;
    // 扩展其他tilling参数
};
#endif
