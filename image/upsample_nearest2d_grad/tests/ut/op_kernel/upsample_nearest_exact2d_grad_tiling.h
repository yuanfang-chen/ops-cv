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
 * \file upsample_nearest_exact2d_grad_tiling.h
 * \brief
 */

#ifndef UPSAMPLE_NEAREST_EXACT2D_GRAD_TILING_DEF_H
#define UPSAMPLE_NEAREST_EXACT2D_GRAD_TILING_DEF_H

#include <cstdint>

#include "kernel_tiling/kernel_tiling.h"

#define __aicore__

constexpr uint16_t MAX_CORE_CONT = 50;

struct UpsampleNearestExact2dGradTilingData {
    int64_t slide_size;
    uint8_t dataType;
    float scale_w;
    float scale_h;
    float invscale_w;
    float invscale_h;

    float support_w;
    float support_h;
    int16_t max_interp_size_w;
    int16_t max_interp_size_h;
    uint64_t intermediate_matrix_size;
    uint32_t radio_matrix_size;
    uint32_t radio_matrix_size_h;
    uint32_t need_core_num_w;
    uint32_t need_core_num_h;

    int64_t input_shapes[4] = {1, 1, 4, 4};
    int64_t output_shapes[4] = {1, 1, 16, 16};

    int64_t slideStartList_w[MAX_CORE_CONT] = {0};
    int64_t slideEndList_w[MAX_CORE_CONT] = {0};
    int64_t tailSlideStartList_w[MAX_CORE_CONT] = {0};
    int64_t tailSlideEndList_w[MAX_CORE_CONT] = {0};
    int64_t tailRowStartList_w[MAX_CORE_CONT] = {0};
    int64_t tailRowEndList_w[MAX_CORE_CONT] = {0};

    int64_t slideStartList_h[MAX_CORE_CONT] = {0};
    int64_t slideEndList_h[MAX_CORE_CONT] = {0};
    int64_t tailSlideStartList_h[MAX_CORE_CONT] = {0};
    int64_t tailSlideEndList_h[MAX_CORE_CONT] = {0};
    int64_t tailRowStartList_h[MAX_CORE_CONT] = {0};
    int64_t tailRowEndList_h[MAX_CORE_CONT] = {0};
    int64_t tailBatchStartListH[MAX_CORE_CONT] = {0};
    int64_t tailBatchEndListH[MAX_CORE_CONT] = {0};

    TCubeTiling matmulTiling_w;
    TCubeTiling matmulTiling_h;
};

struct UpsampleNearestExact2dGradTransposeTilingData {
    int64_t slideSize;
    int64_t slideSizeH;
    int64_t slideSizeW;
    float scaleH;
    float scaleW;
    float realScaleH;
    float realScaleW;
    int64_t needCoreNum;
    int64_t batches;

    float support_w;
    float support_h;
    int16_t max_interp_size_w;
    int16_t max_interp_size_h;
    uint64_t intermediate_matrix_size;
    uint32_t radio_matrix_size;
    uint32_t radio_matrix_size_h;
    uint32_t need_core_num_w;
    uint32_t need_core_num_h;
    bool isHResizeSmall;
    bool isWResizeSmall;
    bool isHAlign;
    bool isWAlign;

    int64_t input_shapes[4] = {0};
    int64_t output_shapes[4] = {0};

    int64_t startW[MAX_CORE_CONT] = {0};
    int64_t endW[MAX_CORE_CONT] = {0};
    int64_t startH[MAX_CORE_CONT] = {0};
    int64_t endH[MAX_CORE_CONT] = {0};
    int64_t startBatches[MAX_CORE_CONT] = {0};
    int64_t endBatches[MAX_CORE_CONT] = {0};
};

#ifdef __NPU_TILING__
template <typename T>
inline[aicore] void InitTilingData(const __gm__ uint8_t *tiling, T *constData)
{
    const __gm__ uint32_t *src = (const __gm__ uint32_t *)tiling;
    uint32_t *dst = (uint32_t *)constData;
    for (auto i = 0; i < sizeof(T) / 4; i++)
        *(dst + i) = *(src + i);
}
#else
template <typename T>
inline void InitTilingData(uint8_t *tiling, T *constData)
{
    memcpy(constData, tiling, sizeof(T));
}
#endif

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)



#endif // UPSAMPLE_NEAREST_EXACT2D_GRAD_TILING_DEF_H