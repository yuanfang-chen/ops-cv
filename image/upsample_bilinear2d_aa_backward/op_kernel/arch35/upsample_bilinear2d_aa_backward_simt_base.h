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
 * \file upsample_bilinear2d_aa_backward_simt_base.h
 * \brief
 */

#ifndef UPSAMPLE_BILINEAR2D_AA_BACKWARD_SIMT_BASE_H
#define UPSAMPLE_BILINEAR2D_AA_BACKWARD_SIMT_BASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "./upsample_bilinear2d_aa_backward_tiling_data.h"

namespace UpsampleBilinear2dAABackward {
using namespace AscendC;

const int32_t THREAD_NUM_B32 = 512;
const int32_t THREAD_NUM_B64 = 512;

template <typename T2, typename T3>
static __aicore__ inline T3 GetLeftIndex(T2 index, float scale, float support)
{
    T3 leftIndex = 0;
    if (scale != 0.0f) {
        if (index > 0) {
            index -= 1;
        }
        leftIndex = Simt::Max(static_cast<T3>(static_cast<float>(index) / scale - support) - 1, static_cast<T3>(0));
    }
    return leftIndex;
}

static __aicore__ inline float WeightCalculate(float x)
{
    if (x < 0.0f) {
        x = -1.0f * x;
    }
    if (x < 1.0f) {
        return 1.0f - x;
    }
    return 0.0f;
}

template <typename T1, typename T2, typename T3>
__aicore__ __attribute__((always_inline)) inline void SimtCompute(__gm__ T1 *inputGm, __gm__ T1 *outputGm,
    T3 blkStartOffset, T3 blkProcessNum, T3 lenN, T3 lenC, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T3 lenSrcH, 
    T3 lenSrcW, T3 lenDstH, T3 lenDstW, T3 maxInterpSizeH, T3 maxInterpSizeW, float scaleH, float scaleW, float invScaleH, float invScaleW, 
    float supportH, float supportW)
{
    T3 lenSrcHw = lenSrcH * lenSrcW;
    for (T3 idx = static_cast<T3>(Simt::GetThreadIdx()); idx < blkProcessNum;
        idx += static_cast<T3>(Simt::GetThreadNum<0>())) {
        T3 yGmIdx = blkStartOffset + idx;
        T2 W = 0;
        T2 H = 0;
        T2 NC = 0;
        T2 tmpRes = Simt::UintDiv(static_cast<T2>(yGmIdx), mW, shiftW);
        W = yGmIdx - tmpRes * lenDstW;
        NC = Simt::UintDiv(tmpRes, mH, shiftH);
        H = tmpRes - NC * lenDstH;

        T3 leftH = GetLeftIndex<T2, T3>(H, scaleH, supportH);
        T3 leftW = GetLeftIndex<T2, T3>(W, scaleW, supportW);
        T3 rightH = Simt::Min(leftH + maxInterpSizeH, lenSrcH);
        T3 rightW = Simt::Min(leftW + maxInterpSizeW, lenSrcW);
        float value = 0.0f;
        for (T3 h = leftH;h < rightH;h ++) {
            float centerH = scaleH * (static_cast<float>(h) + 0.5f);
            T3 minH = Simt::Max(static_cast<T3>(Simt::Floor(centerH - supportH + 0.5f)), static_cast<T3>(0));
            T3 maxH = Simt::Min(static_cast<T3>(Simt::Floor(centerH + supportH + 0.5f)), lenDstH);
            if (H >= maxH) {
                continue;
            }
            if (H < minH) {
                break;
            }
            float totalWeightsH = 0.0f;
            for(T3 j = minH;j < maxH;j ++) {
                const float distanceH = (static_cast<float>(j) - centerH + 0.5f) * invScaleH;
                const float w = WeightCalculate(distanceH);
                totalWeightsH += w;
            }
            const float distanceH = (static_cast<float>(H) - centerH + 0.5f) * invScaleH;
            float weightsH = WeightCalculate(distanceH);
            if (totalWeightsH != 0.0f) {
                weightsH /= totalWeightsH;
            }
            for (T3 w = leftW;w < rightW;w ++) {
                float centerW = scaleW * (static_cast<float>(w) + 0.5f);
                T3 minW = Simt::Max(static_cast<T3>(Simt::Floor(centerW - supportW + 0.5f)), static_cast<T3>(0));
                T3 maxW = Simt::Min(static_cast<T3>(Simt::Floor(centerW + supportW + 0.5f)), lenDstW);
                if (W >= maxW) {
                    continue;
                }
                if (W < minW) {
                    break;
                }
                float totalWeightsW = 0.0f;
                for(T3 i = minW;i < maxW;i ++) {
                    const float distanceW = (static_cast<float>(i) - centerW + 0.5f) * invScaleW;
                    const float w = WeightCalculate(distanceW);
                    totalWeightsW += w;
                }
                const float distanceW = (static_cast<float>(W) - centerW + 0.5f) * invScaleW;
                float weightsW = WeightCalculate(distanceW);
                if (totalWeightsW != 0.0f) {
                    weightsW /= totalWeightsW;
                }         
                const T3 input_idx = NC * lenSrcHw + h * lenSrcW + w;
                value += inputGm[input_idx] * weightsH * weightsW;
            }
        }
        outputGm[yGmIdx] = value;


        // // 计算中心位置
        // const float centerH = scaleH * (static_cast<float>(H) + 0.5f);
        // const float centerW = scaleW * (static_cast<float>(W) + 0.5f);
    
        // // 计算垂直边界
        // T3 minH = static_cast<T3>(Simt::Floor(centerH - supportH + 0.5f));
        // T3 maxH = static_cast<T3>(Simt::Floor(centerH + supportH + 0.5f));
        // minH = Simt::Max(minH, static_cast<T3>(0));
        // maxH = Simt::Min(maxH, lenSrcH);
        // const T3 sizeH = maxH - minH;
    
        // // 计算水平边界
        // T3 minW = static_cast<T3>(Simt::Floor(centerW - supportW + 0.5f));
        // T3 maxW = static_cast<T3>(Simt::Floor(centerW + supportW + 0.5f));
        // minW = Simt::Max(minW, static_cast<T3>(0));
        // maxW = Simt::Min(maxW, lenSrcW);
        // const T3 sizeW = maxW - minW;
    
        // // 计算垂直权重和
        // float totalWeightsH = 0.0f;
        // for (T3 j = 0; j < sizeH; ++j) {
        //     const T3 jH = minH + j;
        //     const float distanceH = (static_cast<float>(jH) - centerH + 0.5f) * invScaleH;
        //     const float w = WeightCalculate(distanceH);
        //     totalWeightsH += w;
        // }
    
        // // 计算水平权重和
        // float totalWeightsW = 0.0f;
        // for (T3 k = 0; k < sizeW; ++k) {
        //     const T3 kW = minW + k;
        //     const float distanceW = (static_cast<float>(kW) - centerW + 0.5f) * invScaleW;
        //     const float w = WeightCalculate(distanceW);
        //     totalWeightsW += w;
        // }

        // T3 lenSrcHw = lenSrcH * lenSrcW;
        // float value = 0.0f;
        // for (T3 m = 0; m < sizeH; ++m) {
        //     const T3 mH = minH + m;
        //     const float distanceH = (static_cast<float>(mH) - centerH + 0.5f) * invScaleH;
        //     float weightsH = WeightCalculate(distanceH);
        //     if (totalWeightsH != 0.0f) {
        //         weightsH /= totalWeightsH;
        //     }
        //     const T3 clampedH = Simt::Max(static_cast<T3>(0), Simt::Min(lenSrcH - 1, mH));               
        //     for (T3 n = 0; n < sizeW; ++n) {
        //         const T3 nW = minW + n;
        //         const float distanceW = (static_cast<float>(nW) - centerW + 0.5f) * invScaleW;
        //         float weightsW = WeightCalculate(distanceW);
        //         if (totalWeightsW != 0.0f) {
        //             weightsW /= totalWeightsW;
        //         }
        //         const T3 clampedW = Simt::Max(static_cast<T3>(0), Simt::Min(lenSrcW - 1, nW));              
        //         const T3 input_idx = NC * lenSrcHw + clampedH * lenSrcW + clampedW;
        //         value += inputGm[input_idx] * weightsH * weightsW;
        //     }
        // }
        // outputGm[yGmIdx] = value;
    }
}

template <typename T1, typename T2, typename T3>
__simt_vf__ LAUNCH_BOUND(THREAD_NUM_B32)__aicore__ void calleeInt32(__gm__ T1 *inputGm, __gm__ T1 *outputGm,
    T3 blkStartOffset, T3 blkProcessNum, T3 lenN, T3 lenC, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T3 lenSrcH, 
    T3 lenSrcW, T3 lenDstH, T3 lenDstW, T3 maxInterpSizeH, T3 maxInterpSizeW, float scaleH, float scaleW, 
    float invScaleH, float invScaleW, float supportH, float supportW)
{
    SimtCompute<T1, T2, T3>(inputGm, outputGm, blkStartOffset, blkProcessNum, lenN, lenC, mH, shiftH, 
        mW, shiftW, lenSrcH, lenSrcW, lenDstH, lenDstW, maxInterpSizeH, maxInterpSizeW, scaleH, scaleW, 
        invScaleH, invScaleW, supportH, supportW);
}

template <typename T1, typename T2, typename T3>
__simt_vf__ LAUNCH_BOUND(THREAD_NUM_B64)__aicore__ void calleeInt64(__gm__ T1 *inputGm, __gm__ T1 *outputGm, 
    T3 blkStartOffset, T3 blkProcessNum, T3 lenN, T3 lenC, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T3 lenSrcH, 
    T3 lenSrcW, T3 lenDstH, T3 lenDstW, T3 maxInterpSizeH, T3 maxInterpSizeW, float scaleH, float scaleW, 
    float invScaleH, float invScaleW, float supportH, float supportW)
{
    SimtCompute<T1, T2, T3>(inputGm, outputGm, blkStartOffset, blkProcessNum, lenN, lenC, mH, shiftH,
        mW, shiftW, lenSrcH, lenSrcW, lenDstH, lenDstW, maxInterpSizeH, maxInterpSizeW, scaleH, scaleW, 
        invScaleH, invScaleW, supportH, supportW);
}

}// namespace UpsampleBilinear2dAABackward
#endif // UPSAMPLE_BILINEAR2D_AA_BACKWARD_SIMT_BASE_H