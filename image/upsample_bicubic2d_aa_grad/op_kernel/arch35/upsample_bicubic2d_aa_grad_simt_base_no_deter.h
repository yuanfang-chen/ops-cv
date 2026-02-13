/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file upsample_bicubic2d_aa_grad_simt_base.h
 * \brief
 */

#ifndef UPSAMPLE_BICUBIC2D_AA_GRAD_SIMT_BASE_H
#define UPSAMPLE_BICUBIC2D_AA_GRAD_SIMT_BASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "./upsample_bicubic2d_aa_grad_tiling_data.h"

namespace UpsampleBicubic2dAAGrad {
using namespace AscendC;

const int32_t THREAD_NUM_B32 = 512;
const int32_t THREAD_NUM_B64 = 512;
const uint64_t SCH_ID_1 = 1;

static __aicore__ inline float CubicConvolution1(float x)
{
    return static_cast<float>((1.5f * x - 2.5f) * x * x + 1.0f);
}
static __aicore__ inline float CubicConvolution2(float x)
{
    return static_cast<float>(((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f);
}
static __aicore__ inline float CubicFilterAA(float x)
{
    x = Simt::Abs(x);
    if (x < 1.0f) {
        return CubicConvolution1(x);
    } else if (x < 2.0f) {
        return CubicConvolution2(x);
    } else {
        return 0.0f;
    }
}

template <typename T1, typename T2, typename T3, uint64_t schId>
__aicore__ __attribute__((always_inline)) inline void SimtNoDeterCompute(__gm__ T1 *inputGm, __gm__ T1 *outputGm,
    T3 blkStartOffset, T3 blkProcessNum, T3 lenN, T3 lenC, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T3 lenSrcH, 
    T3 lenSrcW, T3 lenDstH, T3 lenDstW, float scaleH, float scaleW, float invScaleH, float invScaleW, 
    float supportH, float supportW)
{
    const int32_t interp_height = Simt::Ceil(supportH) * 2 + 1;
    const int32_t interp_width = Simt::Ceil(supportW) * 2 + 1;

    for (T3 idx = static_cast<T3>(Simt::GetThreadIdx()); idx < blkProcessNum;
        idx += static_cast<T3>(Simt::GetThreadNum<0>())) {
        T3 xGmIdx = blkStartOffset + idx;
    // Simt::printf("outputGm %p\n", outputGm);
    // Simt::printf("outputGmOffset %p\n", outputGm+1);
    // Simt::printf("outputGmOffset %d\n", (__gm__ T1 *)(outputGm.GetPhyAddr()));
    
        // if (blkStartOffset == 0) {
        //     Simt::printf("xGmIdx: %d, mW: %d, shiftW: %d, lenDstW: %d\n", xGmIdx, mW, shiftW, lenDstW);
        // }
        // Simt::printf("blkStartOffset: %d\n", blkStartOffset);
        T2 W = 0;
        T2 H = 0;
        T2 NC = 0;
        // Simt::printf("xGmIdx: %d, mW: %d, shiftW: %d, lenDstW: %d\n", xGmIdx, mW, shiftW, lenDstW);
        // mW shiftW为除数，实际上为lenDstW
        // 实际为 xGmIdx / lenDstW
        T2 tmpRes = Simt::UintDiv(static_cast<T2>(xGmIdx), mW, shiftW);
        // if (idx == 0) {
        //     Simt::printf("tmpRes: %d\n", tmpRes);
        // }
        W = xGmIdx - tmpRes * lenSrcW;
        // 实际为 tmpRes / lenDstW
        NC = Simt::UintDiv(tmpRes, mH, shiftH);
        // Simt::printf("NC: %d\n", NC);
        H = tmpRes - NC * lenSrcH;

        float inputCenterH;
        if (likely(scaleH > 0.0f)) {
            inputCenterH = (static_cast<float>(H) + 0.5f) * scaleH;
        } else {
            inputCenterH = 0.5f;
        }

        T3 minH = static_cast<T3>(Simt::Floor(inputCenterH - supportH+ 0.5f));
        T3 maxH = static_cast<T3>(Simt::Floor(inputCenterH + supportH+ 0.5f));
        minH = Simt::Max(minH, static_cast<T3>(0));
        maxH = Simt::Min(maxH, lenDstH);

        float totalWeightH = 0.0f;
        for (T3 h = minH; h < maxH; ++h) {
            float weightH = CubicFilterAA((static_cast<float>(h) - static_cast<float>(inputCenterH) + 0.5f) * invScaleH);
            // if (blkStartOffset == 0) {
            //     Simt::printf("inputCenterH: %f, invScaleH: %f\n", inputCenterH, invScaleH);
            //     Simt::printf("h: %d, weightH: %f\n", h, weightH);
            //     Simt::printf("(static_cast<float>(h) - (static_cast<float>(inputCenterH) + 0.5f)) * invScaleH: %f\n", (static_cast<float>(h) - (static_cast<float>(inputCenterH) + 0.5f)) * invScaleH);
            // }
            totalWeightH += weightH;
        }
        // if (blkStartOffset == 0) {
        //     Simt::printf("minH: %d, maxH: %d\n", minH, maxH);
        //     Simt::printf("totalWeightH: %f\n", totalWeightH);
        // }
        if (totalWeightH == 0.0f) {
            continue;
        }
        
        float inputCenterW;

        if (likely(scaleW > 0.0f)) {
            inputCenterW = (static_cast<float>(W) + 0.5f) * scaleW;
        } else {
            inputCenterW = 0.5f;
        }
        T3 minW = static_cast<T3>(Simt::Floor(inputCenterW - supportW+ 0.5f));
        T3 maxW = static_cast<T3>(Simt::Floor(inputCenterW + supportW+ 0.5f));
        minW = Simt::Max(minW, static_cast<T3>(0));
        maxW = Simt::Min(maxW, lenDstW);
        
        float totalWeightW = 0.0f;
        for (T3 w = minW; w < maxW; ++w) {
            float weightW = CubicFilterAA((static_cast<float>(w) - static_cast<float>(inputCenterW) + 0.5f) * invScaleW);
            totalWeightW += weightW;
        }
            // if (xGmIdx == 1) {
                //     Simt::printf("totalWeightW: %f\n", totalWeightW);
                // }
        // Simt::printf("xGmIdx %d totalWeightH: %f totalWeightW: %f\n", xGmIdx, totalWeightH, totalWeightW);
        if (totalWeightW == 0.0f) {
            continue;
        }
        float totalWeight = totalWeightH * totalWeightW;
        // if (blkStartOffset == 0) {
        //     Simt::printf("minW: %d, maxW: %d\n", minW, maxW);
            // Simt::printf("totalWeightH: %f, totalWeightW: %f\n", totalWeightH, totalWeightW);
        // }
        // Simt::printf("xGmIdx %d\n", xGmIdx);
        for (T3 h = minH; h < maxH; ++h) {
            float weightH = CubicFilterAA((static_cast<float>(h) - static_cast<float>(inputCenterH) + 0.5f) * invScaleH);
            // if (blkStartOffset == 0) {
            //     Simt::printf("h: %d, weightH: %f\n", h, weightH);
            // }
            // Simt::printf("minH: %d, maxH: %d, minW: %d, maxW: %d h: %d weightH: %f\n", minH, maxH, minW, maxW, h, weightH);
            if (weightH == 0.0f) {
                continue;
            }
            const T3 clampedH = Simt::Max(static_cast<T3>(0), Simt::Min(lenDstH, h));      
            // Simt::printf("minH: %d, maxH: %d, minW: %d, maxW: %d h: %d clampedH: %d\n", minH, maxH, minW, maxW, h, clampedH);
            // Simt::printf("xGmIdx %d w: %d\n", xGmIdx, w);
       
            for (T3 w = minW; w < maxW; ++w) {
                float weightW = CubicFilterAA((static_cast<float>(w) - static_cast<float>(inputCenterW) + 0.5f) * invScaleW);
                // if (xGmIdx == 1) {
                //     Simt::printf("h: %d, w: %d, dist: %f, weight: %f, weightW: %f\n", h, w, (static_cast<float>(w) - static_cast<float>(inputCenterW) + 0.5f) * invScaleW,  CubicFilterAA((static_cast<float>(w) - static_cast<float>(inputCenterW) + 0.5f) * invScaleW),weightW);
                // }
                // Simt::printf("xGmIdx %d w: %d\n", xGmIdx, w);
            // if (blkStartOffset == 0) {
            //     Simt::printf("h: %d, weightH: %f, w: %d, weightW: %f\n", h, weightH, w, weightW);
            // }
                if (weightW == 0.0f) {
                    continue;
                }
                const T3 clampedW = Simt::Max(static_cast<T3>(0), Simt::Min(lenDstW - 1, w));              
                const T3 outputIdx = NC * lenDstH * lenDstW + clampedH * lenDstW + clampedW;
                // Simt::printf("outputIdx %d xGmIdx %d NC %d lenDstH %d lenDstW %d clampedH %d clampedW %d\n", outputIdx, xGmIdx, NC, lenDstH, lenDstW, clampedH, clampedW);
                float value = inputGm[xGmIdx] * weightH * weightW / totalWeight;
                // if (xGmIdx == 1) {
                //     Simt::printf("outputIdx: %d, weightH: %f, weightW: %f, value: %f\n", outputIdx, weightH, weightW, value);
                // }
                // Simt::AtomicAdd(outputGm[outputIdx], static_cast<T1>(value));
                // Simt::AtomicAdd(outputGm + outputIdx, static_cast<T1>(value));
                // Simt::printf("outputIdx %d\n", outputIdx);
                // Simt::printf("outAddress %p\n",outputGm + outputIdx);
                // if (outputIdx < 147328 || outputIdx > 147328) {
                //     continue;
                //     // Simt::printf("xGmIdx %d outputIdx %d\n", xGmIdx, outputIdx);
                // }
                // else {
                    //     // Simt::printf("xGmIdx %d\n", xGmIdx);
                    
                    // }
                // Simt::printf("xGmIdx %d outputIdx %d outputGm[outputIdx] %f value: %f\n", xGmIdx, outputIdx, outputGm[outputIdx], value);
                // Simt::printf("xGmIdx %d outputIdx %d\n", xGmIdx, outputIdx);
                Simt::AtomicAdd(outputGm + outputIdx, static_cast<T1>(value));
                // Simt::printf("xGmIdx %d outputIdx %d outputGm[outputIdx] %f\n", xGmIdx, outputIdx, outputGm[outputIdx]);
                // if (outputIdx == 147328) {
                //     Simt::printf("xGmIdx %d outputIdx %d outputGm[outputIdx] %f value: %f\n", xGmIdx, outputIdx, outputGm[outputIdx], value);
                // }
                // outputGm[outputIdx] += value;
                // outputGm[outputIdx] += value / totalWeight;

            }
        }
    }
}

template <typename T1, typename T2, typename T3, uint64_t schId>
__simt_vf__ LAUNCH_BOUND(THREAD_NUM_B32)__aicore__ void calleeNoDeterInt32(__gm__ T1 *inputGm, __gm__ T1 *outputGm,
    T3 blkStartOffset, T3 blkProcessNum, T3 lenN, T3 lenC, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T3 lenSrcH, 
    T3 lenSrcW, T3 lenDstH, T3 lenDstW, float scaleH, float scaleW, float invScaleH, float invScaleW, 
    float supportH, float supportW)
{
    SimtNoDeterCompute<T1, T2, T3, schId>(inputGm, outputGm, blkStartOffset, blkProcessNum, lenN, lenC, mH, shiftH, 
        mW, shiftW, lenSrcH, lenSrcW, lenDstH, lenDstW, scaleH, scaleW, invScaleH, invScaleW, supportH, supportW);
}

template <typename T1, typename T2, typename T3, uint64_t schId>
__simt_vf__ LAUNCH_BOUND(THREAD_NUM_B64)__aicore__ void calleeNoDeterInt64(__gm__ T1 *inputGm, __gm__ T1 *outputGm, 
    T3 blkStartOffset, T3 blkProcessNum, T3 lenN, T3 lenC, T2 mH, T2 shiftH, T2 mW, T2 shiftW, T3 lenSrcH, 
    T3 lenSrcW, T3 lenDstH, T3 lenDstW, float scaleH, float scaleW, float invScaleH, float invScaleW, 
    float supportH, float supportW)
{
    SimtNoDeterCompute<T1, T2, T3, schId>(inputGm, outputGm, blkStartOffset, blkProcessNum, lenN, lenC, mH, shiftH,
        mW, shiftW, lenSrcH, lenSrcW, lenDstH, lenDstW, scaleH, scaleW, invScaleH, invScaleW, supportH, supportW);
}

}// namespace UpsampleBicubic2dAAGradNonDeter
#endif // UPSAMPLE_BICUBIC2D_AA_GRAD_SIMT_BASE_NO_DETER_H
