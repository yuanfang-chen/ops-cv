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
 * \file aipp_base.h
 * \brief aipp kernel base
 */
#ifndef AIPP_OP_KERNEL_ARCH35_BASE_H
#define AIPP_OP_KERNEL_ARCH35_BASE_H

#include "kernel_operator.h"
#include "aipp_struct.h"

#define CLIP3(x, min, max) ((x) < (min) ? (min) : ((x) > (max) ? (max) : (x)))

namespace Aipp_Kernel {
using namespace AscendC;
constexpr uint32_t MAX_TGHREAD_NUM = 256;
constexpr uint32_t CSC_MATRIX_SCALE = 512;
constexpr uint8_t CHANNEL_THREE = 3;
constexpr uint8_t YUV_PER_DEAL_NUM = 4;
constexpr uint8_t YUV_DEAL_NUM_0 = 0;
constexpr uint8_t YUV_DEAL_NUM_1 = 1;
constexpr uint8_t YUV_DEAL_NUM_2 = 2;
constexpr uint8_t YUV_DEAL_NUM_3 = 3;
constexpr uint8_t CHANNEL_NUM_0 = 0;
constexpr uint8_t CHANNEL_NUM_1 = 1;
constexpr uint8_t CHANNEL_NUM_2 = 2;
constexpr uint8_t DIGIT_2 = 2;
constexpr uint8_t DIGIT_3 = 3;
constexpr uint8_t NCHW_FORMAT_INDEX = 1;
constexpr uint8_t NHWC_FORMAT_INDEX = 2;

template <typename T, typename DataType>
class AippBase {
public:
    __aicore__ inline AippBase(){};
    __aicore__ inline void BaseInit(const AippTilingData& tilingData);

public:
    AippTilingData tilingData_ = {};

    uint64_t totalNum_ = 0;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 0;
};

template <typename T, typename DataType>
__aicore__ inline void AippBase<T, DataType>::BaseInit(const AippTilingData& tilingData)
{
    tilingData_ = tilingData;

    blockNum_ = GetBlockNum();
    blockIdx_ = GetBlockIdx();
    totalNum_ = tilingData_.batchNum * tilingData_.cropParam.cropSizeH * tilingData_.cropParam.cropSizeW;
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void DataConversion(
    T& dst, uint8_t src, const DtcParam& dtcParam, int32_t channelIndex)
{
    if constexpr (sizeof(T) == DIGIT_2) {
        if (channelIndex == 0) {
            dst = (static_cast<T>(src - dtcParam.dtcPixelMeanChn0) - static_cast<T>(dtcParam.dtcPixelMinChn0)) *
                  static_cast<T>(dtcParam.dtcPixelVarReciChn0);
        } else if (channelIndex == 1) {
            dst = (static_cast<T>(src - dtcParam.dtcPixelMeanChn1) - static_cast<T>(dtcParam.dtcPixelMinChn1)) *
                  static_cast<T>(dtcParam.dtcPixelVarReciChn1);
        } else if (channelIndex == 2) {
            dst = (static_cast<T>(src - dtcParam.dtcPixelMeanChn2) - static_cast<T>(dtcParam.dtcPixelMinChn2)) *
                  static_cast<T>(dtcParam.dtcPixelVarReciChn2);
        } else if (channelIndex == 3) {
            dst = (static_cast<T>(src - dtcParam.dtcPixelMeanChn3) - static_cast<T>(dtcParam.dtcPixelMinChn3)) *
                  static_cast<T>(dtcParam.dtcPixelVarReciChn3);
        }
    } else {
        dst = src;
    }
}

template <typename DataType>
__aicore__ __attribute__((always_inline)) inline void RgbComputeDstIdx(
    RgbPack<DataType> &dstIdx, const CoordPack<DataType>& coord, const CropParam &cropParam, uint8_t outputFormat)
{
    if (outputFormat == NCHW_FORMAT_INDEX) {
        dstIdx.r = coord.nIdx * cropParam.cropSizeH * cropParam.cropSizeW * CHANNEL_THREE +
                   coord.hIdx * cropParam.cropSizeW  + coord.wIdx;
        dstIdx.g = dstIdx.r + cropParam.cropSizeH * cropParam.cropSizeW;
        dstIdx.b = dstIdx.g + cropParam.cropSizeH * cropParam.cropSizeW;
    } else {
        dstIdx.r = coord.nIdx * cropParam.cropSizeH * cropParam.cropSizeW * CHANNEL_THREE +
                   coord.hIdx * cropParam.cropSizeW * CHANNEL_THREE + coord.wIdx * CHANNEL_THREE;
        dstIdx.g = dstIdx.r + 1;
        dstIdx.b = dstIdx.g + 1;
    }
}

template <typename DataType>
__aicore__ __attribute__((always_inline)) inline void RgbComputeSrcIdx(
    RgbPack<DataType> &srcIdx, const CoordPack<DataType>& coord,
    uint32_t inputSizeH, uint32_t inputSizeW, const CropParam &cropParam)
{
    srcIdx.r = coord.nIdx * inputSizeH * inputSizeW * CHANNEL_THREE +
                    (cropParam.cropStartPosH + coord.hIdx) * inputSizeW * CHANNEL_THREE +
                    (cropParam.cropStartPosW + coord.wIdx) * CHANNEL_THREE;
    srcIdx.g = srcIdx.r + 1;
    srcIdx.b = srcIdx.g + 1;
}

template <typename DataType>
__aicore__ __attribute__((always_inline)) inline void YuvComputeDstIdx(
    RgbPack<DataType>* dstIdx, const CoordPack<DataType>& coord, const CropParam &cropParam, uint8_t outputFormat)
{
    if (outputFormat == NCHW_FORMAT_INDEX) {
        dstIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (cropParam.cropSizeH * cropParam.cropSizeW * CHANNEL_THREE) + 
                                DIGIT_2 * coord.hIdx * cropParam.cropSizeW  + DIGIT_2 * coord.wIdx;
        dstIdx[YUV_DEAL_NUM_0].g = dstIdx[YUV_DEAL_NUM_0].r + cropParam.cropSizeH * cropParam.cropSizeW;
        dstIdx[YUV_DEAL_NUM_0].b = dstIdx[YUV_DEAL_NUM_0].g + cropParam.cropSizeH * cropParam.cropSizeW;

        dstIdx[YUV_DEAL_NUM_1].r = dstIdx[YUV_DEAL_NUM_0].r + 1;
        dstIdx[YUV_DEAL_NUM_1].g = dstIdx[YUV_DEAL_NUM_0].g + 1;
        dstIdx[YUV_DEAL_NUM_1].b = dstIdx[YUV_DEAL_NUM_0].b + 1;

        dstIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (cropParam.cropSizeH * cropParam.cropSizeW * CHANNEL_THREE) +
                                    (DIGIT_2 * coord.hIdx + 1) * cropParam.cropSizeW + DIGIT_2 * coord.wIdx;
        dstIdx[YUV_DEAL_NUM_2].g = dstIdx[YUV_DEAL_NUM_2].r + cropParam.cropSizeH * cropParam.cropSizeW;
        dstIdx[YUV_DEAL_NUM_2].b = dstIdx[YUV_DEAL_NUM_2].g + cropParam.cropSizeH * cropParam.cropSizeW;

        dstIdx[YUV_DEAL_NUM_3].r = dstIdx[YUV_DEAL_NUM_2].r + 1;
        dstIdx[YUV_DEAL_NUM_3].g = dstIdx[YUV_DEAL_NUM_2].g + 1;
        dstIdx[YUV_DEAL_NUM_3].b = dstIdx[YUV_DEAL_NUM_2].b + 1;
    } else {
        dstIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (cropParam.cropSizeH * cropParam.cropSizeW * CHANNEL_THREE) + 
                                DIGIT_2 * coord.hIdx * cropParam.cropSizeW * CHANNEL_THREE +
                                DIGIT_2 * coord.wIdx * CHANNEL_THREE;
        dstIdx[YUV_DEAL_NUM_0].g = dstIdx[YUV_DEAL_NUM_0].r + 1;
        dstIdx[YUV_DEAL_NUM_0].b = dstIdx[YUV_DEAL_NUM_0].g + 1;

        dstIdx[YUV_DEAL_NUM_1].r = dstIdx[YUV_DEAL_NUM_0].r + CHANNEL_THREE;
        dstIdx[YUV_DEAL_NUM_1].g = dstIdx[YUV_DEAL_NUM_0].g + CHANNEL_THREE;
        dstIdx[YUV_DEAL_NUM_1].b = dstIdx[YUV_DEAL_NUM_0].b + CHANNEL_THREE;

        dstIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (cropParam.cropSizeH * cropParam.cropSizeW * CHANNEL_THREE) +
                                    (DIGIT_2 * coord.hIdx + 1) * cropParam.cropSizeW * CHANNEL_THREE +
                                    DIGIT_2 * coord.wIdx * CHANNEL_THREE;
        dstIdx[YUV_DEAL_NUM_2].g = dstIdx[YUV_DEAL_NUM_2].r + 1;
        dstIdx[YUV_DEAL_NUM_2].b = dstIdx[YUV_DEAL_NUM_2].g + 1;

        dstIdx[YUV_DEAL_NUM_3].r = dstIdx[YUV_DEAL_NUM_2].r + CHANNEL_THREE;
        dstIdx[YUV_DEAL_NUM_3].g = dstIdx[YUV_DEAL_NUM_2].g + CHANNEL_THREE;
        dstIdx[YUV_DEAL_NUM_3].b = dstIdx[YUV_DEAL_NUM_2].b + CHANNEL_THREE;
    }
}

template <typename DataType>
__aicore__ __attribute__((always_inline)) inline void YuvComputeSrcYIdx(
    DataType* srcYIdx, const CoordPack<DataType>& coord, const CropParam &cropParam,
    uint32_t inputSizeW, uint32_t inputSizeH)
{
    srcYIdx[YUV_DEAL_NUM_0] = coord.nIdx * inputSizeH * inputSizeW * DIGIT_3 / DIGIT_2 + 
                        (cropParam.cropStartPosH + DIGIT_2 * coord.hIdx) * inputSizeW +
                            (cropParam.cropStartPosW + DIGIT_2 * coord.wIdx);
    srcYIdx[YUV_DEAL_NUM_1] = srcYIdx[YUV_DEAL_NUM_0] + 1;
    srcYIdx[YUV_DEAL_NUM_2] = coord.nIdx * inputSizeH * inputSizeW * DIGIT_3 / DIGIT_2 +
                            (cropParam.cropStartPosH + DIGIT_2 * coord.hIdx + 1) * inputSizeW +
                            (cropParam.cropStartPosW + DIGIT_2 * coord.wIdx);
    srcYIdx[YUV_DEAL_NUM_3] = srcYIdx[YUV_DEAL_NUM_2] + 1;
}

} // namespace Aipp_Kernel

#endif // AIPP_OP_KERNEL_ARCH35_BASE_H