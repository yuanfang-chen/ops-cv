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
 * \file aipp_yuv.h
 * \brief aipp yuv
 */

#ifndef AIPP_OP_KERNEL_ARCH35_YUV_H
#define AIPP_OP_KERNEL_ARCH35_YUV_H

#include "aipp_base.h"
#include "simt_api/math_functions.h"

namespace Aipp_Kernel {
using namespace AscendC;

template <typename T, typename DataType>
class AippYuvGray : public AippBase<T, DataType> {
public:
    __aicore__ inline AippYuvGray(){};
    __aicore__ inline void Init(const AippTilingData& tilingData);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y);

private:
    uint16_t blockDimX_ = MAX_TGHREAD_NUM;
};

template <typename T, typename DataType>
__aicore__ inline void AippYuvGray<T, DataType>::Init(const AippTilingData& tilingData)
{
    this->BaseInit(tilingData);
}

template <typename DataType>
__aicore__ __attribute__((always_inline)) inline void ComputeDstIdx(
    RgbPack<DataType>* dstGrayIdx, const CoordPack<DataType>& coord, uint32_t cropSizeH, 
    uint64_t cropSizeW, uint8_t outputFormat)
{
    if (outputFormat == NCHW_FORMAT_INDEX) {
        dstGrayIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) + 
                                DIGIT_TWO * coord.hIdx * cropSizeW  + DIGIT_TWO * coord.wIdx;
        dstGrayIdx[YUV_DEAL_NUM_0].g = dstGrayIdx[YUV_DEAL_NUM_0].r + cropSizeH * cropSizeW;
        dstGrayIdx[YUV_DEAL_NUM_0].b = dstGrayIdx[YUV_DEAL_NUM_0].g + cropSizeH * cropSizeW;

        dstGrayIdx[YUV_DEAL_NUM_1].r = dstGrayIdx[YUV_DEAL_NUM_0].r + 1;
        dstGrayIdx[YUV_DEAL_NUM_1].g = dstGrayIdx[YUV_DEAL_NUM_0].g + 1;
        dstGrayIdx[YUV_DEAL_NUM_1].b = dstGrayIdx[YUV_DEAL_NUM_0].b + 1;

        dstGrayIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) +
                                    (DIGIT_TWO * coord.hIdx + 1) * cropSizeW + DIGIT_TWO * coord.wIdx;
        dstGrayIdx[YUV_DEAL_NUM_2].g = dstGrayIdx[YUV_DEAL_NUM_2].r + cropSizeH * cropSizeW;
        dstGrayIdx[YUV_DEAL_NUM_2].b = dstGrayIdx[YUV_DEAL_NUM_2].g + cropSizeH * cropSizeW;

        dstGrayIdx[YUV_DEAL_NUM_3].r = dstGrayIdx[YUV_DEAL_NUM_2].r + 1;
        dstGrayIdx[YUV_DEAL_NUM_3].g = dstGrayIdx[YUV_DEAL_NUM_2].g + 1;
        dstGrayIdx[YUV_DEAL_NUM_3].b = dstGrayIdx[YUV_DEAL_NUM_2].b + 1;
    } else {
        dstGrayIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) + 
                                DIGIT_TWO * coord.hIdx * cropSizeW * RGB_CHANNEL_NUM +
                                DIGIT_TWO * coord.wIdx * RGB_CHANNEL_NUM;
        dstGrayIdx[YUV_DEAL_NUM_0].g = dstGrayIdx[YUV_DEAL_NUM_0].r + 1;
        dstGrayIdx[YUV_DEAL_NUM_0].b = dstGrayIdx[YUV_DEAL_NUM_0].g + 1;

        dstGrayIdx[YUV_DEAL_NUM_1].r = dstGrayIdx[YUV_DEAL_NUM_0].r + RGB_CHANNEL_NUM;
        dstGrayIdx[YUV_DEAL_NUM_1].g = dstGrayIdx[YUV_DEAL_NUM_0].g + RGB_CHANNEL_NUM;
        dstGrayIdx[YUV_DEAL_NUM_1].b = dstGrayIdx[YUV_DEAL_NUM_0].b + RGB_CHANNEL_NUM;

        dstGrayIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) +
                                    (DIGIT_TWO * coord.hIdx + 1) * cropSizeW * RGB_CHANNEL_NUM +
                                    DIGIT_TWO * coord.wIdx * RGB_CHANNEL_NUM;
        dstGrayIdx[YUV_DEAL_NUM_2].g = dstGrayIdx[YUV_DEAL_NUM_2].r + 1;
        dstGrayIdx[YUV_DEAL_NUM_2].b = dstGrayIdx[YUV_DEAL_NUM_2].g + 1;

        dstGrayIdx[YUV_DEAL_NUM_3].r = dstGrayIdx[YUV_DEAL_NUM_2].r + RGB_CHANNEL_NUM;
        dstGrayIdx[YUV_DEAL_NUM_3].g = dstGrayIdx[YUV_DEAL_NUM_2].g + RGB_CHANNEL_NUM;
        dstGrayIdx[YUV_DEAL_NUM_3].b = dstGrayIdx[YUV_DEAL_NUM_2].b + RGB_CHANNEL_NUM;
    }
}

template <typename DataType>
__aicore__ __attribute__((always_inline)) inline void ComputeSrcIdx(
    DataType* srcYIdx, const CoordPack<DataType>& coord, uint32_t cropStartPosH,
    uint32_t cropStartPosW, uint32_t inputSizeW, uint64_t inputSizeH)
{
    srcYIdx[YUV_DEAL_NUM_0] = coord.nIdx * inputSizeH * inputSizeW * 3 / 2 + 
                        (cropStartPosH + DIGIT_TWO * coord.hIdx) * inputSizeW +
                            (cropStartPosW + DIGIT_TWO * coord.wIdx);
    srcYIdx[YUV_DEAL_NUM_1] = srcYIdx[YUV_DEAL_NUM_0] + 1;
    srcYIdx[YUV_DEAL_NUM_2] = coord.nIdx * inputSizeH * inputSizeW * 3 / 2 +
                            (cropStartPosH + DIGIT_TWO * coord.hIdx + 1) * inputSizeW +
                            (cropStartPosW + DIGIT_TWO * coord.wIdx);
    srcYIdx[YUV_DEAL_NUM_3] = srcYIdx[YUV_DEAL_NUM_2] + 1;
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeYuvGray(
    __gm__ uint8_t* yuvGM, __gm__ T* outputGM, const AippTilingData tD,
    uint32_t blockIdx, uint32_t blockNum, uint64_t batchSize)
{
    uint8_t outputFormat = tD.outputFormat;
    uint32_t inputSizeH = tD.inputSizeH;
    uint32_t inputSizeW = tD.inputSizeW;
    uint32_t cropSizeH = tD.cropParam.cropSizeH;
    uint32_t cropSizeW = tD.cropParam.cropSizeW;
    uint32_t cropStartPosH = tD.cropParam.cropStartPosH;
    uint32_t cropStartPosW = tD.cropParam.cropStartPosW;

    for (DataType idx = Simt::GetThreadIdx() + blockIdx * Simt::GetThreadNum(); idx < batchSize;
         idx += blockNum * Simt::GetThreadNum()) {
        // once calc 4 pixel of Y, and 1 pixel of U, and 1 pixel of V
        CoordPack<DataType> coord;
        coord.nIdx = idx / ((cropSizeH >> 1) * (cropSizeW >> 1)) ;
        DataType newIdx = idx - coord.nIdx *  ((cropSizeH >> 1) * (cropSizeW >> 1));
        coord.hIdx = newIdx / (cropSizeW >> 1);
        coord.wIdx = newIdx - coord.hIdx * (cropSizeW >> 1);

        RgbPack<DataType> dstGrayIdx[YUV_PER_DEAL_NUM];
        ComputeDstIdx(dstGrayIdx, coord, cropSizeH, cropSizeW, outputFormat);

        DataType srcYIdx[YUV_PER_DEAL_NUM];
        ComputeSrcIdx(srcYIdx, coord, cropStartPosH, cropStartPosW, inputSizeW, inputSizeH);

        for (uint8_t i = 0; i < YUV_PER_DEAL_NUM; i++) {
            DataConversion(outputGM[dstGrayIdx[i].r], yuvGM[srcYIdx[i]], tD.dtcParam, CHANNEL_NUM_0);
            DataConversion(outputGM[dstGrayIdx[i].g], yuvGM[srcYIdx[i]], tD.dtcParam, CHANNEL_NUM_1);
            DataConversion(outputGM[dstGrayIdx[i].b], yuvGM[srcYIdx[i]], tD.dtcParam, CHANNEL_NUM_2);
        }
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippYuvGray<T, DataType>::Process(GM_ADDR x, GM_ADDR y)
{
    uint64_t batchSize = this->tilingData_.batchNum *
                        (this->tilingData_.cropParam.cropSizeH >> 1) *
                        (this->tilingData_.cropParam.cropSizeW >> 1);

    Simt::VF_CALL<Aipp_Kernel::SimtComputeYuvGray<T, DataType>>(Simt::Dim3(this->blockDimX_),
        (__gm__ uint8_t*)x, (__gm__ T*)y, this->tilingData_, this->blockIdx_, this->blockNum_, batchSize);
}

} // namespace Aipp_Kernel
#endif // AIPP_OP_KERNEL_ARCH35_YUV_H