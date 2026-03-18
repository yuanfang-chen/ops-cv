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
 * \file aipp_gray.h
 * \brief aipp gray
 */

#ifndef AIPP_OP_KERNEL_ARCH35_GRAY_H
#define AIPP_OP_KERNEL_ARCH35_GRAY_H

#include "aipp_base.h"
#include "simt_api/math_functions.h"

namespace Aipp_Kernel {
using namespace AscendC;

template <typename T, typename DataType>
class AippRgbGray : public AippBase<T, DataType> {
public:
    __aicore__ inline AippRgbGray() {};
    __aicore__ inline void Init(const AippTilingData& tilingData);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y);

private:
    uint16_t blockDimX_ = MAX_TGHREAD_NUM;
};

template <typename T, typename DataType>
__aicore__ inline void AippRgbGray<T, DataType>::Init(const AippTilingData& tilingData)
{
    this->BaseInit(tilingData);
}

__aicore__ __attribute__((always_inline)) inline uint8_t Rgb2Gray(uint8_t r, uint8_t g, uint8_t b,
    const CscParam& cscParam)
{
    return static_cast<uint8_t>(roundf(static_cast<float>(cscParam.cscMatrix00 * static_cast<int16_t>(r) +
        cscParam.cscMatrix01 * static_cast<int16_t>(g) + cscParam.cscMatrix02 * static_cast<int16_t>(b)) >> 8));
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb2Gray(
    __gm__ uint8_t* rgbGM, __gm__ T* grayGM, const AippTilingData tD,
    uint32_t blockIdx, uint32_t blockNum, uint64_t batchSize)
{
    uint32_t inputSizeH = tD.inputSizeH;
    uint32_t inputSizeW = tD.inputSizeW;
    uint32_t cropStartPosH = tD.cropParam.cropStartPosH;
    uint32_t cropStartPosW = tD.cropParam.cropStartPosW;
    uint8_t outputFormat = tD.outputFormat;
    uint32_t cropSizeH = tD.cropParam.cropSizeH;
    uint32_t cropSizeW = tD.cropParam.cropSizeW;
    for (DataType idx = Simt::GetThreadIdx() + blockIdx * Simt::GetThreadNum(); idx < batchSize;
         idx += blockNum * Simt::GetThreadNum()) {
        DataType nIdx = idx / (cropSizeH * cropSizeW);
        DataType newIdx = idx - nIdx * cropSizeH * cropSizeW;
        DataType hIdx = newIdx / cropSizeW;
        DataType wIdx = newIdx - hIdx * cropSizeW;

        RgbPack<DataType> dstGrayIdx;
        if (outputFormat == NCHW_FORMAT_INDEX) {
            dstGrayIdx.r = nIdx * RGB_CHANNEL_NUM * cropSizeH * cropSizeW +
                           hIdx * cropSizeW +
                           wIdx;
            dstGrayIdx.g = dstGrayIdx.r + cropSizeH * cropSizeW;
            dstGrayIdx.b = dstGrayIdx.g + cropSizeH * cropSizeW;
        } else {
            dstGrayIdx.r = nIdx * cropSizeH * cropSizeW * RGB_CHANNEL_NUM +
                           hIdx * cropSizeW * RGB_CHANNEL_NUM +
                           wIdx * RGB_CHANNEL_NUM;
            dstGrayIdx.g = dstGrayIdx.r + 1;
            dstGrayIdx.b = dstGrayIdx.g + 1;
        }

        RgbPack<DataType> srcRgbIdx;
        srcRgbIdx.r = nIdx * inputSizeH * inputSizeW * RGB_CHANNEL_NUM +
                      (hIdx + cropStartPosH) * inputSizeW * RGB_CHANNEL_NUM +
                      (wIdx + cropStartPosW) * RGB_CHANNEL_NUM;
        srcRgbIdx.g = srcRgbIdx.r + 1;
        srcRgbIdx.b = srcRgbIdx.g + 1;

        uint8_t grayValue = Rgb2Gray(rgbGM[srcRgbIdx.r], rgbGM[srcRgbIdx.g], rgbGM[srcRgbIdx.b], tD.cscParam);
        DataConversion(grayGM[dstGrayIdx.r], grayValue, tD.dtcParam, CHANNEL_NUM_0);
        DataConversion(grayGM[dstGrayIdx.g], grayValue, tD.dtcParam, CHANNEL_NUM_1);
        DataConversion(grayGM[dstGrayIdx.b], grayValue, tD.dtcParam, CHANNEL_NUM_2);
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippRgbGray<T, DataType>::Process(GM_ADDR x, GM_ADDR y)
{
    Simt::VF_CALL<Aipp_Kernel::SimtComputeRgb2Gray<T, DataType>>(Simt::Dim3(this->blockDimX_),
        (__gm__ uint8_t*)x, (__gm__ T*)y, this->tilingData_, this->blockIdx_, this->blockNum_, this->totalNum_);
}
} // namespace Aipp_Kernel
#endif // AIPP_OP_KERNEL_ARCH35_RGB_YUV_H