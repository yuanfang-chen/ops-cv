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
    auto gTmp = static_cast<int16_t>(roundf(static_cast<float>(
        cscParam.cscMatrix00 * static_cast<int16_t>(r) * DIGIT_2 +
        cscParam.cscMatrix01 * static_cast<int16_t>(g) * DIGIT_2 +
        cscParam.cscMatrix02 * static_cast<int16_t>(b) * DIGIT_2 + 1) / CSC_MATRIX_SCALE));
    return CLIP3(gTmp, 0, MAX_UINT8);
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb2Gray(
    __gm__ uint8_t* rgbGM, __gm__ T* grayGM, const AippTilingData tD,
    uint32_t blockIdx, uint32_t blockNum, uint64_t batchSize)
{
    CropParam cropParam;
    cropParam.cropStartPosH = tD.cropParam.cropStartPosH;
    cropParam.cropStartPosW = tD.cropParam.cropStartPosW;
    cropParam.cropSizeH = tD.cropParam.cropSizeH;
    cropParam.cropSizeW = tD.cropParam.cropSizeW;
    uint32_t inputSizeH = tD.inputSizeH;
    uint32_t inputSizeW = tD.inputSizeW;
    uint8_t outputFormat = tD.outputFormat;

    for (DataType idx = Simt::GetThreadIdx() + blockIdx * Simt::GetThreadNum(); idx < batchSize;
         idx += blockNum * Simt::GetThreadNum()) {
        CoordPack<DataType> coord;
        coord.nIdx = idx / (cropParam.cropSizeH * cropParam.cropSizeW);
        DataType newIdx = idx - coord.nIdx * cropParam.cropSizeH * cropParam.cropSizeW;
        coord.hIdx = newIdx / cropParam.cropSizeW;
        coord.wIdx = newIdx - coord.hIdx * cropParam.cropSizeW;

        RgbPack<DataType> dstGrayIdx;
        RgbComputeDstIdx(dstGrayIdx, coord, cropParam, outputFormat);

        RgbPack<DataType> srcRgbIdx;
        RgbComputeSrcIdx(srcRgbIdx, coord, inputSizeH, inputSizeW, cropParam);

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