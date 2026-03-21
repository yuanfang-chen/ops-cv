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
 * \file aipp_rgb.h
 * \brief aipp rgb
 */

#ifndef AIPP_OP_KERNEL_ARCH35_RGB_H
#define AIPP_OP_KERNEL_ARCH35_RGB_H

#include "aipp_base.h"

#define XRGB8888_U8_FORMAT (3)

namespace Aipp_Kernel {
using namespace AscendC;

template <typename T, typename DataType>
class AippRgb : public AippBase<T, DataType> {
public:
    __aicore__ inline AippRgb(){};
    __aicore__ inline void Init(const AippTilingData& tilingData);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y);

private:
    uint16_t blockDimX_ = MAX_TGHREAD_NUM;
};

template <typename T, typename DataType>
__aicore__ inline void AippRgb<T, DataType>::Init(const AippTilingData& tilingData)
{
    this->BaseInit(tilingData);
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb(
    __gm__ uint8_t* rgbGM, __gm__ T* outputGM, const AippTilingData tD,
    uint32_t blockIdx, uint32_t blockNum, uint64_t batchSize)
{
    uint8_t outputFormat = tD.outputFormat;
    uint32_t channelNum = tD.channelNum;
    uint32_t inputSizeH = tD.inputSizeH;
    uint32_t inputSizeW = tD.inputSizeW;
    uint32_t cropSizeH = tD.cropParam.cropSizeH;
    uint32_t cropSizeW = tD.cropParam.cropSizeW;
    uint32_t cropStartPosH = tD.cropParam.cropStartPosH;
    uint32_t cropStartPosW = tD.cropParam.cropStartPosW;

    DataType xrgbChannelOffset = 
        (tD.imageFormat == XRGB8888_U8_FORMAT && tD.cscParam.axSwapSwitch) ? 1 : 0;

    for (DataType idx = Simt::GetThreadIdx() + blockIdx * Simt::GetThreadNum(); idx < batchSize;
         idx += blockNum * Simt::GetThreadNum()) {

        DataType nIdx = idx / (cropSizeH * cropSizeW);
        DataType newIdx = idx - nIdx * cropSizeH * cropSizeW;
        DataType hIdx = newIdx / cropSizeW;
        DataType wIdx = newIdx - hIdx * cropSizeW;

        RgbPack<DataType> dstRgbIdx;
        if (outputFormat == NCHW_FORMAT_INDEX) {
            dstRgbIdx.r = nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) +
                          hIdx * cropSizeW + wIdx;
            dstRgbIdx.g = dstRgbIdx.r + cropSizeH * cropSizeW;
            dstRgbIdx.b = dstRgbIdx.g + cropSizeH * cropSizeW;
        } else {
            dstRgbIdx.r = nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) +
                          hIdx * (cropSizeW * RGB_CHANNEL_NUM) + wIdx * RGB_CHANNEL_NUM;
            dstRgbIdx.g = dstRgbIdx.r + 1;
            dstRgbIdx.b = dstRgbIdx.g + 1;
        }

        RgbPack<DataType> srcRgbIdx;
        srcRgbIdx.r = nIdx * (inputSizeH * inputSizeW * channelNum) +
                      (cropStartPosH + hIdx) * inputSizeW * channelNum +
                      (cropStartPosW + wIdx) * channelNum + xrgbChannelOffset;
        srcRgbIdx.g = srcRgbIdx.r + 1;
        srcRgbIdx.b = srcRgbIdx.g + 1;

        if (tD.cscParam.rbuvSwapSwitch) {
            DataConversion(outputGM[dstRgbIdx.b], rgbGM[srcRgbIdx.r], tD.dtcParam, CHANNEL_NUM_2);
            DataConversion(outputGM[dstRgbIdx.g], rgbGM[srcRgbIdx.g], tD.dtcParam, CHANNEL_NUM_1);
            DataConversion(outputGM[dstRgbIdx.r], rgbGM[srcRgbIdx.b], tD.dtcParam, CHANNEL_NUM_0);
        } else {
            DataConversion(outputGM[dstRgbIdx.r], rgbGM[srcRgbIdx.r], tD.dtcParam, CHANNEL_NUM_0);
            DataConversion(outputGM[dstRgbIdx.g], rgbGM[srcRgbIdx.g], tD.dtcParam, CHANNEL_NUM_1);
            DataConversion(outputGM[dstRgbIdx.b], rgbGM[srcRgbIdx.b], tD.dtcParam, CHANNEL_NUM_2);
        }
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippRgb<T, DataType>::Process(GM_ADDR x, GM_ADDR y)
{
    Simt::VF_CALL<Aipp_Kernel::SimtComputeRgb<T, DataType>>(Simt::Dim3(this->blockDimX_), 
        (__gm__ uint8_t*)x, (__gm__ T*)y, this->tilingData_, this->blockIdx_, this->blockNum_, this->totalNum_);
}

}  // namespace Aipp_Kernel
#endif  // AIPP_OP_KERNEL_ARCH35_RGB_H
