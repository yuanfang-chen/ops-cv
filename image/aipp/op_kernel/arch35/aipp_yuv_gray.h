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
 * \file aipp_yuv_grey.h
 * \brief aipp yuv to grey
 */

#ifndef AIPP_OP_KERNEL_ARCH35_YUV_GRAY_H
#define AIPP_OP_KERNEL_ARCH35_YUV_GRAY_H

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

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeYuvGray(
    __gm__ uint8_t* yuvGM, __gm__ T* outputGM, const AippTilingData tD,
    uint32_t blockIdx, uint32_t blockNum, uint64_t batchSize)
{
    uint32_t outputSizeH = tD.outputSizeH;
    uint32_t outputSizeW = tD.outputSizeW;
    int32_t paddingSwitch = tD.paddingParam.paddingSwitch;
    int32_t leftPaddingSize = tD.paddingParam.leftPaddingSize;
    int32_t topPaddingSize = tD.paddingParam.topPaddingSize;
    float padValue = tD.paddingParam.padValue;

    for (DataType idx = Simt::GetThreadIdx() + blockIdx * Simt::GetThreadNum(); idx < batchSize;
         idx += blockNum * Simt::GetThreadNum()) {
        CoordPack<DataType> coord;
        coord.nIdx = idx / (outputSizeH * outputSizeW) ;
        DataType newIdx = idx - coord.nIdx * (outputSizeH * outputSizeW);
        coord.hIdx = newIdx / outputSizeW;
        coord.wIdx = newIdx - coord.hIdx * outputSizeW;

        RgbPack<DataType> dstGrayIdx;
        RgbComputeDstIdx(dstGrayIdx, coord, tD);

        bool isPadding = paddingSwitch == 0 ? false :
                        (coord.hIdx < topPaddingSize) ||
                        (coord.hIdx >= topPaddingSize + tD.cropParam.cropSizeH) ||
                        (coord.wIdx < leftPaddingSize) ||
                        (coord.wIdx >= leftPaddingSize + tD.cropParam.cropSizeW);

        if (isPadding) {
            DataConversion(outputGM[dstGrayIdx.r], padValue);
            DataConversion(outputGM[dstGrayIdx.g], padValue);
            DataConversion(outputGM[dstGrayIdx.b], padValue);
        } else {
            DataType srcYuvYIdx = coord.nIdx * tD.inputSizeH * tD.inputSizeW * DIGIT_3 / DIGIT_2 +
                (tD.cropParam.cropStartPosH + coord.hIdx) * tD.inputSizeW + tD.cropParam.cropStartPosW + coord.wIdx;
            uint8_t grayValue = yuvGM[srcYuvYIdx];
            outputGM[dstGrayIdx.r] = grayValue;
            outputGM[dstGrayIdx.g] = grayValue;
            outputGM[dstGrayIdx.b] = grayValue;
        }
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippYuvGray<T, DataType>::Process(GM_ADDR x, GM_ADDR y)
{
    uint64_t batchSize = static_cast<uint64_t>(this->tilingData_.batchNum) *
        this->tilingData_.outputSizeH * this->tilingData_.outputSizeW;

    Simt::VF_CALL<Aipp_Kernel::SimtComputeYuvGray<T, DataType>>(Simt::Dim3(this->blockDimX_),
        (__gm__ uint8_t*)x, (__gm__ T*)y, this->tilingData_, this->blockIdx_, this->blockNum_, batchSize);
}

} // namespace Aipp_Kernel
#endif // AIPP_OP_KERNEL_ARCH35_YUV_GRAY_H