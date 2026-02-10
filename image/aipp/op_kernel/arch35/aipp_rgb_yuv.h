/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file aipp_rgb_yuv.h
 * \brief aipp rgb to yuv kernel
 */

#ifndef AIPP_OP_KERNEL_ARCH35_RGB_YUV_H
#define AIPP_OP_KERNEL_ARCH35_RGB_YUV_H

#include "aipp_base.h"
#include "simt_api/math_functions.h"

namespace Aipp_Kernel {
using namespace AscendC;

template <typename T, typename DataType>
class AippRgbYuv : public AippBase<T, DataType> {
public:
    __aicore__ inline AippRgbYuv(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    uint16_t blockDimX_ = MAX_TGHREAD_NUM;
    uint32_t blockIdx_ = 0;
};

template <typename T, typename DataType>
__aicore__ inline void AippRgbYuv<T, DataType>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    BaseInit(x, y, tiling);
    blockIdx_ = GetBlockIdx();
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb2Yuv(DataType perChannelOutDataSize) {

    for (DataType idx = Simt::GetThreadIdx() + block_idx * Simt::GetThreadNum(); idx < totalNum_;
        idx += blockNum_ * Simt::GetThreadNum()) {
        DataType nIdx = idx / perChannelOutDataSize;
        DataType newIdx = idx - nIdx * perChannelOutDataSize;
        DataType hIdx = newIdx / cropSizeW_;
        DataType wIdx = newIdx - cropSizeW_;

        DataType dstYIdx = nIdx * (perChannelOutDataSize * YUV_CHANNEL_NUM) + hIdx * cropSizeW_ + wIdx;
        DataType dstUIdx = dstYIdx + perChannelOutDataSize;
        DataType dstVIdx = dstYIdx + DIGIT_TWO * perChannelOutDataSize;

        DataType srcHIdx = hIdx;
        DataType srcWIdx = wIdx;
        DataType rgbBaseIdx = nIdx * cropSizeH_ * cropSizeW_ * RGB_CHANNEL_NUM +
                                srcHIdx * cropSizeW_ + srcWIdx;
        DataType rIdx = rgbBaseIdx;
        DataType gIdx = rgbBaseIdx + cropSizeW_ * cropSizeH_;
        DataType bIdx = rgbBaseIdx + DIGIT_TWO * cropSizeW_ * cropSizeH_;

        int16_t rSinged = static_cast<int16_t>(inputGM[rIdx]);
        int16_t gSinged = static_cast<int16_t>(inputGM[gIdx]);
        int16_t bSinged = static_cast<int16_t>(inputGM[bIdx]);

        uint8_t dstY = static_cast<uint8_t>(roundf(static_cast<float>(tD->cscMatrix00 * rSinged +
            tD->cscMatrix01 * gSinged +tD->cscMatrix02 * bSinged) / 256)) + tD->outBias0;
        uint8_t dstU = static_cast<uint8_t>(roundf(static_cast<float>(tD->cscMatrix10 * rSinged +
            tD->cscMatrix11 * gSinged +tD->cscMatrix12 * bSinged) / 256)) + tD->outBias1;
        uint8_t dstV = static_cast<uint8_t>(roundf(static_cast<float>(tD->cscMatrix20 * rSinged +
            tD->cscMatrix21 * gSinged +tD->cscMatrix22 * bSinged) / 256)) + tD->outBias2;

        if constexpr (sizeof(T) == DIGIT_TWO) {
            outputGM[dstYIdx] = (static_cast<T>(dstY - tD->dtcPixelMeanChn0) - static_cast<T>(tD->dtcPixelMinChn0)) *
                static_cast<T>(tD->dtcPixelVarReciChn0);
            outputGM[dstUIdx] = (static_cast<T>(dstU - tD->dtcPixelMeanChn1) - static_cast<T>(tD->dtcPixelMinChn1)) *
                static_cast<T>(tD->dtcPixelVarReciChn1);
            outputGM[dstVIdx] = (static_cast<T>(dstV - tD->dtcPixelMeanChn2) - static_cast<T>(tD->dtcPixelMinChn2)) *
                static_cast<T>(tD->dtcPixelVarReciChn2);
        } else {
            outputGM[dstYIdx] = dstY;
            outputGM[dstUIdx] = dstU;
            outputGM[dstVIdx] = dstV;
        }
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippRgbYuv<T, DataType>::Process() {

    DataType perChannelOutDataSize = this->cropSizeH_ * this->cropSizeW_;
    Simt::VF_CALL<SimtComputeRgb2Yuv<T, DataType>>(Simt::Dim3(blockDimX_), perChannelOutDataSize);
}
}  // namespace Aipp
#endif  // AIPP_OP_KERNEL_ARCH35_RGB_YUV_H