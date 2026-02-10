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
class AippYuv : public AippBase<T, DataType> {
public:
    __aicore__ inline AippYuv(){};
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
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeYuv(DataType perChannelOutDataSize) {
    DataType perBatchDataSize = (totalNum_ + (totalNum_ >> 1));

    for (DataType idx = Simt::GetThreadIdx() + block_idx * Simt::GetThreadNum(); idx < perBatchDataSize;
        idx += blockNum_ * Simt::GetThreadNum()) {
        DataType nIdx = idx / perChannelOutDataSize;
        DataType newIdx = idx - nIdx * perChannelOutDataSize;
        DataType hIdx = newIdx / cropSizeW_;
        DataType wIdx = newIdx - cropSizeW_;

        dstRgbIdx[0].r = nIdx * perChannelOutDataSize * RGB_CHANNEL_NUM +
                   DIGIT_TWO * hIdx * outW_ + DIGIT_TWO * wIdx;
        dstRgbIdx[0].g = dstRgbIdx[0].r + perChannelOutDataSize;
        dstRgbIdx[0].b = dstRgbIdx[0].r + DIGIT_TWO * extParam.perChannelOutDataSize;
        dstRgbIdx[1].r = dstRgbIdx[0].r + 1;
        dstRgbIdx[1].g = dstRgbIdx[0].g + 1;
        dstRgbIdx[1].b = dstRgbIdx[0].b + 1;

        dstRgbIdx[DIGIT_TWO].r = nIdx * perChannelOutDataSize * RGB_CHANNEL_NUM +
                            DIGIT_TWO * (coord.hIdx + 1) * params.outW + DIGIT_TWO * coord.wIdx;
        dstRgbIdx[DIGIT_TWO].g = dstRgbIdx[DIGIT_TWO].r + perChannelOutDataSize;
        dstRgbIdx[DIGIT_TWO].b = dstRgbIdx[DIGIT_TWO].r + DIGIT_TWO * perChannelOutDataSize;
        dstRgbIdx[DIGIT_THREE].r = dstRgbIdx[DIGIT_TWO].r + 1;
        dstRgbIdx[DIGIT_THREE].g = dstRgbIdx[DIGIT_TWO].g + 1;
        dstRgbIdx[DIGIT_THREE].b = dstRgbIdx[DIGIT_TWO].b + 1;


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
__aicore__ inline void AippRgbYuv<T, DataType>::Process(GM_ADDR tiling) {

    DataType perChannelOutDataSize = this->cropSizeH_ * this->cropSizeW_;
    Simt::VF_CALL<SimtComputeYuv<T, DataType>>(Simt::Dim3(blockDimX_), perChannelOutDataSize);
}
}  // namespace Aipp
#endif  // AIPP_OP_KERNEL_ARCH35_YUV_H