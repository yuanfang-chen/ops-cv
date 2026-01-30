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

#ifndef AIPP_RGB_YUV_H
#define AIPP_RGB_YUV_H

#include "aipp_base.h"

namespace Aipp_Kernel {
using namespace AscendC;

template <typename T, typename DataType>
class AippRgbYuv : public AippBase<T, DataType> {
public:
    __aicore__ inline AippRgbYuv(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const AippTilingData& tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    uint16_t blockDimX_ = MAX_TGHREAD_NUM;
    uint32_t mBlockIdx_;
};

template <typename T, typename DataType>
__aicore__ inline void AippRgbYuv<T, DataType>::Init(GM_ADDR x, GM_ADDR y, const AippTilingData& tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    this->BaseInit(x, y, tilingData);
}

__aicore__ __attribute__((always_inline)) inline void Rgb2Yuv(uint8_t& y, uint8_t& u, uint8_t& v, uint8_t r, uint8_t g, uint8_t b,
                                                        const AippTilingData& tD)
{
    int16_t rSinged = static_cast<int16_t>(r);
    int16_t gSinged = static_cast<int16_t>(g);
    int16_t bSinged = static_cast<int16_t>(b);

    y = static_cast<uint8_t>(
        ((tD.cscMatrix00 * rSinged + tD.cscMatrix01 * gSinged + tD.cscMatrix02 * bSinged) >>
        8) +
        tD.outBias0);
    u = static_cast<uint8_t>(
        ((tD.cscMatrix10 * rSinged + tD.cscMatrix11 * gSinged + tD.cscMatrix12 * bSinged) >>
        8) +
        tD.outBias1);
    v = static_cast<uint8_t>(
        ((tD.cscMatrix20 * rSinged + tD.cscMatrix21 * gSinged + tD.cscMatrix22 * bSinged) >>
        8) +
        tD.outBias2);
}

template <typename T, typename DataType>
__aicore__ __attribute__((always_inline)) inline void SetDst(__gm__ T* outputGM, uint8_t y, uint8_t u, uint8_t v,
                                                        DataType yIdx, DataType uIdx, DataType vIdx, const AippTilingData& tD) {
    if constexpr (sizeof(T) == DIGIT_TWO) {
        half dstYFp = 0;
        half dstUFp = 0;
        half dstVFp = 0;
        dstYFp = (static_cast<half>(y - tD.dtcPixelMeanChn0) - static_cast<half>(tD.dtcPixelMinChn0)) * static_cast<half>(tD.dtcPixelVarReciChn0);
        dstUFp = (static_cast<half>(u - tD.dtcPixelMeanChn1) - static_cast<half>(tD.dtcPixelMinChn1)) * static_cast<half>(tD.dtcPixelVarReciChn1);
        dstVFp = (static_cast<half>(v - tD.dtcPixelMeanChn2) - static_cast<half>(tD.dtcPixelMinChn2)) * static_cast<half>(tD.dtcPixelVarReciChn2);
        outputGM[yIdx] = dstYFp;
        outputGM[uIdx] = dstUFp;
        outputGM[vIdx] = dstVFp;
    } else {
        outputGM[yIdx] = y;
        outputGM[uIdx] = u;
        outputGM[vIdx] = v;
    }
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb2YuvNHWC(__gm__ uint8_t* inputGM, __gm__ T* outputGM, GM_ADDR tiling,
                                                                            uint32_t mBlockIdx_,uint32_t blockNum, DataType batchSize, DataType perChannelOutDataSize) {
    GET_TILING_DATA_PTR_WITH_STRUCT(AippTilingData, tD, tiling);
    for (DataType idx = Simt::GetThreadIdx() + block_idx * Simt::GetThreadNum(); idx < batchSize;
      idx += block_num * Simt::GetThreadNum()) {
        DataType nIdx = idx / perChannelOutDataSize;
        DataType newIdx = idx - nIdx * perChannelOutDataSize;
        DataType hIdx = newIdx / tD->cropSizeW;
        DataType wIdx = newIdx - hIdx * tD->cropSizeW;

        DataType dstYIdx = 0;
        DataType dstUIdx = 0;
        DataType dstVIdx = 0;
        dstYIdx = nIdx * (perChannelOutDataSize * YUV_CHANNEL_NUM) + hIdx * tD->cropSizeW *YUV_CHANNEL_NUM  + wIdx * YUV_CHANNEL_NUM;
        dstUIdx = dstYIdx + 1;
        dstVIdx = dstYIdx + 2;

        DataType srcHIdx = hIdx;
        DataType srcWIdx = wIdx;
        DataType rgbBaseIdx = nIdx * tD->inputSizeH * tD->inputSizeW * RGB_CHANNEL_NUM + srcHIdx * tD->inputSizeW * RGB_CHANNEL_NUM + srcWIdx * RGB_CHANNEL_NUM;
        DataType r = 0;
        DataType g = 0;
        DataType b = 0;
        // RgbPack<DataType> srcRgbIdx;
        g = rgbBaseIdx + 1;

        r = rgbBaseIdx;
        b = rgbBaseIdx + 2;

        uint8_t srcR = inputGM[r];
        uint8_t srcG = inputGM[g];
        uint8_t srcB = inputGM[b];

        uint8_t dstY = 0;
        uint8_t dstU = 0;
        uint8_t dstV = 0;
        Rgb2Yuv(dstY, dstU, dstV, srcR, srcG, srcB, *tD);
        SetDst(outputGM, dstY, dstU, dstV, dstYIdx, dstUIdx, dstVIdx, *tD);
    }
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb2YuvNCHW(__gm__ uint8_t* inputGM, __gm__ T* outputGM, GM_ADDR tiling,
                                                                            uint32_t mBlockIdx_,uint32_t blockNum,DataType batchSize, DataType perChannelOutDataSize) {
    GET_TILING_DATA_PTR_WITH_STRUCT(AippTilingData, tD, tiling);
    for (DataType idx = Simt::GetThreadIdx() + block_idx * Simt::GetThreadNum(); idx < batchSize;
      idx += block_num * Simt::GetThreadNum()) {
        DataType nIdx = idx / perChannelOutDataSize;
        DataType newIdx = idx - nIdx * perChannelOutDataSize;
        DataType hIdx = newIdx / tD->cropSizeW;
        DataType wIdx = newIdx - hIdx * tD->cropSizeW;

        DataType dstYIdx = 0;
        DataType dstUIdx = 0;
        DataType dstVIdx = 0;
        dstYIdx = nIdx * (perChannelOutDataSize * YUV_CHANNEL_NUM) + hIdx * tD->cropSizeW + wIdx;
        dstUIdx = dstYIdx + perChannelOutDataSize;
        dstVIdx = dstYIdx + DIGIT_TWO * perChannelOutDataSize;

        DataType srcHIdx = hIdx;
        DataType srcWIdx = wIdx;
        DataType rgbBaseIdx = nIdx * tD->inputSizeH * tD->inputSizeW * RGB_CHANNEL_NUM + srcHIdx * tD->inputSizeW + srcWIdx;
        DataType r = 0;
        DataType g = 0;
        DataType b = 0;
        // RgbPack<DataType> srcRgbIdx;
        g = rgbBaseIdx + tD->inputSizeW * tD->inputSizeH;

        r = rgbBaseIdx;
        b = rgbBaseIdx + DIGIT_TWO * tD->inputSizeW * tD->inputSizeH;

        uint8_t srcR = inputGM[r];
        uint8_t srcG = inputGM[g];
        uint8_t srcB = inputGM[b];

        uint8_t dstY = 0;
        uint8_t dstU = 0;
        uint8_t dstV = 0;
        Rgb2Yuv(dstY, dstU, dstV, srcR, srcG, srcB, *tD);
        SetDst(outputGM, dstY, dstU, dstV, dstYIdx, dstUIdx, dstVIdx, *tD);
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippRgbYuv<T, DataType>::Process(GM_ADDR tiling) {
    // DataType perBatchInDataSize = this->inputSizeH_ * this->inputSizeW_ * RGB_CHANNEL_NUM;
    DataType perChannelOutDataSize =  this->cropSizeH_ * this->cropSizeW_;
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if(this->inputFormat_ == NHWC_FORMAT_INDEX) {
        Simt::VF_CALL<SimtComputeRgb2YuvNHWC<T, DataType>>(Simt::Dim3(blockDimX_),(__gm__ uint8_t*)(this->xGm_.GetPhyAddr()),
            (__gm__ T*)(this->yGm_.GetPhyAddr()), tiling, mBlockIdx_,blockNum,this->totalNum_, perChannelOutDataSize);
    } else {
        Simt::VF_CALL<SimtComputeRgb2YuvNCHW<T, DataType>>(Simt::Dim3(blockDimX_),(__gm__ uint8_t*)(this->xGm_.GetPhyAddr()),
            (__gm__ T*)(this->yGm_.GetPhyAddr()), tiling, mBlockIdx_,blockNum,this->totalNum_, perChannelOutDataSize);
    }
}
}  // namespace Aipp
#endif  // AIPP_RGB_YUV_H
