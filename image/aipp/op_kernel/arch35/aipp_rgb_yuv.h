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
    __aicore__ inline void Init(const AippTilingData& tilingData);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y);

private:
    uint16_t blockDimX_ = MAX_TGHREAD_NUM;
};

template <typename T, typename DataType>
__aicore__ inline void AippRgbYuv<T, DataType>::Init(const AippTilingData& tilingData)
{
    this->BaseInit(tilingData);
}

__aicore__ __attribute__((always_inline)) inline void Rgb2Yuv(
    YuvPack<uint8_t>& dstYuv, uint8_t r, uint8_t g, uint8_t b, const CscParam& cscParam)
{
    auto yTmp = roundf(static_cast<float>(cscParam.cscMatrix00 * r + cscParam.cscMatrix01 * g +
        cscParam.cscMatrix02 * b) / CSC_MATRIX_SCALE);
    auto uTmp = roundf(static_cast<float>(cscParam.cscMatrix10 * r + cscParam.cscMatrix11 * g +
        cscParam.cscMatrix12 * b) / CSC_MATRIX_SCALE);
    auto vTmp = roundf(static_cast<float>(cscParam.cscMatrix20 * r + cscParam.cscMatrix21 * g +
        cscParam.cscMatrix22 * b) / CSC_MATRIX_SCALE);

    dstYuv.y = static_cast<uint8_t>(yTmp) + static_cast<uint8_t>(cscParam.outBias0);
    dstYuv.u = static_cast<uint8_t>(uTmp) + static_cast<uint8_t>(cscParam.outBias1);
    dstYuv.v = static_cast<uint8_t>(vTmp) + static_cast<uint8_t>(cscParam.outBias2);
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb2Yuv(
    __gm__ uint8_t* inputGM, __gm__ T* outputGM,
    const AippTilingData tD, uint32_t blockIdx, uint32_t blockNum,
    uint64_t batchSize, uint64_t perChannelInDataSize, uint64_t perChannelOutDataSize)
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
        DataType nIdx = idx / (cropSizeH * cropSizeW);
        DataType newIdx = idx - nIdx * cropSizeH * cropSizeW;
        DataType hIdx = newIdx / cropSizeW;
        DataType wIdx = newIdx - hIdx * cropSizeW;

        YuvPack<DataType> dstYuvIdx;
        if (outputFormat == NCHW_FORMAT_INDEX) {
            dstYuvIdx.y = nIdx * cropSizeH * cropSizeW * YUV_CHANNEL_NUM + hIdx * cropSizeW  + wIdx;
            dstYuvIdx.u = dstYuvIdx.y + cropSizeH * cropSizeW;
            dstYuvIdx.v = dstYuvIdx.u + cropSizeH * cropSizeW;
        } else {
            dstYuvIdx.y = nIdx * cropSizeH * cropSizeW * YUV_CHANNEL_NUM + hIdx * cropSizeW * YUV_CHANNEL_NUM + wIdx * YUV_CHANNEL_NUM;
            dstYuvIdx.u = dstYuvIdx.y + 1;
            dstYuvIdx.v = dstYuvIdx.u + 1;
        }

        RgbPack<DataType> srcRgbIdx;
        srcRgbIdx.r = nIdx * inputSizeH * inputSizeW * RGB_CHANNEL_NUM + (cropStartPosH + hIdx) * inputSizeW * RGB_CHANNEL_NUM +
                      (cropStartPosW + wIdx) * RGB_CHANNEL_NUM;
        srcRgbIdx.g = srcRgbIdx.r + 1;
        srcRgbIdx.b = srcRgbIdx.g + 1;

        YuvPack<uint8_t> dstYuv;
        Rgb2Yuv(dstYuv, inputGM[srcRgbIdx.r], inputGM[srcRgbIdx.g], inputGM[srcRgbIdx.b], tD.cscParam);
        DataConversion(outputGM[dstYuvIdx.y], dstYuv.y, tD.dtcParam, CHANNEL_NUM_0);
        DataConversion(outputGM[dstYuvIdx.u], dstYuv.u, tD.dtcParam, CHANNEL_NUM_1);
        DataConversion(outputGM[dstYuvIdx.v], dstYuv.v, tD.dtcParam, CHANNEL_NUM_2);
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippRgbYuv<T, DataType>::Process(GM_ADDR x, GM_ADDR y)
{
    uint64_t perChannelInDataSize = this->tilingData_.inputSizeH * this->tilingData_.inputSizeW;
    auto imageOutputSize = this->tilingData_.cropParam.cropSizeH * this->tilingData_.cropParam.cropSizeW;
    uint64_t perChannelOutDataSize = (this->tilingData_.outputFormat == NCHW_FORMAT_INDEX) ? imageOutputSize : 1;

    Simt::VF_CALL<Aipp_Kernel::SimtComputeRgb2Yuv<T, DataType>>(
        Simt::Dim3(this->blockDimX_), (__gm__ uint8_t*)x, (__gm__ T*)y, this->tilingData_, this->blockIdx_, this->blockNum_, this->totalNum_,
        perChannelInDataSize, perChannelOutDataSize);
}
} // namespace Aipp_Kernel
#endif // AIPP_OP_KERNEL_ARCH35_RGB_YUV_H