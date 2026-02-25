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
    __aicore__ inline void Init(const AippTilingData& tilingData);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y);

private:
    uint16_t blockDimX_ = MAX_TGHREAD_NUM;
};

template <typename T, typename DataType>
__aicore__ inline void AippYuv<T, DataType>::Init(const AippTilingData& tilingData)
{
    this->BaseInit(tilingData);
}

template <typename DataType>
__aicore__ __attribute__((always_inline)) inline void ComputeDstIdx(
    RgbPack<DataType>* dstRgbIdx, const CoordPack<DataType>& coord, uint32_t cropSizeH, 
    uint64_t cropSizeW, uint8_t outputFormat)
{
    if (outputFormat == NCHW_FORMAT_INDEX) {
        dstRgbIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) + 
                                DIGIT_TWO * coord.hIdx * cropSizeW  + DIGIT_TWO * coord.wIdx;
        dstRgbIdx[YUV_DEAL_NUM_0].g = dstRgbIdx[YUV_DEAL_NUM_0].r + cropSizeH * cropSizeW;
        dstRgbIdx[YUV_DEAL_NUM_0].b = dstRgbIdx[YUV_DEAL_NUM_0].g + cropSizeH * cropSizeW;

        dstRgbIdx[YUV_DEAL_NUM_1].r = dstRgbIdx[YUV_DEAL_NUM_0].r + 1;
        dstRgbIdx[YUV_DEAL_NUM_1].g = dstRgbIdx[YUV_DEAL_NUM_0].g + 1;
        dstRgbIdx[YUV_DEAL_NUM_1].b = dstRgbIdx[YUV_DEAL_NUM_0].b + 1;

        dstRgbIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) +
                                    (DIGIT_TWO * coord.hIdx + 1) * cropSizeW + DIGIT_TWO * coord.wIdx;
        dstRgbIdx[YUV_DEAL_NUM_2].g = dstRgbIdx[YUV_DEAL_NUM_2].r + cropSizeH * cropSizeW;
        dstRgbIdx[YUV_DEAL_NUM_2].b = dstRgbIdx[YUV_DEAL_NUM_2].g + cropSizeH * cropSizeW;

        dstRgbIdx[YUV_DEAL_NUM_3].r = dstRgbIdx[YUV_DEAL_NUM_2].r + 1;
        dstRgbIdx[YUV_DEAL_NUM_3].g = dstRgbIdx[YUV_DEAL_NUM_2].g + 1;
        dstRgbIdx[YUV_DEAL_NUM_3].b = dstRgbIdx[YUV_DEAL_NUM_2].b + 1;
    } else {
        dstRgbIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) + 
                                DIGIT_TWO * coord.hIdx * cropSizeW * RGB_CHANNEL_NUM +
                                DIGIT_TWO * coord.wIdx * RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_0].g = dstRgbIdx[YUV_DEAL_NUM_0].r + 1;
        dstRgbIdx[YUV_DEAL_NUM_0].b = dstRgbIdx[YUV_DEAL_NUM_0].g + 1;

        dstRgbIdx[YUV_DEAL_NUM_1].r = dstRgbIdx[YUV_DEAL_NUM_0].r + RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_1].g = dstRgbIdx[YUV_DEAL_NUM_0].g + RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_1].b = dstRgbIdx[YUV_DEAL_NUM_0].b + RGB_CHANNEL_NUM;

        dstRgbIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (cropSizeH * cropSizeW * RGB_CHANNEL_NUM) +
                                    (DIGIT_TWO * coord.hIdx + 1) * cropSizeW * RGB_CHANNEL_NUM +
                                    DIGIT_TWO * coord.wIdx * RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_2].g = dstRgbIdx[YUV_DEAL_NUM_2].r + 1;
        dstRgbIdx[YUV_DEAL_NUM_2].b = dstRgbIdx[YUV_DEAL_NUM_2].g + 1;

        dstRgbIdx[YUV_DEAL_NUM_3].r = dstRgbIdx[YUV_DEAL_NUM_2].r + RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_3].g = dstRgbIdx[YUV_DEAL_NUM_2].g + RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_3].b = dstRgbIdx[YUV_DEAL_NUM_2].b + RGB_CHANNEL_NUM;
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

template <typename T>
__aicore__ __attribute__((always_inline)) inline void Yuv2Rgb(
    RgbPack<T>& dstRgb, uint8_t y, uint8_t u, uint8_t v, const CscParam& cscParam)
{
    auto rTmp = static_cast<int16_t>(y) - cscParam.inBias0;
    auto gTmp = static_cast<int16_t>(u) - cscParam.inBias1;
    auto bTmp = static_cast<int16_t>(v) - cscParam.inBias2;

    dstRgb.r = static_cast<T>(roundf(static_cast<float>(cscParam.cscMatrix00 * rTmp +
            cscParam.cscMatrix01 * gTmp + cscParam.cscMatrix02 * bTmp) / CSC_MATRIX_SCALE));
    dstRgb.g = static_cast<T>(roundf(static_cast<float>(cscParam.cscMatrix10 * rTmp +
            cscParam.cscMatrix11 * gTmp + cscParam.cscMatrix12 * bTmp) / CSC_MATRIX_SCALE));
    dstRgb.b = static_cast<T>(roundf(static_cast<float>(cscParam.cscMatrix20 * rTmp +
            cscParam.cscMatrix21 * gTmp + cscParam.cscMatrix22 * bTmp) / CSC_MATRIX_SCALE));
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeYuv(
    __gm__ uint8_t* inputGM, __gm__ T* outputGM, const AippTilingData tD,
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
        CoordPack<DataType> coord;
        coord.nIdx = idx / ((cropSizeH >> 1) * (cropSizeW >> 1)) ;
        DataType newIdx = idx - coord.nIdx *  ((cropSizeH >> 1) * (cropSizeW >> 1));
        coord.hIdx = newIdx / (cropSizeW >> 1);
        coord.wIdx = newIdx - coord.hIdx * (cropSizeW >> 1);

        RgbPack<DataType> dstRgbIdx[YUV_PER_DEAL_NUM];
        ComputeDstIdx(dstRgbIdx, coord, cropSizeH, cropSizeW, outputFormat);

        DataType srcYIdx[YUV_PER_DEAL_NUM];
        ComputeSrcIdx(srcYIdx, coord, cropStartPosH, cropStartPosW, inputSizeW, inputSizeH);
        DataType srcUIdx = coord.nIdx * inputSizeH * inputSizeW * 3 / 2 + inputSizeH * inputSizeW +
                           ((cropStartPosH + DIGIT_TWO * coord.hIdx) >> 1) * inputSizeW +
                           (cropStartPosW + DIGIT_TWO * coord.wIdx);
        DataType srcVIdx = srcUIdx + 1;

        for (uint8_t i = 0; i < YUV_PER_DEAL_NUM; i++) {
            DataType srcYIdxIndex = srcYIdx[i];
            RgbPack<DataType> dstRgbIdxIndex = dstRgbIdx[i];

            RgbPack<uint8_t> dstRgb;
            Yuv2Rgb(dstRgb, inputGM[srcYIdxIndex], inputGM[srcUIdx], inputGM[srcVIdx], tD.cscParam);

            DataConversion(outputGM[dstRgbIdxIndex.r], dstRgb.r, tD.dtcParam, CHANNEL_NUM_0);
            DataConversion(outputGM[dstRgbIdxIndex.g], dstRgb.g, tD.dtcParam, CHANNEL_NUM_1);
            DataConversion(outputGM[dstRgbIdxIndex.b], dstRgb.b, tD.dtcParam, CHANNEL_NUM_2);
        }
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippYuv<T, DataType>::Process(GM_ADDR x, GM_ADDR y)
{
    uint64_t batchSize = this->tilingData_.batchNum *
                        (this->tilingData_.cropParam.cropSizeH >> 1) *
                        (this->tilingData_.cropParam.cropSizeW >> 1);

    Simt::VF_CALL<Aipp_Kernel::SimtComputeYuv<T, DataType>>(Simt::Dim3(this->blockDimX_),
        (__gm__ uint8_t*)x, (__gm__ T*)y, this->tilingData_, this->blockIdx_, this->blockNum_, batchSize);
}

} // namespace Aipp_Kernel
#endif // AIPP_OP_KERNEL_ARCH35_YUV_H