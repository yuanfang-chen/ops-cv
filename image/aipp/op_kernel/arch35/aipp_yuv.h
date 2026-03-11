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
    RgbPack<DataType>* dstRgbIdx, const CoordPack<DataType>& coord, uint32_t outputSizeH, 
    uint64_t outputSizeW, uint8_t outputFormat)
{
    if (outputFormat == NCHW_FORMAT_INDEX) {
        dstRgbIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (outputSizeH * outputSizeW * RGB_CHANNEL_NUM) + 
                                DIGIT_TWO * coord.hIdx * outputSizeW  + DIGIT_TWO * coord.wIdx;
        dstRgbIdx[YUV_DEAL_NUM_0].g = dstRgbIdx[YUV_DEAL_NUM_0].r + outputSizeH * outputSizeW;
        dstRgbIdx[YUV_DEAL_NUM_0].b = dstRgbIdx[YUV_DEAL_NUM_0].g + outputSizeH * outputSizeW;

        dstRgbIdx[YUV_DEAL_NUM_1].r = dstRgbIdx[YUV_DEAL_NUM_0].r + 1;
        dstRgbIdx[YUV_DEAL_NUM_1].g = dstRgbIdx[YUV_DEAL_NUM_0].g + 1;
        dstRgbIdx[YUV_DEAL_NUM_1].b = dstRgbIdx[YUV_DEAL_NUM_0].b + 1;

        dstRgbIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (outputSizeH * outputSizeW * RGB_CHANNEL_NUM) +
                                    (DIGIT_TWO * coord.hIdx + 1) * outputSizeW + DIGIT_TWO * coord.wIdx;
        dstRgbIdx[YUV_DEAL_NUM_2].g = dstRgbIdx[YUV_DEAL_NUM_2].r + outputSizeH * outputSizeW;
        dstRgbIdx[YUV_DEAL_NUM_2].b = dstRgbIdx[YUV_DEAL_NUM_2].g + outputSizeH * outputSizeW;

        dstRgbIdx[YUV_DEAL_NUM_3].r = dstRgbIdx[YUV_DEAL_NUM_2].r + 1;
        dstRgbIdx[YUV_DEAL_NUM_3].g = dstRgbIdx[YUV_DEAL_NUM_2].g + 1;
        dstRgbIdx[YUV_DEAL_NUM_3].b = dstRgbIdx[YUV_DEAL_NUM_2].b + 1;
    } else {
        dstRgbIdx[YUV_DEAL_NUM_0].r = coord.nIdx * (outputSizeH * outputSizeW * RGB_CHANNEL_NUM) + 
                                DIGIT_TWO * coord.hIdx * outputSizeW * RGB_CHANNEL_NUM +
                                DIGIT_TWO * coord.wIdx * RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_0].g = dstRgbIdx[YUV_DEAL_NUM_0].r + 1;
        dstRgbIdx[YUV_DEAL_NUM_0].b = dstRgbIdx[YUV_DEAL_NUM_0].g + 1;

        dstRgbIdx[YUV_DEAL_NUM_1].r = dstRgbIdx[YUV_DEAL_NUM_0].r + RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_1].g = dstRgbIdx[YUV_DEAL_NUM_0].g + RGB_CHANNEL_NUM;
        dstRgbIdx[YUV_DEAL_NUM_1].b = dstRgbIdx[YUV_DEAL_NUM_0].b + RGB_CHANNEL_NUM;

        dstRgbIdx[YUV_DEAL_NUM_2].r = coord.nIdx * (outputSizeH * outputSizeW * RGB_CHANNEL_NUM) +
                                    (DIGIT_TWO * coord.hIdx + 1) * outputSizeW * RGB_CHANNEL_NUM +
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

    dstRgb.r = CLIP3(roundf(static_cast<float>(cscParam.cscMatrix00 * rTmp * 2 +
        cscParam.cscMatrix01 * gTmp * 2 + cscParam.cscMatrix02 * bTmp * 2 + 1) / CSC_MATRIX_SCALE), 0, 255);
    dstRgb.g = CLIP3(roundf(static_cast<float>(cscParam.cscMatrix10 * rTmp * 2 +
        cscParam.cscMatrix11 * gTmp * 2 + cscParam.cscMatrix12 * bTmp * 2 + 1) / CSC_MATRIX_SCALE), 0, 255);
    dstRgb.b = CLIP3(roundf(static_cast<float>(cscParam.cscMatrix20 * rTmp * 2 +
        cscParam.cscMatrix21 * gTmp * 2 + cscParam.cscMatrix22 * bTmp * 2 + 1) / CSC_MATRIX_SCALE), 0, 255);
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeYuv(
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
    int32_t paddingSwitch = tD.paddingParam.paddingSwitch;
    int32_t leftPaddingSize = tD.paddingParam.leftPaddingSize;
    int32_t rightPaddingSize = tD.paddingParam.rightPaddingSize;
    int32_t topPaddingSize = tD.paddingParam.topPaddingSize;
    int32_t bottomPaddingSize = tD.paddingParam.bottomPaddingSize;
    float padValue = tD.paddingParam.padValue;

    // Output size after padding
    uint32_t outputSizeH = cropSizeH + topPaddingSize + bottomPaddingSize;
    uint32_t outputSizeW = cropSizeW + leftPaddingSize + rightPaddingSize;

    uint32_t halfOutH = outputSizeH >> 1;
    uint32_t halfOutW = outputSizeW >> 1;

    // Padding extension: record odd padding for bboundary handling
    PadExtParams padExt;
    if (paddingSwitch != 0) {
        padExt.top = topPaddingSize % DIGIT_TWO;
        padExt.bottom = bottomPaddingSize % DIGIT_TWO;
        padExt.left = leftPaddingSize % DIGIT_TWO;
        padExt.right = rightPaddingSize % DIGIT_TWO;
    }

    for (DataType idx = Simt::GetThreadIdx() + blockIdx * Simt::GetThreadNum(); idx < batchSize;
         idx += blockNum * Simt::GetThreadNum()) {
        CoordPack<DataType> coord;
        coord.nIdx = idx / (halfOutH * halfOutW) ;
        DataType newIdx = idx - coord.nIdx *  (halfOutH * halfOutW);
        coord.hIdx = newIdx / halfOutW;
        coord.wIdx = newIdx - coord.hIdx * halfOutW;

        RgbPack<DataType> dstRgbIdx[YUV_PER_DEAL_NUM];
        ComputeDstIdx(dstRgbIdx, coord, outputSizeH, outputSizeW, outputFormat);

        // Calculate actual YUV cootdinates (for crop image, before padding)
        uint32_t actualH = coord.hIdx * DIGIT_TWO;
        uint32_t actualW = coord.wIdx * DIGIT_TWO;

        bool blockAllInPadding = false;
        if (paddingSwitch != 0 && padExt.top == 0 && padExt.bottom == 0 && padExt.left == 0 && padExt.right == 0) {
            blockAllInPadding = (actualH < topPaddingSize) ||
                                (actualH >= topPaddingSize + cropSizeH) ||
                                (actualW < leftPaddingSize) ||
                                (actualW >= leftPaddingSize + cropSizeW);
        }

        for (uint8_t i = 0; i < YUV_PER_DEAL_NUM; i++) {
            // DataType srcYIdxIndex = srcYIdx[i];
            RgbPack<DataType> dstRgbIdxIndex = dstRgbIdx[i];

            // Calculate pixel position in th 2x2 block
            // i=0: (h=0, w=0), i=1: (h=0, w=1), i=2: (h=1, w=0), i=3: (h=1, w=1)
            uint32_t pixelH = (i >= YUV_DEAL_NUM_2) ? actualH + 1 : actualH;
            uint32_t pixelW = (i == YUV_DEAL_NUM_1 || i == YUV_DEAL_NUM_3) ? actualW + 1 : actualW;

            bool pixelInPadding = false;

            if (paddingSwitch == 0) {
                pixelInPadding = false;
            } else if (padExt.top == 0 && padExt.bottom == 0 && padExt.left == 0 && padExt.right == 0) {
                pixelInPadding = blockAllInPadding;
            } else {
                pixelInPadding = (pixelH < topPaddingSize) ||
                                 (pixelH >= topPaddingSize + cropSizeH) ||
                                 (pixelW < leftPaddingSize) ||
                                 (pixelW >= leftPaddingSize + cropSizeW);
            }

            if (pixelInPadding) {
                DataConversion(outputGM[dstRgbIdxIndex.r], padValue, CHANNEL_NUM_0);
                DataConversion(outputGM[dstRgbIdxIndex.g], padValue, CHANNEL_NUM_1);
                DataConversion(outputGM[dstRgbIdxIndex.b], padValue, CHANNEL_NUM_2);
            } else {
                uint32_t cropCoordH = pixelH - topPaddingSize;
                uint32_t cropCoordW = pixelW - leftPaddingSize;

                uint32_t srcYIdex = coord.nIdx * inputSizeH * inputSizeW * 3 / 2 + 
                                    (cropStartPosH + cropCoordH) * inputSizeW +
                                    (cropStartPosW + cropCoordW);
                uint32_t srcUIdex = coord.nIdx * inputSizeH * inputSizeW * 3 / 2 + inputSizeH * inputSizeW +
                                    ((cropStartPosH + (cropCoordH & ~1)) >> 1) * inputSizeW +
                                    (cropStartPosW + (cropCoordW & ~1));
                uint32_t srcVIdex = srcUIdex + 1;

                RgbPack<uint8_t> dstRgb;
                Yuv2Rgb(dstRgb, yuvGM[srcYIdex], yuvGM[srcUIdex], yuvGM[srcVIdex], tD.cscParam);

                DataConversion(outputGM[dstRgbIdxIndex.r], dstRgb.r, tD.dtcParam, CHANNEL_NUM_0);
                DataConversion(outputGM[dstRgbIdxIndex.g], dstRgb.g, tD.dtcParam, CHANNEL_NUM_1);
                DataConversion(outputGM[dstRgbIdxIndex.b], dstRgb.b, tD.dtcParam, CHANNEL_NUM_2);
            }
        }
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippYuv<T, DataType>::Process(GM_ADDR x, GM_ADDR y)
{
    uint64_t batchSize = this->tilingData_.batchNum *
                         ((this->tilingData_.cropParam.cropSizeH + this->tilingData_.paddingParam.topPaddingSize +
                         this->tilingData_.paddingParam.bottomPaddingSize) >> 1) *
                         ((this->tilingData_.cropParam.cropSizeW + this->tilingData_.paddingParam.leftPaddingSize +
                         this->tilingData_.paddingParam.rightPaddingSize) >> 1);

    Simt::VF_CALL<Aipp_Kernel::SimtComputeYuv<T, DataType>>(Simt::Dim3(this->blockDimX_),
        (__gm__ uint8_t*)x, (__gm__ T*)y, this->tilingData_, this->blockIdx_, this->blockNum_, batchSize);
}

} // namespace Aipp_Kernel
#endif // AIPP_OP_KERNEL_ARCH35_YUV_H
