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
 * \file aipp_base.h
 * \brief aipp kernel base
 */
#ifndef AIPP_OP_KERNEL_ARCH35_BASE_H
#define AIPP_OP_KERNEL_ARCH35_BASE_H

#include "kernel_operator.h"
#include "aipp_struct.h"

namespace Aipp_Kernel {
using namespace AscendC;
constexpr uint32_t MAX_TGHREAD_NUM = 256;
constexpr uint8_t MAX_CHANNEL_NUM = 4;
constexpr uint8_t RGB_CHANNEL_NUM = 3;
constexpr uint8_t YUV_CHANNEL_NUM = 3;
constexpr uint8_t YUV_PER_DEAL_NUM = 4;
constexpr uint8_t DIGIT_EIGHT = 8;
constexpr uint8_t DIGIT_ONE = 1;
constexpr uint8_t DIGIT_TWO = 2;
constexpr uint8_t DIGIT_THREE = 2;
constexpr uint8_t NCHW_FORMAT_INDEX = 1;
constexpr uint8_t NHWC_FORMAT_INDEX = 2;

template <typename T>
struct AippCscParams {
    T cscMatrix00 = 0;
    T cscMatrix01 = 0;
    T cscMatrix02 = 0;
    T cscMatrix10 = 0;
    T cscMatrix11 = 0;
    T cscMatrix12 = 0;
    T cscMatrix20 = 0;
    T cscMatrix21 = 0;
    T cscMatrix22 = 0;
    uint8_t inBias0 = 0;
    uint8_t inBias1 = 0;
    uint8_t inBias2 = 0;
    uint8_t outBias0 = 0;
    uint8_t outBias1 = 0;
    uint8_t outBias2 = 0;
};

struct AippDtcParams {
    uint8_t meanChn = 0;
    half minChn = 0;
    half varReciChn = 1;
};

template <typename T, typename DataType>
class AippBase {
public:
    __aicore__ inline AippBase(){};
    __aicore__ inline void BaseInit(GM_ADDR x, GM_ADDR y, const AippTilingData& tilingData);
    __aicore__ inline void BaseParseTilingData(const AippTilingData& tilingData);
    __aicore__ inline void DataConversion(T& dst, uint8_t src, const AippTilingData& tilingData);

public:
    GlobalTensor<uint8_t> xGm_;
    GlobalTensor<T> yGm_;

    DataType inputSizeH_ = 0;
    DataType inputSizeW_ = 0;
    DataType channelNum_ = 0;
    DataType batchNum_ = 0;
    DataType cropStartPosH_ = 0;
    DataType cropStartPosW_ = 0;
    DataType cropSizeH_ = 0;
    DataType cropSizeW_ = 0;
    DataType outH_ = 0;
    DataType outW_ = 0;

    uint64_t totalNum_ = 0;
    uint32_t blockNum = 1;
    uint8_t outputFormat_ = NCHW_FORMAT_INDEX;
    AippDtcParams dtcParams_[MAX_CHANNEL_NUM];
};

template <typename T, typename DataType>
__aicore__ inline void AippBase<T, DataType>::BaseParseTilingData(const AippTilingData& tilingData)
{
    inputSizeH_ = tilingData.inputSizeH;
    inputSizeW_ = tilingData.inputSizeW;
    channelNum_ = tilingData.channelNum;
    batchNum_ = tilingData.batchNum;
    cropStartPosH_ = tilingData.cropParam.cropStartPosH;
    cropStartPosW_ = tilingData.cropParam.cropStartPosW;
    cropSizeH_ = tilingData.cropParam.cropSizeH;
    cropSizeW_ = tilingData.cropParam.cropSizeW;
    dtcParams_[0].meanChn = tilingData.dtcParam.dtcPixelMeanChn0;
    dtcParams_[0].minChn = tilingData.dtcParam.dtcPixelMinChn0;
    dtcParams_[0].varReciChn = tilingData.dtcParam.dtcPixelVarReciChn0;
    dtcParams_[1].meanChn = tilingData.dtcParam.dtcPixelMeanChn1;
    dtcParams_[1].minChn = tilingData.dtcParam.dtcPixelMinChn1;
    dtcParams_[1].varReciChn = tilingData.dtcParam.dtcPixelVarReciChn1;
    dtcParams_[2].meanChn = tilingData.dtcParam.dtcPixelMeanChn2;
    dtcParams_[2].minChn = tilingData.dtcParam.dtcPixelMinChn2;
    dtcParams_[2].varReciChn = tilingData.dtcParam.;
    dtcParams_[3].meanChn = tilingData.dtcParam.dtcPixelMeanChn3;
    dtcParams_[3].minChn = tilingData.dtcParam.dtcPixelMinChn3;
    dtcParams_[3].varReciChn = tilingData.dtcParam.dtcPixelVarReciChn3;
}

template <typename T, typename DataType>
__aicore__ inline void AippBase<T, DataType>::BaseInit(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(AippTilingData, tilingData, tiling);
    BaseParseTilingData(tilingData);
    outW_ = cropSizeW_;
    outH_ = cropSizeH_;
    totalNum_ = batchNum_ * outW_ * outH_;

    blockNum_ = GetBlockNum();
    xGm_.SetGlobalBuffer((__gm__ uint8_t*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T, typename DataType>
__aicore__ inline void AippBase<T, DataType>::DataConversion(T& dst, uint8_t src, const AippDtcParams& dtcParam)
{
    dst = (static_cast<T>(src - dtcParam.meanChn) - static_cast<T>(dtcParam.minChn)) * static_cast<T>(dtcParam.varReciChn);
}

} // namespace Aipp_Kernel

#endif // AIPP_OP_KERNEL_ARCH35_BASE_H