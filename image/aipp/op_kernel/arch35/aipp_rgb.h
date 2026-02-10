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

namespace Aipp_Kernel {
using namespace AscendC;

template <typename T, typename DataType>
class AippRgb : public AippBase<T, DataType> {
public:
    __aicore__ inline AippRgb(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling);
    __aicore__ inline void Process();

private:
    uint16_t blockDimX_ = 1;
    uint16_t blockDimY_ = 1;
    uint32_t blockIdx_ = 0;
};

template <typename T, typename DataType>
__aicore__ inline void AippRgb<T, DataType>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    BaseInit(x, y, tiling);
    blockIdx_ = GetBlockIdx(); // 确实是否是必须的 能否用 block_idx 代替？
    blockDimX_ = channelNum_;
    blockDimY_ = MAX_TGHREAD_NUM / blockDimX_;
}

template <typename T, typename DataType>
__simt_vf__ LAUNCH_BOUND(MAX_TGHREAD_NUM) __aicore__ void SimtComputeRgb()
{
    int32_t threadIdxX = Simt::GetThreadIdx<0>();
    for (DataType idx = Simt::GetThreadIdx<1>() + blockIdx_ * Simt::GetThreadNum<1>(); idx < totalNum_;
         idx += blockNum_ * Simt::GetThreadNum<1>()) {
        DataType nIdx = idx / (cropSizeH_ * cropSizeW_);
        DataType newIdx = idx - nIdx * cropSizeH_ * cropSizeW_;
        DataType hIdx = newIdx / cropSizeW_;
        DataType wIdx = newIdx - hIdx * cropSizeW_;

        DataType dstIdx = nIdx * (cropSizeH_ * cropSizeW_ * channelNum_) +
                          threadIdxX * (cropSizeH_* cropSizeW_) + hIdx * cropSizeW_ + wIdx;

        DataType srcIdx = nIdx * (inputSizeH_ * inputSizeW_ * channelNum_) +
                          threadIdxX * (inputSizeH_ * inputSizeW_) + (cropStartPosH_ + hIdx) * inputSizeW_ +
                          (cropStartPosW_ + wIdx);

        if constexpr (sizeof(T) == DIGIT_TWO) {
            uint8_t src = inputGM[srcIdx];
            T dstFp;
            DataConversion(dstFp, src, dtcParam[threadIdxX]);
            outputGM[dstIdx] = dstFp;
        } else {
            outputGM[dstIdx] = inputGM[srcIdx];
        }
    }
}

template <typename T, typename DataType>
__aicore__ inline void AippRgb<T, DataType>::Process()
{
    Simt::VF_CALL<SimtComputeRgb<T, DataType>>(Simt::Dim3(this->blockDimX_, this->blockDimY_));
}

}  // namespace Aipp
#endif  // AIPP_OP_KERNEL_ARCH35_RGB_H
