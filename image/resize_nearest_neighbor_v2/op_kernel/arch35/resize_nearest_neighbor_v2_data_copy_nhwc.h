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
 * \file resize_nearest_neighbor_v2_data_copy_nwhc.h.h
 * \brief resize_nearest_neighbor_v2_data_copy_nwhc.h
 */

#ifndef CANN_RESIZE_NEAREST_NEIGHBOR_V2_NHWC_H
#define CANN_RESIZE_NEAREST_NEIGHBOR_V2_NHWC_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace ResizeNearestNeighborV2 {
using namespace AscendC;
using AscendC::MicroAPI::AddrReg;
using AscendC::MicroAPI::CreateAddrReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;

constexpr int64_t ALL_W_OUT = 1;

template <typename T, bool isAllW>
class ResizeNearestNeighborV2NHWC {
public:
    __aicore__ inline ResizeNearestNeighborV2NHWC(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR size, GM_ADDR y, const ResizeNearestNeighborV2TilingData *tilingData);
    __aicore__ inline void Process();
private:
    __aicore__ inline void ComputeDataCopyUb(int64_t n, int64_t hLpoopTimes, int64_t hTail);
    __aicore__ inline void DataCopyOut(LocalTensor<T> &yLocal, int64_t n, int64_t hoStart, int64_t oncehSize);
    __aicore__ inline void DataCopyIn(int64_t n, int64_t hiStart, int64_t hiSize, LocalTensor<T> &xLocal);
    __aicore__ inline void UbToUb(LocalTensor<T> &xLocal, LocalTensor<T> &yLocal);
    constexpr static int64_t bufferNum = 2;

private:
    const ResizeNearestNeighborV2TilingData *tilingData_;
    TPipe pipe;
    int64_t blockIdx_ = 0;
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> outputGm_;
    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;

    DataCopyExtParams copyParams_{1, 1, 0, 0, 0};
    DataCopyPadExtParams<T> padParams_{false, 0, 0, 0};

    uint32_t vfLen_ = platform::GetVRegSize() / sizeof(T);
    uint16_t ctimes_ = 0;
    int64_t lenC_ = 0;
    int64_t lenCAlign_ = 0;
    int64_t dstHwcNum_= 0;
    int64_t dstWSize_ = 0;
    int64_t srcWSize_ = 0;

    int64_t hScale_ = 0;
    int64_t wScale_ = 0;

    int64_t realCoreNum_ = 0;
    int64_t hFactorSize_ = 0;

    int64_t wcNum_ = 0;
    int64_t hwcNum_= 0;
    

    int64_t condition_ = 0;//h 分核为1  n分核为0
    int64_t splitBlockFactor_ = 0;
    int64_t nLoopTimesBefore_ = 0;
    int64_t nLoopTimesLast_ = 0;
    int64_t dstWcNum_ = 0;
    
    int64_t hLoopTimesBB_ = 0;
    int64_t hLoopTimesBT_ = 0;
    int64_t hLoopTimesTB_ = 0;
    int64_t hLoopTimesTT_ = 0;
    int64_t dstWcAlign_ = 0;
    int64_t wcAlign_ = 0;
    int64_t xUb_ = 0;
    int64_t yUb_ = 0;
};

template <typename T, bool isAllW>
__aicore__ inline void ResizeNearestNeighborV2NHWC<T, isAllW>::Init(
    GM_ADDR x, GM_ADDR size, GM_ADDR y, const ResizeNearestNeighborV2TilingData *tilingData)
{
    blockIdx_ = GetBlockIdx();
    tilingData_ = tilingData;

    inputGm_.SetGlobalBuffer((__gm__ T *)x);
    outputGm_.SetGlobalBuffer((__gm__ T *)y);

    realCoreNum_ = tilingData_->realCoreNum;
    lenC_ = tilingData_->lenC;
    lenCAlign_ = tilingData_->lenCAlign;
    dstHwcNum_=tilingData->dstHwcNum;
    dstWSize_ = tilingData->lenDesW;
    srcWSize_ = tilingData->lenSrcW;

    hScale_ = static_cast<int64_t>(tilingData_->scaleH);
    wScale_ = static_cast<int64_t>(tilingData_->scaleW);

    hFactorSize_ = tilingData->splitFactorDesH; //h的ub切分值

    wcNum_ = tilingData_->wcNum;
    hwcNum_= tilingData_->hwcNum;
    dstWcAlign_ = dstWSize_ * lenCAlign_;
    wcAlign_ = srcWSize_ * lenCAlign_;
    condition_ = tilingData->condition;//h 分核为1  n分核为0
    splitBlockFactor_ = tilingData->splitBlockFactor;
    nLoopTimesBefore_ = tilingData->nLoopTimesBefore;
    nLoopTimesLast_ = tilingData->nLoopTimesLast;

    dstWcNum_=tilingData->dstWcNum;
    hLoopTimesBB_ = tilingData->wcLoopTimesBefore;
    hLoopTimesBT_ = tilingData->wcLoopTailBefore;
    hLoopTimesTB_ = tilingData->wcLoopTimesLast;
    hLoopTimesTT_ = tilingData->wcLoopTailLast;
    xUb_ = tilingData->splitFactorTailDesW; // hFactorSize_*wcAlign_*sizeof(T);
    yUb_ = tilingData->splitFactorDesW ;

    /*
    lenC_ = 128;
    lenCAlign_ = 128;
    dstHSize_ =176; 
    dstWSize_ = 160;
    srcWSize_ = 80;

    hScale_ = 2.0f;
    wScale_ = 2.0f;

    realCoreNum_ = 4;
    hFactorSize_ = 1;

    wcNum_ = 80*128;
    hwcNum_= 88*80*128;
    dstWcAlign_ = dstWSize_ * lenCAlign_;

    condition_ = 1;//h 分核为1  n分核为0
    splitBlockFactor_ = 22;
    nLoopTimesBefore_ = 1;
    nLoopTimesLast_ = 1;
    
    dstWcNum_= dstWSize_ *lenC_;
    
    hLoopTimesBB_ = 22;
    hLoopTimesBT_ = 1;
    hLoopTimesTB_ = 22;
    hLoopTimesTT_ = 1;
    splitFactorDesW_ = 2*160*128*sizeof(T);
    ctimes_ = CeilDivision(lenCAlign_, vfLen_);
   // splitFactorTailDesW_ = hFactorSize_*wcAlign_*sizeof(T);
   */
    pipe.InitBuffer(inQue_, bufferNum, xUb_); //输入的ub大小 splitFactorTailDesW_
    pipe.InitBuffer(outQue_, bufferNum, yUb_); // 输出的ub大小
}
template <typename T, bool isAllW>
__aicore__ inline void ResizeNearestNeighborV2NHWC<T, isAllW>::DataCopyIn(int64_t n, int64_t hiStart, int64_t hiSize, LocalTensor<T> &xLocal)
{
    int64_t srcOffset = 0;
    if (condition_ == 0) {
            srcOffset = (blockIdx_ *nLoopTimesBefore_ + n) * hwcNum_ + hiStart * wcNum_;
        } else {
            srcOffset = n * hwcNum_ + hiStart * wcNum_;
        }
    if (lenCAlign_ == lenC_) {
        copyParams_.blockCount = 1;
        copyParams_.blockLen = hiSize * wcNum_ * sizeof(T);
        copyParams_.srcStride = 0;
        copyParams_.dstStride = 0;
        AscendC::DataCopyPad(xLocal, inputGm_[srcOffset], copyParams_, padParams_);
    } else {
        LoopModeParams loopParams;
        copyParams_.blockCount = srcWSize_;
        copyParams_.blockLen = lenC_ * sizeof(T);
        copyParams_.srcStride = 0;
        copyParams_.dstStride = 0;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = hiSize;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = wcNum_ * sizeof(T);
        loopParams.loop1DstStride = wcAlign_ * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad(xLocal, inputGm_[srcOffset], copyParams_, padParams_);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
}
template <typename T, bool isAllW>
__aicore__ inline void ResizeNearestNeighborV2NHWC<T, isAllW>::DataCopyOut(LocalTensor<T> &yLocal, int64_t n, int64_t hoStart, int64_t oncehSize)
{
    int64_t outOffset = 0;
    if (condition_ == 1) {
        outOffset = n * dstHwcNum_ + hoStart * dstWcNum_;
    } else {
        outOffset = (blockIdx_ *nLoopTimesBefore_ + n) * dstHwcNum_ + hoStart * dstWcNum_;
    }
    if (lenCAlign_ == lenC_) {
        copyParams_.blockCount = 1;
        copyParams_.blockLen = oncehSize * dstWcNum_ * sizeof(T);
        copyParams_.srcStride = 0;
        copyParams_.dstStride = 0;
        AscendC::DataCopyPad(outputGm_[outOffset], yLocal, copyParams_);
    } else {
        LoopModeParams loopParams;
        copyParams_.blockCount = dstWSize_;
        copyParams_.blockLen = lenC_ * sizeof(T);
        copyParams_.srcStride = 0;
        copyParams_.dstStride = 0;
        loopParams.loop2Size = 0;
        loopParams.loop1Size = oncehSize;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = dstWcAlign_ * sizeof(T);
        loopParams.loop1DstStride = dstWcNum_ * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
        DataCopyPad(outputGm_[outOffset], yLocal, copyParams_);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }
}
template <typename T, bool isAllW>
__aicore__ inline void ResizeNearestNeighborV2NHWC<T, isAllW>::UbToUb(LocalTensor<T> &xLocal, LocalTensor<T> &yLocal)
{
    auto xUbPtr = (__ubuf__ T*)xLocal.GetPhyAddr();
    auto yUbPtr = (__ubuf__ T*)yLocal.GetPhyAddr();
    uint32_t vfLen = vfLen_;
    uint16_t wtimes = static_cast<uint16_t>(srcWSize_);
    uint32_t lenC = lenCAlign_;
    uint16_t ctimes = ctimes_;
    uint16_t oWTimes = static_cast<uint16_t>(wScale_);
    uint16_t hTimes = static_cast<uint16_t>(hScale_);
    uint32_t lenCOut = lenC * oWTimes;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> cReg;
        AscendC::MicroAPI::MaskReg preg;
        for (uint16_t w = 0; w < wtimes; w++) {
            uint32_t sizeC = lenC;
            for (uint16_t c = 0; c < ctimes; c++) {
                preg = UpdateMask<T>(sizeC);
                AddrReg inOffset = CreateAddrReg<T>(w, lenC, c, vfLen);
                AscendC::MicroAPI::DataCopy(cReg, xUbPtr, inOffset);
                AddrReg outOffset = CreateAddrReg<T>(w, lenCOut, c, vfLen);
                if constexpr(isAllW) {// 可以一次放下
                    for (uint16_t hh =0; hh < hTimes; hh++) {
                        for (uint16_t ow=0; ow < oWTimes; ow++) {
                          AscendC::MicroAPI::DataCopy(yUbPtr+hh*dstWcAlign_+ ow*lenC, cReg, outOffset, preg);
                        }
                    }
                } else {
                    for (uint16_t ow=0; ow < oWTimes; ow++) {
                        AscendC::MicroAPI::DataCopy(yUbPtr+ow*lenC, cReg, outOffset, preg);
                    }
                }
            }
        }
    }
}
template <typename T, bool isAllW>
__aicore__ inline void ResizeNearestNeighborV2NHWC<T, isAllW>::ComputeDataCopyUb(int64_t n, int64_t hLpoopTimes, int64_t hTail)
{
    for (int64_t hi = 0; hi < hLpoopTimes; hi++) {//按照输入切分
        int64_t oncehSize = hi == hLpoopTimes - 1 ? hTail : hFactorSize_;
        int64_t hiStart = blockIdx_ * splitBlockFactor_ * condition_ + hi * hFactorSize_;

        LocalTensor<T> xLocal = inQue_.AllocTensor<T>();
        DataCopyIn(n, hiStart, oncehSize, xLocal);
        inQue_.EnQue<T>(xLocal);
        xLocal = inQue_.DeQue<T>();
        for (int32_t h =0; h < oncehSize; h++) {
            int64_t hoStart = (hiStart + h) * hScale_; 
            LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
            UbToUb(xLocal, yLocal);
            outQue_.EnQue<T>(yLocal);
            yLocal = outQue_.DeQue<T>();
            if constexpr(isAllW) {
                DataCopyOut(yLocal, n, hoStart, hScale_); // 一个输入h对应的输出h ub可以一次放的下
                outQue_.FreeTensor(yLocal);
            } else {
                for (int64_t ii =0; ii < hScale_; ii++) {
                    DataCopyOut(yLocal, n, hoStart+ii, 1); // 一个输入h对应的输出h ub一次放不下，要分多次搬出
                }
                outQue_.FreeTensor(yLocal);
            }
        }
        inQue_.FreeTensor(xLocal);
    }
}
template <typename T, bool isAllW>
__aicore__ inline void ResizeNearestNeighborV2NHWC<T, isAllW>::Process()
{
    // 兩种分核方式 n 和 h ，谁可以分满核就分谁，优先分n，
    if (blockIdx_ >= realCoreNum_) {
        return;
    }
    // n分核为
    if (blockIdx_ < realCoreNum_ - 1) {
        for (int64_t n = 0; n < nLoopTimesBefore_; n++) {// 前面的核处理多少个n，h分核时直接等于N
            ComputeDataCopyUb(n, hLoopTimesBB_, hLoopTimesBT_);// h做ub切分，hLoopTimesBB_是h方向循环次数，hLoopTimesBT_是尾快处理多少个h
        }
    } else {
        for (int64_t n = 0; n < nLoopTimesLast_; n++) {// 尾核处理多少个n，h分核时直接等于N
            ComputeDataCopyUb(n, hLoopTimesTB_, hLoopTimesTT_);
        }
    }
}
}  // namespace ResizeNearestNeighborV2

#endif  // CANN_RESIZE_NEAREST_NEIGHBOR_V2_NHWC_H
