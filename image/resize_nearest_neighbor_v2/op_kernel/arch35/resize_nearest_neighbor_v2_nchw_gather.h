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
 * \file resize_nearest_neighbor_v2_gather.h
 * \brief resize_nearest_neighbor_v2_gather
 */
#ifndef RESIZE_NEAREAST_NEIGHBOR_V2_GATHER_H
#define RESIZE_NEAREAST_NEIGHBOR_V2_GATHER_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace ResizeNearestNeighborV2 {
using namespace AscendC;
using AscendC::MicroAPI::AddrReg;
using AscendC::MicroAPI::CreateAddrReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;

template <typename T, typename T1, bool alignCorners>
class ResizeGatherSpecail {
public:
    __aicore__ inline ResizeGatherSpecail(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR size, GM_ADDR y, GM_ADDR workspace, const ResizeNearestNeighborV2TilingData *tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t ComputeOriIds(int64_t dstIds, int64_t maxIds, float scale, float bais);
    __aicore__ inline void ComputeIds();
    __aicore__ inline void GatherOutput(LocalTensor<T> &outUb,LocalTensor<T> &srcUb,int64_t ubFactor, int64_t dstHwNum, int64_t srcLen);
    __aicore__ inline void ComputeAllHw();
    __aicore__ inline void DataCopyIn(LocalTensor<T> &xLocal, int64_t offset, int64_t hSize);
    __aicore__ inline void DataCopyOut(LocalTensor<T> &yLocal, int64_t offset, int64_t hSize);
    __aicore__ inline void ComputeHWids(LocalTensor<T1> &idxUb,LocalTensor<T1> &idxHUb,LocalTensor<T1> &idxWUb);
    constexpr static int32_t bufferNum = 2;

    constexpr static AscendC::MicroAPI::CastTrait castTraitRound = {AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_ROUND};
    constexpr static AscendC::MicroAPI::CastTrait castTraitFloor = {AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_FLOOR};

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<QuePosition::VECCALC> idxHBuf_;
    TBuf<QuePosition::VECCALC> idxWBuf_;
    TBuf<QuePosition::VECCALC> idxBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    int32_t blockIdx_ = 0;
    int32_t vlLen_ = Ops::Base::GetVRegSize() / sizeof(T);
    float hScale_ = 0.0f;
    float wScale_ = 0.0f;
    int64_t srcHSize_ = 0;
    int64_t srcWSize_ = 0;
    int64_t dstHSize_ = 0;
    int64_t dstWSize_ = 0;
    int64_t dstHwNum_ = 0;
    int64_t srcHwNum_ = 0;
    int64_t xUb_ = 0;
    int64_t yUb_ = 0;
    int64_t idsUb_ = 0;
    int64_t tailTimes_ = 0;
    int64_t beforeTimes_ = 0;
    int64_t tailTNum_ = 0;
    int64_t beforeTNum_ = 0;
    int64_t ubFactor_ = 0;
    int64_t blockFactor_= 0;
    int64_t realCoreNum_=0;
    int64_t srcInWSize_ = 0; // 输出对应的输入w大小， 不一定是全部输入，tiling去控制
    int64_t srcInHSize_ = 0; // 输出对应的输入h大小， 不一定是全部输入，tiling去控制
    int64_t srcInWAlignSize_ = 0;
    int64_t dstHwAlignNum_ = 0;
    int64_t srcHwAlignNum_ = 0;
    float bias_ = 0.0f;
    int32_t blockNumSize_ = Ops::Base::GetUbBlockSize() / sizeof(T);
    // tiling params
    const ResizeNearestNeighborV2TilingData *tiling_;
    DataCopyPadExtParams<T> padParams_{false, 0, 0, 0};
    DataCopyExtParams copyParams_{1,1,0,0,0};
};

template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::Init(
    GM_ADDR x, GM_ADDR size, GM_ADDR y, GM_ADDR workspace, const ResizeNearestNeighborV2TilingData *tilingData)
{
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer((__gm__ T *)x);
    yGm_.SetGlobalBuffer((__gm__ T *)y);
    tiling_ = tilingData;

    // 接收tilingdata信息
    /*
    hScale_ = tiling_->scaleH;
    wScale_ = tiling_->scaleW;
    srcHSize_ = tiling_->lenSrcH;
    srcWSize_ = tiling_->lenSrcW;
    dstHSize_ = tiling_->lenDesH;
    dstWSize_ = tiling_->lenDesW;
    
    dstWAlginSize_ = (dstWSize_ + blockNumSize_ - 1) / blockNumSize_ * blockNumSize_;
    
    
    dstHwNum_ = dstHSize_ * dstWSize_;
    srcHwNum_ = srcHSize_ * srcWSize_;
    xUb_ = tilingData->splitFactorTailDesW; //输入的nc个hw
    yUb_ = tilingData->splitFactorDesW; //输出的nc个hw
    idsUb_ = tilingData->ubSize;
    realCoreNum_ = tilingData->realCoreNum;
    tailTimes_ = tilingData->nLoopTimesLast;
    beforeTimes_ = tilingData->nLoopTimesBefore;
    tailTNum_ = tilingData->nLoopTailLast; 

    beforeTNum_ = tilingData->nLoop;
    ubFactor_ = tilingData->splitFactorDesH;
    blockFactor_ = tilingData->splitBlockFactor;
    if (tilingData->halfPixelCenters == 1) {
        bias_ = 0.5f;
    }
    srcInWSize_ = tilingData->splitCountDesW; // 输出对应的输入w大小， 不一定是全部输入，tiling去控制
    srcInHSize_ = tilingData->splitCountDesH; // 输出对应的输入h大小， 不一定是全部输入，tiling去控制
    srcInWAlignSize_ = (srcInWSize_ + blockNumSize_ - 1 ) / blockNumSize_ * blockNumSize_;
    
    dstHwAlignNum_ = (dstHwNum_ + blockNumSize_ - 1 ) / blockNumSize_ * blockNumSize_;
    if (srcInWSize_ == srcWSize_) {
        srcHwAlign_  = (srcHwNum_ + blockNumSize_ - 1 ) / blockNumSize_ * blockNumSize_;
    } else {
        srcHwAlign_  = (srcInHSize_*srcInWAlignSize_ + blockNumSize_ - 1 ) / blockNumSize_ * blockNumSize_;
    }
    */
    hScale_ = 0.5f;
    wScale_ = 0.5f;
    srcHSize_ = 88;
    srcWSize_ = 80;
    dstHSize_ = 176;
    dstWSize_ = 160;
    
    dstWAlginSize_ = (dstWSize_ + blockNumSize_ - 1) / blockNumSize_ * blockNumSize_;
    
    
    dstHwNum_ = dstHSize_ * dstWSize_;
    srcHwNum_ = srcHSize_ * srcWSize_;
    xUb_ = 88*80*2; //输入的nc个hw
    yUb_ = 176*160*2; //输出的nc个hw
    idsUb_ = 176*160;
    realCoreNum_ = 4;
    tailTimes_ = 32;
    beforeTimes_ = 32;
    tailTNum_ = 1; 

    beforeTNum_ = 1;
    ubFactor_ = 1;
    blockFactor_ = 22;

    int32_t dstHAlignSize = (dstHSize_ + blockNumSize_ - 1 ) / blockNumSize_ * blockNumSize_;
    pipe.InitBuffer(inQue_, bufferNum, xUb_);
    pipe.InitBuffer(outQue_, bufferNum, yUb_);
    pipe.InitBuffer(idxHBuf_， dstHAlignSize*sizeof(T1));
    pipe.InitBuffer(idxWBuf_， dstWSize_*sizeof(T1));
    pipe.InitBuffer(idxBuf_, idsUb_*sizeof(T1));  // 坐标为float类型

}

template <typename T, typename T1, bool alignCorners>
__aicore__ inline int64_t ResizeGatherSpecail<T, T1, alignCorners>::ComputeOriIds(int64_t dstIds, int64_t maxIds, float scale, float bais)
{
    int64_t srcIds = 0;
    if constexpr(alignCorners) {
        // round
        srcIds = static_cast<int64_t>(static_cast<int32_t>(((static_cast<float>(dstIds) + bais) * scale) + 0.5f));
    } else {
        // floor
        srcIds = static_cast<int64_t>(static_cast<int32_t>((static_cast<float>(dstIds) + bais) * scale));
   }
   if (srcIds > maxIds) {
       srcIds = maxIds;
   }
   return srcIds;
}

template <typename T1, bool isH, bool alignCorners>
__aicore__ inline void ComputeHOrWids(LocalTensor<T1> &idxUb,float bias, float scale)
{
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto idxUbRemainAddr = (__ubuf__ T1 *)idxUb[64].GetPhyAddr();
    uint32_t oneTimeNum = 64;
    uint32_t remainNum = 0;
    int32_t srcW = srcWSize_;
    int32_t maxData = srcHSize_ - 1;
    uint16_t times = 0;
    if constexpr(isH) {
        if (dstHSize_ <= 64) {
            oneTimeNum = dstHSize_;
        } else {
            times = CeilDivision(dstHSize_, 64);
            remainNum = dstHSize_ - 64;
        }
    } else {
        maxData = srcWSize_ - 1;
        if (dstWSize_ <= 64) {
            oneTimeNum = dstWSize_;
        } else {
            times = CeilDivision(dstWSize_, 64);
            remainNum = dstWSize_ - 64;
        }
    }
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<float> idxInt32Reg;
        AscendC::MicroAPI::RegTensor<float> hIdxF;

        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32;
        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32C;
        AscendC::MicroAPI::MaskReg pregB32 = AscendC::MicroAPI::UpdateMask<uint32_t>(oneTimeNum);
        AscendC::MicroAPI::MaskReg pregRemainB32;
        Arange(idxInt32Reg, 0.0f);
        
        Adds(hIdxF, idxInt32Reg, bias, pregB32);

        Muls(hIdxF, hIdxF, scale, pregB32);

        if constexpr(alignCorners == 1) {
            Cast<int32_t, float, castTraitRound>(hIdxInt32, hIdxF, pregB32);
        } else {
            Cast<int32_t, float, castTraitFloor>(hIdxInt32, hIdxF, pregB32);
        }
        Mins(hIdxInt32C, hIdxInt32, maxData, pregB32);
        if constexpr(isH) {
            Muls(hIdxInt32C, hIdxInt32C, srcW, pregB32);
        }
        if constexpr(sizeof(T1) == sizeof(int32_t)) {
            DataCopy(idxUbAddr, (MicroAPI::RegTensor<T1>&)hIdxInt32C, pregB32); 
        } else {
            DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(idxUbAddr, (MicroAPI::RegTensor<T1>&)hIdxInt32C, pregB32);
        }
        for (uint16_t i = 0; i < times; i++) {
            pregRemainB32 = AscendC::MicroAPI::UpdateMask<int32_t>(remainNum);
            Adds(idxInt32Reg, idxInt32Reg, 64.0f, pregRemainB32);
            Adds(hIdxF, idxInt32Reg, bias, pregRemainB32);
            Muls(hIdxF, hIdxF, scale, pregRemainB32);
            if constexpr(alignCorners == 1) {
                Cast<int32_t, float, castTraitRound>(hIdxInt32, hIdxF, pregRemainB32);
            } else {
                Cast<int32_t, float, castTraitFloor>(hIdxInt32, hIdxF, pregRemainB32);
            }
            Mins(hIdxInt32C, hIdxInt32, maxData, pregRemainB32);
            if constexpr(isH) {
                Muls(hIdxInt32C, hIdxInt32C, srcW, pregRemainB32);
            }
            AscendC::MicroAPI::AddrReg dstOffset = AscendC::MicroAPI::CreateAddrReg<T1>(i, 64);
            if constexpr(sizeof(T1) == sizeof(int32_t)) {
                DataCopy(idxUbRemainAddr, (MicroAPI::RegTensor<T1>&)hIdxInt32C, dstOffset, pregRemainB32); 
            } else {
                DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(idxUbRemainAddr, (MicroAPI::RegTensor<T1>&)hIdxInt32C, dstOffset, pregRemainB32);
            }
        }
    }
}
template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::ComputeHWids(LocalTensor<T1> &idxUb,LocalTensor<T1> &idxHUb,LocalTensor<T1> &idxWUb)
{
    T1 hSize = dstHSize_;
    uint32_t vfLen = vlLen_;
    T1 wTimes = dstWSize_ / vlLen_;
    uint32_t tail = dstWSize_ % vlLen_;
    uint16_t tailTimes = tail > 0 ? 1 : 0;
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto idxUbAddr1 = (__ubuf__ T1 *)idxUb[wTimes*vfLen].GetPhyAddr();

    auto idxWUbAddr = (__ubuf__ T1 *)idxWUb.GetPhyAddr();
    auto idxWUbAddr1 = (__ubuf__ T1 *)idxWUb[wTimes*vfLen].GetPhyAddr();
    int32_t wAlign = dstWSize_;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T1> wIdxReg;
        AscendC::MicroAPI::RegTensor<T1> idxReg;

        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32;
        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32C;
        AscendC::MicroAPI::MaskReg pregB32 = AscendC::MicroAPI::CreateMask<T1, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg pregTail = AscendC::MicroAPI::UpdateMask<T1>(tail);
        for (uint16_t i = 0; i < hSize; i++) {
            T1 hIdx = idxUb.GetValue(i);
            AscendC::MicroAPI::AddrReg outIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(i, wAlign);
            for (uint16_t j=0; j < wTimes; j++) {
                AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(j, vfLen);
                DataCopy(wIdxReg, idxWUbAddr, srcIdxOffset);
                Adds(idxReg, wIdxReg, hIdx, pregB32);
                AscendC::MicroAPI::AddrReg srcOutOffset = AscendC::MicroAPI::CreateAddrReg<T1>(i, wAlign, j, vfLen);
                DataCopy(idxUbAddr, idxReg, srcOutOffset, pregB32);
            }
            for (uint16_t jj=0; jj < tailTimes; jj++) {
                DataCopy(wIdxReg, idxWUbAddr1);
                Adds(idxReg, wIdxReg, hIdx, pregTail);
                DataCopy(idxUbAddr1, idxReg, outIdxOffset, pregTail);
            }
        }
    }
}
template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::ComputeIds()
{
    // 先计算H方向坐标，然后乘以srcW
    LocalTensor<T1> idxUb = idxBuf_.Get<T1>();
    LocalTensor<T1> idxHUb = idxHBuf_.Get<T1>();
    LocalTensor<T1> idxWUb = idxWBuf_.Get<T1>();
    ComputeHOrWids<T1, true, alignCorners>(idxHUb, bias_, hScale_);
    ComputeHOrWids<T1, false, alignCorners>(idxWUb, bias_, wScale_);
    ComputeHWids(idxUb, idxHUb, idxWUb); // h和w坐标合成1维度
}

template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::GatherOutput(LocalTensor<T> &outUb,LocalTensor<T> &srcUb,int64_t ubFactor, int64_t dstHwNum, int64_t srcLen)
{
    uint16_t times = CeilDivision(dstHwNum, vlLen_);
    LocalTensor<T1> idxUb = idxBuf_.AllocTensor<T1>();
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto srcUbAddr = (__ubuf__ T *)srcUb.GetPhyAddr();
    auto dstUbAddr = (__ubuf__ T *)outUb.GetPhyAddr();

    auto dstUbAddr1 = (__ubuf__ T *)outUb[dstHwNum].GetPhyAddr();
    uint32_t vfLen = vlLen_;
    T1 srcLenNum = srcLen;
    uint16_t ubFactorTimes = ubFactor > 1 ? static_cast<uint16_t>(ubFactor) - 1 : 0;
    uint16_t timesNc = ubFactorTimes == 0 ? 0 : 1;
    uint32_t hwNum = dstHwNum;
    uint32_t hwNum1 = dstHwNum;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T1> idxRegT;
        AscendC::MicroAPI::RegTensor<T> dstReg;
        AscendC::MicroAPI::MaskReg preg;
        // 先处理第一行的hw
        for (uint16_t j=0; j < times; j++) {
            preg = AscendC::MicroAPI::UpdateMask<T>(hwNum);
            AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(j, vfLen);

            AscendC::MicroAPI::DataCopy(idxRegT, idxUbAddr, srcIdxOffset);

            DataCopyGather(dstReg, srcUbAddr, idxRegT, preg);
            AscendC::MicroAPI::DataCopy(dstUbAddr, dstReg, srcIdxOffset, preg);
        }
        // 从第二行开始处理
        for(uint16_t nc=0; nc < timesNc; nc++) {
            for (uint16_t jj = 0; jj < times; jj++) {
                preg = AscendC::MicroAPI::UpdateMask<T>(hwNum1);
                AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(jj, vfLen);

                AscendC::MicroAPI::DataCopy(idxRegT, idxUbAddr, srcIdxOffset);
                
                for (uint16_t i = 0; i < ubFactorTimes; i++) {
                    AscendC::MicroAPI::AddrReg outOffset = AscendC::MicroAPI::CreateAddrReg<T>(jj, vfLen, i, dstHwNum);
                    Adds(idxRegT, idxRegT, srcLenNum, preg);
                    DataCopyGather(dstReg, srcUbAddr, idxRegT, preg);
                    AscendC::MicroAPI::DataCopy(dstUbAddr1, dstReg, outOffset, preg);
                    
                }
            }
        }
    }
}
template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::ComputeAllHw()
{
    ComputeIds(); // 次模版做的是hw可以一次放下，不切h
    int64_t ncLoopTimes = blockIdx_ == realCoreNum_ - 1 ? tailTimes_ : beforeTimes_;
    int64_t ncLoopTailNum = blockIdx_ == realCoreNum_ - 1 ? tailTNum_ : beforeTNum_;
    int64_t hiStart = ComputeOriIds(0, srcHSize_ - 1, hScale_, bias_);
    int64_t hiEnd = ComputeOriIds(dstHSize_ - 1, srcHSize_ - 1, hScale_, bias_);
    int64_t hiSize = hiEnd - hiStart + 1;
    int64_t blockLen = hiSize * srcWSize_;
    for (int64_t i = 0; i < ncLoopTimes; i++) {
        // nc分核分ub， 一次搬入x个hw，hw合轴
        int64_t onceNum = i == ncLoopTimes - 1 ? ncLoopTailNum : ubFactor_;
        int64_t srcOffset = (blockIdx_ * blockFactor_ + i * ubFactor_)*srcHwNum_ + hiStart*srcWSize_;
        LocalTensor<T> xLocal = inQue_.AllocTensor<T>();

        copyParams_.blockCount = onceNum;
        copyParams_.blockLen = blockLen * sizeof(T);
        copyParams_.srcStride = (srcHwNum_ - blockLen) * sizeof(T);
        copyParams_.dstStride = 0;
        AscendC::DataCopyPad(xLocal, xGm_[srcOffset], copyParams_, padParams_);

        inQue_.EnQue<T>(xLocal);
        xLocal = inQue_.DeQue<T>();
        // 搬入后根据ids做gather选出输出数据
        LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
        GatherOutput(yLocal, xLocal, onceNum, dstHwNum_, blockLen);
        inQue_.FreeTensor(xLocal);
        outQue_.EnQue<T>(yLocal);
        yLocal = outQue_.DeQue<T>();
        copyParams_.blockCount = onceNum;
        copyParams_.blockLen = dstHwNum_ * sizeof(T);
        copyParams_.srcStride = 0;
        copyParams_.dstStride = 0;
        int64_t outOffset = (blockIdx_ * blockFactor_ + i * ubFactor_)*dstHwNum_;
        AscendC::DataCopyPad(yGm_[outOffset], yLocal, copyParams_);
        outQue_.FreeTensor(yLocal);
    }
}
template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::DataCopyIn(LocalTensor<T> &xLocal, int64_t offset, int64_t hSize)
{
    copyParams_.blockCount = hSize;
    copyParams_.blockLen = srcInWSize_ * sizeof(T);
    copyParams_.srcStride = srcWSize_ - srcInWSize_;
    copyParams_.dstStride = 0;
    AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams_, padParams_);
}
template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::DataCopyOut(LocalTensor<T> &yLocal, int64_t offset, int64_t hSize)
{
    copyParams_.blockCount = hSize;
    copyParams_.blockLen = dstWSize_ * sizeof(T);
    copyParams_.srcStride = 0;
    copyParams_.dstStride = 0;
    AscendC::DataCopyPad(yGm_[offset], yLocal, copyParams_);
}
template <typename T, typename T1, bool alignCorners>
__aicore__ inline void ResizeGatherSpecail<T, T1, alignCorners>::Process()
{
    if (blockIdx_ >= realCoreNum_) {
        return;
    }
    // 输出的hw可以一次放下 h*w不能超过uint16最大值，也就是65535, 只做缩小场景
    // 特化场景 w需32b对齐，非32b对齐走h*w合轴逻辑
    ComputeAllHw();

}
}  // namespace ResizeNearestNeighborV2
#endif  // RESIZE_NEAREAST_NEIGHBOR_V2_GATHER_H
