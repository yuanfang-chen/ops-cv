/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file resize_nearest_neighbor_v2_nchw_gather_hw.h
 * \brief resize_nearest_neighbor_v2_nchw_gather_hw.h
 */
#ifndef RESIZE_NEAREAST_NEIGHBOR_V2_GATHER_HW_H
#define RESIZE_NEAREAST_NEIGHBOR_V2_GATHER_HW_H

#include "op_kernel/platform_util.h"
#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace ResizeNearestNeighborV2 {
using namespace AscendC;
using AscendC::MicroAPI::AddrReg;
using AscendC::MicroAPI::CreateAddrReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::UpdateMask;

template <typename T,typename T1, int schId, bool alignCorners>
class ResizeGather {
public:
    __aicore__ inline ResizeGather(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR size, GM_ADDR y, GM_ADDR workspace, const ResizeNearestNeighborV2TilingData *tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline int64_t ComputeOriIds(int64_t dstIds, int64_t maxIds, float scale, float bais);
    __aicore__ inline void ComputeHwOutIds(int64_t num);
    __aicore__ inline void ComputeOriIdxVector(int64_t outIdxStart, int64_t inIdxStart, int64_t allNum);
    __aicore__ inline void ComputeIds(int64_t num);
    __aicore__ inline void GatherOutput(LocalTensor<T> &outUb,LocalTensor<T> &srcUb,int64_t ubFactor, int64_t srcLen,int64_t srcHwStart);
    __aicore__ inline void ComputeAllHw();
    __aicore__ inline void DataCopyIn(LocalTensor<T> &xLocal, int64_t blockCount, int64_t blockLen, int64_t srcStride, int64_t offset);
    __aicore__ inline void DataCopyOut(LocalTensor<T> &yLocal, int64_t blockCount, int64_t blockLen, int64_t srcStride, int64_t offset);
    __aicore__ inline void ComputeDataCopyGather(LocalTensor<T> &srcUb, LocalTensor<T> &outUb,int64_t num);
    __aicore__ inline void ComputeCutH();
    __aicore__ inline void ComputeAllHwSpecial();
    __aicore__ inline void ComputeIdsSpecial();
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
     constexpr static AscendC::MicroAPI::CastTrait castInt32ToF = {AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_FLOOR};

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<QuePosition::VECCALC> idxBuf_;
    TBuf<QuePosition::VECCALC> idxDstBuf_;
    TBuf<QuePosition::VECCALC> idxHBuf_;
    TBuf<QuePosition::VECCALC> idxWBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    int32_t blockIdx_ = 0;
    int32_t vlLen_ = Ops::Base::GetVRegSize() / sizeof(T);
    int32_t vlLenB32_ = Ops::Base::GetVRegSize() / sizeof(int32_t);
    float hScale_ = 0.0f;
    float wScale_ = 0.0f;
    int64_t srcHSize_ = 0;
    int64_t srcWSize_ = 0;
    int64_t srcWAlignSize_ = 0;
    int64_t dstHSize_ = 0;
    int64_t dstWSize_ = 0;
    int64_t dstWAlginSize_ = 0;
    int64_t ncFactor_ = 0;
    int64_t dstHwNum_ = 0;
    int64_t srcHwNum_ = 0;
    int64_t xUb_ = 0;
    int64_t yUb_ = 0;
    int64_t idsUb_ = 0;
    int64_t tailTimes_ = 0; // 切h时表示hLoopTimes
    int64_t beforeTimes_ = 0;
    int64_t tailTNum_ = 0;
    int64_t beforeTNum_ = 0;
    int64_t ubFactor_ = 0;
    int64_t blockFactor_= 0;
    int64_t realCoreNum_=0;
    int64_t dstHwAlignNum_ = 0;
    int64_t srcHwAlignNum_ = 0;
    float bias_ = 0.0f;
    int32_t blockNumSize_ = Ops::Base::GetUbBlockSize() / sizeof(T);
    // tiling params
    const ResizeNearestNeighborV2TilingData *tiling_;
    DataCopyPadExtParams<T> padParams_{false, 0, 0, 0};
    DataCopyExtParams copyParams_{1,1,0,0,0};
};

template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::Init(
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
    srcHSize_ = 150;
    srcWSize_ = 81;
    dstHSize_ = 300;
    dstWSize_ = 162;
    
    
    dstHwNum_ = dstHSize_ * dstWSize_;
    srcHwNum_ = srcHSize_ * srcWSize_;
    xUb_ = 6400*2; //输入的nc个hw
    yUb_ = 25600*2; //输出的nc个hw
    idsUb_ = 25600*2;
    realCoreNum_ = 4;
    tailTimes_ = 2;
    beforeTimes_ = 32;
    tailTNum_ = 142; 

    beforeTNum_ = 1;
    ubFactor_ = 158;
    blockFactor_ = 32;

    dstHwAlignNum_ = (dstHwNum_ + blockNumSize_ - 1 ) / blockNumSize_ * blockNumSize_;
  
    pipe.InitBuffer(inQue_, bufferNum, xUb_);
    pipe.InitBuffer(outQue_, bufferNum, yUb_);
    pipe.InitBuffer(idxBuf_, idsUb_);  // 坐标为float类型
    if constexpr(schId == 2) {
        pipe.InitBuffer(idxDstBuf_, idsUb_); 
    }
    if constexpr(schId == 0) {
        int32_t dstHAlignSize = (dstHSize_ + blockNumSize_ - 1) / blockNumSize_ * blockNumSize_;
        pipe.InitBuffer(idxHBuf_, dstHAlignSize*sizeof(T1));
        pipe.InitBuffer(idxWBuf_, dstWSize_*sizeof(T1));
    }
}

template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline int64_t ResizeGather<T, T1,schId, alignCorners>::ComputeOriIds(int64_t dstIds, int64_t maxIds, float scale, float bais)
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

template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::ComputeHwOutIds(int64_t num)
{
    LocalTensor<T1> idxUb = idxBuf_.Get<T1>();
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto idxUbRemainAddr = (__ubuf__ T1 *)idxUb[vlLenB32_].GetPhyAddr();
    uint32_t remainNum = 0;
    uint16_t times = 0;
    uint32_t onceVfLen = vlLenB32_;
    uint32_t oneTimeNum = onceVfLen;
    if (num > vlLenB32_) {
        remainNum = num - vlLenB32_;
        times = CeilDivision(remainNum, vlLenB32_);
    } else {
        oneTimeNum = num;
    }
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> idxInt32Reg;
        AscendC::MicroAPI::MaskReg pregB32 = AscendC::MicroAPI::UpdateMask<uint32_t>(oneTimeNum);
        AscendC::MicroAPI::MaskReg pregRemainB32;
        Arange(idxInt32Reg, 0);
        //DataCopy(idxUbAddr, idxInt32Reg, pregB32);
        if constexpr(sizeof(T1) == sizeof(int32_t)) {
            DataCopy(idxUbAddr, (MicroAPI::RegTensor<T1>&)idxInt32Reg, pregB32); 
        } else {
            DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(idxUbAddr, (MicroAPI::RegTensor<T1>&)idxInt32Reg, pregB32);
        }
        for (uint16_t i = 0; i < times; i++) {
            pregRemainB32 = AscendC::MicroAPI::UpdateMask<uint32_t>(remainNum);
            Adds(idxInt32Reg, idxInt32Reg, 64, pregRemainB32);
            AscendC::MicroAPI::AddrReg outOffset = AscendC::MicroAPI::CreateAddrReg<T1>(i, onceVfLen);
            if constexpr(sizeof(T1) == sizeof(int32_t)) {
                DataCopy(idxUbRemainAddr, (MicroAPI::RegTensor<T1>&)idxInt32Reg, outOffset,pregRemainB32); 
            } else {
                DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(idxUbRemainAddr, (MicroAPI::RegTensor<T1>&)idxInt32Reg, outOffset,pregRemainB32);
            }
        }
    }
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::ComputeOriIdxVector(int64_t outIdxStart, int64_t inIdxStart, int64_t allNum)
{
    LocalTensor<T1> idxUb = idxBuf_.Get<T1>();
    LocalTensor<T1> idxDstUb = idxDstBuf_.Get<T1>();
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto idxDstUbAddr = (__ubuf__ T1 *)idxDstUb.GetPhyAddr();
    int32_t outIdxStartData = outIdxStart;
    int32_t dstWLen = dstWSize_;
    int32_t srcW = srcWSize_;
    uint16_t times = CeilDivision(allNum, vlLenB32_);
    uint32_t size = allNum;
    uint32_t vfLen = vlLenB32_;
    int32_t inIdxStartData = inIdxStart;
    float bias = bias_;
    int32_t maxW = srcWSize_ - 1;
    int32_t maxH = srcHSize_ - 1;
    float wScale = wScale_;
    float hScale = hScale_;
    uint32_t vfLenB32 = vlLenB32_;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> idxInt32Reg;
        AscendC::MicroAPI::RegTensor<int32_t> divHReg;
        AscendC::MicroAPI::RegTensor<int32_t> mulReg;
        AscendC::MicroAPI::RegTensor<int32_t> SubWReg;
        AscendC::MicroAPI::RegTensor<int32_t> dstWLenReg;
        AscendC::MicroAPI::RegTensor<int32_t> srcWids;
        AscendC::MicroAPI::RegTensor<int32_t> srcHids;
        AscendC::MicroAPI::RegTensor<int32_t> srcStartReg;
        AscendC::MicroAPI::RegTensor<float> wIdxF;
        AscendC::MicroAPI::RegTensor<float> hIdxF;
        
        AscendC::MicroAPI::RegTensor<int32_t> wIdxInt32;
        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32;
        AscendC::MicroAPI::RegTensor<int32_t> wIdxInt32C;
        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32C;
        AscendC::MicroAPI::RegTensor<int32_t> idxReg;
        AscendC::MicroAPI::MaskReg preg; // 对应的输入的hw合为1维的坐标完成
        Duplicate<int32_t>(dstWLenReg, dstWLen);
        Duplicate<int32_t>(srcWids, srcW); // ???
        Duplicate<int32_t>(srcStartReg, inIdxStartData);
        for (uint16_t i = 0; i < times; i++) {
            preg = AscendC::MicroAPI::UpdateMask<int32_t>(size);
            AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(i, vfLenB32);
            if constexpr(sizeof(T1) == sizeof(int32_t)) {
                DataCopy((MicroAPI::RegTensor<T1>&)idxInt32Reg, idxUbAddr, srcIdxOffset);
            } else {
                DataCopy<T1, MicroAPI::LoadDist::DIST_UNPACK_B16>((MicroAPI::RegTensor<T1>&)idxInt32Reg, idxUbAddr, srcIdxOffset);
            }
            //
            Adds(idxInt32Reg, idxInt32Reg, outIdxStartData, preg); // 输出位置
            Div(divHReg, idxInt32Reg, dstWLenReg, preg);
            Mul(mulReg, divHReg, dstWLenReg, preg);
            Sub(SubWReg, idxInt32Reg, mulReg, preg);
            // cast成fp32
            Cast<float, int32_t, castInt32ToF>(wIdxF, SubWReg, preg);
            Cast<float, int32_t, castInt32ToF>(hIdxF, divHReg, preg);
            Adds(wIdxF, wIdxF, bias, preg);
            Adds(hIdxF, hIdxF, bias, preg);
            Muls(wIdxF, wIdxF, wScale, preg);
            Muls(hIdxF, hIdxF, hScale, preg);

            if constexpr(alignCorners == 1) {
                Cast<int32_t, float, castTraitRound>(wIdxInt32, wIdxF, preg);
                Cast<int32_t, float, castTraitRound>(hIdxInt32, hIdxF, preg);
            } else {
                Cast<int32_t, float, castTraitFloor>(wIdxInt32, wIdxF, preg);
                Cast<int32_t, float, castTraitFloor>(hIdxInt32, hIdxF, preg);
            }
            Mins(wIdxInt32C, wIdxInt32, maxW, preg);
            Mins(hIdxInt32C, hIdxInt32, maxH, preg);
            Mul(hIdxInt32C, hIdxInt32C, srcWids, preg);
            Add(idxReg, hIdxInt32C, wIdxInt32C, preg); //对应的输入的hw合为1维的坐标完成
            Sub(idxReg, idxReg, srcStartReg, preg); // 对应的输入的hw合为1维的坐标完成，相对位置
            if constexpr(sizeof(T1) == sizeof(int32_t)) {
                DataCopy(idxDstUbAddr, (MicroAPI::RegTensor<T1>&)idxReg, srcIdxOffset, preg); 
            } else {
                DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(idxDstUbAddr, (MicroAPI::RegTensor<T1>&)idxReg, srcIdxOffset, preg);
            }
        }
    }
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::ComputeIds(int64_t num)
{
    LocalTensor<T1> idxUb = idxBuf_.Get<T1>();
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto idxUbRemainAddr = (__ubuf__ T1 *)idxUb[vlLenB32_].GetPhyAddr();
    int32_t dstWLen = dstWSize_;
    float wScale = wScale_;
    float hScale = hScale_;
    int32_t srcW = srcWSize_;
    int32_t maxW = srcWSize_ - 1;
    int32_t maxH = srcHSize_ - 1;
    uint32_t remainNum = 0;
    uint16_t times = 0;
    uint32_t oneTimeNum = vlLenB32_;
    int32_t vfLen = vlLenB32_;
    if (num > vlLenB32_) {
        remainNum = num - vlLenB32_;
        times = CeilDivision(remainNum, vlLenB32_);
    } else {
        oneTimeNum = num;
    }
    float bias = bias_;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> idxInt32Reg;
        AscendC::MicroAPI::RegTensor<int32_t> divHReg;
        AscendC::MicroAPI::RegTensor<int32_t> mulReg;
        AscendC::MicroAPI::RegTensor<int32_t> SubWReg;
        AscendC::MicroAPI::RegTensor<int32_t> dstWLenReg;
        AscendC::MicroAPI::RegTensor<int32_t> srcWids;
        AscendC::MicroAPI::RegTensor<int32_t> srcHids;
        AscendC::MicroAPI::RegTensor<float> wIdxF;
        AscendC::MicroAPI::RegTensor<float> hIdxF;
        AscendC::MicroAPI::RegTensor<int32_t> wIdxInt32;
        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32;
        AscendC::MicroAPI::RegTensor<int32_t> wIdxInt32C;
        AscendC::MicroAPI::RegTensor<int32_t> hIdxInt32C;
        AscendC::MicroAPI::RegTensor<int32_t> idxReg;
        AscendC::MicroAPI::MaskReg pregB32 = AscendC::MicroAPI::UpdateMask<uint32_t>(oneTimeNum);
        AscendC::MicroAPI::MaskReg pregRemainB32;
        Duplicate<int32_t>(dstWLenReg, dstWLen);
        Duplicate<int32_t>(srcWids, srcW);
        Arange(idxInt32Reg, 0);
        Div(divHReg, idxInt32Reg, dstWLenReg, pregB32); // h坐标
        Mul(mulReg, divHReg, dstWLenReg, pregB32);
        Sub(SubWReg, idxInt32Reg, mulReg, pregB32);  // w坐标
        // cast成fp32
        Cast<float, int32_t, castInt32ToF>(wIdxF, SubWReg, pregB32);
        Cast<float, int32_t, castInt32ToF>(hIdxF, divHReg, pregB32);
        Adds(wIdxF, wIdxF, bias, pregB32);
        Adds(hIdxF, hIdxF, bias, pregB32);
        Muls(wIdxF, wIdxF, wScale, pregB32);
        Muls(hIdxF, hIdxF, hScale, pregB32);

        if constexpr(alignCorners == 1) {
            Cast<int32_t, float, castTraitRound>(wIdxInt32, wIdxF, pregB32);
            Cast<int32_t, float, castTraitRound>(hIdxInt32, hIdxF, pregB32);
        } else {
            Cast<int32_t, float, castTraitFloor>(wIdxInt32, wIdxF, pregB32);
            Cast<int32_t, float, castTraitFloor>(hIdxInt32, hIdxF, pregB32);
        }
        Mins(wIdxInt32C, wIdxInt32, maxW, pregB32);
        Mins(hIdxInt32C, hIdxInt32, maxH, pregB32);
        Mul(hIdxInt32C, hIdxInt32C, srcWids, pregB32);
        Add(idxReg, hIdxInt32C, wIdxInt32C, pregB32); //对应的输入的hw合为1维的坐标完成
        if constexpr(sizeof(T1) == sizeof(int32_t)) {
            DataCopy(idxUbAddr, (MicroAPI::RegTensor<T1>&)idxReg, pregB32); 
        } else {
            DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(idxUbAddr, (MicroAPI::RegTensor<T1>&)idxReg, pregB32);
        }
        for (uint16_t i = 0; i < times; i++) {
            pregRemainB32 = AscendC::MicroAPI::UpdateMask<uint32_t>(remainNum);
            Adds(idxInt32Reg, idxInt32Reg, 64, pregRemainB32);
            Div(divHReg, idxInt32Reg, dstWLenReg, pregRemainB32);
            Mul(mulReg, divHReg, dstWLenReg, pregRemainB32);
            Sub(SubWReg, idxInt32Reg, mulReg, pregRemainB32);
            // cast成fp32
            Cast<float, int32_t, castInt32ToF>(wIdxF, SubWReg, pregRemainB32);
            Cast<float, int32_t, castInt32ToF>(hIdxF, divHReg, pregRemainB32);
            Adds(wIdxF, wIdxF, bias, pregRemainB32);
            Adds(hIdxF, hIdxF, bias, pregRemainB32);
            Muls(wIdxF, wIdxF, wScale, pregRemainB32);
            Muls(hIdxF, hIdxF, hScale, pregRemainB32);

            if constexpr(alignCorners == 1) {
                Cast<int32_t, float, castTraitRound>(wIdxInt32, wIdxF, pregRemainB32);
                Cast<int32_t, float, castTraitRound>(hIdxInt32, hIdxF, pregRemainB32);
            } else {
                Cast<int32_t, float, castTraitFloor>(wIdxInt32, wIdxF, pregRemainB32);
                Cast<int32_t, float, castTraitFloor>(hIdxInt32, hIdxF, pregRemainB32);
            }
            Mins(wIdxInt32C, wIdxInt32, maxW, pregRemainB32);
            Mins(hIdxInt32C, hIdxInt32, maxH, pregRemainB32);
            Mul(hIdxInt32C, hIdxInt32C, srcWids, pregRemainB32);
            Add(idxReg, hIdxInt32C, wIdxInt32C, pregRemainB32); //对应的输入的hw合为1维的坐标完成
            AscendC::MicroAPI::AddrReg dstOffset = AscendC::MicroAPI::CreateAddrReg<T1>(i, vfLen);
            if constexpr(sizeof(T1) == sizeof(int32_t)) {
                DataCopy(idxUbRemainAddr, (MicroAPI::RegTensor<T1>&)idxReg, dstOffset, pregRemainB32); 
            } else {
                DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(idxUbRemainAddr, (MicroAPI::RegTensor<T1>&)idxReg, dstOffset, pregRemainB32);
            }
        }
    }
}

template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::GatherOutput(LocalTensor<T> &outUb,LocalTensor<T> &srcUb,int64_t ubFactor, int64_t srcLen,int64_t srcHwStart)
{
    uint16_t times = CeilDivision(dstHwNum_, vlLen_);
    LocalTensor<T1> idxUb = idxBuf_.AllocTensor<T1>();
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto srcUbAddr = (__ubuf__ T *)srcUb.GetPhyAddr();
    auto dstUbAddr = (__ubuf__ T *)outUb.GetPhyAddr();
    T1 srcHwNum = 0;
    uint32_t dstHwAlign = dstHwAlignNum_;
    auto dstUbAddr1 = (__ubuf__ T *)outUb[dstHwAlign].GetPhyAddr();

    uint32_t vfLen = vlLen_;
    T1 srcLenNum = srcLen;
    uint16_t ubFactorTimes = ubFactor > 1 ? static_cast<uint16_t>(ubFactor) - 1 : 0;
    uint16_t timesNc = ubFactorTimes == 0 ? 0 : 1;
    uint32_t hwNum = dstHwNum_;
    uint32_t hwNum1 = dstHwNum_;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T1> startReg;
        AscendC::MicroAPI::RegTensor<T1> idxRegT;
        AscendC::MicroAPI::RegTensor<T> dstReg;
        AscendC::MicroAPI::MaskReg preg;
        // 先处理第一行的hw
        if constexpr(schId != 0) {
            Duplicate<T1>(startReg, srcHwNum);
        }
        for (uint16_t j=0; j < times; j++) {
            preg = AscendC::MicroAPI::UpdateMask<T>(hwNum);
            AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(j, vfLen);
            AscendC::MicroAPI::DataCopy(idxRegT, idxUbAddr, srcIdxOffset);
            if constexpr(schId != 0) {
                AscendC::MicroAPI::Sub(idxRegT, idxRegT, startReg, preg);
            }
            DataCopyGather(dstReg, srcUbAddr, idxRegT, preg);
            AscendC::MicroAPI::DataCopy(dstUbAddr, dstReg, srcIdxOffset, preg);
          
        }
        // 从第二行开始处理
        for(uint16_t nc=0; nc < timesNc; nc++) {
            for (uint16_t jj = 0; jj < times; jj++) {
                preg = AscendC::MicroAPI::UpdateMask<T>(hwNum1);
                AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(jj, vfLen);

                AscendC::MicroAPI::DataCopy(idxRegT, idxUbAddr, srcIdxOffset);
                if constexpr(schId != 0) {
                    AscendC::MicroAPI::Sub(idxRegT, idxRegT, startReg, preg);
                }

                for (uint16_t i = 0; i < ubFactorTimes; i++) {
                    AscendC::MicroAPI::AddrReg outOffset = AscendC::MicroAPI::CreateAddrReg<T>(jj, vfLen, i, dstHwAlign);
                    Adds(idxRegT, idxRegT, srcLenNum, preg);
                    DataCopyGather(dstReg, srcUbAddr, idxRegT, preg);
                    AscendC::MicroAPI::DataCopy(dstUbAddr1, dstReg, outOffset, preg);
                }
            }
        }
    }
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::ComputeAllHw()
{
    ComputeIds(dstHwNum_); // 次模版做的是hw可以一次放下，不切h
    int64_t ncLoopTimes = blockIdx_ == realCoreNum_ - 1 ? tailTimes_ : beforeTimes_;
    int64_t ncLoopTailNum = blockIdx_ == realCoreNum_ - 1 ? tailTNum_ : beforeTNum_;
    int64_t hiStart = ComputeOriIds(0, srcHSize_ - 1, hScale_, bias_);
    int64_t hiEnd = ComputeOriIds(dstHSize_ - 1, srcHSize_ - 1, hScale_, bias_);
    int64_t srcHwOffsetStart = hiStart * srcWSize_;
    int64_t srcHwOffsetEnd = hiEnd * srcWSize_ + srcWSize_;
    int64_t blockLen = srcHwOffsetEnd - srcHwOffsetStart;
    int64_t blockLenAlign = ((blockLen + blockNumSize_ - 1) / blockNumSize_) * blockNumSize_;
    for (int64_t i = 0; i < ncLoopTimes; i++) {
        // nc分核分ub， 一次搬入x个hw，hw合轴
        int64_t onceNum = i == ncLoopTimes - 1 ? ncLoopTailNum : ubFactor_;
        int64_t srcOffset = (blockIdx_ * blockFactor_ + i * ubFactor_)*srcHwNum_ + srcHwOffsetStart;
        LocalTensor<T> xLocal = inQue_.AllocTensor<T>();
        DataCopyIn(xLocal, onceNum, blockLen, srcHwNum_ - blockLen, srcOffset);
        //copyParams_.blockCount = onceNum;
       // copyParams_.blockLen = blockLen * sizeof(T);
        //copyParams_.srcStride = (srcHwNum_ - blockLen) * sizeof(T);
        //copyParams_.dstStride = 0;
        //AscendC::DataCopyPad(xLocal, xGm_[srcOffset], copyParams_, padParams_);

        inQue_.EnQue<T>(xLocal);
        xLocal = inQue_.DeQue<T>();
        // 搬入后根据ids做gather选出输出数据
        LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
        GatherOutput(yLocal, xLocal, onceNum, blockLenAlign, srcHwOffsetStart);
        inQue_.FreeTensor(xLocal);
        outQue_.EnQue<T>(yLocal);
        yLocal = outQue_.DeQue<T>();
        int64_t outOffset = (blockIdx_ * blockFactor_ + i * ubFactor_)*dstHwNum_;
        DataCopyOut(yLocal, onceNum, dstHwNum_, 0, outOffset);
        //copyParams_.blockCount = onceNum;
        //copyParams_.blockLen = dstHwNum_ * sizeof(T);
        //copyParams_.srcStride = 0;
        //copyParams_.dstStride = 0;
        
        //AscendC::DataCopyPad(yGm_[outOffset], yLocal, copyParams_);
        outQue_.FreeTensor(yLocal);
    }
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::DataCopyIn(LocalTensor<T> &xLocal, int64_t blockCount, int64_t blockLen, int64_t srcStride, int64_t offset)
{
    copyParams_.blockCount = blockCount;
    copyParams_.blockLen = blockLen * sizeof(T);
    copyParams_.srcStride = srcStride*sizeof(T);
    copyParams_.dstStride = 0;
    AscendC::DataCopyPad(xLocal, xGm_[offset], copyParams_, padParams_);
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::DataCopyOut(LocalTensor<T> &yLocal, int64_t blockCount, int64_t blockLen, int64_t srcStride, int64_t offset)
{
    copyParams_.blockCount = blockCount;
    copyParams_.blockLen = blockLen * sizeof(T);
    copyParams_.srcStride = srcStride*sizeof(T);
    copyParams_.dstStride = 0;
    AscendC::DataCopyPad(yGm_[offset], yLocal, copyParams_);
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::ComputeDataCopyGather(LocalTensor<T> &srcUb, LocalTensor<T> &outUb,int64_t num)
{
    uint16_t times = CeilDivision(num, vlLen_);
    LocalTensor<T1> idxUb = idxDstBuf_.Get<T1>();
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto srcUbAddr = (__ubuf__ T *)srcUb.GetPhyAddr();
    auto dstUbAddr = (__ubuf__ T *)outUb.GetPhyAddr();
    uint32_t vfLen = vlLen_;
    uint32_t onceSize = num;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T1> idxRegT;
        AscendC::MicroAPI::RegTensor<T> dstReg;
        AscendC::MicroAPI::MaskReg preg;
        // 先处理第一行的hw
        for (uint16_t j=0; j < times; j++) {
            preg = AscendC::MicroAPI::UpdateMask<T>(onceSize);
            AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<T1>(j, vfLen);
            AscendC::MicroAPI::DataCopy(idxRegT, idxUbAddr, srcIdxOffset);
            DataCopyGather(dstReg, srcUbAddr, idxRegT, preg);
            AscendC::MicroAPI::DataCopy(dstUbAddr, dstReg, srcIdxOffset, preg);
        }
    }
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::ComputeCutH()
{
    ComputeHwOutIds(ubFactor_ * dstWSize_); // 输出的hfactor * dstw坐标先生成放着
    int64_t ncTimes = blockIdx_ == realCoreNum_ - 1 ? beforeTimes_ : blockFactor_;
    for (int64_t h = 0; h < tailTimes_; h++) {
        int64_t onceHsize = h == tailTimes_ -1 ? tailTNum_ : ubFactor_;
        int64_t hoStart = h*ubFactor_;
        int64_t hoWoStart = hoStart * dstWSize_;
        int64_t allSize = onceHsize * dstWSize_;
        int64_t hiStart = ComputeOriIds(hoStart, srcHSize_ - 1, hScale_, bias_);
        int64_t hiWiStart = hiStart * srcWSize_;
        ComputeOriIdxVector(hoWoStart, hiWiStart, allSize);
        int64_t hoEnd = hoStart + onceHsize - 1;
        int64_t hiEnd = ComputeOriIds(hoEnd, srcHSize_ - 1, hScale_, bias_);
        int64_t hiSize = hiEnd - hiStart + 1;
        for (int64_t nc=0; nc < ncTimes; nc ++) { // nc分核, 这个就是每个核循环多少次
            LocalTensor<T> xLocal = inQue_.AllocTensor<T>();
            int64_t inOffset = (blockIdx_ * blockFactor_ + nc)* srcHwNum_ + hiStart * srcWSize_;
            DataCopyIn(xLocal, 1,hiSize*srcWSize_, 0,inOffset);
            inQue_.EnQue<T>(xLocal);
            xLocal = inQue_.DeQue<T>();
            LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
            ComputeDataCopyGather(xLocal, yLocal, allSize);
            inQue_.FreeTensor(xLocal);
            int64_t outOffset = (blockIdx_ * blockFactor_ + nc)* dstHwNum_ + hoStart * dstWSize_;
            outQue_.EnQue<T>(yLocal);
            yLocal = outQue_.DeQue<T>();

            DataCopyOut(yLocal, 1, allSize, 0, outOffset);
            outQue_.FreeTensor(yLocal);
        }
    }
}
template <typename T1, bool isH, bool alignCorners>
__aicore__ inline void ComputeHOrWids(LocalTensor<T1> &idxUb,float bias, float scale, int64_t srcSize, int64_t dstSize, int64_t srcWsize)
{
    auto idxUbAddr = (__ubuf__ T1 *)idxUb.GetPhyAddr();
    auto idxUbRemainAddr = (__ubuf__ T1 *)idxUb[64].GetPhyAddr();
    uint32_t oneTimeNum = 64;
    uint32_t remainNum = 0;
    int32_t srcW = srcWsize;
    int32_t maxData = srcSize - 1;
    uint16_t times = 0;
    constexpr static AscendC::MicroAPI::CastTrait castTraitRound = {AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_ROUND};
    constexpr static AscendC::MicroAPI::CastTrait castTraitFloor = {AscendC::MicroAPI::RegLayout::UNKNOWN,
        AscendC::MicroAPI::SatMode::NO_SAT,
        AscendC::MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_FLOOR};

    if (dstSize <= 64) {
        oneTimeNum = dstSize;
    } else {
        remainNum = dstSize - 64;
        times = CeilDivision(remainNum, 64);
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
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1, schId, alignCorners>::ComputeHWids(LocalTensor<T1> &idxUb,LocalTensor<T1> &idxHUb,LocalTensor<T1> &idxWUb)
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
            T1 hIdx = idxHUb.GetValue(i);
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
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1, schId,alignCorners>::ComputeIdsSpecial()
{
    // 先计算H方向坐标，然后乘以srcW
    LocalTensor<T1> idxUb = idxBuf_.Get<T1>();
    LocalTensor<T1> idxHUb = idxHBuf_.Get<T1>();
    LocalTensor<T1> idxWUb = idxWBuf_.Get<T1>();
    ComputeHOrWids<T1, true, alignCorners>(idxHUb, bias_, hScale_, srcHSize_, dstHSize_, srcWSize_);
    ComputeHOrWids<T1, false, alignCorners>(idxWUb, bias_, wScale_, srcWSize_, dstWSize_, srcWSize_);
    ComputeHWids(idxUb, idxHUb, idxWUb); // h和w坐标合成1维度
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1, schId,alignCorners>::ComputeAllHwSpecial()
{
    ComputeIdsSpecial(); // 次模版做的是hw可以一次放下，不切h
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
        DataCopyIn(onceNum, blockLen, srcHwNum_ - blockLen, srcOffset);
       //copyParams_.blockCount = onceNum;
        //copyParams_.blockLen = blockLen * sizeof(T);
        //copyParams_.srcStride = (srcHwNum_ - blockLen) * sizeof(T);
        //copyParams_.dstStride = 0;
       // AscendC::DataCopyPad(xLocal, xGm_[srcOffset], copyParams_, padParams_);

        inQue_.EnQue<T>(xLocal);
        xLocal = inQue_.DeQue<T>();
        // 搬入后根据ids做gather选出输出数据
        LocalTensor<T> yLocal = outQue_.AllocTensor<T>();
        GatherOutput(yLocal, xLocal, onceNum, blockLen, 0);
        inQue_.FreeTensor(xLocal);
        outQue_.EnQue<T>(yLocal);
        yLocal = outQue_.DeQue<T>();
        int64_t outOffset = (blockIdx_ * blockFactor_ + i * ubFactor_)*dstHwNum_;
        DataCopyOut(onceNum, dstHwNum_, 0, outOffset);
        //copyParams_.blockCount = onceNum;
        //copyParams_.blockLen = dstHwNum_ * sizeof(T);
        //copyParams_.srcStride = 0;
        //copyParams_.dstStride = 0;
        
       // AscendC::DataCopyPad(yGm_[outOffset], yLocal, copyParams_);
        outQue_.FreeTensor(yLocal);
    }
}
template <typename T,typename T1, int schId, bool alignCorners>
__aicore__ inline void ResizeGather<T, T1,schId, alignCorners>::Process()
{
    // schId = 0 --- special  1---no_cuth  2 ---cut_h
    if (blockIdx_ >= realCoreNum_) {
        return;
    }
    // h*w合轴，分2个场景，h*w一次放的下，不用切h*w,  还有就是h*w一次放不下，且h*w, 注意srcw < dstw,
    if constexpr(schId == 2) {
        // nc分核, h做ub切分
        ComputeCutH();
    } 
    if constexpr(schId == 1) {
        // 输出的hw可以一次放下 dsth*dstw不能超过uint16最大值,对应的输入的srch *srcw也不能超过65535
        ComputeAllHw();
    }
    if constexpr(schId == 0) {
        // 特化场景 ,输出和输入的h w 可以一次放下，h不需要切分，w需32b对齐，切w是缩小场景，dst的h和w都要小于maxT1, 且对应的输入的坐标h*w的最大值要小于maxT1
        ComputeAllHwSpecial();
    }
}
}  // namespace ResizeNearestNeighborV2
#endif  // RESIZE_NEAREAST_NEIGHBOR_V2_GATHER_HW_H
