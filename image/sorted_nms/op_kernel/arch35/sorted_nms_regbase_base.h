/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sorted_nms_regbase_base.h
 * \brief sorted_nms regbase base
 */

#ifndef SORTED_NMS_REGBASE_BASE_H_
#define SORTED_NMS_REGBASE_BASE_H_

#include "kernel_operator.h"
#include "kernel_utils.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#include "sorted_nms_tiling_data.h"
#include <cmath>

using namespace AscendC;

namespace SortedNMSOp {
constexpr static int64_t BUFFER_NUM = 1;
constexpr static int64_t INPUT_DIM_NUM = 2;

// sortedNMS
constexpr static int64_t ELEMENT_NUM = 4;
constexpr static int64_t OUTPUT_SHAPE_DIM = 2;
constexpr static int64_t ONE_ELEMENT = 1;

constexpr static int64_t BIT_PER_BYTE = 8;
constexpr static int64_t ALIGNED_NUM_B16 = 16;
constexpr static int64_t ALIGNED_NUM_B32 = 8;
constexpr static int64_t ALIGNED_UB_BYTES = 32;
constexpr static int64_t ALIGNED_GM_BYTES = 512;
constexpr static int32_t INDEX_X1 = 0;
constexpr static int32_t INDEX_Y1 = 1;
constexpr static int32_t INDEX_X2 = 2;
constexpr static int32_t INDEX_Y2 = 3;

constexpr static int32_t THREAD_NUM = 1024;

constexpr static MicroAPI::CastTrait castTraitB16ToB32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename T, bool isBroadcast>
__aicore__ inline void CopyInReg(
    MicroAPI::RegTensor<float>& vregIn, MicroAPI::RegTensor<T>& vregInB16, __ubuf__ T* inAddr, MicroAPI::MaskReg& mask)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        if constexpr (isBroadcast) {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vregIn, inAddr);
        } else {
            MicroAPI::DataCopy<T>(vregIn, inAddr);
        }
    } else {
        if constexpr (isBroadcast) {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B16>(vregInB16, inAddr);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregInB16, inAddr);
        }
        MicroAPI::Cast<float, T, castTraitB16ToB32>(vregIn, vregInB16, mask);
    }
}

template <typename T, bool isBroadcast>
__aicore__ inline void CopyInReg(MicroAPI::RegTensor<float>& vregIn, __ubuf__ T* inAddr, MicroAPI::MaskReg& mask)
{
    if constexpr (isBroadcast) {
        MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vregIn, inAddr);
    } else {
        MicroAPI::DataCopy<T>(vregIn, inAddr);
    }
}

// TODO: 未来__simt_vf__要改成__simt_callee__，现在改了编译过不了
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) void sortBoxesSimtGm2UbVf(
    __gm__ int32_t* indexGm, __gm__ T* xGm, __ubuf__ T* yUb, uint32_t indexGmOffset, uint32_t curBoxesNum,
    uint32_t dstStride, uint32_t magic, uint32_t shift)
{
    // UB内的数据是重排后的矩阵再转置后得到的，类似先做了一遍sortedBoxes，然后再nddma搬入，所以dstStrid = curBoxesNum + padNum
    uint32_t totalCount = curBoxesNum * ELEMENT_NUM;
    for (uint32_t localIdx = Simt::GetThreadIdx(); localIdx < totalCount; localIdx += Simt::GetThreadNum()) {
        // 这里magic和shift要单独使用GetUintDivMagicAndShift计算，magic->curBoxesNum
        uint32_t dstRowIdx = Simt::UintDiv(localIdx, magic, shift);
        uint32_t dstColIdx = localIdx - dstRowIdx * curBoxesNum;
        uint32_t srcRowIdx = indexGm[indexGmOffset + dstColIdx];
        uint32_t srcGlobalIdx = srcRowIdx * ELEMENT_NUM + dstRowIdx;
        uint32_t dstLocalIdx = dstRowIdx * dstStride + dstColIdx;
        yUb[dstLocalIdx] = xGm[srcGlobalIdx];
    }
}

/* 另一种SIMT方案：将重排后的boxes写入workspace暂存，然后利用nddma接口读进ub */
// template<typename T>
// __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) void sortBoxesSimtVF( 
//     __gm__ int32_t* indexGm,  __gm__ T* xGm, __gm__ T* yGm,
//     uint32_t coreOffset, uint32_t curBoxesNum, uint32_t magic, uint32_t shift
// ){
//     for(uint32_t localIdx = Simt::GetThreadIdx(); localIdx < curBoxesNum; localIdx += Simt::GetThreadNum()){
//         uint32_t dstGlobalIdx = localIdx + coreOffset;
//         uint32_t originRowIdx = Simt::UintDiv(dstGlobalIdx, magic, shift);     // 这里magic和shift要单独使用GetUintDivMagicAndShift计算
//         uint32_t originColIdx = dstGlobalIdx - originRowIdx * ELEMENT_NUM;
//         uint32_t srcRowIdx = indexGm[originRowIdx];
//         uint32_t srcGlobalIdx = srcRowIdx * ELEMENT_NUM + originColIdx;
//         yGm[dstGlobalIdx] = xGm[srcGlobalIdx];
//     }
// }

// sortedNMS
template <typename T, typename sortedScoresT>
class SortedNMSRegbase {
public:
    __aicore__ inline SortedNMSRegbase(TPipe* pipeIn)
    {
        pipe_ = pipeIn;
    }
    __aicore__ inline void Init(
        GM_ADDR boxes, GM_ADDR sortedScores, GM_ADDR inputIndices, GM_ADDR maxOutputSize, GM_ADDR iouThreshold,
        GM_ADDR scoreThreshold, GM_ADDR selectedIndices, GM_ADDR selectedIndicesShape, GM_ADDR workspace,
        const SortedNMSTilingData& tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void UpdateBoxesNum();
    __aicore__ inline void PreProcess();
    __aicore__ inline void PostProcess();
    __aicore__ inline void PreInitUB();
    __aicore__ inline void InitUB();
    __aicore__ inline void ReInitUB();
    __aicore__ inline void CopyInScores(int64_t groupIdx, int32_t curCount);
    __aicore__ inline void CopyIn(int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount);
    __aicore__ inline void ComputeMask(int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount);
    __aicore__ inline void ComputeRefArea(__ubuf__ T* refLocalAddr, __ubuf__ float* refAreaAddr, int32_t refCount);
    __aicore__ inline void CalcIntersection(
        MicroAPI::MaskReg& pregIou, MicroAPI::RegTensor<float>& sumArea, MicroAPI::RegTensor<float>& vregZeros,
        MicroAPI::RegTensor<float>& refX1, MicroAPI::RegTensor<float>& refY1, MicroAPI::RegTensor<float>& refX2,
        MicroAPI::RegTensor<float>& refY2, MicroAPI::RegTensor<float>& dstX1, MicroAPI::RegTensor<float>& dstY1,
        MicroAPI::RegTensor<float>& dstX2, MicroAPI::RegTensor<float>& dstY2, MicroAPI::MaskReg& preg);
    template <bool dstIsOddBlock>
    __aicore__ inline void ComputeMaskVf(
        __ubuf__ T* refLocalAddr, __ubuf__ T* dstLocalAddr, __ubuf__ float* refAreaAddr, __ubuf__ int32_t* maskUbAddr,
        int32_t refCount, int32_t dstCount);
    template <bool isDiagonal>
    __aicore__ inline void CopyOut(
        int64_t dstGroupIdx, int32_t dstCount, int32_t curOutputCount, int32_t& totalOutputCount,
        int32_t& preTotalOutputCount);
    __aicore__ inline void CopyOutMask(int64_t refGroupIdx, int64_t dstGroupIdx, int64_t blockIdx, int32_t refCount);
    template <bool isDiagonal>
    __aicore__ inline void CopyInMask(
        int64_t blockIdx, int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount);
    template <bool isDiagonal>
    __aicore__ inline void ComputeNMS(
        int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount, int32_t& curOutputCount);
    __aicore__ inline int32_t ComputeNMSForDiagonal(
        __ubuf__ uint8_t* dstMaskAddr, __ubuf__ int32_t* maskUbAddr, __ubuf__ int32_t* inputIndicesUbAddr,
        __ubuf__ int32_t* selectedIndicesUbAddr, int32_t dstCount);
    __aicore__ inline void ComputeNMSForNormal(
        __ubuf__ uint8_t* refMaskAddr, __ubuf__ uint8_t* dstMaskAddr, __ubuf__ int32_t* maskUbAddr, int32_t refCount,
        int32_t dstCount);

    __aicore__ inline void ParseTilingData(const SortedNMSTilingData& tilingData)
    {
        boxesNum_ = tilingData.boxesNum;
        blockNum_ = tilingData.blockNum;
        groupSize_ = tilingData.groupSize;
        vectorCoreNum_ = tilingData.vectorCoreNum;
        bytesPerBlock_ = tilingData.bytesPerBlock;
        offset_ = tilingData.offset;
    };

private:
    TPipe* pipe_;

    // sorted_NMS
    // 暂时只计算iou < iou_threhsold的掩码矩阵
    TQue<QuePosition::VECIN, BUFFER_NUM> refBoxesQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> dstBoxesQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> refAreaQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputIndicesQueIn_;
    TQue<QuePosition::VECIN, BUFFER_NUM> sortedScoresQueIn_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> maskQueOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> selectedIndicesQueOut_;

    // phase two queues
    TQue<QuePosition::VECIN, BUFFER_NUM> maskQueIn_;
    TQue<QuePosition::VECIN, BUFFER_NUM> refSelMaskQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> dstSelMaskQueIn_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dstSelMaskQueOut_;

    // sortedNMS
    GlobalTensor<T> boxesGm_;
    GlobalTensor<sortedScoresT> sortedScoresGm_;
    GlobalTensor<int32_t> inputIndicesGm_;
    GlobalTensor<int32_t> inputIndicesShapeGm_;
    GlobalTensor<int32_t> maxOutputSizeGm_;
    GlobalTensor<T> iouThresholdGm_;
    GlobalTensor<sortedScoresT> scoreThresholdGm_;
    GlobalTensor<int32_t> selectedIndicesGm_;
    GlobalTensor<uint8_t> selectedMaskGm_;
    GlobalTensor<int32_t> tempMaskGm_;
    GlobalTensor<int32_t> tempElementCountGm_;

    int32_t alignNum_ = 0;

    int64_t blockIdx_ = 0;
    int64_t boxesNum_ = 0;
    int64_t vectorCoreNum_ = 0;

    int64_t groupSize_ = 0;
    int64_t tailGroupSize_ = 0;
    int64_t groupNum_ = 0;

    int64_t blockNum_ = 0;
    int64_t headCoreNum_ = 0;
    int64_t blockPerHead_ = 0;

    // sortedNMS
    int32_t maxOutputSize_ = 0;
    float iouThreshold_ = 0.0f;
    float scoreThreshold_ = 0.0f;
    int32_t offset_ = 0;

    int64_t curCoreProcessNum_ = 0;
    int64_t blockStart_ = 0;
    int64_t bytesPerBlock_ = 0;
};
} // namespace SortedNMSOp
#endif // SORTED_NMS_REGBASE_BASE_H_