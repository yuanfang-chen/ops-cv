/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
// constexpr static float EnlargementFactor = 10.0f;

constexpr static int64_t BIT_PER_BYTE = 8;
constexpr static int64_t ALIGNED_NUM_B16 = 16;
constexpr static int64_t ALIGNED_NUM_B32 = 8;
constexpr static int64_t ALIGNED_UB_BYTES = 32;
constexpr static int32_t INDEX_X1 = 0;
constexpr static int32_t INDEX_Y1 = 1;
constexpr static int32_t INDEX_X2 = 2;
constexpr static int32_t INDEX_Y2 = 3;
static constexpr MultiCopyConfig copyConfig = { false, 0, 0, false };

constexpr static int32_t THREAD_NUM = 1024;

constexpr static MicroAPI::CastTrait castTraitB16ToB32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
    MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename T, bool isBroadcast>
__aicore__ inline void CopyInReg(MicroAPI::RegTensor<float>& vregIn, MicroAPI::RegTensor<T>& vregInB16, __ubuf__ T* inAddr, MicroAPI::MaskReg& mask)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        if constexpr(isBroadcast) {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vregIn, inAddr);
        } else {
            MicroAPI::DataCopy<T>(vregIn, inAddr);
        }
    } else {
        if constexpr(isBroadcast) {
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
    if constexpr(isBroadcast) {
        MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vregIn, inAddr);
    } else {
        MicroAPI::DataCopy<T>(vregIn, inAddr);
    }
}

template<typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) void sortBoxesSimtVF( 
    __gm__ int32_t* indexGm,  __gm__ T* xGm, __gm__ T* yGm,
    uint32_t coreOffset, uint32_t curBoxesNum, uint32_t magic, uint32_t shift
){
    for(uint32_t localIdx = Simt::GetThreadIdx(); localIdx < curBoxesNum; localIdx += Simt::GetThreadNum()){
        uint32_t dstGlobalIdx = localIdx + coreOffset;
        uint32_t originRowIdx = Simt::UintDiv(dstGlobalIdx, magic, shift);     // 这里magic和shift要单独使用GetUintDivMagicAndShift计算
        uint32_t originColIdx = dstGlobalIdx - originRowIdx * ELEMENT_NUM;
        uint32_t srcRowIdx = indexGm[originRowIdx];
        uint32_t srcGlobalIdx = srcRowIdx * ELEMENT_NUM + originColIdx;
        yGm[dstGlobalIdx] = xGm[srcGlobalIdx];
    }
}

// sortedNMS
template<typename T, typename sortedScoresT>
class SortedNMSRegbase {
public:
    __aicore__ inline SortedNMSRegbase(TPipe *pipeIn)
    {
        pipe_ = pipeIn;
    }
    __aicore__ inline void Init(
        GM_ADDR boxes, GM_ADDR sortedScores, GM_ADDR inputIndices, GM_ADDR maxOutputSize, GM_ADDR iouThreshold, 
        GM_ADDR scoreThreshold, GM_ADDR selectedIndices, GM_ADDR selectedIndicesShape, GM_ADDR workspace, const SortedNMSTilingData &tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void UpdateBoxesNum();
    __aicore__ inline void SortAllBoxesByIndex();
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
    template<bool dstIsOddBlock>
    __aicore__ inline void ComputeMaskVf(
        __ubuf__ T* refLocalAddr, __ubuf__ T* dstLocalAddr, __ubuf__ float* refAreaAddr,
        __ubuf__ int32_t* maskUbAddr, int32_t refCount, int32_t dstCount);
    template<bool isDiagonal>
    __aicore__ inline void CopyOut(int64_t dstGroupIdx, int32_t dstCount, int32_t curOutputCount, int32_t &totalOutputCount, int32_t &preTotalOutputCount);
    __aicore__ inline void CopyOutMask(int64_t refGroupIdx, int64_t dstGroupIdx, int64_t blockIdx, int32_t refCount);
    template<bool isDiagonal>
    __aicore__ inline void CopyInMask(
        int64_t blockIdx, int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount);
    template<bool isDiagonal>
    __aicore__ inline void ComputeNMS(
        int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount, int32_t &curOutputCount);
    __aicore__ inline int32_t ComputeNMSForDiagonal(
        __ubuf__ uint8_t* dstMaskAddr, __ubuf__ int32_t* maskUbAddr, __ubuf__ int32_t* inputIndicesUbAddr,
        __ubuf__ int32_t* selectedIndicesUbAddr, int32_t dstCount);
    __aicore__ inline void ComputeNMSForNormal(
        __ubuf__ uint8_t* refMaskAddr, __ubuf__ uint8_t* dstMaskAddr, 
        __ubuf__ int32_t* maskUbAddr, int32_t refCount, int32_t dstCount);
    
    __aicore__ inline void ParseTilingData(const SortedNMSTilingData &tilingData) {
        boxesNum_ = tilingData.boxesNum;
        usedCoreNum_ = tilingData.usedCoreNum;
        groupSize_ = tilingData.groupSize;
        vectorCoreNum_ = tilingData.vectorCoreNum;
        offset_ = tilingData.offset;
        selectedMaskGmBytes_ = tilingData.selectedMaskGmBytes;
        iouMaskGmBytes_ = tilingData.iouMaskGmBytes;
        sortedBoxesGmBytes_ = tilingData.sortedBoxesGmBytes;
        tailGroupSize_ = boxesNum_ - (groupNum_ - 1) * groupSize_;
        bytesPerBlock_ = groupSize_ * groupSize_ / BIT_PER_BYTE;
        alignedElementsPerRow_ = Ops::Base::CeilAlign(ELEMENT_NUM, static_cast<int64_t>(ALIGNED_UB_BYTES / sizeof(T)));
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
    GlobalTensor<T> sortedBoxesGm_;
    GlobalTensor<sortedScoresT> sortedScoresGm_;
    GlobalTensor<int32_t> inputIndicesGm_;
    GlobalTensor<int32_t> inputIndicesShapeGm_;
    GlobalTensor<int32_t> maxOutputSizeGm_;
    GlobalTensor<T> iouThresholdGm_;
    GlobalTensor<sortedScoresT> scoreThresholdGm_;
    GlobalTensor<int32_t> selectedIndicesGm_;
    GlobalTensor<uint8_t> selectedMaskGm_;
    GlobalTensor<int32_t> tempMaskGm_;

    GM_ADDR boxesGmAddr_;
    GM_ADDR sortedScoresGmAddr_;
    GM_ADDR inputIndicesGmAddr_;
    GM_ADDR maxOutputSizeGmAddr_;
    GM_ADDR iouThresholdGmAddr_;
    GM_ADDR scoreThresholdGmAddr_;
    GM_ADDR selectedIndicesGmAddr_;
    GM_ADDR workspaceGmAddr_;
    int32_t alignNum_ = 0;
    int64_t alignedElementsPerRow_ = 0;

    int64_t blockIdx_ = 0;
    int64_t boxesNum_ = 0;
    int64_t usedCoreNum_ = 0;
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
    // float iouCompareEnlarged_ = 0.0f;
    float scoreThreshold_ = 0.0f;
    int32_t offset_ = 0; 

    int64_t curCoreProcessNum_ = 0;
    int64_t blockStart_ = 0;
    int64_t bytesPerBlock_ = 0;

    int64_t selectedMaskGmBytes_ = 0;     // 存uint8类型的selecedMask所需的字节数，会有冗余，按最大可能需要的字节数计算
    int64_t iouMaskGmBytes_ = 0;          // 存压缩后的iouMask矩阵所需的总字节数
    int64_t sortedBoxesGmBytes_ = 0;      // 存按index重新排列后的boxes所需的字节数
};

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::Init(
    GM_ADDR boxes, GM_ADDR sortedScores, GM_ADDR inputIndices, GM_ADDR maxOutputSize, GM_ADDR iouThreshold, 
    GM_ADDR scoreThreshold, GM_ADDR selectedIndices, GM_ADDR selectedIndicesShape, GM_ADDR workspace, const SortedNMSTilingData &tilingData)
{
    
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    if constexpr(sizeof(T) == sizeof(float)) {
        alignNum_ = ALIGNED_NUM_B32;
    } else {
        alignNum_ = ALIGNED_NUM_B16;
    }

    // sortedNMS
    boxesGm_.SetGlobalBuffer((__gm__ T*)boxes, boxesNum_ * ELEMENT_NUM);
    sortedScoresGm_.SetGlobalBuffer((__gm__ sortedScoresT*)sortedScores, boxesNum_);
    inputIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)inputIndices, boxesNum_);
    inputIndicesShapeGm_.SetGlobalBuffer((__gm__ int32_t*)selectedIndicesShape, OUTPUT_SHAPE_DIM);
    maxOutputSizeGm_.SetGlobalBuffer((__gm__ int32_t*)maxOutputSize);
    iouThresholdGm_.SetGlobalBuffer((__gm__ T*)iouThreshold);
    scoreThresholdGm_.SetGlobalBuffer((__gm__ sortedScoresT*)scoreThreshold);
    maxOutputSize_ = maxOutputSizeGm_.GetValue(0);
    selectedIndicesGm_.SetGlobalBuffer((__gm__ int32_t*)selectedIndices, maxOutputSize_);
    selectedMaskGm_.SetGlobalBuffer((__gm__ uint8_t*)workspace, boxesNum_);   
    tempMaskGm_.SetGlobalBuffer((__gm__ int32_t*)(workspace + selectedMaskGmBytes_), iouMaskGmBytes_ / sizeof(int32_t));
    sortedBoxesGm_.SetGlobalBuffer((__gm__ T*)(workspace + selectedMaskGmBytes_ + iouMaskGmBytes_), sortedBoxesGmBytes_ / sizeof(T));

    iouThreshold_ = static_cast<float>(iouThresholdGm_.GetValue(0));
    // iouCompareEnlarged_ = iouThreshold_ + EnlargementFactor;
    scoreThreshold_ = static_cast<float>(scoreThresholdGm_.GetValue(0));
};

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::InitUB()
{
    // sortedNMS
    if (blockIdx_ >= usedCoreNum_) return;
    pipe_->Reset();
    pipe_->InitBuffer(refBoxesQue_, BUFFER_NUM, groupSize_ * sizeof(T) * ELEMENT_NUM);
    pipe_->InitBuffer(dstBoxesQue_, BUFFER_NUM, groupSize_ * sizeof(T) * ELEMENT_NUM);
    pipe_->InitBuffer(refAreaQue_, BUFFER_NUM, groupSize_ * sizeof(float));
    pipe_->InitBuffer(maskQueOut_, BUFFER_NUM, bytesPerBlock_);
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::ReInitUB()
{
    // sortedNMS
    pipe_->Reset();
    pipe_->InitBuffer(maskQueIn_, BUFFER_NUM, bytesPerBlock_);
    pipe_->InitBuffer(refSelMaskQue_, BUFFER_NUM, groupSize_ * sizeof(uint8_t));
    pipe_->InitBuffer(dstSelMaskQueIn_, BUFFER_NUM, groupSize_ * sizeof(uint8_t));
    pipe_->InitBuffer(dstSelMaskQueOut_, BUFFER_NUM, groupSize_ * sizeof(uint8_t));
    pipe_->InitBuffer(inputIndicesQueIn_, BUFFER_NUM, groupSize_ * sizeof(int32_t));
    pipe_->InitBuffer(selectedIndicesQueOut_, BUFFER_NUM, groupSize_ * sizeof(int32_t));
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::Process()
{
    // sort boxes
    SortAllBoxesByIndex();
    UpdateBoxesNum();
    if (boxesNum_ <= 0 || maxOutputSize_ <=0) {
        return;
    }
    InitUB();
    PreProcess();

    SyncAll<true>();
    ReInitUB();
    PostProcess();
};

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::UpdateBoxesNum()
{
    // selected the windows that are greater than scoresthreshold
    if(blockIdx_ == 0) {
        pipe_->InitBuffer(sortedScoresQueIn_, BUFFER_NUM, boxesNum_ * sizeof(sortedScoresT));
        LocalTensor<sortedScoresT> sortedScoresUb = sortedScoresQueIn_.AllocTensor<sortedScoresT>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(boxesNum_ * sizeof(sortedScoresT)), 0, 0, 0};
        DataCopyPadExtParams<sortedScoresT> padParams{false, 0, 0, 0};
        DataCopyPad<sortedScoresT>(sortedScoresUb, sortedScoresGm_[0], copyParams, padParams);
        sortedScoresQueIn_.EnQue(sortedScoresUb);

        sortedScoresUb = sortedScoresQueIn_.DeQue<sortedScoresT>();
        int32_t leftIndex = 0;
        int32_t rightIndex = boxesNum_ - 1;
        int32_t boxesIndex = -1;

        int32_t eventIdMTE2ToS = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2ToS);
        while (leftIndex <= rightIndex) {
            int32_t midIndex = leftIndex + (rightIndex - leftIndex) / 2;
            if (static_cast<float>(sortedScoresUb.GetValue(midIndex)) > scoreThreshold_) {
                boxesIndex = midIndex;
                leftIndex = midIndex + 1;
            } else {
                rightIndex = midIndex - 1;
            }
        }
        boxesNum_ = boxesIndex + 1;
        sortedScoresQueIn_.FreeTensor(sortedScoresUb);
        tempMaskGm_.SetValue(0, boxesNum_);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(tempMaskGm_);
    } 

    SyncAll<true>();
    if (blockIdx_ >= usedCoreNum_) return;
    if (blockIdx_ > 0) {
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(tempMaskGm_);
        boxesNum_ = static_cast<int64_t>(tempMaskGm_.GetValue(0));
    }

    if (boxesNum_ > 0) {
        // update param
        groupNum_ = (boxesNum_ + groupSize_ - 1) / groupSize_;
        blockNum_ = groupNum_ * (groupNum_ + 1) / 2;
        usedCoreNum_ = blockNum_ > vectorCoreNum_ ? vectorCoreNum_ : blockNum_;
        headCoreNum_ = blockNum_ % usedCoreNum_;
        headCoreNum_ = headCoreNum_ == 0 ? usedCoreNum_ : headCoreNum_;
        blockPerHead_ = (blockNum_ + usedCoreNum_ - 1) / usedCoreNum_;
        tailGroupSize_ = boxesNum_ - (groupNum_ - 1) * groupSize_;
    }
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::SortAllBoxesByIndex()
{
    uint32_t magic = 0;
    uint32_t shift = 0;
    SyncAll<true>();
    GetUintDivMagicAndShift(magic, shift, static_cast<uint32_t>(ELEMENT_NUM));
    int64_t headBlockCount = Ops::Base::CeilDiv(boxesNum_ * ELEMENT_NUM, usedCoreNum_);
    int64_t tailBlockCount = headBlockCount - 1;
    int64_t headCoreNum = boxesNum_ * ELEMENT_NUM - tailBlockCount * usedCoreNum_;
    int64_t coreBlockStart = blockIdx_ < headCoreNum ?
            blockIdx_ * headBlockCount: headCoreNum * headBlockCount + (blockIdx_ - headCoreNum) * tailBlockCount;
    int64_t curBlockSize = blockIdx_ < headCoreNum ? headBlockCount: tailBlockCount;
    Simt::VF_CALL<sortBoxesSimtVF<T>>(
        Simt::Dim3(THREAD_NUM),
        (__gm__ int32_t*)inputIndicesGm_.GetPhyAddr(), (__gm__ T*)boxesGm_.GetPhyAddr(), (__gm__ T*)sortedBoxesGm_.GetPhyAddr(),
        (uint32_t)coreBlockStart, (uint32_t)curBlockSize, magic, shift
    );
    SyncAll<true>();
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::PreProcess()
{
    if (blockIdx_ >= usedCoreNum_) return;
    // calculate iou masks and copyout, only upper triangle part of the iou matrix will be calculated
    curCoreProcessNum_ = blockIdx_ < headCoreNum_ ? blockPerHead_ : blockPerHead_ - 1;
    blockStart_ = blockIdx_ < headCoreNum_ ? 
        (blockPerHead_ * blockIdx_) : (blockPerHead_ * headCoreNum_ + (blockIdx_ - headCoreNum_) * (blockPerHead_ - 1));

    // block idx will be calculated in row-major order
    int64_t rowBlockIdx = 0;                    // row-wise block index
    int64_t colBlockIdx = 0;                    // col-wise block index
    int64_t preBlock = 0;
    for (int64_t i = 0; i < groupNum_; i++) {
        if (preBlock + groupNum_ - i > blockStart_) {
            colBlockIdx = i;
            rowBlockIdx = blockStart_ - preBlock + i;
            break;
        }
        preBlock += (groupNum_ - i);
    }
    for (int64_t idx = blockStart_; idx < blockStart_ + curCoreProcessNum_; idx++) {    // 逐个处理当前核心上的数据块
        // reference blocks are in col-wise direction, destination blocks are in row-wise direction
        bool isLastRowBlock = (rowBlockIdx + 1 == groupNum_);
        int32_t refCount = colBlockIdx + 1 == groupNum_ ? tailGroupSize_ : groupSize_;
        int32_t dstCount = rowBlockIdx + 1 == groupNum_ ? tailGroupSize_ : groupSize_;
        CopyIn(colBlockIdx, rowBlockIdx, refCount, dstCount);   // 拷贝ref和dst bounding box，然后分别存在各自的UB空间
        ComputeMask(colBlockIdx, rowBlockIdx, refCount, dstCount);
        CopyOutMask(colBlockIdx, rowBlockIdx, idx, refCount);
        if (isLastRowBlock) {
            colBlockIdx += 1;
            rowBlockIdx = colBlockIdx;
        } else {
            rowBlockIdx += 1;
        }
    }
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::PostProcess()
{
    int32_t totalOutputCount = 0;
    int32_t preTotalOutputCount = 0;
    for (int64_t rowIdx = 0; rowIdx < groupNum_; rowIdx++) {
        if(rowIdx != 0 && blockIdx_ != 0) {
            // 跳过第一次未初始化的GM数据
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(tempMaskGm_);
            totalOutputCount = tempMaskGm_.GetValue(0);
        }
        SyncAll<true>();
        if(totalOutputCount >= maxOutputSize_) break;
        int64_t remainGroups = groupNum_ - 1 - rowIdx;
        int64_t headCount = Ops::Base::CeilDiv(remainGroups, usedCoreNum_);
        int64_t tailCount = headCount - 1;
        int64_t headCoreNum = remainGroups - tailCount * usedCoreNum_;
        int32_t curOutputCount = 0;

        // 对角线块计算
        // 对角线编号是一个等差数列倒序相加的结果，所以计算公式等于：（首项 + 末项）* 项数 / 2
        // 这里首项是groupNum_，末项是groupNum_ - rowIdx + 1，项数是rowIdx
        int64_t maskIdx = rowIdx * (2 * groupNum_ + 1 - rowIdx) / 2;
        if (blockIdx_ == 0) {
            int32_t count = rowIdx + 1 == groupNum_ ? tailGroupSize_ : groupSize_;
            CopyInMask<true>(maskIdx, rowIdx, rowIdx, count, count);    
            ComputeNMS<true>(rowIdx, rowIdx, count, count, curOutputCount);
            // 对于sorted_nms来说，需要额外补充gather操作得到selected_indices，对角块算完直接输出
            CopyOut<true>(rowIdx, count, curOutputCount, totalOutputCount, preTotalOutputCount);  
            tempMaskGm_.SetValue(0, totalOutputCount);
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(tempMaskGm_);
        }
        SyncAll<true>();

        // 非对角线块计算，每一行重新分核
        int64_t colLoopNum = blockIdx_ < headCoreNum ? headCount : tailCount;
        int64_t colBlockStart = blockIdx_ < headCoreNum ?
            blockIdx_ * headCount + rowIdx + 1 :
            headCoreNum * headCount + (blockIdx_ - headCoreNum) * tailCount + rowIdx + 1 ;

        for (int64_t k = 0; k < colLoopNum; k++) {
            int64_t curColIdx = colBlockStart + k;
            int64_t curMaskIdx = maskIdx + curColIdx - rowIdx;
            int32_t refCount = rowIdx + 1 == groupNum_ ? tailGroupSize_ : groupSize_;
            int32_t dstCount = curColIdx + 1 == groupNum_ ? tailGroupSize_ : groupSize_;
            CopyInMask<false>(curMaskIdx, rowIdx, curColIdx, refCount, dstCount);
            ComputeNMS<false>(rowIdx, curColIdx, refCount, dstCount, curOutputCount);
            CopyOut<false>(curColIdx, dstCount, curOutputCount, totalOutputCount, preTotalOutputCount);
        }
        SyncAll<true>();
    }
    if (blockIdx_ == 0) {
        int64_t finalShape = totalOutputCount >= maxOutputSize_ ? maxOutputSize_ : totalOutputCount;
        inputIndicesShapeGm_.SetValue(0, 1);
        inputIndicesShapeGm_.SetValue(1, finalShape);
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(inputIndicesShapeGm_);
    }
}


template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::CopyIn(
    int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount)
{
    LocalTensor<T> refBoxesUb = refBoxesQue_.AllocTensor<T>();
    LocalTensor<T> dstBoxesUb = dstBoxesQue_.AllocTensor<T>();
    uint64_t refOffset = groupSize_ * refGroupIdx * ELEMENT_NUM;
    uint64_t dstOffset = groupSize_ * dstGroupIdx * ELEMENT_NUM;
    uint8_t refPadNum = static_cast<uint8_t>(Ops::Base::CeilAlign(refCount, alignNum_) - refCount);
    uint8_t dstPadNum = static_cast<uint8_t>(Ops::Base::CeilAlign(dstCount, alignNum_) - dstCount);

    MultiCopyLoopInfo<INPUT_DIM_NUM> refLoopInfo;
    refLoopInfo.loopSrcStride[0] = 1;
    refLoopInfo.loopSrcStride[1] = ELEMENT_NUM;
    refLoopInfo.loopDstStride[0] = refCount + refPadNum;
    refLoopInfo.loopDstStride[1] = 1;
    refLoopInfo.loopSize[0] = ELEMENT_NUM;
    refLoopInfo.loopSize[1] = refCount;
    refLoopInfo.loopRpSize[0] = refPadNum;
    refLoopInfo.loopRpSize[1] = 0;
    MultiCopyParams<T, INPUT_DIM_NUM> refParams{refLoopInfo, 0};

    MultiCopyLoopInfo<INPUT_DIM_NUM> dstLoopInfo;
    dstLoopInfo.loopSrcStride[0] = 1;
    dstLoopInfo.loopSrcStride[1] = ELEMENT_NUM;
    dstLoopInfo.loopDstStride[0] = dstCount + dstPadNum;
    dstLoopInfo.loopDstStride[1] = 1;
    dstLoopInfo.loopSize[0] = ELEMENT_NUM;
    dstLoopInfo.loopSize[1] = dstCount;
    dstLoopInfo.loopRpSize[0] = dstPadNum;
    dstLoopInfo.loopRpSize[1] = 0;
    MultiCopyParams<T, INPUT_DIM_NUM> dstParams{dstLoopInfo, 0};

    // sortedNMS
    DataCopy<T, INPUT_DIM_NUM, copyConfig>(refBoxesUb, sortedBoxesGm_[refOffset], refParams);
    DataCopy<T, INPUT_DIM_NUM, copyConfig>(dstBoxesUb, sortedBoxesGm_[dstOffset], dstParams);

    refBoxesQue_.EnQue(refBoxesUb);
    dstBoxesQue_.EnQue(dstBoxesUb);
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::ComputeMask(
    int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount)
{
    LocalTensor<T> refBoxesUb = refBoxesQue_.DeQue<T>();
    LocalTensor<T> dstBoxesUb = dstBoxesQue_.DeQue<T>();
    LocalTensor<float> refAreaUb = refAreaQue_.AllocTensor<float>();
    LocalTensor<int32_t> maskUb = maskQueOut_.AllocTensor<int32_t>();
    
    __ubuf__ T* refLocalAddr = (__ubuf__ T*)refBoxesUb.GetPhyAddr();
    __ubuf__ T* dstLocalAddr = (__ubuf__ T*)dstBoxesUb.GetPhyAddr();
    __ubuf__ float* refAreaAddr = (__ubuf__ float*)refAreaUb.GetPhyAddr();
    __ubuf__ int32_t* maskUbAddr = (__ubuf__ int32_t*)maskUb.GetPhyAddr();
    ComputeRefArea(refLocalAddr, refAreaAddr, refCount);    // 计算当前group内的ref bounding box面积，存到refAreaAddr
    refAreaQue_.EnQue(refAreaUb);
    refAreaUb = refAreaQue_.DeQue<float>();
    refAreaAddr = (__ubuf__ float*)refAreaUb.GetPhyAddr();

    int32_t vlLoopNum = Ops::Base::CeilDiv(dstCount, 64);
    if (vlLoopNum % 2 == 0) {
        ComputeMaskVf<false>(refLocalAddr, dstLocalAddr, refAreaAddr, maskUbAddr, refCount, dstCount);
    } else {
        ComputeMaskVf<true>(refLocalAddr, dstLocalAddr, refAreaAddr, maskUbAddr, refCount, dstCount);
    }
    maskQueOut_.EnQue(maskUb);
    refBoxesQue_.FreeTensor(refBoxesUb);
    dstBoxesQue_.FreeTensor(dstBoxesUb);
    refAreaQue_.FreeTensor(refAreaUb);
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::CopyOutMask(int64_t refGroupIdx, int64_t dstGroupIdx, int64_t blockIdx, int32_t refCount)
{
    // 搬出iou_mask
    LocalTensor<int32_t> maskUb = maskQueOut_.DeQue<int32_t>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(groupSize_), static_cast<uint32_t>(groupSize_ / BIT_PER_BYTE), 0, 0, 0};
    DataCopyPad<int32_t>(tempMaskGm_[blockIdx * bytesPerBlock_ / sizeof(int32_t)], maskUb, copyParams);
    maskQueOut_.FreeTensor(maskUb);
}

template<typename T, typename sortedScoresT>
template<bool isDiagonal>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::CopyOut(int64_t dstGroupIdx, int32_t dstCount, 
    int32_t curOutputCount, int32_t &totalOutputCount, int32_t &preTotalOutputCount)
{
    LocalTensor<uint8_t> dstSelMask = dstSelMaskQueOut_.DeQue<uint8_t>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(dstCount * sizeof(uint8_t)), 0, 0, 0};
    DataCopyPad<uint8_t>(selectedMaskGm_[dstGroupIdx * groupSize_], dstSelMask, copyParams);
    dstSelMaskQueOut_.FreeTensor(dstSelMask);

    if(isDiagonal) {
        // sortedNMS    todo：gm地址偏移和datacopy参数
        int32_t actualOutputCount = maxOutputSize_ - totalOutputCount >= curOutputCount? curOutputCount : maxOutputSize_ - totalOutputCount;
        preTotalOutputCount = totalOutputCount;
        totalOutputCount += actualOutputCount;
        LocalTensor<int32_t> selectedIndicesOut = selectedIndicesQueOut_.DeQue<int32_t>();
        DataCopyExtParams copyParamsIndices{static_cast<uint16_t>(1), static_cast<uint32_t>(actualOutputCount * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad<int32_t>(selectedIndicesGm_[preTotalOutputCount], selectedIndicesOut, copyParamsIndices);
        selectedIndicesQueOut_.FreeTensor(selectedIndicesOut); 
    }
}

template<typename T, typename sortedScoresT>
template<bool isDiagonal>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::CopyInMask(
    int64_t blockIdx, int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount)
{
    // 拷贝PreProcess获得的局部mask结果（bytesPerBlock个元素）
    LocalTensor<int32_t> maskUb = maskQueIn_.AllocTensor<int32_t>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(groupSize_), static_cast<uint32_t>(groupSize_ / BIT_PER_BYTE), 0, 0, 0};
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    DataCopyPad<int32_t>(maskUb, tempMaskGm_[blockIdx * bytesPerBlock_ / sizeof(int32_t)], copyParams, padParams);
    maskQueIn_.EnQue(maskUb);

    // 拷贝（初始化）待更新box的局部mask结果
    DataCopyExtParams dstMaskParams{1, static_cast<uint32_t>(dstCount), 0, 0, 0};
    DataCopyPadExtParams<uint8_t> maskPadParams{false, 0, 0, 0};

    LocalTensor<uint8_t> dstSelMaskUbIn = dstSelMaskQueIn_.AllocTensor<uint8_t>();
    if(refGroupIdx == 0){
        Duplicate<uint8_t>(dstSelMaskUbIn, 1, dstCount);
    } else {
        DataCopyPad<uint8_t>(dstSelMaskUbIn, selectedMaskGm_[dstGroupIdx * groupSize_], dstMaskParams, maskPadParams);
    }
    dstSelMaskQueIn_.EnQue(dstSelMaskUbIn);

    if constexpr(!isDiagonal) {
        // 拷贝之前计算的局部结果
        DataCopyExtParams refMaskParams{1, static_cast<uint32_t>(refCount), 0, 0, 0};
        LocalTensor<uint8_t> refSelMaskUb = refSelMaskQue_.AllocTensor<uint8_t>();
        DataCopyPad<uint8_t>(refSelMaskUb, selectedMaskGm_[refGroupIdx * groupSize_], refMaskParams, maskPadParams);
        refSelMaskQue_.EnQue(refSelMaskUb);
    } else {
        // sortedNMS
        LocalTensor<int32_t> inputIndicesUbIn = inputIndicesQueIn_.AllocTensor<int32_t>();
        DataCopyExtParams inputIndicesParams{static_cast<uint16_t>(1), static_cast<uint32_t>(dstCount * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> inputIndicesPadParams{false, 0, 0, 0};
        DataCopyPad<int32_t>(inputIndicesUbIn, inputIndicesGm_[dstGroupIdx * groupSize_], inputIndicesParams, inputIndicesPadParams);
        inputIndicesQueIn_.EnQue(inputIndicesUbIn);
    }
}

template<typename T, typename sortedScoresT>
template<bool isDiagonal>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::ComputeNMS(
    int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount, int32_t &curOutputCount)
{
    LocalTensor<int32_t> maskUb = maskQueIn_.DeQue<int32_t>();
    LocalTensor<uint8_t> dstSelMaskUbIn = dstSelMaskQueIn_.DeQue<uint8_t>();
    __ubuf__ int32_t* maskUbAddr = (__ubuf__ int32_t*)maskUb.GetPhyAddr();
    __ubuf__ uint8_t* dstMaskAddr = (__ubuf__ uint8_t*)dstSelMaskUbIn.GetPhyAddr();

    LocalTensor<uint8_t> refSelMaskUb;
    __ubuf__ uint8_t* refMaskAddr;

    if constexpr(isDiagonal) {
        // sortedNMS
        LocalTensor<int32_t> inputIndicesUb = inputIndicesQueIn_.DeQue<int32_t>();
        LocalTensor<int32_t> selectedIndicesUbOut = selectedIndicesQueOut_.AllocTensor<int32_t>();
        __ubuf__ int32_t* inputIndicesUbAddr = (__ubuf__ int32_t*)inputIndicesUb.GetPhyAddr();
        __ubuf__ int32_t* selectedIndicesUbAddr = (__ubuf__ int32_t*)selectedIndicesUbOut.GetPhyAddr();
        curOutputCount = ComputeNMSForDiagonal(dstMaskAddr, maskUbAddr, inputIndicesUbAddr, selectedIndicesUbAddr, dstCount);
        selectedIndicesQueOut_.EnQue(selectedIndicesUbOut);
        inputIndicesQueIn_.FreeTensor(inputIndicesUb);
    } else {
        refSelMaskUb = refSelMaskQue_.DeQue<uint8_t>();
        refMaskAddr = (__ubuf__ uint8_t*)refSelMaskUb.GetPhyAddr();
        ComputeNMSForNormal(refMaskAddr, dstMaskAddr, maskUbAddr, refCount, dstCount);
    }
    LocalTensor<uint8_t> dstSelMaskUbOut = dstSelMaskQueOut_.AllocTensor<uint8_t>();
    Copy(dstSelMaskUbOut, dstSelMaskUbIn, dstCount);
    dstSelMaskQueOut_.EnQue(dstSelMaskUbOut);
    maskQueIn_.FreeTensor(maskUb);
    dstSelMaskQueIn_.FreeTensor(dstSelMaskUbIn);
    if constexpr(!isDiagonal) {
        refSelMaskQue_.FreeTensor(refSelMaskUb);
    }
}


template<typename T, typename sortedScoresT>
__aicore__ inline int32_t SortedNMSRegbase<T, sortedScoresT>::ComputeNMSForDiagonal(
    __ubuf__ uint8_t* dstMaskAddr, __ubuf__ int32_t* maskUbAddr, __ubuf__ int32_t* inputIndicesUbAddr,
    __ubuf__ int32_t* selectedIndicesUbAddr, int32_t dstCount)
{
    int32_t vlSize = 256 / sizeof(uint8_t);
    int32_t vlSize32 = 256 / sizeof(int32_t);
    uint16_t rowNum = static_cast<uint16_t>(dstCount);              // how many cols to iterate
    uint16_t loopPerRow = Ops::Base::CeilDiv(dstCount, vlSize);           // how many loops to iterate per row
    uint16_t loopPerRow32 = Ops::Base::CeilDiv(dstCount, vlSize32);
    uint32_t compareEleNum = static_cast<uint32_t>(dstCount);

    __VEC_SCOPE__{
        MicroAPI::RegTensor<uint8_t> refTensor;
        MicroAPI::RegTensor<uint8_t> dstTensor;
        MicroAPI::RegTensor<uint8_t> vregZeros;
        MicroAPI::RegTensor<uint8_t> selectedMaskTensor;
        MicroAPI::RegTensor<uint16_t> uint16SelectedMaskTensor;
        MicroAPI::RegTensor<uint32_t> uint32SelectedMaskTensor;
        MicroAPI::RegTensor<int32_t> vregOnes;
        MicroAPI::RegTensor<int32_t> inputIndicesReg;
        MicroAPI::RegTensor<int32_t> vregInMaskGathered;
        
        MicroAPI::MaskReg preg;
        MicroAPI::MaskReg removeMask;
        MicroAPI::MaskReg refMask;
        MicroAPI::MaskReg trilMask;         // preg for lower triangular
        MicroAPI::MaskReg triuMask;         // preg for upper triangular
        MicroAPI::MaskReg pregSelect;
        MicroAPI::MaskReg pregAll = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg pregAll32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();

        MicroAPI::UnalignReg ureg;
        MicroAPI::ClearSpr<SpecialPurposeReg::AR>();

        MicroAPI::Duplicate<uint8_t>(vregZeros, 0, pregAll);
        MicroAPI::Duplicate<int32_t>(vregOnes, 1, pregAll32);

        for (uint16_t rowIdx = 0; rowIdx < rowNum; rowIdx++) {
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
            uint32_t rowEleNum = static_cast<uint32_t>(dstCount);
            uint32_t trilEleNum = rowIdx + 1;
            MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_BRC_B8>(refTensor, dstMaskAddr + rowIdx);
            MicroAPI::CompareScalar<uint8_t, CMPMODE::EQ>(refMask, refTensor, 1, pregAll);  // refMask表示要么全选要么全不选，基于当前refTensor是否全为1来判断
            for (uint16_t loopIndex = 0; loopIndex < loopPerRow; loopIndex++) {
                preg = MicroAPI::UpdateMask<uint8_t>(rowEleNum);
                trilMask = MicroAPI::UpdateMask<uint8_t>(trilEleNum);
                // compute selected_mask
                MicroAPI::MaskNot(triuMask, trilMask, pregAll);
                MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<int32_t>(rowIdx, groupSize_ / BIT_PER_BYTE / sizeof(int32_t), loopIndex, vlSize / BIT_PER_BYTE / sizeof(int32_t));
                // 搬入待比较mask的reg，每一bit表示一个有效值
                MicroAPI::DataCopy<int32_t, MicroAPI::MaskDist::DIST_NORM>(removeMask, maskUbAddr, offset);
                MicroAPI::DataCopy<uint8_t>(dstTensor, dstMaskAddr + loopIndex * vlSize);
                MicroAPI::MaskAnd(removeMask, removeMask, refMask, pregAll);
                MicroAPI::MaskAnd(removeMask, removeMask, triuMask, pregAll);
                MicroAPI::Select<uint8_t>(selectedMaskTensor, vregZeros, dstTensor, removeMask);
                MicroAPI::DataCopy<uint8_t>(dstMaskAddr + loopIndex * vlSize, selectedMaskTensor, preg);
            }
        }
        
        for (uint16_t loopIndex = 0; loopIndex < loopPerRow32; loopIndex++) {
            preg = MicroAPI::UpdateMask<int32_t>(compareEleNum);
            MicroAPI::DataCopy<uint8_t>(selectedMaskTensor, dstMaskAddr + loopIndex * vlSize32);
            MicroAPI::DataCopy<int32_t>(inputIndicesReg, inputIndicesUbAddr + loopIndex * vlSize32);
            MicroAPI::UnPack<uint16_t, uint8_t, MicroAPI::HighLowPart::LOWEST>(uint16SelectedMaskTensor, selectedMaskTensor);
            MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(uint32SelectedMaskTensor, uint16SelectedMaskTensor);
            MicroAPI::Compare<int32_t, CMPMODE::EQ>(pregSelect, (MicroAPI::RegTensor<int32_t>&)uint32SelectedMaskTensor, vregOnes, preg);
            MicroAPI::GatherMask<int32_t, MicroAPI::GatherMaskMode::STORE_REG>(vregInMaskGathered, inputIndicesReg, pregSelect);
            MicroAPI::DataCopyUnAlign<int32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(selectedIndicesUbAddr, vregInMaskGathered, ureg);
        }
        MicroAPI::DataCopyUnAlignPost(selectedIndicesUbAddr, ureg);
    }
    return ((MicroAPI::GetSpr<SpecialPurposeReg::AR>()) / sizeof(int32_t));
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::ComputeNMSForNormal(
    __ubuf__ uint8_t* refMaskAddr, __ubuf__ uint8_t* dstMaskAddr,
    __ubuf__ int32_t* maskUbAddr, int32_t refCount, int32_t dstCount)
{
    int32_t vlSize = 256 / sizeof(uint8_t);
    uint16_t rowNum = static_cast<uint16_t>(refCount);              // how many rows to iterate
    uint16_t loopPerRow = Ops::Base::CeilDiv(dstCount, vlSize);           // how many loops to iterate per row
    int32_t dstCountAligned = Ops::Base::CeilAlign(dstCount, alignNum_);
    __VEC_SCOPE__{
        MicroAPI::RegTensor<uint8_t> refTensor;
        MicroAPI::RegTensor<uint8_t> dstTensor;
        MicroAPI::RegTensor<uint8_t> vregZeros;
        MicroAPI::RegTensor<uint8_t> outTensor;
        
        MicroAPI::MaskReg preg;
        MicroAPI::MaskReg iouMask;
        MicroAPI::MaskReg removeMask;
        MicroAPI::MaskReg refMask;
        MicroAPI::MaskReg pregAll = MicroAPI::CreateMask<uint8_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate<uint8_t>(vregZeros, 0, pregAll);
        for (uint16_t rowIdx = 0; rowIdx < rowNum; rowIdx++) {
            uint32_t rowEleNum = static_cast<uint32_t>(dstCount);
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
            MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_BRC_B8>(refTensor, refMaskAddr + rowIdx);
            MicroAPI::CompareScalar<uint8_t, CMPMODE::EQ>(refMask, refTensor, 1, pregAll);
            for (uint16_t loopIndex = 0; loopIndex < loopPerRow; loopIndex++) {
                preg = MicroAPI::UpdateMask<uint8_t>(rowEleNum);
                // 存疑，偏移量的基本单位是以int32为准还是uint8为准？
                // MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<int32_t>(rowIdx, 128 / sizeof(int32_t), loopIndex, 32 / sizeof(int32_t));
                MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<int32_t>(rowIdx, groupSize_ / BIT_PER_BYTE / sizeof(int32_t), loopIndex, vlSize / BIT_PER_BYTE / sizeof(int32_t));
                // 搬入待比较mask的reg，每一bit表示一个有效值
                MicroAPI::DataCopy<int32_t, MicroAPI::MaskDist::DIST_NORM>(iouMask, maskUbAddr, offset);
                MicroAPI::DataCopy<uint8_t>(dstTensor, dstMaskAddr + loopIndex * vlSize);
                MicroAPI::MaskAnd(removeMask, iouMask, refMask, pregAll);
                MicroAPI::Select<uint8_t>(outTensor, vregZeros, dstTensor, removeMask);
                MicroAPI::DataCopy<uint8_t>(dstMaskAddr + loopIndex * vlSize, outTensor, preg);
            }
        }
    }
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::ComputeRefArea(
    __ubuf__ T* refLocalAddr, __ubuf__ float* refAreaAddr, int32_t refCount)
{
    int32_t vlSize = 256 / sizeof(float);
    uint16_t loopNum = Ops::Base::CeilDiv(refCount, vlSize);
    int32_t refCountAligned = Ops::Base::CeilAlign(refCount, alignNum_);
    uint32_t count = static_cast<uint32_t>(refCount);
    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> x1;
        MicroAPI::RegTensor<float> y1;
        MicroAPI::RegTensor<float> x2;
        MicroAPI::RegTensor<float> y2;
        MicroAPI::RegTensor<T> vregInB16;
        MicroAPI::RegTensor<float> width;
        MicroAPI::RegTensor<float> height;
        MicroAPI::RegTensor<float> area;
        MicroAPI::MaskReg preg;
        for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
            preg = MicroAPI::UpdateMask<float>(count);
            CopyInReg<T, false>(y1, vregInB16, refLocalAddr + loopIdx * vlSize, preg);
            CopyInReg<T, false>(x1, vregInB16, refLocalAddr + loopIdx * vlSize + INDEX_Y1 * refCountAligned, preg);
            CopyInReg<T, false>(y2, vregInB16, refLocalAddr + loopIdx * vlSize + INDEX_X2 * refCountAligned, preg);
            CopyInReg<T, false>(x2, vregInB16, refLocalAddr + loopIdx * vlSize + INDEX_Y2 * refCountAligned, preg);
            MicroAPI::Sub(width, x2, x1, preg);
            MicroAPI::Sub(height, y2, y1, preg);
            MicroAPI::Mul(area, width, height, preg);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(refAreaAddr, area, vlSize, preg);
        }
    }
}

template<typename T, typename sortedScoresT>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::CalcIntersection(
    MicroAPI::MaskReg& pregIou, MicroAPI::RegTensor<float>& sumArea, MicroAPI::RegTensor<float>& vregZeros, 
    MicroAPI::RegTensor<float>& refX1, MicroAPI::RegTensor<float>& refY1, MicroAPI::RegTensor<float>& refX2,
    MicroAPI::RegTensor<float>& refY2, MicroAPI::RegTensor<float>& dstX1, MicroAPI::RegTensor<float>& dstY1,
    MicroAPI::RegTensor<float>& dstX2, MicroAPI::RegTensor<float>& dstY2, MicroAPI::MaskReg& preg)
{
    MicroAPI::RegTensor<float> minX2;
    MicroAPI::RegTensor<float> maxX1;
    MicroAPI::RegTensor<float> minY2;
    MicroAPI::RegTensor<float> maxY1;
    MicroAPI::RegTensor<float> intersection;
    MicroAPI::Min(minX2, refX2, dstX2, preg);
    MicroAPI::Max(maxX1, refX1, dstX1, preg);
    MicroAPI::Min(minY2, refY2, dstY2, preg);
    MicroAPI::Max(maxY1, refY1, dstY1, preg);
    MicroAPI::Sub(minX2, minX2, maxX1, preg);
    MicroAPI::Sub(minY2, minY2, maxY1, preg);
    MicroAPI::Max(minX2, minX2, vregZeros, preg);
    MicroAPI::Max(minY2, minY2, vregZeros, preg);
    MicroAPI::Mul(intersection, minX2, minY2, preg);
    MicroAPI::Sub(sumArea, sumArea, intersection, preg);
    MicroAPI::Muls(sumArea, sumArea, iouThreshold_, preg);
    MicroAPI::Compare<float, CMPMODE::GT>(pregIou, intersection, sumArea, preg);
}

template<typename T, typename sortedScoresT>
template<bool dstIsOddBlock>
__aicore__ inline void SortedNMSRegbase<T, sortedScoresT>::ComputeMaskVf(
    __ubuf__ T* refLocalAddr, __ubuf__ T* dstLocalAddr, __ubuf__ float* refAreaAddr, 
    __ubuf__ int32_t* maskUbAddr, int32_t refCount, int32_t dstCount)
{
    int32_t vlSize = 256 / sizeof(float);
    uint16_t rowNum = static_cast<uint16_t>(refCount);              // how many rows to iterate
    uint16_t rowLoopCount = Ops::Base::CeilDiv(dstCount, vlSize);         // how many vl(blocks) per row
    uint16_t rowLoopNum = rowLoopCount / 2;                         // loop num per row (each time iterate 2 vls)

    int32_t refCountAligned = Ops::Base::CeilAlign(refCount, alignNum_);
    int32_t dstCountAligned = Ops::Base::CeilAlign(dstCount, alignNum_);
    uint32_t dstCountU32 = static_cast<uint32_t>(dstCount);
    uint32_t dstStride = 16 / sizeof(int32_t);
    uint32_t srcStride = groupSize_ / BIT_PER_BYTE / sizeof(int32_t);
    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> refX1;
        MicroAPI::RegTensor<float> refY1;
        MicroAPI::RegTensor<float> refX2;
        MicroAPI::RegTensor<float> refY2;
        MicroAPI::RegTensor<float> dstX1;
        MicroAPI::RegTensor<float> dstY1;
        MicroAPI::RegTensor<float> dstX2;
        MicroAPI::RegTensor<float> dstY2;

        MicroAPI::RegTensor<float> dstX3;
        MicroAPI::RegTensor<float> dstY3;
        MicroAPI::RegTensor<float> dstX4;
        MicroAPI::RegTensor<float> dstY4;

        MicroAPI::RegTensor<float> refArea;
        MicroAPI::RegTensor<float> dstHeight;
        MicroAPI::RegTensor<float> dstWidth;
        MicroAPI::RegTensor<float> dstArea0;
        MicroAPI::RegTensor<float> dstArea1;
        MicroAPI::RegTensor<float> sumArea;
        MicroAPI::RegTensor<float> vregZeros;
        MicroAPI::RegTensor<T> vregInB16;

        MicroAPI::MaskReg preg0;
        MicroAPI::MaskReg preg1;
        MicroAPI::MaskReg pregIou0;
        MicroAPI::MaskReg pregIou1;
        MicroAPI::MaskReg pregRes0;
        MicroAPI::MaskReg pregRes1;
        MicroAPI::MaskReg pregAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::Duplicate<float>(vregZeros, 0.0f, pregAll);

        for (uint16_t dstBlockIdx = 0; dstBlockIdx < rowLoopNum; dstBlockIdx++) {
            preg0 = MicroAPI::UpdateMask<float>(dstCountU32);
            preg1 = MicroAPI::UpdateMask<float>(dstCountU32);
            CopyInReg<T, false>(dstY1, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2, preg0);
            CopyInReg<T, false>(dstX1, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2 + INDEX_Y1 * dstCountAligned, preg0);
            CopyInReg<T, false>(dstY2, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2 + INDEX_X2 * dstCountAligned, preg0);
            CopyInReg<T, false>(dstX2, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2 + INDEX_Y2 * dstCountAligned, preg0);

            CopyInReg<T, false>(dstY3, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2 + vlSize, preg1);
            CopyInReg<T, false>(dstX3, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2 + vlSize + INDEX_Y1 * dstCountAligned, preg1);
            CopyInReg<T, false>(dstY4, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2 + vlSize + INDEX_X2 * dstCountAligned, preg1);
            CopyInReg<T, false>(dstX4, vregInB16, dstLocalAddr + dstBlockIdx * vlSize * 2 + vlSize + INDEX_Y2 * dstCountAligned, preg1);

            MicroAPI::Sub(dstWidth, dstX2, dstX1, preg0);
            MicroAPI::Sub(dstHeight, dstY2, dstY1, preg0);
            MicroAPI::Mul(dstArea0, dstWidth, dstHeight, preg0);
            MicroAPI::Sub(dstWidth, dstX4, dstX3, preg1);
            MicroAPI::Sub(dstHeight, dstY4, dstY3, preg1);
            MicroAPI::Mul(dstArea1, dstWidth, dstHeight, preg1);

            for (uint16_t refIdx = 0; refIdx < rowNum; refIdx++) {
                // offset = dstBlockIdx * 4 + refIdx * 32
                // 要满足16 byte搬出，最终mask存为int32类型；pre过程计算的中间mask大小为groupSize_ * groupSize_，每行对应groupSize_个bit，因此源操作数的偏移量是groupSize_ / BIT_PER_BYTE / sizeof(int32_t)
                MicroAPI::AddrReg offsetReg = MicroAPI::CreateAddrReg<int32_t>(dstBlockIdx, dstStride, refIdx, srcStride);     // 4：16 / sizeof(int32)
                CopyInReg<T, true>(refY1, vregInB16, refLocalAddr + refIdx, pregAll);
                CopyInReg<T, true>(refX1, vregInB16, refLocalAddr + refIdx + INDEX_Y1 * refCountAligned, pregAll);
                CopyInReg<T, true>(refY2, vregInB16, refLocalAddr + refIdx + INDEX_X2 * refCountAligned, pregAll);
                CopyInReg<T, true>(refX2, vregInB16, refLocalAddr + refIdx + INDEX_Y2 * refCountAligned, pregAll);
                CopyInReg<float, true>(refArea, refAreaAddr + refIdx, pregAll);
                MicroAPI::Add(sumArea, dstArea0, refArea, preg0);
                // MicroAPI::Muls(sumArea, sumArea, iouThreshold_, preg0);
                CalcIntersection(pregIou0, sumArea, vregZeros, refX1, refY1, refX2, refY2, dstX1, dstY1, dstX2, dstY2, preg0);

                MicroAPI::Add(sumArea, dstArea1, refArea, preg1);
                // MicroAPI::Muls(sumArea, sumArea, iouThreshold_, preg1);
                CalcIntersection(pregIou1, sumArea, vregZeros, refX1, refY1, refX2, refY2, dstX3, dstY3, dstX4, dstY4, preg1);

                // interleave from b32 maskreg to b16 maskreg
                MicroAPI::MaskDeInterleave<half>(pregRes0, pregRes1, pregIou0, pregIou1);   // 16B对齐
                // maskUbAddr + offset
                MicroAPI::DataCopy<int32_t, MicroAPI::MaskDist::DIST_PACK>(maskUbAddr, pregRes0, offsetReg);
            }
        }
        if constexpr(dstIsOddBlock) {
            preg0 = MicroAPI::UpdateMask<float>(dstCountU32);
            CopyInReg<T, false>(dstY1, vregInB16, dstLocalAddr + rowLoopNum * vlSize * 2, preg0);
            CopyInReg<T, false>(dstX1, vregInB16, dstLocalAddr + rowLoopNum * vlSize * 2 + INDEX_Y1 * dstCountAligned, preg0);
            CopyInReg<T, false>(dstY2, vregInB16, dstLocalAddr + rowLoopNum * vlSize * 2 + INDEX_X2 * dstCountAligned, preg0);
            CopyInReg<T, false>(dstX2, vregInB16, dstLocalAddr + rowLoopNum * vlSize * 2 + INDEX_Y2 * dstCountAligned, preg0);

            MicroAPI::Sub(dstWidth, dstX2, dstX1, preg0);
            MicroAPI::Sub(dstHeight, dstY2, dstY1, preg0);
            MicroAPI::Mul(dstArea0, dstWidth, dstHeight, preg0);

            for (uint16_t refIdx = 0; refIdx < rowNum; refIdx++) {
                CopyInReg<T, true>(refY1, vregInB16, refLocalAddr + refIdx, pregAll);
                CopyInReg<T, true>(refX1, vregInB16, refLocalAddr + refIdx + INDEX_Y1 * refCountAligned, pregAll);
                CopyInReg<T, true>(refY2, vregInB16, refLocalAddr + refIdx + INDEX_X2 * refCountAligned, pregAll);
                CopyInReg<T, true>(refX2, vregInB16, refLocalAddr + refIdx + INDEX_Y2 * refCountAligned, pregAll);
                CopyInReg<float, true>(refArea, refAreaAddr + refIdx, pregAll);
                MicroAPI::Add(sumArea, dstArea0, refArea, preg0);
                // MicroAPI::Muls(sumArea, sumArea, iouThreshold_, preg0);
                CalcIntersection(pregIou0, sumArea, vregZeros, refX1, refY1, refX2, refY2, dstX1, dstY1, dstX2, dstY2, preg0);

                // interleave from b32 maskreg to b16 maskreg
                MicroAPI::MaskDeInterleave<half>(pregRes0, pregRes1, pregIou0, pregIou0);
                MicroAPI::DataCopy<int32_t, MicroAPI::MaskDist::DIST_PACK>(maskUbAddr + rowLoopNum * dstStride + refIdx * srcStride, pregRes0);
            }
        }
    }
}


}
#endif // SORTED_NMS_REGBASE_BASE_H_