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
 * \file nms_with_mask_regbase_base.h
 * \brief nms_with_mask regbase base
 */

#ifndef NMS_WITH_MASK_REGBASE_SERIAL_H_
#define NMS_WITH_MASK_REGBASE_SERIAL_H_

#include "kernel_operator.h"
#include "kernel_utils.h"
#include <cmath>

using namespace AscendC;

namespace NMSWithMaskOp {
// 基础配置及函数
constexpr static int64_t BUFFER_NUM = 1;
constexpr static int64_t INPUT_DIM_NUM = 2;
constexpr static int64_t ELEMENT_NUM = 5;
constexpr static int64_t BIT_PER_BYTE = 8;
constexpr static int64_t ALIGNED_NUM_B16 = 16;
constexpr static int64_t ALIGNED_NUM_B32 = 8;
constexpr static int64_t ALIGNED_UB_BYTES = 32;
constexpr static int32_t INDEX_X1 = 0;
constexpr static int32_t INDEX_Y1 = 1;
constexpr static int32_t INDEX_X2 = 2;
constexpr static int32_t INDEX_Y2 = 3;
static constexpr MultiCopyConfig copyConfig = {false, 0, 0, false};

constexpr static MicroAPI::CastTrait castTraitB16ToB32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr static MicroAPI::CastTrait castTraitInt8ToInt32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};


template <typename T, bool isBroadcast>
__aicore__ inline void CopyInReg(MicroAPI::RegTensor<float>& vregIn, MicroAPI::RegTensor<T>& vregInB16, __ubuf__ T* inAddr, MicroAPI::MaskReg& mask)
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

template <typename T>
class NMSWithMaskRegbaseSerial
{
public:
    __aicore__ inline NMSWithMaskRegbaseSerial(TPipe* pipeIn)
    {
        pipe_ = pipeIn;
    }
    __aicore__ inline void Init(
        GM_ADDR boxScores, GM_ADDR selectedBoxes, GM_ADDR selectedIdx, GM_ADDR selectedMask, GM_ADDR workspace,
        const NMSWithMaskRegbaseTilingData& tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const NMSWithMaskRegbaseTilingData& tilingData)
    {
        boxesNum_ = tilingData.boxesNum;
        usedCoreNum_ = tilingData.usedCoreNum;
        groupSize_ = tilingData.groupSize;
        groupNum_ = tilingData.groupNum;
        blockNum_ = tilingData.blockNum;
        iouThreshold_ = tilingData.iouThreshold;
        iouThreshold_ *= 10;
        iouThresholdPlusOne_ = iouThreshold_ + static_cast<float>(10.0);
        magicNum_ = tilingData.magicNum;
        tailGroupSize_ = boxesNum_ - (groupNum_ - 1) * groupSize_;
        // magicNum_ = iouThreshold_ / (1.0f + iouThreshold_);
        if constexpr (sizeof(T) == sizeof(float)) {
            alignNum_ = ALIGNED_NUM_B32;
        } else {
            alignNum_ = ALIGNED_NUM_B16;
        }
        alignedElementsPerRow_ = ops::CeilAlign(ELEMENT_NUM, static_cast<int64_t>(ALIGNED_UB_BYTES / sizeof(T)));
    };

    __aicore__ inline void CopyIn(int64_t dstGroupIdx, int32_t dstCount);

    __aicore__ inline void CopyInMask(int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount);

    __aicore__ inline void ComputeMask(int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount);

    __aicore__ inline void CopyOutMask(int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount);

    __aicore__ inline void CopyOut(int64_t dstGroupIdx, int32_t dstCount);

    // VF
    __aicore__ inline void ComputeRefArea(__ubuf__ T* refLocalAddr, __ubuf__ float* refAreaAddr, int32_t refCount);

    template<bool isDiagonal>
    __aicore__ inline void ComputeMaskVf(
        __ubuf__ T* refLocalAddr, __ubuf__ T* dstLocalAddr, __ubuf__ float* refAreaAddr, __ubuf__ uint8_t* refMaskAddr, __ubuf__ uint8_t* dstMaskAddr, int32_t refCount, int32_t dstCount);

private:
    TPipe* pipe_;
    // UB
    // 存储基于NDDMA方式读入的转置之后的boxes_scores，例：[1024, 5] -> [5, 1024]
    TQue<QuePosition::VECIN, BUFFER_NUM> refBoxesQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> dstBoxesQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> refAreaQue_;    // 存储中间结果，ref box的面积
    TQue<QuePosition::VECIN, BUFFER_NUM> refSelMaskQue_; // ref boxes对应的mask（非压缩mask，uint8类型）
    TQue<QuePosition::VECIN, BUFFER_NUM> selectedBoxesQueIn_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> selectedBoxesQueOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> selectedIndicesOut_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dstSelMaskQueOut_; // dst boxes对应的mask（非压缩mask，uint8类型）

    LocalTensor<uint8_t> dstSelMaskUb_;

    // GM
    GlobalTensor<T> boxScoresGm_;
    GlobalTensor<T> selectedBoxesGm_;
    GlobalTensor<int32_t> selectedIdxGm_;
    GlobalTensor<uint8_t> selectedMaskGm_;

    GM_ADDR boxScoresGmAddr_;
    GM_ADDR selectedBoxesGmAddr_;
    GM_ADDR selectedIdxGmAddr_;
    GM_ADDR selectedMaskGmAddr_;

    // scalar
    int32_t alignNum_ = 0; // 对应的当前类型T每32字节对齐的元素个数，例：float为8个一组，fp16为16个一组
    int64_t alignedElementsPerRow_ = 0;
    int64_t blockIdx_ = 0;
    int64_t boxesNum_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t groupSize_ = 0;
    int64_t tailGroupSize_ = 0;
    int64_t groupNum_ = 0;

    int64_t blockNum_ = 0;
    float iouThreshold_ = 0.0f;
    float iouThresholdPlusOne_ = 0.0f;
    float magicNum_ = 1.0f;
    int64_t curCoreProcessNum_ = 0;
};

template <typename T>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::Init(
    GM_ADDR boxScores, GM_ADDR selectedBoxes, GM_ADDR selectedIdx, GM_ADDR selectedMask, GM_ADDR workspace,
    const NMSWithMaskRegbaseTilingData& tilingData)
{
    ParseTilingData(tilingData);
    boxScoresGmAddr_ = boxScores;
    selectedBoxesGmAddr_ = selectedBoxes;
    selectedIdxGmAddr_ = selectedIdx;
    selectedMaskGmAddr_ = selectedMask;

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    boxScoresGm_.SetGlobalBuffer((__gm__ T*)boxScores, boxesNum_ * ELEMENT_NUM);
    selectedBoxesGm_.SetGlobalBuffer((__gm__ T*)selectedBoxes, boxesNum_ * ELEMENT_NUM);
    selectedIdxGm_.SetGlobalBuffer((__gm__ int32_t*)selectedIdx, boxesNum_);
    selectedMaskGm_.SetGlobalBuffer((__gm__ uint8_t*)selectedMask, boxesNum_);

    pipe_->InitBuffer(refBoxesQue_, BUFFER_NUM, groupSize_ * sizeof(T) * ELEMENT_NUM);
    pipe_->InitBuffer(dstBoxesQue_, BUFFER_NUM, groupSize_ * sizeof(T) * ELEMENT_NUM);
    pipe_->InitBuffer(selectedBoxesQueIn_, BUFFER_NUM, groupSize_ * sizeof(T) * alignedElementsPerRow_);
    pipe_->InitBuffer(selectedBoxesQueOut_, BUFFER_NUM, groupSize_ * sizeof(T) * alignedElementsPerRow_);
    pipe_->InitBuffer(selectedIndicesOut_, BUFFER_NUM, groupSize_ * sizeof(int32_t));
    pipe_->InitBuffer(refAreaQue_, BUFFER_NUM, groupSize_ * sizeof(float));
    pipe_->InitBuffer(refSelMaskQue_, BUFFER_NUM, groupSize_ * sizeof(uint8_t));
    pipe_->InitBuffer(dstSelMaskQueOut_, BUFFER_NUM, groupSize_ * sizeof(uint8_t));
}

template <typename T>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {    // 单核计算
        return;
    }

    if (blockIdx_ == 0) {
        for (int64_t dstGroupIdx = 0; dstGroupIdx < groupNum_; dstGroupIdx++) {
            int32_t dstCount = dstGroupIdx + 1 == groupNum_ ? tailGroupSize_ : groupSize_;
            // 拷贝selectedBoxes，初始化UB上的dstSelMask，生成selectedIndices
            // selectedBoxesQueIn_入队/出队/释放，selectedBoxesQueOut_入队，dstSelMaskQueIn_入队，
            CopyIn(dstGroupIdx, dstCount);
            for (int64_t refGroupIdx = 0; refGroupIdx <= dstGroupIdx; refGroupIdx++) {
                int32_t refCount = refGroupIdx + 1 == groupNum_ ? tailGroupSize_ : groupSize_;
                CopyInMask(refGroupIdx, dstGroupIdx, refCount, dstCount);
                ComputeMask(refGroupIdx, dstGroupIdx, refCount, dstCount);
            }
            CopyOut(dstGroupIdx, dstCount);
        }
    }
    
}

template <typename T>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::CopyIn(int64_t dstGroupIdx, int32_t dstCount)
{
    // 搬入selectedBoxes
    LocalTensor<T> selectedBoxesUb = selectedBoxesQueIn_.AllocTensor<T>();
    DataCopyExtParams copyParams = {static_cast<uint16_t>(dstCount), static_cast<uint32_t>(ELEMENT_NUM * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    uint64_t dstOffset = groupSize_ * dstGroupIdx * ELEMENT_NUM;
    DataCopyPad(selectedBoxesUb, boxScoresGm_[dstOffset], copyParams, padParams);
    selectedBoxesQueIn_.EnQue(selectedBoxesUb);
    LocalTensor<T> selectedBoxesInUb = selectedBoxesQueIn_.DeQue<T>();
    LocalTensor<T> selectedBoxesOutUb = selectedBoxesQueOut_.AllocTensor<T>();
    Copy(selectedBoxesOutUb, selectedBoxesInUb, dstCount * alignedElementsPerRow_);
    selectedBoxesQueOut_.EnQue(selectedBoxesOutUb);
    selectedBoxesQueIn_.FreeTensor(selectedBoxesInUb);

    // 初始化待更新box的dst mask（uint8）
    dstSelMaskUb_ = dstSelMaskQueOut_.AllocTensor<uint8_t>();
    Duplicate<uint8_t>(dstSelMaskUb_, 1, dstCount);
    
    // 初始化selectedIndices
    LocalTensor<int32_t> selectedIndicesUb = selectedIndicesOut_.AllocTensor<int32_t>();
    int32_t firstValue = dstGroupIdx * groupSize_;
    CreateVecIndex(selectedIndicesUb, firstValue, dstCount);
    selectedIndicesOut_.EnQue(selectedIndicesUb);
}

template <typename T>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::CopyInMask(
    int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount)
{
    // NDDMA搬运ref box
    LocalTensor<T> refBoxesUb = refBoxesQue_.AllocTensor<T>();
    LocalTensor<T> dstBoxesUb = dstBoxesQue_.AllocTensor<T>();
    uint64_t refOffset = groupSize_ * refGroupIdx * ELEMENT_NUM;
    uint64_t dstOffset = groupSize_ * dstGroupIdx * ELEMENT_NUM;
    uint8_t refPadNum = static_cast<uint8_t>(ops::CeilAlign(refCount, alignNum_) - refCount);
    uint8_t dstPadNum = static_cast<uint8_t>(ops::CeilAlign(dstCount, alignNum_) - dstCount);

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

    DataCopy<T, INPUT_DIM_NUM, copyConfig>(refBoxesUb, boxScoresGm_[refOffset], refParams);
    DataCopy<T, INPUT_DIM_NUM, copyConfig>(dstBoxesUb, boxScoresGm_[dstOffset], dstParams);
    refBoxesQue_.EnQue(refBoxesUb);
    dstBoxesQue_.EnQue(dstBoxesUb);

    // 当处理非对角块时，搬入对应ref mask（uint8）
    if(refGroupIdx != dstGroupIdx) {
        // 拷贝之前计算的局部ref
        DataCopyExtParams refMaskParams{1, static_cast<uint32_t>(refCount), 0, 0, 0};
        DataCopyPadExtParams<uint8_t> maskPadParams{false, 0, 0, 0};
        LocalTensor<uint8_t> refSelMaskUb = refSelMaskQue_.AllocTensor<uint8_t>();
        DataCopyPad<uint8_t>(refSelMaskUb, selectedMaskGm_[refGroupIdx * groupSize_], refMaskParams, maskPadParams);
        refSelMaskQue_.EnQue(refSelMaskUb);
    }
}

template <typename T>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::ComputeMask(int64_t refGroupIdx, int64_t dstGroupIdx, int32_t refCount, int32_t dstCount)
{
    LocalTensor<T> refBoxesUb = refBoxesQue_.DeQue<T>();
    LocalTensor<T> dstBoxesUb = dstBoxesQue_.DeQue<T>();
    LocalTensor<float> refAreaUb = refAreaQue_.AllocTensor<float>();
    
    __ubuf__ T* refLocalAddr = (__ubuf__ T*)refBoxesUb.GetPhyAddr();
    __ubuf__ T* dstLocalAddr = (__ubuf__ T*)dstBoxesUb.GetPhyAddr();
    __ubuf__ float* refAreaAddr = (__ubuf__ float*)refAreaUb.GetPhyAddr();
    ComputeRefArea(refLocalAddr, refAreaAddr, refCount);    // 计算当前group内的ref bounding box面积，存到refAreaAddr
    refAreaQue_.EnQue(refAreaUb);
    refAreaUb = refAreaQue_.DeQue<float>();
    refAreaAddr = (__ubuf__ float*)refAreaUb.GetPhyAddr();
    __ubuf__ uint8_t* dstMaskAddr = (__ubuf__ uint8_t*)dstSelMaskUb_.GetPhyAddr();
    __ubuf__ uint8_t* refMaskAddr = nullptr;
    if(refGroupIdx != dstGroupIdx){
        LocalTensor<uint8_t> refSelMaskUbIn = refSelMaskQue_.DeQue<uint8_t>();
        refMaskAddr = (__ubuf__ uint8_t*)refSelMaskUbIn.GetPhyAddr();
        ComputeMaskVf<false>(refLocalAddr, dstLocalAddr, refAreaAddr, refMaskAddr, dstMaskAddr, refCount, dstCount);
        refSelMaskQue_.FreeTensor(refSelMaskUbIn);
    } else {
        refMaskAddr = dstMaskAddr;
        ComputeMaskVf<true>(refLocalAddr, dstLocalAddr, refAreaAddr, refMaskAddr, dstMaskAddr, refCount, dstCount);
    }

    refBoxesQue_.FreeTensor(refBoxesUb);
    dstBoxesQue_.FreeTensor(dstBoxesUb);
    refAreaQue_.FreeTensor(refAreaUb);
}

template<typename T>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::CopyOut(int64_t dstGroupIdx, int32_t dstCount)
{
    // 搬出selectedMask
    dstSelMaskQueOut_.EnQue(dstSelMaskUb_);
    dstSelMaskUb_ = dstSelMaskQueOut_.DeQue<uint8_t>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(dstCount * sizeof(uint8_t)), 0, 0, 0};
    DataCopyPad<uint8_t>(selectedMaskGm_[dstGroupIdx * groupSize_], dstSelMaskUb_, copyParams);
    dstSelMaskQueOut_.FreeTensor(dstSelMaskUb_);

    // 搬出selectedBoxes和selectedIndices
    LocalTensor<T> selectedBoxesUb = selectedBoxesQueOut_.DeQue<T>();
    DataCopyExtParams copyParamsForSelectedBoxes{static_cast<uint16_t>(dstCount), static_cast<uint32_t>(ELEMENT_NUM * sizeof(T)), 0, 0, 0};
    uint64_t offsetForSelectedBoxes = dstGroupIdx *  groupSize_ * ELEMENT_NUM;
    DataCopyPad(selectedBoxesGm_[offsetForSelectedBoxes], selectedBoxesUb, copyParamsForSelectedBoxes);
    selectedBoxesQueOut_.FreeTensor(selectedBoxesUb);

    LocalTensor<int32_t> selectedIndicesUb = selectedIndicesOut_.DeQue<int32_t>();
    DataCopyExtParams copyParamsForSelectedIndices{static_cast<uint16_t>(1), static_cast<uint32_t>(dstCount * sizeof(int32_t)), 0, 0, 0};
    uint64_t offsetForSelectedIndices = dstGroupIdx * groupSize_;
    DataCopyPad(selectedIdxGm_[offsetForSelectedIndices], selectedIndicesUb, copyParamsForSelectedIndices);
    selectedIndicesOut_.FreeTensor(selectedIndicesUb);
}


template<typename T>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::ComputeRefArea(
    __ubuf__ T* refLocalAddr, __ubuf__ float* refAreaAddr, int32_t refCount)
{
    int32_t vlSize = 256 / sizeof(float);
    uint16_t loopNum = ops::CeilDiv(refCount, vlSize);
    int32_t refCountAligned = ops::CeilAlign(refCount, alignNum_);
    uint32_t count = static_cast<uint32_t>(refCount);
    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> x1;
        MicroAPI::RegTensor<float> y1;
        MicroAPI::RegTensor<float> x2;
        MicroAPI::RegTensor<float> y2;
        MicroAPI::RegTensor<float> width;
        MicroAPI::RegTensor<float> height;
        MicroAPI::RegTensor<float> area;
        MicroAPI::RegTensor<T> vregInB16;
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

template<typename T>
template<bool isDiagonal>
__aicore__ inline void NMSWithMaskRegbaseSerial<T>::ComputeMaskVf(
    __ubuf__ T* refLocalAddr, __ubuf__ T* dstLocalAddr, __ubuf__ float* refAreaAddr, __ubuf__ uint8_t* refMaskAddr, __ubuf__ uint8_t* dstMaskAddr, int32_t refCount, int32_t dstCount)
{
    int32_t vlSize = 256 / sizeof(float);
    uint16_t rowNum = static_cast<uint16_t>(refCount);              // how many rows to iterate
    uint16_t rowLoopNum = ops::CeilDiv(dstCount, vlSize);           // loop num per row (each time iterate 1 vls)

    int32_t refCountAligned = ops::CeilAlign(refCount, alignNum_);
    int32_t dstCountAligned = ops::CeilAlign(dstCount, alignNum_);
    

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> refX1;
        MicroAPI::RegTensor<float> refY1;
        MicroAPI::RegTensor<float> refX2;
        MicroAPI::RegTensor<float> refY2;
        MicroAPI::RegTensor<float> dstX1;
        MicroAPI::RegTensor<float> dstY1;
        MicroAPI::RegTensor<float> dstX2;
        MicroAPI::RegTensor<float> dstY2;

        MicroAPI::RegTensor<float> refArea;
        MicroAPI::RegTensor<float> dstHeight;
        MicroAPI::RegTensor<float> dstWidth;
        MicroAPI::RegTensor<float> dstArea0;
        MicroAPI::RegTensor<float> sumArea;
        MicroAPI::RegTensor<float> vregZeros;
        MicroAPI::RegTensor<uint32_t> vregZerosUint32;

        MicroAPI::RegTensor<float> minX2;
        MicroAPI::RegTensor<float> maxX1;
        MicroAPI::RegTensor<float> minY2;
        MicroAPI::RegTensor<float> maxY1;
        MicroAPI::RegTensor<float> intersection;

        MicroAPI::RegTensor<uint8_t> refTensor;
        MicroAPI::RegTensor<uint16_t> refTensorU16;
        MicroAPI::RegTensor<uint32_t> dstTensor;
        MicroAPI::RegTensor<uint32_t> outTensor;

        MicroAPI::RegTensor<T> vregInB16;

        MicroAPI::MaskReg preg0;
        MicroAPI::MaskReg pregIou0;
        MicroAPI::MaskReg pregAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg trilMask;         // preg for lower triangular
        MicroAPI::MaskReg triuMask;         // preg for upper triangular
        // MicroAPI::MaskReg removeMask;
        MicroAPI::MaskReg refMask;

        MicroAPI::Duplicate<uint32_t>(vregZerosUint32, 0, pregAll);
        MicroAPI::Duplicate<float>(vregZeros, 0.0, pregAll);

        for (uint16_t refIdx = 0; refIdx < rowNum; refIdx++) {
            CopyInReg<T, true>(refY1, vregInB16, refLocalAddr + refIdx, pregAll);
            CopyInReg<T, true>(refX1, vregInB16, refLocalAddr + refIdx + INDEX_Y1 * refCountAligned, pregAll);
            CopyInReg<T, true>(refY2, vregInB16, refLocalAddr + refIdx + INDEX_X2 * refCountAligned, pregAll);
            CopyInReg<T, true>(refX2, vregInB16, refLocalAddr + refIdx + INDEX_Y2 * refCountAligned, pregAll);
            CopyInReg<float, true>(refArea, refAreaAddr + refIdx, pregAll);

            uint32_t trilEleNum = refIdx + 1;
            uint32_t dstCountU32 = static_cast<uint32_t>(dstCount);

            // Cast uint8 -> uint32
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
            MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_BRC_B8>(refTensor, refMaskAddr + refIdx);
            MicroAPI::UnPack<uint16_t, uint8_t, MicroAPI::HighLowPart::LOWEST>(refTensorU16, refTensor);
            MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::LOWEST>((MicroAPI::RegTensor<uint32_t>&)refTensor, refTensorU16);
            MicroAPI::CompareScalar<uint32_t, CMPMODE::EQ>(refMask, (MicroAPI::RegTensor<uint32_t>&)refTensor, 1, pregAll);  // refMask表示要么全选要么全不选，基于当前refTensor是否全为1来判断

            for (uint16_t dstBlockIdx = 0; dstBlockIdx < rowLoopNum; dstBlockIdx++) {
                preg0 = MicroAPI::UpdateMask<float>(dstCountU32);
                trilMask = MicroAPI::UpdateMask<uint32_t>(trilEleNum);
                CopyInReg<T, false>(dstY1, vregInB16, dstLocalAddr + dstBlockIdx * vlSize, preg0);
                CopyInReg<T, false>(dstX1, vregInB16, dstLocalAddr + dstBlockIdx * vlSize + INDEX_Y1 * dstCountAligned, preg0);
                CopyInReg<T, false>(dstY2, vregInB16, dstLocalAddr + dstBlockIdx * vlSize + INDEX_X2 * dstCountAligned, preg0);
                CopyInReg<T, false>(dstX2, vregInB16, dstLocalAddr + dstBlockIdx * vlSize + INDEX_Y2 * dstCountAligned, preg0);
                MicroAPI::Sub(dstWidth, dstX2, dstX1, preg0);
                MicroAPI::Sub(dstHeight, dstY2, dstY1, preg0);
                MicroAPI::Mul(dstArea0, dstWidth, dstHeight, preg0);
                MicroAPI::Add(sumArea, dstArea0, refArea, preg0);
                MicroAPI::Muls(sumArea, sumArea, iouThreshold_, preg0);
                // CalcIntersection
                MicroAPI::Min(minX2, refX2, dstX2, preg0);
                MicroAPI::Max(maxX1, refX1, dstX1, preg0);
                MicroAPI::Min(minY2, refY2, dstY2, preg0);
                MicroAPI::Max(maxY1, refY1, dstY1, preg0);
                MicroAPI::Sub(minX2, minX2, maxX1, preg0);
                MicroAPI::Sub(minY2, minY2, maxY1, preg0);
                MicroAPI::Max(minX2, minX2, vregZeros, preg0);
                MicroAPI::Max(minY2, minY2, vregZeros, preg0);
                MicroAPI::Mul(intersection, minX2, minY2, preg0);
                MicroAPI::Muls(intersection, intersection, iouThresholdPlusOne_, preg0);
                MicroAPI::Compare<float, CMPMODE::GT>(pregIou0, intersection, sumArea, preg0);
                
                // Cast uint8 -> uint32
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
                MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>((MicroAPI::RegTensor<uint8_t>&)dstTensor, dstMaskAddr + dstBlockIdx * vlSize);
                if constexpr(isDiagonal) {
                    MicroAPI::MaskNot(triuMask, trilMask, pregAll);
                    MicroAPI::MaskAnd(pregIou0, pregIou0, refMask, pregAll);
                    MicroAPI::MaskAnd(pregIou0, pregIou0, triuMask, pregAll);
                } else {
                    MicroAPI::MaskAnd(pregIou0, pregIou0, refMask, pregAll);         
                }
                MicroAPI::Select<uint32_t>(outTensor, vregZerosUint32, dstTensor, pregIou0);
                // Cast uint32 -> uint8
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
                MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(dstMaskAddr + dstBlockIdx * vlSize, (MicroAPI::RegTensor<uint8_t>&)outTensor, preg0);
            }
        }
    }
}

} // namespace NMSWithMaskOp

#endif // NMS_WITH_MASK_REGBASE_SERIAL_H_