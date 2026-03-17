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
 * \file upsample_linear1d.h
 * \brief
 */
#ifndef UPSAMPLE_LINEAR1D
#define UPSAMPLE_LINEAR1D

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "upsample_linear_common.h"

namespace UpsampleLinear1d {
using namespace AscendC;

constexpr MatmulConfig MDL_CFG = GetMDLConfig(true, false, 0, false, false, false, true);

template <typename T>
class UpsampleLinear1dND {
public:
    TPipe* pipe = nullptr;
    matmul::Matmul<
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>, 
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>, MDL_CFG>
        matmulW;

    __aicore__ inline UpsampleLinear1dND(TPipe* pipeIn){
        pipe = pipeIn;
    };
    __aicore__ inline void Init(
        GM_ADDR input, GM_ADDR output, GM_ADDR workspace, const UpsampleLinear1dTilingData *tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const UpsampleLinear1dTilingData *tilingData);
    __aicore__ inline void WDirectionExpansion(int64_t startNum, int64_t endNum, bool isTail);
    __aicore__ inline void RowLoopFunc(int64_t index, int16_t length, int64_t rowOffset, int64_t mmLoopTimes, int64_t mmBlockTail, int64_t mmLoopTailTimes, int64_t mmLoopTailNum);
    __aicore__ inline void calculateWidthExtension();
    __aicore__ inline void calculateWidthExtensionFloat(int64_t tensorCIndex, int64_t rowStart, int64_t rowEnd);
    __aicore__ inline void copyRadioTensorToGm(int8_t direction);
    __aicore__ inline void getSlideRange();
    __aicore__ inline void PreLoad(int64_t inOffset, int64_t outOffset, int64_t numCol, uint16_t numRow);
    __aicore__ inline void AfterMatMul(int64_t inOffset, int64_t outOffset, int64_t numCol, uint16_t numRow);
    __aicore__ inline void part1(uint64_t inputWorkStartOffset, int64_t rowOffset, int64_t m_i);
    __aicore__ inline void part3(uint64_t outputWorkStartOffset, int64_t rowOffset, int64_t m_i, int64_t index, int16_t length);
    __aicore__ inline void tailPart1(uint64_t inputWorkStartOffset, int64_t rowOffset, int64_t mmLoopTimes, int64_t mmLoopTailTimes, int64_t mmLoopTailNum);
    __aicore__ inline void tailPart3(uint64_t outputWorkStartOffset, int64_t rowOffset, int64_t index, int16_t length, int64_t mmLoopTimes, int64_t mmLoopTailTimes, int64_t mmLoopTailNum);
    __aicore__ inline void doAicMM();
    __aicore__ inline void calculateRadio(int64_t loopIndex, int64_t length, int64_t& xMin, int64_t& singleCoreK, float scale_w, bool align_corners, int64_t wIn, int64_t slide_size_w);

private:
    // 系数矩阵下标队列
    TQue<QuePosition::VECOUT, BUFFER_NUM> radioQueue;
    TBuf<TPosition::VECCALC> inputBuf;
    TBuf<TPosition::VECCALC> outputBuf;

    TCubeTiling matmulTiling_w;

    GlobalTensor<T> inTensorsGM;
    GlobalTensor<T> outTensorsGM;
    GlobalTensor<float> intermediateTensorGm;

    bool align_corners = false;
    bool isAicAvilable = false;
    int64_t subIdx = 0;
    int64_t blockIdx = 0;
    int64_t aicIdx = 0;
    int64_t slide_size_w = 0;
    float scale_w;

    int64_t need_core_num_w;
    int64_t need_core_num_aic;

    uint32_t radio_matrix_size_w;

    int64_t eachCoreSlideNumW;
    int64_t tailStartSlideNumW;
    int64_t slideNumW;
    int64_t groupCoreNumW;
    int64_t tailAvergingRowsW;
    int64_t remainderW;

    int64_t slideStart_w = 0;
    int64_t slideEnd_w = 0;
    int64_t tailSlideStart_w = 0;
    int64_t tailSlideEnd_w = 0;
    int64_t tailRowStart_w = 0;
    int64_t tailRowEnd_w = 0;

    int64_t input_shapes[3] = {0, 0, 0};
    int64_t output_shapes[3] = {0, 0, 0};

    uint32_t maxDataCount = {0};

    TQue<QuePosition::VECIN, 1> float32Queue;

    uint32_t maxCastDataCount = {0};

    int64_t workSpaceRadioOffset = 0;
    int64_t singleCoreK = 0;
    int64_t singleCoreKTiling = 0;
    int64_t xMin = 0;

    int64_t mPerTime;
    int64_t loopTimes;
    int64_t loopTail;
    int64_t inputUbSize;
    int64_t outputUbSize;
    int64_t numPerBlock;
    int64_t matmulLoopTimes;
    int64_t matmulBlockTail;
    int64_t matmulBlockPerTime;

    int64_t loopTailTimes;
    int64_t loopTailTail;
    int64_t remainderMatmulLoopTimes;
    int64_t remainderMatmulBlockTail;
    int64_t remainderLoopTailTimes;
    int64_t remainderLoopTailTail;

    int64_t inputWorkStartOffset_0 = 0;
    int64_t outputWorkStartOffset_0 = 0;
    int64_t inputH = 0;
    int64_t totalPerCore = 0;
    int64_t singleCoreN = 0;
    int64_t aiv_0_calc_num = 0;
    int64_t inputWorkStartOffsetAic = 0;
    int64_t outputWorkStartOffsetAic = 0;
    int64_t mmInputNum = 0;
};

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::Init(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace, const UpsampleLinear1dTilingData *tilingData)
{
    blockIdx = GetBlockIdx();
    subIdx = blockIdx % 2;
    ParseTilingData(tilingData);
    getSlideRange();
    if (!FloatEqual(scale_w, 1.0)) {
        pipe->InitBuffer(inputBuf, inputUbSize);
        pipe->InitBuffer(outputBuf, outputUbSize);
        pipe->InitBuffer(radioQueue, BUFFER_NUM, radio_matrix_size_w * sizeof(float));
    }
    intermediateTensorGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    inTensorsGM.SetGlobalBuffer((__gm__ T *)input);
    outTensorsGM.SetGlobalBuffer((__gm__ T *)output);
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::PreLoad(
    int64_t inOffset, int64_t outOffset, int64_t numCol, uint16_t numRow) 
{
    if (numRow <= 0) {
        return ;
    }
    uint32_t numColAlign = (numCol + numPerBlock - 1) / numPerBlock * numPerBlock;
    uint32_t calCount = numRow * numColAlign;

    LocalTensor<float> inputLocalFp32 = inputBuf.Get<float>();
    DataCopyExtParams copyInParams{static_cast<uint16_t>(numRow), static_cast<uint32_t>(numCol * sizeof(T)), static_cast<uint32_t>((input_shapes[2] - numCol) * sizeof(T)), 0, 0};
    DataCopyPadExtParams<T> padParams{true, static_cast<uint8_t>(0), static_cast<uint8_t>(numColAlign - numCol), static_cast<T>(0.0)};
    
    event_t event_v_mte2_0 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::V_MTE2));
    LocalTensor<T> inputLocal = inputLocalFp32.ReinterpretCast<T>()[calCount];
    DataCopyPad(inputLocal, inTensorsGM[inOffset], copyInParams, padParams);
    SetFlag<HardEvent::V_MTE2>(event_v_mte2_0);
    WaitFlag<HardEvent::V_MTE2>(event_v_mte2_0);

    event_t event_mte2_v_0 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(event_mte2_v_0);
    WaitFlag<HardEvent::MTE2_V>(event_mte2_v_0);

    Cast(inputLocalFp32, inputLocal, RoundMode::CAST_NONE, calCount);
    PipeBarrier<PIPE_V>();
    
    // event_t event_mte2_mte3_1 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE2_MTE3));
    // SetFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_1);
    // WaitFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_1);

    // event_t event_v_mte3_0 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::V_MTE3));
    // SetFlag<HardEvent::V_MTE3>(event_v_mte3_0);
    // WaitFlag<HardEvent::V_MTE3>(event_v_mte3_0);

    DataCopyExtParams copyOutParams{static_cast<uint16_t>(numRow), static_cast<uint32_t>(numCol * sizeof(float)), static_cast<uint32_t>(((numColAlign - numCol) * sizeof(float)) / 32), 0, 0};
    DataCopyPad(intermediateTensorGm[outOffset], inputLocalFp32, copyOutParams);
    
    // event_t event_mte3_mte2_1 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE3_MTE2));
    // SetFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_1);
    // WaitFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_1);
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::AfterMatMul(
    int64_t inOffset, int64_t outOffset, int64_t numCol, uint16_t numRow) 
{
    if (numRow <= 0) {
        return ;
    }
    uint32_t calCount = numRow * slide_size_w;
    // event_t event_v_mte2_1 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::V_MTE2));
    // SetFlag<HardEvent::V_MTE2>(event_v_mte2_1);
    // WaitFlag<HardEvent::V_MTE2>(event_v_mte2_1);

    LocalTensor<float> outputLocalFp32 = outputBuf.Get<float>();
    LocalTensor<T> outputLocal = outputLocalFp32.ReinterpretCast<T>();
    DataCopy(outputLocalFp32, intermediateTensorGm[inOffset], calCount);
    event_t event_mte2_v_1 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(event_mte2_v_1);
    WaitFlag<HardEvent::MTE2_V>(event_mte2_v_1);
    if constexpr (std::is_same<T, half>::value) {
        Cast(outputLocal, outputLocalFp32, RoundMode::CAST_NONE, calCount);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        Cast(outputLocal, outputLocalFp32, RoundMode::CAST_RINT, calCount);
    } 
    PipeBarrier<PIPE_V>();
    // event_t event_mte2_mte3_3 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE2_MTE3));
    // SetFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_3);
    // WaitFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_3);

    // event_t event_v_mte3_1 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::V_MTE3));
    // SetFlag<HardEvent::V_MTE3>(event_v_mte3_1);
    // WaitFlag<HardEvent::V_MTE3>(event_v_mte3_1);

    DataCopyExtParams copyOutParams{
        static_cast<uint16_t>(numRow),
        static_cast<uint32_t>(numCol * sizeof(T)),
        static_cast<uint32_t>(((slide_size_w - numCol) * sizeof(T)) / 32),
        static_cast<uint32_t>((output_shapes[2] - numCol) * sizeof(T)),
        0
    };
    DataCopyPad(outTensorsGM[outOffset], outputLocal, copyOutParams);
    // event_t event_mte3_mte2_3 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE3_MTE2));
    // SetFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_3);
    // WaitFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_3);
}
template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::calculateRadio(
    int64_t loopIndex, int64_t length, int64_t& xMin, int64_t& singleCoreK, 
    float scale_w, bool align_corners, int64_t wIn, int64_t slide_size_w)
{
    if(subIdx == 1) {
        return ;
    }
    calculateSingleCoreK();
    LocalTensor<float> radioTensor = radioQueue.AllocTensor<float>();
    Duplicate(radioTensor, (float)0.0, radioTensor.GetSize());
    event_t eventIDVToS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
    calculateRadioTensorW(index, length, radioTensor, xMin, singleCoreK, scale_w, align_corners, input_shapes[2], slide_size_w, pipe);
    radioQueue.EnQue(radioTensor);
    copyRadioTensorToGm(0);
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::Process()
{
    if (FloatEqual(scale_w, 1.0) || blockIdx >= need_core_num_w) {
        if constexpr (!std::is_same<T, float>::value) {
            if ASCEND_IS_AIV {
                CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
                CrossCoreWaitFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
            }
            if (isAicAvilable) {
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
                    CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
                }
            }
        }
        return ;
    }
    if constexpr (std::is_same<T, float>::value) {
        if (slideStart_w < slideEnd_w) {
            for (int64_t index = slideStart_w; index < slideEnd_w; index += slide_size_w) {
                int16_t length = Min(slide_size_w, slideEnd_w - index);
                // 计算系数矩阵
                calculateRadioTensorW(index, length, radioTensor, xMin, singleCoreK, scale_w, align_corners, input_shapes[2], slide_size_w, pipe);
                radioQueue.EnQue(radioTensor);
                copyRadioTensorToGm(0);
                calculateWidthExtensionFloat(index, 0, 0);
            }
        }

        // 处理尾块部分数据
        if (tailSlideStart_w < tailSlideEnd_w) {
            for (int64_t index = tailSlideStart_w; index < tailSlideEnd_w; index += slide_size_w) {
                int16_t length = Min(slide_size_w, tailSlideEnd_w - index);
                LocalTensor<float> radioTensor = radioQueue.AllocTensor<float>();
                calculateRadioTensorW(index, length, radioTensor, xMin, singleCoreK, scale_w, align_corners, input_shapes[2], slide_size_w, pipe);
                radioQueue.EnQue(radioTensor);
                copyRadioTensorToGm(0);
                calculateWidthExtensionFloat(index, tailRowStart_w, tailRowEnd_w);
            }
        }
    } else {
        if ASCEND_IS_AIV {
            WDirectionExpansion(slideStart_w, slideEnd_w, false);
            WDirectionExpansion(tailSlideStart_w, tailSlideEnd_w, true);
        }
        if (isAicAvilable) {
            if ASCEND_IS_AIC {
                doAicMM();
            }
        }
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::WDirectionExpansion(int64_t startNum, int64_t endNum, bool isTail)
{
    int64_t rowOffset = isTail ? tailRowStart_w : 0;
    int64_t mmLoopTimes = isTail ? remainderMatmulLoopTimes : matmulLoopTimes;
    int64_t mmBlockTail = isTail ? remainderMatmulBlockTail : matmulBlockTail;
    int64_t mmLoopTailTimes = isTail ? remainderLoopTailTimes : loopTailTimes;
    int64_t mmLoopTailNum = isTail ? remainderLoopTailTail : loopTailTail;
    printf(" isAicAvilable=%d, blockIdx=%d, subIdx=%d \n\n", isAicAvilable ? 1 : 0, blockIdx, subIdx);
    if (startNum < endNum) {
        for (int64_t index = startNum; index < endNum; index += slide_size_w) {
            int16_t length = Min(slide_size_w, endNum - index);
            calculateRadio(index, length, xMin, singleCoreK, scale_w, align_corners, input_shapes[2], slide_size_w);
            RowLoopFunc(index, length, rowOffset, mmLoopTimes, mmBlockTail, mmLoopTailTimes, mmLoopTailNum);
        }
    } else {
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
        }
        if (isAicAvilable) {
            if ASCEND_IS_AIC {
                CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
            }
        }
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::calculateWidthExtensionFloat(
    int64_t tensorCIndex, int64_t rowStart, int64_t rowEnd)
{
    if (singleCoreK <= 0) {
        return ;
    }
    int64_t singleCoreM = matmulTiling_w->singleCoreM;
    // 尾块batch分批处理
    if (rowEnd != 0) {
        singleCoreM = rowEnd - rowStart;
    }
    matmulW.SetOrgShape(singleCoreM, singleCoreN, input_shapes[2], singleCoreK, output_shapes[2]);
    matmulW.SetSingleShape(singleCoreM, singleCoreN, singleCoreK);

    if (tensorCIndex + slide_size_w > output_shapes[2]) {
        matmulW.SetTail(singleCoreM, output_shapes[2] - tensorCIndex, singleCoreK);
    }
    int64_t xIndex = xMin + rowStart * input_shapes[2];
    int64_t tensorCIndexWithOffset = tensorCIndex + rowStart * output_shapes[2];

    matmulW.SetTensorA(inTensorsGM[xIndex], false);
    matmulW.SetTensorB(intermediateTensorGm[workSpaceRadioOffset], false);
    matmulW.IterateAll(outTensorsGM[tensorCIndexWithOffset], false);
    matmulW.End();

    event_t eventID3 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventID3);
    WaitFlag<HardEvent::MTE3_MTE2>(eventID3);
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::part1(uint64_t inputWorkStartOffset, int64_t rowOffset, int64_t m_i)
{
    if(subIdx == 1) {
        inputWorkStartOffset = inputWorkStartOffset + aiv_0_calc_num * singleCoreK;
    }
    int64_t preOutOffset = inputWorkStartOffset;
    int64_t rowNum = 0;
    bool isOk = matmulBlockPerTime == mPerTime && loopTimes == 1 && (subIdx != 0);
    if (!isOk) {
        for (int64_t ii = 0; ii < loopTimes; ii ++) {
            int64_t rowStart = Min(rowOffset + m_i * matmulBlockPerTime + ii * mPerTime, inputH);
            int64_t rowEnd = Min(rowStart + mPerTime, inputH);
            int64_t preInOffset = rowStart * input_shapes[2] + xMin;
            preOutOffset = preOutOffset + rowNum * singleCoreK;
            rowNum = rowEnd - rowStart;
            PreLoad(preInOffset, preOutOffset, singleCoreK, rowNum);
        }
    }
    if(((loopTail > 0 && subIdx == 1) && loopTimes > 0) || (loopTimes == 0 && subIdx == 0)) {
        int64_t rowStart = Min(rowOffset + m_i * matmulBlockPerTime + loopTimes * mPerTime, inputH);
        int64_t rowEnd = Min(rowStart + loopTail, inputH);
        int64_t preInOffset = rowStart * input_shapes[2] + xMin;
        preOutOffset = preOutOffset + rowNum * singleCoreK;
        rowNum = rowEnd - rowStart;
        PreLoad(preInOffset, preOutOffset, singleCoreK, rowNum);
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::part3(uint64_t outputWorkStartOffset, int64_t rowOffset, int64_t m_i, int64_t index, int16_t length)
{   
    if(subIdx == 1) {
        outputWorkStartOffset = outputWorkStartOffset + aiv_0_calc_num * slide_size_w;
    }
    int64_t afterInOffset = outputWorkStartOffset;
    int64_t rowNum = 0;
    bool isOk = matmulBlockTail == mPerTime && loopTailTimes == 1 && (subIdx != 0);
    if (!isOk) {
        for (int64_t ii = 0; ii < loopTimes; ii ++) {
            int64_t rowStart = Min(rowOffset + m_i * matmulBlockPerTime + ii * mPerTime, inputH);
            int64_t rowEnd = Min(rowStart + mPerTime, inputH);
            int64_t afterOutOffset = rowStart * output_shapes[2] + index;
            afterInOffset = afterInOffset + rowNum * slide_size_w;
            rowNum = rowEnd - rowStart;
            AfterMatMul(afterInOffset, afterOutOffset, length, rowNum);
        }
    }
    if(((loopTail > 0 && subIdx == 1) && loopTimes > 0) || (loopTimes == 0 && subIdx == 0)) {
        int64_t rowStart = Min(rowOffset + m_i * matmulBlockPerTime + loopTimes * mPerTime, inputH);
        int64_t rowEnd = Min(rowStart + loopTail, inputH);
        int64_t afterOutOffset = rowStart * output_shapes[2] + index;
        afterInOffset = afterInOffset + rowNum * slide_size_w;
        rowNum = rowEnd - rowStart;
        AfterMatMul(afterInOffset, afterOutOffset, length, rowNum);
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::tailPart1(uint64_t inputWorkStartOffset, int64_t rowOffset, int64_t mmLoopTimes, int64_t mmLoopTailTimes, int64_t mmLoopTailNum)
{
    int64_t rowNum = 0;
    if(subIdx == 1) {
        inputWorkStartOffset = inputWorkStartOffset + aiv_0_calc_num * singleCoreK;
    }
    int64_t preOutOffset = inputWorkStartOffset;
    bool isOk = matmulBlockTail == mPerTime && loopTailTimes == 1 && (subIdx != 0);
    if (!isOk) {
        for (int64_t ii = 0; ii < mmLoopTailTimes; ii ++) {
            int64_t rowStart = Min(rowOffset + mmLoopTimes * matmulBlockPerTime + ii * mPerTime, inputH);
            int64_t rowEnd = Min(rowStart + mPerTime, inputH);
            int64_t preInOffset = rowStart * input_shapes[2] + xMin;
            preOutOffset = preOutOffset + rowNum * singleCoreK;
            rowNum = rowEnd - rowStart;
            PreLoad(preInOffset, preOutOffset, singleCoreK, rowNum);
        }
    }
    if(((mmLoopTailNum > 0 && subIdx == 1) && mmLoopTailTimes > 0) || (mmLoopTailTimes == 0 && subIdx == 0)) {
        int64_t rowStart = Min(rowOffset + mmLoopTimes * matmulBlockPerTime + mmLoopTailTimes * mPerTime, inputH);
        int64_t rowEnd = Min(rowStart + mmLoopTailNum, inputH);
        int64_t preInOffset = rowStart * input_shapes[2] + xMin;
        preOutOffset = preOutOffset + rowNum * singleCoreK;
        rowNum = rowEnd - rowStart;
        PreLoad(preInOffset, preOutOffset, singleCoreK, rowNum);
    }
    
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::tailPart3(uint64_t outputWorkStartOffset, int64_t rowOffset, int64_t index, int16_t length, int64_t mmLoopTimes, int64_t mmLoopTailTimes, int64_t mmLoopTailNum)
{
    if(subIdx == 1) {
        outputWorkStartOffset = outputWorkStartOffset + aiv_0_calc_num * slide_size_w;
    }
    int64_t afterInOffset = outputWorkStartOffset;
    int64_t rowNum = 0;
    bool isOk = matmulBlockTail == mPerTime && loopTailTimes == 1 && (subIdx != 0);
    if (!isOk) {
        for (int64_t ii = 0; ii < mmLoopTailTimes; ii ++) {
            int64_t rowStart = Min(rowOffset + mmLoopTimes * matmulBlockPerTime + ii * mPerTime, inputH);
            int64_t rowEnd = Min(rowStart + mPerTime, inputH);
            int64_t afterOutOffset = rowStart * output_shapes[2] + index;
            afterInOffset = afterInOffset + rowNum * slide_size_w;
            rowNum = rowEnd - rowStart;
            AfterMatMul(afterInOffset, afterOutOffset, length, rowNum);
        }
    }
    if(((mmLoopTailNum > 0 && subIdx == 1) && mmLoopTailTimes > 0) || (mmLoopTailTimes == 0 && subIdx == 0)) {
        int64_t rowStart = Min(rowOffset + mmLoopTimes * matmulBlockPerTime + mmLoopTailTimes * mPerTime, inputH);
        int64_t rowEnd = Min(rowStart + mmLoopTailNum, inputH);
        int64_t afterOutOffset = rowStart * output_shapes[2] + index;
        afterInOffset = afterInOffset + rowNum * slide_size_w;
        rowNum = rowEnd - rowStart;
        AfterMatMul(afterInOffset, afterOutOffset, length, rowNum);
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::RowLoopFunc(int64_t index, int16_t length, int64_t rowOffset, int64_t mmLoopTimes, int64_t mmBlockTail, int64_t mmLoopTailTimes, int64_t mmLoopTailNum)
{
    for (int64_t m_i = 0; m_i < mmLoopTimes; m_i ++) {
    
        part1(inputWorkStartOffset_0, rowOffset, m_i);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
        part3(outputWorkStartOffset_0, rowOffset, m_i, index, length);
    }

    if (mmBlockTail > 0) {
        tailPart1(inputWorkStartOffset_0, rowOffset, mmLoopTimes, mmLoopTailTimes, mmLoopTailNum);
        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
        CrossCoreWaitFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
        tailPart3(outputWorkStartOffset_0, rowOffset, index, length, mmLoopTimes, mmLoopTailTimes, mmLoopTailNum);
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::copyRadioTensorToGm(int8_t direction)
{
    // 系数矩阵从ub拷贝到GM
    LocalTensor<float> radioTensor = radioQueue.DeQue<float>();
    DataCopy(intermediateTensorGm[workSpaceRadioOffset], radioTensor, radioTensor.GetSize());
    event_t eventID2 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventID2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventID2);
    radioQueue.FreeTensor(radioTensor);
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::doAicMM()
{
    if (slideStart_w < slideEnd_w) {
        for (int64_t index = slideStart_w; index < slideEnd_w; index += slide_size_w) {
            int16_t length = Min(slide_size_w, slideEnd_w - index);
            calculateSingleCoreK(index, length, xMin, singleCoreK, scale_w, align_corners, input_shapes[2]);
            for (int64_t m_i = 0; m_i < matmulLoopTimes; m_i ++) {
                CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
                calculateWidthExtension();
                CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
                
            }
            if (matmulBlockTail > 0) {
                CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
                calculateWidthExtension();
                CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
            }
        }
    }

    if (tailSlideStart_w < tailSlideEnd_w) {
        for (int64_t index = tailSlideStart_w; index < tailSlideEnd_w; index += slide_size_w) {
            int16_t length = Min(slide_size_w, tailSlideEnd_w - index);
            calculateSingleCoreK(index, length, xMin, singleCoreK, scale_w, align_corners, input_shapes[2]);
            for (int64_t m_i = 0; m_i < remainderMatmulLoopTimes; m_i ++) {
                CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
                calculateWidthExtension();
                CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
                
            }
            if (remainderMatmulBlockTail > 0) {
                CrossCoreWaitFlag<SYNC_MODE2, PIPE_MTE3>(VEC_FLAG_ID_0);
                calculateWidthExtension();
                CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(VEC_FLAG_ID_1);
            }
        }
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::calculateWidthExtension(
    int64_t tensorCIndex, int64_t singleCoreM, uint64_t inputWorkStartOffset, uint64_t outputWorkStartOffset)
{
    if (singleCoreK > 0) {
        // 尾块batch分批处理
        matmulW.SetOrgShape(matmulBlockPerTime, singleCoreN, singleCoreK, singleCoreK, singleCoreN);
        matmulW.SetSingleShape(matmulBlockPerTime, singleCoreN, singleCoreK);
        matmulW.SetTensorA(intermediateTensorGm[inputWorkStartOffsetAic], false);
        matmulW.SetTensorB(intermediateTensorGm[workSpaceRadioOffset], false);
        matmulW.IterateAll(intermediateTensorGm[outputWorkStartOffsetAic], false);
        matmulW.End();

        event_t eventID3 = static_cast<event_t>(GetTPipePtr()=>FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventID3);
        WaitFlag<HardEvent::MTE3_MTE2>(eventID3);
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::ParseTilingData(const UpsampleLinear1dTilingData *tilingData)
{
    align_corners = tilingData->align_corners;
    slide_size_w = tilingData->slide_size_w;
    scale_w = tilingData->scale_w;
    
    need_core_num_w = tilingData->need_core_num_w;
    need_core_num_aic = (need_core_num_w + 1) / 2;
    aicIdx = (blockIdx / 2);
    
    for (int8_t i = 0; i < 3; i++) {
        output_shapes[i] = tilingData->output_shapes[i];
        input_shapes[i] = tilingData->input_shapes[i];
        printf("i=%d, input_shapes[i]=%d, output_shapes[i]=%d \n", i, input_shapes[i], output_shapes[i]);
    }

    radio_matrix_size_w = tilingData->radio_matrix_size_w;
    numPerBlock = tilingData->blockSizeNum;
    
    eachCoreSlideNumW = tilingData->eachCoreSlideNumW;
    tailStartSlideNumW = tilingData->tailStartSlideNumW;
    slideNumW = tilingData->slideNumW;
    groupCoreNumW = tilingData->groupCoreNumW;
    tailAvergingRowsW = tilingData->tailAvergingRowsW;
    remainderW = tilingData->remainderW;
    
    mPerTime = tilingData->mPerTime;
    loopTimes = tilingData->loopTimes;
    loopTail = tilingData->loopTail;
    
    loopTailTimes = tilingData->loopTailTimes;
    loopTailTail = tilingData->loopTailTail;
    remainderLoopTailTimes = tilingData->remainderLoopTailTimes;
    remainderLoopTailTail = tilingData->remainderLoopTailTail;
    
    inputUbSize = tilingData->inputUbSize;
    outputUbSize = tilingData->outputUbSize;
    matmulLoopTimes = tilingData->matmulLoopTimes;
    matmulBlockTail = tilingData->matmulBlockTail;
    remainderMatmulLoopTimes = tilingData->remainderMatmulLoopTimes;
    remainderMatmulBlockTail = tilingData->remainderMatmulBlockTail;
    matmulBlockPerTime = tilingData->matmulBlockPerTime;
    singleCoreKTiling = tilingData->singleCoreK;
    totalPerCore = tilingData->mmtotalPerCoreNum;

    mmInputNum = tilingData->mmInputNum;
    aiv_0_calc_num = loopTimes * mPerTime;
    workSpaceRadioOffset = totalPerCore * aicIdx;
    inputH = tilingData->inputH;

    printf("slide_size_w=%d \n", slide_size_w);
    printf("scale_w=%f \n", scale_w);
    printf("aicIdx=%f \n", aicIdx);
    printf("need_core_num_aic=%d \n", need_core_num_aic);
    printf("need_core_num_w=%d \n", need_core_num_w);
    printf("radio_matrix_size_w=%d \n", radio_matrix_size_w);
    printf("numPerBlock=%d \n", numPerBlock);
    printf("eachCoreSlideNumW=%d \n", eachCoreSlideNumW);
    printf("tailStartSlideNumW=%d \n", tailStartSlideNumW);
    printf("slideNumW=%d \n", slideNumW);
    printf("groupCoreNumW=%d \n", groupCoreNumW);
    printf("tailAvergingRowsW=%d \n", tailAvergingRowsW);
    printf("remainderW=%d \n", remainderW);
    printf("mPerTime=%d \n", mPerTime);
    printf("loopTimes=%d \n", loopTimes);
    printf("loopTail=%d \n", loopTail);
    printf("loopTailTimes=%d \n", loopTailTimes);
    printf("loopTailTail=%d \n", loopTailTail);
    printf("remainderLoopTailTimes=%d \n", remainderLoopTailTimes);
    printf("remainderLoopTailTail=%d \n", remainderLoopTailTail);
    printf("inputUbSize=%d \n", inputUbSize);
    printf("outputUbSize=%d \n", outputUbSize);
    printf("matmulLoopTimes=%d \n", matmulLoopTimes);
    printf("matmulBlockTail=%d \n", matmulBlockTail);
    printf("remainderMatmulLoopTimes=%d \n", remainderMatmulLoopTimes);
    printf("remainderMatmulBlockTail=%d \n", remainderMatmulBlockTail);
    printf("matmulBlockPerTime=%d \n", matmulBlockPerTime);
    printf("singleCoreKTiling=%d \n", singleCoreKTiling);
    printf("totalPerCore=%d \n", totalPerCore);
    printf("mmInputNum=%d \n", mmInputNum);
    printf("inputH=%d \n", inputH);
    printf("workSpaceRadioOffset=%d \n", workSpaceRadioOffset);
    printf("aiv_0_calc_num=%d \n", aiv_0_calc_num);

    if ASCEND_IS_AIV {
        inputWorkStartOffset_0 = totalPerCore * aicIdx + radio_matrix_size_w;
        outputWorkStartOffset_0 = totalPerCore * aicIdx + radio_matrix_size_w + mmInputNum;
        printf("inputWorkStartOffset_0=%d \n", inputWorkStartOffset_0);
        printf("outputWorkStartOffset_0=%d \n", outputWorkStartOffset_0);
    }
    if ASCEND_IS_AIC {
        inputWorkStartOffsetAic = totalPerCore * blockIdx + radio_matrix_size_w;
        outputWorkStartOffsetAic = totalPerCore * blockIdx + radio_matrix_size_w + mmInputNum;
        matmulTiling_w = tilingData->matmulTiling_w;
        matmulW.Init(&matmulTiling_w);
        singleCoreN = matmulTiling_w->singleCoreN;
        isAicAvilable = blockIdx < need_core_num_aic;
        printf("inputWorkStartOffsetAic=%d \n", inputWorkStartOffsetAic);
        printf("outputWorkStartOffsetAic=%d \n", outputWorkStartOffsetAic);
        printf("singleCoreN=%d \n", singleCoreN);
    }
}

template <typename T>
__aicore__ inline void UpsampleLinear1dND<T>::getSlideRange()
{
    slideStart_w = blockIdx * eachCoreSlideNumW * slide_size_w;
    slideEnd_w = Min((Min((blockIdx + 1) * eachCoreSlideNumW, slideNumW)) * slide_size_w, output_shapes[2]);
    int64_t groupIndex = groupCoreNumW > 0 ? blockIdx / groupCoreNumW : 0;
    if (groupIndex < remainderW) {
        tailSlideStart_w = (tailStartSlideNumW + groupIndex) * slide_size_w;
        tailSlideEnd_w = Min(tailSlideStart_w + slide_size_w, output_shapes[2]);
        int64_t blockIdxInGroup = groupCoreNumW > 0 ? blockIdx % groupCoreNumW : 0;
        tailRowStart_w = blockIdxInGroup * tailAvergingRowsW;
        tailRowEnd_w = Min(tailRowStart_w + tailAvergingRowsW, inputH);
    }
}

}  // namespace UpsampleLinear1d

#endif  // UPSAMPLE_LINEAR1D