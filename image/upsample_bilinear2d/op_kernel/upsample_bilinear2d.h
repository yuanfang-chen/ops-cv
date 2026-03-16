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
 * \file upsample_bilinear2d.h
 * \brief
 */
#ifndef UPSAMPLE_BILINEAR2D
#define UPSAMPLE_BILINEAR2D

#include <type_traits>
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#ifdef __CCE_KT_TEST__
#include "../../upsample_linear1d/op_kernel/upsample_linear_common.h"
#else
#include "../upsample_linear1d/upsample_linear_common.h"
#endif

namespace UpsampleBilinear2d {
using namespace AscendC;

constexpr int32_t NO_BUFFER_NUM = 1;
static constexpr int64_t MAX_CAST_ELENUM = 3072;
static constexpr int64_t MAX_COPY_PAD_COUNT = 3072;

constexpr uint32_t BYTE_LEN_4 = 4;

constexpr uint32_t ONE_BLOCK_SIZE = 32;
constexpr uint32_t ADDR_ALIGN_SIZE = 128;
constexpr uint32_t HALF_ONE_BLK_SIZE = 16;
constexpr uint32_t FLOAT_ONE_BLK_SIZE = 8;

constexpr MatmulConfig MDL_CFG = GetMDLConfig(true, false, 0, false, false, false, true);

template <typename T>
class UpsampleBilinear2dND {
public:
    TPipe pipe;

    matmul::Matmul<
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>, MDL_CFG>
        matmulW;

    matmul::Matmul<
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>, MDL_CFG>
        matmulH;

    __aicore__ inline UpsampleBilinear2dND(){};

    __aicore__ inline void Init(
        GM_ADDR input, GM_ADDR output, GM_ADDR workspace, UpsampleBilinear2dTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(UpsampleBilinear2dTilingData* tilingData);
    __aicore__ inline void calKValuAndOffset(int32_t taskWId, int32_t taskHId);

    __aicore__ inline void calculateRadioTensor();
    __aicore__ inline void copyRadioTensorToGm();

    __aicore__ inline void calculateWidthExtension(int32_t taskWId, int32_t taskHId, int64_t batchId);
    __aicore__ inline void calculateHeightExtension(int32_t taskWId, int32_t taskHId, int64_t batchId);

    __aicore__ inline void castInputTensor(int32_t taskWId, int32_t taskHId, int64_t batchId);
    __aicore__ inline void castOutputTensor(int32_t taskWId, int32_t taskHId, int64_t batchId);
    __aicore__ inline void castInputTensorHgroupProcess(
        uint64_t eleOffset, uint64_t outOffset, int32_t curCalElenum, uint16_t groupNum);
    __aicore__ inline void castOutputTensorHgroupProcess(
        uint64_t eleOffset, uint64_t outOffset, int32_t curCalElenum, uint16_t groupNum);

private:
    TBuf<TPosition::VECCALC> castBuf;
    TQue<QuePosition::VECOUT, NO_BUFFER_NUM> radioQueue;

    GlobalTensor<T> inTensorGM;
    GlobalTensor<T> outTensorGM;
    GlobalTensor<float> castTensorGm;
    GlobalTensor<float> intermediateTensorGm;
    GlobalTensor<float> radioTensorGm;

    bool alignCorners = false;
    int64_t blockIdx = 0;
    int64_t slideSizeW = 0;
    int64_t slideSizeH = 0;
    float scaleW;
    float scaleH;

    int64_t maxInterpSize = 2;

    int64_t needCoreNum;
    int64_t eachCoreTaskNum;
    int64_t taskRemainderNum;
    int64_t taskNumW;
    int64_t taskNumH;
    int64_t inputShapes[4] = {0, 0, 0, 0};
    int64_t outputShapes[4] = {0, 0, 0, 0};

    int64_t batchNum = 0;
    int64_t aveBatch = 1;
    int64_t groupCoreNum;
    int64_t tailAvergingBatch;

    int64_t wKval = 0;
    int64_t hKval = 0;
    int64_t WMin = 0;
    int64_t HMin = 0;
    int64_t wOffset = 0;
    int64_t hOffset = 0;
    int16_t lengthW = 0;
    int16_t lengthH = 0;

    uint64_t castMatrixSize;
    uint32_t radioMatrixSizeW;
    uint32_t radioMatrixSizeH;
    uint64_t intermediateMatrixSize;

    int64_t intermediateMatrixOffset = 0;
    int64_t castMatrixOffset = 0;
    int64_t radioMatrixOffset = 0;
};

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::Init(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace, UpsampleBilinear2dTilingData* tilingData)

{
    if (g_coreType == AscendC::AIC) {
        blockIdx = GetBlockIdx();
    } else {
        blockIdx = GetBlockIdx() / 2;
    }

    ParseTilingData(tilingData);

    inTensorGM.SetGlobalBuffer((__gm__ T*)input);
    outTensorGM.SetGlobalBuffer((__gm__ T*)output);

    // wksp : [(raido_M, radioH) , ... , (raido_M, radioH) || intermediate ... intermediate || cast ...  cast]
    radioTensorGm.SetGlobalBuffer((__gm__ float*)workspace);
    intermediateTensorGm.SetGlobalBuffer(
        (__gm__ float*)workspace + (radioMatrixSizeW + radioMatrixSizeH) * needCoreNum);
    if constexpr (!std::is_same_v<T, float>) {
        castTensorGm.SetGlobalBuffer(
            (__gm__ float*)workspace + (radioMatrixSizeW + radioMatrixSizeH + intermediateMatrixSize) * needCoreNum);
    }
    
    // no db 24KB 最大单行输入不会超过800
    pipe.InitBuffer(castBuf, MAX_CAST_ELENUM * 2 * sizeof(float));
    //最大系数矩阵为 80KB * 2  160KB
    pipe.InitBuffer(radioQueue, NO_BUFFER_NUM, (radioMatrixSizeW + radioMatrixSizeH) * sizeof(float));
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::Process()
{
    if (blockIdx >= needCoreNum || GetSubBlockIdx() == 1) {
        return;
    }

    int32_t taskId = 0;
    int32_t taskWId = 0;
    int32_t taskHId = 0;

    // eachCoreTaskNum = (blockIdx < taskRemainderNum) ? eachCoreTaskNum + 1 : eachCoreTaskNum;

    for (int64_t i = 0; i < eachCoreTaskNum; i++) {
        taskId = i * needCoreNum + blockIdx;
        taskWId = taskId % taskNumW;
        taskHId = taskId / taskNumW;

        calKValuAndOffset(taskWId, taskHId);
        calculateRadioTensor();
        copyRadioTensorToGm();

        for (int64_t batchId = 0; batchId < batchNum; batchId += aveBatch) {
            castInputTensor(taskWId, taskHId, batchId);
            calculateWidthExtension(taskWId, taskHId, batchId);
            calculateHeightExtension(taskWId, taskHId, batchId);
            castOutputTensor(taskWId, taskHId, batchId);
        }
    }

    int64_t groupIndex = groupCoreNum > 0 ? blockIdx / groupCoreNum : 0;
    if (groupIndex < taskRemainderNum) {
        int64_t tailBatchStart = (blockIdx - groupIndex * groupCoreNum) * tailAvergingBatch;
        int64_t tailBatchEnd = Min(tailBatchStart + tailAvergingBatch, batchNum);

        taskId = eachCoreTaskNum * needCoreNum + groupIndex;
        taskWId = taskId % taskNumW;
        taskHId = taskId / taskNumW;

        calKValuAndOffset(taskWId, taskHId);
        calculateRadioTensor();
        copyRadioTensorToGm();

        for (int64_t batchId = tailBatchStart; batchId < tailBatchEnd; batchId += aveBatch) {
            castInputTensor(taskWId, taskHId, batchId);
            calculateWidthExtension(taskWId, taskHId, batchId);
            calculateHeightExtension(taskWId, taskHId, batchId);
            castOutputTensor(taskWId, taskHId, batchId);
        }
    }
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::calKValuAndOffset(int32_t taskWId, int32_t taskHId)
{
    hOffset = taskHId * slideSizeH;
    lengthH = Min(outputShapes[2] - hOffset, slideSizeH);
    HMin = static_cast<int64_t>(getCenterValue(hOffset, scaleH, alignCorners));
    int64_t HMinMaxIdx = Min(HMin + (int64_t)2, inputShapes[2]);
    int64_t HMinSize = Min(Max(HMinMaxIdx - HMin, static_cast<int64_t>(0)), static_cast<int64_t>(2));
    int64_t HMax = static_cast<int64_t>(getCenterValue(hOffset + lengthH - 1, scaleH, alignCorners));
    hKval = Min(HMax - HMin + HMinSize, inputShapes[2]);
    if ((hKval + HMin) > inputShapes[2]) {
        hKval = inputShapes[2] - HMin;
    }

    wOffset = taskWId * slideSizeW;
    lengthW = Min(outputShapes[3] - wOffset, slideSizeW);
    WMin = getCenterValue(wOffset, scaleW, alignCorners);
    int64_t WMax = static_cast<int64_t>(getCenterValue(wOffset + lengthW - 1, scaleW, alignCorners));
    int64_t WMaxNext = Min(WMax + (int64_t)2, inputShapes[3]);
    int64_t WMaxSize = Min(Max(WMaxNext - WMax, static_cast<int64_t>(0)), static_cast<int64_t>(2));
    wKval = Max(WMax - WMin + WMaxSize, (int64_t)1);
    if ((wKval + WMin) > inputShapes[3]) {
        wKval = inputShapes[3] - WMin;
    }
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::calculateRadioTensor()
{
    if (g_coreType == AscendC::AIC || GetSubBlockIdx() == 1) {
        return;
    }

    LocalTensor<float> radioTensor = radioQueue.AllocTensor<float>();
    Duplicate(radioTensor, (float)0.0, radioTensor.GetSize());

    event_t eventIDVToS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);

    LocalTensor<float> radioTensorW = radioTensor[0];
    LocalTensor<float> radioTensorH = radioTensor[radioMatrixSizeW];

    // kWval * lengthW
    if (!FloatEqual(scaleW, 1.0)) {
        for (int64_t i = 0; i < lengthW; i++) {
            float iRelIdx = getCenterValue(wOffset + i, scaleW, alignCorners);
            int64_t iMin = Min(static_cast<int64_t>(iRelIdx), inputShapes[3] - 1);
            int64_t iMax = Min(iMin + (int64_t)1, inputShapes[3] - 1);
            int64_t yIndexOffset = iMin - WMin;
            int64_t indexMin = yIndexOffset * lengthW + i;
            float iLambda1 = 0;
            float iLambda0 = 0;
            int64_t indexMax = 0;
            if (iMin == iMax) {
                radioTensorW.SetValue(indexMin, 1);
            } else {
                iLambda1 = getLambda(iRelIdx, iMin);
                iLambda0 = 1 - iLambda1;
                radioTensorW.SetValue(indexMin, iLambda0);
                indexMax = (1 + yIndexOffset) * lengthW + i;
                radioTensorW.SetValue(indexMax, iLambda1);
            }
        }
    }

    // lengthH * kHval
    if (!FloatEqual(scaleH, 1.0)) {
        for (int64_t i = 0; i < lengthH; i++) {
            float iRelIdx = getCenterValue(i + hOffset, scaleH, alignCorners);
            int64_t iMin = Min(static_cast<int64_t>(iRelIdx), inputShapes[2] - 1);
            int64_t iMax = Min(iMin + (int64_t)1, inputShapes[2] - 1);
            int64_t yIndexOffset = iMin - HMin;
            // lengthH * hKval
            int64_t offset = i * hKval;
            int64_t indexMin = yIndexOffset + offset;
            if (iMin == iMax) {
                radioTensorH.SetValue(indexMin, 1);
            } else {
                float iLambda1 = getLambda(iRelIdx, iMin);
                float iLambda0 = 1 - iLambda1;
                radioTensorH.SetValue(indexMin, iLambda0);
                int64_t indexMax = 1 + yIndexOffset + offset;
                radioTensorH.SetValue(indexMax, iLambda1);
            }
        }
    }

    radioQueue.EnQue(radioTensor);
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::copyRadioTensorToGm()
{
    if (g_coreType == AscendC::AIC || GetSubBlockIdx() == 1) {
        return;
    }
    LocalTensor<float> radioTensor;
    radioTensor = radioQueue.DeQue<float>();
    DataCopy(radioTensorGm[radioMatrixOffset], radioTensor, radioTensor.GetSize());
    event_t eventID2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventID2);
    WaitFlag<HardEvent::MTE3_MTE2>(eventID2);
    radioQueue.FreeTensor(radioTensor);
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::castInputTensorHgroupProcess(
    uint64_t eleOffset, uint64_t outOffset, int32_t curCalElenum, uint16_t groupNum)
{
    uint64_t padNum = CeilA2B(curCalElenum, HALF_ONE_BLK_SIZE) * HALF_ONE_BLK_SIZE - curCalElenum;
    uint32_t strideNum = padNum / FLOAT_ONE_BLK_SIZE;
    if constexpr (std::is_same_v<T, float>) {
        padNum = CeilA2B(curCalElenum, FLOAT_ONE_BLK_SIZE) * FLOAT_ONE_BLK_SIZE - curCalElenum;
        strideNum = 0;
    }

    event_t event_mte3_mte2_0 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_0);
    WaitFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_0);

    LocalTensor<float> inputLocalFp32 = castBuf.Get<float>();
    LocalTensor<T> inputLocal = inputLocalFp32.ReinterpretCast<T>()[MAX_CAST_ELENUM];

    uint32_t inBlockLen = curCalElenum * sizeof(T);
    DataCopyExtParams copyInParams{
        groupNum, inBlockLen, static_cast<uint32_t>((inputShapes[3] - curCalElenum) * sizeof(T)), 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    if (padNum > 0) {
        padParams.isPad = true;
        padParams.rightPadding = padNum;
    }
    DataCopyPad(inputLocal, inTensorGM[eleOffset], copyInParams, padParams);


    if constexpr (std::is_same_v<T, float>) {
        event_t event_mte2_mte3_1 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE3));
        SetFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_1);
        WaitFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_1);

    } else {
        event_t event_mte2_v_0 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event_mte2_v_0);
        WaitFlag<HardEvent::MTE2_V>(event_mte2_v_0);

        Cast(inputLocalFp32, inputLocal, RoundMode::CAST_NONE, (curCalElenum + padNum) * groupNum);

        PipeBarrier<PIPE_V>();
        event_t event_v_mte3_0 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event_v_mte3_0);
        WaitFlag<HardEvent::V_MTE3>(event_v_mte3_0);
    }

    uint32_t outBlockLen = curCalElenum * sizeof(float);
    DataCopyExtParams copyOutParams{groupNum, outBlockLen, strideNum, 0, 0};
    if(FloatEqual(scaleW, 1.0)){
        if constexpr (std::is_same_v<T, float>) {
            DataCopyPad(intermediateTensorGm[outOffset], inputLocal, copyOutParams);
        } else {
            DataCopyPad(intermediateTensorGm[outOffset], inputLocalFp32, copyOutParams);
        }
    }else {
        DataCopyPad(castTensorGm[outOffset], inputLocalFp32, copyOutParams);
    }

    event_t event_mte3_mte2_1 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_1);
    WaitFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_1);
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::castInputTensor(int32_t taskWId, int32_t taskHId, int64_t batchId)
{
    if (g_coreType == AscendC::AIC || GetSubBlockIdx() == 1) {
        return;
    }

    if constexpr (std::is_same_v<T, float>) {
        if(!FloatEqual(scaleW, 1.0))
            return;
    }

    int64_t wLoop = wKval / MAX_CAST_ELENUM;
    int64_t wLoopTailNum = wKval % MAX_CAST_ELENUM;

    int64_t tmp = CeilA2B(wKval, HALF_ONE_BLK_SIZE) * HALF_ONE_BLK_SIZE;
    int64_t aveH = Min<int64_t>(
        MAX_CAST_ELENUM / tmp, Min<int64_t>(Min<int64_t>(MAX_COPY_PAD_COUNT, MAX_CAST_ELENUM / wKval), hKval));
    
    int64_t hLoop = hKval / aveH;
    int64_t remH = hKval % aveH;
    if (remH > 0)
        hLoop += 1;
    
    for (int64_t i = batchId; i < Min<int64_t>(batchId + aveBatch, batchNum); i++) {
        uint64_t offsetIn = inputShapes[2] * inputShapes[3] * i + inputShapes[3] * HMin + WMin;
        uint64_t offsetOut = castMatrixOffset + hKval * wKval * (i - batchId);
        if(FloatEqual(scaleW, 1.0)){
            offsetIn = inputShapes[2] * inputShapes[3] * i + inputShapes[3] * HMin + wOffset;
            offsetOut = intermediateMatrixOffset + hKval * lengthW * (i - batchId);
            wKval = lengthW;
        }
        if (wLoop == 0) {
            for (int32_t j = 0; j < hLoop; j++) {
                uint16_t hCount = aveH * (j + 1) > hKval ? remH : aveH;
                castInputTensorHgroupProcess(offsetIn, offsetOut, wKval, hCount);
                offsetIn += inputShapes[3] * aveH;
                offsetOut += wKval * aveH;
            }
        } else {
            // 超大wKval时，行lopp = 1
            for (int32_t k = 0; k < wLoop; k++) {
                castInputTensorHgroupProcess(offsetIn, offsetOut, MAX_CAST_ELENUM, 1);
                offsetIn += MAX_CAST_ELENUM;
                offsetOut += MAX_CAST_ELENUM;
            }
            if (wLoopTailNum > 0) {
                castInputTensorHgroupProcess(offsetIn, offsetOut, wLoopTailNum, 1);
                offsetIn += wLoopTailNum;
                offsetOut += wLoopTailNum;
            }
            offsetIn += inputShapes[3] - wKval;
        }
    }
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::castOutputTensorHgroupProcess(
    uint64_t eleOffset, uint64_t outOffset, int32_t curCalElenum, uint16_t groupNum)
{
    uint32_t resBlockNum = CeilA2B(curCalElenum, HALF_ONE_BLK_SIZE);
    uint32_t srcBlockNum = CeilA2B(curCalElenum, FLOAT_ONE_BLK_SIZE);

    event_t event_mte3_mte2_2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_2);
    WaitFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_2);

    LocalTensor<float> outputLocalFp32 = castBuf.Get<float>();
    LocalTensor<T> outputLocal = outputLocalFp32.ReinterpretCast<T>();

    uint32_t inBlockLen = curCalElenum * sizeof(float);
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    if constexpr (std::is_same_v<T, float>) {
        DataCopyExtParams copyInParams = {groupNum, inBlockLen, 0, 0, 0};
        DataCopyPad(outputLocal, intermediateTensorGm[eleOffset], copyInParams, padParams);

        event_t event_mte2_mte3_2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_MTE3));
        SetFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_2);
        WaitFlag<HardEvent::MTE2_MTE3>(event_mte2_mte3_2);
    } else {
        DataCopyExtParams copyInParams{groupNum, inBlockLen, 0, resBlockNum * 2 - srcBlockNum, 0};
        DataCopyPad(outputLocalFp32, castTensorGm[eleOffset], copyInParams, padParams);

        event_t event_mte2_v_1 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(event_mte2_v_1);
        WaitFlag<HardEvent::MTE2_V>(event_mte2_v_1);

        if constexpr (std::is_same<T, half>::value) {
            Cast(outputLocal, outputLocalFp32, RoundMode::CAST_NONE, resBlockNum * 2 * FLOAT_ONE_BLK_SIZE * groupNum);
        } else if constexpr (std::is_same<T, bfloat16_t>::value) {
            Cast(outputLocal, outputLocalFp32, RoundMode::CAST_RINT, resBlockNum * 2 * FLOAT_ONE_BLK_SIZE * groupNum);
        }

        PipeBarrier<PIPE_V>();

        event_t event_v_mte3_1 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(event_v_mte3_1);
        WaitFlag<HardEvent::V_MTE3>(event_v_mte3_1);
    }

    uint32_t outBlockLen = curCalElenum * sizeof(T);
    DataCopyExtParams copyOutParams{
        groupNum, outBlockLen, 0, static_cast<uint32_t>((outputShapes[3] - curCalElenum) * sizeof(T)), 0};
    DataCopyPad(outTensorGM[outOffset], outputLocal, copyOutParams);

    event_t event_mte3_mte2_3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_3);
    WaitFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2_3);
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::castOutputTensor(int32_t taskWId, int32_t taskHId, int64_t batchId)
{
    if (g_coreType == AscendC::AIC || GetSubBlockIdx() == 1) {
        return;
    }

    if constexpr (std::is_same_v<T, float>) {
        if(!FloatEqual(scaleH, 1.0)) return;
    }

    int32_t wNum = (taskWId == taskNumW - 1) ? outputShapes[3] - (taskNumW - 1) * slideSizeW : slideSizeW;
    int32_t hNum = (taskHId == taskNumH - 1) ? outputShapes[2] - (taskNumH - 1) * slideSizeH : slideSizeH;

    int64_t aveH = Min<int64_t>(MAX_CAST_ELENUM / wNum, Min<int64_t>(4095, hNum));
    int64_t hLoop = hNum / aveH;
    int64_t remH = hNum % aveH;
    if (remH > 0)
        hLoop += 1;

    for (int64_t i = batchId; i < Min<int64_t>(batchId + aveBatch, batchNum); i++) {
        uint64_t offsetIn = castMatrixOffset + wNum * hNum * (i - batchId);
        uint64_t offsetOut = 
            outputShapes[3] * slideSizeH * taskHId + slideSizeW * taskWId + outputShapes[2] * outputShapes[3] * i;
        if (FloatEqual(scaleH, 1.0)) {
            // scaleW ≠ 1.0， intermediateMatrix的shape是{hKval， lengthW} 有可能多算一两行
            offsetIn = intermediateMatrixOffset + (i - batchId) * hKval * lengthW;
        }
        for (int32_t j = 0; j < hLoop; j++) {
            uint16_t hCount = aveH * (j + 1) > hNum ? remH : aveH;
            castOutputTensorHgroupProcess(offsetIn, offsetOut, wNum, hCount);
            offsetIn += wNum * aveH;
            offsetOut += outputShapes[3] * aveH;
        }
    }
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::calculateWidthExtension(int32_t taskWId, int32_t taskHId, int64_t batchId)
{
    if (wKval <= 0 || FloatEqual(scaleW, 1.0)) {
        return;
    }

    // hKval, wKval *  wKval, lengthW = hKval, lengthW  ——  对于fp32类型, ka = inputShapes[3]
    int64_t matM = hKval;
    int64_t matN = lengthW;
    int64_t matKa = wKval;
    if constexpr (std::is_same_v<T, float>) {
        matKa = inputShapes[3];
    }
    int64_t matKb = wKval;
    int64_t matKc = lengthW;

    matmulW.SetOrgShape(matM, matN, matKa, matKb, matKc);
    matmulW.SetSingleShape(matM, matN, matKb);

    matmulW.SetTensorB(radioTensorGm[radioMatrixOffset], false);

    for (int64_t i = batchId; i < Min<int64_t>(batchId + aveBatch, batchNum); i++) {
        if constexpr (std::is_same_v<T, float>) {
            matmulW.SetTensorA(inTensorGM[i * inputShapes[2] * inputShapes[3] + inputShapes[3] * HMin + WMin], false);
        } else {
            matmulW.SetTensorA(castTensorGm[castMatrixOffset + (i - batchId) * hKval * wKval], false);
        }
        matmulW.IterateAll(intermediateTensorGm[intermediateMatrixOffset + (i - batchId) * hKval * lengthW], false);
        matmulW.End();
    }
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::calculateHeightExtension(int32_t taskWId, int32_t taskHId, int64_t batchId)
{
    if (hKval <= 0 || FloatEqual(scaleH, 1.0)) {
        return;
    }

    // lengthH, hKval *  hKval, lengthW = lengthH, lengthW  ——  对于fp32类型, kc = outputShapes[3]
    int64_t matM = lengthH;
    int64_t matN = lengthW;
    int64_t matKa = hKval;
    int64_t matKb = hKval;
    int64_t matKc = lengthW;
    if constexpr (std::is_same_v<T, float>) {
        // scaleW == 1.0f 时, 搬入到 intermediateTensorGm
        matKc = outputShapes[3];
    }

    matmulH.SetOrgShape(matM, matN, matKa, matKb, matKc);
    matmulH.SetSingleShape(matM, matN, matKb);

    matmulH.SetTensorA(radioTensorGm[radioMatrixOffset + radioMatrixSizeW], false);

    for (int64_t i = batchId; i < Min<int64_t>(batchId + aveBatch, batchNum); i++) {
        matmulH.SetTensorB(intermediateTensorGm[intermediateMatrixOffset + (i - batchId) * hKval * lengthW], false);
        if constexpr (std::is_same_v<T, float>) {
            matmulH.IterateAll(
                outTensorGM
                    [i * outputShapes[2] * outputShapes[3] + outputShapes[3] * slideSizeH * taskHId +
                     slideSizeW * taskWId],
                false);
        } else {
            matmulH.IterateAll(castTensorGm[castMatrixOffset + (i - batchId) * lengthH * lengthW], false);
        }
        matmulH.End();
    }
}

template <typename T>
__aicore__ inline void UpsampleBilinear2dND<T>::ParseTilingData(UpsampleBilinear2dTilingData* tilingData)
{
    alignCorners = tilingData->align_corners;
    slideSizeW = tilingData->slide_size_w;
    slideSizeH = tilingData->slide_size_h;
    scaleW = tilingData->scale_w;
    scaleH = tilingData->scale_h;

    needCoreNum = tilingData->need_core_num;

    for (int8_t i = 0; i < 4; i++) {
        inputShapes[i] = tilingData->input_shapes[i];
        outputShapes[i] = tilingData->output_shapes[i];
    }

    intermediateMatrixSize = tilingData->intermediate_matrix_size / BYTE_LEN_4;
    castMatrixSize = tilingData->cast_matrix_size / BYTE_LEN_4;
    radioMatrixSizeW = tilingData->radio_matrix_size_w / BYTE_LEN_4;
    radioMatrixSizeH = tilingData->radio_matrix_size_h / BYTE_LEN_4;

    eachCoreTaskNum = tilingData->eachCoreTaskNum;
    taskRemainderNum = tilingData->taskRemainderNum;
    taskNumW = tilingData->taskNumW;
    taskNumH = tilingData->taskNumH;
    aveBatch = tilingData->aveBatch;
    tailAvergingBatch = tilingData->tailAvergingBatch;
    groupCoreNum = tilingData->groupCoreNum;

    batchNum = inputShapes[0] * inputShapes[1];

    intermediateMatrixOffset = blockIdx * intermediateMatrixSize;
    castMatrixOffset = blockIdx * castMatrixSize;
    radioMatrixOffset = blockIdx * (radioMatrixSizeW + radioMatrixSizeH);
}
} // namespace UpsampleBilinear2d

#endif // UPSAMPLE_BILINEAR2D