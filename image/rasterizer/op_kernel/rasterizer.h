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
 * \file rasterizer.h
 * \brief
 */
#ifndef __RASTERIZER_H__
#define __RASTERIZER_H__
#include <limits>
#include "kernel_operator.h"

namespace NsRasterizer {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t NUM_PIXEL = 2 * 1024;
constexpr uint32_t NUM_F_PER_TURN = 8;
constexpr uint32_t NUM_V_PER_F = 3;
constexpr uint32_t NUM_VAL_PER_V = 4;
constexpr uint32_t NUM_VAL_PER_BARY = 3;
constexpr uint32_t NUM_FACES = 1024;
constexpr uint32_t PIXEL_COORDINATE_DIM = 2;
constexpr uint32_t BARYCENTRIC_COORDINATE_DIM = 3;
constexpr int32_t NUM_BIT_UINT8 = 8;
constexpr int32_t LOGIC_COUNT = NUM_PIXEL / NUM_BIT_UINT8 * sizeof(uint8_t) / sizeof(uint16_t);
constexpr float MAGN = static_cast(2 << 17);

constexpr uint32_t TMPBUF_NUM = 4;
constexpr uint32_t BYTENUM_BLOCK = 32;
constexpr uint32_t BYTENUM_REPEAT = 256;
constexpr uint32_t MAX_REPEAT_NUM = 256;

constexpr uint32_t COMPLEX_ELENUM = 2;

constexpr uint32_t ELENUM_BLOCK_FP32 = 8;
constexpr uint32_t ELENUM_REPEAT_FP32 = 64;

constexpr uint32_t MAX_PROC_ELENUM = 1920; // max proc pix num
constexpr uint32_t TRANS_COL_ELENUM = 96; // trans pix num

constexpr uint32_t FACE_VERT_NUM = 3;
constexpr uint32_t VERT_COORD_NUM = 4;
constexpr uint32_t BARY_COORD_NUM = 3;

constexpr float SCREEN_PIX_COEF = 0.5f;

template <typename T>
class Rasterizer {
public:
    __aicore__ inline Rasterizer(){};

    __aicore__ inline void Init( GM_ADDR v, GM_ADDR f, GM_ADDR d, GM_ADDR findices, GM_ADDR barycentric, 
        GM_ADDR workSpace, RasterizerTilingData* tilingData);
    __aicore__ inline void Process(/*参数列表*/);

private:
    __aicore__ inline void InitBuf();
    __aicore__ inline void InitGM();
    __aicore__ inline void CopyInFaces(uint32_t progress, uint32_t curFNum);
    __aicore__ inline void ParseTilingData(RasterizerTilingData* tilingData);
    __aicore__ inline void ComputeZBuffer(uint32_t progress, uint32_t curFNum);
    __aicore__ inline void ProcessZBuffer();
    __aicore__ inline void CopyInVertices(const uint32_t num, const uint32_t count);
    __aicore__ inline void CalcSignedArea(T a0, T a1, T t0, T t1, const uint32_t isBeta, const int32_t count);
    __aicore__ inline void ToScreenCoordinate();
    __aicore__ inline void CalcTriangle(const uint32_t idx, int32_t preFaces);
    __aicore__ inline void CalcBaryCoordinate(T area, const int32_t count);
    __aicore__ inline void CalcMaskInTriangle();
    __aicore__ inline void CalcZBufferMask(int32_t currentFIdx);
    __aicore__ inline void UpdateZBuffer(int32_t currFIdx);
    __aicore__ inline void CalcPixelDepth(T z0, T z1, T z2, int32_t count);
    __aicore__ inline void CopyInZBuffer(int32_t x, int32_t y, int32_t count);
    __aicore__ inline void CopyOutZBuffer(int32_t x, int32_t y, int32_t count);
    __aicore__ inline uint64_t CalcMask(uint32_t idx, LocalTensor<uint16_t>& tensor);

    __aicore__ inline void InitParam();
    __aicore__ inline void InitUbuf();

    __aicore__ inline void GenMaskDataInGM();

    __aicore__ inline void PreProcess(uint32_t loopId, uint32_t curCalPixNum);
    __aicore__ inline void CopyInDepth(uint32_t loopId, uint32_t preLoopId, uint32_t curPrePixNum,  uint32_t pingFlag);
    __aicore__ inline void TransposeDepth(uint32_t curPrePixNum,  uint32_t pingFlag);
    __aicore__ inline void ReduceMinDepth(uint32_t preLoopId, uint32_t curPrePixNum, uint32_t pingFlag);

    __aicore__ inline void GenFindicesAndPreVertData(uint32_t loopId, uint32_t curCalPixNum);
    __aicore__ inline void GetVertData(int32_t faceIdx, uint32_t pixId);

    __aicore__ inline void CalculateBarycentric(uint32_t loopId, uint32_t curCalPixNum);
    __aicore__ inline void GenScreenVertData(uint32_t loopId, uint32_t curCalPixNum);
    __aicore__ inline void CalcSignedArea(uint32_t curCalPixNum);
    __aicore__ inline void GenBarycentricCoord(uint32_t curCalPixNum);

    __aicore__ inline void CopyOutRslt(uint32_t loopId, uint32_t curCalPixNum);

private:
    TPipe pipe;

    // input
    GlobalTensor<T> vGM;
    GlobalTensor<int32_t> fGM;
    GlobalTensor<T> dGM;
    // zbuffer
    GlobalTensor<int32_t> fIdxGM;
    GlobalTensor<T> depthGM;
    // output
    GlobalTensor<int32_t> findicesGM;
    GlobalTensor<T> barycentricGM;

    TBuf<TPosition::VECCALC> facesBuf;
    TBuf<TPosition::VECCALC> verticesBuf;
    TBuf<TPosition::VECCALC> coordinatesBuf;
    TBuf<TPosition::VECCALC> dBuf;
    TBuf<TPosition::VECCALC> signedAreaBuf;
    TBuf<TPosition::VECCALC> baryCoBuf;
    TBuf<TPosition::VECCALC> compareBuf;
    TBuf<TPosition::VECCALC> pixelDepthBuf;
    TBuf<TPosition::VECCALC> fIdxBuf;
    TBuf<TPosition::VECCALC> depthBuf;

    // faces to be processed in one turn
    LocalTensor<int32_t> facesLocal;
    // vertices coordinates of faces in faces
    LocalTensor<T> verticesLocal;
    // coordinates of part of pixels in rectangle
    LocalTensor<T> coordinatesLocal;
    LocalTensor<T> dLocal;
    LocalTensor<T> depthThresLocal;
    // barycentric coordinates of part of pixels in rectangle
    LocalTensor<T> baryCoLocal;
    LocalTensor<T> signedAreaTempLocal;
    LocalTensor<T> signedAreaBetaLocal;
    LocalTensor<T> signedAreaGammaLocal;
    // compare result
    LocalTensor<uint8_t> compareFstLocal;
    LocalTensor<uint8_t> compareSecLocal;
    LocalTensor<uint8_t> compareTrdLocal;

    LocalTensor<uint16_t> maskFstLocal;
    LocalTensor<uint16_t> maskSecLocal;
    LocalTensor<uint16_t> maskTrdLocal;
    // depth of part of pixels in rectangle
    LocalTensor<T> pixelDepthLocal;
    // findices in zbuffer
    LocalTensor<int32_t> fIdxLocal;
    // depth in zbuffer
    LocalTensor<T> depthLocal;

    LocalTensor<int32_t> depthIntLocal;
    TBuf<TPosition::VECCALC> depthIntBuf;

    int32_t height;
    int32_t width;
    float occlusionTruncation;
    uint32_t useDepthPrior;
    // faces to be processed by this vec core
    uint32_t numFaces;
    // faces to be processd by vec cores before this
    int32_t numPreFaces;
    int32_t numFindices;

    GlobalTensor<T> invGM;
    GlobalTensor<int32_t> infGM;
    GlobalTensor<int32_t> findicesGM;
    GlobalTensor<T> barycentricGM;
    GlobalTensor<int32_t> zBufIdxGM; // zbuffer save (idx + 1)
    GlobalTensor<float> zBufDepthGM; // zbuffer save depth
    GlobalTensor<uint32_t> maskGM; // save gather mask

    TBuf<QuePosition::VECCALC> uBuf;

    LocalTensor<float> ubufLocal;
    LocalTensor<float> inDepthLocal;
    LocalTensor<float> transDepthLocal;
    LocalTensor<float> reduceMinIdxLocal;
    LocalTensor<int32_t> barycentricFlagLocal;
    LocalTensor<uint8_t> areaZeroMaskLocal;

    // origin coordinate (x, y, z, w)
    LocalTensor<float> vert0xLocal;
    LocalTensor<float> vert1xLocal;
    LocalTensor<float> vert2xLocal;

    LocalTensor<float> vert0yLocal;
    LocalTensor<float> vert1yLocal;
    LocalTensor<float> vert2yLocal;

    LocalTensor<float> vert0wLocal;
    LocalTensor<float> vert1wLocal;
    LocalTensor<float> vert2wLocal;

    // screen coordinate (x, y)
    LocalTensor<float> screenVertxLocal;
    LocalTensor<float> screenVertyLocal;
    LocalTensor<float> pixIdTmpLocal;

    LocalTensor<float> screenVert0xLocal;
    LocalTensor<float> screenVert1xLocal;
    LocalTensor<float> screenVert2xLocal;

    LocalTensor<float> screenVert0yLocal;
    LocalTensor<float> screenVert1yLocal;
    LocalTensor<float> screenVert2yLocal;

    // save barycentric (x, y, z)
    LocalTensor<float> baryCentricxLocal;
    LocalTensor<float> baryCentricyLocal;
    LocalTensor<float> baryCentriczLocal;

    uint32_t vecIdx = 0;
    uint64_t vecCoreNum = 0;

    uint32_t numVertices = 0;
    uint32_t totalFaces = 0;

    float heightF32 = 4096.0f;
    float widthF32 = 4096.0f;

    uint32_t totalPixNum = 0;

    uint32_t calPixNum = 0;
    uint32_t startPixId = 0;

    uint32_t rsv = 64;
};

template <typename T>
__aicore__ inline void Rasterizer<T>::Init(GM_ADDR v, GM_ADDR f, GM_ADDR d, GM_ADDR findices, GM_ADDR barycentric,
    GM_ADDR workSpace, RasterizerTilingData* tilingData)
{
    this->height = tilingData->height;
    this->width = tilingData->width;
    this->occlusionTruncation = tilingData->occlusionTruncation;
    this->useDepthPrior = tilingData->useDepthPrior;

    this->numVertices = tilingData->numVertices;
    this->totalFaces = tilingData->numFaces;
    this->widthF32 = static_cast<float>(this->width);
    this->heightF32 = static_cast<float>(this->height);

    InitParam();

    this->invGM.SetGlobalBuffer((__gm__ T *)v);
    this->infGM.SetGlobalBuffer((__gm__ int32_t *)f);
    this->findicesGM.SetGlobalBuffer((__gm__ int32_t *)findices);
    this->barycentricGM.SetGlobalBuffer((__gm__ T *)barycentric);

    uint64_t wkspOffset = 0;
    this->zBufIdxGM.SetGlobalBuffer((__gm__ int32_t *)workspace);
    wkspOffset += static_cast<uint64_t>(this->vecCoreNum * this->totalPixNum + rsv) * sizeof(int32_t);
    this->zBufDepthGM.SetGlobalBuffer((__gm__ float *)(workspace + wkspOffset));
    wkspOffset += static_cast<uint64_t>(this->vecCoreNum * this->totalPixNum + rsv) * sizeof(float);
    this->maskGM.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkspOffset));

    vGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(v));
    dGM.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(d));

    const int64_t blockNum = GetBlockNum();
    const int64_t blockIdx = GetBlockIdx();

    uint32_t offsetF = 0;
    uint32_t facesPerBlock = static_cast<uint32_t>(tilingData->numFaces / blockNum);
    this->numFaces = facesPerBlock;
    uint32_t numFacesReminder = tilingData->numFaces % blockNum;
    this->numPreFaces = facesPerBlock * blockIdx;
    if (blockIdx < numFacesReminder) {
        this->numFaces += 1;
        this->numPreFaces += blockIdx;
        offsetF = blockIdx * (facesPerBlock + 1) * NUM_V_PER_F;
    } else {
        offsetF = blockIdx * facesPerBlock * NUM_V_PER_F + numFacesReminder * NUM_V_PER_F;
        this->numPreFaces += numFacesReminder;
    }

    fGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(f) + offsetF);

    uint32_t offsetFid = 0;
    uint32_t numFindices = static_cast<uint32_t>(height * width / blockNum);
    uint32_t numFindicesReminder = height * width % blockNum;
    this->numFindices = numFindices;
    if (blockIdx < numFindicesReminder) {
        offsetFid = blockIdx * (numFindices + 1);
        this->numFindices += 1;
    } else {
        offsetFid = blockIdx * numFindices + numFindicesReminder;
    }

    this->findicesGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(findices) + offsetFid);
    this->barycentricGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(barycentric) + offsetFid * NUM_VAL_PER_BARY);

    const int64_t findicesSize = height * width;

    fIdxGM.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(workSpace) + findicesSize * blockIdx);
    depthGM.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(workSpace) + findicesSize * blockNum + findicesSize * blockIdx);

    InitBuf();
    InitGM();
}

template <typename T>
__aicore__ inline void Rasterizer<T>::InitGM()
{
    Duplicate(fIdxLocal, std::numeric_limits<int32_t>::max(), NUM_PIXEL);
    Duplicate(depthLocal, std::numeric_limits<T>::max(), NUM_PIXEL);
    int32_t turns = height * width / NUM_PIXEL;
    int32_t remainder = height * width % NUM_PIXEL;
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (int32_t i = 0; i < turns; ++i) {
        DataCopy(fIdxGM[i * NUM_PIXEL], fIdxLocal, NUM_PIXEL);
        DataCopy(depthGM[i * NUM_PIXEL], depthLocal, NUM_PIXEL);
    }

    DataCopyExtParams copyParams{1, static_cast<uint32_t>(remainder * sizeof(int32_t)), 0, 0, 0};
    DataCopyPad(fIdxGM[turns * NUM_PIXEL], fIdxLocal, copyParams);

    copyParams.blockLen = remainder * sizeof(T);
    DataCopyPad(depthGM[turns * NUM_PIXEL], depthLocal, copyParams);

    PipeBarrier<PIPE_V>();
    Duplicate(fIdxLocal, 0, NUM_PIXEL);
    turns = this->numFindices / NUM_PIXEL;
    remainder = this->numFindices % NUM_PIXEL;
    SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    for (int32_t i = 0; i < turns; ++i) {
        DataCopy(findicesGM[i * NUM_PIXEL], fIdxLocal, NUM_PIXEL);
    }
    copyParams.blockCount = static_cast<uint32_t>(remainder * sizeof(int32_t));
    DataCopyPad(findicesGM[turns * NUM_PIXEL], fIdxLocal, copyParams);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::InitBuf()
{
    this->pipe.InitBuffer(compareBuf, NUM_PIXEL / sizeof(uint8_t) / 8 * BARYCENTRIC_COORDINATE_DIM);
    this->pipe.InitBuffer(verticesBuf, NUM_F_PER_TURN * NUM_V_PER_F * NUM_VAL_PER_V * sizeof(T));
    this->pipe.InitBuffer(facesBuf, NUM_FACES * NUM_V_PER_F * sizeof(int32_t));
    this->pipe.InitBuffer(coordinatesBuf, NUM_PIXEL * sizeof(T) * PIXEL_COORDINATE_DIM);
    this->pipe.InitBuffer(baryCoBuf, NUM_PIXEL * sizeof(T) * BARYCENTRIC_COORDINATE_DIM);
    this->pipe.InitBuffer(signedAreaBuf, NUM_PIXEL * sizeof(T) * BARYCENTRIC_COORDINATE_DIM);
    this->pipe.InitBuffer(pixelDepthBuf, NUM_PIXEL * sizeof(T));
    this->pipe.InitBuffer(fIdxBuf, NUM_PIXEL * sizeof(int32_t));
    this->pipe.InitBuffer(depthBuf, NUM_PIXEL * sizeof(T));
    this->pipe.InitBuffer(depthIntBuf, 2 * NUM_PIXEL * sizeof(int32_t));

    depthIntLocal = depthIntBuf.Get<int32_t>();
    facesLocal = facesBuf.Get<int32_t>();
    verticesLocal = verticesBuf.Get<T>();
    coordinatesLocal = coordinatesBuf.Get<T>();
    baryCoLocal = baryCoBuf.Get<T>();
    signedAreaTempLocal = signedAreaBuf.Get<T>(NUM_PIXEL * sizeof(T));
    signedAreaBetaLocal = signedAreaBuf.GetWithOffset<T>(NUM_PIXEL * sizeof(T), NUM_PIXEL * sizeof(T));
    signedAreaGammaLocal = signedAreaBuf.GetWithOffset<T>(NUM_PIXEL * sizeof(T), NUM_PIXEL * sizeof(T) * 2);
    compareFstLocal = compareBuf.Get<uint8_t>(NUM_PIXEL / 8);
    compareSecLocal = compareBuf.GetWithOffset<uint8_t>(NUM_PIXEL / 8, NUM_PIXEL / 8);
    compareTrdLocal = compareBuf.GetWithOffset<uint8_t>(NUM_PIXEL / 8, NUM_PIXEL / 8 * 2);
    pixelDepthLocal = pixelDepthBuf.Get<T>();
    fIdxLocal = fIdxBuf.Get<int32_t>();
    depthLocal = depthBuf.Get<T>();
    maskFstLocal = compareFstLocal.ReinterpretCast<uint16_t>();
    maskSecLocal = compareSecLocal.ReinterpretCast<uint16_t>();
    maskTrdLocal = compareTrdLocal.ReinterpretCast<uint16_t>();
}

template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::InitParam()
{
    this->vecIdx = GetBlockIdx();
    this->vecCoreNum = GetBlockNum() * GetSubBlockNum(); // 20 * 2
    this->totalPixNum = this->height * this->width;

    uint32_t basePixNum = this->totalPixNum / this->vecCoreNum;
    uint32_t basePixTail = this->totalPixNum % this->vecCoreNum;

    if (this->vecIdx < basePixTail) {
        this->calPixNum = basePixNum + 1;
        this->startPixId = this->vecIdx * (basePixNum + 1);
    } else {
        this->calPixNum = basePixNum;
        this->startPixId = this->vecIdx * basePixNum + basePixTail;
    }
}

template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::InitUbuf()
{
    this->pipe.InitBuffer(this->uBuf, 184 * 1024); // revserve 8k for select
    this->ubufLocal = uBuf.Get<float>();

    uint32_t offset = 0;
    this->inDepthLocal = this->ubufLocal[offset]; // 48.5kb
    offset += BUFFER_NUM * (ELENUM_REPEAT_FP32 * TRANS_COL_ELENUM + rsv);
    this->transDepthLocal = this->ubufLocal[offset]; // 48.5kb
    offset += BUFFER_NUM * (ELENUM_REPEAT_FP32 * TRANS_COL_ELENUM + rsv);
    this->reduceMinIdxLocal = this->ubufLocal[offset]; // 15.5kb
    offset += BUFFER_NUM * (MAX_PROC_ELENUM + rsv);
    this->barycentricFlagLocal = this->ubufLocal[offset].template ReinterpretCast<int32_t>(); // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;

    // save screen coordinate (x, y)
    this->screenVertxLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->screenVertyLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;

    this->screenVert0xLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->screenVert1xLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->screenVert2xLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->screenVert0yLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->screenVert1yLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->screenVert2yLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;

    offset = 0;
    // save origin coordinate (x, y, z, w)
    this->vert0xLocal = this->ubufLocal[offset]; // 7.75kb
    this->areaZeroMaskLocal = this->ubufLocal[offset].template ReinterpretCast<uint8_t>();
    offset += MAX_PROC_ELENUM + rsv;
    this->vert1xLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->vert2xLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->vert0yLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->vert1yLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->vert2yLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->vert0wLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->vert1wLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->vert2wLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->pixIdTmpLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->baryCentricxLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->baryCentricyLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
    this->baryCentriczLocal = this->ubufLocal[offset]; // 7.75kb
    offset += MAX_PROC_ELENUM + rsv;
}

template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::GenMaskDataInGM()
{
    LocalTensor<uint32_t> maskLocal = this->inDepthLocal.template ReinterpretCast<uint32_t>();
    uint32_t baseMaskColNum = MAX_PROC_ELENUM / this->vecCoreNum;
    uint32_t baseMaskColTail = MAX_PROC_ELENUM % this->vecCoreNum;

    uint32_t calMaskColNum = 0;
    uint32_t startMaskColId = 0;

    if (this->vecIdx < baseMaskColTail) {
        calMaskColNum = baseMaskColNum + 1;
        startMaskColId = this->vecIdx * (baseMaskColNum + 1);
    } else {
        calMaskColNum = baseMaskColNum;
        startMaskColId = this->vecIdx * baseMaskColNum + baseMaskColTail;
    }

    for(uint32_t colId = 0; colId < calMaskColNum; colId++)
    {
        for(uint32_t rowId = 0; rowId < BARY_COORD_NUM; rowId++)
        {
            uint32_t maskValue = (rowId * (MAX_PROC_ELENUM + rsv) + colId + startMaskColId) * sizeof(float);
            uint32_t offset = colId * BARY_COORD_NUM + rowId;
            maskLocal.SetValue(offset, maskValue);
        }
    }
    PipeBarrier<PIPE_ALL>();

    uint16_t blockCnt = 1;
    uint32_t blockLen = calMaskColNum * BARY_COORD_NUM * sizeof(uint32_t);
    uint64_t startMaskId = static_cast<uint64_t>(startMaskColId * BARY_COORD_NUM);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPad(this->maskGM[startMaskId], maskLocal, copyParams);
    PipeBarrier<PIPE_ALL>();
}



template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::PreProcess(
    uint32_t loopId, uint32_t curCalPixNum)
{
    uint32_t preLoopNum = curCalPixNum / TRANS_COL_ELENUM;
    uint32_t preTailNum = curCalPixNum % TRANS_COL_ELENUM;

    if (preTailNum > 0) {
        preLoopNum++;
    }

     uint32_t pingFlag = 1;

    for (uint32_t preLoopId = 0; preLoopId < preLoopNum; preLoopId++) {
        uint32_t curPrePixNum = TRANS_COL_ELENUM;
        if ((preLoopId == preLoopNum - 1) && (preTailNum > 0)) {
            curPrePixNum = preTailNum;
        }

        auto eventId = pingFlag ? EVENT_ID0 : EVENT_ID1;

        // copy in depth and transpose, reducemin
        CopyInDepth(loopId, preLoopId, curPrePixNum, pingFlag);

        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);

        TransposeDepth(curPrePixNum, pingFlag);

        PipeBarrier<PIPE_V>();

        ReduceMinDepth(preLoopId, curPrePixNum, pingFlag);

        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);

        pingFlag = 1 - pingFlag;
    }
    PipeBarrier<PIPE_ALL>();
}



template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::CopyInDepth(
    uint32_t loopId, uint32_t preLoopId, uint32_t curPrePixNum,  uint32_t pingFlag)
{
    LocalTensor<float> inLocal = this->inDepthLocal[pingFlag * (ELENUM_REPEAT_FP32 * TRANS_COL_ELENUM + rsv)]; // 40 * 96 + 64

    uint64_t inDepthOffset = this->startPixId + loopId * MAX_PROC_ELENUM + preLoopId * TRANS_COL_ELENUM;

    uint16_t blockCnt = this->vecCoreNum;
    uint32_t blockLen = curPrePixNum * sizeof(float);
    uint32_t srcStride = (this->height * this->width - curPrePixNum) * sizeof(float);
    uint32_t dstStride = (TRANS_COL_ELENUM - curPrePixNum) / ELENUM_BLOCK_FP32;

    DataCopyExtParams copyParams{blockCnt, blockLen, srcStride, dstStride, 0};
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

    DataCopyPad(inLocal, this->zBufDepthGM[inDepthOffset], copyParams, padParams);
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::TransposeDepth(
    uint32_t curPrePixNum,  uint32_t pingFlag)
{
    LocalTensor<float> srcLocal = this->inDepthLocal[pingFlag * (ELENUM_REPEAT_FP32 * TRANS_COL_ELENUM + rsv)]; // 64 * 96 + 64
    LocalTensor<float> dstLocal = this->transDepthLocal[pingFlag * (ELENUM_REPEAT_FP32 * TRANS_COL_ELENUM + rsv)]; // 64 * 96 + 64

    uint64_t repeatsInRow = (this->vecCoreNum - 1) / NCHW_CONV_ADDR_LIST_SIZE + 1;
    uint64_t repeatsInCol = (curPrePixNum - 1) / ELENUM_BLOCK_FP32 + 1;

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    transDataParams.repeatTimes = repeatsInRow;
    transDataParams.dstRepStride = NCHW_CONV_ADDR_LIST_SIZE / ELENUM_BLOCK_FP32;
    transDataParams.srcRepStride = NCHW_CONV_ADDR_LIST_SIZE * (TRANS_COL_ELENUM / ELENUM_BLOCK_FP32);

    for (uint64_t j = 0; j < repeatsInCol; j++) {
        uint64_t srcLocalList[16];
        uint64_t dstLocalList[16];

        for (uint64_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; i++) {
            srcLocalList[i] = (uint64_t)(srcLocal[j * ELENUM_BLOCK_FP32 + TRANS_COL_ELENUM * i].GetPhyAddr());

            dstLocalList[i] = (uint64_t)(dstLocal[j * ELENUM_REPEAT_FP32 * ELENUM_BLOCK_FP32 +
                (i / 2) * ELENUM_REPEAT_FP32 + (i % 2) * ELENUM_BLOCK_FP32].GetPhyAddr());
        }
        TransDataTo5HD<float>(dstLocalList, srcLocalList, transDataParams);
    }
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::ReduceMinDepth(
    uint32_t preLoopId, uint32_t curPrePixNum, uint32_t pingFlag)
{
    LocalTensor<float> srcLocal = this->transDepthLocal[pingFlag * (ELENUM_REPEAT_FP32 * TRANS_COL_ELENUM + rsv)]; // 64 * 96 + 64

    uint32_t dstLocalOffset = preLoopId * TRANS_COL_ELENUM;
    LocalTensor<float> dstLocal = this->reduceMinIdxLocal[dstLocalOffset]; // 2 * (1920 + 64)

    int32_t mask = this->vecCoreNum;
    int32_t repeatNum = curPrePixNum;
    int32_t srcRepStride = ELENUM_REPEAT_FP32 / ELENUM_BLOCK_FP32;
    WholeReduceMin(dstLocal, srcLocal, mask, repeatNum, 1, 1, srcRepStride, ReduceOrder::ORDER_ONLY_INDEX);
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::GenFindicesAndPreVertData(
    uint32_t loopId, uint32_t curCalPixNum)
{
    LocalTensor<uint32_t> srcLocal = this->reduceMinIdxLocal.template ReinterpretCast<uint32_t>(); // 2 * (1920 + 64)
    LocalTensor<int32_t> flagLocal = this->barycentricFlagLocal; // save barycentric calculation message
    LocalTensor<int32_t> findicesLocal = this->baryCentricxLocal.template ReinterpretCast<int32_t>(); // save findices result

    uint64_t findicesStartOffset = static_cast<uint64_t>(this->startPixId) + loopId * MAX_PROC_ELENUM;

    for(uint32_t pixId = 0; pixId < curCalPixNum; pixId++)
    {
        uint64_t minDepthVecIdx = static_cast<uint64_t>(srcLocal.GetValue(pixId));
        uint64_t findicesOffset = static_cast<uint64_t>(findicesStartOffset + pixId);
        uint64_t zbufIdxOffset = minDepthVecIdx * this->height * this->width + findicesOffset; // up precision
        int32_t findicesValue = this->zBufIdxGM.GetValue(zbufIdxOffset);
        PipeBarrier<PIPE_ALL>();

        if(findicesValue != std::numeric_limits<int32_t>::max() - 1) {
            findicesLocal.SetValue(pixId, findicesValue);
            // valid index: (idx + 1) -1
            int32_t faceIdx = findicesValue - 1;
            if(faceIdx < 0) {
                flagLocal.SetValue(pixId, static_cast<int32_t>(0));
            } else {
                flagLocal.SetValue(pixId, static_cast<int32_t>(1));
                // prepare vertex data in ub when face idx is valid
                GetVertData(faceIdx, pixId);
            }
        } else {
            // invalid index: default use 0
            findicesLocal.SetValue(pixId, static_cast<int32_t>(0));
            flagLocal.SetValue(pixId, static_cast<int32_t>(0));
        }
    }
    PipeBarrier<PIPE_ALL>();

    // copy out findices, and no need pipe here because of pipe all after ArithProgression
    uint16_t blockCnt = 1;
    uint32_t blockLen = curCalPixNum * sizeof(int32_t);

    DataCopyExtParams copyParams{blockCnt, blockLen, 0, 0, 0};
    DataCopyPad(this->findicesGM[findicesStartOffset], findicesLocal, copyParams);
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::GetVertData(
    int32_t faceIdx, uint32_t pixId)
{
    ASSERT(0 <= faceIdx && faceIdx < static_cast<int32_t>(this->totalFaces)
        && "faceId should no less than 0 and less than face num");

    int32_t vert0 = this->infGM.GetValue(FACE_VERT_NUM * faceIdx);
    int32_t vert1 = this->infGM.GetValue(FACE_VERT_NUM * faceIdx + 1);
    int32_t vert2 = this->infGM.GetValue(FACE_VERT_NUM * faceIdx + 2);
    ASSERT(0 <= vert0 && vert0 < static_cast<int32_t>(this->numVertices)
        && "vert0Id should no less than 0 and less than vert num");
    ASSERT(0 <= vert1 && vert1 < static_cast<int32_t>(this->numVertices)
        && "vert1Id should no less than 0 and less than vert num");
    ASSERT(0 <= vert2 && vert2 < static_cast<int32_t>(this->numVertices)
        && "vert2Id should no less than 0 and less than vert num");
    PipeBarrier<PIPE_ALL>();

    float vert0x = this->invGM.GetValue(VERT_COORD_NUM * vert0);
    float vert0y = this->invGM.GetValue(VERT_COORD_NUM * vert0 + 1);
    float vert0w = this->invGM.GetValue(VERT_COORD_NUM * vert0 + 3);

    float vert1x = this->invGM.GetValue(VERT_COORD_NUM * vert1);
    float vert1y = this->invGM.GetValue(VERT_COORD_NUM * vert1 + 1);
    float vert1w = this->invGM.GetValue(VERT_COORD_NUM * vert1 + 3);

    float vert2x = this->invGM.GetValue(VERT_COORD_NUM * vert2);
    float vert2y = this->invGM.GetValue(VERT_COORD_NUM * vert2 + 1);
    float vert2w = this->invGM.GetValue(VERT_COORD_NUM * vert2 + 3);
    PipeBarrier<PIPE_ALL>();

    this->vert0xLocal.SetValue(pixId, vert0x);
    this->vert0yLocal.SetValue(pixId, vert0y);
    this->vert0wLocal.SetValue(pixId, vert0w);

    this->vert1xLocal.SetValue(pixId, vert1x);
    this->vert1yLocal.SetValue(pixId, vert1y);
    this->vert1wLocal.SetValue(pixId, vert1w);

    this->vert2xLocal.SetValue(pixId, vert2x);
    this->vert2yLocal.SetValue(pixId, vert2y);
    this->vert2wLocal.SetValue(pixId, vert2w);
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::CalculateBarycentric(
    uint32_t loopId, uint32_t curCalPixNum)
{
    GenScreenVertData(loopId, curCalPixNum);

    CalcSignedArea(curCalPixNum);

    GenBarycentricCoord(curCalPixNum);
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::GenScreenVertData(
    uint32_t loopId, uint32_t curCalPixNum)
{
    LocalTensor<int32_t> screenVertxIntLocal = this->screenVertxLocal.template ReinterpretCast<int32_t>();
    LocalTensor<float> tmpLocal = this->pixIdTmpLocal;

    float xmulsCoef = SCREEN_PIX_COEF * (this->widthF32 - 1.0f);
    float xaddsCoef = SCREEN_PIX_COEF * this->widthF32;
    float ymulsCoef = SCREEN_PIX_COEF * (this->heightF32 - 1.0f);
    float yaddsCoef = SCREEN_PIX_COEF * this->heightF32;
    float pixMulsCoef = 1.0f / this->widthF32; // greater than zero

    int32_t count = ((curCalPixNum - 1) / ELENUM_REPEAT_FP32 + 1) * ELENUM_REPEAT_FP32;
    int32_t firstValue = static_cast<int32_t>(this->startPixId + loopId * MAX_PROC_ELENUM);

    ArithProgression(screenVertxIntLocal, firstValue, static_cast<int32_t>(1), count); // gen int32 pix id
    Div(this->screenVert0xLocal, this->vert0xLocal, this->vert0wLocal, count); // vt0_ptr[0] / vt0_ptr[3]
    Div(this->screenVert1xLocal, this->vert1xLocal, this->vert1wLocal, count); // vt1_ptr[0] / vt1_ptr[3]
    Div(this->screenVert2xLocal, this->vert2xLocal, this->vert2wLocal, count); // vt2_ptr[0] / vt2_ptr[3]
    Div(this->screenVert0yLocal, this->vert0yLocal, this->vert0wLocal, count); // vt0_ptr[1] / vt0_ptr[3]
    Div(this->screenVert1yLocal, this->vert1yLocal, this->vert1wLocal, count); // vt1_ptr[1] / vt1_ptr[3]
    Div(this->screenVert2yLocal, this->vert2yLocal, this->vert2wLocal, count); // vt2_ptr[1] / vt2_ptr[3]
    PipeBarrier<PIPE_ALL>();

    Cast(tmpLocal, screenVertxIntLocal, RoundMode::CAST_NONE, count); // cast int pix to float
    Muls(this->screenVert0xLocal, this->screenVert0xLocal, xmulsCoef, count); // 0.5f * (width - 1)
    Muls(this->screenVert1xLocal, this->screenVert1xLocal, xmulsCoef, count); // 0.5f * (width - 1)
    Muls(this->screenVert2xLocal, this->screenVert2xLocal, xmulsCoef, count); // 0.5f * (width - 1)
    Muls(this->screenVert0yLocal, this->screenVert0yLocal, ymulsCoef, count); // 0.5f * (height - 1)
    Muls(this->screenVert1yLocal, this->screenVert1yLocal, ymulsCoef, count); // 0.5f * (height - 1)
    Muls(this->screenVert2yLocal, this->screenVert2yLocal, ymulsCoef, count); // 0.5f * (height - 1)
    PipeBarrier<PIPE_V>();

    Muls(this->screenVertxLocal, tmpLocal, pixMulsCoef, count); // pix / width in float
    Adds(this->screenVert0xLocal, this->screenVert0xLocal, xaddsCoef, count); // 0.5f * (width - 1) + 0.5f
    Adds(this->screenVert1xLocal, this->screenVert1xLocal, xaddsCoef, count); // 0.5f * (width - 1) + 0.5f
    Adds(this->screenVert2xLocal, this->screenVert2xLocal, xaddsCoef, count); // 0.5f * (width - 1) + 0.5f
    Adds(this->screenVert0yLocal, this->screenVert0yLocal, yaddsCoef, count); // 0.5f * (height - 1) + 0.5f
    Adds(this->screenVert1yLocal, this->screenVert1yLocal, yaddsCoef, count); // 0.5f * (height - 1) + 0.5f
    Adds(this->screenVert2yLocal, this->screenVert2yLocal, yaddsCoef, count); // 0.5f * (height - 1) + 0.5f
    PipeBarrier<PIPE_V>();

    Cast(this->screenVertyLocal, this->screenVertxLocal, RoundMode::CAST_FLOOR, count); // float(pix / width)
    PipeBarrier<PIPE_V>();
    Muls(this->screenVertxLocal, this->screenVertyLocal, this->widthF32, count); // float(pix / width) * width
    PipeBarrier<PIPE_V>();
    Sub(this->screenVertxLocal, tmpLocal, this->screenVertxLocal, count); // float(pix % width)
    PipeBarrier<PIPE_V>();
    Adds(this->screenVertxLocal, this->screenVertxLocal, SCREEN_PIX_COEF, count); // float(pix % width) + 0.5f
    Adds(this->screenVertyLocal, this->screenVertyLocal, SCREEN_PIX_COEF, count); // float(pix / width) + 0.5f
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::CalcSignedArea(
    uint32_t curCalPixNum)
{
    LocalTensor<float> betaTriLocal = this->vert0yLocal;
    LocalTensor<float> gammaTriLocal = this->vert1yLocal;
    LocalTensor<float> areaLocal = this->vert2yLocal;

    LocalTensor<float> alphaLocal = this->baryCentricxLocal;
    LocalTensor<float> betaLocal = this->baryCentricyLocal;
    LocalTensor<float> gammaLocal = this->baryCentriczLocal;

    int32_t count = ((curCalPixNum - 1) / ELENUM_REPEAT_FP32 + 1) * ELENUM_REPEAT_FP32;

    Sub(betaTriLocal, this->screenVertxLocal, this->screenVert0xLocal, count); // p - a
    Sub(gammaTriLocal, this->screenVertyLocal, this->screenVert0yLocal, count);

    Sub(areaLocal, this->screenVert1xLocal, this->screenVert0xLocal, count); // b - a
    Sub(alphaLocal, this->screenVert1yLocal, this->screenVert0yLocal, count);

    Sub(betaLocal, this->screenVert2xLocal, this->screenVert0xLocal, count); // c - a
    Sub(gammaLocal, this->screenVert2yLocal, this->screenVert0yLocal, count);
    PipeBarrier<PIPE_V>();

    Mul(this->screenVertxLocal, betaLocal, gammaTriLocal, count); // (c0 - a0) * (p1 - a1)
    Mul(this->screenVertyLocal, gammaLocal, betaTriLocal, count); // (c1 - a1) * (p0 - a0)

    Mul(this->screenVert1xLocal, betaLocal, alphaLocal, count); // (c0 - a0) * (b1 - a1)
    Mul(this->screenVert1yLocal, gammaLocal, areaLocal, count); // (c1 - a1) * (b0 - a0)

    Mul(this->screenVert2xLocal, betaTriLocal, alphaLocal, count); // (p0 - a0) * (b1 - a1)
    Mul(this->screenVert2yLocal, gammaTriLocal, areaLocal, count); // (p1 - a1) * (b0 - a0)
    PipeBarrier<PIPE_V>();

    Sub(betaTriLocal, this->screenVertxLocal, this->screenVertyLocal, count); // apc
    Sub(gammaTriLocal, this->screenVert2xLocal, this->screenVert2yLocal, count); // abp
    Sub(areaLocal, this->screenVert1xLocal, this->screenVert1yLocal, count); // abc
    PipeBarrier<PIPE_V>();

    // save where is zero area
    CompareScalar(this->areaZeroMaskLocal, areaLocal, 0.0f, CMPMODE::NE, count);
    PipeBarrier<PIPE_V>();
}


template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::GenBarycentricCoord(
    uint32_t curCalPixNum)
{
    LocalTensor<float> betaTriLocal = this->vert0yLocal;
    LocalTensor<float> gammaTriLocal = this->vert1yLocal;
    LocalTensor<float> areaLocal = this->vert2yLocal;
    LocalTensor<float> alphaLocal = this->baryCentricxLocal;
    LocalTensor<float> betaLocal = this->baryCentricyLocal;
    LocalTensor<float> gammaLocal = this->baryCentriczLocal;

    LocalTensor<int32_t> alphaIntLocal = alphaLocal.template ReinterpretCast<int32_t>();
    LocalTensor<int32_t> betaIntLocal = betaLocal.template ReinterpretCast<int32_t>();
    LocalTensor<int32_t> gammaIntLocal = gammaLocal.template ReinterpretCast<int32_t>();
    LocalTensor<float> wCoefLocal = this->pixIdTmpLocal;
    int32_t count = ((curCalPixNum - 1) / ELENUM_REPEAT_FP32 + 1) * ELENUM_REPEAT_FP32;

    Div(betaLocal, betaTriLocal, areaLocal, count); // beta = beta_tri / area
    Div(gammaLocal, gammaTriLocal, areaLocal, count); // gamma = gamma_tri / area
    PipeBarrier<PIPE_V>();
    Add(alphaLocal, betaLocal, gammaLocal, count); // beta + gamma
    PipeBarrier<PIPE_V>();
    Muls(alphaLocal, alphaLocal, -1.0f, count); // - beta - gamma
    PipeBarrier<PIPE_V>();
    Adds(alphaLocal, alphaLocal, 1.0f, count); // alpha = 1.0 - beta - gamma
    PipeBarrier<PIPE_V>();

    Select(alphaLocal, this->areaZeroMaskLocal, alphaLocal, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Select(betaLocal, this->areaZeroMaskLocal, betaLocal, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    Select(gammaLocal, this->areaZeroMaskLocal, gammaLocal, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, count);
    // PipeBarrier<PIPE_V>();
    PipeBarrier<PIPE_ALL>(); // avoid mask buffer in use

    // barycentric / vertw
    Div(alphaLocal, alphaLocal, this->vert0wLocal, count);
    Div(betaLocal, betaLocal, this->vert1wLocal, count);
    Div(gammaLocal, gammaLocal, this->vert2wLocal, count);
    PipeBarrier<PIPE_V>();

    Add(wCoefLocal, alphaLocal, betaLocal, count);
    PipeBarrier<PIPE_V>();
    Add(wCoefLocal, wCoefLocal, gammaLocal, count);
    PipeBarrier<PIPE_V>();

    // barycentric / w
    Div(alphaLocal, alphaLocal, wCoefLocal, count);
    Div(betaLocal, betaLocal, wCoefLocal, count);
    Div(gammaLocal, gammaLocal, wCoefLocal, count);
    PipeBarrier<PIPE_V>();

    // set zero for invalid pix
    Mul(alphaIntLocal, alphaIntLocal, this->barycentricFlagLocal, count);
    Mul(betaIntLocal, betaIntLocal, this->barycentricFlagLocal, count);
    Mul(gammaIntLocal, gammaIntLocal, this->barycentricFlagLocal, count);
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Rasterizer<T>::ToScreenCoordinate()
{
    const uint32_t count = NUM_V_PER_F * NUM_F_PER_TURN;
    const uint32_t offsetY = count;
    const uint32_t offsetZ = count * 2;
    const uint32_t offsetW = count * 3;
    const T diff = static_cast<T>(0.5f);
    // PipeBarrier<PIPE_ALL>();
    Div(verticesLocal, verticesLocal, verticesLocal[offsetW], count);
    PipeBarrier<PIPE_V>();
    Muls(verticesLocal, verticesLocal, diff, count);
    PipeBarrier<PIPE_V>();
    Adds(verticesLocal, verticesLocal, diff, count);
    PipeBarrier<PIPE_V>();
    Muls(verticesLocal, verticesLocal, static_cast<T>(this->width - 1), count);
    PipeBarrier<PIPE_V>();
    Adds(verticesLocal, verticesLocal, diff, count);
    // PipeBarrier<PIPE_ALL>();
    Muls(verticesLocal[offsetY], verticesLocal[offsetY], diff, count);
    PipeBarrier<PIPE_V>();
    Div(verticesLocal[offsetY], verticesLocal[offsetY], verticesLocal[offsetW], count);
    PipeBarrier<PIPE_V>();
    Adds(verticesLocal[offsetY], verticesLocal[offsetY], diff, count);
    PipeBarrier<PIPE_V>();
    Muls(verticesLocal[offsetY], verticesLocal[offsetY], static_cast<T>(this->height - 1), count);
    PipeBarrier<PIPE_V>();
    Adds(verticesLocal[offsetY], verticesLocal[offsetY], diff, count);

    Div(verticesLocal[offsetZ], verticesLocal[offsetZ], verticesLocal[offsetW], count);
    PipeBarrier<PIPE_V>();
    Muls(verticesLocal[offsetZ], verticesLocal[offsetZ], static_cast<T>(0.49999f), count);
    PipeBarrier<PIPE_V>();
    Adds(verticesLocal[offsetZ], verticesLocal[offsetZ], diff, count);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CalcSignedArea(T a0, T a1, T t0, T t1, const uint32_t isBeta, const int32_t count)
{
    if (isBeta) {
        Duplicate(pixelDepthLocal, a1, count);
        PipeBarrier<PIPE_V>();
        Sub(signedAreaBetaLocal, coordinatesLocal[NUM_PIXEL], pixelDepthLocal, count);
        PipeBarrier<PIPE_V>();
        Muls(signedAreaBetaLocal, signedAreaBetaLocal, t0 - a0, count);
        Duplicate(pixelDepthLocal, a0, count);
        PipeBarrier<PIPE_V>();
        Sub(signedAreaTempLocal, coordinatesLocal, pixelDepthLocal, count);
        PipeBarrier<PIPE_V>();
        Muls(signedAreaTempLocal, signedAreaTempLocal, t1 - a1, count);
        PipeBarrier<PIPE_V>();
        Sub(signedAreaBetaLocal, signedAreaBetaLocal, signedAreaTempLocal, count);
        return;
    }

    Duplicate(pixelDepthLocal, a0, count);
    PipeBarrier<PIPE_V>();
    Sub(signedAreaGammaLocal, coordinatesLocal, pixelDepthLocal, count);
    PipeBarrier<PIPE_V>();
    Muls(signedAreaGammaLocal, signedAreaGammaLocal, t1 - a1, count);
    Duplicate(pixelDepthLocal, a1, count);
    PipeBarrier<PIPE_V>();
    Sub(signedAreaTempLocal, coordinatesLocal[NUM_PIXEL], pixelDepthLocal, count);
    PipeBarrier<PIPE_V>();
    Muls(signedAreaTempLocal, signedAreaTempLocal, t0 - a0, count);
    PipeBarrier<PIPE_V>();
    Sub(signedAreaGammaLocal, signedAreaGammaLocal, signedAreaTempLocal, count);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CalcBaryCoordinate(T area, const int32_t count)
{
    Duplicate(signedAreaTempLocal, area, count);
    Duplicate(baryCoLocal, -1.0f, NUM_PIXEL * BARYCENTRIC_COORDINATE_DIM);
    PipeBarrier<PIPE_V>();
    Div(baryCoLocal[NUM_PIXEL], signedAreaBetaLocal, signedAreaTempLocal, count);
    Div(baryCoLocal[NUM_PIXEL * 2], signedAreaGammaLocal, signedAreaTempLocal, count);
    Duplicate(baryCoLocal, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Sub(baryCoLocal, baryCoLocal, baryCoLocal[NUM_PIXEL], count);
    PipeBarrier<PIPE_V>();
    Sub(baryCoLocal, baryCoLocal, baryCoLocal[NUM_PIXEL * 2], count);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CalcMaskInTriangle()
{
    CompareScalar(compareFstLocal, baryCoLocal, 0.0f, CMPMODE::GE, NUM_PIXEL);
    CompareScalar(compareSecLocal, baryCoLocal, 1.0f, CMPMODE::LE, NUM_PIXEL);
    CompareScalar(compareTrdLocal, baryCoLocal[NUM_PIXEL], 0.0f, CMPMODE::GE, NUM_PIXEL);
    PipeBarrier<PIPE_V>();
    // result of alpha
    And(maskFstLocal, maskFstLocal, maskSecLocal, LOGIC_COUNT);
    PipeBarrier<PIPE_V>();
    CompareScalar(compareSecLocal, baryCoLocal[NUM_PIXEL], 1.0f, CMPMODE::LE, NUM_PIXEL);
    PipeBarrier<PIPE_V>();
    // result of beta
    And(maskSecLocal, maskSecLocal, maskTrdLocal, LOGIC_COUNT);
    PipeBarrier<PIPE_V>();
    CompareScalar(compareTrdLocal, baryCoLocal[NUM_PIXEL * 2], 0.0f, CMPMODE::GE, NUM_PIXEL);
    // alpha & beta
    And(maskFstLocal, maskFstLocal, maskSecLocal, LOGIC_COUNT);
    PipeBarrier<PIPE_V>();
    CompareScalar(compareSecLocal, baryCoLocal[NUM_PIXEL * 2], 1.0f, CMPMODE::LE, NUM_PIXEL);
    PipeBarrier<PIPE_V>();
    And(maskSecLocal, maskSecLocal, maskTrdLocal, LOGIC_COUNT);
    PipeBarrier<PIPE_V>();
    And(maskFstLocal, maskFstLocal, maskSecLocal, LOGIC_COUNT);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CalcZBufferMask(int32_t currentFIdx)
{
    CalcMaskInTriangle();
    PipeBarrier<PIPE_V>();
    Compare(compareSecLocal, pixelDepthLocal, depthLocal, CMPMODE::LT, NUM_PIXEL);
    PipeBarrier<PIPE_V>();
    // mask depth less
    And(maskSecLocal, maskFstLocal, maskSecLocal, LOGIC_COUNT);
    Compare(compareTrdLocal, depthIntLocal, depthIntLocal[NUM_PIXEL], CMPMODE::EQ, NUM_PIXEL);
    Cast(depthIntLocal, pixelDepthLocal, RoundMode::CAST_TRUNC, NUM_PIXEL);
    Cast(depthIntLocal[NUM_PIXEL], depthLocal, RoundMode::CAST_TRUNC, NUM_PIXEL);
    PipeBarrier<PIPE_V>();
    Cast(signedAreaTempLocal, fIdxLocal, RoundMode::CAST_NONE, NUM_PIXEL);
    And(maskFstLocal, maskFstLocal, maskTrdLocal, LOGIC_COUNT);
    PipeBarrier<PIPE_V>();
    CompareScalar(compareTrdLocal, signedAreaTempLocal, static_cast<T>(currentFIdx + 1), CMPMODE::GT, NUM_PIXEL);
    PipeBarrier<PIPE_V>();
    // mask depth equal
    And(maskFstLocal, maskFstLocal, maskTrdLocal, LOGIC_COUNT);
    PipeBarrier<PIPE_V>();
    Or(maskFstLocal, maskFstLocal, maskSecLocal, LOGIC_COUNT);
}

template <typename T>
__aicore__ inline uint64_t Rasterizer<T>::CalcMask(uint32_t idx, LocalTensor<uint16_t>& tensor)
{
    return static_cast<uint64_t>(tensor.GetValue(idx)) |
            (static_cast<uint64_t>(tensor.GetValue(idx + 1)) << 16) |
            (static_cast<uint64_t>(tensor.GetValue(idx + 2)) << 32) |
            (static_cast<uint64_t>(tensor.GetValue(idx + 3)) << 48);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::UpdateZBuffer(int32_t currFIdx)
{
    constexpr uint32_t COUNT = sizeof(uint64_t) / sizeof(uint16_t);
    uint64_t mask[1] = {0};
    constexpr uint8_t repeatTime = 1;
    const UnaryRepeatParams repeatParams{1, 1, 8, 8};
    for (uint32_t idx = 0; idx < NUM_PIXEL / 16; idx += COUNT) {
        mask[0] = CalcMask(idx, maskSecLocal);
        PipeBarrier<PIPE_ALL>();
        if (mask[0] != 0) {
            Adds(depthLocal[idx / COUNT * 64], pixelDepthLocal[idx / COUNT * 64], 0.0f, mask, repeatTime, repeatParams);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        mask[0] = CalcMask(idx, maskFstLocal);
        PipeBarrier<PIPE_ALL>();
        if (mask[0] != 0) {
            Duplicate(fIdxLocal[idx / COUNT * 64], currFIdx + 1, mask, repeatTime, 1, 8);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
    }
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CalcPixelDepth(T z0, T z1, T z2, int32_t count)
{
    Muls(pixelDepthLocal, baryCoLocal, z0, count);
    Muls(signedAreaTempLocal, baryCoLocal[NUM_PIXEL], z1, count);
    PipeBarrier<PIPE_V>();
    Add(pixelDepthLocal, pixelDepthLocal, signedAreaTempLocal, count);
    PipeBarrier<PIPE_V>();
    Muls(signedAreaTempLocal, baryCoLocal[NUM_PIXEL * 2], z2, count);
    PipeBarrier<PIPE_V>();
    Add(pixelDepthLocal, pixelDepthLocal, signedAreaTempLocal, count);
    PipeBarrier<PIPE_V>();
    Muls(pixelDepthLocal, pixelDepthLocal, MAGN, count);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CalcTriangle(const uint32_t idx, int32_t preFaces)
{
    T x0 = verticesLocal.GetValue(idx * NUM_V_PER_F);
    T x1 = verticesLocal.GetValue(idx * NUM_V_PER_F + 1);
    T x2 = verticesLocal.GetValue(idx * NUM_V_PER_F + 2);
    T xMin = Std::min(Std::min(x0, x1), x2);
    T xMax = Std::max(Std::max(x0, x1), x2);
    T y0 = verticesLocal.GetValue(idx * NUM_V_PER_F + NUM_V_PER_F * NUM_F_PER_TURN);
    T y1 = verticesLocal.GetValue(idx * NUM_V_PER_F + 1 + NUM_V_PER_F * NUM_F_PER_TURN);
    T y2 = verticesLocal.GetValue(idx * NUM_V_PER_F + 2 + NUM_V_PER_F * NUM_F_PER_TURN);
    T yMin = Std::min(Std::min(y0, y1), y2);
    T yMax = Std::max(Std::max(y0, y1), y2);
    T z0 = verticesLocal.GetValue(idx * NUM_V_PER_F + NUM_V_PER_F * NUM_F_PER_TURN * 2);
    T z1 = verticesLocal.GetValue(idx * NUM_V_PER_F + 1 + NUM_V_PER_F * NUM_F_PER_TURN * 2);
    T z2 = verticesLocal.GetValue(idx * NUM_V_PER_F + 2 + NUM_V_PER_F * NUM_F_PER_TURN * 2);

    xMin = Std::max(xMin, static_cast<T>(0));
    xMax = Std::min(xMax, static_cast<T>(width - 1));
    yMin = Std::max(yMin, static_cast<T>(0));
    yMax = Std::min(yMax, static_cast<T>(height - 1));

    float area = (x2 - x0) * (y1 - y0) - (x1 - x0) * (y2 - y0);

    if (area == 0) {
        return;
    }

    int32_t xEnd = static_cast<int32_t>(xMax) + 1;
    int32_t yEnd = static_cast<int32_t>(yMax) + 1;

    for (int32_t i = yMin; i < yEnd; ++i) {
        int32_t count = xMin;
        while (count < xEnd) {
            int32_t num = Std::min(NUM_PIXEL, xEnd - count);
            // generate centric point coordinates
            ArithProgression(coordinatesLocal, static_cast<T>(count) + static_cast<T>(0.5f), static_cast<T>(1.0f), num);
            PipeBarrier<PIPE_ALL>();
            Duplicate(coordinatesLocal[NUM_PIXEL], i + 0.5f, num);
            CopyInZBuffer(count, i, num);
            // first gamma then beta, otherwise may need PIPE_V sync
            CalcSignedArea(x0, y0, x2, y2, 1, num);
            CalcSignedArea(x0, y0, x1, y1, 0, num);
            PipeBarrier<PIPE_V>();
            CalcBaryCoordinate(area, num);
            PipeBarrier<PIPE_V>();
            CalcPixelDepth(z0, z1, z2, num);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            CalcZBufferMask(preFaces + idx);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            UpdateZBuffer(preFaces + idx);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            CopyOutZBuffer(count, i, num);
            count += num;
        }
    }
}

// count: 已计算的面的数量，num：当前需要计算的面的数量
template <typename T>
__aicore__ inline void Rasterizer<T>::CopyInVertices(const uint32_t num, const uint32_t count)
{
    for (int i = 0; i < num; ++i) {
        for (int j = 0; j < NUM_V_PER_F; ++j) {
            uint32_t offsetFLocal = (count + i) * NUM_V_PER_F + j;
            for (int k = 0; k < NUM_VAL_PER_V; ++k) {
                uint32_t offsetVLocal = i * NUM_V_PER_F + j + NUM_V_PER_F * NUM_F_PER_TURN * k;
                int32_t vIdx = facesLocal.GetValue(offsetFLocal) * NUM_VAL_PER_V + k;
                T vVal = vGM.GetValue(vIdx);
                verticesLocal.SetValue(offsetVLocal, vVal);
            }
        }
    }
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CopyInFaces(uint32_t progress, uint32_t num)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * NUM_V_PER_F * sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    // PipeBarrier<PIPE_ALL>();
    DataCopyPad(facesLocal, this->fGM[progress * NUM_FACES * NUM_V_PER_F], copyParams, padParams);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CopyInZBuffer(int32_t x, int32_t y, int32_t count)
{
    int32_t offset = y * this->width + x;
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
    DataCopyExtParams depthCopyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> padParams{false, 0, 0, 0};
    DataCopyPadExtParams<T> depthPadParams{false, 0, 0, 0.0f};
    DataCopyPad(fIdxLocal, fIdxGM[offset], copyParams, padParams);
    DataCopyPad(depthLocal, depthGM[offset], depthCopyParams, depthPadParams);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::CopyOutZBuffer(int32_t x, int32_t y, int32_t count)
{
    int32_t offset = y * this->width + x;
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
    DataCopyExtParams depthCopyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(fIdxGM[offset], fIdxLocal, copyParams);
    DataCopyPad(depthGM[offset], depthLocal, depthCopyParams);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::ComputeZBuffer(uint32_t progress, uint32_t num)
{
    uint32_t count = 0;
    while (count < num) {
        uint32_t curNum = Std::min(NUM_F_PER_TURN, num - count);
        CopyInVertices(curNum, count);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        ToScreenCoordinate();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t i = 0; i < curNum; ++i) {
            CalcTriangle(i, this->numPreFaces + count);
        }
        count += curNum;
    }
}

template <typename T>
__aicore__ inline void Rasterizer<T>::ProcessZBuffer()
{
    const int32_t turns = numFaces / NUM_FACES;
    const int32_t remainder = numFaces % NUM_FACES;
    Duplicate(verticesLocal, 1.0f, NUM_F_PER_TURN * NUM_V_PER_F * NUM_VAL_PER_V);
    for (int32_t i = 0; i < turns; ++i) {
        CopyInFaces(i, NUM_FACES);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        ComputeZBuffer(i, NUM_FACES);
        this->numPreFaces += NUM_FACES;
    }
    if (remainder != 0) {
        CopyInFaces(turns, remainder);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        ComputeZBuffer(turns, remainder);
    }
}

template <typename T>
__aicore__ inline void BarycentricFromImgcoordAIV<T>::CopyOutRslt(
    uint32_t loopId, uint32_t curCalPixNum)
{
    LocalTensor<uint32_t> maskLocal = this->inDepthLocal.template ReinterpretCast<uint32_t>();
    LocalTensor<float> srcLocal = this->baryCentricxLocal;
    LocalTensor<float> dstLocal = this->vert0wLocal;

    uint16_t maskBlockCnt = 1;
    uint32_t maskBlockLen = MAX_PROC_ELENUM * BARY_COORD_NUM * sizeof(uint32_t);

    DataCopyExtParams maskCopyParams{maskBlockCnt, maskBlockLen, 0, 0, 0};
    DataCopyPadExtParams<uint32_t> padParams{false, 0, 0, 0};

    DataCopyPad(maskLocal, this->maskGM, maskCopyParams, padParams);

    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

    int32_t calCount = static_cast<int32_t>(((curCalPixNum
        * BARY_COORD_NUM - 1) / ELENUM_REPEAT_FP32 + 1) * ELENUM_REPEAT_FP32);

    Gather(dstLocal, srcLocal, maskLocal, (uint32_t)0, calCount);
    PipeBarrier<PIPE_ALL>();

    uint16_t rsltBlockCnt = 1;
    uint32_t rsltBlockLen = curCalPixNum * BARY_COORD_NUM * sizeof(float);

    uint64_t outOffset = static_cast<uint64_t>((this->startPixId + loopId * MAX_PROC_ELENUM) * BARY_COORD_NUM);

    DataCopyExtParams rsltCopyParams{rsltBlockCnt, rsltBlockLen, 0, 0, 0};
    DataCopyPad(this->barycentricGM[outOffset], dstLocal, rsltCopyParams);

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
}

template <typename T>
__aicore__ inline void Rasterizer<T>::Process()
{
    ProcessZBuffer();

    PipeBarrier<PIPE_ALL>();
    this->pipe.reset();
    SyncAll();

    GenMaskDataInGM();

    if (this->calPixNum == 0) {
        return;
    }
    uint32_t loopNum = this->calPixNum / MAX_PROC_ELENUM;
    uint32_t tailNum = this->calPixNum % MAX_PROC_ELENUM;

    if (tailNum > 0) {
        loopNum++;
    }
    for (uint32_t loopId = 0; loopId < loopNum; loopId++) {
        uint32_t curCalPixNum = MAX_PROC_ELENUM;
        if ((loopId == loopNum - 1) && (tailNum > 0)) {
            curCalPixNum = tailNum;
        }
        // copy in depth and transpose, reducemin
        PreProcess(loopId, curCalPixNum);

        GenFindicesAndPreVertData(loopId, curCalPixNum);

        CalculateBarycentric(loopId, curCalPixNum);

        CopyOutRslt(loopId, curCalPixNum);
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void Rasterizer<T>::ParseTilingData(RasterizerTilingData* tilingData)
{}

} // namespace NsRasterizer
#endif // RASTERIZER_H