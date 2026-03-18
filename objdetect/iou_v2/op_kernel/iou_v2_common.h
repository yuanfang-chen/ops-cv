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
 * \file iou_v2_common.h
 * \brief 公共常量与 Align 系列 CopyIn/CopyOut 复用实现
 */
#ifndef _IOU_V2_COMMON_H
#define _IOU_V2_COMMON_H

#include "kernel_operator.h"

namespace IouV2
{
    using namespace AscendC;

    constexpr uint8_t POS_NUM = 4;

    template <typename inType>
    __aicore__ inline void AlignCopyIn(
        TQue<QuePosition::VECIN, 1> &box1Que,
        TQue<QuePosition::VECIN, 1> &box2Que,
        const GlobalTensor<inType> &box1Gm,
        const GlobalTensor<inType> &box2Gm,
        uint64_t totalLength,
        uint64_t tileLen,
        uint64_t quadTileLen,
        TBuf<TPosition::VECCALC> &fp16Tensor,
        uint32_t bBoxLoop)
    {
        LocalTensor<float> box1Local = box1Que.AllocTensor<float>();
        LocalTensor<float> box2Local = box2Que.AllocTensor<float>();
        if constexpr (!std::is_same<inType, float>::value)
        {
            LocalTensor<inType> fp16Buf = fp16Tensor.Get<inType>();
            event_t eventVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(eventVToMTE2);
            WaitFlag<HardEvent::V_MTE2>(eventVToMTE2);
            event_t eventMTE3ToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(eventMTE3ToMTE2);
            WaitFlag<HardEvent::MTE3_MTE2>(eventMTE3ToMTE2);
            for (uint8_t posId = 0; posId < POS_NUM; ++posId)
            { // 第一维输入为4
                DataCopy(fp16Buf[tileLen * posId], box1Gm[bBoxLoop * tileLen + posId * totalLength], tileLen);
                DataCopy(fp16Buf[tileLen * (posId + 4)], box2Gm[bBoxLoop * tileLen + posId * totalLength], tileLen); // 第一维输入为4
            }
            event_t eventMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(eventMTE2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventMTE2ToV);
            Cast(box1Local, fp16Buf, RoundMode::CAST_NONE, quadTileLen);
            Cast(box2Local, fp16Buf[quadTileLen], RoundMode::CAST_NONE, quadTileLen);
        }
        else
        {
            for (uint8_t posId = 0; posId < POS_NUM; ++posId)
            { // 第一维输入为4
                DataCopy(box1Local[tileLen * posId].ReinterpretCast<inType>(), box1Gm[bBoxLoop * tileLen + posId * totalLength], tileLen);
                DataCopy(box2Local[tileLen * posId].ReinterpretCast<inType>(), box2Gm[bBoxLoop * tileLen + posId * totalLength], tileLen); // 第一维输入为4
            }
        }
        box1Que.EnQue(box1Local);
        box2Que.EnQue(box2Local);
    }

    template <typename inType>
    __aicore__ inline void AlignCopyOut(
        TQue<QuePosition::VECOUT, 1> &outQue,
        const GlobalTensor<inType> &outGm,
        TBuf<TPosition::VECCALC> &fp16Tensor,
        uint64_t tileLen,
        uint32_t bBoxLoop)
    {
        LocalTensor<float> outLocal = outQue.DeQue<float>();
        if constexpr (!std::is_same<inType, float>::value)
        {
            LocalTensor<inType> fp16Buf = fp16Tensor.Get<inType>();
#if __CCE_AICORE__ == 200 // 310p
            Cast(fp16Buf, outLocal, RoundMode::CAST_NONE, tileLen);
#else
            Cast(fp16Buf, outLocal, RoundMode::CAST_RINT, tileLen);
#endif
            event_t eventVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventVToMTE3);
            WaitFlag<HardEvent::V_MTE3>(eventVToMTE3);
            DataCopy(outGm[bBoxLoop * tileLen], fp16Buf, tileLen);
        }
        else
        {
            DataCopy(outGm[bBoxLoop * tileLen], outLocal.ReinterpretCast<inType>(), tileLen);
        }
        outQue.FreeTensor(outLocal);
    }

} // namespace IouV2
#endif // _IOU_V2_COMMON_H
