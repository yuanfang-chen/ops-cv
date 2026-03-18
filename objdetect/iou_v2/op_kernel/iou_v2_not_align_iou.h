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
 * \file iou_v2_not_align_iou.h
 * \brief
 */
#ifndef _IOU_V2_NOT_ALIGN_IOU_H
#define _IOU_V2_NOT_ALIGN_IOU_H

#include "iou_v2_not_align_common.h"

namespace IouV2
{
    using namespace AscendC;

    template <typename inType>
    class KernelIouV2NotAlign : public KernelIouV2NotAlignBase<inType, KernelIouV2NotAlign>
    {
    public:
        __aicore__ inline void Compute(uint32_t bBoxLoop)
        {
            LocalTensor<float> boxLocal = inQue.AllocTensor<float>();
            LocalTensor<float> tmpBuffer1 = tmpTensor1.Get<float>();
            LocalTensor<float> tmpBuffer2 = tmpTensor2.Get<float>();
            event_t eventMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(eventMTE2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventMTE2ToV);

            Duplicate(boxLocal, (float)0.0, octaMulLen);
            uint8_t bBoxRepStride = loopTileLen / 8; // 8个数组成一个block
            BinaryRepeatParams bBoxAddRepParams{1, 1, 1, bBoxRepStride, bBoxRepStride, 0};
            Add(boxLocal, boxLocal, tmpBuffer2, loopTileLen, tileLen, bBoxAddRepParams);
            Add(boxLocal[mulLen], boxLocal[mulLen], tmpBuffer2[loopTileLen], loopTileLen, tileLen, bBoxAddRepParams);
            Add(boxLocal[doubleMulLen], boxLocal[doubleMulLen], tmpBuffer2[doubleLoopTileLen], loopTileLen, tileLen, bBoxAddRepParams);
            Add(boxLocal[tripMulLen], boxLocal[tripMulLen], tmpBuffer2[tripLoopTileLen], loopTileLen, tileLen, bBoxAddRepParams);

            uint16_t gtBoxRepTimes = loopTileLen / 8; // 8个数组成一个block
            uint8_t brcbRepTimes = tileLen / 2;
            BrcbRepeatParams gtBoxBrcbRepParams{gtBoxRepTimes, static_cast<uint16_t>(loopTileLen)};
            for (uint16_t repTime = 0; repTime < gtBoxRepTimes; ++repTime)
            {
                Brcb(boxLocal[quadMulLen + repTime * 8], tmpBuffer2[quadLoopTileLen], brcbRepTimes, gtBoxBrcbRepParams); // 8个数组成一个block
            }

            Sub(tmpBuffer1, tmpBuffer1[doubleTotalLen], tmpBuffer1, doubleTotalLen);
            Adds(tmpBuffer1, tmpBuffer1, eps, doubleTotalLen);
            Mul(tmpBuffer1[doubleTotalLen], tmpBuffer1, tmpBuffer1[totalLen], loopTileLen);
            Mul(tmpBuffer1[totalLen1], tmpBuffer1[loopTileLen], tmpBuffer1[totalLen2], tileLen);

            Max(boxLocal, boxLocal, boxLocal[quadMulLen], mulLen);
            Max(boxLocal[mulLen], boxLocal[mulLen], boxLocal[pentaMulLen], mulLen);
            Min(boxLocal[doubleMulLen], boxLocal[doubleMulLen], boxLocal[hexaMulLen], mulLen);
            Min(boxLocal[tripMulLen], boxLocal[tripMulLen], boxLocal[septaMulLen], mulLen);
            Adds(boxLocal[doubleMulLen], boxLocal[doubleMulLen], eps, doubleMulLen);
            PipeBarrier<PIPE_V>();
            SubRelu(boxLocal, boxLocal[doubleMulLen], boxLocal, doubleMulLen);

            uint8_t dstRepStride = loopTileLen / 8; // 8个数组成一个block
            uint8_t bBoxRepTimes = tileLen / 8;     // 8个数组成一个block
            Adds(boxLocal[quadMulLen], tmpBuffer1[doubleTotalLen], (float)0.0, loopTileLen, tileLen, {1, 1, dstRepStride, 0});
            for (uint16_t repTime = 0; repTime < gtBoxRepTimes; ++repTime)
            {
                Brcb(boxLocal[pentaMulLen + repTime * 8], tmpBuffer1[totalLen1], bBoxRepTimes, gtBoxBrcbRepParams); // 8个数组成一个block
            }
            PipeBarrier<PIPE_V>();
            Add(boxLocal[hexaMulLen], boxLocal[quadMulLen], boxLocal[pentaMulLen], mulLen);
            PipeBarrier<PIPE_V>();
            Mul(boxLocal[septaMulLen], boxLocal, boxLocal[mulLen], mulLen);
            PipeBarrier<PIPE_V>();
            Sub(boxLocal, boxLocal[hexaMulLen], boxLocal[septaMulLen], mulLen);

            LocalTensor<float> outLocal = outQue.AllocTensor<float>();
            PipeBarrier<PIPE_V>();
            Div(outLocal, boxLocal[septaMulLen], boxLocal, mulLen);

            outQue.EnQue<float>(outLocal);
            inQue.FreeTensor(boxLocal);
        }
    };

} // namespace IouV2
#endif // _IOU_V2_NOT_ALIGN_IOU_H
