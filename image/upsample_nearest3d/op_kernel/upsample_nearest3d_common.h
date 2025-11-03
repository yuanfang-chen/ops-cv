/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file upsample_nearest3d_common.h
 * \brief
 */
#ifndef UPSAMPLE_NEAREST3D_COMMON_H
#define UPSAMPLE_NEAREST3D_COMMON_H
#include "kernel_operator.h"

using namespace AscendC;

constexpr int64_t BLOCK_SIZE = 32;

// __aicore__ inline int64_t ROUND_UP(const int64_t x, const int64_t block_number)
// {
//     if (block_number > 0) {
//         return (x + block_number - 1) / block_number * block_number;
//     }
//     return 0;
// }

// template <typename T>
// __aicore__ inline void InitGmZero(
//     const GlobalTensor<T> &outGm, TBuf<TPosition::VECCALC> &TmpZeroTBuf, const int64_t zeroLen, const int64_t outOffset)
// {
//     int64_t alignLen_ = BLOCK_SIZE / sizeof(T);
//     LocalTensor<T> temp_zero_tensor = TmpZeroTBuf.Get<T>();

//     Duplicate(temp_zero_tensor, (T)0.0, zeroLen);
//     PipeBarrier<PIPE_ALL>();
//     SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
//     WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

//     DataCopy(outGm[outOffset], temp_zero_tensor, ROUND_UP(zeroLen, alignLen_));
//     SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
//     WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);

//     PipeBarrier<PIPE_ALL>();
// }

template <typename T1, typename T2>
__aicore__ inline T1 CeilA2B(const T1 a, const T2 b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
};

template <typename T1>
__aicore__ inline T1 Min(const T1 a, const T1 b)
{
    return a < b ? a : b;
};

template <typename T1>
__aicore__ inline T1 Max(const T1 a, const T1 b)
{
    return a > b ? a : b;
};
#endif  // UPSAMPLE_NEAREST3D_COMMON_H