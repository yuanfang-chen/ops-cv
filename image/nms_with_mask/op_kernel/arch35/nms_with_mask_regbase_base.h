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


#ifndef NMS_WITH_MASK_REGBASE_BASE_H_
#define NMS_WITH_MASK_REGBASE_BASE_H_

#include "kernel_operator.h"
#include "kernel_utils.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#include <cmath>

using namespace AscendC;

namespace NMSWithMaskOp {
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
static constexpr MultiCopyConfig copyConfig = { false, 0, 0, false };

constexpr static MicroAPI::CastTrait castTraitB16ToB32 = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <typename T, bool isBroadcast>
__aicore__ inline void CopyInReg(
    MicroAPI::RegTensor<float>& vregIn, __ubuf__ T* inAddr, MicroAPI::MaskReg& mask)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        if constexpr(isBroadcast) {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vregIn, inAddr);
        } else {
            MicroAPI::DataCopy<T>(vregIn, inAddr);
        }
    } else {
        MicroAPI::RegTensor<T> vregInB16;
        if constexpr(isBroadcast) {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B16>(vregInB16, inAddr);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregInB16, inAddr);
        }
        MicroAPI::Cast<float, T, castTraitB16ToB32>(vregIn, vregInB16, mask);
    }
}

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
__aicore__ inline void CopyInRegToFP32(MicroAPI::RegTensor<float>& vregIn, __ubuf__ T* inAddr, MicroAPI::MaskReg& mask)
{
    if constexpr (isBroadcast) {
        MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vregIn, inAddr);
    } else {
        MicroAPI::DataCopy<T>(vregIn, inAddr);
    }
}

}
#endif // NMS_WITH_MASK_REGBASE_BASE_H_