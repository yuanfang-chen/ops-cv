/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

/*!
 * \file aipp_base.h
 * \brief aipp kernel base
 */
#ifndef AIPP_OP_KERNEL_ARCH35_BASE_H
#define AIPP_OP_KERNEL_ARCH35_BASE_H

#include "kernel_operator.h"
#include "aipp_struct.h"

namespace Aipp_Kernel {
using namespace AscendC;
constexpr uint32_t MAX_TGHREAD_NUM = 256;
constexpr uint8_t RGB_CHANNEL_NUM = 3;
constexpr uint8_t YUV_CHANNEL_NUM = 3;
constexpr uint8_t DIGIT_EIGHT = 8;
constexpr uint8_t DIGIT_ONE = 1;
constexpr uint8_t DIGIT_TWO = 2;
constexpr uint8_t NCHW_FORMAT_INDEX = 1;
constexpr uint8_t NHWC_FORMAT_INDEX = 2;

template <typename T, typename DataType>
class AippBase {
 public:
  __aicore__ inline AippBase(){};
  __aicore__ inline void BaseInit(GM_ADDR x, GM_ADDR y, const AippTilingData& tilingData);
  __aicore__ inline void BaseParseTilingData(const AippTilingData& tilingData);

 public:
  GlobalTensor<uint8_t> xGm_;
  GlobalTensor<T> yGm_;

  DataType channelNum_ = 0;
  DataType batchNum_ = 0;
  DataType cropSizeH_ = 0;
  DataType cropSizeW_ = 0;
  bool rbuvSwapSwitch_ = false;

  DataType totalNum_ = 0;
  uint8_t inputFormat_ = NCHW_FORMAT_INDEX;
};

template <typename T, typename DataType>
__aicore__ inline void AippBase<T, DataType>::BaseParseTilingData(const AippTilingData& tilingData) {
  channelNum_ = tilingData.channelNum;
  batchNum_ = tilingData.batchNum;
  cropSizeH_ = tilingData.cropSizeH;
  cropSizeW_ = tilingData.cropSizeW;
  inputFormat_ = tilingData.inputFormat;
}

template <typename T, typename DataType>
__aicore__ inline void AippBase<T, DataType>::BaseInit(GM_ADDR x, GM_ADDR y, const AippTilingData& tilingData) {
  BaseParseTilingData(tilingData);
  totalNum_ = batchNum_ * cropSizeW_ * cropSizeH_;

  xGm_.SetGlobalBuffer((__gm__ uint8_t*)x);
  yGm_.SetGlobalBuffer((__gm__ T*)y);
}

}  // namespace Aipp

#endif  // AIPP_OP_KERNEL_ARCH35_BASE_H