/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ROI_POOLING_WITH_ARGMAX_H
#define ROI_POOLING_WITH_ARGMAX_H

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
using namespace AscendC;

// SIMT 核心：一维 grid-stride 并行，每个线程处理多个输出点 (n,c,ph,pw)，对每点做 ROI→bin→max+argmax
// 使用 Simt::UintDiv 整数快除分解 idx（参考 col2im_simt.h），magic/shift 由调用方预计算传入
template <typename dT>
__simt_vf__ LAUNCH_BOUND(2048) inline void RoiPoolingWithArgmaxCompute(
    __gm__ dT* x,
    __gm__ dT* rois,
    __gm__ dT* roi_actual_num,
    __gm__ dT* y,
    __gm__ int32_t* argmax,
    const int32_t channels,
    const int32_t fm_height,
    const int32_t fm_width,
    const int32_t roi_number,
    const int32_t pooled_h,
    const int32_t pooled_w,
    const float spatial_scale_h,
    const float spatial_scale_w,
    const uint32_t mPoolW,
    const uint32_t shiftPoolW,
    const uint32_t mPoolH,
    const uint32_t shiftPoolH,
    const uint32_t mCH,
    const uint32_t shiftCH) {
  const int64_t poolH = static_cast<int64_t>(pooled_h);
  const int64_t poolW = static_cast<int64_t>(pooled_w);
  const uint32_t upoolW = static_cast<uint32_t>(poolW);
  const uint32_t upoolH = static_cast<uint32_t>(poolH);
  const uint32_t uchan = static_cast<uint32_t>(channels);
  const int64_t count =
      static_cast<int64_t>(roi_number) * static_cast<int64_t>(channels) * poolH * poolW;
  // grid-stride loop：idx = threadIdx + blockIdx*blockDim，步长 blockNum*threadNum，覆盖 [0, count)
  for (int64_t idx = AscendC::Simt::GetThreadIdx() + AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum<0>();
       idx < count;
       idx += AscendC::Simt::GetBlockNum() * AscendC::Simt::GetThreadNum<0>()) {
    // 从一维 idx 反解 (n, c, ph, pw)，采用 UintDiv 快除（与 col2im 一致）
    const uint32_t uidx = static_cast<uint32_t>(idx);
    const uint32_t divW = Simt::UintDiv(uidx, mPoolW, shiftPoolW);
    const uint32_t pw = uidx - divW * upoolW;
    const uint32_t divH = Simt::UintDiv(divW, mPoolH, shiftPoolH);
    const uint32_t ph = divW - divH * upoolH;
    const uint32_t n = Simt::UintDiv(divH, mCH, shiftCH);
    const uint32_t c = divH - n * uchan;

    // 当前 ROI：rois[n] = [batch_id, x1, y1, x2, y2]，用 spatial_scale 映射到特征图坐标（右/下 +1 为闭区间）
    const __gm__ dT* offset_rois = rois + n * 5;
    const int64_t roi_batch_ind = static_cast<int64_t>(static_cast<float>(offset_rois[0]));
    const float offset_number = 1.0f;

    float roi_x1 = static_cast<float>(offset_rois[1]) * spatial_scale_w;
    float roi_y1 = static_cast<float>(offset_rois[2]) * spatial_scale_h;
    float roi_x2 = static_cast<float>(offset_rois[3] + offset_number) * spatial_scale_w;
    float roi_y2 = static_cast<float>(offset_rois[4] + offset_number) * spatial_scale_h;

    float roi_w = roi_x2 - roi_x1;
    float roi_h = roi_y2 - roi_y1;
    if (roi_w <= 0 || roi_h <= 0) {
      continue;
    }

    // 当前输出格 (ph,pw) 在 ROI 内对应的浮点区间 [fx1,fy1]~[fx2,fy2]
    float bin_size_w = roi_w / static_cast<float>(poolW);
    float bin_size_h = roi_h / static_cast<float>(poolH);

    float fx1 = static_cast<float>(pw) * bin_size_w + roi_x1;
    float fy1 = static_cast<float>(ph) * bin_size_h + roi_y1;
    float fx2 = static_cast<float>(pw + 1) * bin_size_w + roi_x1;
    float fy2 = static_cast<float>(ph + 1) * bin_size_h + roi_y1;

    // 映射到特征图整数像素范围 [bin_x1, bin_x2) x [bin_y1, bin_y2)，并 clamp 到 [0,fmW]/[0,fmH]（与 cv 仓其他 simt 一致用 Simt::Min/Max）
    int64_t bin_x1 = static_cast<int64_t>(Simt::Floor(fx1));
    int64_t bin_y1 = static_cast<int64_t>(Simt::Floor(fy1));
    int64_t bin_x2 = static_cast<int64_t>(Simt::Ceil(fx2));
    int64_t bin_y2 = static_cast<int64_t>(Simt::Ceil(fy2));

    const int64_t fmW = static_cast<int64_t>(fm_width);
    const int64_t fmH = static_cast<int64_t>(fm_height);
    bin_x1 = Simt::Min(Simt::Max(bin_x1, static_cast<int64_t>(0)), fmW);
    bin_y1 = Simt::Min(Simt::Max(bin_y1, static_cast<int64_t>(0)), fmH);
    bin_x2 = Simt::Min(Simt::Max(bin_x2, static_cast<int64_t>(0)), fmW);
    bin_y2 = Simt::Min(Simt::Max(bin_y2, static_cast<int64_t>(0)), fmH);
    const bool is_empty = (bin_y2 <= bin_y1) || (bin_x2 <= bin_x1);

    // 当前 batch、当前通道的特征图基地址
    const __gm__ dT* offset_input =
        x + (roi_batch_ind * static_cast<int64_t>(channels) + c) * fmH * fmW;

    // 在 bin 内做 max pooling，并记录最大值在该通道特征图内的一维偏移（argmax）
    float max_val = is_empty ? 0.0f : -INFINITY;
    int64_t max_idx = -1;
    for (int64_t h = bin_y1; h < bin_y2; ++h) {
      for (int64_t w = bin_x1; w < bin_x2; ++w) {
        const int64_t offset = h * fmW + w;
        const float val = static_cast<float>(offset_input[offset]);
        if (val > max_val) {
          max_val = val;
          max_idx = offset;
        }
      }
    }
    y[idx] = static_cast<dT>(max_val);
    if (argmax != nullptr) {
      argmax[idx] = static_cast<int32_t>(max_idx);
    }
  }
}
#endif  // ROI_POOLING_WITH_ARGMAX_H
