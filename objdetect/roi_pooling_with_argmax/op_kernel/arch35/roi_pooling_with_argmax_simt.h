/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file roi_pooling_with_argmax_simt.h
 * \brief roi_pooling_with_argmax simt kernel
 */

#ifndef ROI_POOLING_WITH_ARGMAX_SIMT_H
#define ROI_POOLING_WITH_ARGMAX_SIMT_H

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "roi_pooling_with_argmax_tiling_data.h"

namespace RoiPoolingWithArgmaxOps {

using namespace AscendC;

const uint32_t VF_MAX_THREAD_NUM = 1024;

template <typename D_T>
class RoiPoolingWithArgmaxSimt {
public:
    __aicore__ inline RoiPoolingWithArgmaxSimt() {}
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR rois, GM_ADDR y, GM_ADDR argmax, GM_ADDR workspace,
        const RoiPoolingWithArgmaxRegBaseTilingData *__restrict tilingData);
    __aicore__ inline void Process();

private:
    GlobalTensor<D_T> xGm_;
    GlobalTensor<D_T> roisGm_;
    GlobalTensor<D_T> yGm_;
    GlobalTensor<int32_t> argmaxGm_;
    const RoiPoolingWithArgmaxRegBaseTilingData *tiling_;
};

// SIMT 核心：一维 grid-stride 并行，每个线程处理多个输出点 (n,c,ph,pw)，对每点做 ROI→bin→max+argmax
// 使用 Simt::UintDiv 整数快除（仅支持 uint32_t/uint64_t），维度用 uint32_t 安全转换
template <typename D_T>
__simt_vf__ LAUNCH_BOUND(2048) inline void RoiPoolingWithArgmaxCompute(
    __gm__ D_T *x,
    __gm__ D_T *rois,
    __gm__ D_T *y,
    __gm__ int32_t *argmax,
    const uint32_t channels,
    const uint32_t fm_height,
    const uint32_t fm_width,
    const uint32_t roi_number,
    const uint32_t pooled_h,
    const uint32_t pooled_w,
    const float spatial_scale_h,
    const float spatial_scale_w,
    uint32_t mW,
    uint32_t shiftW,
    uint32_t mH,
    uint32_t shiftH,
    uint32_t mC,
    uint32_t shiftC)
{
    const uint64_t count64 =
        (roi_number <= 0 || channels <= 0 || pooled_h <= 0 || pooled_w <= 0)
            ? 0ULL
            : static_cast<uint64_t>(roi_number) * static_cast<uint64_t>(channels) *
              static_cast<uint64_t>(pooled_h) * static_cast<uint64_t>(pooled_w);
    const uint32_t cnt = (count64 > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(count64);
    for (uint32_t idx = AscendC::Simt::GetThreadIdx<0>() + AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum<0>();
         idx < cnt;
         idx += AscendC::Simt::GetBlockNum() * AscendC::Simt::GetThreadNum<0>()) {
        // 整数快除分解 idx -> (n, c, ph, pw)
        const uint32_t qW = Simt::UintDiv(idx, mW, shiftW);
        const uint32_t pw = idx - qW * pooled_w;
        const uint32_t qH = Simt::UintDiv(qW, mH, shiftH);
        const uint32_t ph = qW - qH * pooled_h;
        const uint32_t qC = Simt::UintDiv(qH, mC, shiftC);
        const uint32_t c = qH - qC * channels;
        const uint32_t n = qC;
        const int64_t pw_i = static_cast<int64_t>(pw);
        const int64_t ph_i = static_cast<int64_t>(ph);
        const int64_t c_i = static_cast<int64_t>(c);
        const int64_t n_i = static_cast<int64_t>(n);

        const __gm__ D_T *offset_rois = rois + n_i * 5;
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

        const float poolWf = static_cast<float>(pooled_w);
        const float poolHf = static_cast<float>(pooled_h);
        float bin_size_w = roi_w / poolWf;
        float bin_size_h = roi_h / poolHf;

        float fx1 = static_cast<float>(pw_i) * bin_size_w + roi_x1;
        float fy1 = static_cast<float>(ph_i) * bin_size_h + roi_y1;
        float fx2 = static_cast<float>(pw_i + 1) * bin_size_w + roi_x1;
        float fy2 = static_cast<float>(ph_i + 1) * bin_size_h + roi_y1;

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

        const __gm__ D_T *offset_input =
            x + (roi_batch_ind * static_cast<int64_t>(channels) + c_i) * fmH * fmW;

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
        y[idx] = static_cast<D_T>(max_val);
        if (argmax != nullptr) {
            argmax[idx] = static_cast<int32_t>(max_idx);
        }
    }
}

template <typename D_T>
__aicore__ inline void RoiPoolingWithArgmaxSimt<D_T>::Init(
    GM_ADDR x, GM_ADDR rois, GM_ADDR y, GM_ADDR argmax, GM_ADDR workspace,
    const RoiPoolingWithArgmaxRegBaseTilingData *__restrict tilingData)
{
    xGm_.SetGlobalBuffer((__gm__ D_T *)(x));
    roisGm_.SetGlobalBuffer((__gm__ D_T *)(rois));
    yGm_.SetGlobalBuffer((__gm__ D_T *)(y));
    argmaxGm_.SetGlobalBuffer((__gm__ int32_t *)(argmax));
    tiling_ = tilingData;
}

template <typename D_T>
__aicore__ inline void RoiPoolingWithArgmaxSimt<D_T>::Process()
{
    const uint32_t poolW = static_cast<uint32_t>(tiling_->poolW);
    const uint32_t poolH = static_cast<uint32_t>(tiling_->poolH);
    const uint32_t channels = static_cast<uint32_t>(tiling_->channels);
    uint32_t mW = 0, shiftW = 0, mH = 0, shiftH = 0, mC = 0, shiftC = 0;
    GetUintDivMagicAndShift(mW, shiftW, poolW);
    GetUintDivMagicAndShift(mH, shiftH, poolH);
    GetUintDivMagicAndShift(mC, shiftC, channels);

    Simt::VF_CALL<RoiPoolingWithArgmaxCompute<D_T>>(
        Simt::Dim3{VF_MAX_THREAD_NUM, 1, 1},
        (__gm__ D_T *)(xGm_.GetPhyAddr()),
        (__gm__ D_T *)(roisGm_.GetPhyAddr()),
        (__gm__ D_T *)(yGm_.GetPhyAddr()),
        (__gm__ int32_t *)(argmaxGm_.GetPhyAddr()),
        channels,
        static_cast<uint32_t>(tiling_->fmHeight),
        static_cast<uint32_t>(tiling_->fmWidth),
        static_cast<uint32_t>(tiling_->roiNumber),
        poolH,
        poolW,
        tiling_->spatialH,
        tiling_->spatialW,
        mW, shiftW, mH, shiftH, mC, shiftC);
}

}  // namespace RoiPoolingWithArgmaxOps
#endif  // ROI_POOLING_WITH_ARGMAX_SIMT_H
