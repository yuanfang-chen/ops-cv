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
 * \file roi_pooling_with_argmax_simt.h
 * \brief Ascend950(arch35) roi_pooling_with_argmax SIMT kernel impl
 * \note 与 resize_nearest_neighbor_v2_simt.h 对齐：无 parallel_for，Process() 直接调 Compute()，循环内用 GetThreadIdx/GetThreadNum 分工；
 *       TilingData 与 resize_nearest_neighbor_v2 一致：仅用直接成员 tilingData_->fmBatch 等（框架注入或
 *       kernel 侧 tiling_data.h 均为 plain struct，无 get_/set_）。
 */

#ifndef CANN_ROI_POOLING_WITH_ARGMAX_ARCH35_SIMT_H
#define CANN_ROI_POOLING_WITH_ARGMAX_ARCH35_SIMT_H

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#if !defined(ROI_POOLING_WITH_ARGMAX_USE_GEN_HEADER)
#include "roi_pooling_with_argmax_tiling_data.h"
#endif

#ifdef __CCE_KT_TEST__
#define LAUNCH_BOUND(threads)
#endif

using namespace AscendC;

template <typename T1, typename TINDEX>
class RoiPoolingWithArgmax {
  public:
    __aicore__ inline RoiPoolingWithArgmax(const RoiPoolingWithArgmaxTilingData* __restrict tilingData)
        : tilingData_(tilingData), blockIdx_(GetBlockIdx()), blockNum_(GetBlockNum()) {
    }
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y, GM_ADDR argmax);
    __aicore__ inline void Process();
    __aicore__ inline void Compute() const;

  private:
    template <typename scalar_t, typename idx_scalar_t, typename idx_accscalar_t>
    __aicore__ inline void RoiPoolingWithArgMaxForward(const int64_t count, const __gm__ scalar_t* inputData,
                                                       const __gm__ scalar_t* inputRois,
                                                       const int64_t fmBatch, const int64_t channels,
                                                       const int64_t fmHeight, const int64_t fmWidth,
                                                       const int64_t roiNumber, const int64_t poolH, const int64_t poolW,
                                                       const float spatialH, const float spatialW, const int64_t poolChannel,
                                                       __gm__ scalar_t* outputData, __gm__ idx_scalar_t* indicesData) const;

  private:
    AscendC::GlobalTensor<T1> x_;
    AscendC::GlobalTensor<T1> rois_;
    AscendC::GlobalTensor<TINDEX> roi_actual_num_;
    AscendC::GlobalTensor<T1> y_;
    AscendC::GlobalTensor<TINDEX> argmax_;
    const RoiPoolingWithArgmaxTilingData* tilingData_;
    uint32_t blockIdx_ = 0;
    uint32_t blockNum_ = 1;
    constexpr static uint32_t THREAD_DIM = 256;
    const uint32_t F32_NEG_INF = 0xff800000;

    __aicore__ inline static int64_t min(int64_t left, int64_t right) {
        if (left <= right) {
          return left;
        }
        return right;
    }

    __aicore__ inline static int64_t max(int64_t left, int64_t right) {
        if (left >= right) {
          return left;
        }
        return right;
    }
};

template <typename T1, typename TINDEX>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::Init(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y, GM_ADDR argmax) {
    x_.SetGlobalBuffer((__gm__ T1*)(x));
    rois_.SetGlobalBuffer((__gm__ T1*)(rois));
    roi_actual_num_.SetGlobalBuffer((__gm__ TINDEX*)(roi_actual_num));
    y_.SetGlobalBuffer((__gm__ T1*)(y));
    argmax_.SetGlobalBuffer((__gm__ TINDEX*)(argmax));
}

template <typename T1, typename TINDEX>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::Process() {
    /* Kernel 已按 blockNum * THREAD_DIM 启动，每个线程直接执行 Compute，无需 parallel_for */
    Compute();
}

template <typename T1, typename TINDEX>
template <typename scalar_t, typename idx_scalar_t, typename idx_accscalar_t>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::RoiPoolingWithArgMaxForward(
                                                const int64_t count, const __gm__ scalar_t* inputData,
                                                const __gm__ scalar_t* inputRois,
                                                const int64_t fmBatch, const int64_t channels,
                                                const int64_t fmHeight, const int64_t fmWidth,
                                                const int64_t roiNumber, const int64_t poolH, const int64_t poolW,
                                                const float spatialH, const float spatialW, const int64_t poolChannel,
                                                __gm__ scalar_t* outputData, __gm__ idx_scalar_t* indicesData) const {
    for (idx_accscalar_t index = blockIdx_ * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
         index = index + blockNum_ * Simt::GetThreadNum()) {
        idx_accscalar_t pw = index % poolW;
        idx_accscalar_t ph = (index / poolW) % poolH;
        idx_accscalar_t c = (index / poolW / poolH) % channels;
        idx_accscalar_t n = index / poolW / poolH / channels;

        const __gm__ scalar_t* offset_rois = inputRois + n * 5;
        idx_accscalar_t roi_batch_ind = static_cast<int>(offset_rois[0]);
        const scalar_t offset_number = static_cast<scalar_t>(1.0);

        float roi_x1 = static_cast<float>(offset_rois[1]) * spatialW;
        float roi_y1 = static_cast<float>(offset_rois[2]) * spatialH;
        float roi_x2 = static_cast<float>(offset_rois[3] + offset_number) * spatialW;
        float roi_y2 = static_cast<float>(offset_rois[4] + offset_number) * spatialH;

        float roi_w = roi_x2 - roi_x1;
        float roi_h = roi_y2 - roi_y1;
        if (roi_w <= 0 || roi_h <= 0) {
            continue;
        }

        float bin_size_w = roi_w / (poolW);
        float bin_size_h = roi_h / (poolH);

        float fx1 = static_cast<float>(pw) * bin_size_w + roi_x1;
        float fy1 = static_cast<float>(ph) * bin_size_h + roi_y1;
        float fx2 = static_cast<float>(pw + 1) * bin_size_w + roi_x1;
        float fy2 = static_cast<float>(ph + 1) * bin_size_h + roi_y1;
        /* 与 resize_bilinear_v2_simt_nchw.h 一致，使用 Simt::Floor / Simt::Ceil */
        int64_t bin_x1 = static_cast<int64_t>(Simt::Floor(fx1));
        int64_t bin_y1 = static_cast<int64_t>(Simt::Floor(fy1));
        int64_t bin_x2 = static_cast<int64_t>(Simt::Ceil(fx2));
        int64_t bin_y2 = static_cast<int64_t>(Simt::Ceil(fy2));

        bin_x1 = min(max(bin_x1, 0L), static_cast<int64_t>(fmWidth));
        bin_y1 = min(max(bin_y1, 0L), static_cast<int64_t>(fmHeight));
        bin_x2 = min(max(bin_x2, 0L), static_cast<int64_t>(fmWidth));
        bin_y2 = min(max(bin_y2, 0L), static_cast<int64_t>(fmHeight));
        bool is_empty = (bin_y2 <= bin_y1) || (bin_x2 <= bin_x1);

        const __gm__ scalar_t* offset_input =
            inputData + (roi_batch_ind * channels + c) * fmHeight * fmWidth;

        float max_val = is_empty ? static_cast<float>(0.0) : -INFINITY;
        int64_t max_idx = -1;
        for (int64_t h = bin_y1; h < bin_y2; ++h) {
            for (int64_t w = bin_x1; w < bin_x2; ++w) {
                int64_t offset = h * fmWidth + w;
                float val = static_cast<float>(offset_input[offset]);
                if (val > max_val) {
                    max_val = val;
                    max_idx = offset;
                }
            }
        }
        outputData[index] = static_cast<scalar_t>(max_val);
        if (indicesData != NULL) indicesData[index] = static_cast<idx_scalar_t>(max_idx);
    }
}

template <typename T1, typename TINDEX>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::Compute() const {
    /* 与 resize_nearest_neighbor_v2 一致：直接成员访问（框架注入 / kernel 侧头均为 plain struct） */
    const int64_t fmBatch = static_cast<int64_t>(tilingData_->fmBatch);
    const int64_t channels = static_cast<int64_t>(tilingData_->channels);
    const int64_t fmHeight = static_cast<int64_t>(tilingData_->fmHeight);
    const int64_t fmWidth = static_cast<int64_t>(tilingData_->fmWidth);
    const int64_t roiNumber = static_cast<int64_t>(tilingData_->roiNumber);
    const int64_t poolH = tilingData_->poolH;
    const int64_t poolW = tilingData_->poolW;
    const float spatialH = tilingData_->spatialH;
    const float spatialW = tilingData_->spatialW;
    const int64_t poolChannel = tilingData_->poolChannel;

    auto inputData = (__gm__ T1*)x_.GetPhyAddr();
    auto inputRois = (__gm__ T1*)rois_.GetPhyAddr();
    auto inputRoiActualNum = (__gm__ TINDEX*)roi_actual_num_.GetPhyAddr();
    auto outputData = (__gm__ T1*)y_.GetPhyAddr();
    auto indicesData = (__gm__ TINDEX*)argmax_.GetPhyAddr();

    int64_t count = roiNumber * channels * poolH * poolW;
    RoiPoolingWithArgMaxForward<T1, TINDEX, int64_t>(count, inputData, inputRois,
                                                     fmBatch, channels, fmHeight, fmWidth,
                                                     roiNumber, poolH, poolW, spatialH, spatialW, poolChannel,
                                                     outputData, indicesData);
}

#endif  // CANN_ROI_POOLING_WITH_ARGMAX_ARCH35_SIMT_H
