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
 * \file col2im_simt.h
 * \brief col2im_simt
 */

#ifndef COL2IM_SIMT_H
#define COL2IM_SIMT_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
using namespace AscendC;

template <typename accT, typename dT>
__simt_vf__ LAUNCH_BOUND(512) inline void Col2imCompute(
    __gm__ dT* grad_in, __gm__ dT* grad_out, const int64_t count, const int64_t grad_in_h, const int64_t grad_in_w, const int64_t kernelsize_h, const int64_t kernelsize_w, const int64_t pad_height, const int64_t pad_width, const int64_t stride_height, const int64_t stride_width, const int64_t dilation_height, const int64_t dilation_width, const int64_t height_grad_out, const int64_t width_grad_out)
{
    for(int64_t index = AscendC::Simt::GetThreadIdx<0>() + AscendC::Simt::GetBlockIdx() * AscendC::Simt::GetThreadNum<0>(); index < count; index += AscendC::Simt::GetBlockNum() * AscendC::Simt::GetThreadNum<0>()) {
        int64_t idx = static_cast<int64_t>(index);
        accT valv = static_cast<accT>(0);
        const int64_t w_im = idx % grad_in_w + pad_width;
        const int64_t h_im = (idx / grad_in_w) % grad_in_h + pad_height;
        const int64_t c_im = idx / (grad_in_w * grad_in_h);
        int64_t kernel_extent_w = (kernelsize_w - 1) * dilation_width + 1;
        int64_t kernel_extent_h = (kernelsize_h - 1) * dilation_height + 1;
        // 计算所需的起始与结束位置
        const int64_t w_grad_out_start = 0;
        if (w_im >= kernel_extent_w) {
            w_grad_out_start = (w_im - kernel_extent_w) / stride_width + 1;
        }
        const int64_t w_grad_out_end = w_im / stride_width + 1;
        if (w_grad_out_end > width_grad_out) {
            w_grad_out_end = width_grad_out;
        }
        const int64_t h_grad_out_start = 0;
        if (h_im >= kernel_extent_h) {
            h_grad_out_start = (h_im - kernel_extent_h) / stride_height + 1;
        }
        const int64_t h_grad_out_end = h_im / stride_height + 1;
        if (h_grad_out_end > height_grad_out) {
            h_grad_out_end = height_grad_out;
        }

        // 计算结果
        for (int64_t h_grad_out = h_grad_out_start; h_grad_out < h_grad_out_end; h_grad_out += 1) {
            for (int64_t w_grad_out = w_grad_out_start; w_grad_out < w_grad_out_end; w_grad_out += 1) {
                int64_t h_k = (h_im - h_grad_out * stride_height);
                int64_t w_k = (w_im - w_grad_out * stride_width);
                if (h_k - (h_k / dilation_height) * dilation_height == 0 && 
                        w_k - (w_k / dilation_width) * dilation_width == 0) {
                    h_k = h_k / dilation_height;
                    w_k = w_k / dilation_width;
                    int64_t grad_out_idx =
                        (((c_im * kernelsize_h + h_k) * kernelsize_w + w_k) * height_grad_out +
                        h_grad_out) *
                            width_grad_out +
                        w_grad_out;
                    valv += grad_out[grad_out_idx];
                }
            }
        }
        grad_in[idx] = static_cast<dT>(valv);
    }
}

#endif