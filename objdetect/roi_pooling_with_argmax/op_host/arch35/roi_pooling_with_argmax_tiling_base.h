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
 * \file roi_pooling_with_argmax_tiling_base.h
 * \brief Ascend950(arch35) tiling 数据结构定义，与 kernel 侧布局一致
 *
 * Tiling 需填写/计算的内容（在 roi_pooling_with_argmax_tiling.cpp 中完成）：
 * - 从 context 读取：input0 shape -> channels, fmHeight, fmWidth；input1 shape -> roiNumber；
 *   属性 -> poolH, poolW, spatialH, spatialW
 * - 计算：blockNum = min(ceil(count/threads), MAX_BLOCK_NUM)，用于 SetBlockDim(blockNum)
 * - 写入本 TilingData 缓冲区：channels, fmHeight, fmWidth, roiNumber, poolH, poolW, spatialH, spatialW
 */

#ifndef CANN_ROI_POOLING_WITH_ARGMAX_TILING_BASE_H_
#define CANN_ROI_POOLING_WITH_ARGMAX_TILING_BASE_H_

#include "register/tilingdata_base.h"

namespace optiling {

/* TilingData 仅在此处定义，与 kernel 侧 GET_TILING_DATA 解析布局一致 */
BEGIN_TILING_DATA_DEF(RoiPoolingWithArgmaxTilingData)
TILING_DATA_FIELD_DEF(uint64_t, channels)   /* 特征图通道数 C */
TILING_DATA_FIELD_DEF(uint64_t, fmHeight)   /* 特征图高 H */
TILING_DATA_FIELD_DEF(uint64_t, fmWidth)    /* 特征图宽 W */
TILING_DATA_FIELD_DEF(uint64_t, roiNumber)  /* ROI 数量 */
TILING_DATA_FIELD_DEF(int64_t, poolH);      /* 池化输出高 pooled_h */
TILING_DATA_FIELD_DEF(int64_t, poolW)      /* 池化输出宽 pooled_w */
TILING_DATA_FIELD_DEF(float, spatialH)     /* 空间缩放 spatial_scale_h */
TILING_DATA_FIELD_DEF(float, spatialW)     /* 空间缩放 spatial_scale_w */
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(RoiPoolingWithArgmax, RoiPoolingWithArgmaxTilingData)

/* 仅用于 TilingParse 注册，当前 tiling 逻辑不读取其字段 */
struct RoiPoolingWithArgmaxCompileInfo {};
}  // namespace optiling

#endif  // CANN_ROI_POOLING_WITH_ARGMAX_TILING_BASE_H_
