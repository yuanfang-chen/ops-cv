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
 * \file roi_pooling_with_argmax_tiling.cpp
 * \brief Ascend950(arch35) tiling 入口：从 context 取 shape/属性，计算 blockNum，填写 TilingData 并写入缓冲区
 */

#include "roi_pooling_with_argmax_tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "tiling/tiling_api.h"
#include "register/op_def_registry.h"
#include "log/log.h"

#include <algorithm>

using namespace ge;

namespace optiling {
using namespace Ops::Cv::OpTiling;

namespace {
constexpr int32_t NCHW_DIMS = 4;
constexpr int32_t ROI_DIMS = 2;
constexpr int32_t ROI_DIM_2_SHAPE = 5;
constexpr int32_t NHWC_H_DIM = 2;
constexpr int32_t NHWC_W_DIM = 3;
constexpr int32_t ATTR_INDEX_0 = 0;
constexpr int32_t ATTR_INDEX_1 = 1;
constexpr int32_t ATTR_INDEX_2 = 2;
constexpr int32_t ATTR_INDEX_3 = 3;
constexpr int64_t MAX_THREAD_NUM = 1024;
constexpr int64_t MAX_BLOCK_NUM = 64;
constexpr size_t WS_SYS_SIZE = 16U * 1024 * 1024;


constexpr uint64_t TILING_KEY_SIMT_INT32 = 1;
}  // namespace

// Tiling 入口：根据 input shape 与属性填写 TilingData，计算 block 数，写入 buffer 并设置 BlockDim/TilingKey/Workspace
ge::graphStatus Tiling4RoiPoolingWithArgmax(gert::TilingContext* context) {
  OP_CHECK_NULL_WITH_CONTEXT(context, context);

  // ---------- 1. 从 context 读取 input0 特征图形状 (NCHW)，得到 C/H/W ----------
  auto inputFM = context->GetInputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, inputFM);
  gert::Shape inputFMShape = EnsureNotScalar(inputFM->GetStorageShape());
  OP_CHECK_IF(inputFMShape.GetDimNum() != NCHW_DIMS,
              OP_LOGE(context->GetNodeName(),
                      "RoiPoolingWithArgmax: input0 shape dim = %zu, should be 4", inputFMShape.GetDimNum()),
              return ge::GRAPH_FAILED);
  const int64_t channels = static_cast<int64_t>(inputFMShape.GetDim(1));
  const int64_t fmHeight = static_cast<int64_t>(inputFMShape.GetDim(NHWC_H_DIM));
  const int64_t fmWidth = static_cast<int64_t>(inputFMShape.GetDim(NHWC_W_DIM));

  // ---------- 2. 从 context 读取 input1 ROI 形状 [roi_number, 5] ----------
  auto inputRoi = context->GetInputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, inputRoi);
  gert::Shape inputRoiShape = EnsureNotScalar(inputRoi->GetStorageShape());
  OP_CHECK_IF(inputRoiShape.GetDimNum() != ROI_DIMS,
              OP_LOGE(context->GetNodeName(),
                      "RoiPoolingWithArgmax: input1 ROI shape dim = %zu, should be 2", inputRoiShape.GetDimNum()),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(inputRoiShape.GetDim(1) != ROI_DIM_2_SHAPE,
              OP_LOGE(context->GetNodeName(),
                      "RoiPoolingWithArgmax: input1 ROI dim1 = %zu, should be 5", inputRoiShape.GetDim(1)),
              return ge::GRAPH_FAILED);
  const int64_t roiNumber = static_cast<int64_t>(inputRoiShape.GetDim(0));

  // ---------- 3. 从 context 读取属性 pooled_h, pooled_w, spatial_scale_h, spatial_scale_w ----------
  auto attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  const auto* poolHPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_0);
  const auto* poolWPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_1);
  const auto* spatialHPtr = attrs->GetAttrPointer<float>(ATTR_INDEX_2);
  const auto* spatialWPtr = attrs->GetAttrPointer<float>(ATTR_INDEX_3);
  OP_CHECK_NULL_WITH_CONTEXT(context, poolHPtr);
  OP_CHECK_NULL_WITH_CONTEXT(context, poolWPtr);
  OP_CHECK_NULL_WITH_CONTEXT(context, spatialHPtr);
  OP_CHECK_NULL_WITH_CONTEXT(context, spatialWPtr);
  const int64_t poolH = *poolHPtr;
  const int64_t poolW = *poolWPtr;
  const float spatialH = *spatialHPtr;
  const float spatialW = *spatialWPtr;
  OP_CHECK_IF(poolH <= 0 || poolW <= 0,
              OP_LOGE(context->GetNodeName(), "RoiPoolingWithArgmax: pooled_h, pooled_w must > 0"),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(spatialH <= 0 || spatialW <= 0,
              OP_LOGE(context->GetNodeName(), "RoiPoolingWithArgmax: spatial_scale_h, spatial_scale_w must > 0"),
              return ge::GRAPH_FAILED);

  // ---------- 4. 填写 TilingData（与 kernel 侧 GET_TILING_DATA 解析布局一致） ----------
  RoiPoolingWithArgmaxTilingData tilingData;
  tilingData.set_channels(static_cast<uint64_t>(channels));
  tilingData.set_fmHeight(static_cast<uint64_t>(fmHeight));
  tilingData.set_fmWidth(static_cast<uint64_t>(fmWidth));
  tilingData.set_roiNumber(static_cast<uint64_t>(roiNumber));
  tilingData.set_poolH(poolH);
  tilingData.set_poolW(poolW);
  tilingData.set_spatialH(spatialH);
  tilingData.set_spatialW(spatialW);

  // ---------- 5. 计算 block 数：总输出点数 outputDataCount，每 block 最多 MAX_THREAD_NUM 线程，block 数上限 MAX_BLOCK_NUM ----------
  const int64_t outputDataCount = roiNumber * channels * poolH * poolW;
  const int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
  const int64_t blockNum = std::min((outputDataCount + threads - 1) / threads, MAX_BLOCK_NUM);
  context->SetBlockDim(static_cast<uint32_t>(blockNum));

  // ---------- 6. 设置 TilingKey（运行时据此选 SIMT kernel）并序列化 TilingData 到 RawTilingData ----------
  context->SetTilingKey(TILING_KEY_SIMT_INT32);

  auto* rawTiling = context->GetRawTilingData();
  OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
  OP_CHECK_IF(rawTiling->GetCapacity() < tilingData.GetDataSize(),
              OP_LOGE(context->GetNodeName(),
                      "tiling data size %zu larger than capacity %zu",
                      tilingData.GetDataSize(), rawTiling->GetCapacity()),
              return ge::GRAPH_FAILED);
  tilingData.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  rawTiling->SetDataSize(tilingData.GetDataSize());

  // ---------- 7. 设置工作空间大小（框架/系统预留） ----------
  size_t* workspaceSizes = context->GetWorkspaceSizes(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
  workspaceSizes[0] = WS_SYS_SIZE;

  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4RoiPoolingWithArgmax(gert::TilingParseContext* context) {
  (void)context;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RoiPoolingWithArgmax)
    .Tiling(Tiling4RoiPoolingWithArgmax)
    .TilingParse<RoiPoolingWithArgmaxCompileInfo>(TilingPrepare4RoiPoolingWithArgmax);

}  // namespace optiling
