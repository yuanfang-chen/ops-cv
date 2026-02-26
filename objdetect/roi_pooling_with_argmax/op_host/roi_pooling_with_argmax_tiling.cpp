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
 * \brief
 */
#include "roi_pooling_with_argmax_tiling.h"
#include "runtime2_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t INDEX_ROIS = 1;
constexpr size_t INDEX_FM = 0;
constexpr size_t INDEX_POOL_H = 0;
constexpr size_t INDEX_POOL_W = 1;
constexpr size_t INDEX_SPATIO_H = 2;
constexpr size_t INDEX_SPATIO_W = 3;
constexpr size_t INDEX_POOL_CHANNEL = 4;
}  // namespace

namespace optiling {
static ge::graphStatus CheckParam(const gert::TilingContext* context,
                                  const RoiPoolingWithArgmaxCompileInfo* compile_info) {
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  OP_CHECK_IF(compile_info->core_num == 0,
              OP_LOGE(context->GetNodeName(), "core_num is 0"), return ge::GRAPH_FAILED);
  OP_CHECK_IF(compile_info->rois_data_each_block == 0,
              OP_LOGE(context->GetNodeName(), "rois_data_each_block is 0"), return ge::GRAPH_FAILED);
  OP_CHECK_IF(compile_info->each_repeat_block_number == 0,
              OP_LOGE(context->GetNodeName(), "each_repeat_block_number is 0"), return ge::GRAPH_FAILED);
  OP_CHECK_IF(compile_info->ub_max_size == 0,
              OP_LOGE(context->GetNodeName(), "ub_max_size is 0"), return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4RoiPoolingWithArgmax(gert::TilingContext* context) {
  auto compile_info = reinterpret_cast<const RoiPoolingWithArgmaxCompileInfo*>(context->GetCompileInfo());
  if (compile_info->isAscendC) {
    return TilingRegistry::GetInstance().DoTilingImpl(context);
  }
  OP_CHECK_IF(CheckParam(context, compile_info) != ge::GRAPH_SUCCESS,
              OP_LOGE(context->GetNodeName(), "compile info is invalid"), return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4RoiPoolingWithArgmax(gert::TilingParseContext* context) {
  auto compile_info = context->GetCompiledInfo<RoiPoolingWithArgmaxCompileInfo>();
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  compile_info->isAscendC = true;
  auto platformInfoPtr = context->GetPlatformInfo();
  OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context->GetNodeName(), "platformInfoPtr is null"),
              return ge::GRAPH_FAILED);
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  compile_info->core_num = ascendcPlatform.GetCoreNum();
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compile_info->ub_max_size);
  compile_info->rois_data_each_block = 1;
  compile_info->each_repeat_block_number = 1;
  return ge::GRAPH_SUCCESS;
}

// register tiling interface of the RoiPoolingWithArgmax op.
IMPL_OP_OPTILING(RoiPoolingWithArgmax)
    .Tiling(Tiling4RoiPoolingWithArgmax)
    .TilingParse<RoiPoolingWithArgmaxCompileInfo>(TilingPrepare4RoiPoolingWithArgmax);
}  // namespace optiling

