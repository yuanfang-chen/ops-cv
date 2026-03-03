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
 * \brief Ascend950(arch35) tiling entry and registration
 */

#include "roi_pooling_with_argmax_tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "op_tiling_util.h"
#include "runtime2_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

ge::graphStatus Tiling4RoiPoolingWithArgmax(gert::TilingContext* context) {
  auto compile_info = static_cast<const RoiPoolingWithArgmaxCompileInfo*>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  return Ops::Cv::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4RoiPoolingWithArgmax(gert::TilingParseContext* context) {
  auto compile_info = GetCompileInfoPtr<RoiPoolingWithArgmaxCompileInfo>(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, compile_info);
  compile_info->isAscendC = IsAscendCImpl(context);
  if (compile_info->isAscendC) {
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context->GetNodeName(), "platformInfoPtr is null"),
                return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<RoiPoolingWithArgmaxCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context->GetNodeName(), "compileInfoPtr is null"),
                return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->core_num = ascendcPlatform.GetCoreNum();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ub_max_size);
    return ge::GRAPH_SUCCESS;
  }
  std::unique_ptr<nlohmann::json> parsed_object_cinfo = GetCompileInfoJson(context);
  OPS_CHECK_NULL_WITH_CONTEXT(context, parsed_object_cinfo);
  const nlohmann::json& vars = (*parsed_object_cinfo)["vars"];
  OP_CHECK_IF(vars.empty(), OP_LOGE(context->GetNodeName(), "get vars failed."), return ge::GRAPH_FAILED);

  OP_CHECK_IF(!ReadCompileItem(vars, "core_num", compile_info->core_num),
              OP_LOGE(context->GetNodeName(), "get core_num from compile info faided."), return ge::GRAPH_FAILED);
  uint32_t core_num_temp = 0;
  OP_CHECK_IF(!GetTilingCoreNum(context, core_num_temp),
              OP_LOGE(context->GetNodeName(), "get tiling core num failed."), return ge::GRAPH_FAILED);
  compile_info->core_num = static_cast<int32_t>(core_num_temp);
  OP_CHECK_IF(!ReadCompileItem(vars, "rois_data_each_block", compile_info->rois_data_each_block),
              OP_LOGE(context->GetNodeName(), "get rois_data_each_block from compile info faided."),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(!ReadCompileItem(vars, "each_repeat_block_number", compile_info->each_repeat_block_number),
              OP_LOGE(context->GetNodeName(), "get each_repeat_block_number from compile info faided."),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(!ReadCompileItem(vars, "ub_max_size", compile_info->ub_max_size),
              OP_LOGE(context->GetNodeName(), "get ub_max_size from compile info faided."),
              return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RoiPoolingWithArgmax)
    .Tiling(Tiling4RoiPoolingWithArgmax)
    .TilingParse<RoiPoolingWithArgmaxCompileInfo>(TilingPrepare4RoiPoolingWithArgmax);
}  // namespace optiling
