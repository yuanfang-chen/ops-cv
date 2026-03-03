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
 * \brief Ascend950(arch35) tiling entry (resize-style: free function, no TilingRegistry)
 */

#include "roi_pooling_with_argmax_tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

ge::graphStatus Tiling4RoiPoolingWithArgmax(gert::TilingContext* context) {
  const RoiPoolingWithArgmaxCompileInfo* compileInfo =
      static_cast<const RoiPoolingWithArgmaxCompileInfo*>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
  return Tiling4RoiPoolingWithArgmaxForAscendC(context, compileInfo);
}

ge::graphStatus TilingPrepare4RoiPoolingWithArgmax(gert::TilingParseContext* context) {
  OP_LOGD(context->GetNodeName(), "Start TilingPrepare4RoiPoolingWithArgmax.");
  auto compileInfo = context->GetCompiledInfo<RoiPoolingWithArgmaxCompileInfo>();
  auto platformInfo = context->GetPlatformInfo();
  OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
  compileInfo->core_num = static_cast<int32_t>(ascendcPlatform.GetCoreNum());
  OP_CHECK_IF((compileInfo->core_num <= 0), OP_LOGE(context->GetNodeName(), "core num invalid."),
              return ge::GRAPH_FAILED);
  uint64_t ubSize = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  compileInfo->ub_max_size = ubSize;
  OP_CHECK_IF((compileInfo->ub_max_size <= 0), OP_LOGE(context->GetNodeName(), "ub size invalid."),
              return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RoiPoolingWithArgmax)
    .Tiling(Tiling4RoiPoolingWithArgmax)
    .TilingParse<RoiPoolingWithArgmaxCompileInfo>(TilingPrepare4RoiPoolingWithArgmax);
}  // namespace optiling
