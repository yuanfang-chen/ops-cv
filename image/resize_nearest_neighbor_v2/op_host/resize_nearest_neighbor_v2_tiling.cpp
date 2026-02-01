/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file resize_nearest_neighbor_v2.cc
 * \brief resize_nearest_neighbor_v2
 */
#include <iostream>
#include <cmath>
#include "tiling/platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "resize_nearest_neighbor_v2_tiling_base.h"

namespace optiling {
static constexpr int64_t MAX_UINT16 = 65535;
static constexpr int64_t NUM_FP32_ONE_BLCOK = 8;
static constexpr int64_t NUM_FP16_ONE_BLCOK = 16;



ge::graphStatus Tiling4ResizeNearestNeighborV2(gert::TilingContext* context) {
  // get compile info ptr
  const ResizeNearestNeighborV2CompileInfo* compileInfo =
      static_cast<const ResizeNearestNeighborV2CompileInfo*>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

  return Tiling4ResizeNearestNeighborV2ForAscendC(context, compileInfo);

}
static ge::graphStatus TilingPrepareTiling(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<ResizeNearestNeighborV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();

    OP_CHECK_IF(
        compileInfo->coreNum <= 0, OP_LOGE(context->GetNodeName(), "ResizeNearestNeighborV2CompileInfo GetHardwareInfo Failed"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
// register tiling interface of the ResizeNearestNeighborV2 op.
IMPL_OP_OPTILING(ResizeNearestNeighborV2)
    .Tiling(Tiling4ResizeNearestNeighborV2)
    .TilingParse<ResizeNearestNeighborV2CompileInfo>(TilingPrepareTiling);
}  // namespace optiling
