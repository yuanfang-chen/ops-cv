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
 * \file rasterizer_tiling.cpp
 * \brief
 */

#include <cinttypes>
#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "rasterizer_tiling.h"

namespace optiling {

constexpr size_t DIMS_LIMIT = 2;
constexpr uint32_t INDEXZERO = 0;
constexpr int64_t F_WIDTH = 3;
constexpr int64_t V_WIDTH = 4;
constexpr size_t WORK_SPACE_SIZE = 32 * 1024 * 1024;

struct RasterizerCompileInfo {
    uint32_t coreNum;
};

// tiling 分发入口
static ge::graphStatus RasterizerTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context, "in RasterizerTilingFunc");
    constexpr size_t IDX_0 = 0;
    constexpr size_t IDX_1 = 1;
    constexpr size_t IDX_2 = 2;
    constexpr size_t IDX_3 = 3;

    auto inputF = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputF);
    auto fShape = Ops::Cv::OpTiling::EnsureNotScalar(inputF->GetStorageShape());
    auto inputV = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputV);
    auto vShape = Ops::Cv::OpTiling::EnsureNotScalar(inputV->GetStorageShape());
    
    OP_CHECK_IF(
        fShape.GetDimNum() != DIMS_LIMIT || vShape.GetDimNum() != DIMS_LIMIT,
        OP_LOGE(context, "Rasterizer: f, v shape dim = %zu, %zu, should be equal 2",
            fShape.GetDimNum(), vShape.GetDimNum()),
        return ge::GRAPH_FAILED
    );

    OP_CHECK_IF(
        fShape.GetDim(1) != F_WIDTH,
        OP_LOGE(context, "Rasterizer: f dim 1 = %zu, should be equal 3", fShape.GetDim(1)),
        return ge::GRAPH_FAILED
    );

    OP_CHECK_IF(
        vShape.GetDim(1) != V_WIDTH,
        OP_LOGE(context, "Rasterizer: v dim 1 = %zu, should be equal 4", vShape.GetDim(1)),
        return ge::GRAPH_FAILED
    );

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t *width = attrs->GetAttrPointer<int64_t>(IDX_0);
    const int64_t *height = attrs->GetAttrPointer<int64_t>(IDX_1);
    const float *occlusionTruncation = attrs->GetAttrPointer<float>(IDX_2);
    const int64_t *useDepthPrior = attrs->GetAttrPointer<int64_t>(IDX_3);

    OP_CHECK_IF(
        *useDepthPrior && (dShape.GetDim(0) != *height || dShape.GetDim(1) != *width),
        OP_LOGE(context, "Rasterizer: useDepthPrior is set, D shape is (%zu, %zu), should be (%" PRId64 ", %" PRId64 ")",
            dShape.GetDim(0), dShape.GetDim(1), *height, *width),
        return ge::GRAPH_FAILED
    );

    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    size_t *workSpaceSize = context->GetWorkspaceSizes(1);
    workSpaceSize[0] = static_cast<size_t>(*height) * static_cast<size_t>(*width)
                        * (sizeof(int32_t) + sizeof(float)) * coreNum + WORK_SPACE_SIZE;

    context->SetTilingKey(1);
    context->SetBlockDim(coreNum);

    RasterizerTilingData tiling;
    tiling.set_numFaces(fShape.GetDim(0));
    tiling.set_numVertices(vShape.GetDim(0));
    tiling.set_height(*height);
    tiling.set_width(*width);
    tiling.set_occlusionTruncation(*occlusionTruncation);
    tiling.set_useDepthPrior(*useDepthPrior);

    tiling->SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRasterizer([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling 注册入口
IMPL_OP_OPTILING(Rasterizer).Tiling(RasterizerTilingFunc).TilingParse<RasterizerCompileInfo>(TilingParseForRasterizer);
} // namespace optiling