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
 * \file roi_pooling_with_argmax_tiling_base.cpp
 * \brief
 */

#include "exe_graph/runtime/storage_shape.h"
#include "tiling_base/tiling_templates_registry.h"
#include "op_log.h"
#include "error_util.h"
#include "op_tiling_util.h"
#include "graph/utils/op_desc_utils.h"
#include "platform/platform_info.h"
#include "roi_pooling_with_argmax_tiling.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

const int32_t NCHW_DIMS = 4;
const int32_t ROI_DIMS = 2;
const int32_t ROI_DIM_2_SHAPE = 5;
const int32_t NHWC_H_DIM = 2;
const int32_t NHWC_W_DIM = 3;
const int32_t WS_SYS_SIZE = 16 * 1024 * 1024;
const int32_t INDEX_POOL_H = 0;
const int32_t INDEX_POOL_W = 1;
const int32_t INDEX_SPATIO_H = 2;
const int32_t INDEX_SPATIO_W = 3;
const int32_t INDEX_POOL_CHANNEL = 4;
const int32_t ATTR_INDEX_0 = 0;
const int32_t ATTR_INDEX_1 = 1;
const int32_t ATTR_INDEX_2 = 2;
const int32_t ATTR_INDEX_3 = 3;
const int32_t ATTR_INDEX_4 = 4;

ge::graphStatus RoiPoolingWithArgmaxBaseTiling::GetPlatformInfo() {
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const RoiPoolingWithArgmaxCompileInfo*>(context_->GetCompileInfo());
        OP_TILING_CHECK(compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context_, "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->core_num;
        ubSize = compileInfoPtr->ub_max_size;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNum();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = static_cast<int64_t>(ubSizePlatform);
    }
    OP_TILING_CHECK(coreNum == 0, CUBE_INNER_ERR_REPORT(context_, "coreNum is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RoiPoolingWithArgmaxBaseTiling::GetShapeAttrsInfo() {
    auto inputFM = context_->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputFM);
    auto inputFMShape = gert::EnsureNotScalar(inputFM->GetStorageShape());
  
    OP_TILING_CHECK(inputFMShape.GetDimNum() != NCHW_DIMS,
      VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
        "RoiPoolingWithArgmax: input0 feature map shape dim = %zu, should be equal 4",
        inputFMShape.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_TILING_CHECK(inputFMShape.GetShapeSize() <= 0,
      VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
        "RoiPoolingWithArgmax: input shape size %ld less than zero failed",
        inputFMShape.GetShapeSize()),
      return ge::GRAPH_FAILED);
    auto inputFMDesc = context_->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputFMDesc);
    auto inputFMDtype = inputFMDesc->GetDataType();
    if (inputFMDtype != ge::DataType::DT_FLOAT16 && inputFMDtype != ge::DataType::DT_FLOAT) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "RoiPoolingWithArgmax: input0 invalid dtype, should be float16 or float");
        return ge::GRAPH_FAILED;
    }
    inputData.inputDtype = inputFMDtype;
    inputData.n = inputFMShape.GetDim(0);
    inputData.c = inputFMShape.GetDim(1);
    inputData.h = inputFMShape.GetDim(NHWC_H_DIM);
    inputData.w = inputFMShape.GetDim(NHWC_W_DIM);

    auto inputRoi = context_->GetInputShape(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputRoi);
    auto inputRoiShape = gert::EnsureNotScalar(inputRoi->GetStorageShape());

    OP_TILING_CHECK(inputRoiShape.GetDimNum() != ROI_DIMS,
      VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
        "RoiPoolingWithArgmax: input1 ROI shape dim = %zu, should be equal 2",
        inputRoiShape.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_TILING_CHECK(inputRoiShape.GetShapeSize() <= 0,
      VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
        "RoiPoolingWithArgmax: input1 ROI shape size %ld less than zero failed",
        inputRoiShape.GetShapeSize()),
      return ge::GRAPH_FAILED);
    OP_TILING_CHECK(inputRoiShape.GetDim(1) != ROI_DIM_2_SHAPE,
      VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
        "RoiPoolingWithArgmax: input1 ROI shape dim 1 shape = %zu, should be equal 5",
        inputRoiShape.GetDimNum()),
      return ge::GRAPH_FAILED);
    auto inputRoiDesc = context_->GetInputDesc(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, inputRoiDesc);
    auto inputRoiDtype = inputRoiDesc->GetDataType();
    if (inputRoiDtype != ge::DataType::DT_FLOAT16 && inputRoiDtype != ge::DataType::DT_FLOAT) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "RoiPoolingWithArgmax: input0 invalid dtype, should be float16 or float");
        return ge::GRAPH_FAILED;
    }

    if (inputRoiDtype != inputFMDtype) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "RoiPoolingWithArgmax: input0, input1 dtype must be the same");
        return ge::GRAPH_FAILED;
    }
    inputData.roiNumber = inputRoiShape.GetDim(0);

    auto outY = context_->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outY);
    auto outYShape = gert::EnsureNotScalar(outY->GetStorageShape());
    auto outYDesc = context_->GetOutputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outYDesc);
    auto outYDtype = outYDesc->GetDataType();
    // 输出的数据类型校验
    if (outYDtype != ge::DataType::DT_FLOAT16 && outYDtype != ge::DataType::DT_FLOAT) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "RoiPoolingWithArgmax: output0 invalid dtype, should be float16 or float");
        return ge::GRAPH_FAILED;
    }

    if (outYDtype != inputRoiDtype) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "RoiPoolingWithArgmax: output0, input0 dtype must be the same");
        return ge::GRAPH_FAILED;
    }

    auto outArgMax = context_->GetOutputShape(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outArgMax);
    auto argMaxShape = gert::EnsureNotScalar(outArgMax->GetStorageShape());
    // 两个输出shape一致校验
    if (argMaxShape != outYShape) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), 
            "RoiPoolingWithArgmax: Y shape and argmax shape is different");
        return ge::GRAPH_FAILED;
    }
    // 输出的数据类型校验
    auto outArgMaxDesc = context_->GetOutputDesc(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outArgMaxDesc);
    auto outArgMaxDtype = outArgMaxDesc->GetDataType();
    if (outArgMaxDtype != ge::DataType::DT_INT32) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(), "RoiPoolingWithArgmax: output1 invalid dtype, should be int32");
        return ge::GRAPH_FAILED;
    }

    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto poolHPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, poolHPtr);
    inputData.attrPoolH = *poolHPtr;
    auto poolWPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, poolWPtr);
    inputData.attrPoolW = *poolWPtr;
    OP_TILING_CHECK(inputData.attrPoolH <= 0 || inputData.attrPoolW <= 0,
    VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
      "RoiPoolingWithArgmax: poolh, poolw must > 0"), 
    return ge::GRAPH_FAILED);

    auto spatialScaleHPtr = attrs->GetAttrPointer<float>(ATTR_INDEX_2);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, spatialScaleHPtr);
    inputData.attrSpatialH = *spatialScaleHPtr;
    auto spatialScaleWPtr = attrs->GetAttrPointer<float>(ATTR_INDEX_3);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, spatialScaleWPtr);
    inputData.attrSpatialW = *spatialScaleWPtr;
    OP_TILING_CHECK(inputData.attrSpatialH <= 0 || inputData.attrSpatialW <= 0,
    VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
      "RoiPoolingWithArgmax: SpatialH, SpatialW must > 0"), 
    return ge::GRAPH_FAILED);

    auto poolChannelPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_4);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, poolChannelPtr);
    inputData.attrPoolChannel = *poolChannelPtr;

    OP_TILING_CHECK(outYShape.GetDim(0) != inputData.roiNumber || outYShape.GetDim(1) != inputData.c || outYShape.GetDim(2) != inputData.attrPoolH || outYShape.GetDim(3) != inputData.attrPoolW,
      VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
        "RoiPoolingWithArgmax: output shape [%ld, %ld, %ld, %ld] not support", 
        outYShape.GetDim(0), outYShape.GetDim(1), outYShape.GetDim(2), outYShape.GetDim(3)), 
      return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool RoiPoolingWithArgmaxBaseTiling::IsCapable() {
    return true;
}
      
ge::graphStatus RoiPoolingWithArgmaxBaseTiling::DoOpTiling() {
    return ge::GRAPH_SUCCESS;
}
      
ge::graphStatus RoiPoolingWithArgmaxBaseTiling::DoLibApiTiling() {
    return ge::GRAPH_SUCCESS;
}
      
uint64_t RoiPoolingWithArgmaxBaseTiling::GetTilingKey() const {
    return 0;
}
      
ge::graphStatus RoiPoolingWithArgmaxBaseTiling::GetWorkspaceSize() {
    auto sysWorkspace = WS_SYS_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;
      
    return ge::GRAPH_SUCCESS;
}
      
ge::graphStatus RoiPoolingWithArgmaxBaseTiling::PostTiling() {
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
