/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file col2im_tiling_arch35.cpp
 * \brief
 */

#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "log/log.h"
#include "col2im_tiling_arch35.h"
#include "util/math_util.h"

namespace optiling {
constexpr uint32_t MAX_DIM_NUM = 8;
constexpr uint32_t INPUT_GRADOUT_IDX = 0;
constexpr uint32_t INPUT_OUTPUTSIZE_IDX = 1;
constexpr uint32_t DIM_NUM_2D = 2;
constexpr uint32_t DIM_NUM_3D = 3;
constexpr uint32_t DIM_NUM_4D = 4;
constexpr uint32_t N_DIM = 0;
constexpr uint32_t C_DIM = 1;
constexpr uint64_t ATTR_0 = 0;
constexpr uint64_t ATTR_1 = 1;
constexpr uint64_t ATTR_2 = 2;
constexpr uint64_t ATTR_3 = 3;
constexpr uint64_t ATTR_4 = 4;
constexpr uint64_t TYPE_MODE1 = 1; // 为fp32
constexpr uint64_t TYPE_MODE2 = 2; // 为fp16
constexpr uint64_t TYPE_MODE3 = 3; // 为bf16
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr int64_t FIRST_IDX_IN_VECTOR = 0;
constexpr int64_t SECOND_IDX_IN_VECTOR = 1;

template <typename T>
ge::graphStatus CopyData2Array(gert::TilingContext* context, const gert::Tensor* listTensor, int64_t listSize, int64_t dataList[])
{
    const T* listDataPtr = listTensor->GetData<T>();
    if (listDataPtr == nullptr) {
        OP_LOGD(context->GetNodeName(), "listTensor->GetData<T>() is nullptr.");
        return ge::GRAPH_FAILED;
    }

    for (int64_t i = 0; i < listSize; i++) {
        dataList[i] = static_cast<int64_t>(listDataPtr[i]);
    }

    return ge::GRAPH_SUCCESS;
}

template <typename T>
ge::graphStatus GetConstInputData(
    gert::TilingContext* context, const size_t idxInput, T& dataList, int64_t& dataListLength)
{
    auto listTensor = context->GetInputTensor(idxInput);
    if (listTensor == nullptr) {
        OP_LOGD(context->GetNodeName(), "listTensor is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto inputSizeDesc = context->GetInputDesc(INPUT_OUTPUTSIZE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputSizeDesc);
    auto listDataType = inputSizeDesc->GetDataType();
    OP_CHECK_NULL_WITH_CONTEXT(context, listDataType);
    auto inputSizeShapePtr = context->GetInputShape(INPUT_OUTPUTSIZE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputSizeShapePtr);
    auto inputSizeShape = inputSizeShapePtr->GetStorageShape();
    OP_CHECK_NULL_WITH_CONTEXT(context, inputSizeShape);
    int64_t listSize = static_cast<int64_t>(inputSizeShape.GetDim(0));
    dataListLength = listSize;

    if (listDataType == ge::DT_INT32) {
        return CopyData2Array<int32_t>(context, listTensor, listSize, dataList);
    }
    if (listDataType == ge::DT_INT64) {
        return CopyData2Array<int64_t>(context, listTensor, listSize, dataList);
    }

    return ge::GRAPH_FAILED;
}

void Col2imTiling::PrintInfo()
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, "----------------Start to print Col2imTiling tiling data.----------------");
    OP_LOGD(nodeName, "totalLength = %ld.", tiling.get_totalLength());
    OP_LOGD(nodeName, "outputSizeH = %ld.", tiling.get_outputSizeH());
    OP_LOGD(nodeName, "outputSizeW = %ld.", tiling.get_outputSizeW());
    OP_LOGD(nodeName, "kernelSizeH = %ld.", tiling.get_kernelSizeH());
    OP_LOGD(nodeName, "kernelSizeW = %ld.", tiling.get_kernelSizeW());
    OP_LOGD(nodeName, "dilationH = %ld.", tiling.get_dilationH());
    OP_LOGD(nodeName, "dilationW = %ld.", tiling.get_dilationW());
    OP_LOGD(nodeName, "paddingH = %ld.", tiling.get_paddingH());
    OP_LOGD(nodeName, "paddingW = %ld.", tiling.get_paddingW());
    OP_LOGD(nodeName, "strideH = %ld.", tiling.get_strideH());
    OP_LOGD(nodeName, "strideW = %ld.", tiling.get_strideW());
    OP_LOGD(nodeName, "colH = %ld.", tiling.get_colH());
    OP_LOGD(nodeName, "colW = %ld.", tiling.get_colW());
    OP_LOGD(nodeName, "----------------print Col2imTiling tiling data end.----------------");
}

void Col2imTiling::SetTilingData()
{
    context->SetBlockDim(totalCoreNum);
    tiling.set_totalLength(totalLength);
    tiling.set_outputSizeH(outputSizeH);
    tiling.set_outputSizeW(outputSizeW);
    tiling.set_kernelSizeH(kernelSizeH);
    tiling.set_kernelSizeW(kernelSizeW);
    tiling.set_dilationH(dilationH);
    tiling.set_dilationW(dilationW);
    tiling.set_paddingH(paddingH);
    tiling.set_paddingW(paddingW);
    tiling.set_strideH(strideH);
    tiling.set_strideW(strideW);
    tiling.set_colH(colH);
    tiling.set_colW(colW);
}

ge::graphStatus Col2imTiling::SetAttrParams()
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const auto kernelSizePtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, kernelSizePtr);
    OP_CHECK_IF(
        kernelSizePtr->GetSize() != DIM_NUM_2D, 
        OP_LOGE(context, "The dim of kernelSize shoule be 2."),
        return ge::GRAPH_FAILED);
    kernelSizeH = static_cast<int64_t>((reinterpret_cast<const int64_t *>(kernelSizePtr->GetData()))[FIRST_IDX_IN_VECTOR]);
    kernelSizeW = static_cast<int64_t>((reinterpret_cast<const int64_t *>(kernelSizePtr->GetData()))[SECOND_IDX_IN_VECTOR]);
    OP_CHECK_IF(
        kernelSizeH <= 0,
        OP_LOGE(context->GetNodeName(), "kernelSizeH must be greater than 0, but this is %ld.", kernelSizeH),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        kernelSizeW <= 0,
        OP_LOGE(context->GetNodeName(), "kernelSizeW must be greater than 0, but this is %ld.", kernelSizeW),
        return ge::GRAPH_FAILED);

    const auto dilationPtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dilationPtr);
    OP_CHECK_IF(
        dilationPtr->GetSize() != DIM_NUM_2D, 
        OP_LOGE(context, "The dim of dilation shoule be 2."),
        return ge::GRAPH_FAILED);
    dilationH = static_cast<int64_t>((reinterpret_cast<const int64_t *>(dilationPtr->GetData()))[FIRST_IDX_IN_VECTOR]);
    dilationW = static_cast<int64_t>((reinterpret_cast<const int64_t *>(dilationPtr->GetData()))[SECOND_IDX_IN_VECTOR]);
    OP_CHECK_IF(
        dilationH <= 0,
        OP_LOGE(context->GetNodeName(), "dilationH must be greater than 0, but this is %ld.", dilationH),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dilationW <= 0,
        OP_LOGE(context->GetNodeName(), "dilationW must be greater than 0, but this is %ld.", dilationW),
        return ge::GRAPH_FAILED);
    const auto paddingPtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingPtr);
    OP_CHECK_IF(
        paddingPtr->GetSize() != DIM_NUM_2D, 
        OP_LOGE(context, "The dim of padding shoule be 2."),
        return ge::GRAPH_FAILED);
    paddingH = static_cast<int64_t>((reinterpret_cast<const int64_t *>(paddingPtr->GetData()))[FIRST_IDX_IN_VECTOR]);
    paddingW = static_cast<int64_t>((reinterpret_cast<const int64_t *>(paddingPtr->GetData()))[SECOND_IDX_IN_VECTOR]);
    OP_CHECK_IF(
        paddingH < 0,
        OP_LOGE(context->GetNodeName(), "paddingH must be greater or equal than 0, but this is %ld.", paddingH),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        paddingW < 0,
        OP_LOGE(context->GetNodeName(), "paddingW must be greater or equal than 0, but this is %ld.", paddingW),
        return ge::GRAPH_FAILED);
    const auto stridePtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_3);
    OP_CHECK_NULL_WITH_CONTEXT(context, stridePtr);
    OP_CHECK_IF(
        stridePtr->GetSize() != DIM_NUM_2D, 
        OP_LOGE(context, "The dim of stride shoule be 2."),
        return ge::GRAPH_FAILED);
    strideH = static_cast<int64_t>((reinterpret_cast<const int64_t *>(stridePtr->GetData()))[FIRST_IDX_IN_VECTOR]);
    strideW = static_cast<int64_t>((reinterpret_cast<const int64_t *>(stridePtr->GetData()))[SECOND_IDX_IN_VECTOR]);
    OP_CHECK_IF(
        strideH <= 0,
        OP_LOGE(context->GetNodeName(), "strideH must be greater than 0, but this is %ld.", strideH),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        strideW <= 0,
        OP_LOGE(context->GetNodeName(), "strideW must be greater than 0, but this is %ld.", strideW),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Col2imTiling::GetPlatformInfo()
{
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        coreNum <= 0,
        OP_LOGE(context->GetNodeName(), "Failed to core num."),
        return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto res = context->SetLocalMemorySize(ubSize - DCACHE_SIZE);
    OP_LOGD(context->GetNodeName(), "SetLocalMemorySize ubSize = %lu, %d.", ubSize, res);

    return ge::GRAPH_SUCCESS;
}

bool Col2imTiling::GetDataTypeKey(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            dataTypeTilingKey = TYPE_MODE2;
            break;
        case ge::DT_BF16:
            dataTypeTilingKey = TYPE_MODE3;
            break;
        case ge::DT_FLOAT:
            dataTypeTilingKey = TYPE_MODE1;
            break;
        default:
            return false;
    }

    return true;
}

void Col2imTiling::SetTilingKey()
{
    tilingKey_ = dataTypeTilingKey;
}

uint64_t Col2imTiling::GetTilingKey()
{
    return tilingKey_;
}

ge::graphStatus Col2imTiling::GetInputTensorInfo()
{
    auto nodeName = context->GetNodeName();

    auto gradOut = context->GetDynamicInputTensor(INPUT_GRADOUT_IDX, 0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOut);
    auto &gradOutShape = gradOut->GetOriginShape();
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOutShape);
    auto gradOutDimNum = gradOutShape.GetDimNum();
    OP_CHECK_IF(
        gradOutDimNum != DIM_NUM_4D,
        OP_LOGE(context, "The dim num of gradOut shoule be 4, but this is %ld.", gradOutDimNum),
        return ge::GRAPH_FAILED);

    // 获取outputSize
    int64_t outputSizeArray[MAX_DIM_NUM] = {0};
    int64_t outputSizeLength = 0;

    if (GetConstInputData(context, INPUT_OUTPUTSIZE_IDX, outputSizeArray, outputSizeLength) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetConstInputData outputSize failed.");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(
        outputSizeLength != 2,
        OP_LOGE(context->GetNodeName(), "outputSizeLength must be 2, but this is %ld.", outputSizeLength),
        return ge::GRAPH_FAILED);
    outputSizeH = static_cast<int64_t>(outputSizeArray[FIRST_IDX_IN_VECTOR]);
    outputSizeW = static_cast<int64_t>(outputSizeArray[SECOND_IDX_IN_VECTOR]);
    OP_CHECK_IF(
        outputSizeH <= 0,
        OP_LOGE(context->GetNodeName(), "outputSizeH must be greater than 0, but this is %ld.", outputSizeH),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        outputSizeW <= 0,
        OP_LOGE(context->GetNodeName(), "outputSizeW must be greater than 0, but this is %ld.", outputSizeW),
        return ge::GRAPH_FAILED);

    // 获取所需处理的数据量totalLength以及colH、colW
    totalLength = 1;
    totalLength *= gradOutShape[N_DIM];
    totalLength *= gradOutShape[C_DIM];
    totalLength *= outputSizeH * outputSizeW;

    colH = (outputSizeH + 2 * paddingH - dilationH * (kernelSizeH - 1) - 1) / strideH + 1;
    colW = (outputSizeW + 2 * paddingW - dilationW * (kernelSizeW - 1) - 1) / strideW + 1;

    auto gradOutDesc = context->GetInputDesc(INPUT_GRADOUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOutDesc);
    gardInDType = gradOutDesc->GetDataType();
    OP_CHECK_NULL_WITH_CONTEXT(context, gardInDType);
    OP_CHECK_IF(
        GetDataTypeKey(gardInDType) == false,
        OP_LOGE(context->GetNodeName(), "The dtype of input gradOut must be in [float32, float16, bfloat16]."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Col2imTiling::Tiling4Block()
{
    auto nodeName = context->GetNodeName();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Col2imTiling::DoTiling()
{
    auto nodeName = context->GetNodeName();

    OP_CHECK_IF(
        SetAttrParams() != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "SetAttrParams failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetInputTensorInfo() != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "GetInputTensorInfo failed."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "GetPlatformInfo failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        Tiling4Block() != ge::GRAPH_SUCCESS, OP_LOGE(context->GetNodeName(), "Tiling4Block failed."), return ge::GRAPH_FAILED);
    SetTilingData();

    SetTilingKey();
    context->SetTilingKey(GetTilingKey());

    PrintInfo();

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] =
        ascendcPlatform.GetLibApiWorkSpaceSize(); // 设置总的workspace的数值大小，总的workspace空间由框架来申请并管理。

    // 固定写法
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;

}

static ge::graphStatus TilingForCol2im(gert::TilingContext *context)
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, "TilingForCol2im running begin.");

    Col2imTiling tilingObj(context);

    return tilingObj.DoTiling();
}

ge::graphStatus TilingPrepareForCol2im(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Col2im)
    .Tiling(TilingForCol2im)
    .TilingParse<Col2imCompileInfo>(TilingPrepareForCol2im);
}  // namespace optiling