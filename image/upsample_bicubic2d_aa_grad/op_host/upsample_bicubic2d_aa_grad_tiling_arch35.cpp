/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file upsample_bicubic2d_aa_grad_tiling_arch35.cpp
 * \brief
 */

#include <iostream>
#include <cmath>
#include "tiling/platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include "tiling_base/tiling_base.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "upsample_bicubic2d_aa_grad_tiling.h"
#include "image/upsample_bicubic2d_aa_grad/op_kernel/arch35/upsample_bicubic2d_aa_grad_tiling_data.h"
#include "image/upsample_bicubic2d_aa_grad/op_kernel/arch35/upsample_bicubic2d_aa_grad_tiling_key.h"

namespace optiling {
using namespace Ops::Cv::OpTiling;

constexpr int32_t CONST_0 = 0;
constexpr int32_t CONST_1 = 1;
constexpr int32_t CONST_2 = 2;
constexpr int32_t CONST_3 = 3;
constexpr int32_t CONST_4 = 4;
constexpr int64_t INPUT_DIMS = 4;
constexpr int64_t THREAD_NUM = 512; // simt开的线程数
constexpr int32_t CACHE_LINE = 128;
constexpr size_t WORKSPACE_SIZE = static_cast<size_t>(16 * 1024 * 1024);

struct BaseTilingData {
    int64_t dimN = 0;
    int64_t dimC = 0;
    int64_t inH = 0;
    int64_t inW = 0;
    int64_t outH = 0;
    int64_t outW = 0;
    int64_t outSize = 0;
    int64_t alignCorners = 0;
    int64_t blkProcessNum = 0;
    float scaleH = 0.0;
    float scaleW = 0.0;
    float invScaleH = 0.0;
    float invScaleW = 0.0;
    float supportH = 0.0;
    float supportW = 0.0;
    int32_t isInt32 = 1;
    int32_t schId = 0;
    int32_t isDeterministic = 0;
    int32_t coreNum = 0;
    int32_t ubSize = 0;
    int32_t realCoreNum = 0;
    int32_t tailBlockNum = 0;
    int32_t ubFactor = 0;
    int32_t dtypeSize = 0;
    int32_t cacheLineNum = 0;
    int32_t oneBlockNum = 0;
};

static const std::map<ge::DataType, int32_t> inputDtypeList = { { ge::DT_FLOAT, 4 },
    { ge::DT_FLOAT16, 2 },
    { ge::DT_BF16, 2 } };
class UpsampleBicubic2dAAGradRegbaseTiling {
public:
    explicit UpsampleBicubic2dAAGradRegbaseTiling(gert::TilingContext *context) : context_(context){};

    ge::graphStatus Init();
    ge::graphStatus DoTiling();

private:
    ge::graphStatus CheckInputParams();
    ge::graphStatus CheckInputShapeAndAttr();
    void ComputeScalesSupportValues(float originalScaleH, float originalScaleW);
    void CalTilingData();
    void ComputeDataCopy();
    void FillTilingData();
    void PrintTilingData();
    float ComputeScale(int64_t inSize, int64_t outSize, float originalScale);

private:
    BaseTilingData baseTiling_;
    gert::TilingContext *context_ = nullptr;
    UpsampleBicubic2dAAGradRegBaseTilingData *tilingData_{ nullptr };
};

void UpsampleBicubic2dAAGradRegbaseTiling::ComputeDataCopy()
{
    int64_t coreNum = static_cast<int64_t>(baseTiling_.coreNum);
    if (baseTiling_.outSize <= static_cast<int64_t>(baseTiling_.cacheLineNum * baseTiling_.coreNum)) {
        baseTiling_.realCoreNum = static_cast<int32_t>(baseTiling_.outSize) / baseTiling_.cacheLineNum;
    }
    if (baseTiling_.realCoreNum == 0) {
        baseTiling_.realCoreNum = 1;
    }
    baseTiling_.blkProcessNum = baseTiling_.outSize / static_cast<int64_t>(baseTiling_.realCoreNum);
    baseTiling_.tailBlockNum =
        static_cast<int32_t>(baseTiling_.outSize % static_cast<int64_t>(baseTiling_.realCoreNum));
    baseTiling_.ubFactor =
        (baseTiling_.ubSize - baseTiling_.oneBlockNum * baseTiling_.dtypeSize) / (CONST_2 * baseTiling_.dtypeSize);
    baseTiling_.ubFactor = (baseTiling_.ubFactor / baseTiling_.oneBlockNum) * baseTiling_.oneBlockNum;
    return;
}

void UpsampleBicubic2dAAGradRegbaseTiling::CalTilingData()
{
    int64_t outHW = baseTiling_.outH * baseTiling_.outW;
    int64_t outCHW = baseTiling_.dimC * outHW;
    int64_t outNCHW = baseTiling_.dimN * outCHW;
    int64_t maxNum = static_cast<int64_t>(baseTiling_.coreNum) * THREAD_NUM;
    bool isDataCopy = baseTiling_.outH == baseTiling_.inH && baseTiling_.outW == baseTiling_.inW && 
        baseTiling_.scaleH == 1.0f && baseTiling_.scaleW == 1.0f;
    baseTiling_.realCoreNum = baseTiling_.coreNum;
    baseTiling_.cacheLineNum = CACHE_LINE / baseTiling_.dtypeSize;

    if (isDataCopy) {
        OP_LOGI(context_, "enter datacopy");
        baseTiling_.schId = CONST_0; // 纯copy模板
        baseTiling_.isInt32 = 0;
        ComputeDataCopy();
    } else if (baseTiling_.isDeterministic) {
        OP_LOGI(context_, "enter simt nchw deterministic");
        int64_t coreNum = static_cast<int64_t>(baseTiling_.coreNum);
        if (outNCHW < coreNum) {
            baseTiling_.realCoreNum = static_cast<int32_t>(outNCHW);
        }
        baseTiling_.schId = CONST_1; // nchw 分线程
        int64_t allNum = outNCHW;
        baseTiling_.blkProcessNum = allNum / static_cast<int64_t>(baseTiling_.realCoreNum);
        baseTiling_.tailBlockNum = static_cast<int32_t>(allNum % static_cast<int64_t>(baseTiling_.realCoreNum));
    } else {
        OP_LOGI(context_, "enter simt nchw non-deterministic");
        int64_t coreNum = static_cast<int64_t>(baseTiling_.coreNum);
        int64_t inNCHW = baseTiling_.dimN * baseTiling_.dimC * baseTiling_.inH * baseTiling_.inW;
        if (inNCHW < coreNum) {
            baseTiling_.realCoreNum = static_cast<int32_t>(inNCHW);
        }
        baseTiling_.schId = CONST_1; // nchw 分线程
        int64_t allNum = inNCHW;
        baseTiling_.blkProcessNum = allNum / static_cast<int64_t>(baseTiling_.realCoreNum);
        baseTiling_.tailBlockNum = static_cast<int32_t>(allNum % static_cast<int64_t>(baseTiling_.realCoreNum));
    }
    return;
}

float UpsampleBicubic2dAAGradRegbaseTiling::ComputeScale(int64_t inSize, int64_t outSize, float originalScale)
{
    if (baseTiling_.alignCorners) {
        if (inSize > 1) {
            return static_cast<float>(outSize - 1) / (inSize - 1);
        } else {
            return static_cast<float>(0);
        }
    } else {
        if (originalScale > 0.0f) {
            return originalScale;
        } else {
            return static_cast<float>(outSize) / inSize;
        }
    }
}

void UpsampleBicubic2dAAGradRegbaseTiling::ComputeScalesSupportValues(float originalScaleH, float originalScaleW)
{
    baseTiling_.scaleH = ComputeScale(baseTiling_.inH, baseTiling_.outH, originalScaleH);
    baseTiling_.scaleW = ComputeScale(baseTiling_.inW, baseTiling_.outW, originalScaleW);
    baseTiling_.invScaleH = (baseTiling_.scaleH >= 1.0f) ? (1.0f / baseTiling_.scaleH) : 1.0f;
    baseTiling_.invScaleW = (baseTiling_.scaleW >= 1.0f) ? (1.0f / baseTiling_.scaleW) : 1.0f;
    baseTiling_.supportH = (baseTiling_.scaleH >= 1.0f) ? (2.0f * baseTiling_.scaleH) : 2.0f;
    baseTiling_.supportW = (baseTiling_.scaleW >= 1.0f) ? (2.0f * baseTiling_.scaleW) : 2.0f;
}

ge::graphStatus UpsampleBicubic2dAAGradRegbaseTiling::CheckInputParams()
{
    auto input = context_->GetInputDesc(CONST_0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input);
    auto inputDtype = input->GetDataType();
    OP_CHECK_IF(inputDtypeList.count(inputDtype) == 0,
        OP_LOGE(context_, "input dtype is not support, but input dtype is %d", inputDtype), return ge::GRAPH_FAILED);
    auto inputFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(input->GetStorageFormat()));
    OP_CHECK_IF((inputFormat != ge::Format::FORMAT_ND && inputFormat != ge::Format::FORMAT_NCHW),
        OP_LOGE(context_, "input format is not support, but input format is %d", inputDtype), return ge::GRAPH_FAILED);
    baseTiling_.dtypeSize = inputDtypeList.find(inputDtype)->second;
    int32_t ubBlockSize = static_cast<int32_t>(Ops::Base::GetUbBlockSize(context_));
    baseTiling_.oneBlockNum = ubBlockSize / baseTiling_.dtypeSize;
    auto outDescPtr0 = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outDescPtr0);
    auto outDtype = outDescPtr0->GetDataType();
    OP_CHECK_IF(outDtype != inputDtype, OP_LOGE(context_, "input and output dtype must be same"),
        return ge::GRAPH_FAILED);
    auto outFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(outDescPtr0->GetStorageFormat()));
    OP_CHECK_IF(outFormat != inputFormat, OP_LOGE(context_, "input and output format must be same"),
        return ge::GRAPH_FAILED);
    auto inputX = context_->GetInputShape(0);
    auto outY = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outY);
    auto inputShape = EnsureNotScalar(inputX->GetStorageShape());
    auto outShape = EnsureNotScalar(outY->GetStorageShape());
    OP_CHECK_IF((inputShape.GetDimNum() != INPUT_DIMS) || (outShape.GetDimNum() != INPUT_DIMS),
        OP_LOGE(context_, "The dim of input0 or output0 should be equal to 4."), return ge::GRAPH_FAILED);
    int64_t inputSize = inputShape.GetShapeSize();
    int64_t outputSize = outShape.GetShapeSize();
    baseTiling_.dimN = inputShape.GetDim(CONST_0);
    baseTiling_.dimC = inputShape.GetDim(CONST_1);
    baseTiling_.inH = inputShape.GetDim(CONST_2);
    baseTiling_.inW = inputShape.GetDim(CONST_3);
    baseTiling_.outH = outShape.GetDim(CONST_2);
    baseTiling_.outW = outShape.GetDim(CONST_3);
    baseTiling_.outSize = outputSize;
    // printf("dimN %ld, dimC %ld, inH %ld, inW %ld, outH %ld, outW %ld, outSize %ld\n", baseTiling_.dimN, baseTiling_.dimC, baseTiling_.inH, baseTiling_.inW, baseTiling_.outH, baseTiling_.outW, baseTiling_.outSize);
    OP_CHECK_IF(inputSize == 0 || outputSize == 0, OP_LOGE(context_, "not support empty input or output"),
        ge::GRAPH_FAILED);
    int64_t int32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    int32_t isInt32 = static_cast<int32_t>((inputSize <= int32Max) && (outputSize <= int32Max));
    baseTiling_.isInt32 = isInt32;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UpsampleBicubic2dAAGradRegbaseTiling::CheckInputShapeAndAttr()
{
    auto outDescPtr0 = context_->GetOutputShape(0);
    auto outShape = outDescPtr0->GetStorageShape();
    int64_t outN = outShape.GetDim(CONST_0);
    int64_t outC = outShape.GetDim(CONST_1);
    OP_CHECK_IF((outN != baseTiling_.dimN) || (outC != baseTiling_.dimC),
        OP_LOGE(context_, "The N and C dimensions of the input and output need to be the same."),
        return ge::GRAPH_FAILED);
    auto *attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_, "attrs is nullptr"), return ge::GRAPH_FAILED);
    auto outputSize = attrs->GetAttrPointer<gert::ContinuousVector>(CONST_0);
    OP_CHECK_IF(outputSize == nullptr, OP_LOGE(context_, "outputSize is nullptr"), return ge::GRAPH_FAILED);
    auto inputSize = attrs->GetAttrPointer<gert::ContinuousVector>(CONST_1);
    OP_CHECK_IF(inputSize == nullptr, OP_LOGE(context_, "inputSize is nullptr"), return ge::GRAPH_FAILED);
    const bool *alignCornersPtr = attrs->GetAttrPointer<bool>(CONST_2);
    OP_CHECK_IF(alignCornersPtr == nullptr, OP_LOGE(context_, "alignCornersPtr is nullptr"), return ge::GRAPH_FAILED);
    baseTiling_.alignCorners = *alignCornersPtr ? 1 : 0;
    const float *scaleHPtr = attrs->GetAttrPointer<float>(CONST_3);
    OP_CHECK_IF(scaleHPtr == nullptr, OP_LOGE(context_, "scaleHPtr is nullptr"), return ge::GRAPH_FAILED);
    float originalScaleH = *scaleHPtr;
    const float *scaleWPtr = attrs->GetAttrPointer<float>(CONST_4);
    OP_CHECK_IF(scaleWPtr == nullptr, OP_LOGE(context_, "scaleWPtr is nullptr"), return ge::GRAPH_FAILED);
    float originalScaleW = *scaleWPtr;
    OP_LOGI(context_, "alignCorners %ld, originalScaleH %f, originalScaleW %f", baseTiling_.alignCorners, originalScaleH, originalScaleW);
    int64_t outSizeNum = outputSize->GetSize();
    OP_CHECK_IF(outSizeNum != CONST_2, OP_LOGE(context_, "the num of outputSize is %ld, invalid, must be 2", outSizeNum), return ge::GRAPH_FAILED);
    int64_t inputSizeNum = inputSize->GetSize();
    OP_CHECK_IF(inputSizeNum != CONST_4, OP_LOGE(context_, "the num of inputSize is %ld, invalid, must be 4", inputSizeNum), return ge::GRAPH_FAILED);

    const int64_t *inputData = reinterpret_cast<const int64_t *>(inputSize->GetData());
    OP_CHECK_IF((baseTiling_.outH != inputData[CONST_2]) || (baseTiling_.outW != inputData[CONST_3]),
        OP_LOGE(context_, "The gradInput H W dimensions must be the same as the attribute inputSize H W."),
        return ge::GRAPH_FAILED);
    const int64_t *outputData = reinterpret_cast<const int64_t *>(outputSize->GetData());
    OP_CHECK_IF((baseTiling_.inH != outputData[CONST_0]) || (baseTiling_.inW != outputData[CONST_1]),
        OP_LOGE(context_, "The gradOutput H W dimensions must be the same as the attribute outputSize H W."),
        return ge::GRAPH_FAILED);
    ComputeScalesSupportValues(originalScaleH, originalScaleW);
    return ge::GRAPH_SUCCESS;
}

void UpsampleBicubic2dAAGradRegbaseTiling::FillTilingData()
{
    tilingData_->blkProcessNum = baseTiling_.blkProcessNum;
    tilingData_->lenN = baseTiling_.dimN;
    tilingData_->lenC = baseTiling_.dimC;
    tilingData_->inH = baseTiling_.inH;
    tilingData_->inW = baseTiling_.inW;
    tilingData_->outH = baseTiling_.outH;
    tilingData_->outW = baseTiling_.outW;
    tilingData_->alignCorners = baseTiling_.alignCorners;
    tilingData_->ubFactor = baseTiling_.ubFactor;
    tilingData_->tailBlockNum = baseTiling_.tailBlockNum;
    tilingData_->scaleH = baseTiling_.scaleH;
    tilingData_->scaleW = baseTiling_.scaleW;
    tilingData_->invScaleH = baseTiling_.invScaleH;
    tilingData_->invScaleW = baseTiling_.invScaleW;
    tilingData_->supportH = baseTiling_.supportH;
    tilingData_->supportW = baseTiling_.supportW;
    // printf("blkProcessNum %ld\n", tilingData_->blkProcessNum);
    // printf("lenN %ld\n", tilingData_->lenN);
    // printf("lenC %ld\n", tilingData_->lenC);
    // printf("inH %ld\n", tilingData_->inH);
    // printf("inW %ld\n", tilingData_->inW);
    // printf("outH %ld\n", tilingData_->outH);
    // printf("outW %ld\n", tilingData_->outW);
    // printf("alignCorners %ld\n", tilingData_->alignCorners);
    // printf("ubFactor %d\n", tilingData_->ubFactor);
    // printf("tailBlockNum %d\n", tilingData_->tailBlockNum);
    // printf("scaleH %f\n", tilingData_->scaleH);
    // printf("scaleW %f\n", tilingData_->scaleW);
    // printf("invScaleH %f\n", tilingData_->invScaleH);
    // printf("invScaleW %f\n", tilingData_->invScaleW);
    // printf("supportH %f\n", tilingData_->supportH);
    // printf("supportW %f\n", tilingData_->supportW);
}

void UpsampleBicubic2dAAGradRegbaseTiling::PrintTilingData()
{
    OP_LOGD(context_,
        "blkProcessNum %ld, lenN %ld, lenC %ld, inH %ld, inW %ld, outH %ld, outW %ld, alignCorners %ld, "
        "ubFactor %d, tailBlockNum %d, scaleH %f, scaleW %f, invScaleH %f, invScaleW %f, supportH %f, supportW %f",
        tilingData_->blkProcessNum, tilingData_->lenN, tilingData_->lenC, tilingData_->inH, tilingData_->inW, 
        tilingData_->outH, tilingData_->outW, tilingData_->alignCorners, tilingData_->ubFactor, 
        tilingData_->tailBlockNum, tilingData_->scaleH, tilingData_->scaleW, tilingData_->invScaleH, tilingData_->invScaleW, 
        tilingData_->supportH, tilingData_->supportW);
}

ge::graphStatus UpsampleBicubic2dAAGradRegbaseTiling::Init()
{
    fe::PlatFormInfos *platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context_, "coreNum must greater than zero, but is %ld", coreNum),
        return ge::GRAPH_FAILED);
    baseTiling_.coreNum = coreNum;
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= 0UL, OP_LOGE(context_, "ubSize must greater than zero, but is %lu", ubSize),
        return ge::GRAPH_FAILED);
    OP_LOGI(context_, "coreNum is %ld, ubSize is %lu", coreNum, ubSize);
    baseTiling_.ubSize = static_cast<int32_t>(ubSize);
    if (tilingData_ == nullptr) {
        tilingData_ = context_->GetTilingData<UpsampleBicubic2dAAGradRegBaseTilingData>();
        OP_CHECK_IF(tilingData_ == nullptr, OP_LOGE(context_, "get tilingdata ptr failed"), return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF((memset_s(tilingData_, sizeof(UpsampleBicubic2dAAGradRegBaseTilingData), 0,
        sizeof(UpsampleBicubic2dAAGradRegBaseTilingData)) != EOK),
        OP_LOGE(context_, "memset tilingdata failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus UpsampleBicubic2dAAGradRegbaseTiling::DoTiling()
{
    OP_CHECK_IF(CheckInputParams() != ge::GRAPH_SUCCESS, OP_LOGE(context_, "CheckInputParams is failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckInputShapeAndAttr() != ge::GRAPH_SUCCESS, OP_LOGE(context_, "CheckInputShapes is failed"),
        return ge::GRAPH_FAILED);
    CalTilingData();
    FillTilingData();
    PrintTilingData();
    uint64_t schId = static_cast<uint64_t>(baseTiling_.schId);
    uint64_t isInt32 = static_cast<uint64_t>(baseTiling_.isInt32);
    uint64_t isDeterministic = static_cast<uint64_t>(baseTiling_.isDeterministic);
    const uint64_t tilingKey = GET_TPL_TILING_KEY((uint64_t)schId, (uint64_t)isInt32, (uint64_t)isDeterministic);
    OP_LOGI(context_, "tilingKey %lu, schId %lu, isInt32 %lu, isDeterministic %lu, realCoreNum %d", tilingKey, schId, isInt32,
        isDeterministic, baseTiling_.realCoreNum);
    // printf("tilingKey %lu, schId %lu, isInt32 %lu, isDeterministic %lu, realCoreNum %d\n", tilingKey, schId, isInt32,
    //     baseTiling_.realCoreNum);
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(baseTiling_.realCoreNum);
    context_->SetNeedAtomic(true);
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4UpsampleBicubic2dAAGradRegbase(gert::TilingContext *context)
{
    UpsampleBicubic2dAAGradRegbaseTiling tilingImpl = UpsampleBicubic2dAAGradRegbaseTiling(context);
    if (tilingImpl.Init() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "Tiling4UpsampleBicubic2dAAGradRegbase init failed.");
        return ge::GRAPH_FAILED;
    }

    if (tilingImpl.DoTiling() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "Tiling4UpsampleBicubic2dAAGradRegbase do tiling failed.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGI(context, "end Tiling4UpsampleBicubic2dAAGradRegbase");
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
