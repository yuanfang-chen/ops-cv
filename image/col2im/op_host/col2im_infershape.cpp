/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file col2im_infershape.cpp
 * \brief col2im_infershape
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace {
constexpr uint32_t MAX_DIM_NUM = 8;
constexpr uint32_t INPUT_GRADOUT_IDX = 0;
constexpr uint32_t INPUT_OUTPUTSIZE_IDX = 1;
constexpr uint32_t OUTPUT_GRADIN_IDX = 0;
constexpr int64_t FIRST_IDX_IN_VECTOR = 0;
constexpr int64_t SECOND_IDX_IN_VECTOR = 1;
constexpr uint64_t ATTR_0 = 0;
constexpr uint32_t DIM_NUM_2D = 2;
constexpr uint32_t DIM_NUM_3D = 3;
constexpr uint32_t DIM_NUM_4D = 4;
constexpr uint32_t N_DIM = 0;
constexpr uint32_t C_DIM = 1;
constexpr uint32_t H_DIM = 0;
constexpr uint32_t W_DIM = 1;
} // namespace

namespace ops {
template <typename T>
ge::graphStatus CopyData2Array(const gert::Tensor* listTensor, int64_t listSize, int64_t dataList[])
{
    const T* listDataPtr = listTensor->GetData<T>();
    if (listDataPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    for (int64_t i = 0; i < listSize; i++) {
        dataList[i] = static_cast<int64_t>(listDataPtr[i]);
    }

    return ge::GRAPH_SUCCESS;
}

template <typename T>
ge::graphStatus InferShapeGetConstInputData(
    gert::InferShapeContext* context, const size_t idxInput, T& dataList, int64_t& dataListLength)
{
    auto listTensor = context->GetInputTensor(idxInput);
    if (listTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto inputSizeDesc = context->GetInputDesc(INPUT_OUTPUTSIZE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputSizeDesc);
    auto listDataType = inputSizeDesc->GetDataType();
    auto inputSizeShapePtr = context->GetInputShape(INPUT_OUTPUTSIZE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputSizeShapePtr);
    int64_t listSize = static_cast<int64_t>(inputSizeShapePtr->GetDim(0));
    dataListLength = listSize;
    

    if (listDataType == ge::DT_INT32) {
        return CopyData2Array<int32_t>(listTensor, listSize, dataList);
    }
    if (listDataType == ge::DT_INT64) {
        return CopyData2Array<int64_t>(listTensor, listSize, dataList);
    }

    return ge::GRAPH_FAILED;
}

static ge::graphStatus InferShapeCol2im(gert::InferShapeContext* context)
{
    int64_t outputSizeArray[MAX_DIM_NUM] = {0};
    int64_t outputSizeLength2 = 0;

    if (InferShapeGetConstInputData(context, INPUT_OUTPUTSIZE_IDX, outputSizeArray, outputSizeLength2) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto gradOutShapePtr = context->GetInputShape(INPUT_GRADOUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOutShapePtr);
    int64_t gradOutSize = static_cast<int64_t>(gradOutShapePtr->GetDimNum());
    OP_CHECK_IF(
        gradOutSize != DIM_NUM_4D, 
        OP_LOGE(context, "The dim num of gradOut shoule be 4, but this is %ld.", gradOutSize),
        return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto kernelSizePtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, kernelSizePtr);
    int64_t kernelSizeH = static_cast<int64_t>((reinterpret_cast<const int64_t *>(kernelSizePtr->GetData()))[FIRST_IDX_IN_VECTOR]);
    int64_t kernelSizeW = static_cast<int64_t>((reinterpret_cast<const int64_t *>(kernelSizePtr->GetData()))[SECOND_IDX_IN_VECTOR]);
    int64_t channel = gradOutShapePtr->GetDim(C_DIM);

    gert::Shape *y_shape = context->GetOutputShape(OUTPUT_GRADIN_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    y_shape->SetDimNum(DIM_NUM_4D);
    // for (int i = 0; i < gradOutSize-2; i++) {
    //     OP_LOGD(context->GetNodeName(), "gradOutShapePtr->GetDim(%d) is %ld.", i, gradOutShapePtr->GetDim(i));
    //     y_shape->SetDim(i, gradOutShapePtr->GetDim(i));
    // }.
    OP_LOGD(context->GetNodeName(), "batch is %ld.", gradOutShapePtr->GetDim(N_DIM));
    y_shape->SetDim(N_DIM, gradOutShapePtr->GetDim(N_DIM));
    OP_LOGD(context->GetNodeName(), "channel is %ld.", channel);
    y_shape->SetDim(C_DIM, channel);
    OP_LOGD(context->GetNodeName(), "outputSizeArray[FIRST_IDX_IN_VECTOR] is %ld.", outputSizeArray[FIRST_IDX_IN_VECTOR]);
    y_shape->SetDim(H_DIM, outputSizeArray[FIRST_IDX_IN_VECTOR]);
    OP_LOGD(context->GetNodeName(), "outputSizeArray[SECOND_IDX_IN_VECTOR] is %ld.", outputSizeArray[SECOND_IDX_IN_VECTOR]);
    y_shape->SetDim(W_DIM, outputSizeArray[SECOND_IDX_IN_VECTOR]);

    return GRAPH_SUCCESS;
}


graphStatus InferDtype4Col2im(gert::InferDataTypeContext *context)
{
    const auto dataColDTypeInfer = context->GetInputDataType(INPUT_GRADOUT_IDX);
    context->SetOutputDataType(OUTPUT_GRADIN_IDX, dataColDTypeInfer);

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Col2im).InferShape(InferShapeCol2im).InferDataType(InferDtype4Col2im);
} // namespace ops