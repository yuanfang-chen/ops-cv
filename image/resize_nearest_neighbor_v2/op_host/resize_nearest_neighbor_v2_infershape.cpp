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
 * \file resize_nearest_neighbor_v2_infershap.cpp
 * \brief resize_nearest_neighbor_v2_infershap
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "infershape_utils.h"

using namespace ge;
namespace ops {
static constexpr size_t IN_X = 0;
static constexpr size_t IN_SIZE = 1;
static constexpr size_t ATTR_2_IDX = 2;
static constexpr size_t OUT_Y = 0;
static constexpr size_t SIZE_NUM_2D = 2;
static const int64_t OUTPUT_DIM_NUM = 4;
static constexpr size_t IDX_DEPENDCY = 1;
struct OutInfo {
    int64_t outputH{0};
    int64_t outputW{0};
};

template <typename T>
static bool GetSizeValue(
    const gert::InferShapeContext* context, const gert::Tensor* sizeTensor, OutInfo& outSize)
{
    const T* sizeValue = sizeTensor->GetData<T>();
    const size_t sizeNum = sizeTensor->GetShapeSize();
    OP_CHECK_IF(
        sizeNum != SIZE_NUM_2D, OP_LOGE(context->GetNodeName(), "The size number must be 2, but is %d", sizeNum),
        return false);

    outSize.outputH = static_cast<int64_t>(sizeValue[0]);
    outSize.outputW = static_cast<int64_t>(sizeValue[1]);
    return true;
}

static bool GetSizeForResizeNearestNeighborV2(
    const gert::InferShapeContext* context, const gert::Tensor* sizeTensor, OutInfo& outSize)
{
    if (!Ops::Cv::IsConstTensor(sizeTensor)) {
        OP_LOGW(context->GetNodeName(), "the input is not const tensor, outSize will be -1.");
        outSize.outputH = ge::UNKNOWN_DIM;
        outSize.outputW = ge::UNKNOWN_DIM;
        return true;
    }
    ge::DataType sizeDtype = sizeTensor->GetDataType();
    switch (sizeDtype) {
        case ge::DT_INT32: {
            OP_CHECK_IF(
                !GetSizeValue<int32_t>(context, sizeTensor, outSize),
                OP_LOGE(context->GetNodeName(), "Get size const for int32 failed!"), return false);
            break;
        }
        case ge::DT_INT64: {
            OP_CHECK_IF(
                !GetSizeValueFor2D<int64_t>(context, sizeTensor, outSize),
                OP_LOGE(context->GetNodeName(), "Get size const for int64 failed!"), return false);
            break;
        }
        default:
            OP_LOGE_WITH_INVALID_INPUT_DTYPE(
                context->GetNodeName(), "size", Ops::Base::ToString(sizeDtype).c_str(), "[int32, int64]");
            return false;
    }
    return true;
}

static bool ResizeInfershapeFor2D(
    const gert::InferShapeContext* context, const gert::Shape* xShape, const ge::Format inputFormat,
    const OutInfo& outInfo, gert::Shape* yShape)
{
    OP_LOGD(context->GetNodeName(), "Begin to do ResizeInfershape");
    OP_LOGD(context->GetNodeName(), "input x shape = %s", Ops::Base::ToString(*xShape).c_str());
    OP_LOGD(context->GetNodeName(), "input x format = %s", Ops::Base::ToString(inputFormat).c_str());
    OP_CHECK_IF(
        inputFormat != FORMAT_NHWC && inputFormat != FORMAT_NCHW,
        OP_LOGE(
            context->GetNodeName(), "input format only support [NHWC,NCHW], but is %s",
            Ops::Base::ToString(inputFormat).c_str()),
        return false);

    // -2 infer shape
    if (Ops::Base::IsUnknownRank(*xShape)) {
        OP_LOGD(context->GetNodeName(), "xShape is UnknownRank, set output_shape to (-1, -1, -1, -1)");
        Ops::Base::SetUnknownShape(OUTPUT_DIM_NUM, *yShape);
    } else {
        constexpr size_t outputLen = OUTPUT_DIM_NUM;
        const size_t inputDimSize = xShape->GetDimNum();
        OP_CHECK_IF(
            inputDimSize != outputLen,
            OP_LOGE(
                context->GetNodeName(), "input shape only support 4D, but is %s",
                Ops::Base::ToString(*xShape).c_str()),
            return false);

        *yShape = *xShape;
    }

    const size_t imageHidx = inputFormat == FORMAT_NHWC ? 1 : 2;
    const size_t imageWidx = inputFormat == FORMAT_NHWC ? 2 : 3;
    yShape->SetDim(imageHidx, outInfo.outputH);
    yShape->SetDim(imageWidx, outInfo.outputW);

    OP_LOGD(context->GetNodeName(), "output y = %s", Ops::Base::ToString(*yShape).c_str());
    OP_LOGD(context->GetNodeName(), "End to do InferShape4ResizeNearestNeighborV2");
    return true;
}

static ge::graphStatus InferShape4ResizeNearestNeighborV2(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "begin to do InferShape4ResizeNearestNeighborV2");
  const gert::Shape* xShape = context->GetInputShape(IN_X);
  OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
  gert::Shape* yShape = context->GetOutputShape(OUT_Y);
  OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
  const gert::Tensor* sizeTensor = context->GetInputTensor(IN_SIZE);
  OP_CHECK_NULL_WITH_CONTEXT(context, sizeTensor);

  OutInfo outSize;
  OP_LOGD(context->GetNodeName(), "begin to get size from input %ld.", IN_SIZE);
  OP_CHECK_IF(!GetSizeForResizeNearestNeighborV2(context, sizeTensor, outSize),
              OP_LOGE(context->GetNodeName(), "Get size const failed!"),
              return ge::GRAPH_FAILED);

  auto xInputDesc = context->GetInputDesc(IN_X);
  OP_CHECK_NULL_WITH_CONTEXT(context, xInputDesc);
  ge::Format inputFormat = xInputDesc->GetOriginFormat();
  OP_CHECK_IF(!ResizeInfershapeFor2D(context, xShape, inputFormat, outSize, yShape),
              OP_LOGE(context->GetNodeName(), "Do ResizeInfershape failed!"),
              return ge::GRAPH_FAILED);

  OP_LOGD(context->GetNodeName(), "Do InferShape4Resize2DWithConstSize success");

  return ge::GRAPH_SUCCESS;
}

static graphStatus InferDtype4ResizeNearestNeighborV2(gert::InferDataTypeContext *context)
{
    auto xDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, xDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ResizeNearestNeighborV2).InferShape(InferShape4ResizeNearestNeighborV2)
                                           .InputsDataDependency({IN_SIZE})
                                           .InferDataType(InferDtype4ResizeNearestNeighborV2);

}  // namespace ops
