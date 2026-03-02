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
 * \brief Ascend950(arch35) tiling impl (resize-style: internal Impl class + free function)
 */

#include "roi_pooling_with_argmax_tiling_base.h"
#include "../../op_kernel/arch35/roi_pooling_with_argmax_tiling_key.h"

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include <cmath>
#include <algorithm>

#include "exe_graph/runtime/storage_shape.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ge;

namespace optiling {

namespace {
constexpr int32_t NCHW_DIMS = 4;
constexpr int32_t ROI_DIMS = 2;
constexpr int32_t ROI_DIM_2_SHAPE = 5;
constexpr int32_t NHWC_H_DIM = 2;
constexpr int32_t NHWC_W_DIM = 3;
constexpr int32_t WS_SYS_SIZE = 16 * 1024 * 1024;
constexpr int32_t ATTR_INDEX_0 = 0;
constexpr int32_t ATTR_INDEX_1 = 1;
constexpr int32_t ATTR_INDEX_2 = 2;
constexpr int32_t ATTR_INDEX_3 = 3;
constexpr int32_t ATTR_INDEX_4 = 4;
constexpr int64_t MAX_THREAD_NUM = 256;
constexpr int64_t MAX_BLOCK_NUM = 64;

struct InputInfo {
  ge::DataType inputDtype;
  int64_t roiNumber;
  int64_t n;
  int64_t c;
  int64_t h;
  int64_t w;
  int64_t attrPoolH;
  int64_t attrPoolW;
  float attrSpatialH;
  float attrSpatialW;
  int64_t attrPoolChannel;
};

class RoiPoolingWithArgmaxAscendCTilingImpl {
public:
  explicit RoiPoolingWithArgmaxAscendCTilingImpl(gert::TilingContext* context) : context_(context) {}

  ge::graphStatus Init(const RoiPoolingWithArgmaxCompileInfo* compileInfo);
  ge::graphStatus DoTiling();

private:
  ge::graphStatus GetShapeAttrsInfo();
  void FillTilingData();
  void PrintTilingData();

  gert::TilingContext* context_ = nullptr;
  InputInfo inputData_{};
  RoiPoolingWithArgmaxTilingData tiling_;
  int64_t coreNum_ = 1;
  int64_t ubSize_ = 0;
};

ge::graphStatus RoiPoolingWithArgmaxAscendCTilingImpl::GetShapeAttrsInfo() {
  auto inputFM = context_->GetInputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, inputFM);
  auto inputFMShape = Ops::Cv::OpTiling::EnsureNotScalar(inputFM->GetStorageShape());

  OP_CHECK_IF(inputFMShape.GetDimNum() != NCHW_DIMS,
              OP_LOGE(context_->GetNodeName(),
                      "RoiPoolingWithArgmax: input0 feature map shape dim = %zu, should be equal 4",
                      inputFMShape.GetDimNum()),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(inputFMShape.GetShapeSize() <= 0,
              OP_LOGE(context_->GetNodeName(),
                      "RoiPoolingWithArgmax: input shape size %ld less than zero failed",
                      inputFMShape.GetShapeSize()),
              return ge::GRAPH_FAILED);
  auto inputFMDesc = context_->GetInputDesc(0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, inputFMDesc);
  auto inputFMDtype = inputFMDesc->GetDataType();
  if (inputFMDtype != ge::DataType::DT_FLOAT16 && inputFMDtype != ge::DataType::DT_FLOAT) {
    OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: input0 invalid dtype, should be float16 or float");
    return ge::GRAPH_FAILED;
  }
  inputData_.inputDtype = inputFMDtype;
  inputData_.n = inputFMShape.GetDim(0);
  inputData_.c = inputFMShape.GetDim(1);
  inputData_.h = inputFMShape.GetDim(NHWC_H_DIM);
  inputData_.w = inputFMShape.GetDim(NHWC_W_DIM);

  auto inputRoi = context_->GetInputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context_, inputRoi);
  auto inputRoiShape = Ops::Cv::OpTiling::EnsureNotScalar(inputRoi->GetStorageShape());

  OP_CHECK_IF(inputRoiShape.GetDimNum() != ROI_DIMS,
              OP_LOGE(context_->GetNodeName(),
                      "RoiPoolingWithArgmax: input1 ROI shape dim = %zu, should be equal 2",
                      inputRoiShape.GetDimNum()),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(inputRoiShape.GetShapeSize() <= 0,
              OP_LOGE(context_->GetNodeName(),
                      "RoiPoolingWithArgmax: input1 ROI shape size %ld less than zero failed",
                      inputRoiShape.GetShapeSize()),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(inputRoiShape.GetDim(1) != ROI_DIM_2_SHAPE,
              OP_LOGE(context_->GetNodeName(),
                      "RoiPoolingWithArgmax: input1 ROI shape dim 1 shape = %zu, should be equal 5",
                      inputRoiShape.GetDimNum()),
              return ge::GRAPH_FAILED);
  auto inputRoiDesc = context_->GetInputDesc(1);
  OP_CHECK_NULL_WITH_CONTEXT(context_, inputRoiDesc);
  auto inputRoiDtype = inputRoiDesc->GetDataType();
  if (inputRoiDtype != ge::DataType::DT_FLOAT16 && inputRoiDtype != ge::DataType::DT_FLOAT) {
    OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: input0 invalid dtype, should be float16 or float");
    return ge::GRAPH_FAILED;
  }
  if (inputRoiDtype != inputFMDtype) {
    OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: input0, input1 dtype must be the same");
    return ge::GRAPH_FAILED;
  }
  inputData_.roiNumber = inputRoiShape.GetDim(0);

  auto outY = context_->GetOutputShape(0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, outY);
  auto outYShape = Ops::Cv::OpTiling::EnsureNotScalar(outY->GetStorageShape());
  auto outYDesc = context_->GetOutputDesc(0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, outYDesc);
  auto outYDtype = outYDesc->GetDataType();
  if (outYDtype != ge::DataType::DT_FLOAT16 && outYDtype != ge::DataType::DT_FLOAT) {
    OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: output0 invalid dtype, should be float16 or float");
    return ge::GRAPH_FAILED;
  }
  if (outYDtype != inputRoiDtype) {
    OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: output0, input0 dtype must be the same");
    return ge::GRAPH_FAILED;
  }

  auto outArgMax = context_->GetOutputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context_, outArgMax);
  auto argMaxShape = Ops::Cv::OpTiling::EnsureNotScalar(outArgMax->GetStorageShape());
  if (argMaxShape != outYShape) {
    OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: Y shape and argmax shape is different");
    return ge::GRAPH_FAILED;
  }
  auto outArgMaxDesc = context_->GetOutputDesc(1);
  OP_CHECK_NULL_WITH_CONTEXT(context_, outArgMaxDesc);
  auto outArgMaxDtype = outArgMaxDesc->GetDataType();
  if (outArgMaxDtype != ge::DataType::DT_INT32) {
    OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: output1 invalid dtype, should be int32");
    return ge::GRAPH_FAILED;
  }

  auto attrs = context_->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
  auto poolHPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_0);
  OP_CHECK_NULL_WITH_CONTEXT(context_, poolHPtr);
  inputData_.attrPoolH = *poolHPtr;
  auto poolWPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_1);
  OP_CHECK_NULL_WITH_CONTEXT(context_, poolWPtr);
  inputData_.attrPoolW = *poolWPtr;
  OP_CHECK_IF(inputData_.attrPoolH <= 0 || inputData_.attrPoolW <= 0,
              OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: poolh, poolw must > 0"),
              return ge::GRAPH_FAILED);

  auto spatialScaleHPtr = attrs->GetAttrPointer<float>(ATTR_INDEX_2);
  OP_CHECK_NULL_WITH_CONTEXT(context_, spatialScaleHPtr);
  inputData_.attrSpatialH = *spatialScaleHPtr;
  auto spatialScaleWPtr = attrs->GetAttrPointer<float>(ATTR_INDEX_3);
  OP_CHECK_NULL_WITH_CONTEXT(context_, spatialScaleWPtr);
  inputData_.attrSpatialW = *spatialScaleWPtr;
  OP_CHECK_IF(inputData_.attrSpatialH <= 0 || inputData_.attrSpatialW <= 0,
              OP_LOGE(context_->GetNodeName(), "RoiPoolingWithArgmax: SpatialH, SpatialW must > 0"),
              return ge::GRAPH_FAILED);

  auto poolChannelPtr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_4);
  OP_CHECK_NULL_WITH_CONTEXT(context_, poolChannelPtr);
  inputData_.attrPoolChannel = *poolChannelPtr;

  OP_CHECK_IF(outYShape.GetDim(0) != inputData_.roiNumber || outYShape.GetDim(1) != inputData_.c ||
                  outYShape.GetDim(2) != inputData_.attrPoolH || outYShape.GetDim(3) != inputData_.attrPoolW,
              OP_LOGE(context_->GetNodeName(),
                      "RoiPoolingWithArgmax: output shape [%ld, %ld, %ld, %ld] not support",
                      outYShape.GetDim(0), outYShape.GetDim(1), outYShape.GetDim(2), outYShape.GetDim(3)),
              return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus RoiPoolingWithArgmaxAscendCTilingImpl::Init(const RoiPoolingWithArgmaxCompileInfo* compileInfo) {
  OP_LOGD(context_->GetNodeName(), "Enter RoiPoolingWithArgmaxAscendCTilingImpl init.");
  coreNum_ = compileInfo->core_num;
  ubSize_ = static_cast<int64_t>(compileInfo->ub_max_size);
  OP_CHECK_IF(coreNum_ <= 0 || ubSize_ <= 0,
              OP_LOGE(context_->GetNodeName(), "coreNum or ub_max_size is invalid"),
              return ge::GRAPH_FAILED);
  OP_CHECK_IF(GetShapeAttrsInfo() != ge::GRAPH_SUCCESS,
              OP_LOGE(context_->GetNodeName(), "GetShapeAttrsInfo failed."),
              return ge::GRAPH_FAILED);
  OP_LOGD(context_->GetNodeName(), "Exit RoiPoolingWithArgmaxAscendCTilingImpl init.");
  return ge::GRAPH_SUCCESS;
}

void RoiPoolingWithArgmaxAscendCTilingImpl::FillTilingData() {
  tiling_.set_fmBatch(inputData_.n);
  tiling_.set_channels(inputData_.c);
  tiling_.set_fmHeight(inputData_.h);
  tiling_.set_fmWidth(inputData_.w);
  tiling_.set_roiNumber(inputData_.roiNumber);
  tiling_.set_poolH(inputData_.attrPoolH);
  tiling_.set_poolW(inputData_.attrPoolW);
  tiling_.set_spatialH(inputData_.attrSpatialH);
  tiling_.set_spatialW(inputData_.attrSpatialW);
  tiling_.set_poolChannel(inputData_.attrPoolChannel);
  int64_t outputDataCount =
      tiling_.get_roiNumber() * tiling_.get_channels() * tiling_.get_poolH() * tiling_.get_poolW();
  int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
  int64_t blockNum = std::min((outputDataCount + threads - 1) / threads, MAX_BLOCK_NUM);
  tiling_.set_threadNums(static_cast<uint64_t>(threads));
  tiling_.set_blockNums(static_cast<uint64_t>(blockNum));
}

void RoiPoolingWithArgmaxAscendCTilingImpl::PrintTilingData() {
  OP_LOGD(context_->GetNodeName(), "[RoiPoolingWithArgmax] tiling.threadNums: %lu", tiling_.get_threadNums());
  OP_LOGD(context_->GetNodeName(), "[RoiPoolingWithArgmax] tiling.blockNums: %lu", tiling_.get_blockNums());
  OP_LOGD(context_->GetNodeName(), "[RoiPoolingWithArgmax] tiling.fmBatch: %lu", tiling_.get_fmBatch());
  OP_LOGD(context_->GetNodeName(), "[RoiPoolingWithArgmax] tiling.roiNumber: %lu", tiling_.get_roiNumber());
  OP_LOGD(context_->GetNodeName(), "[RoiPoolingWithArgmax] tiling.poolH: %ld, poolW: %ld",
          tiling_.get_poolH(), tiling_.get_poolW());
}

ge::graphStatus RoiPoolingWithArgmaxAscendCTilingImpl::DoTiling() {
  OP_LOGD(context_->GetNodeName(), "Enter RoiPoolingWithArgmaxAscendCTilingImpl DoTiling.");
  FillTilingData();
  PrintTilingData();

  int64_t blockNum = static_cast<int64_t>(tiling_.get_blockNums());
  context_->SetBlockDim(static_cast<uint32_t>(blockNum));
  const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_SCH_MODE_SIMT_INT32);
  context_->SetTilingKey(tilingKey);

  OP_CHECK_IF(context_->GetRawTilingData()->GetCapacity() < tiling_.GetDataSize(),
              OP_LOGE(context_->GetNodeName(), "tiling data size %zu larger than capacity %zu.",
                      tiling_.GetDataSize(), context_->GetRawTilingData()->GetCapacity()),
              return ge::GRAPH_FAILED);
  tiling_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
  context_->GetRawTilingData()->SetDataSize(tiling_.GetDataSize());

  size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
  OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
  currentWorkspace[0] = static_cast<size_t>(WS_SYS_SIZE);

  OP_LOGD(context_->GetNodeName(), "Exit RoiPoolingWithArgmaxAscendCTilingImpl DoTiling.");
  return ge::GRAPH_SUCCESS;
}

}  // anonymous namespace

ge::graphStatus Tiling4RoiPoolingWithArgmaxForAscendC(gert::TilingContext* context,
                                                      const RoiPoolingWithArgmaxCompileInfo* compileInfo) {
  OP_LOGD(context->GetNodeName(), "Start Tiling4RoiPoolingWithArgmaxForAscendC.");
  RoiPoolingWithArgmaxAscendCTilingImpl tilingImpl(context);
  if (tilingImpl.Init(compileInfo) != ge::GRAPH_SUCCESS) {
    OP_LOGE(context->GetNodeName(), "Tiling4RoiPoolingWithArgmaxForAscendC init failed.");
    return ge::GRAPH_FAILED;
  }
  if (tilingImpl.DoTiling() != ge::GRAPH_SUCCESS) {
    OP_LOGE(context->GetNodeName(), "Tiling4RoiPoolingWithArgmaxForAscendC do tiling failed.");
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

}  // namespace optiling
