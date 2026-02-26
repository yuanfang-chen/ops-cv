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
 * \file sort_nms_tiling_arch35.cpp
 * \brief sorted_nms_tiling_arch35 impl info
 */

#include "sorted_nms_tiling_arch35.h"
#include "tiling_base/tiling_templates_registry.h"
#include "tiling_base/tiling_util.h"
#include <cstdint>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
  constexpr int32_t MAX_BLOCK_NUM = 39936;
  constexpr int32_t BASE_BLOCK_SIZE = 1024;
  constexpr int32_t SCHEDULE_MODE = 1;
  constexpr int32_t ATTR_IOU_THR_INDEX = 0;
  constexpr int32_t INDEX_ZERO = 0;
  constexpr int32_t INDEX_ONE = 1;
  constexpr int32_t INDEX_TWO = 2;
  constexpr int32_t INDEX_THREE = 3;
  constexpr int32_t INDEX_FOUR = 4;
  constexpr int32_t INDEX_FIVE = 5;
  constexpr int32_t DIM_NUM_ONE = 1;
  constexpr int32_t DIM_NUM_TWO = 2;
  constexpr int32_t ELEMENT_NUM = 4;
  constexpr int32_t WORKSPACE_ALIGNED_BYTES = 32;
  constexpr uint32_t SYS_WORKSPACE_SIZE = 16777216;
  constexpr uint32_t WORKSPACE_PER_BLOCK = BASE_BLOCK_SIZE * BASE_BLOCK_SIZE / 8; // 128 kb
  constexpr uint32_t SORTED_NMS_TILINGKEY = 10000;
  constexpr uint64_t TILING_KEY_FOR_REGBASE = 10000UL;
} // namespaces

namespace optiling {

  ge::graphStatus SortedNMSRegbaseTiling::CheckShape() {
    OP_LOGD(tilingContext_, "Entering SortedNMSRegbaseTiling::CheckShape");
    auto input_shape = tilingContext_->GetInputShape(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, input_shape);
    const gert::Shape& shape_storage_boxes = Ops::Cv::OpTiling::EnsureNotScalar(input_shape->GetStorageShape());
    OP_CHECK_IF(
      shape_storage_boxes.GetDimNum() != DIM_NUM_TWO,
      OP_LOGE(tilingContext_, "Input boxes shape only supports 2-D, got dim num:%lu.", 
              shape_storage_boxes.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_CHECK_IF(
      shape_storage_boxes.GetDim(INDEX_ONE) != ELEMENT_NUM,
      OP_LOGE(tilingContext_, "Input boxes second dim must be 4, got :%lu.", 
              shape_storage_boxes.GetDim(INDEX_ONE)),
      return ge::GRAPH_FAILED);
    boxesNum_ = shape_storage_boxes.GetDim(INDEX_ZERO);
    OP_CHECK_IF(
      boxesNum_ < 0 || boxesNum_ >= MAX_BLOCK_NUM,
      OP_LOGE(
          tilingContext_, "Input boxes num must be greater than 0 and less than 39936, got :%lu.",
          boxesNum_),
      return ge::GRAPH_FAILED);

    auto input_one_shape = tilingContext_->GetInputShape(INDEX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, input_one_shape);
    const gert::Shape& shape_storage_scores = Ops::Cv::OpTiling::EnsureNotScalar(input_one_shape->GetStorageShape());
    OP_CHECK_IF(
      shape_storage_scores.GetDimNum() != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input scores shape only supports 1-D, got dim num:%lu.", 
              shape_storage_scores.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_CHECK_IF(
      shape_storage_scores.GetDim(INDEX_ZERO) != boxesNum_,
      OP_LOGE(tilingContext_, "Input scores first dim must be equal to boxes, got :%lu.", 
              shape_storage_scores.GetDim(INDEX_ZERO)),
      return ge::GRAPH_FAILED);

    auto input_two_shape = tilingContext_->GetInputShape(INDEX_TWO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, input_two_shape);
    const gert::Shape& shape_storage_input_indices = Ops::Cv::OpTiling::EnsureNotScalar(input_two_shape->GetStorageShape());
    OP_CHECK_IF(
      shape_storage_input_indices.GetDimNum() != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input input_indices shape only supports 1-D, got dim num:%lu.", 
              shape_storage_input_indices.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_CHECK_IF(
      shape_storage_input_indices.GetDim(INDEX_ZERO) != boxesNum_,
      OP_LOGE(tilingContext_, "Input scores first dim must be equal to boxes, got :%lu.", 
              shape_storage_input_indices.GetDim(INDEX_ZERO)),
      return ge::GRAPH_FAILED);

    auto input_three_shape = tilingContext_->GetInputShape(INDEX_THREE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, input_three_shape);
    const gert::Shape& shape_storage_input_size = Ops::Cv::OpTiling::EnsureNotScalar(input_three_shape->GetStorageShape());
    OP_CHECK_IF(
      shape_storage_input_size.GetDimNum() != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input max_output_size shape only supports 1-D, got dim num:%lu.", 
              shape_storage_input_size.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_CHECK_IF(
      shape_storage_input_size.GetDim(INDEX_ZERO) != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input max_output_size first dim must be equal to  one , got :%lu.", 
              shape_storage_input_size.GetDim(INDEX_ZERO)),
      return ge::GRAPH_FAILED);

    auto input_four_shape = tilingContext_->GetInputShape(INDEX_FOUR);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, input_four_shape);
    const gert::Shape& shape_storage_input_iou_threshold = Ops::Cv::OpTiling::EnsureNotScalar(input_four_shape->GetStorageShape());
    OP_CHECK_IF(
      shape_storage_input_iou_threshold.GetDimNum() != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input iou_threshold shape only supports 1-D, got dim num:%lu.", 
              shape_storage_input_iou_threshold.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_CHECK_IF(
      shape_storage_input_iou_threshold.GetDim(INDEX_ZERO) != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input iou_threshold first dim must be equal to  one , got :%lu.", 
              shape_storage_input_iou_threshold.GetDim(INDEX_ZERO)),
      return ge::GRAPH_FAILED);

    auto input_five_shape = tilingContext_->GetInputShape(INDEX_FIVE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, input_five_shape);
    const gert::Shape& shape_storage_input_score_threshold = Ops::Cv::OpTiling::EnsureNotScalar(input_five_shape->GetStorageShape());
    OP_CHECK_IF(
      shape_storage_input_score_threshold.GetDimNum() != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input score_threshold shape only supports 1-D, got dim num:%lu.", 
              shape_storage_input_score_threshold.GetDimNum()),
      return ge::GRAPH_FAILED);
    OP_CHECK_IF(
      shape_storage_input_score_threshold.GetDim(INDEX_ZERO) != DIM_NUM_ONE,
      OP_LOGE(tilingContext_, "Input score_threshold first dim must be equal to  one , got :%lu.", 
              shape_storage_input_score_threshold.GetDim(INDEX_ZERO)),
      return ge::GRAPH_FAILED);

    auto out_shape = tilingContext_->GetOutputShape(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, out_shape);
    const gert::Shape& out_storage_shape = Ops::Cv::OpTiling::EnsureNotScalar(out_shape->GetStorageShape());
    // OP_CHECK_IF(
    //   out_storage_shape.GetDimNum() != INDEX_ONE,
    //   OP_LOGE(tilingContext_, " selected_indices shape only supports 1-D, got dim num:%lu.", 
    //           out_storage_shape.GetDimNum()),
    //   return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus SortedNMSRegbaseTiling::CheckDtype() {
    OP_LOGD(tilingContext_, "Entering SortedNMSRegbaseTiling::CheckDtype");
    auto inputDesc = tilingContext_->GetInputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto inputDtype = inputDesc->GetDataType();
    inputDtype_ = inputDtype;
    OP_CHECK_IF(
        inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_FLOAT,
        OP_LOGE(
            tilingContext_, "Input boxes dtype not supported, only support [DT_FLOAT, DT_FLOAT16], got %s",
            ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto inputOneDesc = tilingContext_->GetInputDesc(INDEX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputOneDesc);
    auto inputOneDtype = inputOneDesc->GetDataType();
    OP_CHECK_IF(
        inputOneDtype != ge::DT_FLOAT16 && inputOneDtype != ge::DT_FLOAT,
        OP_LOGE(
            tilingContext_, "Input sorted_scores dtype not supported, only support [DT_FLOAT, DT_FLOAT16], got %s",
            ge::TypeUtils::DataTypeToSerialString(inputOneDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto inputTwoDesc = tilingContext_->GetInputDesc(INDEX_TWO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputTwoDesc);
    auto inputTwoDtype = inputTwoDesc->GetDataType();
    OP_CHECK_IF(
        inputTwoDtype != ge::DT_INT32,
        OP_LOGE(
            tilingContext_, "Input_indices dtype not supported, only support DT_INT32, got %s",
            ge::TypeUtils::DataTypeToSerialString(inputTwoDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto inputThreeDesc = tilingContext_->GetInputDesc(INDEX_THREE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputThreeDesc);
    auto inputThreeDtype = inputThreeDesc->GetDataType();
    OP_CHECK_IF(
        inputThreeDtype != ge::DT_INT32,
        OP_LOGE(
            tilingContext_, "max_output_size dtype not supported, only support DT_INT32, got %s",
            ge::TypeUtils::DataTypeToSerialString(inputThreeDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto inputFourDesc = tilingContext_->GetInputDesc(INDEX_FOUR);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputFourDesc);
    auto inputFourDtype = inputFourDesc->GetDataType();
    OP_CHECK_IF(
        inputFourDtype != ge::DT_FLOAT16 && inputFourDtype != ge::DT_FLOAT,
        OP_LOGE(
            tilingContext_, "iou_threshold dtype not supported, only support [DT_FLOAT, DT_FLOAT16], got %s",
            ge::TypeUtils::DataTypeToSerialString(inputFourDtype).c_str()),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        inputFourDtype != inputDtype,
        OP_LOGE(
            tilingContext_, "iou_threshold dtype should be equal to boxes dtype, got %s",
            ge::TypeUtils::DataTypeToSerialString(inputFourDtype).c_str()),
        return ge::GRAPH_FAILED);

    auto inputFiveDesc = tilingContext_->GetInputDesc(INDEX_FIVE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputFiveDesc);
    auto inputFiveDtype = inputFiveDesc->GetDataType();
    OP_CHECK_IF(
        inputFiveDtype != ge::DT_FLOAT16 && inputFiveDtype != ge::DT_FLOAT,
        OP_LOGE(
            tilingContext_, "score_threshold dtype not supported, only support [DT_FLOAT, DT_FLOAT16], got %s",
            ge::TypeUtils::DataTypeToSerialString(inputFiveDtype).c_str()),
        return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(
        inputFiveDtype != inputOneDtype,
        OP_LOGE(
            tilingContext_, "score_threshold dtype should be equal to sorted_scores, got %s",
            ge::TypeUtils::DataTypeToSerialString(inputFiveDtype).c_str()),
        return ge::GRAPH_FAILED);
      
    auto selected_indices = tilingContext_->GetOutputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, selected_indices);
    auto selected_indices_dtype = selected_indices->GetDataType();
    // OP_CHECK_IF(
    //     selected_indices_dtype != ge::DT_INT32,
    //     OP_LOGE(
    //         tilingContext_, "Output selected_indices dtype not supported, only support DT_INT32, got %s",
    //         ge::TypeUtils::DataTypeToSerialString(selected_indices_dtype).c_str()),
    //     return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus SortedNMSRegbaseTiling::SetTilingData() {
    OP_LOGD(tilingContext_, "Entering SortedNMSRegbaseTiling::SetTilingData");
    // get platform info
    auto compileInfo = reinterpret_cast<const SortedNMSCompileInfo*>(tilingContext_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);
    tilingData_ = tilingContext_->GetTilingData<SortedNMSTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, tilingData_);
    vectorCoreNum_ = compileInfo->coreNum;

    // get iou_threshold
    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);
    offset_ = *(attrs->GetAttrPointer<int>(ATTR_IOU_THR_INDEX));
    // calc tiling data
    groupSize_ = BASE_BLOCK_SIZE;
    groupNum_ = (boxesNum_ + groupSize_ - 1) / groupSize_;
    blockNum_ = groupNum_ * (groupNum_ + 1) / 2;
    usedCoreNum_ = blockNum_ > vectorCoreNum_ ? vectorCoreNum_ : blockNum_;

    headCoreNum_ = blockNum_ % usedCoreNum_;
    headCoreNum_ = headCoreNum_ == 0 ? usedCoreNum_ : headCoreNum_;
    blockPerHead_ = (blockNum_ + usedCoreNum_ - 1) / usedCoreNum_;

    OP_LOGD(tilingContext_, "set tiling data");
    // set tiling data
    tilingData_->boxesNum = boxesNum_;
    tilingData_->offset = offset_;
    tilingData_->usedCoreNum = usedCoreNum_;
    tilingData_->groupSize = groupSize_;
    tilingData_->groupNum = groupNum_;
    tilingData_->blockNum = blockNum_;
    tilingData_->headCoreNum = headCoreNum_;
    tilingData_->blockPerHead = blockPerHead_;
    tilingData_->vectorCoreNum = vectorCoreNum_;
    tilingData_->selectedMaskGmBytes = (boxesNum_ + WORKSPACE_ALIGNED_BYTES - 1) / WORKSPACE_ALIGNED_BYTES * WORKSPACE_ALIGNED_BYTES;
    tilingData_->iouMaskGmBytes = blockNum_ * WORKSPACE_PER_BLOCK;
    int32_t boxesElementBytes = inputDtype_ == ge::DT_FLOAT16 ? sizeof(uint16_t) : sizeof(float);
    tilingData_->sortedBoxesGmBytes = boxesNum_ * ELEMENT_NUM * boxesElementBytes;

    OP_LOGD(tilingContext_, "set workspace size");
    // set workspace size
    size_t* workspace_size = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, workspace_size);
    workspace_size[0] = SYS_WORKSPACE_SIZE;
    // todo: 需要确认workspace空间，单位为字节数
    workspace_size[0] += (tilingData_->iouMaskGmBytes + tilingData_->selectedMaskGmBytes + tilingData_->sortedBoxesGmBytes);

    OP_LOGD(tilingContext_, "get tiling key");
    OP_LOGD(tilingContext_, "tiling key is:%lu", TILING_KEY_FOR_REGBASE);
    // uint64_t tiling_key = 3UL;
    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);
    size_t tilingDataSize = sizeof(SortedNMSTilingData);
    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), reinterpret_cast<void*>(tilingData_), tilingDataSize);
    OP_CHECK_IF(ret != EOK, OP_LOGE(tilingContext_, "Save tiling data to buffer failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(tilingDataSize);
    tilingContext_->SetTilingKey(TILING_KEY_FOR_REGBASE);
    tilingContext_->SetBlockDim(usedCoreNum_);
    tilingContext_->SetScheduleMode(SCHEDULE_MODE);
    OP_LOGD(tilingContext_, "SetTilingData succ");
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus SortedNMSRegbaseTiling::RunTiling() {
    OP_LOGD(tilingContext_, "Entering SortedNMSRegbaseTiling::RunTiling");
    OP_CHECK_IF(
      CheckShape() == ge::GRAPH_FAILED,
      OP_LOGE(tilingContext_, "CheckShape failed."),
      return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_, "CheckShape Succ");

    OP_CHECK_IF(
      CheckDtype() == ge::GRAPH_FAILED,
      OP_LOGE(tilingContext_, "CheckDtype failed."),
      return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_, "CheckShape Succ");

    return SetTilingData();
  }

  static ge::graphStatus TilingPrepare4SortedNMS(gert::TilingParseContext* context) {
      OP_LOGD(context->GetNodeName(), "TilingPrepareForSortedNMS running");
      auto compile_info = context->GetCompiledInfo<SortedNMSCompileInfo>();
      OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
      auto platform_info = context->GetPlatformInfo();
      OP_CHECK_NULL_WITH_CONTEXT(context, platform_info);
      auto ascendc_platform = platform_ascendc::PlatformAscendC(platform_info);
      compile_info->coreNum = ascendc_platform.GetCoreNumAiv();
      uint64_t ubSize;
      ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
      compile_info->ubSize = static_cast<int64_t>(ubSize);
      compile_info->max_boxes_num = MAX_BLOCK_NUM;
      OP_CHECK_IF(
              (compile_info->coreNum <= 0 || compile_info->ubSize <= 0),
              OP_LOGE(context, "SortedNMS GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%lu.", 
                      compile_info->coreNum, ubSize),
              return ge::GRAPH_FAILED);
      return ge::GRAPH_SUCCESS;
  }

  static ge::graphStatus Tiling4SortedNMS(gert::TilingContext* context) {
      OP_LOGD("SortedNMSTiling", "Entering Tiling4SortedNMS");
      OP_CHECK_IF(context == nullptr,
          OP_LOGE("SortedNMSTiling", "tiling context is nullptr"),
          return ge::GRAPH_FAILED);
      auto compile_info = reinterpret_cast<const SortedNMSCompileInfo*>(context->GetCompileInfo());
      OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
      OP_LOGD(context, "Entering Tiling4SortedNMSRegbase");
      SortedNMSRegbaseTiling opTiling(context);
      return opTiling.RunTiling();
  }

  IMPL_OP_OPTILING(SortedNMS)
      .Tiling(Tiling4SortedNMS)
      .TilingParse<SortedNMSCompileInfo>(TilingPrepare4SortedNMS);
} // namespace optiling

