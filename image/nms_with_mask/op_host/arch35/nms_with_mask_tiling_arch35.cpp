/* *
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

/* !
 * \file nms_with_mask_tiling_arch35.cpp
 * \brief nms_with_mask_tiling_arch35 impl info
 */

#include "nms_with_mask_tiling_arch35.h"
#include "tiling_base/tiling_templates_registry.h"
#include "tiling_base/tiling_util.h"
#include <cstdint>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr int32_t BASE_BLOCK_SIZE_FOR_MULTICORE = 256;
constexpr int32_t BASE_BLOCK_SIZE_FOR_SINGLECORE = 64;
constexpr int32_t BIT_PER_BYTE = 8;
constexpr int32_t MULTI_CORE_MODE_BOXES_BOUND = 2048;
constexpr int32_t MAX_BLOCK_NUM = 39936;
constexpr int32_t SCHEDULE_MODE = 1;
constexpr int32_t ATTR_IOU_THR_INDEX = 0;
constexpr int32_t INDEX_ZERO = 0;
constexpr int32_t INDEX_ONE = 1;
constexpr int32_t INDEX_TWO = 2;
constexpr int32_t DIM_NUM_TWO = 2;
constexpr int32_t DIM_NUM_ONE = 1;
constexpr int32_t ELEMENT_NUM = 5;
constexpr uint32_t NMS_WITH_MASK_TILINGKEY = 10000;
constexpr uint64_t TILING_KEY_FOR_MULTICORE = 10000UL;
constexpr uint64_t TILING_KEY_FOR_SINGLECORE = 10001UL;
} // namespace

namespace optiling {
ge::graphStatus NMSWithMaskRegbaseTiling::CheckInputShape()
{
    auto input_shape = tilingContext_->GetInputShape(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, input_shape);
    const gert::Shape& shape_storage_scores = Ops::Cv::OpTiling::EnsureNotScalar(input_shape->GetStorageShape());
    // check input boxesScores
    OP_CHECK_IF(shape_storage_scores.GetDimNum() != DIM_NUM_TWO,
        OP_LOGE(tilingContext_, "Input box_scores' shape only supports 2-D, got dim num:%lu.",
                shape_storage_scores.GetDimNum()), return ge::GRAPH_FAILED);
    boxesNum_ = shape_storage_scores.GetDim(INDEX_ZERO);
    OP_CHECK_IF(boxesNum_ < 0 || boxesNum_ >= MAX_BLOCK_NUM,
        OP_LOGE(tilingContext_, "Input boxes num must be greater than 0 and less than 39936, got :%lu.",
                boxesNum_), return ge::GRAPH_FAILED);
    OP_CHECK_IF(shape_storage_scores.GetDim(INDEX_ONE) != ELEMENT_NUM,
        OP_LOGE(tilingContext_, "Input box_scores' second dim must be 5, got :%lu.",
                shape_storage_scores.GetDim(INDEX_ONE)), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NMSWithMaskRegbaseTiling::CheckOutputShape()
{
    // check output selectedBoxes
    auto selected_boxes_output = tilingContext_->GetOutputShape(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, selected_boxes_output);
    const gert::Shape& selected_boxes_shape = Ops::Cv::OpTiling::EnsureNotScalar(selected_boxes_output->GetStorageShape());
    OP_CHECK_IF(selected_boxes_shape.GetDimNum() != DIM_NUM_TWO,
        OP_LOGE(tilingContext_, "Output selected_boxes' shape only supports 1-D, got dim num:%lu.",
                selected_boxes_shape.GetDimNum()), return ge::GRAPH_FAILED);
    OP_CHECK_IF(selected_boxes_shape.GetDim(INDEX_ZERO) != boxesNum_,
        OP_LOGE(tilingContext_, "Output selected_boxes' first dim must be  equal to  box_scores' first dim, got :%lu.",
                selected_boxes_shape.GetDim(INDEX_ZERO)), return ge::GRAPH_FAILED);
    OP_CHECK_IF(selected_boxes_shape.GetDim(INDEX_ONE) != ELEMENT_NUM,
        OP_LOGE(tilingContext_, "Input box_scores' second dim must be 5, got :%lu.",
                selected_boxes_shape.GetDim(INDEX_ONE)), return ge::GRAPH_FAILED);
    // check output selectedIndices
    auto selected_idx_output = tilingContext_->GetOutputShape(INDEX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, selected_idx_output);
    const gert::Shape& selected_idx_shape = Ops::Cv::OpTiling::EnsureNotScalar(selected_idx_output->GetStorageShape());
    OP_CHECK_IF(selected_idx_shape.GetDimNum() != DIM_NUM_ONE,
        OP_LOGE(tilingContext_, "Output selected_idx' shape only supports 1-D, got dim num:%lu.",
                selected_idx_shape.GetDimNum()), return ge::GRAPH_FAILED);
    OP_CHECK_IF(selected_idx_shape.GetDim(INDEX_ZERO) != boxesNum_,
        OP_LOGE(tilingContext_, "Output selected_idx' first dim must be  equal to  box_scores' first dim, got :%lu.",
                selected_idx_shape.GetDim(INDEX_ZERO)), return ge::GRAPH_FAILED);
    // check output selectedMask
    auto selected_mask_output = tilingContext_->GetOutputShape(INDEX_TWO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, selected_mask_output);
    const gert::Shape& selected_mask_shape = Ops::Cv::OpTiling::EnsureNotScalar(selected_mask_output->GetStorageShape());
    OP_CHECK_IF(selected_mask_shape.GetDimNum() != DIM_NUM_ONE,
        OP_LOGE(tilingContext_, "Output selected_mask' shape only supports 1-D, got dim num:%lu.",
                selected_mask_shape.GetDimNum()), return ge::GRAPH_FAILED);
    OP_CHECK_IF(selected_mask_shape.GetDim(INDEX_ZERO) != boxesNum_,
        OP_LOGE(tilingContext_, "Output selected_mask' first dim must be  equal to box_scores' first dim, got :%lu.",
                selected_mask_shape.GetDim(INDEX_ZERO)), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}


ge::graphStatus NMSWithMaskRegbaseTiling::CheckShape()
{
    OP_LOGD(tilingContext_, "Entering NMSWithMaskRegbaseTiling::CheckShape");
    // check input shape
    OP_LOGD(tilingContext_, "Entering NMSWithMaskRegbaseTiling::CheckInputShape");
    OP_CHECK_IF(CheckInputShape() == ge::GRAPH_FAILED, OP_LOGE(tilingContext_, "CheckInputShape failed."), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_, "CheckInputShape Success");

    // check output shape
    OP_LOGD(tilingContext_, "Entering NMSWithMaskRegbaseTiling::CheckOutputShape");
    OP_CHECK_IF(CheckOutputShape() == ge::GRAPH_FAILED, OP_LOGE(tilingContext_, "CheckOutputShape failed."), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_, "CheckOutputShape Success");
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NMSWithMaskRegbaseTiling::CheckDtype()
{
    OP_LOGD(tilingContext_, "Entering NMSWithMaskRegbaseTiling::CheckDtype");
    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    this->inputDtype_ = inputDesc->GetDataType();
    OP_CHECK_IF(this->inputDtype_ != ge::DT_BF16 && this->inputDtype_ != ge::DT_FLOAT16 && this->inputDtype_ != ge::DT_FLOAT,
        OP_LOGE(tilingContext_, "Input box_scores dtype not supported, only support [DT_FLOAT, DT_FLOAT16, DT_BF16], got %s",
                ge::TypeUtils::DataTypeToSerialString(this->inputDtype_).c_str()), return ge::GRAPH_FAILED);
    auto selected_boxes_desc = tilingContext_->GetOutputDesc(INDEX_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, selected_boxes_desc);
    auto selected_boxes_dtype = selected_boxes_desc->GetDataType();
    OP_CHECK_IF(selected_boxes_dtype != this->inputDtype_,
        OP_LOGE(tilingContext_, "Input box_scores' dtype[%s] and output selected_boxes' dtype[%s] should be the same.",
                ge::TypeUtils::DataTypeToSerialString(this->inputDtype_).c_str(),
                ge::TypeUtils::DataTypeToSerialString(selected_boxes_dtype).c_str()), return ge::GRAPH_FAILED);
    auto selected_idx_desc = tilingContext_->GetOutputDesc(INDEX_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, selected_idx_desc);
    auto selected_idx_dtype = selected_idx_desc->GetDataType();
    OP_CHECK_IF(selected_idx_dtype != ge::DT_INT32,
        OP_LOGE(tilingContext_, "Output selected_idx dtype not supported, only support DT_INT32, got %s",
                ge::TypeUtils::DataTypeToSerialString(selected_idx_dtype).c_str()), return ge::GRAPH_FAILED);
    auto selected_mask_desc = tilingContext_->GetOutputDesc(INDEX_TWO);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, selected_mask_desc);
    auto selected_mask_dtype = selected_mask_desc->GetDataType();
    OP_CHECK_IF(selected_mask_dtype != ge::DT_UINT8,
        OP_LOGE( tilingContext_, "Output selected_mask dtype not supported, only support [DT_UINT8], got %s",
                ge::TypeUtils::DataTypeToSerialString(selected_mask_dtype).c_str()), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NMSWithMaskRegbaseTiling::SetTilingData()
{
    OP_LOGD(tilingContext_, "Entering NMSWithMaskRegbaseTiling::SetTilingData");
    // get platform info
    auto compileInfo = reinterpret_cast<const NMSWithMaskCompileInfo*>(tilingContext_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);
    auto vectorCoreNum = compileInfo->coreNum;

    // get iou_threshold
    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);
    iouThreshold_ = *(attrs->GetAttrPointer<float>(ATTR_IOU_THR_INDEX));
    double iouThresholdFp64 = static_cast<double>(iouThreshold_);
    double magicNumFp64 = iouThresholdFp64 / (1.0 + iouThresholdFp64);
    magicNum_ = static_cast<float>(magicNumFp64);
    // calc tiling data
    // uint64_t tilingKey = boxesNum_ <= MULTI_CORE_MODE_BOXES_BOUND ? TILING_KEY_FOR_SINGLECORE : TILING_KEY_FOR_MULTICORE;
    uint64_t tilingKey = TILING_KEY_FOR_SINGLECORE;
    tilingContext_->SetTilingKey(tilingKey);
    if (tilingKey == TILING_KEY_FOR_SINGLECORE) {
        // 单核场景，全载处理，最大支持2048个box，尽可能全部读入UB
        int32_t temp_group_size = BASE_BLOCK_SIZE_FOR_SINGLECORE;
        while (temp_group_size < MULTI_CORE_MODE_BOXES_BOUND && temp_group_size < boxesNum_) {
            temp_group_size *= 2;
        }
        groupSize_ = temp_group_size;
        groupNum_ = (boxesNum_ + groupSize_ - 1) / groupSize_;
        blockNum_ = groupNum_ * (groupNum_ + 1) / 2;
        usedCoreNum_ = 1;
        headCoreNum_ = 1;
        blockPerHead_ = 1;
    } else {
        groupSize_ = BASE_BLOCK_SIZE_FOR_MULTICORE;
        groupNum_ = (boxesNum_ + groupSize_ - 1) / groupSize_;
        blockNum_ = groupNum_ * (groupNum_ + 1) / 2;
        usedCoreNum_ = blockNum_ > vectorCoreNum ? vectorCoreNum : blockNum_;
        headCoreNum_ = blockNum_ % usedCoreNum_;
        headCoreNum_ = headCoreNum_ == 0 ? usedCoreNum_ : headCoreNum_;
        blockPerHead_ = (blockNum_ + usedCoreNum_ - 1) / usedCoreNum_;
    }

    OP_LOGD(tilingContext_, "set tiling data");
    // set tiling data
    tilingData_.set_boxesNum(boxesNum_);
    tilingData_.set_iouThreshold(iouThreshold_);
    tilingData_.set_magicNum(magicNum_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_groupSize(groupSize_);
    tilingData_.set_groupNum(groupNum_);
    tilingData_.set_blockNum(blockNum_);
    tilingData_.set_headCoreNum(headCoreNum_);
    tilingData_.set_blockPerHead(blockPerHead_);

    OP_LOGD(tilingContext_, "set workspace size");
    // set workspace size
    auto ascendc_platform = platform_ascendc::PlatformAscendC(tilingContext_->GetPlatformInfo());
    uint32_t sys_workspace_size = ascendc_platform.GetLibApiWorkSpaceSize();
    size_t* workspace_size = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, workspace_size);
    workspace_size[0] = sys_workspace_size;
    if (tilingKey == TILING_KEY_FOR_MULTICORE) {
        // 多核场景需使用workspace，计算额外空间大小（字节）
        uint32_t workspace_per_block = static_cast<uint32_t>(groupSize_) * static_cast<uint32_t>(groupSize_) / static_cast<uint32_t>(BIT_PER_BYTE);
        workspace_size[0] += blockNum_ * workspace_per_block;
    }
    OP_LOGD(tilingContext_, "get tiling key");
    OP_LOGD(tilingContext_, "current tiling key is:%lu", TILING_KEY_FOR_MULTICORE);

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);
    if (tilingData_.GetDataSize() > rawTilingData->GetCapacity()) {
        OP_LOGE(tilingContext_->GetNodeName(), "Tiling data size larger than capacity!");
        return ge::GRAPH_FAILED;
    }
    tilingData_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData_.GetDataSize());
    tilingContext_->SetBlockDim(usedCoreNum_);
    tilingContext_->SetScheduleMode(SCHEDULE_MODE);
    OP_LOGD(tilingContext_, "SetTilingData succ");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NMSWithMaskRegbaseTiling::RunTiling()
{
    OP_LOGD(tilingContext_, "Entering NMSWithMaskRegbaseTiling::RunTiling");
    OP_CHECK_IF(CheckShape() == ge::GRAPH_FAILED, OP_LOGE(tilingContext_, "CheckShape failed."), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_, "CheckShape Success");

    OP_CHECK_IF(CheckDtype() == ge::GRAPH_FAILED, OP_LOGE(tilingContext_, "CheckDtype failed."), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext_, "CheckDtype Success");

    return SetTilingData();
}

static ge::graphStatus TilingPrepare4NMSWithMask(gert::TilingParseContext* context) {
    OP_LOGD(context->GetNodeName(), "TilingPrepareForNMSWithMask running");
    auto compile_info = context->GetCompiledInfo<NMSWithMaskCompileInfo>();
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
            OP_LOGE(context, "NMSWithMask GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%lu.", 
                    compile_info->coreNum, ubSize),
            return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}


static ge::graphStatus Tiling4NMSWithMask(gert::TilingContext* context) {
    OP_LOGD("NMSWithMaskTiling", "Entering Tiling4NMSWithMask");
    OP_CHECK_IF(context == nullptr,
        OP_LOGE("NMSWithMaskTiling", "tiling context is nullptr"),
        return ge::GRAPH_FAILED);
    auto compile_info = reinterpret_cast<const NMSWithMaskCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);
    OP_LOGD(context, "Entering Tiling4NMSWithMaskRegbase");
    NMSWithMaskRegbaseTiling opTiling(context);
    return opTiling.RunTiling();
}

IMPL_OP_OPTILING(NMSWithMask)
    .Tiling(Tiling4NMSWithMask)
    .TilingParse<NMSWithMaskCompileInfo>(TilingPrepare4NMSWithMask);
} // namespace optiling