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
 * \file roi_pooling_with_argmax_tiling_simt.cpp
 * \brief Ascend950(arch35) SIMT tiling impl
 */

#include <algorithm>
#include "tiling_base/tiling_templates_registry.h"
#include "roi_pooling_with_argmax_tiling_base.h"
#include "../../op_kernel/arch35/roi_pooling_with_argmax_tiling_key.h"
#include "util/math_util.h"
#include "log/log.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

ge::graphStatus RoiPoolingWithArgmaxSimtTiling::DoOpTiling() {
  tiling.set_fmBatch(inputData.n);
  tiling.set_channels(inputData.c);
  tiling.set_fmHeight(inputData.h);
  tiling.set_fmWidth(inputData.w);
  tiling.set_roiNumber(inputData.roiNumber);
  tiling.set_poolH(inputData.attrPoolH);
  tiling.set_poolW(inputData.attrPoolW);
  tiling.set_spatialH(inputData.attrSpatialH);
  tiling.set_spatialW(inputData.attrSpatialW);
  tiling.set_poolChannel(inputData.attrPoolChannel);
  outputDataCount = tiling.get_roiNumber() * tiling.get_channels() * tiling.get_poolH() * tiling.get_poolW();
  int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
  int64_t blockNum = std::min(ops::CeilDiv(outputDataCount, threads), MAX_BLOCK_NUM);
  context_->SetBlockDim(blockNum);
  tiling.set_threadNums(threads);
  tiling.set_blockNums(blockNum);
  const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_SCH_MODE_SIMT_INT32);
  context_->SetTilingKey(tilingKey);
  PrintTilingData();
  return ge::GRAPH_SUCCESS;
}

uint64_t RoiPoolingWithArgmaxSimtTiling::GetTilingKey() const {
  return GET_TPL_TILING_KEY(TPL_SCH_MODE_SIMT_INT32);
}

ge::graphStatus RoiPoolingWithArgmaxSimtTiling::PostTiling() {
  OP_CHECK_IF(context_->GetRawTilingData()->GetCapacity() < tiling.GetDataSize(),
              OP_LOGE(context_, "tiling data's[%zu] is larger than capacity[%zu].", tiling.GetDataSize(),
                      context_->GetRawTilingData()->GetCapacity()),
              return ge::GRAPH_FAILED);
  tiling.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
  context_->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
  return ge::GRAPH_SUCCESS;
}

void RoiPoolingWithArgmaxSimtTiling::PrintTilingData() const {
  OP_LOGD("RoiPoolingWithArgmaxSimtTiling", "[RoiPoolingWithArgmaxSimtTiling] PrintTilingData start running");
  auto nodeName = context_->GetNodeName();
  OP_LOGD(nodeName, "tiling.threadNums: " + std::to_string(tiling.get_threadNums()));
  OP_LOGD(nodeName, "tiling.blockNums: " + std::to_string(tiling.get_blockNums()));
  OP_LOGD(nodeName, "tiling.fmBatch: " + std::to_string(tiling.get_fmBatch()));
  OP_LOGD(nodeName, "tiling.fmHeight: " + std::to_string(tiling.get_fmHeight()));
  OP_LOGD(nodeName, "tiling.fmWidth: " + std::to_string(tiling.get_fmWidth()));
  OP_LOGD(nodeName, "tiling.roiNumber: " + std::to_string(tiling.get_roiNumber()));
  OP_LOGD(nodeName, "tiling.poolH: " + std::to_string(tiling.get_poolH()));
  OP_LOGD(nodeName, "tiling.poolW: " + std::to_string(tiling.get_poolW()));
  OP_LOGD(nodeName, "tiling.spatialH: " + std::to_string(tiling.get_spatialH()));
  OP_LOGD(nodeName, "tiling.spatialW: " + std::to_string(tiling.get_spatialW()));
  OP_LOGD(nodeName, "tiling.poolChannel: " + std::to_string(tiling.get_poolChannel()));
  OP_LOGI(nodeName, "RoiPoolingWithArgmaxSimtTiling end printing tiling");
}

REGISTER_TILING_TEMPLATE("RoiPoolingWithArgmax", RoiPoolingWithArgmaxSimtTiling, 10);
}  // namespace optiling
