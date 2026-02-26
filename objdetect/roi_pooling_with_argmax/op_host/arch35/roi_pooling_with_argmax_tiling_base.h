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
 * \file roi_pooling_with_argmax_tiling_base.h
 * \brief Ascend950(arch35) tiling data and entry (resize-style free function)
 */

#ifndef CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_ROI_POOLING_WITH_ARGMAX_ASCENDC_H_
#define CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_ROI_POOLING_WITH_ARGMAX_ASCENDC_H_

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "register/op_impl_registry.h"

namespace optiling {

/* TilingData 仅在此处定义，与 kernel 侧生成头布局一致 */
BEGIN_TILING_DATA_DEF(RoiPoolingWithArgmaxTilingData)
TILING_DATA_FIELD_DEF(uint64_t, threadNums);
TILING_DATA_FIELD_DEF(uint64_t, blockNums);
TILING_DATA_FIELD_DEF(uint64_t, fmBatch);
TILING_DATA_FIELD_DEF(uint64_t, channels);
TILING_DATA_FIELD_DEF(uint64_t, fmHeight);
TILING_DATA_FIELD_DEF(uint64_t, fmWidth);
TILING_DATA_FIELD_DEF(uint64_t, roiNumber);
TILING_DATA_FIELD_DEF(int64_t, poolH);
TILING_DATA_FIELD_DEF(int64_t, poolW);
TILING_DATA_FIELD_DEF(float, spatialH);
TILING_DATA_FIELD_DEF(float, spatialW);
TILING_DATA_FIELD_DEF(int64_t, poolChannel);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoiPoolingWithArgmax, RoiPoolingWithArgmaxTilingData);

struct RoiPoolingWithArgmaxCompileInfo {
  int32_t core_num = 0;
  uint64_t ub_max_size = 0;
};

ge::graphStatus Tiling4RoiPoolingWithArgmaxForAscendC(gert::TilingContext* context,
                                                      const RoiPoolingWithArgmaxCompileInfo* compileInfo);

}  // namespace optiling

#endif  // CANN_OPS_BUILT_IN_OP_TILING_RUNTIME_ROI_POOLING_WITH_ARGMAX_ASCENDC_H_
