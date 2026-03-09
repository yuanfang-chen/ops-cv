/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_UPSAMPLE_BILINEAR2D_TILING_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_UPSAMPLE_BILINEAR2D_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

struct UpsampleBilinear2dCompileInfo {
    uint32_t coreNum;
};

BEGIN_TILING_DATA_DEF(UpsampleBilinear2dTilingData)

TILING_DATA_FIELD_DEF(bool, align_corners);
TILING_DATA_FIELD_DEF(int64_t, slide_size_w);
TILING_DATA_FIELD_DEF(int64_t, slide_size_h);
TILING_DATA_FIELD_DEF(float, scale_w);
TILING_DATA_FIELD_DEF(float, scale_h);
TILING_DATA_FIELD_DEF_ARR(int64_t, 4, input_shapes);
TILING_DATA_FIELD_DEF_ARR(int64_t, 4, output_shapes);

TILING_DATA_FIELD_DEF(uint32_t, need_core_num);

TILING_DATA_FIELD_DEF(uint64_t, cast_matrix_size);
TILING_DATA_FIELD_DEF(uint32_t, radio_matrix_size);
TILING_DATA_FIELD_DEF(uint32_t, radio_matrix_size_w);
TILING_DATA_FIELD_DEF(uint32_t, radio_matrix_size_h);
TILING_DATA_FIELD_DEF(uint64_t, intermediate_matrix_size);

TILING_DATA_FIELD_DEF(int64_t, dataType);
TILING_DATA_FIELD_DEF(int64_t, eachCoreTaskNum);
TILING_DATA_FIELD_DEF(int64_t, taskRemainderNum);
TILING_DATA_FIELD_DEF(int64_t, taskNumW);
TILING_DATA_FIELD_DEF(int64_t, taskNumH);
TILING_DATA_FIELD_DEF(int64_t, aveBatch);
TILING_DATA_FIELD_DEF(int64_t, groupCoreNum);
TILING_DATA_FIELD_DEF(int64_t, tailAvergingBatch);


TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling_w);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling_h);

END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(UpsampleBilinear2d, UpsampleBilinear2dTilingData)
} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_UPSAMPLE_BLINEAR_2D_TILING_H