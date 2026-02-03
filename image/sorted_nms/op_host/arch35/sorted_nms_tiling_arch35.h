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
 * \file sorted_nms_tiling_arch35.h
 * \brief sorted_nms_tiling_arch35 info
 */

#ifndef SORTED_NMS_TILING_ARCH35_H_
#define SORTED_NMS_TILING_ARCH35_H_

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"

namespace optiling {

    BEGIN_TILING_DATA_DEF(SortedNMSRegbaseTilingData)

    TILING_DATA_FIELD_DEF(int64_t, boxesNum);
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(int64_t, groupSize);
    TILING_DATA_FIELD_DEF(int64_t, groupNum);
    TILING_DATA_FIELD_DEF(int64_t, blockNum);
    TILING_DATA_FIELD_DEF(int64_t, headCoreNum);
    TILING_DATA_FIELD_DEF(int64_t, blockPerHead);
    TILING_DATA_FIELD_DEF(int32_t, vectorCoreNum);
    TILING_DATA_FIELD_DEF(int32_t, offset);

    END_TILING_DATA_DEF;

    REGISTER_TILING_DATA_CLASS(SortedNMS, SortedNMSRegbaseTilingData)

    class SortedNMSRegbaseTiling
    {
    public:
        explicit SortedNMSRegbaseTiling(gert::TilingContext* context) : tilingContext_(context) {};
        ge::graphStatus RunTiling();

    protected:
        ge::graphStatus CheckDtype();
        ge::graphStatus CheckShape();
        ge::graphStatus SetTilingData();

    private:
        SortedNMSRegbaseTilingData tilingData_;
        gert::TilingContext* tilingContext_;
        ge::DataType inputDtype_;
        int32_t boxesNum_ = 0;
        int32_t groupSize_ = 0;
        int32_t groupNum_ = 0;
        int32_t blockNum_ = 0;
        int32_t usedCoreNum_ = 0;
        int32_t headCoreNum_ = 0;
        int32_t blockPerHead_ = 0;
        int32_t vectorCoreNum_ = 0;
        int32_t offset_ = 0;
    };

    struct SortedNMSCompileInfo {
        int32_t max_boxes_num;
        int64_t coreNum;
        int64_t ubSize;
    };
} // namespace optiling

#endif  //  NMS_WITH_MASK_REGBASE_TILING_ARCH35_H_