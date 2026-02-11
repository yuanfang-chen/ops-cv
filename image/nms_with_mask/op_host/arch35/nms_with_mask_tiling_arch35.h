/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
 * \file nms_with_mask_tiling_arch35.h
 * \brief nms_with_mask_tiling_arch35 info
 */

#ifndef NMS_WITH_MASK_REGBASE_TILING_ARCH35_H_
#define NMS_WITH_MASK_REGBASE_TILING_ARCH35_H_

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/nms_with_mask_tiling_data.h"


namespace optiling {
class NMSWithMaskRegbaseTiling
{
public:
    explicit NMSWithMaskRegbaseTiling(gert::TilingContext* context) : tilingContext_(context){};
    ge::graphStatus RunTiling();

protected:
    ge::graphStatus CheckDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus CheckInputShape();
    ge::graphStatus CheckOutputShape();
    ge::graphStatus SetTilingData();

private:
    // NMSWithMaskRegbaseTilingData tilingData_;
    NMSWithMaskTilingData *tilingData_;
    gert::TilingContext* tilingContext_;
    ge::DataType inputDtype_;
    int32_t boxesNum_ = 0;
    int32_t groupSize_ = 0;
    int32_t groupNum_ = 0;
    int32_t blockNum_ = 0;
    int32_t usedCoreNum_ = 0;
    int32_t headCoreNum_ = 0;
    int32_t blockPerHead_ = 0;
    float iouThreshold_ = 0.0f;
    float magicNum_ = 0.0f;
};

struct NMSWithMaskCompileInfo {
    int32_t max_boxes_num;
    int64_t coreNum;
    int64_t ubSize;
    // bool isAscendC = false;
};

} // namespace optiling

#endif //  NMS_WITH_MASK_REGBASE_TILING_ARCH35_H_