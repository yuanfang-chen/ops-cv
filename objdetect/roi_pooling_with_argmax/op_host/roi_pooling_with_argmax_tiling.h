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
 * \file roi_pooling_with_argmax_tiling.h
 * \brief
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_ROI_POOL_WITH_ARGMAX_TILING_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_ROI_POOL_WITH_ARGMAX_TILING_H_
 
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling_base/tiling_base.h"
#include "op_tiling_util.h"
#include "runtime/runtime2_util.h"
#include "register/op_compile_info_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(RoiPoolingWithArgmaxTilingData)
// calcu param
TILING_DATA_FIELD_DEF(uint64_t, boxNumber);
TILING_DATA_FIELD_DEF(uint64_t, fmBatch);
TILING_DATA_FIELD_DEF(uint64_t, channels);
TILING_DATA_FIELD_DEF(uint64_t, fmHeight);
TILING_DATA_FIELD_DEF(uint64_t, fmWidth);
TILING_DATA_FIELD_DEF(uint64_t, formerCoreNum);
TILING_DATA_FIELD_DEF(uint64_t, formerROINum);
TILING_DATA_FIELD_DEF(uint64_t, tailCoreNum);
TILING_DATA_FIELD_DEF(uint64_t, tailROINum);
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint64_t, poolH);
TILING_DATA_FIELD_DEF(uint64_t, poolW);
TILING_DATA_FIELD_DEF(float, spatialH);
TILING_DATA_FIELD_DEF(float, spatialW);
TILING_DATA_FIELD_DEF(uint64_t, poolChannel);
TILING_DATA_FIELD_DEF(uint64_t, fmUBSize);
TILING_DATA_FIELD_DEF(uint64_t, roiUBSize);
TILING_DATA_FIELD_DEF(uint64_t, yOutUBSize);
TILING_DATA_FIELD_DEF(uint64_t, argMaxOutUBSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RoiPoolingWithArgmax, RoiPoolingWithArgmaxTilingData);

constexpr uint64_t SIMT_NCHW_TILING_KEY_INT32 = 500001;
constexpr int64_t MAX_THREAD_NUM = 256;
constexpr int64_t MAX_BLOCK_NUM = 64;

BEGIN_TILING_DATA_DEF(RoiPoolingWithArgmaxSimtTilingData)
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

REGISTER_TILING_DATA_CLASS(RoiPoolingWithArgmax_500001, RoiPoolingWithArgmaxSimtTilingData);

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

struct RoiPoolingWithArgmaxCompileInfo {
  uint64_t ub_max_size;
  int32_t rois_data_each_block;
  int32_t core_num;
  int32_t each_repeat_block_number;
  bool isAscendC{false};
};

class RoiPoolingWithArgmaxBaseTiling : public TilingBaseClass {
    public:
      explicit RoiPoolingWithArgmaxBaseTiling(gert::TilingContext* context) : TilingBaseClass(context) {}

      ~RoiPoolingWithArgmaxBaseTiling() override {}
    
    protected:
      bool IsCapable() override;
      ge::graphStatus GetPlatformInfo() override;
      ge::graphStatus GetShapeAttrsInfo() override;
      ge::graphStatus DoOpTiling() override;
      ge::graphStatus DoLibApiTiling() override;
      uint64_t GetTilingKey() const override;
      ge::graphStatus GetWorkspaceSize() override;
      ge::graphStatus PostTiling() override;
  
    public:
      InputInfo inputData;
      ge::DataType dtype = ge::DataType::DT_FLOAT;
      int64_t coreNum = 1;
      int64_t ubSize = 0;
};

class RoiPoolingWithArgmaxSimtTiling : public RoiPoolingWithArgmaxBaseTiling {
public:
  explicit RoiPoolingWithArgmaxSimtTiling(gert::TilingContext* context)
      : RoiPoolingWithArgmaxBaseTiling(context) {}
  
  ~RoiPoolingWithArgmaxSimtTiling() override {}

protected:
  uint64_t GetTilingKey() const override;
  ge::graphStatus DoOpTiling() override;
  ge::graphStatus PostTiling() override;
  // tiling信息打屏
  void PrintTilingData() const;

private:
  uint64_t GenerateTilingKey(uint64_t innerKey);
  RoiPoolingWithArgmaxSimtTilingData tiling;
  int32_t nDimPos = 0;
  int32_t cDimPos = 1;
  int32_t hDimPos = 2;
  int32_t wDimPos = 3;
  int64_t outputDataCount = 0;
};

} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_ROI_POOL_WITH_ARGMAX_TILING_H_
