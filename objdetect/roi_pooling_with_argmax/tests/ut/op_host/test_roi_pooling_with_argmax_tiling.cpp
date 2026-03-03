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
 * \file test_roi_pooling_with_argmax_tiling.cpp
 * \brief
 */
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "../../../op_host/arch35/roi_pooling_with_argmax_tiling_base.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace ge;
using namespace std;

class TilingForRoiPoolingWithArgmax : public testing::Test
{
protected:
  static void SetUpTestCase()
  {
    std::cout << "TilingForRoiPoolingWithArgmax SetUp" << std::endl;
  }

  static void TearDownTestCase()
  {
    std::cout << "TilingForRoiPoolingWithArgmax TearDown" << std::endl;
  }
};

TEST_F(TilingForRoiPoolingWithArgmax, roi_pooling_with_argmax_tiling_case0)
{
    optiling::RoiPoolingWithArgmaxCompileInfo compileInfo = {48, 196608};  // core_num, ub_max_size
    gert::TilingContextPara tilingContextPara("RoiPoolingWithArgmax",
                                                {{{{2, 16, 25, 42}, {2, 16, 25, 42}}, ge::DT_FLOAT, ge::FORMAT_ND}, 
                                                {{{2, 5}, {2, 5}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                                {{{{2, 16, 3, 3}, {2, 16, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                {{{2, 16, 3, 3}, {2, 16, 3, 3}}, ge::DT_INT32, ge::FORMAT_ND}},
                                                {gert::TilingContextPara::OpAttr("pooled_h", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)),
                                                    gert::TilingContextPara::OpAttr("pooled_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)),
                                                    gert::TilingContextPara::OpAttr("spatial_scale_h", Ops::Cv::AnyValue::CreateFrom<float>(1.0f)),
                                                    gert::TilingContextPara::OpAttr("spatial_scale_w", Ops::Cv::AnyValue::CreateFrom<float>(1.0f)),
                                                    gert::TilingContextPara::OpAttr("pool_channel", Ops::Cv::AnyValue::CreateFrom<int64_t>(16)),},
                                                &compileInfo);
    uint64_t expectTilingKey = 500001;
    // Tiling data format: threadNums blockNums fmBatch channels fmHeight fmWidth roiNumber poolH poolW spatialH spatialW poolChannel
    string expectTilingData = "256 1 2 16 25 42 2 3 3 1 1 16 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
