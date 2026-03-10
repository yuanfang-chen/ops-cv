/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_nms_with_mask_tiling.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_host/arch35/nms_with_mask_tiling_arch35.h"
#include "../../../op_kernel/arch35/nms_with_mask_tiling_data.h"

using namespace std;

class NMSWithMaskTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "NMSWithMaskTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "NMSWithMaskTiling TearDown" << std::endl;
    }
};

struct NMSWithMaskCompileInfo {
    int32_t maxBoxesNum;
    int64_t coreNum;
    int64_t ubSize;
};

TEST_F(NMSWithMaskTiling, nms_with_mask_tiling_test_float32)
{
    NMSWithMaskCompileInfo compileInfo = {39936, 48, 196608};
    gert::TilingContextPara tilingContextPara(
        "NMSWithMask",
        {
            {{{16, 5}, {16, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // input: box_scores [N, 5]
        },
        {
            {{{16, 5}, {16, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // output: selected_boxes [N, 5]
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},         // output: selected_idx [N]
            {{{16}, {16}}, ge::DT_UINT8, ge::FORMAT_ND},          // output: selected_mask [N]
        },
        {gert::TilingContextPara::OpAttr("iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5))},
        &compileInfo,
        48,     // coreNum
        196608, // ubSize
        4096);  // tilingDataSize

    uint64_t expectTilingKey = 10000;
    string expectTilingData = "16 1 256 1 1 1 1 1056964608 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(NMSWithMaskTiling, nms_with_mask_tiling_test_float16)
{
    NMSWithMaskCompileInfo compileInfo = {39936, 48, 196608};
    gert::TilingContextPara tilingContextPara(
        "NMSWithMask",
        {
            {{{16, 5}, {16, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // input: box_scores [N, 5]
        },
        {
            {{{16, 5}, {16, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // output: selected_boxes [N, 5]
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},          // output: selected_idx [N]
            {{{16}, {16}}, ge::DT_UINT8, ge::FORMAT_ND},           // output: selected_mask [N]
        },
        {gert::TilingContextPara::OpAttr("iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.7))},
        &compileInfo,
        48,
        196608,
        4096);

    uint64_t expectTilingKey = 10000;
    string expectTilingData = "16 1 256 1 1 1 1 1056964608 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(NMSWithMaskTiling, nms_with_mask_tiling_test_bf16)
{
    NMSWithMaskCompileInfo compileInfo = {39936, 48, 196608};
    gert::TilingContextPara tilingContextPara(
        "NMSWithMask",
        {
            {{{16, 5}, {16, 5}}, ge::DT_BF16, ge::FORMAT_ND},  // input: box_scores [N, 5]
        },
        {
            {{{16, 5}, {16, 5}}, ge::DT_BF16, ge::FORMAT_ND},  // output: selected_boxes [N, 5]
            {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},        // output: selected_idx [N]
            {{{16}, {16}}, ge::DT_UINT8, ge::FORMAT_ND},        // output: selected_mask [N]
        },
        {gert::TilingContextPara::OpAttr("iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.3))},
        &compileInfo,
        48,
        196608,
        4096);

    uint64_t expectTilingKey = 10000;
    string expectTilingData = "16 1 256 1 1 1 1 1056964608 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
