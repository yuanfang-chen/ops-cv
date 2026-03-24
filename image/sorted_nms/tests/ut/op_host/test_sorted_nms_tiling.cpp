/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "../../../op_host/arch35/sorted_nms_tiling_arch35.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

constexpr uint64_t TILING_KEY_FOR_REGBASE = 10000UL;
constexpr int64_t BIT_PER_BYTE = 8;
constexpr int64_t ALIGNED_GM_BYTES = 512;

class SortedNMSTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SortedNMSTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SortedNMSTiling TearDown" << std::endl;
    }
};

void CalculateTilingData(SortedNMSTilingData& tilingData, int64_t boxesNum, int64_t vectorCoreNum, int64_t groupSize)
{
    tilingData.boxesNum = boxesNum;
    tilingData.groupSize = groupSize;
    int64_t groupNum = (boxesNum + groupSize - 1) / groupSize;
    tilingData.blockNum = groupNum * (groupNum + 1) / 2;
    tilingData.bytesPerBlock = groupSize * groupSize / BIT_PER_BYTE;
    tilingData.vectorCoreNum = tilingData.blockNum < vectorCoreNum ? tilingData.blockNum : vectorCoreNum;
    tilingData.offset = 0;
}

TEST_F(SortedNMSTiling, sorted_nms_tiling_test_float32_case1)
{
    const uint32_t boxesNum = 16;
    const uint32_t elementNum = 4;
    gert::StorageShape boxes = {{boxesNum, elementNum}, {boxesNum, elementNum}};
    gert::StorageShape sorted_scores = {{boxesNum}, {boxesNum}};
    gert::StorageShape input_indices = {{boxesNum}, {boxesNum}};
    gert::StorageShape max_output_size = {{1}, {1}};
    gert::StorageShape iou_threshold = {{1}, {1}};
    gert::StorageShape score_threshold = {{1}, {1}};
    gert::StorageShape selected_indices = {{boxesNum}, {boxesNum}};

    optiling::SortedNMSCompileInfo compileInfo = {39936, 48, 196608};
    SortedNMSTilingData tilingData;
    CalculateTilingData(tilingData, boxesNum, compileInfo.coreNum, 256);

    gert::TilingContextPara tilingContextPara(
        "SortedNMS",
        {{boxes, ge::DT_FLOAT, ge::FORMAT_ND},
         {sorted_scores, ge::DT_FLOAT, ge::FORMAT_ND},
         {input_indices, ge::DT_INT32, ge::FORMAT_ND},
         {max_output_size, ge::DT_INT32, ge::FORMAT_ND},
         {iou_threshold, ge::DT_FLOAT, ge::FORMAT_ND},
         {score_threshold, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{selected_indices, ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("offset", Ops::Cv::AnyValue::CreateFrom<int64_t>(0))}, &compileInfo);

    uint64_t expectedTilingKey = TILING_KEY_FOR_REGBASE;
    string expectTilingData = "16 256 1 8192 1 ";
    size_t totalWorkspaceBytes =
        ALIGNED_GM_BYTES +
        (tilingData.blockNum * tilingData.bytesPerBlock + ALIGNED_GM_BYTES - 1) / ALIGNED_GM_BYTES * ALIGNED_GM_BYTES +
        (tilingData.boxesNum + ALIGNED_GM_BYTES - 1) / ALIGNED_GM_BYTES * ALIGNED_GM_BYTES;
    std::vector<size_t> expectWorkspaces = {4294967295};
    expectWorkspaces[0] += totalWorkspaceBytes;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SortedNMSTiling, sorted_nms_tiling_test_float16_case1)
{
    const uint32_t boxesNum = 32;
    const uint32_t elementNum = 4;
    gert::StorageShape boxes = {{boxesNum, elementNum}, {boxesNum, elementNum}};
    gert::StorageShape sorted_scores = {{boxesNum}, {boxesNum}};
    gert::StorageShape input_indices = {{boxesNum}, {boxesNum}};
    gert::StorageShape max_output_size = {{1}, {1}};
    gert::StorageShape iou_threshold = {{1}, {1}};
    gert::StorageShape score_threshold = {{1}, {1}};
    gert::StorageShape selected_indices = {{boxesNum}, {boxesNum}};

    optiling::SortedNMSCompileInfo compileInfo = {39936, 48, 196608};
    SortedNMSTilingData tilingData;
    CalculateTilingData(tilingData, boxesNum, compileInfo.coreNum, 256);

    gert::TilingContextPara tilingContextPara(
        "SortedNMS",
        {{boxes, ge::DT_FLOAT16, ge::FORMAT_ND},
         {sorted_scores, ge::DT_FLOAT16, ge::FORMAT_ND},
         {input_indices, ge::DT_INT32, ge::FORMAT_ND},
         {max_output_size, ge::DT_INT32, ge::FORMAT_ND},
         {iou_threshold, ge::DT_FLOAT16, ge::FORMAT_ND},
         {score_threshold, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{selected_indices, ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("offset", Ops::Cv::AnyValue::CreateFrom<int64_t>(0))}, &compileInfo);

    uint64_t expectedTilingKey = TILING_KEY_FOR_REGBASE;
    string expectTilingData = "32 256 1 8192 1 ";
    size_t totalWorkspaceBytes =
        ALIGNED_GM_BYTES +
        (tilingData.blockNum * tilingData.bytesPerBlock + ALIGNED_GM_BYTES - 1) / ALIGNED_GM_BYTES * ALIGNED_GM_BYTES +
        (tilingData.boxesNum + ALIGNED_GM_BYTES - 1) / ALIGNED_GM_BYTES * ALIGNED_GM_BYTES;
    std::vector<size_t> expectWorkspaces = {4294967295};
    expectWorkspaces[0] += totalWorkspaceBytes;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectTilingData, expectWorkspaces);
}