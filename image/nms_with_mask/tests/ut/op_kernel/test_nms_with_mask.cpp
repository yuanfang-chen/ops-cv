/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_host/arch35/nms_with_mask_tiling_arch35.h"
#include "data_utils.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

extern "C" void nms_with_mask(uint8_t* box_scores, uint8_t* selected_boxes, uint8_t* selected_idx, uint8_t* selected_mask, 
                            uint8_t* workspace, uint8_t* tiling)

class nms_with_mask_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "nms_with_mask_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "nms_with_mask_test TearDown\n" << endl;
    }
};

void CalculateTilingData(NMSWithMaskTilingData &tilingData, int64_t boxesNum, int64_t vectorCoreNum, int64_t groupSize){
    tilingData.boxesNum = boxesNum;
    tilingData.groupSize = groupSize;
    tilingData.groupNum = (boxesNum + groupSize - 1) / groupSize;
    tilingData.blockNum = tilingData.groupNum * (tilingData.groupNum + 1) / 2;
    tilingData.usedCoreNum = tilingData.blockNum > vectorCoreNum ? vectorCoreNum : tilingData.blockNum;
    tilingData.headCoreNum = tilingData.blockNum % tilingData.usedCoreNum;
    tilingData.headCoreNum = tilingData.headCoreNum == 0 ? tilingData.usedCoreNum : tilingData.headCoreNum;
    tilingData.blockPerHead = (tilingData.blockNum + tilingData.usedCoreNum - 1) / tilingData.usedCoreNum;
}

TEST_F(nms_with_mask_test, test_case_fp32_test01)
{
    const int64_t boxesNum = 16;
    const int64_t m_dim = 5;
    size_t boxesByteSize = boxesNum * m_dim * sizeof(float);
    size_t selectedIndicesByteSize = boxesNum * sizeof(int32_t);
    size_t selectedMaskesByteSize = boxesNum * sizeof(uint8_t);

    NMSWithMaskCompileInfo compileInfo = {100, 48, 196608};
    NMSWithMaskTilingData tilingData;
    CalculateTilingData(tilingData, boxesNum, compileInfo.coreNum, 256);

    gert::TilingContextPara tilingContextPara("NMSWithMask",
                                                {{{{boxesNum, m_dim}, {boxesNum, m_dim}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                                {{{{boxesNum, m_dim}, {boxesNum, m_dim}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                {{{boxesNum}, {boxesNum}}, ge::DT_INT32, ge::FORMAT_ND},
                                                {{{boxesNum}, {boxesNum}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                                {gert::TilingContextPara::OpAttr("iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5))},
                                                &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    uint8_t* box_scores = (uint8_t*)AscendC::GmAlloc(boxesByteSize);
    uint8_t* selected_boxes = (uint8_t*)AscendC::GmAlloc(boxesByteSize);
    uint8_t* selected_idx = (uint8_t*)AscendC::GmAlloc(selectedIndicesByteSize);
    uint8_t* selected_mask = (uint8_t*)AscendC::GmAlloc(selectedMaskesByteSize);

    uint32_t blockDim = tilingInfo.blockNum;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(tilingInfo.workspaceSizes[0]);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingInfo.tilingDataSize);
    std::memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);

    char* path_ = get_current_dir_name();
    string path(path_);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    ICPU_RUN_KF(nms_with_mask, blockDim, box_scores, selected_boxes, selected_idx, selected_mask, workspace, tiling);

    AscendC::GmFree(box_scores);
    AscendC::GmFree(selected_boxes);
    AscendC::GmFree(selected_idx);
    AscendC::GmFree(selected_mask);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}
