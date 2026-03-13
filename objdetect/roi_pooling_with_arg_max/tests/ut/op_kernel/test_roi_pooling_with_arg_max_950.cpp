/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_host/arch35/roi_pooling_with_arg_max_tiling_arch35.h"
#include "../../../op_kernel/arch35/roi_pooling_with_arg_max_tiling_key.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

using namespace std;
using namespace optiling;

class roi_pooling_with_arg_max_950_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "roi_pooling_with_arg_max_950_test SetUp\n" << endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./roi_pooling_with_arg_max_data/");
    }
    static void TearDownTestCase()
    {
        cout << "roi_pooling_with_arg_max_950_test TearDown\n" << endl;
        system("rm -rf roi_pooling_with_arg_max_data");
    }

private:
    const static string dataPath;
};
const string roi_pooling_with_arg_max_950_test::dataPath =
    "../../../../objdetect/roi_pooling_with_arg_max/tests/ut/op_kernel/roi_pooling_with_arg_max_data";

static int64_t GetShapeSize(const vector<int64_t> &shape)
{
    int64_t n = 1;
    for (auto d : shape) {
        n *= d;
    }
    return n;
}

TEST_F(roi_pooling_with_arg_max_950_test, test_case_fp32_case0)
{
    vector<int64_t> inputXShape = {2, 16, 25, 42};
    vector<int64_t> inputRoisShape = {2, 5};
    vector<int64_t> outputShape = {2, 16, 3, 3};
    size_t inputXSize = static_cast<size_t>(GetShapeSize(inputXShape)) * sizeof(float);
    size_t inputRoisSize = static_cast<size_t>(GetShapeSize(inputRoisShape)) * sizeof(float);
    size_t roiActualNumSize = sizeof(int32_t);
    size_t outputYSize = static_cast<size_t>(GetShapeSize(outputShape)) * sizeof(float);
    size_t outputIdxSize = static_cast<size_t>(GetShapeSize(outputShape)) * sizeof(int32_t);

    RoiPoolingWithArgMaxCompileInfo compileInfo{};
    string socVersion = "Ascend950";
    gert::TilingContextPara tilingContextPara("RoiPoolingWithArgMax",
        {{{{2, 16, 25, 42}, {2, 16, 25, 42}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 5}, {2, 5}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{2, 16, 3, 3}, {2, 16, 3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{2, 16, 3, 3}, {2, 16, 3, 3}}, ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("pooled_h", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)),
         gert::TilingContextPara::OpAttr("pooled_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)),
         gert::TilingContextPara::OpAttr("spatial_scale_h", Ops::Cv::AnyValue::CreateFrom<float>(1.0f)),
         gert::TilingContextPara::OpAttr("spatial_scale_w", Ops::Cv::AnyValue::CreateFrom<float>(1.0f)),
         gert::TilingContextPara::OpAttr("pool_channel", Ops::Cv::AnyValue::CreateFrom<int64_t>(16))},
        &compileInfo, socVersion);

    TilingInfo tilingInfo;
    bool tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_EQ(tilingRet, true);

    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(inputXSize));
    uint8_t *rois = static_cast<uint8_t *>(AscendC::GmAlloc(inputRoisSize));
    uint8_t *roiActualNum = static_cast<uint8_t *>(AscendC::GmAlloc(roiActualNumSize));
    uint8_t *y = static_cast<uint8_t *>(AscendC::GmAlloc(outputYSize));
    uint8_t *argmax = static_cast<uint8_t *>(AscendC::GmAlloc(outputIdxSize));
    ASSERT_GT(tilingInfo.workspaceSizes.size(), 0U);
    uint8_t *workspace = static_cast<uint8_t *>(AscendC::GmAlloc(tilingInfo.workspaceSizes[0]));
    uint8_t *tiling = static_cast<uint8_t *>(AscendC::GmAlloc(tilingInfo.tilingDataSize));
    memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);

    char *pathRaw = get_current_dir_name();
    string path(pathRaw);
    free(pathRaw);
    ReadFile(path + "/roi_pooling_with_arg_max_data/x.bin", inputXSize, x, inputXSize);
    ReadFile(path + "/roi_pooling_with_arg_max_data/rois.bin", inputRoisSize, rois, inputRoisSize);
    int32_t roiNum = 2;
    (void)memcpy_s(roiActualNum, roiActualNumSize, &roiNum, sizeof(roiNum));

    uint32_t numBlocks = tilingInfo.blockNum;
    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    cout << "test_case_fp32_case0 tilingKey=" << tilingInfo.tilingKey << " blockNum=" << numBlocks << endl;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(roi_pooling_with_arg_max<ROI_POOLING_WITH_ARG_MAX_TPL_FP32>, numBlocks, x, rois, roiActualNum, y,
        argmax, workspace, tiling);

    WriteFile(path + "/roi_pooling_with_arg_max_data/cce_cpu_y.bin", y, outputYSize);
    WriteFile(path + "/roi_pooling_with_arg_max_data/cce_cpu_argmax.bin", argmax, outputIdxSize);
    string cmd = "cmp " + path + "/roi_pooling_with_arg_max_data/cce_cpu_y.bin " + path +
                 "/roi_pooling_with_arg_max_data/y_golden.bin";
    EXPECT_EQ(system(cmd.c_str()), 0);
    cmd = "cmp " + path + "/roi_pooling_with_arg_max_data/cce_cpu_argmax.bin " + path +
          "/roi_pooling_with_arg_max_data/argmax_golden.bin";
    EXPECT_EQ(system(cmd.c_str()), 0);

    AscendC::GmFree(x);
    AscendC::GmFree(rois);
    AscendC::GmFree(roiActualNum);
    AscendC::GmFree(y);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(roi_pooling_with_arg_max_950_test, test_case_fp16_launch)
{
    RoiPoolingWithArgMaxCompileInfo compileInfo{};
    string socVersion = "Ascend950";
    gert::TilingContextPara tilingContextPara("RoiPoolingWithArgMax",
        {{{{2, 16, 25, 42}, {2, 16, 25, 42}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{2, 5}, {2, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{{{2, 16, 3, 3}, {2, 16, 3, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{2, 16, 3, 3}, {2, 16, 3, 3}}, ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("pooled_h", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)),
         gert::TilingContextPara::OpAttr("pooled_w", Ops::Cv::AnyValue::CreateFrom<int64_t>(3)),
         gert::TilingContextPara::OpAttr("spatial_scale_h", Ops::Cv::AnyValue::CreateFrom<float>(1.0f)),
         gert::TilingContextPara::OpAttr("spatial_scale_w", Ops::Cv::AnyValue::CreateFrom<float>(1.0f)),
         gert::TilingContextPara::OpAttr("pool_channel", Ops::Cv::AnyValue::CreateFrom<int64_t>(16))},
        &compileInfo, socVersion);

    TilingInfo tilingInfo;
    EXPECT_EQ(ExecuteTiling(tilingContextPara, tilingInfo), true);

    size_t inputXSize = GetShapeSize({2, 16, 25, 42}) * sizeof(uint16_t);
    size_t inputRoisSize = GetShapeSize({2, 5}) * sizeof(uint16_t);
    size_t outputYSize = GetShapeSize({2, 16, 3, 3}) * sizeof(uint16_t);
    size_t outputIdxSize = GetShapeSize({2, 16, 3, 3}) * sizeof(int32_t);

    uint8_t *x = static_cast<uint8_t *>(AscendC::GmAlloc(inputXSize));
    uint8_t *rois = static_cast<uint8_t *>(AscendC::GmAlloc(inputRoisSize));
    uint8_t *roiActualNum = static_cast<uint8_t *>(AscendC::GmAlloc(sizeof(int32_t)));
    uint8_t *y = static_cast<uint8_t *>(AscendC::GmAlloc(outputYSize));
    uint8_t *argmax = static_cast<uint8_t *>(AscendC::GmAlloc(outputIdxSize));
    uint8_t *workspace = static_cast<uint8_t *>(AscendC::GmAlloc(tilingInfo.workspaceSizes[0]));
    uint8_t *tiling = static_cast<uint8_t *>(AscendC::GmAlloc(tilingInfo.tilingDataSize));
    memcpy(tiling, tilingInfo.tilingData.get(), tilingInfo.tilingDataSize);
    memset_s(x, inputXSize, 0, inputXSize);
    memset_s(rois, inputRoisSize, 0, inputRoisSize);
    int32_t roiNum = 2;
    (void)memcpy_s(roiActualNum, sizeof(int32_t), &roiNum, sizeof(roiNum));

    ICPU_SET_TILING_KEY(tilingInfo.tilingKey);
    cout << "test_case_fp16_launch tilingKey=" << tilingInfo.tilingKey << endl;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(roi_pooling_with_arg_max<ROI_POOLING_WITH_ARG_MAX_TPL_FP16>, tilingInfo.blockNum, x, rois,
        roiActualNum, y, argmax, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(rois);
    AscendC::GmFree(roiActualNum);
    AscendC::GmFree(y);
    AscendC::GmFree(argmax);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
