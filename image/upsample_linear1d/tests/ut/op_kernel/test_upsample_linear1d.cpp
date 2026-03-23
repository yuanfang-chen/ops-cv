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
 * \file test_upsample_linear1d.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_host/upsample_linear1d_tiling.h"
#include "data_utils.h"

extern "C" __global__ __aicore__ void upsample_linear1d(
    GM_ADDR x, GM_ADDR size, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class upsample_linear1d_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "upsample_linear1d_test SetUp\n" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "upsample_linear1d_test TearDown\n" << std::endl;
    }
};

TEST_F(upsample_linear1d_test, test_case_float_1)
{
    system("cp -rf "
           "../../../../image/upsample_linear1d/tests/ut/op_kernel/upsample_linear1d_data ./");
    system("chmod -R 755 ./upsample_linear1d_data/");
    system("cd ./upsample_linear1d_data/ && python3 gen_data.py '(1, 1, 4)' '(16)' 'float32'");

    size_t inputByteSize = 4 * sizeof(float);
    size_t sizeByteSize = 2 * sizeof(float);
    size_t outputByteSize = 16 * sizeof(float);
    size_t tiling_data_size = sizeof(UpsampleLinear1dTilingData);
    size_t workspaceSize = 32 * 1024 * 1024;
    uint32_t numBlocks = 16;

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(inputByteSize);
    uint8_t *outputsize = (uint8_t *)AscendC::GmAlloc(sizeByteSize);
    uint8_t *y = (uint8_t *)AscendC::GmAlloc(outputByteSize);

    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);

    std::string fileName = "./upsample_linear1d_data/float32_input_upsample_linear1d.bin";

    ReadFile(fileName, inputByteSize, x, inputByteSize);

    UpsampleLinear1dTilingData *tilingDatafromBin = reinterpret_cast<UpsampleLinear1dTilingData *>(tiling);
    tilingDatafromBin->align_corners = false;
    tilingDatafromBin->slide_size_w = 128;
    tilingDatafromBin->scale_w = 0.25;
    tilingDatafromBin->need_core_num_w = 1;

    tilingDatafromBin->input_shapes[0] = 1;
    tilingDatafromBin->input_shapes[1] = 1;
    tilingDatafromBin->input_shapes[2] = 1;
    tilingDatafromBin->input_shapes[3] = 4;
    tilingDatafromBin->output_shapes[0] = 1;
    tilingDatafromBin->output_shapes[1] = 1;
    tilingDatafromBin->output_shapes[2] = 1;
    tilingDatafromBin->output_shapes[3] = 16;

    tilingDatafromBin->radio_matrix_size_w = 512;
    tilingDatafromBin->eachCoreSlideNumW = 0;
    tilingDatafromBin->tailStartSlideNumW = 0;
    tilingDatafromBin->slideNumW = 1;
    tilingDatafromBin->groupCoreNumW = 1;
    tilingDatafromBin->tailAvergingRowsW = 128;
    tilingDatafromBin->remainderW = 1;

    tilingDatafromBin->matmulTiling_w.usedCoreNum = 1;
    tilingDatafromBin->matmulTiling_w.M = 1;
    tilingDatafromBin->matmulTiling_w.N = 16;
    tilingDatafromBin->matmulTiling_w.Ka = 4;
    tilingDatafromBin->matmulTiling_w.Kb = 4;
    tilingDatafromBin->matmulTiling_w.singleCoreM = 1;
    tilingDatafromBin->matmulTiling_w.singleCoreN = 128;
    tilingDatafromBin->matmulTiling_w.singleCoreK = 4;
    tilingDatafromBin->matmulTiling_w.baseM = 16;
    tilingDatafromBin->matmulTiling_w.baseN = 128;
    tilingDatafromBin->matmulTiling_w.baseK = 8;
    tilingDatafromBin->matmulTiling_w.depthA1 = 1;
    tilingDatafromBin->matmulTiling_w.depthB1 = 1;
    tilingDatafromBin->matmulTiling_w.stepM = 1;
    tilingDatafromBin->matmulTiling_w.stepN = 1;
    tilingDatafromBin->matmulTiling_w.stepKa = 1;
    tilingDatafromBin->matmulTiling_w.stepKb = 1;
    tilingDatafromBin->matmulTiling_w.isBias = 0;
    tilingDatafromBin->matmulTiling_w.transLength = 0;
    tilingDatafromBin->matmulTiling_w.iterateOrder = 0;
    tilingDatafromBin->matmulTiling_w.shareMode = 0;
    tilingDatafromBin->matmulTiling_w.shareL1Size = 4608;
    tilingDatafromBin->matmulTiling_w.shareL0CSize = 8192;
    tilingDatafromBin->matmulTiling_w.shareUbSize = 0;
    tilingDatafromBin->matmulTiling_w.batchM = 1;
    tilingDatafromBin->matmulTiling_w.batchN = 1;
    tilingDatafromBin->matmulTiling_w.singleBatchM = 1;
    tilingDatafromBin->matmulTiling_w.singleBatchN = 1;

    ICPU_SET_TILING_KEY(2);

    ICPU_RUN_KF(upsample_linear1d, numBlocks, x, outputsize, y, workspace, (uint8_t *)(tilingDatafromBin));
    fileName = "./upsample_linear1d_data/float32_output_upsample_linear1d.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void *)(x));
    AscendC::GmFree((void *)(y));
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    system("cd ./upsample_linear1d_data/ && python3 compare_data.py 'float32'");
}

TEST_F(upsample_linear1d_test, test_case_float16_1)
{
    system("cp -rf "
           "../../../../image/upsample_linear1d/tests/ut/op_kernel/upsample_linear1d_data ./");
    system("chmod -R 755 ./upsample_linear1d_data/");
    system("cd ./upsample_linear1d_data/ && python3 gen_data.py '(1, 1, 4)' '(16)' 'float16'");

    size_t inputByteSize = 4 * 2;
    size_t sizeByteSize = 2 * 2;
    size_t outputByteSize = 16 * 2;
    size_t tiling_data_size = sizeof(UpsampleLinear1dTilingData);
    size_t workspaceSize = 32 * 1024 * 1024;
    uint32_t numBlocks = 16;

    uint8_t *x = (uint8_t *)AscendC::GmAlloc(inputByteSize);
    uint8_t *outputsize = (uint8_t *)AscendC::GmAlloc(sizeByteSize);
    uint8_t *y = (uint8_t *)AscendC::GmAlloc(outputByteSize);

    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);

    std::string fileName = "./upsample_linear1d_data/float16_input_upsample_linear1d.bin";

    ReadFile(fileName, inputByteSize, x, inputByteSize);

    UpsampleLinear1dTilingData *tilingDatafromBin = reinterpret_cast<UpsampleLinear1dTilingData *>(tiling);
    tilingDatafromBin->align_corners = false;
    tilingDatafromBin->slide_size_w = 128;
    tilingDatafromBin->scale_w = 0.25;
    tilingDatafromBin->need_core_num_w = 1;

    tilingDatafromBin->input_shapes[0] = 1;
    tilingDatafromBin->input_shapes[1] = 1;
    tilingDatafromBin->input_shapes[2] = 1;
    tilingDatafromBin->input_shapes[3] = 4;
    tilingDatafromBin->output_shapes[0] = 1;
    tilingDatafromBin->output_shapes[1] = 1;
    tilingDatafromBin->output_shapes[2] = 1;
    tilingDatafromBin->output_shapes[3] = 16;

    tilingDatafromBin->radio_matrix_size_w = 512;
    tilingDatafromBin->eachCoreSlideNumW = 0;
    tilingDatafromBin->tailStartSlideNumW = 0;
    tilingDatafromBin->slideNumW = 1;
    tilingDatafromBin->groupCoreNumW = 1;
    tilingDatafromBin->tailAvergingRowsW = 128;
    tilingDatafromBin->remainderW = 1;

    tilingDatafromBin->mPerTime = 1;
    tilingDatafromBin->loopTimes0 = 1;
    tilingDatafromBin->loopTimes1 = 1;
    tilingDatafromBin->loopTail0 = 1;
    tilingDatafromBin->loopTail1 = 1;
    tilingDatafromBin->inputUbSize = 1024;
    tilingDatafromBin->outputUbSize = 8192;
    tilingDatafromBin->loopTailTimes0 = 0;
    tilingDatafromBin->loopTailTimes1 = 0;
    tilingDatafromBin->loopTailTail0 = 0;
    tilingDatafromBin->loopTailTail1 = 0;
    tilingDatafromBin->matmulLoopTimes = 1;
    tilingDatafromBin->matmulBlockTail = 0;

    tilingDatafromBin->matmulBlockTail0 = 1;

    tilingDatafromBin->remainderMatmulLoopTimes = 1;
    tilingDatafromBin->remainderMatmulBlockTail = 0;
    tilingDatafromBin->remainderMatmulBlockTail0 = 0;
    tilingDatafromBin->remainderLoopTailTimes0 = 0;
    tilingDatafromBin->remainderLoopTailTimes1 = 0;
    tilingDatafromBin->remainderLoopTailTail0 = 0;
    tilingDatafromBin->remainderLoopTailTail1 = 0;

    tilingDatafromBin->matmulBlockPerTime = 1;
    tilingDatafromBin->matmulBlockPerTime0 = 1;

    tilingDatafromBin->inputH = 1;
    tilingDatafromBin->mmInputNum = 16;
    tilingDatafromBin->mmtotalPerCoreNum = 656;
    tilingDatafromBin->blockSizeNum = 16;

    tilingDatafromBin->matmulTiling_w.usedCoreNum = 1;
    tilingDatafromBin->matmulTiling_w.M = 1;
    tilingDatafromBin->matmulTiling_w.N = 16;
    tilingDatafromBin->matmulTiling_w.Ka = 4;
    tilingDatafromBin->matmulTiling_w.Kb = 4;
    tilingDatafromBin->matmulTiling_w.singleCoreM = 1;
    tilingDatafromBin->matmulTiling_w.singleCoreN = 128;
    tilingDatafromBin->matmulTiling_w.singleCoreK = 4;
    tilingDatafromBin->matmulTiling_w.baseM = 16;
    tilingDatafromBin->matmulTiling_w.baseN = 128;
    tilingDatafromBin->matmulTiling_w.baseK = 8;
    tilingDatafromBin->matmulTiling_w.depthA1 = 1;
    tilingDatafromBin->matmulTiling_w.depthB1 = 1;
    tilingDatafromBin->matmulTiling_w.stepM = 1;
    tilingDatafromBin->matmulTiling_w.stepN = 1;
    tilingDatafromBin->matmulTiling_w.stepKa = 1;
    tilingDatafromBin->matmulTiling_w.stepKb = 1;
    tilingDatafromBin->matmulTiling_w.isBias = 0;
    tilingDatafromBin->matmulTiling_w.transLength = 0;
    tilingDatafromBin->matmulTiling_w.iterateOrder = 0;
    tilingDatafromBin->matmulTiling_w.shareMode = 0;
    tilingDatafromBin->matmulTiling_w.shareL1Size = 4608;
    tilingDatafromBin->matmulTiling_w.shareL0CSize = 8192;
    tilingDatafromBin->matmulTiling_w.shareUbSize = 0;
    tilingDatafromBin->matmulTiling_w.batchM = 1;
    tilingDatafromBin->matmulTiling_w.batchN = 1;
    tilingDatafromBin->matmulTiling_w.singleBatchM = 1;
    tilingDatafromBin->matmulTiling_w.singleBatchN = 1;

    ICPU_SET_TILING_KEY(1);

    ICPU_RUN_KF(upsample_linear1d, numBlocks, x, outputsize, y, workspace, (uint8_t *)(tilingDatafromBin));
    fileName = "./upsample_linear1d_data/float16_output_upsample_linear1d.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void *)(x));
    AscendC::GmFree((void *)(y));
    AscendC::GmFree((void *)workspace);
    AscendC::GmFree((void *)tiling);
    system("cd ./upsample_linear1d_data/ && python3 compare_data.py 'float16'");
}
