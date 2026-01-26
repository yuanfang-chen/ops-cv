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
 * \file roi_pooling_with_argmax_tiling.cpp
 * \brief roi_pooling_with_argmax tiling implementation
 */
#include <cctype>
#include <algorithm>
#include "tiling_base/tiling_templates_registry.h"
#include "roi_pooling_with_argmax_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"
#include "log/log.h"

using namespace ge;
using namespace std;

namespace optiling
{
    const uint32_t INPUT_INDEX = 0;
    const uint32_t ROIS_INDEX = 1;
    const uint32_t OUTPUT_Y_INDEX = 0;
    const uint32_t OUTPUT_ARGMAX_INDEX = 1;

    const uint32_t BS_INDEX = 0;
    const uint32_t C_INDEX = 1;
    const uint32_t H_INDEX = 2;
    const uint32_t W_INDEX = 3;

    const uint32_t POOL_H_INDEX = 0;
    const uint32_t POOL_W_INDEX = 1;
    const uint32_t SPATIAL_H_INDEX = 2;
    const uint32_t SPATIAL_W_INDEX = 3;
    const uint32_t POOL_CHANNEL_INDEX = 4;

    const int32_t NCHW_DIMS = 4;
    const int32_t ROI_DIMS = 2;
    const int32_t ROI_DIM_2_SHAPE = 5;
    const int32_t WS_SYS_SIZE = 16 * 1024 * 1024;

    static ge::graphStatus TilingPrepare4RoiPoolingWithArgMax(gert::TilingParseContext *context)
    {
        auto platform = context->GetPlatformInfo();
        if (platform == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        auto platform_info = platform_ascendc::PlatformAscendC(platform);
        uint64_t ub_total_size;
        platform_info.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_total_size);
        uint32_t BLOCK_DIM = platform_info.GetCoreNumAiv();
        if (BLOCK_DIM == 0)
        {
            return ge::GRAPH_FAILED;
        }

        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus TilingForRoiPoolingWithArgMax(gert::TilingContext *context)
    {
        RoiPoolingWithArgMaxSimtTilingData tiling;

        auto inputTensorPtr = context->GetInputTensor(INPUT_INDEX);
        auto roisTensorPtr = context->GetInputTensor(ROIS_INDEX);
        if (inputTensorPtr == nullptr || roisTensorPtr == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        uint32_t batch_size = inputTensorPtr->GetStorageShape().GetDim(BS_INDEX);
        uint32_t channels = inputTensorPtr->GetStorageShape().GetDim(C_INDEX);
        uint32_t input_h = inputTensorPtr->GetStorageShape().GetDim(H_INDEX);
        uint32_t input_w = inputTensorPtr->GetStorageShape().GetDim(W_INDEX);

        auto attrsPtr = context->GetAttrs();
        if (attrsPtr == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        int32_t pooled_height = *(attrsPtr->GetAttrPointer<int32_t>(POOL_H_INDEX));
        int32_t pooled_width = *(attrsPtr->GetAttrPointer<int32_t>(POOL_W_INDEX));
        float spatial_scale_h = *(attrsPtr->GetAttrPointer<float>(SPATIAL_H_INDEX));
        float spatial_scale_w = *(attrsPtr->GetAttrPointer<float>(SPATIAL_W_INDEX));
        int32_t pool_channel = *(attrsPtr->GetAttrPointer<int32_t>(POOL_CHANNEL_INDEX));

        uint32_t rois_num = roisTensorPtr->GetStorageShape().GetDim(0);
        if (rois_num == 0)
        {
            return ge::GRAPH_FAILED;
        }

        auto platform = context->GetPlatformInfo();
        if (platform == nullptr)
        {
            return ge::GRAPH_FAILED;
        }

        auto platform_info = platform_ascendc::PlatformAscendC(platform);
        uint64_t ub_total_size;
        platform_info.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_total_size);
        uint32_t BLOCK_DIM = platform_info.GetCoreNumAiv();
        if (BLOCK_DIM == 0)
        {
            return ge::GRAPH_FAILED;
        }

        tiling.set_fmBatch(batch_size);
        tiling.set_channels(channels);
        tiling.set_fmHeight(input_h);
        tiling.set_fmWidth(input_w);
        tiling.set_roiNumber(rois_num);
        tiling.set_poolH(pooled_height);
        tiling.set_poolW(pooled_width);
        tiling.set_spatialH(spatial_scale_h);
        tiling.set_spatialW(spatial_scale_w);
        tiling.set_poolChannel(pool_channel);

        int64_t outputDataCount = rois_num * channels * pooled_height * pooled_width;
        int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
        int64_t blockNum = std::min(static_cast<int64_t>((outputDataCount + threads - 1) / threads), MAX_BLOCK_NUM);
        tiling.set_threadNums(threads);
        tiling.set_blockNums(blockNum);

        tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
        context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        context->SetBlockDim(blockNum);
        context->SetTilingKey(SIMT_NCHW_TILING_KEY_INT32);
        size_t *currentWorkspace = context->GetWorkspaceSizes(1);
        currentWorkspace[0] = static_cast<size_t>(WS_SYS_SIZE);

        return ge::GRAPH_SUCCESS;
    }

    IMPL_OP_OPTILING(RoiPoolingWithArgMax)
        .Tiling(TilingForRoiPoolingWithArgMax)
        .TilingParse<RoiPoolingWithArgMaxCompileInfo>(TilingPrepare4RoiPoolingWithArgMax);
}
