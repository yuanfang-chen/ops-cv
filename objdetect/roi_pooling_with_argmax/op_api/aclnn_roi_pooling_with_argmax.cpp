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
 * \file aclnn_roi_pooling_with_argmax.cpp
 * \brief 自定义 aclnn 实现：不暴露 roi_actual_num / pool_channel，内部由 level0 补全后调用算子
 */
#include "aclnn_roi_pooling_with_argmax.h"
#include "roi_pooling_with_argmax.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "common/aclnn_check.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t NCHW_DIM = 4;
static constexpr size_t ROI_DIM1 = 5;

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* rois, int64_t pooled_h, int64_t pooled_w,
    double spatial_scale_h, double spatial_scale_w, const aclTensor* y, const aclTensor* argmax)
{
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(rois, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(argmax, return ACLNN_ERR_PARAM_NULLPTR);
    if (x->GetViewShape().GetDimNum() != NCHW_DIM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x must be 4D (NCHW), got %zu", x->GetViewShape().GetDimNum());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (rois->GetViewShape().GetDimNum() != 2 || rois->GetViewShape().GetDim(1) != ROI_DIM1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rois must be [num_rois, 5], got dims");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (pooled_h <= 0 || pooled_w <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pooled_h and pooled_w must be > 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (spatial_scale_h <= 0 || spatial_scale_w <= 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "spatial_scale_h and spatial_scale_w must be > 0");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRoiPoolingWithArgmaxGetWorkspaceSize(const aclTensor* x, const aclTensor* rois, int64_t pooled_h,
    int64_t pooled_w, double spatial_scale_h, double spatial_scale_w, const aclTensor* y, const aclTensor* argmax,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnRoiPoolingWithArgmax, DFX_IN(x, rois), DFX_OUT(y, argmax));

    auto ret = CheckParams(x, rois, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, y, argmax);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (x->IsEmpty() || rois->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto roisContiguous = l0op::Contiguous(rois, uniqueExecutor.get());
    CHECK_RET(roisContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* outCompute = l0op::RoiPoolingWithArgmax(xContiguous, roisContiguous, pooled_h, pooled_w,
        spatial_scale_h, spatial_scale_w, y, argmax, uniqueExecutor.get());
    CHECK_RET(outCompute != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRoiPoolingWithArgmax(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRoiPoolingWithArgmax);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
