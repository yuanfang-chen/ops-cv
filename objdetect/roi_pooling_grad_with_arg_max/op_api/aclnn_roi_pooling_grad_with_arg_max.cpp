/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_roi_pooling_grad_with_arg_max.h"
#include "roi_pooling_grad_with_arg_max.h"
#include <dlfcn.h>
#include <acl/acl.h>
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

#ifdef __cplusplus
extern "C"
{
#endif

  static const int64_t TENSOR_DIM_NUM_X = 4;
  static const int64_t TENSOR_DIM_NUM_ROIS = 2;
  static const int64_t ROIS_SECOND_DIM = 5;

  static const std::initializer_list<op::DataType> TYPE_SUPPORT_LIST = {
      op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

  static bool CheckNotNull(const aclTensor *grad, const aclTensor *x, const aclTensor *rois,
                           const aclTensor *argmax, const aclTensor *y)
  {
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(rois, return false);
    OP_CHECK_NULL(argmax, return false);
    OP_CHECK_NULL(y, return false);
    return true;
  }

  static bool CheckDtypeValid(const aclTensor *grad, const aclTensor *x, const aclTensor *rois,
                              const aclTensor *y, const aclTensor *argmax)
  {
    OP_CHECK_DTYPE_NOT_MATCH(grad, x->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(grad, rois->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(grad, y->GetDataType(), return false);

    OP_CHECK_DTYPE_NOT_SUPPORT(grad, TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x, TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(rois, TYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(y, TYPE_SUPPORT_LIST, return false);

    if (argmax->GetDataType() != op::DataType::DT_INT32)
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "argmax dtype should be INT32.");
      return false;
    }

    if (grad->GetStorageFormat() != Format::FORMAT_ND || x->GetStorageFormat() != Format::FORMAT_ND ||
        rois->GetStorageFormat() != Format::FORMAT_ND || y->GetStorageFormat() != Format::FORMAT_ND ||
        argmax->GetStorageFormat() != Format::FORMAT_ND)
    {
      OP_LOGI("input and output format should be ND.");
      return false;
    }
    return true;
  }

  static bool CheckAttr(int32_t pooled_h, int32_t pooled_w, int32_t pool_channel)
  {
    if (pooled_h <= 0)
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pooled_h should be greater than 0, but now is [%d].", pooled_h);
      return false;
    }
    if (pooled_w <= 0)
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pooled_w should be greater than 0, but now is [%d].", pooled_w);
      return false;
    }
    if (pool_channel <= 0)
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pool_channel should be greater than 0, but now is [%d].", pool_channel);
      return false;
    }
    return true;
  }

  static bool CheckShape(const aclTensor *grad, const aclTensor *x, const aclTensor *rois,
                        const aclTensor *roi_actual_num, const aclTensor *argmax, const aclTensor *y,
                        int32_t pool_channel)
  {
    OP_CHECK(grad->GetViewShape().GetDimNum() == TENSOR_DIM_NUM_X,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "grad should be 4D."), return false);
    OP_CHECK(x->GetViewShape().GetDimNum() == TENSOR_DIM_NUM_X,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x should be 4D."), return false);
    OP_CHECK(rois->GetViewShape().GetDimNum() == TENSOR_DIM_NUM_ROIS,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rois should be 2D."), return false);
    OP_CHECK(argmax->GetViewShape().GetDimNum() == TENSOR_DIM_NUM_X,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "argmax should be 4D."), return false);
    OP_CHECK(y->GetViewShape().GetDimNum() == TENSOR_DIM_NUM_X,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y should be 4D."), return false);

    if (rois->GetViewShape().GetDim(1) != ROIS_SECOND_DIM)
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rois shape dim1 should be 5.");
      return false;
    }

    if (roi_actual_num != nullptr)
    {
      OP_CHECK(roi_actual_num->GetViewShape().GetDimNum() == 1,
               OP_LOGE(ACLNN_ERR_PARAM_INVALID, "roi_actual_num should be 1D."), return false);
      if (roi_actual_num->GetDataType() != op::DataType::DT_INT32)
      {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "roi_actual_num dtype should be INT32.");
        return false;
      }
    }

    // 检查pool_channel是否等于x的通道数
    int64_t xC = x->GetViewShape().GetDim(1);
    if (pool_channel != static_cast<int32_t>(xC))
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "pool_channel [%d] should equal to x channel [%ld].", pool_channel, xC);
      return false;
    }

    // 检查y的shape是否与x的shape一致
    if (y->GetViewShape() != x->GetViewShape())
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y and x should have the same shape.");
      return false;
    }

    // 检查grad和argmax的shape是否一致
    if (grad->GetViewShape() != argmax->GetViewShape())
    {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "grad and argmax should have the same shape.");
      return false;
    }

    return true;
  }

  static aclnnStatus CheckParams(const aclTensor *grad, const aclTensor *x, const aclTensor *rois,
                                 const aclTensor *roi_actual_num, const aclTensor *argmax, aclTensor *y,
                                 int32_t pooled_h, int32_t pooled_w, float spatial_scale_h, float spatial_scale_w,
                                 int32_t pool_channel)
  {
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(grad, x, rois, argmax, y), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(grad, x, rois, y, argmax), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查属性
    CHECK_RET(CheckAttr(pooled_h, pooled_w, pool_channel), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入输出shape
    CHECK_RET(CheckShape(grad, x, rois, roi_actual_num, argmax, y, pool_channel), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
  }

  aclnnStatus aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize(
      const aclTensor *grad, const aclTensor *x, const aclTensor *rois, const aclTensor *roi_actual_num,
      const aclTensor *argmax, int32_t pooled_h, int32_t pooled_w, float spatial_scale_h, float spatial_scale_w,
      int32_t pool_channel, aclTensor *y, uint64_t *workspaceSize, aclOpExecutor **executor)
  {
    L2_DFX_PHASE_1(aclnnRoiPoolingGradWithArgMax, DFX_IN(grad, x, rois, roi_actual_num, argmax, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel), DFX_OUT(y));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(grad, x, rois, roi_actual_num, argmax, y, pooled_h, pooled_w,
                           spatial_scale_h, spatial_scale_w, pool_channel);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (grad->IsEmpty() || x->IsEmpty() || rois->IsEmpty() || argmax->IsEmpty())
    {
      OP_LOGD("aclnnRoiPoolingGradWithArgMax, dealing with empty tensor.");
      *workspaceSize = 0;
      uniqueExecutor.ReleaseTo(executor);
      return ACLNN_SUCCESS;
    }

    // 固定写法，将输入grad转换成连续的tensor
    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入x转换成连续的tensor
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入rois转换成连续的tensor
    auto roisContiguous = l0op::Contiguous(rois, uniqueExecutor.get());
    CHECK_RET(roisContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入argmax转换成连续的tensor
    auto argmaxContiguous = l0op::Contiguous(argmax, uniqueExecutor.get());
    CHECK_RET(argmaxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 如果roi_actual_num不为空，也转换成连续的tensor
    const aclTensor *roiActualNumContiguous = nullptr;
    if (roi_actual_num != nullptr)
    {
      roiActualNumContiguous = l0op::Contiguous(roi_actual_num, uniqueExecutor.get());
      CHECK_RET(roiActualNumContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 进行计算
    auto roiPoolingGradOut = l0op::RoiPoolingGradWithArgMax(gradContiguous, xContiguous, roisContiguous,
                                                             roiActualNumContiguous, argmaxContiguous,
                                                             pooled_h, pooled_w, spatial_scale_h, spatial_scale_w,
                                                             pool_channel, uniqueExecutor.get());
    CHECK_RET(roiPoolingGradOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出y上，y可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(roiPoolingGradOut, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // 需要把 uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
  }

  aclnnStatus aclnnRoiPoolingGradWithArgMax(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
  {
    L2_DFX_PHASE_2(aclnnRoiPoolingGradWithArgMax);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
  }

#ifdef __cplusplus
}
#endif
