/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_ROI_POOLING_GRAD_WITH_ARG_MAX_H_
#define OP_API_INC_LEVEL2_ACLNN_ROI_POOLING_GRAD_WITH_ARG_MAX_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C"
{
#endif

    /**
     * @brief aclnnRoiPoolingGradWithArgMax的第一段接口，根据具体的计算流程，计算workspace大小。
     * @domain aclnn_ops_train
     *
     * 算子功能：RoiPoolingWithArgMax的反向传播算子。根据池化输出的梯度、原始输入特征图、ROI坐标和最大值索引位置，计算输入特征图的梯度。
     *
     * @param [in] grad: npu device侧的aclTensor，池化输出的梯度，数据类型支持FLOAT32，FLOAT16，
     * 支持非连续的Tensor，数据格式支持ND。
     * @param [in] x: npu device侧的aclTensor，原始输入特征图，数据类型支持FLOAT32，FLOAT16，
     * 支持非连续的Tensor，数据格式支持ND。
     * @param [in] rois: npu device侧的aclTensor，ROI区域坐标，数据类型支持FLOAT32，FLOAT16，
     * 支持非连续的Tensor，数据格式支持ND。
     * @param [in] roi_actual_num: npu device侧的aclTensor，每个batch中实际的ROI数量，可选参数，可为nullptr，
     * 数据类型支持INT32，支持非连续的Tensor，数据格式支持ND。
     * @param [in] argmax: npu device侧的aclTensor，最大值所在位置的索引，数据类型为INT32，
     * 支持非连续的Tensor，数据格式支持ND。
     * @param [in] pooled_h: host侧的int32_t类型，池化后的高度，必须大于0。
     * @param [in] pooled_w: host侧的int32_t类型，池化后的宽度，必须大于0。
     * @param [in] spatial_scale_h: host侧的float类型，高度方向的缩放因子。
     * @param [in] spatial_scale_w: host侧的float类型，宽度方向的缩放因子。
     * @param [in] pool_channel: host侧的int32_t类型，池化的通道数，必须等于输入特征图的通道数。
     * @param [out] y: npu device侧的aclTensor，输入特征图的梯度，数据类型支持FLOAT32，FLOAT16，
     * 数据类型需要与grad保持一致。
     * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
     * @param [out] executor: 返回op执行器，包含算子计算流程。
     * @return aclnnStatus: 返回状态码。
     */
    ACLNN_API aclnnStatus aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize(
        const aclTensor *grad, const aclTensor *x, const aclTensor *rois, const aclTensor *roi_actual_num,
        const aclTensor *argmax, int32_t pooled_h, int32_t pooled_w, float spatial_scale_h, float spatial_scale_w,
        int32_t pool_channel, aclTensor *y, uint64_t *workspaceSize, aclOpExecutor **executor);

    /**
     * @brief aclnnRoiPoolingGradWithArgMax的第二段接口，用于执行计算。
     * @param [in] workspace: 在npu device侧申请的workspace内存起址。
     * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize获取。
     * @param [in] exector: op执行器，包含了算子计算流程。
     * @param [in] stream: acl stream流。
     * @return aclnnStatus: 返回状态码
     */
    ACLNN_API aclnnStatus aclnnRoiPoolingGradWithArgMax(void *workspace, uint64_t workspaceSize,
                                                          aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_ROI_POOLING_GRAD_WITH_ARG_MAX_H_
