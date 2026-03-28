/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file non_max_suppression_v3_aicpu_def.cpp
 * \brief non_max_suppression_v3 def
 */

#include "register/op_def_registry.h"

namespace ops {
static const std::string DEFAULT_WORKSPACE_SIZE = "100"; // 记录AICPU算子日志信息内存大小，单位 KB
static const std::string CV_AICPU_KERNEL_SO = "libcv_aicpu_kernels.so";
static const std::string OP_INFO_WORKSPACESIZE = "opInfo.workspaceSize";

class NonMaxSuppressionV3 : public OpDef {
public:
    explicit NonMaxSuppressionV3(const char* name) : OpDef(name)
    {
        this->Input("boxes").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Input("scores").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Input("max_output_size").DataType({ge::DT_INT32});
        this->Input("iou_threshold").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Input("score_threshold").DataType({ge::DT_FLOAT, ge::DT_FLOAT16});
        this->Output("output0").DataType({ge::DT_INT32});

        this->Attr("offset").AttrType(OPTIONAL).Int(0);

        this->AICPU().OpKernelLib("CUSTAICPUKernel");
        this->AICPU().KernelSo(CV_AICPU_KERNEL_SO.c_str());
        this->AICPU().UserDefined(true);
        this->AICPU().ExtendCfgInfo(OP_INFO_WORKSPACESIZE.c_str(), DEFAULT_WORKSPACE_SIZE.c_str());
    }
};

OP_ADD(NonMaxSuppressionV3);
} // namespace ops
