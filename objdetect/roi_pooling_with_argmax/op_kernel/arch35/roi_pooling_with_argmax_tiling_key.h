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
 * \file roi_pooling_with_argmax_tiling_key.h
 * \brief Ascend950(arch35) roi_pooling_with_argmax tiling key
 */

#ifndef CANN_ROI_POOLING_WITH_ARGMAX_ARCH35_TILING_KEY_H
#define CANN_ROI_POOLING_WITH_ARGMAX_ARCH35_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

/* SIMT 分支，argmax 索引为 int32；格式统一按 ND，不区分 NCHW/NHWC */
#define TPL_SCH_MODE_SIMT_INT32 0

#define ROI_POOLING_WITH_ARGMAX_TPL_KEY_DECL() \
    ASCENDC_TPL_UINT_DECL(schId, 1, ASCENDC_TPL_UI_LIST, TPL_SCH_MODE_SIMT_INT32)

#define ROI_POOLING_WITH_ARGMAX_TPL_KEY_SEL() \
    ASCENDC_TPL_UINT_SEL(schId, ASCENDC_TPL_UI_LIST, TPL_SCH_MODE_SIMT_INT32)

ASCENDC_TPL_ARGS_DECL(RoiPoolingWithArgmax, ROI_POOLING_WITH_ARGMAX_TPL_KEY_DECL());
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ROI_POOLING_WITH_ARGMAX_TPL_KEY_SEL()));

#endif  // CANN_ROI_POOLING_WITH_ARGMAX_ARCH35_TILING_KEY_H
