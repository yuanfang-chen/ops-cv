/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file col2im_tiling_arch35.h
 * \brief
 */

#ifndef COL2IM_TILING_ARCH35_H
#define COL2IM_TILING_ARCH35_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(Col2imTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalLength)
TILING_DATA_FIELD_DEF(int64_t, outputSizeH)
TILING_DATA_FIELD_DEF(int64_t, outputSizeW)
TILING_DATA_FIELD_DEF(int64_t, kernelSizeH)
TILING_DATA_FIELD_DEF(int64_t, kernelSizeW)
TILING_DATA_FIELD_DEF(int64_t, dilationH)
TILING_DATA_FIELD_DEF(int64_t, dilationW)
TILING_DATA_FIELD_DEF(int64_t, paddingH)
TILING_DATA_FIELD_DEF(int64_t, paddingW)
TILING_DATA_FIELD_DEF(int64_t, strideH)
TILING_DATA_FIELD_DEF(int64_t, strideW)
TILING_DATA_FIELD_DEF(int64_t, colH)
TILING_DATA_FIELD_DEF(int64_t, colW)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(Col2im, Col2imTilingData)

struct Col2imCompileInfo {};

class Col2imTiling {
public:
    explicit Col2imTiling(gert::TilingContext *context_) : context(context_){};
    virtual ~Col2imTiling() = default;
    ge::graphStatus DoTiling();
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetInputTensorInfo();
    ge::graphStatus SetAttrParams();
    ge::graphStatus Tiling4Block();
    uint64_t GetTilingKey();
    bool GetDataTypeKey(ge::DataType dataType);

    void PrintInfo();
    void SetTilingKey();
    void SetTilingData();

private:
    Col2imTilingData tiling;
    gert::TilingContext *context = nullptr;

    int64_t usrWorkspaceSize = 1;
    int64_t dataTypeTilingKey = 0;
    uint64_t tilingKey_{ 0 };
    int64_t totalCoreNum = 1;
    ge::DataType gardInDType = ge::DT_UNDEFINED;

    int64_t totalLength = 1;
    int64_t outputSizeH = 1;
    int64_t outputSizeW = 1;
    int64_t kernelSizeH = 1;
    int64_t kernelSizeW = 1;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t paddingH = 1;
    int64_t paddingW = 1;
    int64_t strideH = 1;
    int64_t strideW = 1;
    int64_t colH = 1;
    int64_t colW = 1;

};
} // namespace optiling
#endif
