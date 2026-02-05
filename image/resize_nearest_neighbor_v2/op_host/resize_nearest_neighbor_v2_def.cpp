/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file resize_nearest_neighbor_v2.cpp
 * \brief resize_nearest_neighbor_v2
 */
#include "register/op_def_registry.h"

namespace ops {
static const std::vector<ge::DataType> valueDataType = {
    ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16
};

static const std::vector<ge::DataType> sizeDataType = {
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
    ge::DT_INT32, ge::DT_INT32, ge::DT_INT32
};

static const std::vector<ge::Format> resizeNearestNeighborV2Format = {
    ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW,
    ge::FORMAT_NHWC, ge::FORMAT_NHWC, ge::FORMAT_NHWC,
};

static const std::vector<ge::Format> sizeFormat = {
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
    ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND
};

class ResizeNearestNeighborV2 : public OpDef {
 public:
  explicit ResizeNearestNeighborV2(const char* name) : OpDef(name)
  {
    this->Input("x")
        .ParamType(REQUIRED)
        .DataType(valueDataType)
        .Format(resizeNearestNeighborV2Format)
        .UnknownShapeFormat(resizeNearestNeighborV2Format);
    this->Input("size")
        .ParamType(REQUIRED)
        .ValueDepend(OPTIONAL)
        .DataType(sizeDataType)
        .Format(sizeFormat)
        .UnknownShapeFormat(sizeFormat);
    this->Output("y")
        .ParamType(REQUIRED)
        .DataType(valueDataType)
        .Format(resizeNearestNeighborV2Format)
        .UnknownShapeFormat(resizeNearestNeighborV2Format);

    this->Attr("align_corners").AttrType(OPTIONAL).Bool(false);
    this->Attr("half_pixel_centers").AttrType(OPTIONAL).Bool(false);
    this->Attr("scales").AttrType(OPTIONAL).ListFloat({0.0f, 0.0f});

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .ExtendCfgInfo("opFile.value", "resize_nearest_neighbor_v2_apt");
    this->AICore().AddConfig("ascend950", aicoreConfig);
    this->AICore().AddConfig("mc62cm12a", aicoreConfig);
  }
};

OP_ADD(ResizeNearestNeighborV2);
}
