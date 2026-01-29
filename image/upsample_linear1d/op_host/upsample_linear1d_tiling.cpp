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
 * \file upsample_linear1d_tiling.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "upsample_linear1d_tiling.h"

namespace optiling {
constexpr uint32_t BEST_PERFORMANCE_SIZE_128 = 128;

constexpr float HALF_NUM = 0.5;

constexpr int8_t SHAPE_SIZE = 4;
constexpr int8_t N_INDEX = 0;
constexpr int8_t C_INDEX = 1;
constexpr int8_t H_INDEX = 2;
constexpr int8_t W_INDEX = 3;

constexpr int8_t DIM_ZERO = 0;
constexpr int8_t DIM_ONE = 1;
constexpr int8_t DIM_TWO = 2;
constexpr int8_t DIM_THREE = 3;

constexpr uint32_t ALIGN_CORNERS_ATTR = 0;
constexpr uint32_t SCALES_ATTR = 1;

constexpr uint64_t DATE_TYPE_FLOAT16 = 1;
constexpr uint64_t DATE_TYPE_FLOAT = 2;
constexpr uint64_t DATE_TYPE_HALF = 3;
constexpr uint32_t BYTE_LEN_4 = 4;
constexpr uint32_t BYTE_LEN_2 = 2;

constexpr uint64_t WORK_SPACE_SIZE = 32 * 1024 * 1024;
constexpr uint32_t ADDR_ALIGN_SIZE = 512;

constexpr float MAX_SUPPORT_SHRINK_SCALE = 50.0f;

constexpr int64_t max_interp_size = 2;
constexpr int64_t max_interp_size_10 = 10;

class UpsampleLinear1dTiling {
public:
    explicit UpsampleLinear1dTiling(gert::TilingContext *context) : tilingContext(context){};
    ge::graphStatus RunBigKernelTiling(const uint8_t modeNum);

private:
    void setScale();
    void get_scale_from_out();
    inline float compute_scale_value(
        const int64_t input_size, const int64_t output_size, const bool align_corner, const float scale) const;
    bool getWorkSpace(const uint32_t needCoreNum);
    void getShapes();
    void setSlideSize(const uint32_t coreNumPlatFormInfo);
    uint8_t GetDataTypeSize() const;
    uint64_t GetDataTypeVal() const;
    uint32_t GetNeedCoreNum(const uint32_t coreNumPlatform, int64_t slide_h, int64_t slide_w);
    void FillTilingData();
    inline bool CheckScales(const gert::TilingContext* context, const float scales_w, const float scales_h) const;
    inline int64_t getSingleCoreK(const int64_t slideSize, const float scale, const bool alignCorners) const;
    template <typename T1, typename T2>
    inline T1 CeilA2B(T1 a, T2 b) const;
    template <typename T1>
    inline int32_t Ceil(T1 x) const;

private:
    int64_t slide_size_w{128};
    int64_t slide_size_h{128};
    UpsampleBilinear2dTilingData tilingData;
    gert::TilingContext* tilingContext = nullptr;
    ge::DataType dataType = ge::DT_UNDEFINED;
    uint16_t dataTypeSize{4};
    gert::Shape input_shape;
    gert::Shape output_shape;
    const bool* align_corners{nullptr};
    float scale_h = 0.0f;
    float scale_w = 0.0f;
    float realScale_h{0.0f};
    float realScale_w{0.0f};
    int64_t output_shapes[4] = {0};
    int64_t input_shapes[4] = {0};
    int64_t singleCoreK_w = 0;
    int64_t singleCoreK_h = 0;
    uint32_t coreNumPlatForm = 20;
};

void UpsampleLinear1dTiling::setScale()
{
    realScale_h = compute_scale_value(input_shapes[H_INDEX], output_shapes[H_INDEX], *align_corners, scale_h);
    realScale_w = compute_scale_value(input_shapes[W_INDEX], output_shapes[W_INDEX], *align_corners, scale_w);
    tilingData.set_scale_h(realScale_h);
    tilingData.set_scale_w(realScale_w);
}

void UpsampleLinear1dTiling::get_scale_from_out()
{
    const gert::RuntimeAttrs* attrs = tilingContext->GetAttrs();
    align_corners = attrs->GetAttrPointer<bool>(ALIGN_CORNERS_ATTR);
    const gert::ContinuousVector* scalesAttr = attrs->GetAttrPointer<gert::ContinuousVector>(SCALES_ATTR);
    const float* scalesArray = reinterpret_cast<const float*>(scalesAttr->GetData());
    scale_h = scalesArray[DIM_ZERO];
    scale_w = scalesArray[DIM_ONE];
}

inline float UpsampleLinear1dTiling::compute_scale_value(
    const int64_t input_size, const int64_t output_size, const bool align_corner, const float scale) const
{
    if (output_size == input_size) {
        return static_cast<float>(1);
    }
    if (align_corner) {
        if (output_size > 1) {
            return static_cast<float>(input_size - 1) / (output_size - 1);
        } else {
            return static_cast<float>(0);
        }
    } else {
        return (scale > 0) ? static_cast<float>(scale) : (static_cast<float>(input_size) / output_size);
    }
}

inline bool UpsampleLinear1dTiling::CheckScales(
    const gert::TilingContext* context, const float scales_w, const float scales_h) const
{
    // // 2D限制50倍
    // OP_CHECK_IF(
    //     (scales_h > MAX_SUPPORT_SHRINK_SCALE || scales_w > MAX_SUPPORT_SHRINK_SCALE),
    //     OP_LOGE(
    //         context->GetNodeName(), "Scales should not exceed 50, but got scale (scales_w: %f, scales_h: %f) ",
    //         scales_w, scales_h),
    //     return false);
    return true;
}

void UpsampleLinear1dTiling::setSlideSize(const uint32_t coreNumPlatFormInfo)
{
    slide_size_w = BEST_PERFORMANCE_SIZE_128;
    slide_size_h = BEST_PERFORMANCE_SIZE_128;
    tilingData.set_slide_size_w(slide_size_w);
    tilingData.set_slide_size_h(slide_size_h);
}

inline bool FloatEqual(const float a, const float b)
{
    const float closeTo0 = float(1e-6);
    if (a > b) {
        return a - b < closeTo0;
    } else {
        return b - a < closeTo0;
    }
};

ge::graphStatus UpsampleLinear1dTiling::RunBigKernelTiling()
{
    auto srcTensor = tilingContext->GetInputTensor(0);
    if (srcTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }
    get_scale_from_out();

    auto temp = tilingContext->GetInputDesc(0);
    if (temp == nullptr) {
        return ge::GRAPH_FAILED;
    }

    ge::DataType srcDtype = ge::DT_UNDEFINED;
    srcDtype = temp->GetDataType();

    // Determine whether all data types are consistent.
    if (dataType == ge::DT_UNDEFINED) {
        dataType = srcDtype;
        dataTypeSize = GetDataTypeSize();
    } else if (srcDtype != dataType) {
        return ge::GRAPH_FAILED;
    }
    auto src_shape = tilingContext->GetInputShape(0);
    auto dst_shape = tilingContext->GetOutputShape(0);

    input_shape = src_shape->GetOriginShape();
    output_shape = dst_shape->GetOriginShape();

    auto compileInfo = reinterpret_cast<const UpsampleBilinear2dCompileInfo*>(tilingContext->GetCompileInfo());
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint32_t coreNumPlatFormInfo = compileInfo->coreNum;
    if (coreNumPlatFormInfo < 1) {
        return ge::GRAPH_FAILED;
    }
    tilingContext->SetTilingKey(1);

    tilingData.set_align_corners(*align_corners);
    getShapes();
    setScale();
    if (!CheckScales(tilingContext, realScale_w, realScale_h)) {
        return ge::GRAPH_FAILED;
    }

    setSlideSize(coreNumPlatFormInfo);

    uint32_t needCoreNum = GetNeedCoreNum(coreNumPlatFormInfo, slide_size_h, slide_size_w);
    needCoreNum = needCoreNum < 1 ? 1 : needCoreNum;
    if (!getWorkSpace(needCoreNum)) {
        return ge::GRAPH_FAILED;
    }
    tilingContext->SetBlockDim(needCoreNum);
    FillTilingData();
    return ge::GRAPH_SUCCESS;
}

bool UpsampleLinear1dTiling::getWorkSpace(const uint32_t needCoreNum)
{
    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return false;
    }

    int64_t kMinValue = getSingleCoreK(0, realScale_w, *align_corners);
    int64_t kMaxValue = getSingleCoreK(slide_size_w, realScale_w, *align_corners);
    singleCoreK_w = kMaxValue - kMinValue + Ceil(max_interp_size_10);
    if (singleCoreK_w > input_shapes[W_INDEX]) {
        singleCoreK_w = input_shapes[W_INDEX];
    }
    singleCoreK_h = Ceil(slide_size_h * realScale_h) + Ceil(max_interp_size);
    if (singleCoreK_h > input_shapes[H_INDEX]) {
        singleCoreK_h = input_shapes[H_INDEX];
    }

    // 中间tensor 都会cast成fp32计算
    uint64_t intermediate_matrix_size = output_shapes[0] * output_shapes[1] * singleCoreK_h * slide_size_w * BYTE_LEN_4;
    intermediate_matrix_size = (intermediate_matrix_size + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;
    // 系数矩阵 都会cast成fp32计算
    int64_t singleCoreK = std::max(singleCoreK_w, singleCoreK_h);
    int64_t slide_size = std::max(slide_size_w, slide_size_h);
    uint32_t radio_matrix_size = slide_size * singleCoreK * BYTE_LEN_4;
    radio_matrix_size = (radio_matrix_size + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;
    // 输入和输出的cast空间申请
    uint64_t cast_matrix_size = 0;
    if (dataType != ge::DT_FLOAT) {
        cast_matrix_size = input_shapes[0] * input_shapes[1] *
                           std::max(singleCoreK_h * singleCoreK_w, slide_size_h * slide_size_w) * BYTE_LEN_4;
        cast_matrix_size = (cast_matrix_size + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;
    }

    workspaces[0] = (cast_matrix_size + intermediate_matrix_size + radio_matrix_size) * needCoreNum + WORK_SPACE_SIZE;

    tilingData.set_radio_matrix_size(radio_matrix_size);
    tilingData.set_radio_matrix_size_w(slide_size_w * singleCoreK_w);
    tilingData.set_radio_matrix_size_h(slide_size_h * singleCoreK_h);
    tilingData.set_intermediate_matrix_size(intermediate_matrix_size);
    tilingData.set_cast_matrix_size(cast_matrix_size);
    return true;
}

void UpsampleLinear1dTiling::getShapes()
{
    for (int8_t i = 0; i < SHAPE_SIZE; i++) {
        input_shapes[i] = input_shape.GetDim(i);
        output_shapes[i] = input_shape.GetDim(i);
        if (i > C_INDEX) {
            output_shapes[i] = output_shape.GetDim(i);
        }
    }

    tilingData.set_input_shapes(input_shapes);
    tilingData.set_output_shapes(output_shapes);
}

template <typename T1, typename T2>
inline auto UpsampleLinear1dTiling::CeilA2B(T1 a, T2 b) const -> T1
{
    if (b != 0) {
        return (a + b - 1) / b;
    } else {
        return a;
    }
}

template <typename T1>
inline int32_t UpsampleLinear1dTiling::Ceil(T1 x) const
{
    int32_t floor_x = int32_t(x);
    if (x == static_cast<T1>(floor_x)) {
        return floor_x;
    }
    return floor_x + 1;
}

inline int64_t UpsampleLinear1dTiling::getSingleCoreK(
    const int64_t slideSize, const float scale, const bool alignCorners) const
{
    float rel_idx = 0;
    float calNum = std::max(0.0f, static_cast<float>(slideSize - 1));
    if (alignCorners) {
        rel_idx = scale * calNum;
    } else {
        rel_idx = std::max(static_cast<float>((calNum + HALF_NUM) * scale - HALF_NUM), static_cast<float>(0.0));
    }
    int64_t floor_rel_idx = int32_t(rel_idx);
    return floor_rel_idx;
};

uint8_t UpsampleLinear1dTiling::GetDataTypeSize() const
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return BYTE_LEN_4;
        case ge::DT_FLOAT16:
            return BYTE_LEN_2;
        case ge::DT_BF16:
            return BYTE_LEN_2;
        default:
            return BYTE_LEN_4;
    }
}

uint64_t UpsampleLinear1dTiling::GetDataTypeVal() const
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return DATE_TYPE_FLOAT;
        case ge::DT_FLOAT16:
            return DATE_TYPE_FLOAT16;
        case ge::DT_BF16:
            return DATE_TYPE_HALF;
        default:
            return 0;
    }
}

uint32_t UpsampleLinear1dTiling::GetNeedCoreNum(const uint32_t coreNumPlatform, int64_t slide_h, int64_t slide_w)
{
    int64_t taskNumW = CeilA2B(output_shapes[3], slide_w);
    int64_t taskNumH = CeilA2B(output_shapes[2], slide_h);
    int64_t eachCoreTaskNum = coreNumPlatform > 0 ? taskNumW * taskNumH / coreNumPlatform : 0;
    int64_t remainder = coreNumPlatform > 0 ? taskNumW * taskNumH % coreNumPlatform : 0;

    int64_t needCoreNum = 0;
    if (eachCoreTaskNum > 0) {
        needCoreNum = coreNumPlatform;
    } else if (remainder != 0) {
        needCoreNum = remainder;
    }

    tilingData.set_eachCoreTaskNum(eachCoreTaskNum);
    tilingData.set_taskRemainderNum(remainder);
    tilingData.set_taskNumW(taskNumW);
    tilingData.set_taskNumH(taskNumH);
    tilingData.set_need_core_num(needCoreNum);

    return needCoreNum;
}

void UpsampleLinear1dTiling::FillTilingData()
{
    tilingData.set_dataType(GetDataTypeVal());
    tilingData.SaveToBuffer(
        tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
}

static ge::graphStatus tiling4UpsampleLinear1dTiling(gert::TilingContext *context)
{
    std::cout << "恭喜，现在是自定义tiling 1d阶段" << std::endl;
    UpsampleLinear1dTiling tilingObject(context);
    return tilingObject.RunBigKernelTiling();
}

static ge::graphStatus tiling4UpsampleBilinear2dTiling(gert::TilingContext *context)
{
    std::cout << "恭喜，现在是自定义tiling 2d阶段" << std::endl;
    UpsampleLinear1dTiling tilingObject(context);
    return tilingObject.RunBigKernelTiling();
}

static ge::graphStatus tilingPrepareTiling(gert::TilingParseContext *context)
{
    auto compileInfo = context->GetCompiledInfo<UpsampleLinear1dCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAic();

    OP_CHECK_IF(compileInfo->coreNum <= 0,
        OP_LOGE(
            context->GetNodeName(), "UpsampleLinear1d GetHardwareInfo Failed, vectorCoreNum:%u", compileInfo->coreNum),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(UpsampleLinear1d)
    .Tiling(tiling4UpsampleLinear1dTiling)
    .TilingParse<UpsampleLinear1dCompileInfo>(tilingPrepareTiling);

IMPL_OP_OPTILING(UpsampleBilinear2d)
    .Tiling(tiling4UpsampleBilinear2dTiling)
    .TilingParse<UpsampleLinear1dCompileInfo>(tilingPrepareTiling);
}  // namespace optiling
