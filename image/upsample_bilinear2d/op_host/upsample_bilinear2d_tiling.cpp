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
 * \file upsample_bilinear2d_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "tiling/tiling_api.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "upsample_bilinear2d_tiling.h"

namespace optiling {
constexpr uint32_t BEST_PERFORMANCE_SIZE_16 = 16;
constexpr uint32_t BEST_PERFORMANCE_SIZE_32 = 32;
constexpr uint32_t BEST_PERFORMANCE_SIZE_48 = 48;
constexpr uint32_t BEST_PERFORMANCE_SIZE_64 = 64;
constexpr uint32_t BEST_PERFORMANCE_SIZE_128 = 128;

constexpr uint32_t BEST_PERFORMANCE_SCALE_BELOW_50 = 50;
constexpr uint32_t BEST_PERFORMANCE_SCALE_BELOW_20 = 20;
constexpr uint32_t BEST_PERFORMANCE_SCALE_BELOW_8 = 8;
constexpr uint32_t BEST_PERFORMANCE_SCALE_BELOW_5 = 5;
constexpr uint32_t BEST_PERFORMANCE_SCALE_BELOW_1 = 1;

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

constexpr uint64_t DATE_TYPE_HALF = 1;
constexpr uint64_t DATE_TYPE_FLOAT = 2;
constexpr uint64_t DATE_TYPE_BFLOAT16 = 3;

constexpr uint32_t BYTE_LEN_4 = 4;
constexpr uint32_t BYTE_LEN_2 = 2;

constexpr uint64_t WORK_SPACE_SIZE = 52 * 1024 * 1024;
constexpr uint32_t ADDR_ALIGN_SIZE = 512;

constexpr float MAX_SUPPORT_SHRINK_SCALE = 50.0f;

constexpr int64_t max_interp_size = 2;

class UpsampleBilinear2dTiling {
public:
    explicit UpsampleBilinear2dTiling(gert::TilingContext* context) : tilingContext(context){};
    ge::graphStatus RunBigKernelTiling();

private:
    void getScale();
    void getShapes();
    void setSlideSize(const uint32_t coreNumPlatFormInfo);
    inline int64_t calculateSlideSize(const uint32_t coreNumPlatFormInfo, uint8_t direction);
    inline int64_t getSlideSizeByScale(const uint32_t coreNumPlatFormInfo, uint8_t direction, float realScale);
    uint8_t GetDataTypeSize() const;
    uint64_t GetDataTypeVal() const;
    bool getWorkSpace(const uint32_t coreNumPlatform, const uint32_t needCoreNum);
    uint32_t GetNeedCoreNum(const uint32_t coreNumPlatform, int64_t slide_h, int64_t slide_w);

    inline float computeScaleValue(
        const int64_t input_size, const int64_t output_size, const bool align_corner, const float scale) const;
    inline int64_t getSingleCoreK(const int64_t slideSize, const float scale, const bool alignCorners) const;
    inline int64_t getSlideSizeByScale(float real_scale);

    void FillTilingData();

    template <typename T1, typename T2>
    inline T1 CeilA2B(T1 m, T2 n) const;

    template <typename T1>
    inline int32_t Ceil(T1 x) const;

private:
    int64_t slide_size_w{BEST_PERFORMANCE_SIZE_32};
    int64_t slide_size_h{BEST_PERFORMANCE_SIZE_32};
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

    TCubeTiling matmulTiling_w;
    TCubeTiling matmulTiling_h;

    ge::DataType dataType = ge::DT_UNDEFINED;
    uint32_t coreNumPlatForm = 20;
    UpsampleBilinear2dTilingData tilingData;
    gert::TilingContext* tilingContext = nullptr;
};

template <typename T1, typename T2>
inline auto UpsampleBilinear2dTiling::CeilA2B(T1 a, T2 b) const -> T1
{
    if (b != 0) {
        return (a + b - 1) / b;
    } else {
        return a;
    }
}

template <typename T1>
inline int32_t UpsampleBilinear2dTiling::Ceil(T1 x) const
{
    int32_t floor_x = int32_t(x);
    if (x == static_cast<T1>(floor_x)) {
        return floor_x;
    }
    return floor_x + 1;
}

uint8_t UpsampleBilinear2dTiling::GetDataTypeSize() const
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            return BYTE_LEN_2;
        case ge::DT_FLOAT:
            return BYTE_LEN_4;
        case ge::DT_BF16:
            return BYTE_LEN_2;
        default:
            return BYTE_LEN_4;
    }
}

uint64_t UpsampleBilinear2dTiling::GetDataTypeVal() const
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            return DATE_TYPE_HALF;
        case ge::DT_FLOAT:
            return DATE_TYPE_FLOAT;
        case ge::DT_BF16:
            return DATE_TYPE_BFLOAT16;
        default:
            return 0;
    }
}

inline int64_t UpsampleBilinear2dTiling::getSingleCoreK(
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

inline float UpsampleBilinear2dTiling::computeScaleValue(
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
        return (scale > 0) ? static_cast<float>(scale) :
                             static_cast<float>(input_size) / static_cast<float>(output_size);
    }
}

void UpsampleBilinear2dTiling::getScale()
{
    // get scale and align_corners info from out
    const gert::RuntimeAttrs* attrs = tilingContext->GetAttrs();
    align_corners = attrs->GetAttrPointer<bool>(ALIGN_CORNERS_ATTR);
    tilingData.set_align_corners(*align_corners);
    const gert::ContinuousVector* scalesAttr = attrs->GetAttrPointer<gert::ContinuousVector>(SCALES_ATTR);
    const float* scalesArray = reinterpret_cast<const float*>(scalesAttr->GetData());
    scale_h = scalesArray[DIM_ZERO];
    scale_w = scalesArray[DIM_ONE];

    // cal real scale
    realScale_h = computeScaleValue(input_shapes[H_INDEX], output_shapes[H_INDEX], *align_corners, scale_h);
    realScale_w = computeScaleValue(input_shapes[W_INDEX], output_shapes[W_INDEX], *align_corners, scale_w);
    tilingData.set_scale_h(realScale_h);
    tilingData.set_scale_w(realScale_w);
}

void UpsampleBilinear2dTiling::getShapes()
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

inline int64_t UpsampleBilinear2dTiling::getSlideSizeByScale(float real_scale)
{
    if (real_scale <= BEST_PERFORMANCE_SCALE_BELOW_1) {
        // 128 * 128 * 4 --- 64KB w最长128  0.5KB  （67.5KB）  128 * 128 + 128 * 128 * 2 0.19MB
        return static_cast<int64_t>(BEST_PERFORMANCE_SIZE_128);
    } else if (real_scale <= BEST_PERFORMANCE_SCALE_BELOW_5) {
        // 64 * 64 * 5 --- 80KB w最长320  1.25KB （30.75KB） 320 * 320 + 64 * 320 * 2  0.56MB
        return static_cast<int64_t>(BEST_PERFORMANCE_SIZE_64);
    } else if (real_scale <= BEST_PERFORMANCE_SCALE_BELOW_8) {
        // 48 * 48 * 8 --- 72KB w最长384  1.5KB  （46.5KB）    384 * 384 + 48 * 384 * 2 0.71mb
        return static_cast<int64_t>(BEST_PERFORMANCE_SIZE_48);
    } else if (real_scale <= BEST_PERFORMANCE_SCALE_BELOW_20) {
        // 32 * 32 * 20 --- 80KB w最长640  2.5KB  (29.5KB)   640 * 640 + 32 * 640 * 2 1.72MB
        return static_cast<int64_t>(BEST_PERFORMANCE_SIZE_32);
    } else {
        // 16 * 16 * 50 --- 50KB w最长800  3.125KB (88.8KB) 800 * 800 + 16 * 800 * 2  2.54MB
        return static_cast<int64_t>(BEST_PERFORMANCE_SIZE_16);
    }
}

void UpsampleBilinear2dTiling::getTCubeTiling()
{
    auto mmDataType = static_cast<matmul_tiling::DataType>(ge::DT_FLOAT);
    matmul_tiling::MatmulApiTiling mmTiling_w;
    mmTiling_w.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, false);
    mmTiling_w.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, false);
    mmTiling_w.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
    mmTiling_w.SetOrgShape(input_shapes[H_INDEX], output_shapes[W_INDEX], input_shapes[W_INDEX]);
    mmTiling_w.SetShape(singleCoreK_h, slide_size_w, singleCoreK_w);

    matmul_tiling::MatmulApiTiling mmTiling_h;
    mmTiling_h.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, false);
    mmTiling_h.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType, false);
    mmTiling_h.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDataType);
    mmTiling_h.SetOrgShape(output_shapes[H_INDEX], output_shapes[W_INDEX], input_shapes[H_INDEX]);
    mmTiling_h.SetShape(slide_size_h, singleCoreK_w, singleCoreK_h);

    if (mmTiling_h.GetTiling(tilingData.matmulTiling_h) == -1 ||
        mmTiling_w.GetTiling(tilingData.matmulTiling_w) == -1) {
        return;
    }
}

bool UpsampleBilinear2dTiling::getWorkSpace(const uint32_t coreNumPlatform, const uint32_t needCoreNum)
{
    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return false;
    }

    // 系数矩阵
    uint32_t radio_matrix_size = std::max(slide_size_w * singleCoreK_w, slide_size_h * singleCoreK_h) * BYTE_LEN_4;
    radio_matrix_size = (radio_matrix_size + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

    uint32_t radio_matrix_size_w = slide_size_w * singleCoreK_w * BYTE_LEN_4;
    radio_matrix_size_w = (radio_matrix_size_w + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

    uint32_t radio_matrix_size_h = slide_size_h * singleCoreK_h * BYTE_LEN_4;
    radio_matrix_size_h = (radio_matrix_size + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

    uint64_t cast_matrix_size = 0;
    if (dataType != ge::DT_FLOAT) {
        cast_matrix_size = std::max(singleCoreK_h * singleCoreK_w, slide_size_h * slide_size_w) * BYTE_LEN_4 ;
    }
    uint64_t intermediate_matrix_size = singleCoreK_h * slide_size_w * BYTE_LEN_4;

    int64_t aveBatch = 
        WORK_SPACE_SIZE / ((cast_matrix_size + intermediate_matrix_size + radio_matrix_size_w + radio_matrix_size_h) * needCoreNum);
    aveBatch = std::min(output_shapes[0] * output_shapes[1], aveBatch);

    if(needCoreNum == coreNumPlatform){
        aveBatch = std::min(output_shapes[0] * output_shapes[1], aveBatch);
    } else {
        aveBatch = std::min(tilingData.get_tailAvergingBatch(), aveBatch);
    }

    aveBatch = (aveBatch == 0) ? 1 : aveBatch;

    intermediate_matrix_size = 
        (intermediate_matrix_size * aveBatch + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;
    cast_matrix_size = (cast_matrix_size * aveBatch + ADDR_ALIGN_SIZE - 1) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;
    workspaces[0] =
        (cast_matrix_size + intermediate_matrix_size + radio_matrix_size_w + radio_matrix_size_h) * needCoreNum +
        WORK_SPACE_SIZE;

    tilingData.set_radio_matrix_size(radio_matrix_size);
    tilingData.set_radio_matrix_size_w(radio_matrix_size_w);
    tilingData.set_radio_matrix_size_h(radio_matrix_size_h);
    tilingData.set_aveBatch(aveBatch);
    tilingData.set_cast_matrix_size(cast_matrix_size);
    tilingData.set_intermediate_matrix_size(intermediate_matrix_size);
    return true;
}

uint32_t UpsampleBilinear2dTiling::GetNeedCoreNum(const uint32_t coreNumPlatform, int64_t slide_h, int64_t slide_w)
{
    int64_t taskNumW = CeilA2B(output_shapes[3], slide_w);
    int64_t taskNumH = CeilA2B(output_shapes[2], slide_h);
    int64_t eachCoreTaskNum = coreNumPlatform > 0 ? taskNumW * taskNumH / coreNumPlatform : 0;
    int64_t remainder = coreNumPlatform > 0 ? taskNumW * taskNumH % coreNumPlatform : 0;

    int64_t batchNum = input_shapes[0] * input_shapes[1];
    int64_t groupCoreNum = coreNumPlatform;
    int64_t tailAvergingBatch = 1;

    if (remainder != 0) {
        // 获取最小分行数
        int64_t minAvergingRows = 1;
        // 按照剩余尾块数给核分组，然后每组核再均分行数
        groupCoreNum = coreNumPlatform / remainder;
        tailAvergingBatch = std::max(CeilA2B(batchNum, groupCoreNum), minAvergingRows);
        groupCoreNum = std::min(groupCoreNum, CeilA2B(batchNum, tailAvergingBatch));
    }
    int64_t needCoreNum = 0;

    if (eachCoreTaskNum > 0) {
        needCoreNum = coreNumPlatform;
    } else if (remainder != 0) {
        for (uint32_t coreIndex = 0; coreIndex < coreNumPlatform; coreIndex++) {
            groupCoreNum = groupCoreNum == 0 ? 1 : groupCoreNum;
            // 尾块处理
            int64_t groupIndex = coreIndex / groupCoreNum;
            if (groupIndex < remainder) {
                needCoreNum++;
            }
        }
    }

    tilingData.set_eachCoreTaskNum(eachCoreTaskNum);
    tilingData.set_taskRemainderNum(remainder);
    tilingData.set_taskNumW(taskNumW);
    tilingData.set_taskNumH(taskNumH);
    tilingData.set_need_core_num(needCoreNum);
    tilingData.set_groupCoreNum(groupCoreNum);
    tilingData.set_tailAvergingBatch(tailAvergingBatch);

    return needCoreNum;
}

ge::graphStatus UpsampleBilinear2dTiling::RunBigKernelTiling()
{
    auto srcTensor = tilingContext->GetInputTensor(0);
    if (srcTensor == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto temp = tilingContext->GetInputDesc(0);
    if (temp == nullptr) {
        return ge::GRAPH_FAILED;
    }

    ge::DataType srcDtype = ge::DT_UNDEFINED;
    srcDtype = temp->GetDataType();
    // Determine whether all data types are consistent.
    if (dataType == ge::DT_UNDEFINED) {
        dataType = srcDtype;
    } else if (srcDtype != dataType) {
        return ge::GRAPH_FAILED;
    }
    tilingData.set_dataType(GetDataTypeVal());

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

    getShapes();
    getScale();

    // 2D限制50倍
    OP_CHECK_IF(
        (realScale_h > MAX_SUPPORT_SHRINK_SCALE || realScale_w > MAX_SUPPORT_SHRINK_SCALE),
        OP_LOGE(
            tilingContext->GetNodeName(), "Scales should not exceed 50, but got scale (scales_w: %f, scales_h: %f) ",
            realScale_w, realScale_h),
        return ge::GRAPH_FAILED);

    slide_size_w = getSlideSizeByScale(realScale_w);

    int64_t kMinValue = getSingleCoreK(0, realScale_w, *align_corners);
    int64_t kMaxValue = getSingleCoreK(slide_size_w, realScale_w, *align_corners);
    singleCoreK_w = kMaxValue - kMinValue + Ceil(max_interp_size) + max_interp_size;
    if (singleCoreK_w > input_shapes[W_INDEX]) {
        singleCoreK_w = input_shapes[W_INDEX];
    }

    slide_size_h = getSlideSizeByScale(realScale_h);
    singleCoreK_h = Ceil(slide_size_h * realScale_h) + Ceil(max_interp_size);
    if (singleCoreK_h > input_shapes[H_INDEX]) {
        singleCoreK_h = input_shapes[H_INDEX];
    }
    
    tilingData.set_slide_size_w(slide_size_w);
    tilingData.set_slide_size_h(slide_size_h);

    uint32_t needCoreNum = GetNeedCoreNum(coreNumPlatFormInfo, slide_size_h, slide_size_w);
    needCoreNum = needCoreNum < 1 ? 1 : needCoreNum;
    if (!getWorkSpace(coreNumPlatFormInfo, needCoreNum)) {
        return ge::GRAPH_FAILED;
    }
    tilingContext->SetBlockDim(needCoreNum);

    getTCubeTiling();

    FillTilingData();

    return ge::GRAPH_SUCCESS;
}

void UpsampleBilinear2dTiling::FillTilingData()
{
    tilingData.SaveToBuffer(
        tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
}

static ge::graphStatus tiling4UpsampleBilinear2dTiling(gert::TilingContext* context)
{
    UpsampleBilinear2dTiling tilingObject(context);
    return tilingObject.RunBigKernelTiling();
}

static ge::graphStatus tilingPrepareTiling(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<UpsampleBilinear2dCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAic();

    OP_CHECK_IF(
        compileInfo->coreNum <= 0,
        OP_LOGE(
            context->GetNodeName(), "UpsampleBilinear2d GetHardwareInfo Failed, vectorCoreNum:%u",
            compileInfo->coreNum),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(UpsampleBilinear2d)
    .Tiling(tiling4UpsampleBilinear2dTiling)
    .TilingParse<UpsampleBilinear2dCompileInfo>(tilingPrepareTiling);
} // namespace optiling