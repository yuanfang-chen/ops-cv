/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_grid_sampler2d_backward.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "grid_sampler2d_grad.h"
#include "aclnn_kernels/transpose.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/cast.h"
#include "op_api/level2_base.h"
#include "op_api/aclnn_check.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const size_t FIRST_DIM = 0;
static const size_t SECOND_DIM = 1;
static const size_t THIRD_DIM = 2;
static const size_t FOURTH_DIM = 3;

static const int64_t INTERPOLATION_MODE_MIN_VALUE = 0;
static const int64_t INTERPOLATION_MODE_MAX_VALUE = 1;
static const int64_t PADDING_MODE_MIN_VALUE = 0;
static const int64_t PADDING_MODE_MAX_VALUE = 2;
static const int64_t SPATIAL_GRID_LAST_DIM_SIZE = 2;
static const int64_t SPATIAL_DIM_NUM = 4;
static const int64_t GRAD_RESULT_SIZE = 2;
static const int64_t MAX_CHANNEL_SIZE = 2048;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_910B = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_DOUBLE, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_DOUBLE};

static inline bool CheckSocVersionGe910B(void)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    return curArch == NpuArch::DAV_2201 || IsRegBase(curArch);
}

static inline const std::initializer_list<op::DataType> &GetDtypeSupportList()
{
    if (CheckSocVersionGe910B()) {
        return DTYPE_SUPPORT_LIST_910B;
    } else {
        return DTYPE_SUPPORT_LIST;
    }
}

static bool CheckDtypeValid(const aclTensor *gradOutput, const aclTensor *input, const aclTensor *grid,
    const aclTensor *inputGrad, const aclTensor *gridGrad)
{
    // 检查输入输出数据类型是否一致
    OP_CHECK_DTYPE_NOT_MATCH(gradOutput, input->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(grid, input->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(inputGrad, input->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(gridGrad, input->GetDataType(), return false);

    // 检查input的数据类型是否在gridsampler2dgrad算子的支持列表内
    auto dtypeSupportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(input, dtypeSupportList, return false);
    return true;
}

static bool CheckAttrValid(int64_t interpolationMode, int64_t paddingMode)
{
    // 检查interpolationMode 、paddingMode是否在支持范围内
    if (interpolationMode < INTERPOLATION_MODE_MIN_VALUE || interpolationMode > INTERPOLATION_MODE_MAX_VALUE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "interpolationMode %ld should be in range [%ld, %ld].",
            interpolationMode,
            INTERPOLATION_MODE_MIN_VALUE,
            INTERPOLATION_MODE_MAX_VALUE);
        return false;
    }

    if (paddingMode < PADDING_MODE_MIN_VALUE || paddingMode > PADDING_MODE_MAX_VALUE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "paddingMode %ld should be in range [%ld, %ld].",
            paddingMode,
            PADDING_MODE_MIN_VALUE,
            PADDING_MODE_MAX_VALUE);
        return false;
    }
    return true;
}

// 检查tuple <values, indices>里的元素是否为非null, true表示为非null，false表示为null
static bool CheckTupleNullptr(std::tuple<aclTensor *, aclTensor *> tensorTuple)
{
    if (std::tuple_size<decltype(tensorTuple)>::value != GRAD_RESULT_SIZE) {
        OP_LOGE(
            ACLNN_ERR_PARAM_INVALID, "the length of tuple returned by GridSampler2DGrad is not %ld.", GRAD_RESULT_SIZE);
        return false;
    }
    return (std::get<0>(tensorTuple) != nullptr) && (std::get<1>(tensorTuple) != nullptr);
}

static bool CheckShape(const aclTensor *gradOutput, const aclTensor *input, const aclTensor *grid,
    const aclTensor *inputGrad, const aclTensor *gridGrad)
{
    const auto &gradOutputShape = gradOutput->GetViewShape();
    const auto &inputShape = input->GetViewShape();
    const auto &gridShape = grid->GetViewShape();
    OP_CHECK_WRONG_DIMENSION(input, SPATIAL_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(grid, SPATIAL_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(gradOutput, SPATIAL_DIM_NUM, return false);
    if (inputShape.GetDim(FIRST_DIM) != gridShape.GetDim(FIRST_DIM) ||
        inputShape.GetDim(FIRST_DIM) != gradOutputShape.GetDim(FIRST_DIM)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "expect input grid and gradOutput to have same batch size, but got input with \
            shape [%s] grid with shape [%s] and gradOutput with shape [%s]",
            op::ToString(inputShape).GetString(),
            op::ToString(gridShape).GetString(),
            op::ToString(gradOutputShape).GetString());
        return false;
    }
    if (inputShape.GetDim(SECOND_DIM) != gradOutputShape.GetDim(SECOND_DIM)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "expect input and gradOutput to have same channel size, but got input with shape \
            [%s] and gradOutput with shape [%s]",
            op::ToString(inputShape).GetString(),
            op::ToString(gradOutputShape).GetString());
        return false;
    }
    if (inputShape.GetDim(THIRD_DIM) == 0 || inputShape.GetDim(FOURTH_DIM) == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "expect input to have non-empty spatial dimensions, but got input with shape [%s]",
            op::ToString(inputShape).GetString());
        return false;
    }
    if (gridShape.GetDim(SECOND_DIM) != gradOutputShape.GetDim(THIRD_DIM) ||
        gridShape.GetDim(THIRD_DIM) != gradOutputShape.GetDim(FOURTH_DIM)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "expect grid and gradOutput to have same H and W size, but got grid with shape \
            [%s] and gradOutput with shape [%s]",
            op::ToString(gridShape).GetString(),
            op::ToString(gradOutputShape).GetString());
        return false;
    }
    if (gridShape.GetDim(FOURTH_DIM) != SPATIAL_GRID_LAST_DIM_SIZE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "expect grid to have size %ld in last dimension, but got grid with shape [%s]",
            SPATIAL_GRID_LAST_DIM_SIZE,
            op::ToString(gridShape).GetString());
        return false;
    }
    OP_CHECK_SHAPE_NOT_EQUAL(inputGrad, input, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(gridGrad, grid, return false);
    return true;
}

static bool CheckDtypeAndChannelCanTranspose(const aclTensor *input, int64_t interpolationMode, int64_t paddingMode)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    return input->GetDataType() != op::DataType::DT_DOUBLE && (interpolationMode == 0 || interpolationMode == 1) &&
           (curArch != NpuArch::DAV_1001) &&
           input->GetViewShape().GetDim(SECOND_DIM) <= MAX_CHANNEL_SIZE && (curArch != NpuArch::DAV_3510);
}

static aclnnStatus CheckParams(const aclTensor *gradOutput, const aclTensor *input, const aclTensor *grid,
    int64_t interpolationMode, int64_t paddingMode, const aclTensor *inputGrad, const aclTensor *gridGrad)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull2In1Out(gradOutput, input, grid, inputGrad, gridGrad), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入、输出的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    CHECK_RET(CheckDtypeValid(gradOutput, input, grid, inputGrad, gridGrad), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查属性参数是否在支持范围内
    CHECK_RET(CheckAttrValid(interpolationMode, paddingMode), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查输入、输出的shape匹配关系
    CHECK_RET(CheckShape(gradOutput, input, grid, inputGrad, gridGrad), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGridSampler2DBackwardGetWorkspaceSize(const aclTensor *gradOutput, const aclTensor *input,
    const aclTensor *grid, int64_t interpolationMode, int64_t paddingMode, bool alignCorners,
    const aclBoolArray *outputMask, aclTensor *inputGrad, aclTensor *gridGrad, uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnGridSampler2DBackward,
        DFX_IN(gradOutput, input, grid, interpolationMode, paddingMode, alignCorners, outputMask),
        DFX_OUT(inputGrad, gridGrad));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 输出掩码校验
    if (outputMask == nullptr || ((*outputMask)[0] == false && (*outputMask)[1] == false)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，参数检查
    auto ret = CheckParams(gradOutput, input, grid, interpolationMode, paddingMode, inputGrad, gridGrad);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // gridsampler2d算子的空tensor在kernel中支持
    if (gradOutput->IsEmpty() || input->IsEmpty() || grid->IsEmpty()) {
        // 根据实际支持情况补充
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入grid转换成连续的tensor
    auto gridContiguous = l0op::Contiguous(grid, uniqueExecutor.get());
    printf("++++++++++ 235gridContiguous != nullptr:::::%d\n", gridContiguous != nullptr);
    CHECK_RET(gridContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入gradOutput转换成连续的tensor
    auto gradOutputContiguous = l0op::Contiguous(gradOutput, uniqueExecutor.get());
    printf("++++++++++ 240gradOutputContiguous != nullptr:::::%d\n", gradOutputContiguous != nullptr);
    CHECK_RET(gradOutputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将输入input转换成连续的tensor
    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    printf("++++++++++ 245inputContiguous != nullptr:::::%d\n", inputContiguous != nullptr);
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    int64_t dimSize = static_cast<int64_t>(inputContiguous->GetViewShape().GetDimNum());
    bool transposeFlag = CheckDtypeAndChannelCanTranspose(input, interpolationMode, paddingMode);
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    bool castFlag = input->GetDataType() == op::DataType::DT_FLOAT16 &&
                    curArch == NpuArch::DAV_1001;
    printf("++++++++++ 252 curArch:::::%d\n", curArch);
    std::tuple<aclTensor *, aclTensor *> gridSampler2DBackwardOut;
    if (transposeFlag) {
        std::vector<int64_t> perm = {0, 2, 3, 1};
        auto valuePerm = uniqueExecutor.get()->AllocIntArray(perm.data(), dimSize);
        aclTensor *inputTranspose =
            const_cast<aclTensor *>(l0op::Transpose(inputContiguous, valuePerm, uniqueExecutor.get()));
        printf("++++++++++ 258inputTranspose != nullptr:::::%d\n", inputTranspose != nullptr);
        CHECK_RET(inputTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);
        aclTensor *gradOutputTranspose =
            const_cast<aclTensor *>(l0op::Transpose(gradOutputContiguous, valuePerm, uniqueExecutor.get()));
        printf("++++++++++ 262gradOutputTranspose != nullptr:::::%d\n", gradOutputTranspose != nullptr);
        CHECK_RET(gradOutputTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);
        gradOutputTranspose->SetStorageFormat(op::Format::FORMAT_NHWC);
        inputTranspose->SetStorageFormat(op::Format::FORMAT_NHWC);
        // 调用AICROE算子
        gridSampler2DBackwardOut = l0op::GridSamplerGrad(gradOutputTranspose,
            inputTranspose,
            gridContiguous,
            interpolationMode,
            paddingMode,
            alignCorners,
            uniqueExecutor.get());
    } else {
        printf("++++++++++ 275castFlag:::::%d\n", castFlag);
        if (castFlag) {
            gradOutputContiguous = l0op::Cast(gradOutputContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
            printf("++++++++++ 277gradOutputContiguous != nullptr:::::%d\n", gradOutputContiguous != nullptr);
            CHECK_RET(gradOutputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
            inputContiguous = l0op::Cast(inputContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
            printf("++++++++++ 280inputContiguous != nullptr:::::%d\n", inputContiguous != nullptr);
            CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
            gridContiguous = l0op::Cast(gridContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
            printf("++++++++++ 283gridContiguous != nullptr:::::%d\n", gridContiguous != nullptr);
            CHECK_RET(gridContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        if (curArch == NpuArch::DAV_3510) {
            printf("++++++++++ curArch == NpuArch::DAV_3510:::::\n");
            gridSampler2DBackwardOut = l0op::GridSamplerGrad(gradOutputContiguous,
                inputContiguous,
                gridContiguous,
                interpolationMode,
                paddingMode,
                alignCorners,
                uniqueExecutor.get());
        } else {
            // 进行计算
            printf("++++++++++ gridSampler2DBackwardOut = l0op::GridSampler2DGrad(gradOutputContiguous,:::::\n");
            gridSampler2DBackwardOut = l0op::GridSampler2DGrad(gradOutputContiguous,
                inputContiguous,
                gridContiguous,
                interpolationMode,
                paddingMode,
                alignCorners,
                uniqueExecutor.get());
        }
    }
    printf("++++++++++ 305CheckTupleNullptr(gridSampler2DBackwardOut):::::%d\n", CheckTupleNullptr(gridSampler2DBackwardOut));
    CHECK_RET(CheckTupleNullptr(gridSampler2DBackwardOut), ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出inputGrad上
    if ((*outputMask)[0]) {
        if (transposeFlag) {
            std::vector<int64_t> outPerm = {0, 3, 1, 2};
            auto outValuePerm = uniqueExecutor.get()->AllocIntArray(outPerm.data(), dimSize);
            aclTensor *transOutput0 = const_cast<aclTensor *>(
                l0op::Transpose(std::get<0>(gridSampler2DBackwardOut), outValuePerm, uniqueExecutor.get()));
            printf("++++++++++ 315transOutput0 != nullptr:::::%d\n", transOutput0 != nullptr);
            CHECK_RET(transOutput0 != nullptr, ACLNN_ERR_INNER_NULLPTR);
            transOutput0->SetStorageFormat(inputGrad->GetStorageFormat());
            auto inputGradViewCopyResult = l0op::ViewCopy(transOutput0, inputGrad, uniqueExecutor.get());
            printf("++++++++++ 319inputGradViewCopyResult != nullptr:::::%d\n", inputGradViewCopyResult != nullptr);
            CHECK_RET(inputGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        } else {
            if (castFlag) {
                // 固定写法，将计算结果转换成输出out的数据类型
                auto inputGradCal = std::get<0>(gridSampler2DBackwardOut);
                printf("++++++++++ 325inputGradCal != nullptr:::::%d\n", inputGradCal != nullptr);
                CHECK_RET(inputGradCal != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto inputGradCast = l0op::Cast(inputGradCal, input->GetDataType(), uniqueExecutor.get());
                printf("++++++++++ 328inputGradCast != nullptr:::::%d\n", inputGradCast != nullptr);
                CHECK_RET(inputGradCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
                auto inputGradViewCopyResult = l0op::ViewCopy(inputGradCast, inputGrad, uniqueExecutor.get());
                printf("++++++++++ 331inputGradViewCopyResult != nullptr:::::%d\n", inputGradViewCopyResult != nullptr);
                CHECK_RET(inputGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
            } else {
                auto inputGradViewCopyResult =
                    l0op::ViewCopy(std::get<0>(gridSampler2DBackwardOut), inputGrad, uniqueExecutor.get());
                printf("++++++++++ 336inputGradViewCopyResult != nullptr:::::%d\n", inputGradViewCopyResult != nullptr);
                CHECK_RET(inputGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
            }
        }
    }
    // 固定写法，将计算结果拷贝到输出gridGrad上
    if ((*outputMask)[1]) {
        if (castFlag) {
            auto gridGradCal = std::get<1>(gridSampler2DBackwardOut);
            printf("++++++++++ 345gridGradCal != nullptr:::::%d\n", gridGradCal != nullptr);
            CHECK_RET(gridGradCal != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto gridGradCast = l0op::Cast(gridGradCal, grid->GetDataType(), uniqueExecutor.get());
            printf("++++++++++ 348gridGradCast != nullptr:::::%d\n", gridGradCast != nullptr);
            CHECK_RET(gridGradCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto gridGradViewCopyResult = l0op::ViewCopy(gridGradCast, gridGrad, uniqueExecutor.get());
            printf("++++++++++ 351gridGradViewCopyResult != nullptr:::::%d\n", gridGradViewCopyResult != nullptr);
            CHECK_RET(gridGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        } else {
            auto gridGradViewCopyResult =
                l0op::ViewCopy(std::get<1>(gridSampler2DBackwardOut), gridGrad, uniqueExecutor.get());
            printf("++++++++++ 356gridGradViewCopyResult != nullptr:::::%d\n", gridGradViewCopyResult != nullptr);
            CHECK_RET(gridGradViewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);  // 需要把 uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGridSampler2DBackward(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGridSampler2DBackward);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif