/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_nms_with_mask_infershape.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class NMSWithMaskInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "NMSWithMaskInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "NMSWithMaskInfershape TearDown" << std::endl;
    }
};

// Test case 1: basic dynamic shape inference
TEST_F(NMSWithMaskInfershape, nms_with_mask_infer_dynamic_shape)
{
    // Input: box_scores with shape [batch, num_boxes, 5]
    // Output 0: selected_boxes [batch, 5]
    // Output 1: selected_idx [batch]
    // Output 2: selected_mask [batch]
    gert::InfershapeContextPara infershapeContextPara(
        "NMSWithMask",
        {
            {{{-1, -1, 5}, {-1, -1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{-1, 5}, {-1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1}, {-1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{-1}, {-1}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5f)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, 5},
        {-1},
        {-1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 2: static shape inference
TEST_F(NMSWithMaskInfershape, nms_with_mask_infer_static_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "NMSWithMask",
        {
            {{{100, 200, 5}, {100, 200, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{100, 5}, {100, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{100}, {100}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{100}, {100}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5f)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {100, 5},
        {100},
        {100},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 3: dynamic shape with unknown rank
TEST_F(NMSWithMaskInfershape, nms_with_mask_infer_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara(
        "NMSWithMask",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{-2}, {-2}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5f)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, -1},
        {-1},
        {-1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 4: float16 input
TEST_F(NMSWithMaskInfershape, nms_with_mask_infer_float16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "NMSWithMask",
        {
            {{{10, 100, 5}, {10, 100, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{10, 5}, {10, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{10}, {10}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.7f)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {10, 5},
        {10},
        {10},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 5: bf16 input
TEST_F(NMSWithMaskInfershape, nms_with_mask_infer_bf16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "NMSWithMask",
        {
            {{{5, 50, 5}, {5, 50, 5}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{5, 5}, {5, 5}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{5}, {5}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{5}, {5}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.3f)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, 5},
        {5},
        {5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test case 6: single box
TEST_F(NMSWithMaskInfershape, nms_with_mask_infer_single_box)
{
    gert::InfershapeContextPara infershapeContextPara(
        "NMSWithMask",
        {
            {{{1, 1, 5}, {1, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 5}, {1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {"iou_threshold", Ops::Cv::AnyValue::CreateFrom<float>(0.5f)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 5},
        {1},
        {1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
