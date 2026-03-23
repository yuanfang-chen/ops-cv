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
 * \file test_sorted_nms_infershape.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"

class SortedNMSInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SortedNMSInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SortedNMSInfershape TearDown" << std::endl;
    }
};

TEST_F(SortedNMSInfershape, sorted_nms_infershape_test_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SortedNMS",
        {{{{-2, 4}, {-2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, {{"offset", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SortedNMSInfershape, sorted_nms_infershape_test_float16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SortedNMS",
        {{{{-2, 4}, {-2, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, {{"offset", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SortedNMSInfershape, sorted_nms_infershape_test_known_shape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "SortedNMS",
        {{{{16, 4}, {16, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}}, {{"offset", Ops::Cv::AnyValue::CreateFrom<int64_t>(0)}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
