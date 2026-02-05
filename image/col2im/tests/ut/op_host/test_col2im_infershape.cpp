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
 * \file test_col2im_proto.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <iostream>
#include <numeric>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "base/registry/op_impl_space_registry_v2.h"

class col2im : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "col2im SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "col2im TearDown" << std::endl;
    }
};

TEST_F(col2im, col2im_infershape_fp16)
{
    int n = 3;
    int c = 4;
    int d = 3;
    int h_in = 4;
    int w_in = 5;
    int h_out = 5;
    int w_out = 6;

    gert::InfershapeContextPara infershapeContextPara("Col2im",
                                                      {{{{n, c, d, h_out, w_out}, {n, c, d, h_out, w_out}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      {{{n, c, d, h_in, w_in}, {n, c, d, h_in, w_in}}, ge::DT_FLOAT16, ge::FORMAT_ND},},
                                                      {{{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},},
                                                      {gert::InfershapeContextPara::OpAttr("kernel_size", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
                                                       gert::InfershapeContextPara::OpAttr("dilation", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
                                                       gert::InfershapeContextPara::OpAttr("padding", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})),
                                                       gert::InfershapeContextPara::OpAttr("stride", Ops::Cv::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1}))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{n, c, d, h_in, w_in}, {n, d, h_out, w_out, 3},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}