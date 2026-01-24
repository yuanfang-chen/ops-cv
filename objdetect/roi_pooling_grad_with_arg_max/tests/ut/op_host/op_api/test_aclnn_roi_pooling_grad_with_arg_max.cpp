/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include <float.h>
#include "gtest/gtest.h"
#include <gmock/gmock.h>
#include "../../../../op_api/aclnn_roi_pooling_grad_with_arg_max.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_roi_pooling_grad_with_arg_max_test : public testing::Test
{
protected:
  static void SetUpTestCase() { cout << "l2_roi_pooling_grad_with_arg_max_test SetUp" << endl; }

  static void TearDownTestCase() { cout << "l2_roi_pooling_grad_with_arg_max_test TearDown" << endl; }
};

// 空指针测试
TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_nullptr_grad)
{
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT((aclTensor *)nullptr, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_nullptr_x)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, (aclTensor *)nullptr, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_nullptr_rois)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, (aclTensor *)nullptr, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_nullptr_argmax)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, (aclTensor *)nullptr, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_nullptr_y)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT((aclTensor *)nullptr));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 非法dtype场景
TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_dtype_invalid_0)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_BF16, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_dtype_invalid_1)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 非法shape场景
TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_shape_invalid_0)
{
  auto grad = TensorDesc({2, 16, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_shape_invalid_1)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_shape_invalid_2)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 8, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_shape_invalid_3)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 8, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 非法attr场景
TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_attr_invalid_0)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 0, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_attr_invalid_1)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, nullptr, argmax, 2, 2, 1.0f, 1.0f, 8),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// roi_actual_num非法场景
TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_roi_actual_num_invalid_0)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto roiActualNum = TensorDesc({1, 1}, ACL_INT32, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, roiActualNum, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_roi_pooling_grad_with_arg_max_test, case_roi_actual_num_invalid_1)
{
  auto grad = TensorDesc({2, 16, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto x = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);
  auto rois = TensorDesc({2, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto roiActualNum = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
  auto argmax = TensorDesc({2, 16, 2, 2}, ACL_INT32, ACL_FORMAT_ND);
  auto y = TensorDesc({1, 16, 8, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnRoiPoolingGradWithArgMax,
                      INPUT(grad, x, rois, roiActualNum, argmax, 2, 2, 1.0f, 1.0f, 16),
                      OUTPUT(y));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
