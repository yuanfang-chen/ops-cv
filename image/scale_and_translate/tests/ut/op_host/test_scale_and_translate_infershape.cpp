#include <iostream>
#include <gtest/gtest.h>
#include "op_proto_test_util.h"
#include "scale_and_translate_proto.h"

class scale_and_translate : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "scale_and_translate SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "scale_and_translate TearDown" << std::endl;
  }
};

TEST_F(scale_and_translate, scale_and_translate_infershape_test_1) {
  ge::op::ScaleAndTranslate op;
  auto tensor_desc = create_desc_with_ori(
      {2, 3, 4, 2}, ge::DT_FLOAT16, ge::FORMAT_NHWC,
      {2, 3, 4, 2}, ge::FORMAT_NHWC);
  op.UpdateInputDesc("images", tensor_desc);
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

TEST_F(scale_and_translate, scale_and_translate_infershape_test_2) {
  ge::op::ScaleAndTranslate op;
  auto tensor_desc = create_desc_with_ori(
      {2, 3, 4, 2}, ge::DT_FLOAT16, ge::FORMAT_NHWC,
      {2, 3, 4, 2}, ge::FORMAT_NHWC);
  op.UpdateInputDesc("images", tensor_desc);
  
  auto size_desc = create_desc_with_ori(
      {2}, ge::DT_INT32, ge::FORMAT_ND,
      {2}, ge::FORMAT_ND);
  op.UpdateInputDesc("size", size_desc);
  
  auto scale_desc = create_desc_with_ori(
      {2}, ge::DT_FLOAT, ge::FORMAT_ND,
      {2}, ge::FORMAT_ND);
  op.UpdateInputDesc("scale", scale_desc);
  
  auto translation_desc = create_desc_with_ori(
      {2}, ge::DT_FLOAT, ge::FORMAT_ND,
      {2}, ge::FORMAT_ND);
  op.UpdateInputDesc("translation", translation_desc);
  
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}
