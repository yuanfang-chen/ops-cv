/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "graph/op_desc.h"
#include "graph/tensor.h"

using namespace std;

int main(int argc, char *argv[]) {
  if (argc != 1) {
    cout << "Usage: " << argv[0] << endl;
    return 0;
  }

  const int32_t batch_size = 1;
  const int32_t input_height = 2;
  const int32_t input_width = 3;
  const int32_t channels = 1;
  const int32_t output_height = 4;
  const int32_t output_width = 6;

  aclError ret = aclInit(nullptr);
  if (ret != ACL_SUCCESS) {
    cout << "aclInit failed" << endl;
    return -1;
  }

  aclTensorDesc *images_desc = aclCreateTensorDesc(ACL_FLOAT, ACL_FORMAT_NHWC, 4, nullptr);
  int64_t images_dims[4] = {batch_size, input_height, input_width, channels};
  aclSetTensorDescDim(images_desc, 4, images_dims);
  aclSetTensorDescName(images_desc, "images");

  aclTensorDesc *size_desc = aclCreateTensorDesc(ACL_INT32, ACL_FORMAT_ND, 1, nullptr);
  int64_t size_dims[1] = {2};
  aclSetTensorDescDim(size_desc, 1, size_dims);
  aclSetTensorDescName(size_desc, "size");

  aclTensorDesc *scale_desc = aclCreateTensorDesc(ACL_FLOAT, ACL_FORMAT_ND, 1, nullptr);
  aclSetTensorDescDim(scale_desc, 1, size_dims);
  aclSetTensorDescName(scale_desc, "scale");

  aclTensorDesc *translation_desc = aclCreateTensorDesc(ACL_FLOAT, ACL_FORMAT_ND, 1, nullptr);
  aclSetTensorDescDim(translation_desc, 1, size_dims);
  aclSetTensorDescName(translation_desc, "translation");

  aclTensorDesc *y_desc = aclCreateTensorDesc(ACL_FLOAT, ACL_FORMAT_NHWC, 4, nullptr);
  int64_t y_dims[4] = {batch_size, output_height, output_width, channels};
  aclSetTensorDescDim(y_desc, 4, y_dims);
  aclSetTensorDescName(y_desc, "y");

  aclDataBuffer *images_data = aclCreateDataBuffer(ACL_FLOAT, batch_size * input_height * input_width * channels, ACL_MEMTYPE_HBM_NORMAL);
  float *images_ptr = (float *)aclGetDataBufferAddr(images_data);
  for (int i = 0; i < batch_size * input_height * input_width * channels; ++i) {
    images_ptr[i] = static_cast<float>(i % 256);
  }

  aclDataBuffer *size_data = aclCreateDataBuffer(ACL_INT32, 2, ACL_MEMTYPE_HBM_NORMAL);
  int32_t *size_ptr = (int32_t *)aclGetDataBufferAddr(size_data);
  size_ptr[0] = output_height;
  size_ptr[1] = output_width;

  aclDataBuffer *scale_data = aclCreateDataBuffer(ACL_FLOAT, 2, ACL_MEMTYPE_HBM_NORMAL);
  float *scale_ptr = (float *)aclGetDataBufferAddr(scale_data);
  scale_ptr[0] = 2.0f;
  scale_ptr[1] = 2.0f;

  aclDataBuffer *translation_data = aclCreateDataBuffer(ACL_FLOAT, 2, ACL_MEMTYPE_HBM_NORMAL);
  float *translation_ptr = (float *)aclGetDataBufferAddr(translation_data);
  translation_ptr[0] = 0.0f;
  translation_ptr[1] = 0.0f;

  aclDataBuffer *y_data = aclCreateDataBuffer(ACL_FLOAT, batch_size * output_height * output_width * channels, ACL_MEMTYPE_HBM_NORMAL);

  aclTensor *images_tensor = aclCreateTensorFromDesc(images_desc, images_data, nullptr);
  aclTensor *size_tensor = aclCreateTensorFromDesc(size_desc, size_data, nullptr);
  aclTensor *scale_tensor = aclCreateTensorFromDesc(scale_desc, scale_data, nullptr);
  aclTensor *translation_tensor = aclCreateTensorFromDesc(translation_desc, translation_data, nullptr);
  aclTensor *y_tensor = aclCreateTensorFromDesc(y_desc, y_data, nullptr);

  aclTensor *input_tensors[4] = {images_tensor, size_tensor, scale_tensor, translation_tensor};
  aclTensor *output_tensors[1] = {y_tensor};

  aclOpDesc *op_desc = aclCreateOpDesc("ScaleAndTranslate");
  aclSetOpDescInput(op_desc, 0, images_desc);
  aclSetOpDescInput(op_desc, 1, size_desc);
  aclSetOpDescInput(op_desc, 2, scale_desc);
  aclSetOpDescInput(op_desc, 3, translation_desc);
  aclSetOpDescOutput(op_desc, 0, y_desc);
  aclSetOpDescAttrString(op_desc, "kernel_type", "lanczos3");
  aclSetOpDescAttrBool(op_desc, "antialias", true);

  aclStream *stream = aclCreateStream(ACL_STREAM_GRAPH);
  aclStreamConfig config;
  config.deterministic = 1;
  aclSetStreamConfig(stream, &config);

  ret = aclCompileAndExecute(stream, 1, &op_desc, input_tensors, output_tensors, nullptr, nullptr);
  if (ret != ACL_SUCCESS) {
    cout << "aclCompileAndExecute failed, ret = " << ret << endl;
    return -1;
  }

  cout << "ScaleAndTranslate test passed!" << endl;

  aclDestroyTensor(images_tensor);
  aclDestroyTensor(size_tensor);
  aclDestroyTensor(scale_tensor);
  aclDestroyTensor(translation_tensor);
  aclDestroyTensor(y_tensor);
  aclDestroyDataBuffer(images_data);
  aclDestroyDataBuffer(size_data);
  aclDestroyDataBuffer(scale_data);
  aclDestroyDataBuffer(translation_data);
  aclDestroyDataBuffer(y_data);
  aclDestroyTensorDesc(images_desc);
  aclDestroyTensorDesc(size_desc);
  aclDestroyTensorDesc(scale_desc);
  aclDestroyTensorDesc(translation_desc);
  aclDestroyTensorDesc(y_desc);
  aclDestroyOpDesc(op_desc);
  aclDestroyStream(stream);
  aclFinalize();

  return 0;
}
