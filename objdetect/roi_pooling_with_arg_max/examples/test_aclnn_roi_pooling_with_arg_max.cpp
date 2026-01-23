/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_roi_pooling_with_arg_max.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i : shape) {
    shape_size *= i;
  }
  return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // 固定写法，AscendCL初始化
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // 调用aclrtMalloc申请device侧内存
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // 计算连续tensor的strides
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // 调用aclCreateTensor接口创建aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. （固定写法）device/stream初始化，参考AscendCL对外接口列表
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
            return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // input: x shape (1, 16, 8, 8), rois shape (2, 5)
  std::vector<float> xHostData(1 * 16 * 8 * 8, 1.0f);
  std::vector<float> roisHostData = {0.0f, 0.0f, 0.0f, 4.0f, 4.0f,  // ROI 0: batch_id=0, [0,0,4,4]
                                     0.0f, 2.0f, 2.0f, 6.0f, 6.0f}; // ROI 1: batch_id=0, [2,2,6,6]
  std::vector<int32_t> roiActualNumHostData = {2};  // 1个batch，2个ROI
  std::vector<float> yHostData(2 * 16 * 2 * 2, 0.0f);  // output shape (2, 16, 2, 2)
  std::vector<int32_t> argmaxHostData(2 * 16 * 2 * 2, 0);  // argmax shape (2, 16, 2, 2)
  
  std::vector<int64_t> xShape = {1, 16, 8, 8};
  std::vector<int64_t> roisShape = {2, 5};
  std::vector<int64_t> roiActualNumShape = {1};
  std::vector<int64_t> yShape = {2, 16, 2, 2};
  std::vector<int64_t> argmaxShape = {2, 16, 2, 2};
  
  void* xDeviceAddr = nullptr;
  void* roisDeviceAddr = nullptr;
  void* roiActualNumDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  void* argmaxDeviceAddr = nullptr;
  aclTensor* x = nullptr;
  aclTensor* rois = nullptr;
  aclTensor* roiActualNum = nullptr;
  aclTensor* y = nullptr;
  aclTensor* argmax = nullptr;

  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(roisHostData, roisShape, &roisDeviceAddr, aclDataType::ACL_FLOAT, &rois);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(roiActualNumHostData, roiActualNumShape, &roiActualNumDeviceAddr, aclDataType::ACL_INT32, &roiActualNum);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(argmaxHostData, argmaxShape, &argmaxDeviceAddr, aclDataType::ACL_INT32, &argmax);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // attr
  int32_t pooled_h = 2;
  int32_t pooled_w = 2;
  float spatial_scale_h = 1.0f;
  float spatial_scale_w = 1.0f;
  int32_t pool_channel = 16;

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  // 3. 调用CANN算子库API，需要修改为具体的Api名称
  // ret = aclnnRoiPoolingWithArgMaxGetWorkspaceSize(x, rois, roiActualNum, pooled_h, pooled_w, 
  //                                                  spatial_scale_h, spatial_scale_w, pool_channel,
  //                                                  y, argmax, &workspaceSize, &executor);
  // CHECK_RET(
  //     ret == ACL_SUCCESS,
  //     LOG_PRINT("aclnnRoiPoolingWithArgMaxGetWorkspaceSize failed. ERROR: %d\n", ret);
  //     return ret);

  // // 根据第一段接口计算出的workspaceSize申请device内存
  // void* workspaceAddr = nullptr;
  // if (workspaceSize > 0) {
  //   ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
  //   CHECK_RET(ret == ACL_SUCCESS,
  //             LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
  //             return ret);
  // }

  // // aclnnRoiPoolingWithArgMax
  // ret = aclnnRoiPoolingWithArgMax(workspaceAddr, workspaceSize, executor, stream);
  // CHECK_RET(ret == ACL_SUCCESS,
  //           LOG_PRINT("aclnnRoiPoolingWithArgMax failed. ERROR: %d\n", ret);
  //           return ret);

  // // 4. （固定写法）同步等待任务执行结束
  // ret = aclrtSynchronizeStream(stream);
  // CHECK_RET(ret == ACL_SUCCESS,
  //           LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
  //           return ret);

  // // 5.获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  // auto ySize = GetShapeSize(yShape);
  // std::vector<float> yResultData(ySize, 0);
  // ret = aclrtMemcpy(yResultData.data(), yResultData.size() * sizeof(yResultData[0]), yDeviceAddr,
  //                   ySize * sizeof(yResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  // CHECK_RET(ret == ACL_SUCCESS,
  //           LOG_PRINT("copy yResultData from device to host failed. ERROR: %d\n", ret);
  //           return ret);
  // for (int64_t i = 0; i < ySize; i++) {
  //   LOG_PRINT("y[%ld] is: %f\n", i, yResultData[i]);
  // }

  // auto argmaxSize = GetShapeSize(argmaxShape);
  // std::vector<int32_t> argmaxResultData(argmaxSize, 0);
  // ret = aclrtMemcpy(argmaxResultData.data(), argmaxResultData.size() * sizeof(argmaxResultData[0]), argmaxDeviceAddr,
  //                   argmaxSize * sizeof(argmaxResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  // CHECK_RET(ret == ACL_SUCCESS,
  //           LOG_PRINT("copy argmaxResultData from device to host failed. ERROR: %d\n", ret);
  //           return ret);
  // for (int64_t i = 0; i < argmaxSize; i++) {
  //   LOG_PRINT("argmax[%ld] is: %d\n", i, argmaxResultData[i]);
  // }

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(x);
  aclDestroyTensor(rois);
  aclDestroyTensor(roiActualNum);
  aclDestroyTensor(y);
  aclDestroyTensor(argmax);

  // 7. 释放device资源
  aclrtFree(xDeviceAddr);
  aclrtFree(roisDeviceAddr);
  aclrtFree(roiActualNumDeviceAddr);
  aclrtFree(yDeviceAddr);
  aclrtFree(argmaxDeviceAddr);

  // if (workspaceSize > 0) {
  //   aclrtFree(workspaceAddr);
  // }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
