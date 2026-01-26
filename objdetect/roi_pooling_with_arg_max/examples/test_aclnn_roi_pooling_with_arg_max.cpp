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

// 计算NC1HWC0格式的storageShape: 从NCHW (N, C, H, W) 转换为 (N, (C+15)//16, H, W, 16)
std::vector<int64_t> CalculateNC1HWC0StorageShape(const std::vector<int64_t>& viewShape) {
  if (viewShape.size() != 4) {
    LOG_PRINT("NC1HWC0 format requires 4D view shape (N, C, H, W)\n");
    return viewShape;
  }
  int64_t N = viewShape[0];
  int64_t C = viewShape[1];
  int64_t H = viewShape[2];
  int64_t W = viewShape[3];
  int64_t C0 = 16;  // C0通常是16
  int64_t C1 = (C + C0 - 1) / C0;  // 向上取整
  return {N, C1, H, W, C0};
}

template <typename T>
int CreateAclTensorWithFormat(const std::vector<T>& hostData, const std::vector<int64_t>& shape, 
                               int64_t** storageShape, uint64_t* storageShapeSize, void** deviceAddr,
                               aclDataType dataType, aclTensor** tensor, aclFormat format) {
  // 计算storageShape的大小
  int64_t storageSize = 1;
  for (uint64_t i = 0; i < *storageShapeSize; i++) {
    storageSize *= (*storageShape)[i];
  }
  auto deviceSize = storageSize * sizeof(T);
  
  // 调用aclrtMalloc申请device侧内存（根据storageShape大小）
  auto ret = aclrtMalloc(deviceAddr, deviceSize, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  
  // 对于NC1HWC0等特殊格式，先初始化为0，因为数据格式不匹配
  // 实际使用时，应该使用aclnnNpuFormatCast进行格式转换
  if (format == aclFormat::ACL_FORMAT_NC1HWC0) {
    // 对于NC1HWC0格式，先初始化为0
    ret = aclrtMemset(*deviceAddr, deviceSize, 0, deviceSize);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemset failed. ERROR: %d\n", ret); return ret);
    
    // 然后尝试直接拷贝viewShape大小的数据（虽然格式不匹配，但先测试）
    auto viewSize = GetShapeSize(shape) * sizeof(T);
    if (viewSize <= deviceSize) {
      ret = aclrtMemcpy(*deviceAddr, viewSize, hostData.data(), viewSize, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    }
  } else {
    // 对于其他格式（ND、NHWC等），直接拷贝数据
    auto hostSize = hostData.size() * sizeof(T);
    ret = aclrtMemcpy(*deviceAddr, hostSize, hostData.data(), hostSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
  }

  // 计算连续tensor的strides（基于viewShape）
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                            format, *storageShape, *storageShapeSize, *deviceAddr);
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

  // 创建x tensor，格式为NCHW（API内部会自动转换为NC1HWC0）
  // 使用CreateAclTensorWithFormat创建NCHW格式的tensor
  int64_t* xStorageShapePtr = xShape.data();
  uint64_t xStorageShapeSize = xShape.size();
  ret = CreateAclTensorWithFormat(xHostData, xShape, &xStorageShapePtr, &xStorageShapeSize,
                                   &xDeviceAddr, aclDataType::ACL_FLOAT, &x, aclFormat::ACL_FORMAT_NCHW);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensorWithFormat for x failed. ERROR: %d\n", ret); return ret);

  // 创建rois tensor，格式为ND
  int64_t* roisStorageShapePtr = roisShape.data();
  uint64_t roisStorageShapeSize = roisShape.size();
  ret = CreateAclTensorWithFormat(roisHostData, roisShape, &roisStorageShapePtr, &roisStorageShapeSize,
                                   &roisDeviceAddr, aclDataType::ACL_FLOAT, &rois, aclFormat::ACL_FORMAT_ND);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensorWithFormat for rois failed. ERROR: %d\n", ret); return ret);

  // 创建roiActualNum tensor，格式为ND
  int64_t* roiActualNumStorageShapePtr = roiActualNumShape.data();
  uint64_t roiActualNumStorageShapeSize = roiActualNumShape.size();
  ret = CreateAclTensorWithFormat(roiActualNumHostData, roiActualNumShape, &roiActualNumStorageShapePtr, &roiActualNumStorageShapeSize,
                                   &roiActualNumDeviceAddr, aclDataType::ACL_INT32, &roiActualNum, aclFormat::ACL_FORMAT_ND);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensorWithFormat for roiActualNum failed. ERROR: %d\n", ret); return ret);

  // 创建y tensor，格式为NHWC
  int64_t* yStorageShapePtr = yShape.data();
  uint64_t yStorageShapeSize = yShape.size();
  ret = CreateAclTensorWithFormat(yHostData, yShape, &yStorageShapePtr, &yStorageShapeSize,
                                   &yDeviceAddr, aclDataType::ACL_FLOAT, &y, aclFormat::ACL_FORMAT_NHWC);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensorWithFormat for y failed. ERROR: %d\n", ret); return ret);

  // 创建argmax tensor，格式为NHWC
  int64_t* argmaxStorageShapePtr = argmaxShape.data();
  uint64_t argmaxStorageShapeSize = argmaxShape.size();
  ret = CreateAclTensorWithFormat(argmaxHostData, argmaxShape, &argmaxStorageShapePtr, &argmaxStorageShapeSize,
                                   &argmaxDeviceAddr, aclDataType::ACL_INT32, &argmax, aclFormat::ACL_FORMAT_NHWC);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensorWithFormat for argmax failed. ERROR: %d\n", ret); return ret);

  // attr
  int32_t pooled_h = 2;
  int32_t pooled_w = 2;
  float spatial_scale_h = 1.0f;
  float spatial_scale_w = 1.0f;
  int32_t pool_channel = 16;

  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;

  //3. 调用CANN算子库API，需要修改为具体的Api名称
  ret = aclnnRoiPoolingWithArgMaxGetWorkspaceSize(x, rois, roiActualNum, pooled_h, pooled_w, 
                                                   spatial_scale_h, spatial_scale_w, pool_channel,
                                                   y, argmax, &workspaceSize, &executor);
  CHECK_RET(
      ret == ACL_SUCCESS,
      LOG_PRINT("aclnnRoiPoolingWithArgMaxGetWorkspaceSize failed. ERROR: %d\n", ret);
      return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
              return ret);
  }

  // aclnnRoiPoolingWithArgMax
  ret = aclnnRoiPoolingWithArgMax(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnRoiPoolingWithArgMax failed. ERROR: %d\n", ret);
            return ret);

  // 4. （固定写法）同步等待任务执行结束
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
            return ret);

  // 5.获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
  auto ySize = GetShapeSize(yShape);
  std::vector<float> yResultData(ySize, 0);
  ret = aclrtMemcpy(yResultData.data(), yResultData.size() * sizeof(yResultData[0]), yDeviceAddr,
                    ySize * sizeof(yResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("copy yResultData from device to host failed. ERROR: %d\n", ret);
            return ret);
  for (int64_t i = 0; i < ySize; i++) {
    LOG_PRINT("y[%ld] is: %f\n", i, yResultData[i]);
  }

  auto argmaxSize = GetShapeSize(argmaxShape);
  std::vector<int32_t> argmaxResultData(argmaxSize, 0);
  ret = aclrtMemcpy(argmaxResultData.data(), argmaxResultData.size() * sizeof(argmaxResultData[0]), argmaxDeviceAddr,
                    argmaxSize * sizeof(argmaxResultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("copy argmaxResultData from device to host failed. ERROR: %d\n", ret);
            return ret);
  for (int64_t i = 0; i < argmaxSize; i++) {
    LOG_PRINT("argmax[%ld] is: %d\n", i, argmaxResultData[i]);
  }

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
