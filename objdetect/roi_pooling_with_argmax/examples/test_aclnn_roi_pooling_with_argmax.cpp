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
#include "aclnnop/aclnn_roi_pooling_with_argmax.h"

#define SUCCESS 0
#define FAILED 1

#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR]  " fmt "\n", ##args)

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    // 固定写法，acl初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return FAILED);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return FAILED);

    return SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return FAILED);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return FAILED);

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, nullptr, 0, aclFormat::ACL_FORMAT_ND, shape.data(),
                            shape.size(), *deviceAddr);
    return SUCCESS;
}

int main() {
    // 1. 固定写法，device/stream初始化, 参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check根据自己的需要处理
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return FAILED);
    
    // 2. 构造输入与输出，需要根据API的接口定义构造
    std::vector<int64_t> inputXShape = {2, 16, 25, 42};
    std::vector<int64_t> roisShape = {2, 5};
    std::vector<int64_t> outputYShape = {2, 16, 3, 3};
    std::vector<int64_t> outputArgmaxShape = {2, 16, 3, 3};
    size_t inputXShapeSize = GetShapeSize(inputXShape);
    size_t roisShapeSize = GetShapeSize(roisShape);
    size_t outputYShapeSize = GetShapeSize(outputYShape);
    size_t outputArgmaxShapeSize = GetShapeSize(outputArgmaxShape);
    void* inputXDeviceAddr = nullptr;
    void* roisDeviceAddr = nullptr;
    void* outputYDeviceAddr = nullptr;
    void* outputArgmaxDeviceAddr = nullptr;
    void* roiActualNumDeviceAddr = nullptr;
    aclTensor* inputX = nullptr;
    aclTensor* rois = nullptr;
    aclTensor* roiActualNum = nullptr;
    aclTensor* outputY = nullptr;
    aclTensor* outputArgmax = nullptr;
    size_t dtypeSize = sizeof(float);
    std::vector<float> inputXHostData(inputXShapeSize, 1.0f);
    std::vector<float> roisHostData = {0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 1.0f, 10.0f, 10.0f, 20.0f, 20.0f};
    std::vector<float> outputYHostData(outputYShapeSize, 0.0f);
    std::vector<int32_t> outputArgmaxHostData(outputArgmaxShapeSize, -1);
    // roi_actual_num 表示实际有效的 ROI 数量，这里设置为 2（与 roisShape[0] 一致）
    std::vector<int64_t> roiActualNumShape = {1};
    std::vector<int32_t> roiActualNumHostData = {2};

    INFO_LOG("Set input success");
    // 创建inputX aclTensor
    ret = CreateAclTensor(inputXHostData, inputXShape, &inputXDeviceAddr, aclDataType::ACL_FLOAT, &inputX);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建rois aclTensor
    ret = CreateAclTensor(roisHostData, roisShape, &roisDeviceAddr, aclDataType::ACL_FLOAT, &rois);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建roiActualNum aclTensor
    ret = CreateAclTensor(roiActualNumHostData, roiActualNumShape, &roiActualNumDeviceAddr, aclDataType::ACL_INT32, &roiActualNum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建outputY aclTensor
    ret = CreateAclTensor(outputYHostData, outputYShape, &outputYDeviceAddr, aclDataType::ACL_FLOAT, &outputY);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建outputArgmax aclTensor
    ret = CreateAclTensor(outputArgmaxHostData, outputArgmaxShape, &outputArgmaxDeviceAddr, aclDataType::ACL_INT32, &outputArgmax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API，需要修改为具体的API
    int32_t pooled_h = 3;
    int32_t pooled_w = 3;
    float spatial_scale_h = 1.0f;
    float spatial_scale_w = 1.0f;
    int32_t pool_channel = 1;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // 调用aclnnRoiPoolingWithArgmaxGetWorkspaceSize第一段接口
    ret = aclnnRoiPoolingWithArgmaxGetWorkspaceSize(inputX, rois, roiActualNum, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel, outputY, outputArgmax, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRoiPoolingWithArgmaxGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
    }
    // 调用aclnnRoiPoolingWithArgmax第二段接口
    ret = aclnnRoiPoolingWithArgmax(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRoiPoolingWithArgmax failed. ERROR: %d\n", ret); return ret);
    // 4. 固定写法，同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    auto size = GetShapeSize(outputYShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outputYDeviceAddr,
                        size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }
    INFO_LOG("Write output success");
    // 6. 释放aclTensor，需要根据具体API的接口定义修改
    aclDestroyTensor(inputX);
    aclDestroyTensor(rois);
    aclDestroyTensor(roiActualNum);
    aclDestroyTensor(outputY);
    aclDestroyTensor(outputArgmax);
    
    // 7.释放device资源
    aclrtFree(inputXDeviceAddr);
    aclrtFree(roisDeviceAddr);
    aclrtFree(roiActualNumDeviceAddr);
    aclrtFree(outputYDeviceAddr);
    aclrtFree(outputArgmaxDeviceAddr);
    if (workspaceSize > 0){
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return SUCCESS;
}
