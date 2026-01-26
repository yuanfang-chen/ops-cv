# aclnnRoiPoolingWithArgMax

[📄 查看源码](https://gitcode.com/cann/ops-cv/tree/master/objdetect/roi_pooling_with_argmax)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

- 算子功能：对ROI（Region of Interest）区域进行最大池化操作，并返回最大值的位置索引。该算子将输入特征图中的ROI区域划分为固定大小的池化窗口，对每个窗口进行最大池化，输出池化后的特征图和最大值的位置索引。

- 计算公式：

  对于每个ROI区域，将其划分为 `pooled_h × pooled_w` 个池化窗口，对每个窗口内的特征值进行最大池化：
  
  $$
  y[n, c, ph, pw] = \max_{(h, w) \in bin(ph, pw)} x[batch\_id, c, h, w]
  $$
  
  其中，`bin(ph, pw)` 表示第 `(ph, pw)` 个池化窗口对应的特征图区域，`batch_id` 是ROI对应的批次索引。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnRoiPoolingWithArgMaxGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnRoiPoolingWithArgMax"接口执行计算。

- `aclnnStatus aclnnRoiPoolingWithArgMaxGetWorkspaceSize(const aclTensor* x, const aclTensor* rois, int32_t pooled_h, int32_t pooled_w, float spatial_scale_h, float spatial_scale_w, int32_t pool_channel, aclTensor* y, aclTensor* argmax, uint64_t* workspaceSize, aclOpExecutor** executor)`

- `aclnnStatus aclnnRoiPoolingWithArgMax(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)`

## aclnnRoiPoolingWithArgMaxGetWorkspaceSize

- **参数说明：**

  - x（aclTensor*，计算输入）：输入特征图，shape为(N, C, H, W)的四维tensor，N为批次大小，C为通道数，H和W分别为特征图的高度和宽度。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND。
    - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：FLOAT、FLOAT16
  - rois（aclTensor*，计算输入）：ROI边界框，shape为(batch, 5)的二维tensor，batch为ROI的数量，5指[batch_id, x1, y1, x2, y2]，其中batch_id表示输入特征图的批次索引，x1、y1、x2、y2为ROI边界框坐标，需满足x1 >= 0, y1 >= 0, x2 >= 0, y2 >= 0。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型需要和x保持一致。
    - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：FLOAT、FLOAT16
  - pooled_h（int32_t，计算输入）：池化后的高度。Host侧的整型，数据类型支持INT32，必须大于0。
  - pooled_w（int32_t，计算输入）：池化后的宽度。Host侧的整型，数据类型支持INT32，必须大于0。
  - spatial_scale_h（float，计算输入）：高度方向的缩放因子，用于将ROI坐标映射到特征图坐标。Host侧的浮点型，数据类型支持FLOAT，必须大于0。
  - spatial_scale_w（float，计算输入）：宽度方向的缩放因子，用于将ROI坐标映射到特征图坐标。Host侧的浮点型，数据类型支持FLOAT，必须大于0。
  - pool_channel（int32_t，计算输入）：池化的通道数，必须等于输入特征图的通道数C。Host侧的整型，数据类型支持INT32，必须大于0。
  - y（aclTensor*，计算输出）：池化后的特征图，shape为(roi_number, C, pooled_h, pooled_w)的四维tensor，roi_number为ROI的数量，C为通道数，pooled_h和pooled_w分别为池化后的高度和宽度。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型需要和x保持一致。
    - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：FLOAT、FLOAT16
  - argmax（aclTensor*，计算输出）：最大值的位置索引，shape与y相同，每个位置存储对应池化窗口中最大值在特征图中的索引位置。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型支持INT32。
  - workspaceSize（uint64_t*，出参）：返回需要在Device侧申请的workspace大小。
  - executor（aclOpExecutor**，出参）：返回op执行器，包含了算子计算流程。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  ```
  第一段接口完成入参校验，出现以下场景时报错：
  返回161001 (ACLNN_ERR_PARAM_NULLPTR)：传入的x、rois、y或argmax是空指针。
  返回161002 (ACLNN_ERR_PARAM_INVALID)：1. x、y、argmax不是四维，rois不是二维。
                                        2. x、rois、y的数据类型不一致。
                                        3. x、rois、y、argmax的数据类型和数据格式不在支持的范围内。
                                        4. rois的第二维不是5。
                                        5. y的第一维与rois的第一维不相同。
                                        6. y的第二维与x的第二维不相同。
                                        7. y的第三维与pooled_h不相同。
                                        8. y的第四维与pooled_w不相同。
                                        9. argmax的shape与y的shape不相同。
                                        10. pooled_h、pooled_w或pool_channel小于等于0。
                                        11. spatial_scale_h或spatial_scale_w小于等于0。
  返回561103 (ACLNN_ERR_INNER_NULLPTR): 1. API内部校验错误，通常由于输入数据或属性的规格不在支持的范围之内导致。
  返回361001 (ACLNN_ERR_RUNTIME_ERROR)：1. API调用npu runtime的接口异常，如SocVersion不支持。
  ```

## aclnnRoiPoolingWithArgMax

- **参数说明：**

  - workspace（void*，入参）：在Device侧申请的workspace内存地址。
  - workspaceSize（uint64_t，入参）：在Device侧申请的workspace大小，由第一段接口aclnnRoiPoolingWithArgMaxGetWorkspaceSize获取。
  - executor（aclOpExecutor*，入参）：op执行器，包含了算子计算流程。
  - stream（aclrtStream，入参）：指定执行任务的Stream。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 输入x的shape必须为(N, C, H, W)的Tensor，其中N、C、H和W均为INT32类型正整数。
- rois的shape必须为(batch, 5)的Tensor。每个ROI由5个元素组成：[batch_id, x1, y1, x2, y2]，其中batch_id表示输入特征图的索引，x1、y1、x2、y2必须大于等于0.0。
- pool_channel必须等于输入特征图的通道数C。
- 输出y的shape为(roi_number, C, pooled_h, pooled_w)，其中roi_number等于rois的第一维。
- 输出argmax的shape与y相同，数据类型为INT32。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。

```c++
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_roi_pooling_with_argmax.h"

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
    // 1. 固定写法，device/stream初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return FAILED);
    
    // 2. 构造输入与输出
    std::vector<int64_t> inputXShape = {2, 16, 25, 42};
    std::vector<int64_t> roisShape = {2, 5};
    std::vector<int64_t> outputYShape = {2, 16, 3, 3};
    std::vector<int64_t> outputArgmaxShape = {2, 16, 3, 3};
    
    void* inputXDeviceAddr = nullptr;
    void* roisDeviceAddr = nullptr;
    void* outputYDeviceAddr = nullptr;
    void* outputArgmaxDeviceAddr = nullptr;
    aclTensor* inputX = nullptr;
    aclTensor* rois = nullptr;
    aclTensor* outputY = nullptr;
    aclTensor* outputArgmax = nullptr;
    
    std::vector<float> inputXHostData(GetShapeSize(inputXShape), 1.0f);
    std::vector<float> roisHostData = {0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 1.0f, 10.0f, 10.0f, 20.0f, 20.0f};
    std::vector<float> outputYHostData(GetShapeSize(outputYShape), 0.0f);
    std::vector<int32_t> outputArgmaxHostData(GetShapeSize(outputArgmaxShape), -1);

    // 创建inputX aclTensor
    ret = CreateAclTensor(inputXHostData, inputXShape, &inputXDeviceAddr, aclDataType::ACL_FLOAT, &inputX);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建rois aclTensor
    ret = CreateAclTensor(roisHostData, roisShape, &roisDeviceAddr, aclDataType::ACL_FLOAT, &rois);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建outputY aclTensor
    ret = CreateAclTensor(outputYHostData, outputYShape, &outputYDeviceAddr, aclDataType::ACL_FLOAT, &outputY);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 创建outputArgmax aclTensor
    ret = CreateAclTensor(outputArgmaxHostData, outputArgmaxShape, &outputArgmaxDeviceAddr, aclDataType::ACL_INT32, &outputArgmax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 调用CANN算子库API
    int32_t pooled_h = 3;
    int32_t pooled_w = 3;
    float spatial_scale_h = 1.0f;
    float spatial_scale_w = 1.0f;
    int32_t pool_channel = 1;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    
    // 调用aclnnRoiPoolingWithArgMax第一段接口
    ret = aclnnRoiPoolingWithArgMaxGetWorkspaceSize(inputX, rois, pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel, outputY, outputArgmax, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRoiPoolingWithArgMaxGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
    }
    
    // 调用aclnnRoiPoolingWithArgMax第二段接口
    ret = aclnnRoiPoolingWithArgMax(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRoiPoolingWithArgMax failed. ERROR: %d\n", ret); return ret);
    
    // 4. 固定写法，同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧
    auto size = GetShapeSize(outputYShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outputYDeviceAddr,
                        size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    
    // 6. 释放aclTensor
    aclDestroyTensor(inputX);
    aclDestroyTensor(rois);
    aclDestroyTensor(outputY);
    aclDestroyTensor(outputArgmax);
    
    // 7.释放device资源
    aclrtFree(inputXDeviceAddr);
    aclrtFree(roisDeviceAddr);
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
```
