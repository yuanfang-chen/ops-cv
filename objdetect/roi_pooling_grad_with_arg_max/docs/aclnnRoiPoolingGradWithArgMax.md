# aclnnRoiPoolingGradWithArgMax

[📄 查看源码](https://gitcode.com/cann/ops-cv/tree/master/objdetect/roi_pooling_grad_with_arg_max)

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    ×     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    √     |
| <term>Atlas 训练系列产品</term>                              |    ×     |


## 功能说明

- 算子功能：RoiPoolingWithArgMax的反向传播算子。根据池化输出的梯度、原始输入特征图、ROI坐标和最大值索引位置，计算输入特征图的梯度。该算子将梯度按照正向池化时记录的最大值位置进行反向传播。
- 计算公式：

  对于每个ROI区域，根据argmax记录的索引位置，将梯度反向传播到对应的输入位置：
  $$
  \frac{\partial L}{\partial x[i, c, h, w]} = \sum_{roi} \frac{\partial L}{\partial y[roi, c, h_p, w_p]} \cdot \mathbf{1}[(h, w) = argmax(roi, c, h_p, w_p)]
  $$
  其中，argmax(roi, c, h_p, w_p)表示在正向池化时，输出位置(roi, c, h_p, w_p)对应的最大值在输入特征图中的位置。

## 函数原型

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用"aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize"接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用"aclnnRoiPoolingGradWithArgMax"接口执行计算。

- `aclnnStatus aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize(const aclTensor* grad, const aclTensor* x, const aclTensor* rois, const aclTensor* roi_actual_num, const aclTensor* argmax, int32_t pooled_h, int32_t pooled_w, float spatial_scale_h, float spatial_scale_w, int32_t pool_channel, aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)`

- `aclnnStatus aclnnRoiPoolingGradWithArgMax(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)`

## aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize

- **参数说明：**

  - grad（aclTensor*，计算输入）：池化输出的梯度，shape为(batch, C, pooled_h, pooled_w)的四维tensor，batch为ROI的数量，C为通道数，pooled_h和pooled_w分别为池化后的高度和宽度。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND。
    - <term>Atlas 推理系列产品</term>：FLOAT、FLOAT16
    - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：FLOAT、FLOAT16、BFLOAT16
  - x（aclTensor*，计算输入）：原始输入特征图，shape为(N, C, H, W)的四维tensor，N为batch大小，C为通道数，H和W分别为特征图的高度和宽度。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型需要和grad保持一致。
    - <term>Atlas 推理系列产品</term>：FLOAT、FLOAT16
    - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：FLOAT、FLOAT16、BFLOAT16
  - rois（aclTensor*，计算输入）：ROI区域坐标，shape为(batch, 5)的二维tensor，batch为ROI的数量，每个ROI包含5个元素：[batch_id, x1, y1, x2, y2]。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型需要和grad保持一致。
    - <term>Atlas 推理系列产品</term>：FLOAT、FLOAT16
    - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：FLOAT、FLOAT16、BFLOAT16
  - roi_actual_num（aclTensor*，计算输入，可选）：每个batch中实际的ROI数量，shape为(N,)的一维tensor，N为batch大小。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型为INT32。如果为nullptr，则使用rois的第一维作为实际的ROI数量。
  - argmax（aclTensor*，计算输入）：最大值所在位置的索引，shape为(batch, C, pooled_h, pooled_w)的四维tensor，与正向池化时的argmax输出一致。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型为INT32。
  - pooled_h（int32_t，计算输入）：池化后的高度，必须大于0，需与正向池化时的值一致。
  - pooled_w（int32_t，计算输入）：池化后的宽度，必须大于0，需与正向池化时的值一致。
  - spatial_scale_h（float，计算输入）：高度方向的缩放因子，需与正向池化时的值一致。
  - spatial_scale_w（float，计算输入）：宽度方向的缩放因子，需与正向池化时的值一致。
  - pool_channel（int32_t，计算输入）：池化的通道数，必须等于输入特征图的通道数C。
  - y（aclTensor*，计算输出）：输入特征图的梯度，shape为(N, C, H, W)的四维tensor，与输入x的shape一致。支持[非连续的Tensor](../../../docs/zh/context/非连续的Tensor.md)，[数据格式](../../../docs/zh/context/数据格式.md)支持ND，数据类型需要和grad保持一致。
    - <term>Atlas 推理系列产品</term>：FLOAT、FLOAT16
    - <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term>、<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>：FLOAT、FLOAT16、BFLOAT16
  - workspaceSize（uint64_t*，出参）：返回需要在Device侧申请的workspace大小。
  - executor（aclOpExecutor**，出参）：返回op执行器，包含了算子计算流程。

- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

  ```
  第一段接口完成入参校验，出现以下场景时报错：
  返回161001 (ACLNN_ERR_PARAM_NULLPTR)：传入的grad、x、rois、argmax和y是空指针。
  返回161002 (ACLNN_ERR_PARAM_INVALID)：1. grad、x、y不是四维或rois不是二维。
                                        2. grad、x、rois、y的数据类型不一致。
                                        3. grad、x、rois、y的数据类型和数据格式不在支持的范围内。
                                        4. argmax的数据类型不是INT32或不是四维。
                                        5. roi_actual_num不为空时，其数据类型不是INT32或不是一维。
                                        6. rois的第二维不是5。
                                        7. pooled_h或pooled_w小于等于0。
                                        8. pool_channel不等于x的通道数C。
                                        9. y的shape与x的shape不一致。
                                        10. grad的shape与argmax的shape不一致。
  返回561103 (ACLNN_ERR_INNER_NULLPTR): 1. API内部校验错误，通常由于输入数据或属性的规格不在支持的范围之内导致。
  返回361001 (ACLNN_ERR_RUNTIME_ERROR)：1. API调用npu runtime的接口异常，如SocVersion不支持。
  ```

## aclnnRoiPoolingGradWithArgMax

- **参数说明：**

  - workspace（void*，入参）：在Device侧申请的workspace内存地址。
  - workspaceSize（uint64_t，入参）：在Device侧申请的workspace大小，由第一段接口aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize获取。
  - executor（aclOpExecutor*，入参）：op执行器，包含了算子计算流程。
  - stream（aclrtStream，入参）：指定执行任务的Stream。


- **返回值：**

  aclnnStatus：返回状态码，具体参见[aclnn返回码](../../../docs/zh/context/aclnn返回码.md)。

## 约束说明

- 确定性计算：
  - aclnnRoiPoolingGradWithArgMax默认确定性实现。

## 调用示例

示例代码如下，仅供参考，具体编译和执行过程请参考[编译与运行样例](../../../docs/zh/context/编译与运行样例.md)。
```c++
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/level2/aclnn_roi_pooling_grad_with_arg_max.h"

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
  // 固定写法，资源初始化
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
  // 1. （固定写法）device/stream初始化，参考acl API手册
  // 根据自己的实际device填写deviceId
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
            return ret);

  // 2. 构造输入与输出，需要根据API的接口自定义构造
  // input: grad shape (2, 16, 2, 2), x shape (1, 16, 8, 8), rois shape (2, 5), argmax shape (2, 16, 2, 2)
  std::vector<float> gradHostData(2 * 16 * 2 * 2, 1.0f);
  std::vector<float> xHostData(1 * 16 * 8 * 8, 0.0f);
  std::vector<float> roisHostData = {0.0f, 0.0f, 0.0f, 4.0f, 4.0f,  // ROI 0: batch_id=0, [0,0,4,4]
                                     0.0f, 2.0f, 2.0f, 6.0f, 6.0f}; // ROI 1: batch_id=0, [2,2,6,6]
  std::vector<int32_t> roiActualNumHostData = {2};  // 1个batch，2个ROI
  std::vector<int32_t> argmaxHostData(2 * 16 * 2 * 2, 0);  // argmax shape (2, 16, 2, 2)
  std::vector<float> yHostData(1 * 16 * 8 * 8, 0.0f);  // output shape (1, 16, 8, 8)
  
  std::vector<int64_t> gradShape = {2, 16, 2, 2};
  std::vector<int64_t> xShape = {1, 16, 8, 8};
  std::vector<int64_t> roisShape = {2, 5};
  std::vector<int64_t> roiActualNumShape = {1};
  std::vector<int64_t> argmaxShape = {2, 16, 2, 2};
  std::vector<int64_t> yShape = {1, 16, 8, 8};
  
  void* gradDeviceAddr = nullptr;
  void* xDeviceAddr = nullptr;
  void* roisDeviceAddr = nullptr;
  void* roiActualNumDeviceAddr = nullptr;
  void* argmaxDeviceAddr = nullptr;
  void* yDeviceAddr = nullptr;
  aclTensor* grad = nullptr;
  aclTensor* x = nullptr;
  aclTensor* rois = nullptr;
  aclTensor* roiActualNum = nullptr;
  aclTensor* argmax = nullptr;
  aclTensor* y = nullptr;

  ret = CreateAclTensor(gradHostData, gradShape, &gradDeviceAddr, aclDataType::ACL_FLOAT, &grad);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(roisHostData, roisShape, &roisDeviceAddr, aclDataType::ACL_FLOAT, &rois);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(roiActualNumHostData, roiActualNumShape, &roiActualNumDeviceAddr, aclDataType::ACL_INT32, &roiActualNum);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(argmaxHostData, argmaxShape, &argmaxDeviceAddr, aclDataType::ACL_INT32, &argmax);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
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
  ret = aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize(grad, x, rois, roiActualNum, argmax,
                                                       pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel,
                                                       y, &workspaceSize, &executor);
  CHECK_RET(
      ret == ACL_SUCCESS,
      LOG_PRINT("aclnnRoiPoolingGradWithArgMaxGetWorkspaceSize failed. ERROR: %d\n", ret);
      return ret);

  // 根据第一段接口计算出的workspaceSize申请device内存
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
              return ret);
  }

  // aclnnRoiPoolingGradWithArgMax
  ret = aclnnRoiPoolingGradWithArgMax(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnRoiPoolingGradWithArgMax failed. ERROR: %d\n", ret);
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

  // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  aclDestroyTensor(grad);
  aclDestroyTensor(x);
  aclDestroyTensor(rois);
  aclDestroyTensor(roiActualNum);
  aclDestroyTensor(argmax);
  aclDestroyTensor(y);

  // 7. 释放device资源
  aclrtFree(gradDeviceAddr);
  aclrtFree(xDeviceAddr);
  aclrtFree(roisDeviceAddr);
  aclrtFree(roiActualNumDeviceAddr);
  aclrtFree(argmaxDeviceAddr);
  aclrtFree(yDeviceAddr);

  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return 0;
}
```
