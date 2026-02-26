# RoiPoolingWithArgmax 算子实现详解

## 目录
- [一、算子概述](#一算子概述)
- [二、算子接口定义](#二算子接口定义)
- [三、Tiling 层实现详解](#三tiling-层实现详解)
- [四、Kernel 层实现详解](#四kernel-层实现详解)
- [五、测试说明](#五测试说明)
- [六、关键设计要点](#六关键设计要点)

---

## 一、算子概述

### 1.1 算子功能

`RoiPoolingWithArgmax` 算子对 ROI（Region of Interest）区域进行最大池化操作，并返回最大值的位置索引。该算子将输入特征图中的 ROI 区域划分为固定大小的池化窗口，对每个窗口进行最大池化，输出池化后的特征图和最大值的位置索引。

### 1.2 应用场景

- 目标检测中的 ROI Pooling 操作
- Faster R-CNN、Mask R-CNN 等检测网络
- 需要获取最大值位置信息的池化场景

### 1.3 支持平台

- **Ascend910_95** (DAV_3510)

---

## 二、算子接口定义

### 2.1 输入参数

| 参数名 | 类型 | 形状 | 数据类型 | 说明 |
|--------|------|------|----------|------|
| x | 必需 | [N, C, H, W] | float16/float32 | 输入特征图 |
| rois | 必需 | [batch, 5] | float16/float32 | ROI 数据，每行包含 [batch_id, x1, y1, x2, y2] |
| roi_actual_num | 可选 | 标量或1D | int32 | ROI 实际数量 |

### 2.2 输出参数

| 参数名 | 类型 | 形状 | 数据类型 | 说明 |
|--------|------|------|----------|------|
| y | 必需 | [batch, C, pooled_h, pooled_w] | float16/float32 | 池化结果 |
| argmax | 必需 | [batch, C, pooled_h, pooled_w] | int32 | 最大值索引 |

### 2.3 属性参数

| 参数名 | 类型 | 说明 |
|--------|------|------|
| pooled_h | int | 池化输出的高度，必须 > 0 |
| pooled_w | int | 池化输出的宽度，必须 > 0 |
| spatial_scale_h | float | 高度方向的空间缩放因子，必须 > 0 |
| spatial_scale_w | float | 宽度方向的空间缩放因子，必须 > 0 |
| pool_channel | int | 池化的通道数，当前仅支持等于输入通道数 C |

### 2.4 算子定义代码

```cpp
// op_host/roi_pooling_with_argmax_def.cpp
class RoiPoolingWithArgmax : public OpDef {
    explicit RoiPoolingWithArgmax(const char *name) : OpDef(name) {
        // 输入定义
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        
        this->Input("rois")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        
        // ... 其他输入输出定义
        
        // AICore 配置
        OpAICoreConfig aiCoreConfig;
        aiCoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "roi_pooling_with_arg_max_apt");
        this->AICore().AddConfig("ascend910_95", aiCoreConfig);
    }
};
```

---

## 三、Tiling 层实现详解

### 3.1 Tiling 架构设计

Tiling 层采用**模板注册机制**，支持多种 Tiling 策略。当前实现采用 **SIMT（Single Instruction Multiple Thread）模式**。

```
Tiling 调用流程：
Tiling4RoiPoolingWithArgmax() 
  └─> TilingRegistry::DoTilingImpl()
      └─> RoiPoolingWithArgmaxSimtTiling::DoTiling()
```

### 3.2 Tiling 数据结构

#### 3.2.1 SIMT Tiling 数据结构

```cpp
// op_host/roi_pooling_with_argmax_tiling.h
BEGIN_TILING_DATA_DEF(RoiPoolingWithArgmaxSimtTilingData)
TILING_DATA_FIELD_DEF(uint64_t, threadNums);      // 线程数
TILING_DATA_FIELD_DEF(uint64_t, blockNums);        // Block 数量
TILING_DATA_FIELD_DEF(uint64_t, fmBatch);          // 特征图批次大小
TILING_DATA_FIELD_DEF(uint64_t, channels);         // 通道数
TILING_DATA_FIELD_DEF(uint64_t, fmHeight);         // 特征图高度
TILING_DATA_FIELD_DEF(uint64_t, fmWidth);          // 特征图宽度
TILING_DATA_FIELD_DEF(uint64_t, roiNumber);        // ROI 数量
TILING_DATA_FIELD_DEF(int64_t, poolH);             // 池化高度
TILING_DATA_FIELD_DEF(int64_t, poolW);             // 池化宽度
TILING_DATA_FIELD_DEF(float, spatialH);            // 高度空间缩放因子
TILING_DATA_FIELD_DEF(float, spatialW);            // 宽度空间缩放因子
TILING_DATA_FIELD_DEF(int64_t, poolChannel);       // 池化通道数
END_TILING_DATA_DEF;
```

**关键字段说明：**
- `threadNums`: 每个 Block 的线程数，最大 256
- `blockNums`: Block 数量，最大 64
- `outputDataCount`: 输出数据总量 = `roiNumber * channels * poolH * poolW`

### 3.3 Tiling 计算流程

#### 3.3.1 基础 Tiling 类（RoiPoolingWithArgmaxBaseTiling）

**功能：** 提供通用的 Tiling 基础功能

**关键方法：**

1. **GetPlatformInfo()** - 获取平台信息
   ```cpp
   // 从平台信息或编译信息中获取：
   - coreNum: 核心数量
   - ubSize: UB 缓存大小
   ```

2. **GetShapeAttrsInfo()** - 获取形状和属性信息
   ```cpp
   // 校验输入：
   - 输入特征图 x: 必须是 4 维 [N, C, H, W]
   - 输入 rois: 必须是 2 维 [batch, 5]
   - 数据类型: float16/float32
   - 属性校验: pooled_h/w > 0, spatial_scale_h/w > 0
   ```

3. **GetWorkspaceSize()** - 计算 Workspace 大小
   ```cpp
   const int32_t WS_SYS_SIZE = 16 * 1024 * 1024;  // 16MB
   ```

#### 3.3.2 SIMT Tiling 类（RoiPoolingWithArgmaxSimtTiling）

**核心方法：DoOpTiling()**

```cpp
ge::graphStatus RoiPoolingWithArgmaxSimtTiling::DoOpTiling() {
    // 1. 设置基础参数
    tiling.set_fmBatch(inputData.n);
    tiling.set_channels(inputData.c);
    tiling.set_fmHeight(inputData.h);
    tiling.set_fmWidth(inputData.w);
    tiling.set_roiNumber(inputData.roiNumber);
    tiling.set_poolH(inputData.attrPoolH);
    tiling.set_poolW(inputData.attrPoolW);
    tiling.set_spatialH(inputData.attrSpatialH);
    tiling.set_spatialW(inputData.attrSpatialW);
    tiling.set_poolChannel(inputData.attrPoolChannel);
    
    // 2. 计算输出数据量
    outputDataCount = roiNumber * channels * poolH * poolW;
    
    // 3. 计算线程数和 Block 数
    int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);  // 最大 256
    int64_t blockNum = std::min(ops::CeilDiv(outputDataCount, threads), MAX_BLOCK_NUM);  // 最大 64
    
    // 4. 设置 Block 维度
    context_->SetBlockDim(blockNum);
    
    // 5. 保存 Tiling 数据
    tiling.set_threadNums(threads);
    tiling.set_blockNums(blockNum);
    
    return ge::GRAPH_SUCCESS;
}
```

**Tiling Key：**
```cpp
constexpr uint64_t SIMT_NCHW_TILING_KEY_INT32 = 500001;
```

**Tiling 策略说明：**

1. **并行度计算**
   - 每个线程处理一个输出元素
   - 输出元素总数 = `roiNumber * channels * poolH * poolW`
   - 线程数 = `min(输出元素总数, 256)`
   - Block 数 = `min(ceil(输出元素总数 / 线程数), 64)`

2. **示例计算**
   ```
   输入: roiNumber=2, channels=16, poolH=3, poolW=3
   输出元素总数 = 2 * 16 * 3 * 3 = 288
   线程数 = min(288, 256) = 256
   Block 数 = min(ceil(288/256), 64) = min(2, 64) = 2
   ```

### 3.4 Tiling 注册

```cpp
// op_host/roi_pooling_with_argmax_tiling_simt.cpp
REGISTER_TILING_TEMPLATE("RoiPoolingWithArgmax", RoiPoolingWithArgmaxSimtTiling, 10);
```

**注册优先级：** 10（数值越大优先级越高）

### 3.5 Tiling 运行时接口

```cpp
// op_host/roi_pooling_with_argmax_tiling.cpp
ge::graphStatus Tiling4RoiPoolingWithArgmax(gert::TilingContext* context) {
    auto compile_info = reinterpret_cast<const RoiPoolingWithArgmaxCompileInfo*>(
        context->GetCompileInfo());
    
    if (compile_info->isAscendC) {
        // AscendC 实现：使用模板注册机制
        return TilingRegistry::GetInstance().DoTilingImpl(context);
    }
    
    // 非 AscendC 实现（当前未使用）
    return ge::GRAPH_SUCCESS;
}
```

---

## 四、Kernel 层实现详解

### 4.1 Kernel 入口函数

```cpp
// op_kernel/roi_pooling_with_argmax.cpp
extern "C" __global__ __aicore__ void roi_pooling_with_argmax(
    GM_ADDR x,              // 输入特征图
    GM_ADDR rois,           // 输入 ROI 数据
    GM_ADDR roi_actual_num, // ROI 实际数量（可选）
    GM_ADDR y,              // 输出池化结果
    GM_ADDR indices,        // 输出 argmax 索引
    GM_ADDR workspace,      // Workspace
    GM_ADDR tiling) {       // Tiling 数据
    
    if (TILING_KEY_IS(SIMT_NCHW_TILING_KEY_INT32)) {
        // 1. 获取 Tiling 数据
        GET_TILING_DATA_WITH_STRUCT(RoiPoolingWithArgmaxTilingData, tilingDataIn, tiling);
        const RoiPoolingWithArgmaxTilingData* __restrict tilingData = &tilingDataIn;
        
        // 2. 创建算子实例
        RoiPoolingWithArgmax<DTYPE_X, int32_t> op(tilingData);
        
        // 3. 初始化
        op.Init(x, rois, roi_actual_num, y, indices);
        
        // 4. 执行计算
        op.Process();
    }
}
```

### 4.2 Kernel 类设计

#### 4.2.1 类结构

```cpp
template <typename T1, typename TINDEX>
class RoiPoolingWithArgmax {
public:
    // 构造函数：接收 Tiling 数据
    __aicore__ inline RoiPoolingWithArgmax(
        const RoiPoolingWithArgmaxTilingData* __restrict tilingData);
    
    // 初始化：设置全局张量
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, 
                                 GM_ADDR y, GM_ADDR argmax);
    
    // 处理：启动并行计算
    __aicore__ inline void Process();
    
    // 计算：核心计算逻辑
    __aicore__ inline void Compute() const;

private:
    // 前向计算：ROI 池化核心算法
    template <typename scalar_t, typename idx_scalar_t, typename idx_accscalar_t>
    __aicore__ inline void RoiPoolingWithArgMaxForward(...) const;
    
    // 成员变量
    AscendC::GlobalTensor<T1> x_;           // 输入特征图
    AscendC::GlobalTensor<T1> rois_;        // ROI 数据
    AscendC::GlobalTensor<TINDEX> roi_actual_num_;  // ROI 实际数量
    AscendC::GlobalTensor<T1> y_;           // 输出结果
    AscendC::GlobalTensor<TINDEX> argmax_;  // 输出索引
    
    const RoiPoolingWithArgmaxTilingData* tilingData_;
    uint32_t blockIdx_;   // 当前 Block 索引
    uint32_t blockNum_;   // Block 总数
    constexpr static uint32_t THREAD_DIM = 256;  // 线程维度
};
```

#### 4.2.2 Init() 方法

```cpp
template <typename T1, typename TINDEX>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::Init(
    GM_ADDR x, GM_ADDR rois, GM_ADDR roi_actual_num, GM_ADDR y, GM_ADDR argmax) {
    // 设置全局张量缓冲区
    x_.SetGlobalBuffer((__gm__ T1*)(x));
    rois_.SetGlobalBuffer((__gm__ T1*)(rois));
    roi_actual_num_.SetGlobalBuffer((__gm__ TINDEX*)(roi_actual_num));
    y_.SetGlobalBuffer((__gm__ T1*)(y));
    argmax_.SetGlobalBuffer((__gm__ TINDEX*)(argmax));
}
```

#### 4.2.3 Process() 方法

```cpp
template <typename T1, typename TINDEX>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::Process() {
    // 使用 SIMT 并行执行
    ParallelEXE(THREAD_DIM, Compute);
}

// ParallelEXE 宏定义
#define ParallelEXE(threadNums, simtFunc, ...)                    \
  cce::parallel_for(cce::dim3{static_cast<uint32_t>(threadNums)}, \
                    [=, *this]() LAUNCH_BOUND(threadNums) { simtFunc(__VA_ARGS__); })
```

**并行执行机制：**
- 使用 `cce::parallel_for` 创建线程并行
- 每个线程执行 `Compute()` 方法
- 线程数由 `THREAD_DIM` (256) 决定

#### 4.2.4 Compute() 方法

```cpp
template <typename T1, typename TINDEX>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::Compute() const {
    // 1. 从 Tiling 数据获取参数
    const int64_t fmBatch = tilingData_->fmBatch;
    const int64_t channels = tilingData_->channels;
    const int64_t fmHeight = tilingData_->fmHeight;
    const int64_t fmWidth = tilingData_->fmWidth;
    const int64_t roiNumber = tilingData_->roiNumber;
    const int64_t poolH = tilingData_->poolH;
    const int64_t poolW = tilingData_->poolW;
    const float spatialH = tilingData_->spatialH;
    const float spatialW = tilingData_->spatialW;
    const int64_t poolChannel = tilingData_->poolChannel;

    // 2. 获取全局内存指针
    auto inputData = (__gm__ T1*)x_.GetPhyAddr();
    auto inputRois = (__gm__ T1*)rois_.GetPhyAddr();
    auto outputData = (__gm__ T1*)y_.GetPhyAddr();
    auto indicesData = (__gm__ TINDEX*)argmax_.GetPhyAddr();

    // 3. 计算输出数据总量
    int64_t count = roiNumber * channels * poolH * poolW;
    
    // 4. 调用前向计算函数
    RoiPoolingWithArgMaxForward<T1, TINDEX, int64_t>(
        count, inputData, inputRois,
        fmBatch, channels, fmHeight, fmWidth,
        roiNumber, poolH, poolW, spatialH, spatialW, poolChannel,
        outputData, indicesData);
}
```

### 4.3 核心算法：RoiPoolingWithArgMaxForward()

这是算子的**核心计算逻辑**，实现了 ROI 池化的完整算法。

#### 4.3.1 算法流程

```cpp
template <typename T1, typename TINDEX>
template <typename scalar_t, typename idx_scalar_t, typename idx_accscalar_t>
__aicore__ inline void RoiPoolingWithArgmax<T1, TINDEX>::RoiPoolingWithArgMaxForward(
    const int64_t count,                    // 输出元素总数
    const __gm__ scalar_t* inputData,       // 输入特征图
    const __gm__ scalar_t* inputRois,       // 输入 ROI
    const int64_t fmBatch,                  // 特征图批次
    const int64_t channels,                 // 通道数
    const int64_t fmHeight,                 // 特征图高度
    const int64_t fmWidth,                  // 特征图宽度
    const int64_t roiNumber,                // ROI 数量
    const int64_t poolH,                    // 池化高度
    const int64_t poolW,                    // 池化宽度
    const float spatialH,                    // 高度缩放因子
    const float spatialW,                    // 宽度缩放因子
    const int64_t poolChannel,              // 池化通道数
    __gm__ scalar_t* outputData,            // 输出数据
    __gm__ idx_scalar_t* indicesData) const // 输出索引
{
    // 并行循环：每个线程处理一个输出元素
    for (idx_accscalar_t index = blockIdx_ * Simt::GetThreadNum() + Simt::GetThreadIdx(); 
         index < count;
         index = index + blockNum_ * Simt::GetThreadNum()) {
        
        // ========== 步骤 1: 计算当前线程对应的输出索引 ==========
        idx_accscalar_t pw = index % poolW;                    // 池化宽度索引
        idx_accscalar_t ph = (index / poolW) % poolH;         // 池化高度索引
        idx_accscalar_t c = (index / poolW / poolH) % channels; // 通道索引
        idx_accscalar_t n = index / poolW / poolH / channels;  // ROI 索引
        
        // ========== 步骤 2: 读取 ROI 坐标并应用空间缩放 ==========
        const __gm__ scalar_t* offset_rois = inputRois + n * 5;
        idx_accscalar_t roi_batch_ind = static_cast<int>(offset_rois[0]);  // batch_id
        
        const scalar_t offset_number = static_cast<scalar_t>(1.0);
        
        // ROI 坐标转换（注意：x2, y2 需要 +1）
        float roi_x1 = static_cast<float>(offset_rois[1]) * spatialW;
        float roi_y1 = static_cast<float>(offset_rois[2]) * spatialH;
        float roi_x2 = static_cast<float>(offset_rois[3] + offset_number) * spatialW;
        float roi_y2 = static_cast<float>(offset_rois[4] + offset_number) * spatialH;
        
        // ========== 步骤 3: 计算 ROI 区域大小 ==========
        float roi_w = roi_x2 - roi_x1;
        float roi_h = roi_y2 - roi_y1;
        
        // 处理无效 ROI（宽度或高度 <= 0）
        if (roi_w <= 0 || roi_h <= 0) {
            continue;  // 跳过无效 ROI
        }
        
        // ========== 步骤 4: 计算池化窗口大小 ==========
        float bin_size_w = roi_w / poolW;   // 每个池化窗口的宽度
        float bin_size_h = roi_h / poolH;   // 每个池化窗口的高度
        
        // ========== 步骤 5: 计算当前池化窗口对应的特征图区域 ==========
        int64_t bin_x1 = floorf(static_cast<float>(pw) * bin_size_w + roi_x1);
        int64_t bin_y1 = floorf(static_cast<float>(ph) * bin_size_h + roi_y1);
        int64_t bin_x2 = ceilf(static_cast<float>(pw + 1) * bin_size_w + roi_x1);
        int64_t bin_y2 = ceilf(static_cast<float>(ph + 1) * bin_size_h + roi_y1);
        
        // ========== 步骤 6: 边界裁剪 ==========
        bin_x1 = min(max(bin_x1, 0L), static_cast<int64_t>(fmWidth));
        bin_y1 = min(max(bin_y1, 0L), static_cast<int64_t>(fmHeight));
        bin_x2 = min(max(bin_x2, 0L), static_cast<int64_t>(fmWidth));
        bin_y2 = min(max(bin_y2, 0L), static_cast<int64_t>(fmHeight));
        
        bool is_empty = (bin_y2 <= bin_y1) || (bin_x2 <= bin_x1);
        
        // ========== 步骤 7: 获取对应的特征图数据指针 ==========
        const __gm__ scalar_t* offset_input = 
            inputData + (roi_batch_ind * channels + c) * fmHeight * fmWidth;
        
        // ========== 步骤 8: 在窗口内查找最大值及其索引 ==========
        float max_val = is_empty ? static_cast<float>(0.0) : -INFINITY;
        int64_t max_idx = -1;
        
        for (int64_t h = bin_y1; h < bin_y2; ++h) {
            for (int64_t w = bin_x1; w < bin_x2; ++w) {
                int64_t offset = h * fmWidth + w;  // 特征图中的偏移量
                float val = static_cast<float>(offset_input[offset]);
                
                if (val > max_val) {
                    max_val = val;
                    max_idx = offset;  // 保存全局索引：h * fmWidth + w
                }
            }
        }
        
        // ========== 步骤 9: 输出结果 ==========
        outputData[index] = static_cast<scalar_t>(max_val);
        if (indicesData != NULL) {
            indicesData[index] = static_cast<idx_scalar_t>(max_idx);
        }
    }
}
```

#### 4.3.2 关键算法细节

**1. 线程索引计算**
```
index = blockIdx * ThreadNum + threadIdx
输出索引分解：
  pw = index % poolW
  ph = (index / poolW) % poolH
  c = (index / poolW / poolH) % channels
  n = index / poolW / poolH / channels
```

**2. ROI 坐标转换**
```
原始 ROI: [batch_id, x1, y1, x2, y2]
转换后：
  roi_x1 = x1 * spatialW
  roi_y1 = y1 * spatialH
  roi_x2 = (x2 + 1) * spatialW  // 注意 +1
  roi_y2 = (y2 + 1) * spatialH  // 注意 +1
```

**3. 池化窗口计算**
```
bin_size_w = roi_w / poolW
bin_size_h = roi_h / poolH

bin_x1 = floor(pw * bin_size_w + roi_x1)
bin_y1 = floor(ph * bin_size_h + roi_y1)
bin_x2 = ceil((pw + 1) * bin_size_w + roi_x1)
bin_y2 = ceil((ph + 1) * bin_size_h + roi_y1)
```

**4. 最大值查找**
```
遍历窗口内所有像素 (h, w):
  offset = h * fmWidth + w
  val = inputData[offset]
  if val > max_val:
      max_val = val
      max_idx = offset  // 全局索引
```

**5. 边界处理**
- 无效 ROI（roi_w <= 0 或 roi_h <= 0）：跳过，不输出
- 空窗口（bin_x2 <= bin_x1 或 bin_y2 <= bin_y1）：输出 0，argmax = -1
- 边界裁剪：确保 bin_x1, bin_y1, bin_x2, bin_y2 在 [0, fmWidth/Height] 范围内

### 4.4 内存访问模式

**全局内存访问：**
- `inputData`: 按 `[batch_id * channels + c] * H * W + h * W + w` 访问
- `inputRois`: 按 `n * 5` 访问，每次读取一个 ROI
- `outputData`: 按 `index` 顺序写入
- `indicesData`: 按 `index` 顺序写入

**访问特点：**
- 输入特征图：随机访问（根据 ROI 坐标）
- ROI 数据：顺序访问（每个线程读取一次）
- 输出数据：顺序写入（每个线程写入一次）

---

## 五、测试说明

### 5.1 测试结构

```
tests/ut/
├── op_kernel/
│   ├── test_roi_pooling_with_argmax.cpp      # Kernel 单元测试
│   └── roi_pooling_with_argmax_data/
│       └── gen_data.py                        # 测试数据生成脚本
└── op_host/
    ├── test_roi_pooling_with_argmax_tiling.cpp      # Tiling 测试
    └── test_roi_pooling_with_argmax_infershape.cpp  # InferShape 测试
```

### 5.2 Kernel 测试

**测试用例：** `test_simt_float32_case0`

```cpp
// 测试参数
输入形状: x=[2, 16, 25, 42], rois=[2, 5]
输出形状: y=[2, 16, 3, 3], argmax=[2, 16, 3, 3]
Tiling Key: 500001
Tiling 数据:
  - threadNums: 256
  - blockNums: 1
  - fmBatch: 2
  - channels: 16
  - poolH: 3, poolW: 3
  - spatialH: 1.0, spatialW: 1.0
```

**测试流程：**
1. 分配全局内存
2. 设置 Tiling 数据
3. 生成测试数据（调用 Python 脚本）
4. 读取输入数据
5. 执行 Kernel
6. 写入输出数据
7. 与 Golden 数据对比验证

### 5.3 Tiling 测试

**测试用例：** `roi_pooling_with_argmax_tiling_case0`

```cpp
// 测试参数
输入: x=[2, 16, 25, 42], rois=[2, 5]
输出: y=[2, 16, 3, 3], argmax=[2, 16, 3, 3]
属性: pooled_h=3, pooled_w=3, spatial_scale_h=1.0, spatial_scale_w=1.0, pool_channel=16

期望结果:
  - Tiling Key: 500001
  - Tiling Data: "256 1 2 16 25 42 2 3 3 1 1 16 "
  - Workspace: 16777216 (16MB)
```

### 5.4 InferShape 测试

**测试用例：**
- `RoiPoolingWithArgmax_infershape_case_0`: Float32 测试
- `RoiPoolingWithArgmax_infershape_case_1`: Float16 测试

**验证内容：**
- 输出形状推导正确性
- 数据类型推导正确性

---

## 六、关键设计要点

### 6.1 并行策略

**SIMT 模式特点：**
- 每个线程处理一个输出元素
- 线程间完全并行，无数据依赖
- 适合大规模并行计算

**并行度计算：**
```
并行度 = min(输出元素总数, MAX_THREAD_NUM * MAX_BLOCK_NUM)
       = min(roiNumber * channels * poolH * poolW, 256 * 64)
       = min(roiNumber * channels * poolH * poolW, 16384)
```

### 6.2 内存优化

**全局内存访问优化：**
- 使用 `__restrict` 关键字提示编译器无别名
- 使用 `__gm__` 指针直接访问全局内存
- 避免不必要的内存拷贝

**Workspace 使用：**
- 当前实现使用 16MB Workspace
- 主要用于系统级缓存和临时数据

### 6.3 数值精度

**浮点数处理：**
- 使用 `float` 类型进行中间计算
- 最终结果转换为目标数据类型（float16/float32）
- 使用 `-INFINITY` 作为初始最大值

**边界处理：**
- 使用 `floorf` 和 `ceilf` 确保窗口边界正确
- 边界裁剪使用 `min(max(...))` 模式

### 6.4 错误处理

**输入校验：**
- Tiling 层进行形状和数据类型校验
- Kernel 层处理无效 ROI（宽度或高度 <= 0）
- 空窗口输出 0，argmax = -1

**边界情况：**
- ROI 超出特征图范围：自动裁剪
- 空 ROI：跳过处理
- 空窗口：输出 0 和 -1

### 6.5 扩展性设计

**模板设计：**
- 支持 float16 和 float32 数据类型
- 支持不同的索引类型（当前使用 int32）
- 易于扩展支持其他数据类型

**Tiling 策略：**
- 使用模板注册机制，易于添加新的 Tiling 策略
- 当前实现 SIMT 模式，可扩展支持其他模式

---

## 七、性能优化建议

### 7.1 当前实现特点

- ✅ 使用 SIMT 并行，充分利用多核资源
- ✅ 直接访问全局内存，减少中间拷贝
- ✅ 线程间无数据依赖，并行效率高

### 7.2 潜在优化方向

1. **向量化优化**
   - 如果通道数对齐，可以考虑向量化加载
   - 使用 AscendC 向量指令加速

2. **UB 缓存优化**
   - 对于小 ROI，可以考虑使用 UB 缓存
   - 减少全局内存访问次数

3. **分块处理**
   - 对于大 ROI，可以分块处理
   - 平衡内存使用和计算效率

---

## 八、总结

`RoiPoolingWithArgmax` 算子采用 **SIMT 并行模式**，通过 Tiling 层进行任务划分，Kernel 层实现高效的 ROI 池化计算。关键设计包括：

1. **Tiling 层**：智能计算并行度，合理分配线程和 Block
2. **Kernel 层**：高效的并行算法，每个线程独立处理一个输出元素
3. **算法实现**：精确的 ROI 坐标转换和最大值查找
4. **边界处理**：完善的边界裁剪和异常情况处理

该实现充分利用了 AscendC 的并行计算能力，适合大规模 ROI 池化场景。

---

**文档版本：** v1.0  
**最后更新：** 2025-02-02  
**作者：** AI Assistant
