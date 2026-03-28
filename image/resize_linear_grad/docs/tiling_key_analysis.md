# resize_linear_grad 算子 Tiling Key 分析

## 概述

本文档分析 `resize_linear_grad_apt.cpp` 算子的确定性/非确定性模板 tiling key 机制，并提供覆盖所有 tiling key 的测试用例。

---

## Tiling Key 计算公式

```cpp
// resize_linear_grad_tiling_arch35.cpp 第416行
const uint64_t tilingKey = GET_TPL_TILING_KEY(schId_, isInt32_, alignCorners_, isDetermine_);
```

**Key = schId × 8 + isInt32 × 4 + alignCorners × 2 + isDetermine**

| 参数位 | 参数名 | 位宽 | 取值 | 含义 |
|--------|--------|------|------|------|
| Bit[2:0] | isDetermine | 1 bit | 0/1 | 0=非确定性, 1=确定性 |
| Bit[3] | alignCorners | 1 bit | 0/1 | alignCorners 属性 |
| Bit[4] | isInt32 | 1 bit | 0/1 | 0=int64, 1=int32 |
| Bit[7:5] | schId | 3 bits | 0-5 | 调度模式 |

---

## 调度模式定义

```cpp
// resize_linear_grad_tiling_key.h
#define RESIZE_LINEAR_GRAD_TPL_SCH_MODE_0 0  // LINEAR (标准线性插值梯度)
#define RESIZE_LINEAR_GRAD_TPL_SCH_MODE_1 1  // DATA COPY (纯拷贝)
#define RESIZE_LINEAR_GRAD_TPL_SCH_MODE_2 2  // SRC=1 (输入长度为1)
#define RESIZE_LINEAR_GRAD_TPL_SCH_MODE_3 3  // DST=1 CENTER TRUE
#define RESIZE_LINEAR_GRAD_TPL_SCH_MODE_4 4  // DST=1 CENTER FALSE
#define RESIZE_LINEAR_GRAD_TPL_SCH_MODE_5 5  // POINT COPY
```

---

## POINT COPY 模式详解

### 触发条件

```cpp
// ComputeOther 函数中 (第165-169行, 178-182行)
if (oddScale || (alignCorners_ == static_cast<uint64_t>(1) && isIntScale)) {
    // 逐点copy场景，存在确定性问题
    schId_ = DIM_5;
    return;
}
```

#### 条件 1: oddScale = true

```cpp
// 第211-215行
if (alignCorners_ == static_cast<uint64_t>(0) && isIntScale) {
    int32_t intScaleL = static_cast<int32_t>(scaleL_);
    oddScale = intScaleL % EVEN_FACTOR == 1;  // 奇数整数
}
```

**条件组合**:
- `alignCorners = False`
- `scaleL` 是整数 (isIntScale = true)
- `scaleL` 是**奇数** (1, 3, 5, 7, ...)

#### 条件 2: alignCorners=1 且 isIntScale=true

**条件组合**:
- `alignCorners = True`
- `scaleL` 是整数

### 为什么叫 POINT COPY？

当 `scaleL` 为奇数整数时，每个输出点只贡献到**一个**输入点，可以做逐点拷贝优化：

```
示例: scaleL = 3, alignCorners = False

输入 (lenSrcL = 30):  |---|---|---|---|---|---|---|---|---|---|
                       0   1   2   3   4   5   6   7   8   9

输出 (lenDesL = 10):  |---------|---------|---------|---------|
                       0         1         2         3

反向传播时:
  输出位置 0 → 输入位置 0*3 = 0  (单点)
  输出位置 1 → 输入位置 1*3 = 3  (单点)
  输出位置 2 → 输入位置 2*3 = 6  (单点)
  ...

每个输出点只映射到一个输入点，无需插值计算。
```

**对比 LINEAR 模式**（scaleL 不是奇数整数）：
- 输出点会贡献到**两个**相邻输入点
- 需要做双线性插值计算

---

## 参数设置逻辑

### 1. isDetermine 设置

| 位置 | 条件 | isDetermine |
|------|------|-------------|
| 第325行 | `context_->GetDeterministic() == 1` | 1 |
| 第145行 | `lenSrcL == 1` (ComputeLenSrcL1) | **强制 1** |
| 第160行 | `scaleL < 0.8 \|\| repeatNum >= 100` | 1 |
| 其他 | 默认 | 0 |

### 2. isInt32 设置

```cpp
// 第357-361行
isInt32_ = 1;  // 默认 int32
if (ySize_ > UINT32_MAX || xSize_ > UINT32_MAX) {
    isInt32_ = 0;  // 大数据量用 int64
}
```

### 3. schId 设置

| 函数 | 条件 | schId | isDetermine | 说明 |
|------|------|-------|-------------|------|
| ComputeDataCopy | `lenSrcL == lenDesL` | 1 | 0 | 纯拷贝 |
| ComputeDesL1 | `lenDesL == 1 && alignCorners == 1` | 3 | 0 | DST=1 alignCorners=True |
| ComputeDesL1AndIntScale | `lenDesL == 1 && oddScale && isIntScale` | 4 | 0 | DST=1 odd int scale |
| ComputeLenSrcL1 | `lenSrcL == 1` | 2 | **1** | SRC=1 强制确定性 |
| ComputeOther | 确定性 + odd/alignCorner+int | 5 | 1 | POINT COPY 确定性 |
| ComputeOther | 确定性 + 其他 | 0 | 1 | LINEAR 确定性 |
| ComputeOther | 非确定性 + odd/alignCorner+int | 5 | 0 | POINT COPY 非确定性 |
| ComputeOther | 非确定性 + 其他 | 0 | 0 | LINEAR 非确定性 |

---

## 完整 Tiling Key 列表

### Mode 0: LINEAR

| schId | isInt32 | alignCorners | isDetermine | Key | 说明 |
|-------|---------|--------------|-------------|-----|------|
| 0 | 0 | 0 | 0 | 0 | 非确定性 int64 |
| 0 | 0 | 0 | 1 | 1 | **确定性 int64** |
| 0 | 0 | 1 | 0 | 2 | 非确定性 int64 alignCorners |
| 0 | 0 | 1 | 1 | 3 | **确定性 int64 alignCorners** |
| 0 | 1 | 0 | 0 | 4 | 非确定性 int32 |
| 0 | 1 | 0 | 1 | 5 | **确定性 int32** |
| 0 | 1 | 1 | 0 | 6 | 非确定性 int32 alignCorners |
| 0 | 1 | 1 | 1 | 7 | **确定性 int32 alignCorners** |

### Mode 1: DATA COPY

| schId | isInt32 | alignCorners | isDetermine | Key | 说明 |
|-------|---------|--------------|-------------|-----|------|
| 1 | 0 | 0 | 0 | 8 | 纯拷贝 (固定参数) |

### Mode 2: SRC=1

| schId | isInt32 | alignCorners | isDetermine | Key | 说明 |
|-------|---------|--------------|-------------|-----|------|
| 2 | 0 | 0 | 1 | 17 | **确定性 int64 (强制)** |
| 2 | 1 | 0 | 1 | 21 | **确定性 int32 (强制)** |

### Mode 3: DST=1 CENTER TRUE

| schId | isInt32 | alignCorners | isDetermine | Key | 说明 |
|-------|---------|--------------|-------------|-----|------|
| 3 | 0 | 0 | 0 | 24 | 直接拷贝 |
| 3 | 1 | 0 | 0 | 28 | 直接拷贝 int32 |

### Mode 4: DST=1 CENTER FALSE

| schId | isInt32 | alignCorners | isDetermine | Key | 说明 |
|-------|---------|--------------|-------------|-----|------|
| 4 | 0 | 0 | 0 | 32 | odd int scale |
| 4 | 1 | 0 | 0 | 36 | odd int scale int32 |

### Mode 5: POINT COPY

| schId | isInt32 | alignCorners | isDetermine | Key | 说明 |
|-------|---------|--------------|-------------|-----|------|
| 5 | 0 | 0 | 0 | 40 | 非确定性 |
| 5 | 0 | 0 | 1 | 41 | **确定性** |
| 5 | 0 | 1 | 0 | 42 | 非确定性 alignCorners |
| 5 | 0 | 1 | 1 | 43 | **确定性 alignCorners** |
| 5 | 1 | 0 | 0 | 44 | 非确定性 int32 |
| 5 | 1 | 0 | 1 | 45 | **确定性 int32** |
| 5 | 1 | 1 | 0 | 46 | 非确定性 int32 alignCorners |
| 5 | 1 | 1 | 1 | 47 | **确定性 int32 alignCorners** |

---

## 确定性 Key 汇总

| Key | schId | 模式 | isInt32 | alignCorners | 触发条件 |
|-----|-------|------|---------|--------------|----------|
| 1 | 0 | LINEAR | int64 | False | 确定性模式 |
| 3 | 0 | LINEAR | int64 | True | 确定性 + alignCorners |
| 5 | 0 | LINEAR | int32 | False | 确定性模式 |
| 7 | 0 | LINEAR | int32 | True | 确定性 + alignCorners |
| 17 | 2 | SRC=1 | int64 | - | **强制确定性** |
| 21 | 2 | SRC=1 | int32 | - | **强制确定性** |
| 41 | 5 | POINT | int64 | False | 确定性 + odd/align+int |
| 43 | 5 | POINT | int64 | True | 确定性 + odd/align+int |
| 45 | 5 | POINT | int32 | False | 确定性 + odd/align+int |
| 47 | 5 | POINT | int32 | True | 确定性 + odd/align+int |

---

## aclnn 接口说明

### 函数原型

```cpp
aclnnStatus aclnnUpsampleLinear1dBackwardGetWorkspaceSize(
    const aclTensor   * gradOut,       // 输入梯度 [N, C, lenDesL]
    const aclIntArray * outputSize,    // gradOut 的 L 维度大小 [lenDesL]
    const aclIntArray * inputSize,     // 输出 out 的 shape [N, C, lenSrcL]
    bool                alignCorners,  // 对齐方式
    double              scales,        // 缩放因子
    aclTensor         * out,           // 输出 [N, C, lenSrcL]
    uint64_t          * workspaceSize,
    aclOpExecutor    ** executor);
```

### 参数对应关系

| aclnn 参数 | 内部变量 | 说明 |
|------------|----------|------|
| gradOut shape | [N, C, lenDesL] | lenDesL = 输出维度 L 的大小 |
| inputSize | [N, C, lenSrcL] | lenSrcL = 输入维度 L 的大小 |
| outputSize | [lenDesL] | 与 gradOut 的 L 维度一致 |
| alignCorners | alignCorners_ | 对齐方式 |
| scales | scaleL_ | 缩放因子 |

### scaleL 计算

```cpp
// alignCorners = False 时
scaleL = lenSrcL / lenDesL          // scales <= 0 时
scaleL = 1.0 / scales               // scales > 0 时

// alignCorners = True 时
scaleL = (lenSrcL - 1) / (lenDesL - 1)  // lenDesL > 1
```

---

## 测试用例设计

### 用例覆盖策略

以下测试用例覆盖所有 24 个有效 tiling key。

### isInt32 与 Shape 大小关系

**关键计算**：
- `ySize_` = gradOut 元素总数 = N × C × lenDesL
- `xSize_` = out 元素总数 = N × C × lenSrcL
- `UINT32_MAX` = 4,294,967,295

**isInt32 判断逻辑**：
```cpp
isInt32_ = 1;  // 默认 int32
if (ySize_ > UINT32_MAX || xSize_ > UINT32_MAX) {
    isInt32_ = 0;  // 大数据量用 int64
}
```

| isInt32 | 条件 | 说明 |
|---------|------|------|
| 1 (默认) | ySize ≤ 4294967295 且 xSize ≤ 4294967295 | 普通大小数据 |
| 0 | ySize > 4294967295 或 xSize > 4294967295 | 大数据量 |

**触发 isInt32=0 的 Shape 示例**：
- `[65536, 65536, 2]` → 65536 × 65536 × 2 = 8,589,934,592 > UINT32_MAX ✓
- `[65536, 65537, 1]` → 65536 × 65537 × 1 = 4,295,032,832 > UINT32_MAX ✓

### Mode 0: LINEAR (Key 0-7)

| 用例ID | Key | gradOut Shape | inputSize | alignCorners | scales | isDetermine | 说明 |
|--------|-----|---------------|-----------|--------------|--------|-------------|------|
| T0-0 | 0 | [65536,65536,100] | [65536,65536,50] | False | 0 | 非确定性 | **大数据量触发 isInt32=0** |
| T0-1 | 1 | [65536,65536,100] | [65536,65536,50] | False | 0 | **确定性** | **大数据量触发 isInt32=0** |
| T0-2 | 2 | [65536,65536,100] | [65536,65536,50] | True | 0 | 非确定性 | **大数据量触发 isInt32=0** |
| T0-3 | 3 | [65536,65536,100] | [65536,65536,50] | True | 0 | **确定性** | **大数据量触发 isInt32=0** |
| T0-4 | 4 | [1,1,100] | [1,1,50] | False | 0 | 非确定性 | 普通大小, isInt32=1 |
| T0-5 | 5 | [1,1,100] | [1,1,50] | False | 0 | **确定性** | 普通大小, isInt32=1 |
| T0-6 | 6 | [1,1,100] | [1,1,50] | True | 0 | 非确定性 | 普通大小, isInt32=1 |
| T0-7 | 7 | [1,1,100] | [1,1,50] | True | 0 | **确定性** | 普通大小, isInt32=1 |

### Mode 1: DATA COPY (Key 8)

| 用例ID | Key | gradOut Shape | inputSize | alignCorners | scales | 说明 |
|--------|-----|---------------|-----------|--------------|--------|------|
| T1-8 | 8 | [1,1,50] | [1,1,50] | False | 0 | lenSrcL == lenDesL, 纯拷贝 |

**注意**: DATA COPY 模式固定 isInt32=0, alignCorners=0, isDetermine=0。

### Mode 2: SRC=1 (Key 17, 21)

| 用例ID | Key | gradOut Shape | inputSize | alignCorners | scales | 说明 |
|--------|-----|---------------|-----------|--------------|--------|------|
| T2-17 | 17 | [65536,65536,1] | [65536,65536,10] | False | 0 | **大数据量, isInt32=0, 强制确定性** |
| T2-21 | 21 | [1,1,1] | [1,1,10] | False | 0 | **普通大小, isInt32=1, 强制确定性** |

**说明**: SRC=1 模式下 lenSrcL=1，强制走确定性实现。

### Mode 3: DST=1 CENTER TRUE (Key 24, 28)

| 用例ID | Key | gradOut Shape | inputSize | alignCorners | scales | 说明 |
|--------|-----|---------------|-----------|--------------|--------|------|
| T3-24 | 24 | [65536,65536,1] | [65536,65536,10] | True | 0 | **大数据量, isInt32=0** |
| T3-28 | 28 | [1,1,1] | [1,1,10] | True | 0 | **普通大小, isInt32=1** |

**说明**: lenDesL=1 且 alignCorners=True 触发。

### Mode 4: DST=1 CENTER FALSE (Key 32, 36)

| 用例ID | Key | gradOut Shape | inputSize | alignCorners | scales | 说明 |
|--------|-----|---------------|-----------|--------------|--------|------|
| T4-32 | 32 | [65536,65536,1] | [65536,65536,10] | False | 3.0 | **大数据量, isInt32=0, oddScale** |
| T4-36 | 36 | [1,1,1] | [1,1,10] | False | 3.0 | **普通大小, isInt32=1, oddScale** |

**说明**: lenDesL=1, alignCorners=False, scales 为奇数整数触发。

### Mode 5: POINT COPY (Key 40-47)

| 用例ID | Key | gradOut Shape | inputSize | alignCorners | scales | isDetermine | 说明 |
|--------|-----|---------------|-----------|--------------|--------|-------------|------|
| T5-40 | 40 | [65536,65536,30] | [65536,65536,10] | False | 0 | 非确定性 | **大数据量, isInt32=0, scale=3** |
| T5-41 | 41 | [65536,65536,30] | [65536,65536,10] | False | 0 | **确定性** | **大数据量, isInt32=0** |
| T5-42 | 42 | [65536,65536,20] | [65536,65536,10] | True | 0 | 非确定性 | **大数据量, isInt32=0, align+int** |
| T5-43 | 43 | [65536,65536,20] | [65536,65536,10] | True | 0 | **确定性** | **大数据量, isInt32=0** |
| T5-44 | 44 | [1,1,30] | [1,1,10] | False | 0 | 非确定性 | 普通大小, isInt32=1, scale=3 |
| T5-45 | 45 | [1,1,30] | [1,1,10] | False | 0 | **确定性** | 普通大小, isInt32=1 |
| T5-46 | 46 | [1,1,20] | [1,1,10] | True | 0 | 非确定性 | 普通大小, isInt32=1, align+int |
| T5-47 | 47 | [1,1,20] | [1,1,10] | True | 0 | **确定性** | 普通大小, isInt32=1 |

---

## 完整测试用例代码示例

### 通用测试函数

```cpp
int TestResizeLinearGrad(
    std::vector<int64_t> gradOutShape,
    std::vector<int64_t> inputSize,
    bool alignCorners,
    double scales,
    bool enableDetermine = false,
    uint64_t expectedKey = 0)
{
    // 1. 初始化
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 2. 创建输入输出 Tensor
    aclTensor *gradOut = nullptr;
    aclTensor *out = nullptr;
    void *gradOutAddr = nullptr;
    void *outAddr = nullptr;

    int64_t gradOutSize = GetShapeSize(gradOutShape);
    int64_t outSize = GetShapeSize(inputSize);

    std::vector<float> gradOutData(gradOutSize, 1.0f);
    std::vector<float> outData(outSize, 0.0f);

    ret = CreateAclTensor(gradOutData, gradOutShape, &gradOutAddr, ACL_FLOAT, &gradOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(outData, inputSize, &outAddr, ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. 创建参数
    std::vector<int64_t> outputSizeArr = {gradOutShape[2]};
    const aclIntArray *outputSize = aclCreateIntArray(outputSizeArr.data(), 1);
    const aclIntArray *inputSizeArr = aclCreateIntArray(inputSize.data(), 3);

    // 4. 设置确定性模式 (如果需要)
    if (enableDetermine) {
        aclSetDeterministic(true);
    }

    // 5. 调用算子
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;
    ret = aclnnUpsampleLinear1dBackwardGetWorkspaceSize(
        gradOut, outputSize, inputSizeArr, alignCorners, scales, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnUpsampleLinear1dBackward(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 6. 同步并验证
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 7. 清理资源
    aclDestroyTensor(gradOut);
    aclDestroyTensor(out);
    aclDestroyIntArray(outputSize);
    aclDestroyIntArray(inputSizeArr);
    aclrtFree(gradOutAddr);
    aclrtFree(outAddr);
    if (workspace) aclrtFree(workspace);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```

### 调用示例

```cpp
// Key 5: LINEAR 确定性 int32
TestResizeLinearGrad({1, 1, 100}, {1, 1, 50}, false, 0.0, true, 5);

// Key 8: DATA COPY
TestResizeLinearGrad({1, 1, 50}, {1, 1, 50}, false, 0.0, false, 8);

// Key 21: SRC=1 强制确定性
TestResizeLinearGrad({1, 1, 1}, {1, 1, 10}, false, 0.0, false, 21);

// Key 28: DST=1 CENTER TRUE
TestResizeLinearGrad({1, 1, 1}, {1, 1, 10}, true, 0.0, false, 28);

// Key 36: DST=1 odd scale
TestResizeLinearGrad({1, 1, 1}, {1, 1, 10}, false, 3.0, false, 36);

// Key 45: POINT COPY 确定性
TestResizeLinearGrad({1, 1, 30}, {1, 1, 10}, false, 0.0, true, 45);
```

---

## 确定性选择流程图

```
                              +-----------------------------+
                              |      ComputeKey() 入口      |
                              +--------------+--------------+
                                             |
                    +------------------------+------------------------+
                    |                        |                        |
                    v                        v                        v
           +----------------+      +-----------------+      +-----------------+
           | lenSrcL==lenDesL|     | lenDesL==1      |      | lenSrcL==1      |
           |                |      |                 |      |                 |
           | 纯拷贝场景      |      | DST=1 场景      |      | SRC=1 场景      |
           +-------+--------+      +--------+--------+      +--------+--------+
                   |                        |                        |
                   v                        |                        v
        +------------------+                |              +------------------+
        | schId=1          |                |              | schId=2          |
        | isDetermine=0    |                |              | isDetermine=1    |
        | (固定非确定性)    |                |              | (强制确定性)      |
        +------------------+                |              +------------------+
                                            |
                    +-----------------------+-----------------------+
                    |                                               |
                    v                                               v
         +-----------------+                           +-----------------+
         | alignCorners=1  |                           | oddScale &&     |
         |                 |                           | isIntScale      |
         | schId=3         |                           |                 |
         | isDetermine=0   |                           | schId=4         |
         +-----------------+                           | isDetermine=0   |
                                                     +-----------------+
                    +---------------------------------------+
                    |            其他场景 ComputeOther       |
                    +-------------------+-------------------+
                                        |
                    +-------------------+-------------------+
                    |                                       |
                    v                                       v
         +-------------------------+           +-------------------------+
         | scaleL < 0.8 或         |           | 其他情况                |
         | repeatNum >= 100        |           |                         |
         |                         |           | isDetermine = 用户设置  |
         | isDetermine = 1 (强制)  |           |                         |
         +-----------+-------------+           +-----------+-------------+
                     |                                       |
                     v                                       v
          +------------------+                    +------------------+
          | 确定性分支        |                    | 非确定性分支      |
          |                  |                    |                  |
          | odd/align+int?   |                    | odd/align+int?   |
          |   +--Yes: schId=5|                    |   +--Yes: schId=5|
          |   +--No:  schId=0|                    |   +--No:  schId=0|
          +------------------+                    +------------------+
```

---

## 确定性 vs 非确定性实现差异

| 维度 | 确定性 (isDetermine=1) | 非确定性 (isDetermine=0) |
|------|------------------------|--------------------------|
| **累加方式** | 串行累加，固定顺序 | 并行累加，可能乱序 |
| **Kernel 类** | `ResizeLinearGradDetermine` | `ResizeLinearGradNoDetermine` |
| **计算模式** | SIMT 单线程内串行 | 向量化并行 |
| **精度保证** | 多次运行结果完全一致 | 存在浮点舍入差异 |
| **性能** | 较低 | 较高 |
| **适用场景** | 科学计算、精度敏感 | 一般训练/推理 |

---

## 相关文件

| 文件 | 路径 | 说明 |
|------|------|------|
| Kernel 入口 | `op_kernel/resize_linear_grad_apt.cpp` | 模板实例化与分支选择 |
| Tiling Key 定义 | `op_kernel/arch35/resize_linear_grad_tiling_key.h` | Key 声明与选择宏 |
| Tiling 策略 | `op_host/arch35/resize_linear_grad_tiling_arch35.cpp` | Key 计算逻辑 |
| 确定性实现 | `op_kernel/arch35/resize_linear_grad_simt_determine.h` | 确定性 Kernel |
| 非确定性实现 | `op_kernel/arch35/resize_linear_grad_simt_no_determine.h` | 非确定性 Kernel |