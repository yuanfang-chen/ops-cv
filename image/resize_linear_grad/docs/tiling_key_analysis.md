# resize_linear_grad 算子 Tiling Key 分析

## 概述

本文档分析 `resize_linear_grad_apt.cpp` 算子的确定性/非确定性模板 tiling key 机制。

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