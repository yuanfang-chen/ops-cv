# roi_pooling_with_argmax 算子核心逻辑说明（Tiling + Kernel）

本文档聚焦 **Tiling** 与 **Kernel** 两部分的核心逻辑，便于快速理解算子如何做分块规划与设备端计算。

---

## 1. 算子功能简述

- **输入**：特征图 `x` (NCHW)、ROI 框 `rois` [roi_number, 5]、可选 `roi_actual_num`。
- **输出**：池化结果 `y`、每个池化格点的最大值的索引 `argmax`。
- **含义**：对每个 ROI 在特征图上做空间划分，得到 `pooled_h × pooled_w` 个格子，每个格子内做 **max pooling**，并记录最大值在对应通道特征图上的**一维偏移**（argmax）。
- **属性**：`pooled_h`、`pooled_w`、`spatial_scale_h`、`spatial_scale_w`（将 ROI 坐标从输入图尺度映射到特征图尺度）。

---

## 2. 整体数据流

```
图编译期（Host）:
  InferShape / Def → Tiling 入口 Tiling4RoiPoolingWithArgmax
    → 读 input0/input1 shape、属性
    → 填 TilingData（channels, fmHeight, fmWidth, roiNumber, poolH, poolW, spatialH, spatialW）
    → 算 blockNum，SetBlockDim
    → SetTilingKey(TILING_KEY_SIMT_INT32)、TilingData 序列化写入 RawTilingData
    → 设置 Workspace 大小

运行时（Device）:
  Kernel 入口 roi_pooling_with_argmax(tiling 为第 5 参数)
    → GET_TILING_DATA(tilingData, tiling)
    → TILING_KEY_IS(1) 时调用 Simt::VF_CALL<RoiPoolingWithArgmaxCompute<float>>(...)
    → 每个线程按全局一维索引处理若干输出点，对每个点：取 ROI → 算 bin 范围 → 在 bin 内做 max+argmax → 写 y 与 argmax
```

---

## 3. Tiling 核心逻辑

**文件**：`op_host/arch35/roi_pooling_with_argmax_tiling.cpp`、`roi_pooling_with_argmax_tiling_base.h`。

### 3.1 TilingData 结构（与 Kernel 侧布局一致）

在 `roi_pooling_with_argmax_tiling_base.h` 中通过宏定义：

| 字段        | 类型     | 含义 |
|-------------|----------|------|
| channels    | uint64_t | 特征图通道数 C |
| fmHeight    | uint64_t | 特征图高 H |
| fmWidth     | uint64_t | 特征图宽 W |
| roiNumber   | uint64_t | ROI 数量 |
| poolH       | int64_t  | 池化输出高 pooled_h |
| poolW       | int64_t  | 池化输出宽 pooled_w |
| spatialH    | float    | 空间缩放 spatial_scale_h |
| spatialW    | float    | 空间缩放 spatial_scale_w |

这些字段在 Tiling 阶段从 Context 读出并写入缓冲区，Kernel 侧用 `GET_TILING_DATA` 按相同布局解析使用。

### 3.2 Tiling 入口步骤（Tiling4RoiPoolingWithArgmax）

1. **读 input0 特征图形状 (NCHW)**  
   校验 4 维，取 `channels = shape[1]`，`fmHeight = shape[2]`，`fmWidth = shape[3]`。

2. **读 input1 ROI 形状**  
   校验 `[roi_number, 5]`，取 `roiNumber = shape[0]`。

3. **读属性**  
   `pooled_h`、`pooled_w`、`spatial_scale_h`、`spatial_scale_w`（属性索引 0～3），校验 > 0。

4. **填 TilingData**  
   将上述 channels、fmHeight、fmWidth、roiNumber、poolH、poolW、spatialH、spatialW 写入 `RoiPoolingWithArgmaxTilingData`。

5. **计算 Block 数**  
   - **划分依据**：按**输出的一维展平下标**划分，不按 N/C/H/W 等维度切块。输出共有 `outputDataCount = roiNumber * channels * poolH * poolW` 个点，每个点对应一个下标 `idx ∈ [0, outputDataCount)`，Kernel 里由各 block 的线程以 grid-stride 方式共同覆盖这段下标。  
   - 输出元素总数：`outputDataCount = roiNumber * channels * poolH * poolW`  
   - 每 block 线程数：`threads = min(outputDataCount, 1024)`（与 Kernel 入口 `dim3{1024,1,1}` 一致）  
   - `blockNum = min(ceil(outputDataCount / threads), 64)`  
   - 调用 `context->SetBlockDim(blockNum)`。  
   - 即：block 数仅表示「有多少组 1024 线程」并行跑 grid-stride，每组内线程负责的 `idx = threadIdx + blockIdx*blockDim + k*(blockNum*blockDim)`，共同覆盖整段一维下标。

6. **写回 Tiling 结果**  
   - `SetTilingKey(TILING_KEY_SIMT_INT32)`（当前为 1）  
   - 将 TilingData 序列化到 `RawTilingData` 缓冲区，并设置 `SetDataSize`。

7. **Workspace**  
   `workspaceSizes[0] = 16 * 1024 * 1024`（16MB 系统预留）。

Tiling 不改变计算语义，只确定「有多少个 block」以及把 Kernel 需要的全局参数打包进 TilingData，供运行时 Kernel 使用。

---

## 4. Kernel 核心逻辑

**文件**：`op_kernel/roi_pooling_with_argmax.cpp`（入口）、`op_kernel/arch35/roi_pooling_with_argmax_simt.h`（SIMT 计算函数）。

### 4.1 Kernel 入口（roi_pooling_with_argmax）

- 从 `tiling` 指针解析出 `tilingData`（`GET_TILING_DATA`）。
- 若 `TILING_KEY_IS(1)`，则走 SIMT 分支：  
  `Simt::VF_CALL<RoiPoolingWithArgmaxCompute<float>>(dim3{1024,1,1}, x, rois, roi_actual_num, y, indices, threadNums, blockNums, tilingData)`。  
  这里线程/块配置与 Tiling 阶段 SetBlockDim 一致（kernel 侧可能从 tilingData 或生成代码中取得 threadNums/blockNums）。

### 4.2 SIMT 计算函数 RoiPoolingWithArgmaxCompute

**并行策略**：  
全局一维索引  
`idx = blockIdx.x * blockDim.x + threadIdx.x`，步长 `blockNum * threadNum`。  
即每个线程负责多个输出点（grid-stride loop），输出点总数为  
`count = roi_number * channels * pooled_h * pooled_w`。

**对单个输出点 (n, c, ph, pw) 的步骤**：

1. **从 idx 反解 (n, c, ph, pw)**  
   `pw = idx % poolW`，`ph = (idx / poolW) % poolH`，`c = (idx / poolW / poolH) % channels`，`n = idx / (poolW * poolH * channels)`。

2. **取当前 ROI**  
   `rois + n * 5`，得到 `[roi_batch_ind, x1, y1, x2, y2]`。  
   用 `spatial_scale_h/w` 将 (x1,y1,x2,y2) 映射到特征图坐标，并做 +1 的右/下闭区间处理，得到 `roi_x1, roi_y1, roi_x2, roi_y2`。  
   若 `roi_w <= 0` 或 `roi_h <= 0`，则跳过该点（不写 y/argmax）。

3. **当前格子在 ROI 内的浮点范围**  
   - `bin_size_w = roi_w / poolW`，`bin_size_h = roi_h / poolH`  
   - 当前格 (ph, pw) 在 ROI 内：  
     `[fx1, fy1] = [roi_x1 + pw*bin_size_w, roi_y1 + ph*bin_size_h]`  
     `[fx2, fy2] = [roi_x1 + (pw+1)*bin_size_w, roi_y1 + (ph+1)*bin_size_h]`

4. **映射到特征图整数范围**  
   - `bin_x1 = floor(fx1)`，`bin_y1 = floor(fy1)`  
   - `bin_x2 = ceil(fx2)`，`bin_y2 = ceil(fy2)`  
   - 再 clamp 到 `[0, fm_width]`、`[0, fm_height]`。  
   - 若 `bin_y2 <= bin_y1` 或 `bin_x2 <= bin_x1`，视为空 bin，该点输出 0，argmax 不写或保持 -1。

5. **在 bin 内做 Max + Argmax**  
   - 输入指针：当前 batch、当前通道的特征图  
     `offset_input = x + (roi_batch_ind * channels + c) * fmH * fmW`  
   - 在 `[bin_y1, bin_y2) × [bin_x1, bin_x2)` 上遍历，取最大值 `max_val` 及其在**该通道特征图内的线性偏移** `max_idx = h * fmW + w`。

6. **写回**  
   - `y[idx] = max_val`  
   - 若 `argmax != nullptr`，则 `argmax[idx] = (int32_t)max_idx`。

要点：  
- 每个输出点独立，仅依赖自己的 (n, c, ph, pw) 和全局常量；无 block 内同步。  
- argmax 是**通道内**的一维偏移，可用于反向或后续按通道解析坐标。

---

## 5. 关键文件一览

| 文件 | 职责 |
|------|------|
| `op_host/arch35/roi_pooling_with_argmax_tiling_base.h` | TilingData 宏定义、与 Kernel 一致的字段布局 |
| `op_host/arch35/roi_pooling_with_argmax_tiling.cpp` | Tiling 入口：读 shape/属性 → 填 TilingData → 算 blockNum → 写 buffer、SetBlockDim、SetTilingKey、Workspace |
| `op_kernel/roi_pooling_with_argmax.cpp` | Kernel 入口：GET_TILING_DATA → 按 TilingKey 调 SIMT 实现 |
| `op_kernel/arch35/roi_pooling_with_argmax_simt.h` | SIMT 核心：按一维 idx 做 grid-stride，对每个输出点做 ROI→bin→max+argmax→写 y/argmax |

---

## 6. 小结

- **Tiling**：只做「形状/属性读取 + 写 TilingData + 算 block 数 + 写 buffer/SetBlockDim/SetTilingKey/Workspace」，不涉及具体池化公式。  
- **Kernel**：一维并行、每个线程处理多个输出点；单点逻辑为「idx→(n,c,ph,pw) → ROI→bin 范围 → 在 bin 内 max+argmax → 写 y 和 argmax」。  
- **衔接**：TilingData 在 Host 序列化、在 Device 用 `GET_TILING_DATA` 解析，字段一致；BlockDim 与 Kernel 的 block 数一致，保证整张输出被覆盖。
