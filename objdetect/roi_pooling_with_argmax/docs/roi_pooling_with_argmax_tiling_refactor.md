# roi_pooling_with_argmax Tiling 框架改造前后对比

本文档总结在参考 `ops-cv/image/col2im` 后，`roi_pooling_with_argmax` 在 **Tiling / TilingKey / TilingData / Kernel 入口** 等方面的前后写法差异。

**检视说明**：本文档已与当前代码实现核对。改造后描述以实际为准：Kernel 源文件为 `roi_pooling_with_argmax_apt.cpp`（与 Def 中 `opFile.value` 一致），Kernel 内直接持 `tilingData` 指针并 `VF_CALL<RoiPoolingWithArgmaxCompute<dT>>`，未引入 Simt 类；TilingKey 支持 FP32/FP16；已删除 `tiling_base.h` 并更新单测与 CMakeLists。

---

## 1. 总体架构对比

| 维度 | 改造前 | 改造后（对齐 col2im） |
|------|--------|------------------------|
| **Tiling 数据定义** | `op_host/arch35/` 下用 `BEGIN_TILING_DATA_DEF` + `TILING_DATA_FIELD_DEF` + `REGISTER_TILING_DATA_CLASS` 宏 | `op_kernel/arch35/` 下普通 C++ struct `RoiPoolingWithArgmaxRegBaseTilingData`，带 `toString()`，头宏 `_ROI_POOLING_WITH_ARGMAX_REGBASE_TILING_DATA_H_`，无宏注册 |
| **TilingKey** | 单常量（如 `TILING_KEY_SIMT_INT32 = 1`），在 tiling.cpp 里直接 `SetTilingKey(常量)` | 使用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL`，`ROI_POOLING_WITH_ARGMAX_TPL_FP32/FP16/BF16`，host 侧 `GET_TPL_TILING_KEY(dataTypeTilingKey_)` |
| **Tiling 流程** | 单函数内：读 shape/attr → 填局部 TilingData → `SaveToBuffer` + `SetTilingKey(常量)` | 独立 Tiling 类：`SetAttrParams` → `GetInputTensorInfo` → `GetPlatformInfo` → `InitTilingData` → `SetTilingData` → `SetTilingKey()` → `context_->SetTilingKey(GetTilingKey())` |
| **Kernel 入口** | 单 cpp，`GET_TILING_DATA` + `TILING_KEY_IS(1)` 分支调 compute | 模板：`template <uint64_t dType>`，`REGISTER_TILING_DEFAULT` + `GET_TILING_DATA`，`if constexpr (dType == ...)` 分支内直接 `VF_CALL<RoiPoolingWithArgmaxCompute<dT>>(..., tilingData->...)` |
| **Simt 侧** | 仅全局函数 `RoiPoolingWithArgmaxCompute`，参数由 kernel 从 tiling 解析后传入 | 仍为全局函数 `RoiPoolingWithArgmaxCompute<dT>`；Kernel 内持 `const RoiPoolingWithArgmaxRegBaseTilingData* tilingData`，直接传 `tilingData->channels` 等入参，未引入 Simt 类（与 col2im 的 Col2imSimt 类封装可选对齐） |

---

## 2. TilingKey 与 Tiling 数据

### 2.1 TilingKey

**改造前**

- 无独立 `tiling_key.h`，在 tiling.cpp 里写死常量，例如：
  - `constexpr uint64_t TILING_KEY_SIMT_INT32 = 1;`
  - `context->SetTilingKey(TILING_KEY_SIMT_INT32);`
- Kernel 侧：`TILING_KEY_IS(1)` 分支选择实现。

**改造后**

- 新增 `op_kernel/arch35/roi_pooling_with_argmax_tiling_key.h`：
  - 定义模板枚举：`ROI_POOLING_WITH_ARGMAX_TPL_FP32`、`ROI_POOLING_WITH_ARGMAX_TPL_FP16`、`ROI_POOLING_WITH_ARGMAX_TPL_BF16`（与 col2im 三 dtype 一致）。
  - 使用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL`（与 col2im 一致）。
- Host 侧：`GetDataTypeKey()` 得到 `dataTypeTilingKey_`（TYPE_MODE1/2/3 对应 fp32/fp16/bf16），再 `tilingKey_ = GET_TPL_TILING_KEY(dataTypeTilingKey_);`，最后 `context_->SetTilingKey(GetTilingKey())`。
- Kernel 侧：按模板参数 `dType` 用 `if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_FP32)` 等分支，不再用 `TILING_KEY_IS(1)`。

### 2.2 Tiling 数据结构

**改造前**

- 定义在 `op_host/arch35/roi_pooling_with_argmax_tiling_base.h`：
  - 使用 `BEGIN_TILING_DATA_DEF(RoiPoolingWithArgmaxTilingData)`、`TILING_DATA_FIELD_DEF(...)`、`END_TILING_DATA_DEF`、`REGISTER_TILING_DATA_CLASS(...)`。
  - 提供 `set_xxx` / `GetDataSize` / `SaveToBuffer` 等由宏生成的接口。
- 与 kernel 的“解析布局”强绑定，依赖同一套宏在 host/kernel 两侧一致。

**改造后**

- 定义在 `op_kernel/arch35/roi_pooling_with_argmax_tiling_data.h`：
  - 普通 struct：`RoiPoolingWithArgmaxRegBaseTilingData`，字段为 `int64_t`（channels, fmHeight, fmWidth, roiNumber, poolH, poolW）/ `float`（spatialH, spatialW）。
  - 头宏为 `_ROI_POOLING_WITH_ARGMAX_REGBASE_TILING_DATA_H_`（与 col2im 的 RegBase 命名风格一致）。
  - 仅增加 `toString()` 便于日志，无宏、无 set/get、无 SaveToBuffer。
- Host 侧通过 `context_->GetTilingData<RoiPoolingWithArgmaxRegBaseTilingData>()` 拿到指针直接写字段；Kernel 侧用 `REGISTER_TILING_DEFAULT(RoiPoolingWithArgmaxRegBaseTilingData)` + `GET_TILING_DATA(tilingDataIn, tiling)` 得到同一布局的结构体。

---

## 3. Tiling 流程（Host 侧）

### 3.1 改造前：单函数 + RawTilingData

```cpp
ge::graphStatus Tiling4RoiPoolingWithArgmax(gert::TilingContext* context) {
  // 1. 从 context 读 shape / 属性
  // 2. 局部变量 RoiPoolingWithArgmaxTilingData tilingData;
  // 3. tilingData.set_channels(...); set_fmHeight(...); ...
  // 4. 计算 blockNum，context->SetBlockDim(blockNum);
  // 5. context->SetTilingKey(TILING_KEY_SIMT_INT32);
  // 6. auto* rawTiling = context->GetRawTilingData();
  //    tilingData.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
  //    rawTiling->SetDataSize(tilingData.GetDataSize());
  // 7. 设置 workspace
}
```

- 特点：无独立 Tiling 类、无 `GetTilingData<>()`、无 `GetPlatformInfo`，BlockDim 在单函数内算完即设。

### 3.2 改造后：Tiling 类 + GetTilingData

```cpp
class RoiPoolingWithArgmaxTiling {
  // 成员：tilingData_ 指针、context_、以及各 shape/attr 缓存
  ge::graphStatus DoTiling();           // 总入口
  ge::graphStatus SetAttrParams();      // 从 attrs 读 pooled_h/w, spatial_scale_h/w
  ge::graphStatus GetInputTensorInfo(); // 读 input shape、dtype，GetDataTypeKey
  ge::graphStatus GetPlatformInfo();   // 拿 core 数、UB 大小、SetLocalMemorySize
  ge::graphStatus InitTilingData();    // context_->GetTilingData<...>()，memset
  void SetTilingData();                // 写 tilingData_ 各字段，SetBlockDim
  void SetTilingKey();                 // tilingKey_ = GET_TPL_TILING_KEY(dataTypeTilingKey_)
  uint64_t GetTilingKey();
  // ...
};

// 入口
static ge::graphStatus TilingForRoiPoolingWithArgmax(gert::TilingContext* context) {
  RoiPoolingWithArgmaxTiling tilingObj(context);
  return tilingObj.DoTiling();
}
```

- 特点：不再用 `GetRawTilingData()` / `SaveToBuffer`，改为 `GetTilingData<RoiPoolingWithArgmaxRegBaseTilingData>()` 拿到指针后直接赋值；TilingKey 由 `GET_TPL_TILING_KEY` 与 dtype 绑定。

---

## 4. Kernel 入口

### 4.1 改造前：单 kernel + TILING_KEY_IS

- 文件：`op_kernel/roi_pooling_with_argmax.cpp`（非 apt）。
- 入口：非模板 `__global__ __aicore__ void roi_pooling_with_argmax(x, rois, y, indices, workspace, tiling)`（7 参，含 `roi_actual_num` 等）。
- 逻辑：`GET_TILING_DATA(tilingData, tiling);` 后 `if (TILING_KEY_IS(1)) { Simt::VF_CALL<RoiPoolingWithArgmaxCompute<float>>(..., tilingData.channels, ...); }`。
- 无 `REGISTER_TILING_DEFAULT`。

### 4.2 改造后：模板 + REGISTER_TILING_DEFAULT

- 文件：`op_kernel/roi_pooling_with_argmax_apt.cpp`（与 Def 中 `ExtendCfgInfo("opFile.value", "roi_pooling_with_argmax_apt")` 一致）。
- 入口：`template <uint64_t dType> __global__ __aicore__ void roi_pooling_with_argmax(x, rois, roi_actual_num, y, indices, workspace, tiling)`（7 参）。
- 逻辑：
  - `REGISTER_TILING_DEFAULT(RoiPoolingWithArgmaxRegBaseTilingData);`
  - `GET_TILING_DATA(tilingDataIn, tiling);`，`const RoiPoolingWithArgmaxRegBaseTilingData* __restrict tilingData = &tilingDataIn;`
  - `if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_FP32)` 直接 `Simt::VF_CALL<RoiPoolingWithArgmaxCompute<float>>(..., tilingData->channels, ...)`；
  - `else if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_FP16)` 同理 `RoiPoolingWithArgmaxCompute<half>`；
  - `else if constexpr (dType == ROI_POOLING_WITH_ARGMAX_TPL_BF16)` 同理 `RoiPoolingWithArgmaxCompute<bfloat16_t>`。
- Def：`ExtendCfgInfo("opFile.value", "roi_pooling_with_argmax_apt")`，与 col2im 的 `col2im_apt` 用法一致；`OpAICoreConfig` 变量名为 `aicoreConfig`，仅保留 `DynamicCompileStaticFlag` / `DynamicRankSupportFlag` / `DynamicShapeSupportFlag`，与 col2im 一致。

---

## 5. Simt 侧封装

### 5.1 改造前

- 仅有一个全局函数模板：
  - `RoiPoolingWithArgmaxCompute<dT>(x, rois, y, argmax, channels, fm_height, ...)`。
- Kernel 里从 tiling 解析出各字段，再作为参数传入 `VF_CALL<RoiPoolingWithArgmaxCompute<float>>(dim3{1024,1,1}, x, rois, y, argmax, channels, fmHeight, ...)`。
- 无“Simt 类”、无 `Init`/`Process`，无持 `tiling` 指针。

### 5.2 改造后（当前实现）

- **未引入 Simt 类**：仍仅保留全局函数 `RoiPoolingWithArgmaxCompute<dT>`，参数列表不变。
- Kernel 内：`GET_TILING_DATA(tilingDataIn, tiling)` 得到 `RoiPoolingWithArgmaxRegBaseTilingData`，再用 `const RoiPoolingWithArgmaxRegBaseTilingData* tilingData = &tilingDataIn`，在各 `if constexpr` 分支内直接 `Simt::VF_CALL<RoiPoolingWithArgmaxCompute<float|half|bfloat16_t>>(dim3{1024,1,1}, x, rois, roi_actual_num, y, indices, tilingData->channels, ...)`。
- 与 col2im 的差异：col2im 使用 `Col2imSimt` 类（Init + Process 持 tiling 指针）；本算子采用“Kernel 内直接持 tilingData 指针并传参”的方式，TilingKey/TilingData/REGISTER_TILING_DEFAULT 已与 col2im 对齐，若需在形态上也与 col2im 的 Simt 类封装一致，可后续增加 `RoiPoolingWithArgmaxSimt` 类。

---

## 6. 文件与配置变更一览

| 类型 | 改造前 | 改造后 |
|------|--------|--------|
| TilingKey | 无独立文件，常量在 tiling.cpp | `op_kernel/arch35/roi_pooling_with_argmax_tiling_key.h`（FP32/FP16/BF16 三路） |
| TilingData | `op_host/arch35/roi_pooling_with_argmax_tiling_base.h`（宏定义） | `op_kernel/arch35/roi_pooling_with_argmax_tiling_data.h`（普通 struct，RegBase 头宏） |
| Tiling 类 | 无 | `op_host/arch35/roi_pooling_with_argmax_tiling_arch35.h` |
| Tiling 实现 | `roi_pooling_with_argmax_tiling.cpp`（单函数 + SaveToBuffer） | 同文件改为 Tiling 类 + GetTilingData + SetTilingKey，常量 ATTR_0/1/2/3、TYPE_MODE1/2/3 |
| Kernel 入口 | `op_kernel/roi_pooling_with_argmax.cpp`（非模板 + TILING_KEY_IS） | `op_kernel/roi_pooling_with_argmax_apt.cpp`（模板 + REGISTER_TILING_DEFAULT + if constexpr） |
| Simt 头文件 | 仅 compute 函数 | 仍仅 compute 函数，Kernel 内直接持 tilingData 指针传参 |
| Def | `opFile.value` = `roi_pooling_with_argmax_apt`，aiCoreConfig 等 | `opFile.value` = `roi_pooling_with_argmax_apt`，变量名 `aicoreConfig`，仅保留与 col2im 一致的 Flag |
| 删除 | - | `roi_pooling_with_argmax_tiling_base.h`；UT 中移除对 tiling_base 的引用及 `roi_pooling_with_argmax_tiling_base.cpp` |

---

## 7. 小结

- **TilingData**：由“宏 + 注册 + SaveToBuffer”改为“普通 struct `RoiPoolingWithArgmaxRegBaseTilingData` + GetTilingData 指针写入”，与 col2im 一致；头宏采用 RegBase 风格。
- **TilingKey**：由“单常量 + TILING_KEY_IS”改为“模板参数 FP32/FP16/BF16 + GET_TPL_TILING_KEY(dtype)”+ 模板 kernel 分支。
- **Tiling 流程**：由“单函数写 RawTilingData”改为“Tiling 类 + InitTilingData/SetTilingData/SetTilingKey”；属性常量与 col2im 一致（ATTR_0 等、TYPE_MODE1/2/3）。
- **Kernel**：由“单 cpp + 运行时 key 判断”改为“模板 + REGISTER_TILING_DEFAULT + GET_TILING_DATA + if constexpr”，直接持 `tilingData` 指针并传入 `VF_CALL<RoiPoolingWithArgmaxCompute<dT>>`。
- **Simt**：仍为“仅 compute 函数”；Kernel 内直接使用 `tilingData->xxx` 传参，未引入 Simt 类；若需与 col2im 的 Col2imSimt 形态完全一致，可后续增加 `RoiPoolingWithArgmaxSimt` 类。

整体上，改造后的写法与 `ops-cv/image/col2im` 的 tiling/tilingkey/tilingdata 及 kernel 入口方式保持一致；Simt 侧采用“Kernel 内持 tilingData 传参”的简化形式，便于后续维护与风格统一。
