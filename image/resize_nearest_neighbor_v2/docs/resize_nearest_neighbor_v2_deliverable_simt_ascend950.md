# SIMT 算子框架说明（仅框架，仅 SIMT 相关）

本文档只描述 **Tiling → Kernel 的框架机制**，且只保留 **SIMT 分支** 涉及的部分，不涉及算子具体计算逻辑。

---

## 1. 数据流（仅 SIMT 路径）

```
Host Tiling（图编译）                    运行时                         Kernel
────────────────────────────────────────────────────────────────────────────────
op_host/arch35/                        框架保存                          op_kernel/
  tiling_base.cpp                         · tiling buffer 地址              resize_nearest_neighbor_v2_apt.cpp
  · 填 TilingData                         · tilingKey (uint64)               · 参数 GM_ADDR tiling = buffer 地址
  · SaveToBuffer → RawTilingData          · BlockDim                         · GET_TILING_DATA(tilingData, tiling)
  · SetBlockDim(realCoreNum)        ──────► 按 tilingKey 选 kernel 二进制 ────► · if constexpr(schId==SIMT) → Simt::Init/Process
  · SetTilingKey(GET_TPL_TILING_KEY(...))    启动时传入 tiling 作为第 5 参数      schId/format/... 为编译期常量
```

- **Tiling 内容**：通过一块 **tiling buffer** 传到 kernel（框架把该 buffer 的 GM 地址作为 kernel 第 5 个参数传入）。
- **选哪条路径**：由 **tilingKey** 在编译期决定；每个 key 对应一个 kernel 模板实例，SIMT 对应 schId=3/4/5。

---

## 2. 仅 SIMT 相关的文件

| 角色       | 文件 |
|------------|------|
| Host Tiling 数据结构 | `op_host/arch35/resize_nearest_neighbor_v2_tiling_base.h` |
| Host Tiling 逻辑入口 | `op_host/arch35/resize_nearest_neighbor_v2_tiling.cpp` |
| Host Tiling 实现     | `op_host/arch35/resize_nearest_neighbor_v2_tiling_base.cpp` |
| 模板 Key 声明        | `op_kernel/arch35/resize_nearest_neighbor_v2_tiling_key.h` |
| Kernel 入口          | `op_kernel/resize_nearest_neighbor_v2_apt.cpp` |
| SIMT 实现           | `op_kernel/arch35/resize_nearest_neighbor_v2_simt.h` |

---

## 3. Host 侧：TilingData 与写入、tilingKey

### 3.1 TilingData 结构（与 Kernel 共用布局）

**文件**：`op_host/arch35/resize_nearest_neighbor_v2_tiling_base.h`

```cpp
#include "register/tilingdata_base.h"

BEGIN_TILING_DATA_DEF(ResizeNearestNeighborV2TilingData)
 TILING_DATA_FIELD_DEF(int64_t, realCoreNum);
 TILING_DATA_FIELD_DEF(int64_t, splitBlockFactor);
 TILING_DATA_FIELD_DEF(int64_t, splitBlockTailFactor);
 TILING_DATA_FIELD_DEF(float, scaleW);
 TILING_DATA_FIELD_DEF(float, scaleH);
 // ... 其他字段
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ResizeNearestNeighborV2, ResizeNearestNeighborV2TilingData);
```

- `BEGIN_TILING_DATA_DEF` / `TILING_DATA_FIELD_DEF`（来自 `register/tilingdata_base.h`）：生成带 get/set 和序列化布局的结构体；**Host 与 Kernel 用同一布局**，才能从同一块 buffer 解析。

### 3.2 写入 buffer 并设置 BlockDim、tilingKey

**文件**：`op_host/arch35/resize_nearest_neighbor_v2_tiling_base.cpp`（在 `FillTilingData()` 末尾）

```cpp
tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                         context_->GetRawTilingData()->GetCapacity());
context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());

context_->SetBlockDim(tilingData_.get_realCoreNum());
const uint64_t tilingKey = GET_TPL_TILING_KEY(schId_, (uint64_t)format_, (uint64_t)alignCorners_,
                                              (uint64_t)halfPixelCenters_, idxUseInt32_);
context_->SetTilingKey(tilingKey);
```

- **SaveToBuffer / SetDataSize**：把 TilingData 写入框架提供的 RawTilingData，并告知有效长度。
- **SetBlockDim**：参与执行的 core 数（SIMT 时即 realCoreNum）。
- **SetTilingKey**：框架用该 uint64 在编译/加载时选出对应的 kernel 模板实例（含 SIMT 的 schId=3/4/5）。

---

## 4. tilingKey 与模板 Key 宏（编译期选 SIMT 实例）

**文件**：`op_kernel/arch35/resize_nearest_neighbor_v2_tiling_key.h`

```cpp
#include "ascendc/host_api/tiling/template_argument.h"

// SIMT 对应的 schId 取值
#define TPL_SCH_MODE_SIMT_COMMON 3
#define TPL_SCH_MODE_SIMT_INPUT_EQ_OUTPUT 4
#define TPL_SCH_MODE_SIMT_INPUT_EQ_ONE 5

#define RESIZE_NEAREST_NEIGHBOR_V2_TPL_KEY_DECL()                           \
    ASCENDC_TPL_UINT_DECL(schId, ..., TPL_SCH_MODE_SIMT_COMMON, ...),     \
    ASCENDC_TPL_UINT_DECL(format, ...),                                     \
    ASCENDC_TPL_UINT_DECL(alignCorners, ...),                               \
    ASCENDC_TPL_UINT_DECL(halfPixelCenters, ...),                           \
    ASCENDC_TPL_UINT_DECL(idxInt32, ...)

ASCENDC_TPL_ARGS_DECL(ResizeNearestNeighborV2, RESIZE_NEAREST_NEIGHBOR_V2_TPL_KEY_DECL());
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(RESIZE_NEAREST_NEIGHBOR_V2_TPL_KEY_SEL()));
```

- **GET_TPL_TILING_KEY(schId, format, alignCorners, halfPixelCenters, idxInt32)**（Host 调用）：把 5 个维度打包成一个 **uint64**（实现来自 `template_argument.h`）。
- **ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_UINT_DECL**：声明“模板维度及取值”，用于为每个 (schId, format, …) 组合编译一个 kernel 实例；SIMT 即 schId=3/4/5 的实例。
- **ASCENDC_TPL_SEL**：声明参与编译的 key 组合。  
运行时框架根据 Tiling 阶段设置的 tilingKey 选择已编译好的 kernel 二进制，**不需要在 kernel 里再解析 tilingKey**。

---

## 5. Kernel 侧：拿到 Tiling、SIMT 分支

**文件**：`op_kernel/resize_nearest_neighbor_v2_apt.cpp`

```cpp
template <uint64_t schId, uint64_t format, uint64_t alignCorners, uint64_t halfPixelCenters, uint64_t idxInt32>
__global__ __aicore__ void resize_nearest_neighbor_v2(GM_ADDR x, GM_ADDR size, GM_ADDR y,
                                                     GM_ADDR workspace, GM_ADDR tiling)
{
    // ...
    GET_TILING_DATA(tilingData, tiling);   // 从 GM 上 tiling 地址解析到本地 tilingData

    // SIMT 分支（schId 为 3/4/5 时）
    if constexpr (idxInt32) {
        ResizeNearestNeighborV2::ResizeNearestNeighborV2Simt<DTYPE_X, uint32_t, format, schId, alignCorners, halfPixelCenters> op;
        op.Init(x, size, y, &tilingData);
        op.Process();
    } else {
        ResizeNearestNeighborV2::ResizeNearestNeighborV2Simt<DTYPE_X, uint64_t, format, schId, alignCorners, halfPixelCenters> op;
        op.Init(x, size, y, &tilingData);
        op.Process();
    }
}
```

- **GM_ADDR tiling**：框架传入的 tiling buffer 的 GM 地址（第 5 个参数）。
- **GET_TILING_DATA(tilingData, tiling)**：框架宏（`kernel_tiling/kernel_tiling.h`），从 `tiling` 指向的 GM 按与 Host 一致的布局解析到本地 `tilingData`，kernel 内用 `tilingData.realCoreNum`、`tilingData.scaleH` 等访问。
- **template &lt;schId, format, ...&gt;**：编译期常量，与 tilingKey 一一对应；`if constexpr` 只走 SIMT 或只走其他路径，无运行时 key 解析。

---

## 6. 框架小结（仅 SIMT 相关）

| 环节 | 文件/宏 | 作用 |
|------|---------|------|
| TilingData 定义 | `resize_nearest_neighbor_v2_tiling_base.h`，`BEGIN_TILING_DATA_DEF` / `TILING_DATA_FIELD_DEF` | Host 与 Kernel 共用布局 |
| 写 buffer + 设 key | `resize_nearest_neighbor_v2_tiling_base.cpp`，`SaveToBuffer`、`SetDataSize`、`SetBlockDim`、`SetTilingKey(GET_TPL_TILING_KEY(...))` | 把 Tiling 交给框架，并指定 kernel 实例 |
| 模板 key 声明 | `resize_nearest_neighbor_v2_tiling_key.h`，`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` | 参与多态编译，SIMT 对应 schId=3/4/5 |
| 框架 | 运行时 | 存 tiling buffer 与 tilingKey；启动时传 tiling 的 GM 地址，按 tilingKey 选 kernel |
| Kernel 读 Tiling | `resize_nearest_neighbor_v2_apt.cpp`，`GET_TILING_DATA(tilingData, tiling)` | 从 GM 解析 TilingData 到本地 |
| SIMT 分支 | 同上，`template<...>` + `if constexpr` + `ResizeNearestNeighborV2Simt::Init/Process` | 编译期固定为 SIMT 实例，用 `&tilingData` 执行 |
