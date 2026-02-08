# Tiling 两种写法与编译期/运行时/框架说明

本文对比 **resize_nearest_neighbor_v2** 与 **roi_pooling_with_argmax** 的 Tiling 实现方式（当前二者已统一为同一套写法），并说明**编译期 / 运行时**分工以及**框架**在其中的角色。

---

## 1. 两种 Tiling 写法对比

ops-cv 里曾存在两种 Host Tiling 组织方式，当前推荐与 resize、roi_pooling 一致的一种。

### 1.1 写法一：自由函数 + 内部 Impl 类（当前统一写法）

| 项目 | 说明 |
|------|------|
| **代表算子** | resize_nearest_neighbor_v2、roi_pooling_with_argmax（当前） |
| **头文件 (tiling_base.h)** | 只暴露：TilingData 宏、CompileInfo 结构体、**自由函数声明** `Tiling4XxxForAscendC(context, compileInfo)`。不暴露任何 Tiling 实现类。 |
| **入口 (tiling.cpp)** | `Tiling4Xxx(context)` 内：取 `context->GetCompileInfo()`，直接调用 `Tiling4XxxForAscendC(context, compileInfo)`。**不经过任何 Registry**。 |
| **实现 (tiling_base.cpp)** | 内部定义类 `XxxAscendCTilingImpl`（**不继承** TilingBaseClass），实现 `Init(compileInfo)`、`DoTiling()`；自由函数内构造 Impl，依次调用 `Init`、`DoTiling`。 |
| **特点** | 无注册表、无虚表，调用链短；头文件干净，与 kernel 的对接方式与另一种写法一致。 |

**调用链示意：**

```
IMPL_OP_OPTILING 注册的 Tiling 入口
    → Tiling4Xxx(context)
        → GetCompileInfo()
        → Tiling4XxxForAscendC(context, compileInfo)
            → XxxAscendCTilingImpl(context).Init(compileInfo)
            → XxxAscendCTilingImpl.DoTiling()  // 填 TilingData、SaveToBuffer、SetBlockDim、SetTilingKey、Workspace
```

### 1.2 写法二：TilingBaseClass + TilingRegistry（旧/可选）

| 项目 | 说明 |
|------|------|
| **头文件** | 除 TilingData、CompileInfo 外，还声明继承 `Ops::Cv::OpTiling::TilingBaseClass` 的类（如 BaseTiling、SimtTiling），并依赖 `tiling_base/tiling_base.h`。 |
| **入口 (tiling.cpp)** | `Tiling4Xxx(context)` 内调用 `TilingRegistry::GetInstance().DoTilingImpl(context)`。由**框架**根据 op 类型、soc 版本查表，实例化已注册的 Tiling 类并执行其 `DoTiling()`。 |
| **实现** | 多个 .cpp 中实现各 Tiling 子类的虚函数（GetPlatformInfo、GetShapeAttrsInfo、DoOpTiling、PostTiling、GetTilingKey 等）；某处通过 `REGISTER_TILING_TEMPLATE("OpType", SimtTilingClass, priority)` 注册。 |
| **特点** | 支持多套 Tiling 策略（多态）、按 priority 尝试；依赖框架 TilingRegistry 与 tiling_base 基类，头文件与编译依赖更重。 |

**调用链示意：**

```
Tiling4Xxx(context)
    → TilingRegistry::DoTilingImpl(context)
        → 按 op_type + soc_version 查表
        → 创建已注册的 Tiling 子类实例（如 SimtTiling）
        → 基类 DoTiling()：GetPlatformInfo → GetShapeAttrsInfo → IsCapable → DoOpTiling → GetWorkspaceSize → PostTiling → SetTilingKey
```

当前 **roi_pooling_with_argmax** 已从写法二改为写法一，与 **resize_nearest_neighbor_v2** 对齐。

---

## 2. 编译期 vs 运行时

与 Tiling 相关的“何时发生”可以简化为：**图编译期（Host Tiling）**、**运行时（Kernel 执行）**，以及**二进制/模板选择（编译期决定，运行时使用）**。

### 2.1 图编译期（Host 侧）

| 阶段 | 发生时机 | 内容 |
|------|----------|------|
| **TilingPrepare** | 图编译 / 解析阶段 | 框架调用 `TilingParse<CompileInfo>`，在 Host 上取平台信息（core 数、UB 大小等），写入 `CompileInfo`（如 `core_num`、`ub_max_size`），供后续 Tiling 使用。 |
| **Tiling 执行** | 图编译期，为每个 op 做一次 Tiling | 框架调用已注册的 `Tiling(context)` → 我们的 `Tiling4XxxForAscendC(context, compileInfo)`。内部：读 shape/attr、算 TilingData、`SaveToBuffer` 写入 RawTilingData、`SetBlockDim`、`SetTilingKey`、写 Workspace 大小。 |
| **结果** | 仍属编译期 | 得到：① 一块 **tiling buffer**（内容为 TilingData 序列化）；② **tilingKey**（uint64）；③ **BlockDim**；④ **Workspace 大小**。框架保存这些，运行时不再重算。 |

### 2.2 运行时（Kernel 侧）

| 阶段 | 发生时机 | 内容 |
|------|----------|------|
| **Kernel 选择** | 启动/加载时 | 框架根据 **tilingKey** 在已编译/已加载的 kernel 二进制中选出对应模板实例（如 SIMT 对应某一 schId）。 |
| **Kernel 启动** | 每次执行该 op 时 | 框架把 **tiling buffer 的 GM 地址** 作为 kernel 的**第 5 个参数**（如 `GM_ADDR tiling`）传入；BlockDim 等也由框架按 Tiling 阶段结果下发。 |
| **Kernel 内** | 同一 kernel 执行中 | 使用 `GET_TILING_DATA(tilingData, tiling)` 从 GM 上的 buffer 解析出 TilingData，再按字段使用（如 threadNums、blockNums、poolH 等）。 |

### 2.3 编译期常量（模板 / tilingKey）

| 项目 | 说明 |
|------|------|
| **tiling_key.h** | 用 `ASCENDC_TPL_UINT_DECL`、`ASCENDC_TPL_ARGS_DECL`、`ASCENDC_TPL_SEL` 等声明**模板维度**（如 schId、format、alignCorners）。每个 (schId, format, …) 组合对应一个 **uint64 tilingKey**。 |
| **GET_TPL_TILING_KEY(...)** | Host 在 Tiling 结束时调用，把当前策略的维度值打包成一个 **tilingKey**，再 `SetTilingKey(tilingKey)` 交给框架。 |
| **Kernel 模板** | Kernel 侧为 `template <uint64_t schId, ...>`，**schId 等为编译期常量**；运行时框架按 tilingKey 选的二进制已固定 schId，无需在 kernel 内再解析 key。 |

总结：**谁在何时做什么**

- **编译期（图编译）**：TilingPrepare 填 CompileInfo；Tiling 填 TilingData、算 tilingKey、SetBlockDim/SetTilingKey/Workspace。
- **运行时**：框架按 tilingKey 选 kernel 二进制，把 tiling buffer 地址当第 5 参数传入；kernel 用 `GET_TILING_DATA` 解析 TilingData 使用。

---

## 3. 框架在 Tiling 中的角色

这里“框架”指 CANN 提供的、与 Tiling 和 Kernel 调度相关的接口与约定。

### 3.1 Host 侧框架提供的接口

| 接口/概念 | 提供方 | 作用 |
|-----------|--------|------|
| **gert::TilingContext** | 框架 | 图编译期 Tiling 的上下文：GetInputShape/GetOutputShape、GetAttrs、GetCompileInfo、GetRawTilingData()、SetBlockDim、SetTilingKey、GetWorkspaceSizes 等。 |
| **RawTilingData** | 框架 | 一块 buffer（GetData/GetCapacity/SetDataSize），算子把序列化后的 TilingData 写入此处；框架负责把该 buffer 的地址等信息传到运行时。 |
| **TilingParse / CompileInfo** | 框架 | TilingPrepare 阶段由框架调用，算子填 CompileInfo（如 core_num、ub_max_size），供后续 Tiling 使用。 |
| **IMPL_OP_OPTILING(OpType).Tiling(...).TilingParse<CompileInfo>(...)** | 框架宏 | 把该 op 的 Tiling 入口、TilingParse 注册到框架，框架在合适时机调用。 |
| **TilingRegistry（仅写法二）** | ops-cv 公共层 | 维护 op_type → Tiling 子类工厂的映射；DoTilingImpl 时查表并执行对应类的 DoTiling()。写法一不依赖 TilingRegistry。 |

### 3.2 Kernel 侧框架约定

| 约定 | 说明 |
|------|------|
| **第 5 参数为 tiling** | Kernel 入口函数签名为 `(GM_ADDR x, ..., GM_ADDR tiling)`，框架保证传入的即图编译期写好的 **tiling buffer 的 GM 地址**。 |
| **GET_TILING_DATA(tilingData, tiling)** | 框架/公共头提供的宏，从 `tiling` 指向的 GM 内存按与 Host **相同布局** 解析出 TilingData 结构体，供 kernel 内使用。 |
| **tilingKey 与二进制选择** | 框架根据 Tiling 阶段设置的 **tilingKey** 选择已编译的 kernel 模板实例（不同 tilingKey 对应不同 schId/策略的二进制），无需 kernel 内再解析 key。 |

### 3.3 两种写法对框架的依赖差异

| 依赖项 | 写法一（自由函数 + Impl） | 写法二（TilingBaseClass + Registry） |
|--------|----------------------------|---------------------------------------|
| TilingContext / RawTilingData / SetTilingKey / SetBlockDim | ✓ 使用 | ✓ 使用 |
| IMPL_OP_OPTILING、TilingParse、CompileInfo | ✓ 使用 | ✓ 使用 |
| kernel 第 5 参数、GET_TILING_DATA、tilingKey 选 kernel | ✓ 相同 | ✓ 相同 |
| TilingBaseClass、DoTiling() 虚函数流程 | ✗ 不用 | ✓ 使用 |
| TilingRegistry、REGISTER_TILING_TEMPLATE | ✗ 不用 | ✓ 使用 |
| tiling_base/tiling_base.h | ✗ 不 include | ✓ 需要 |

即：**与“图编译 ↔ 运行时”的对接方式**（TilingData、tilingKey、BlockDim、Workspace、kernel 第 5 参数）两种写法一致；差异仅在 **Host 内部** 是否用 TilingBaseClass + TilingRegistry 组织多态 Tiling。

---

## 4. 文件与职责速查（以当前写法一为例）

| 文件 | 职责 |
|------|------|
| **op_host/arch35/xxx_tiling_base.h** | TilingData 宏、CompileInfo 结构体、自由函数声明 `Tiling4XxxForAscendC`。 |
| **op_host/arch35/xxx_tiling.cpp** | Tiling 入口：GetCompileInfo → 调 `Tiling4XxxForAscendC`；TilingPrepare 填 CompileInfo；IMPL_OP_OPTILING 注册。 |
| **op_host/arch35/xxx_tiling_base.cpp** | 内部 Impl 类（Init、GetShapeAttrsInfo、DoTiling）、自由函数实现；DoTiling 内 SaveToBuffer、SetBlockDim、SetTilingKey、Workspace。 |
| **op_kernel/arch35/xxx_tiling_key.h** | 模板 key 声明（如 TPL_SCH_MODE_*）、GET_TPL_TILING_KEY 的维度；供 Host 设 key、Kernel 模板实例化。 |
| **op_kernel/xxx_apt.cpp（或主入口）** | Kernel 入口：`GET_TILING_DATA(tilingData, tiling)`，再按 schId 等调用对应 Simt/策略实现。 |

---

## 5. 小结

- **两种写法**：  
  - **写法一**：自由函数 + 内部 Impl 类，无 TilingBaseClass、无 TilingRegistry，与 resize、当前 roi_pooling 一致。  
  - **写法二**：TilingBaseClass + TilingRegistry，多态、可插拔多套 Tiling 策略，依赖更多。
- **编译期**：TilingPrepare 填 CompileInfo；Tiling 填 TilingData、算 tilingKey、SetBlockDim/SetTilingKey/Workspace；tilingKey 与 kernel 模板对应关系在编译/加载时确定。
- **运行时**：框架按 tilingKey 选 kernel，把 tiling buffer 地址当第 5 参数传入；kernel 用 GET_TILING_DATA 解析 TilingData。
- **框架**：提供 TilingContext、RawTilingData、SetTilingKey/SetBlockDim、TilingParse、kernel 传参与 GET_TILING_DATA 等；两种写法在这些接口上的用法一致，差异只在 Host 内部是否用基类+注册表组织代码。
