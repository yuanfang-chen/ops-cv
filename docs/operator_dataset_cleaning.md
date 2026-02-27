# 算子代码数据集清洗：可编译可测约束

## 约束

清洗产出的**单算子代码**必须满足：

- **能编译**：在 ops-cv 原有构建体系下可成功编译
- **能运行**：生成的库/可执行文件可正常加载与运行
- **测试通过**：该算子对应的 op_host / op_kernel / op_api 单测通过

## 设计原则

### 1. 不把“可交付物”做成单文件合并

若把多个 `.cpp`/`.h` 合并成一个大文件：

- 容易出现重复定义、宏/头文件顺序问题，难以保证编译通过
- 与现有 CMake、链接关系不一致，无法复用现有测试入口

因此：**用于编译和测试的交付物应保持原有目录与文件结构**（每个算子一个目录，内含 `op_host/`、`op_kernel/`、`tests/` 等），不要求“单文件可编译”。

### 2. 单算子 = 原仓库内的一个最小目录子集

- **“单算子”**：指该算子自己的源码目录（如 `objdetect/roi_pooling_with_argmax/`），包含：
  - `op_host/`（def、tiling、infershape、op_api 等）
  - `op_kernel/`（若存在）
  - `tests/`（该算子的 UT）
  - 本目录下的 `CMakeLists.txt` 等
- **编译与测试**：仍在**完整 ops-cv 源码树**中、用现有 CMake 完成；不要求“仅该算子一个目录即可独立 cmake 构建”。
- 公共依赖（如 `tiling_api`、`register`、`common/inc`、ASCEND 头文件等）继续通过顶层 CMake 的 `include_directories` / `target_link_libraries` 提供。

### 3. 训练用语料 vs 可编译可测交付物（可分离）

- **可编译可测交付物**：保持目录结构，用于“能编译、能跑、测试通过”的验证。
- **训练用语料**：可以在此基础上再做一层“只读”处理，例如：
  - 对单个算子做 `#include` 解析，递归拉取本仓/本包内头文件，生成“合并版”或“带依赖标注”的文本，**仅用于训练**；
  - 或使用预处理展开（`g++ -E`）后裁剪得到的单文件作语料。
- 语料是否单文件、是否合并头文件，不影响“可编译可测”的验收标准；验收只针对**未合并的目录 + 原构建系统**。

## 推荐流程

1. **清洗/导出**  
   - 按算子复制或整理其目录（可只保留该算子相关文件），保持 `op_host` / `op_kernel` / `tests` 结构不变。
2. **编译**  
   - 在 ops-cv 根目录下使用现有 CMake 配置与构建（需已配置好 ASCEND_DIR、依赖等），确保包含该算子的目标能成功编译。
3. **运行该算子单测**  
   - 使用 GTest 的 `--gtest_filter` 只跑该算子相关用例，例如：
     - op_host：`cv_op_host_ut --gtest_filter=*RoiPoolingWithArgmax*`
     - 其他 UT 可执行文件同理，按测试套件名或用例名过滤。
4. **判定**  
   - 编译成功 + 过滤后该算子用例全部通过 ⇒ 认为该算子“可编译、可运行、测试通过”。

## 使用脚本验证单算子 op_host UT

仓库提供脚本 `scripts/run_single_op_ut.sh`，用于在**已配置好且能整体编译通过**的环境下，只运行**指定算子的 op_host 单测**：

- 需先完成一次完整构建（或至少构建出 `cv_op_host_ut`）。
- 设置 `BUILD_PATH` 为构建目录，传入算子名（用于生成 gtest filter），例如：
  - `BUILD_PATH=/path/to/ops-cv/build ./scripts/run_single_op_ut.sh roi_pooling_with_argmax`
- 脚本会调用 `cv_op_host_ut --gtest_filter=*<PascalCase(算子名)>*`，仅运行与该算子相关的用例。

这样即可在清洗前后对“单算子”做可编译、可运行、测试通过的闭环验证。
