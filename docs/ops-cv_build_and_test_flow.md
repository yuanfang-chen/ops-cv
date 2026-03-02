# ops-cv 算子编译与测试流程说明

本文档结合代码梳理 ops-cv 仓库的**编译算子整体流程**和**执行测试的调用链路**，便于理解从 `build.sh` 入口到库/二进制/包产出，以及单测的编译与运行方式。

---

## 一、入口与总览

### 1.1 入口脚本

- **入口**：`ops-cv/build.sh`（Bash）
- **结尾**：`main "$@"` 的输出会经 `gawk` 打时间戳：`main "$@" | gawk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0}'`

### 1.2 主要路径与变量（build.sh 中定义）

| 变量 | 含义 |
|------|------|
| `BASE_PATH` | 仓库根目录（build.sh 所在目录） |
| `BUILD_PATH` | `build/`，CMake 配置与编译目录 |
| `BUILD_OUT_PATH` | `build_out/`，打包产物输出目录 |
| `REPOSITORY_NAME` | `cv` |

### 1.3 构建/测试目标分类

- **发布类目标** `RELEASE_TARGETS`：`ophost`、`opapi`、`opgraph`、`opkernel`、`opkernel_aicpu`、`onnxplugin`
- **单测目标** `UT_TARGETS`：`ophost_test`、`opapi_test`、`opgraph_test`、`opkernel_test`、`opkernel_aicpu_test`

---

## 二、build.sh 主流程（main）

### 2.1 调用顺序（main 函数）

```text
main()
  ├── checkopts "$@"           # 解析所有命令行参数，设置各类 ENABLE_* / OP_* 等
  ├── [ 线程数修正 ]
  ├── assemble_cmake_args      # 根据上述变量拼装 CMAKE_ARGS
  ├── build_lib                # 若 ENABLE_CREATE_LIB=TRUE：编译 ophost/opapi/opgraph/onnxplugin 等库
  ├── build_binary             # 若 ENABLE_BINARY 或 ENABLE_CUSTOM：编译 kernel 二进制
  ├── build_static_lib         # 若 ENABLE_STATIC：静态库构建（与 --pkg 配合）
  ├── build_package            # 若 ENABLE_PACKAGE：打运行包
  ├── build_ut                 # 若 ENABLE_TEST=TRUE：编译并可能执行单测
  ├── build_example            # 若 ENABLE_RUN_EXAMPLE：编译并运行 example
  ├── gen_op / gen_aicpu_op    # 若 ENABLE_GENOP*：生成算子脚手架
  └── [ 可选 ] package_static  # 静态包后处理
```

### 2.2 参数解析与模式设置（checkopts / set_create_libs / set_ut_mode）

- **checkopts**：解析短选项（如 `-j`、`-O`、`-u`）和长选项（如 `--ophost`、`--opkernel`、`--ops=`、`--soc=`、`--pkg`、`--noexec` 等），设置：
  - `ENABLE_TEST`、`ENABLE_PACKAGE`、`ENABLE_BINARY`、`ENABLE_CUSTOM`、`ENABLE_UT_EXEC` 等
  - `OP_HOST`、`OP_API`、`OP_GRAPH`、`OP_KERNEL`、`OP_KERNEL_AICPU`、`ONNX_PLUGIN`
  - `COMPILED_OPS`（`--ops=op1,op2`）、`COMPUTE_UNIT`（`--soc=`）、`VENDOR_NAME` 等
- **set_create_libs**：根据是否打包、是否指定 ophost/opapi/opgraph/onnxplugin，设置要构建的库列表 `BUILD_LIBS`（如 `ophost_cv`、`opapi_cv`、`opgraph_cv`、`op_cv_onnx_plugin`），并设 `ENABLE_CREATE_LIB`。
- **set_ut_mode**：在 `ENABLE_TEST=TRUE` 时，根据是否指定某类单测，设置 `OP_HOST_UT`、`OP_API_UT`、`OP_GRAPH_UT`、`OP_KERNEL_UT`、`OP_KERNEL_AICPU_UT`，并填充 `UT_TARGES`（如 `cv_op_host_ut`、`cv_op_api_ut`、`cv_op_kernel_ut`、`cv_aicpu_op_kernel_ut`）。

### 2.3 CMake 参数拼装（assemble_cmake_args）

- 将上述开关转为 CMake 变量，例如：
  - `-DENABLE_TEST=TRUE`、`-DENABLE_UT_EXEC=TRUE`、`-DENABLE_COVERAGE=TRUE`
  - `-DOP_HOST_UT=TRUE`、`-DOP_API_UT=TRUE`、`-DOP_GRAPH_UT=TRUE`、`-DOP_KERNEL_UT=TRUE`、`-DOP_KERNEL_AICPU_UT=TRUE`
  - `-DASCEND_OP_NAME=`（由 `--ops` 转成 `;` 分隔）、`-DASCEND_COMPUTE_UNIT=`（`--soc`）
  - `-DENABLE_BINARY=TRUE`、`-DENABLE_PACKAGE=TRUE`、`-DENABLE_CUSTOM=TRUE`、`-DBUILD_MODE=`、`-DCMKAE_BUILD_TYPE=` 等
- 自定义算子时还会通过 **custom_cmake_args** 传入 `ASCEND_OP_NAME`、`VENDOR_NAME`。

---

## 三、编译算子整体流程

### 3.1 库构建（build_lib）

**触发条件**：`ENABLE_CREATE_LIB=TRUE`（例如执行 `--ophost`、`--opapi`、`--opgraph`、`--pkg` 且非仅测试等）。

**流程概览**：

1. `git submodule init && git submodule update`
2. 若不存在则创建 `BUILD_PATH`，进入 `BUILD_PATH` 执行：
   - `cmake ${CMAKE_ARGS} -UENABLE_STATIC ..`
3. 对 `BUILD_LIBS` 中每个 target 执行：
   - `cmake --build . --target ${lib} -- ${VERBOSE} -j $THREAD_NUM`
   - 典型 target：`ophost_cv`、`opapi_cv`、`opgraph_cv`、`op_${REPOSITORY_NAME}_onnx_plugin`

**库的来源**：由各算子的 `CMakeLists.txt` 通过 **add_all_modules_sources** 把源文件挂到全局 OBJECT/SHARED 目标上（见下文 CMake 层级）。

### 3.2 CMake 层级与算子源文件挂载

- **根 CMakeLists.txt**（`ops-cv/CMakeLists.txt`）：
  - 包含 `cmake/opbuild.cmake`、`cmake/func.cmake`、`cmake/ut.cmake` 等
  - `add_subdirectory(common)`，再根据 `ENABLE_EXPERIMENTAL` 选择 `experimental/image`、`experimental/objdetect` 或 `image`、`objdetect`、`common/src/framework`
  - 若 `ENABLE_TEST` 则 `add_subdirectory(tests/ut)`

- **image/CMakeLists.txt、objdetect/CMakeLists.txt**：仅遍历子目录并 `add_subdirectory`，每个算子目录一份 `CMakeLists.txt`。

- **单个算子目录**（例如 `image/resize_nearest_neighbor_v2/CMakeLists.txt`）：
  - 调用 **add_all_modules_sources**（定义在 `cmake/func.cmake`），例如：
    ```cmake
    add_all_modules_sources(OPTYPE resize_nearest_neighbor_v2 ACLNNTYPE aclnn_exclude
      COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
    ```
  - **add_all_modules_sources** 会：
    - 若指定了 `ASCEND_OP_NAME` 且当前算子不在列表中则直接 return（实现 `--ops=op1,op2` 的过滤）
    - 将当前算子加入 `COMPILED_OPS` / `COMPILED_OP_DIRS`
    - 把 `op_api/*.cpp`、`op_api/aclnn_*.cpp` 加到 `ophost_cv_opapi_obj`
    - 把 `op_host/*_infershape*.cpp` 加到 `ophost_cv_infer_obj`
    - 按 `COMPUTE_UNIT`/`TILING_DIR` 把 tiling 源文件加到 `ophost_cv_tiling_obj`
    - 把 `op_host/${OpType}_def*.cpp` 加到 `ophost_cv_opdef_*_obj`（aclnn/aclnn_inner/aclnn_exclude）
    - 若有 `op_kernel_aicpu` 则加到 `ophost_cv_aicpu_obj`
    - 若有 `op_graph` 则加到 `opgraph_cv` 相关目标

- **opbuild.cmake**：通过 **gen_aclnn_with_opdef** 等，用 opbuild 工具根据 opdef 生成 aclnn/aclnnInner 等接口代码（生成路径在 `ASCEND_AUTOGEN_PATH`），并生成汇总头文件（如 `aclnn_ops_cv.h`）。

因此，**编译算子**在“库构建”阶段体现为：所有被选中的算子通过 `add_all_modules_sources` 把源文件汇总到 ophost/opapi/opgraph 等几个大 target，再由 `build_lib` 一次性编出 `libophost_cv.so`、`libopapi_cv.so` 等。

### 3.3 二进制 Kernel 构建（build_binary）

**触发条件**：`ENABLE_BINARY=TRUE` 或 `ENABLE_CUSTOM=TRUE`，且当前不是纯测试模式（非 `ENABLE_TEST` 的 pkg/opkernel 场景）。

**流程概览**（见 `build.sh` 中 **build_binary**）：

1. **CMake 配置**  
   `cd "${BUILD_PATH}" && cmake .. ${CMAKE_ARGS}`

2. **准备阶段（prepare build）**  
   - 若存在 target `ascendc_impl_gen`：执行 `cmake --build . --target ascendc_impl_gen`  
     - 在 `gen_ops_info.cmake` 中由 **gen_ops_info_and_python** 里 **add_ops_impl_target** 生成 TBE 侧 impl 等，并生成各 compute_unit 的 ops-info、merge ini 等。
   - 若存在 target `gen_bin_scripts`：执行 `cmake --build . --target gen_bin_scripts`  
     - 对应 **gen_ops_info.cmake** 中的 **generate_bin_scripts**，为需要编二进制的算子生成 binary 脚本与配置到 `binary/${compute_unit}/gen/${op_name}` 等。

3. **按 SOC 准备 binary 编译**  
   - 对每个 `COMPUTE_UNIT`（如 ascend910b）：
     - 若存在 `prepare_binary_compile_${unit}`：执行该 target，生成/整理 `binary/${unit}/bin/opc_cmd` 等
     - 读取 `opc_cmd` 行数，写入 `CMAKE_ARGS` 的 `OPC_NUM_${unit}`
   - 再次执行 `cmake .. ${CMAKE_ARGS}` 以更新 OPC 数量等配置

4. **Tiling 依赖**  
   - 在 `build/op_impl/ai_core/tbe/op_tiling/` 下为 liboptiling.so 创建指向 `libophost_cv.so` 的软链（若尚未存在），并 export `ASCEND_CUSTOM_OPP_PATH`，供后续 kernel 编译使用。

5. **执行 binary 编译**  
   - 若存在 target `binary`：`cmake --build . --target binary`  
     - 在 **gen_ops_info.cmake** 中，**prepare_compile_from_config** / **compile_from_config** 会为每个有 `*_binary.json` 的算子生成 config_compile_*、exe_compile_* 等，最终通过 `scripts/kernel/` 下脚本调用 OPC 等工具编出 kernel 二进制。

6. **生成 binary 信息配置**  
   - 若存在 target `gen_bin_info_config`：执行之，生成 `binary_info_config.json` 等。

**与 gen_ops_info.cmake 的对应关系**：

- **gen_ops_info_and_python**（在 `BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG` 时由根 CMakeLists 包含 gen_ops_info.cmake 调用）：
  - **gen_aclnn_with_opdef**（opbuild 生成 aclnn 等）
  - **kernel_src_copy**：拷贝 kernel 源码到 tbe 目标目录
  - **add_ops_impl_target**：ascendc_impl_gen，生成 impl 及编译选项
  - **merge_ini_files**、**add_ops_info_target**：各 compute_unit 的 ops-info 与 ini 合并
  - 若 `ENABLE_BINARY` 或 `ENABLE_CUSTOM`：
    - 对每个 compute_unit、每个 COMPILED_OP_DIRS 中的算子：
      - 有 `op_host/config/${compute_unit}/${op_name}_binary.json` 的算子：**generate_bin_scripts** + **prepare_compile_from_config**
    - **compile_from_config** 产出实际 binary 目标
    - **gen_binary_info_config_json** 生成 binary_info_config.json

因此，**编译算子二进制**的完整链是：  
opdef/op_host 配置 → opbuild 生成 aclnn/ini → ascendc_impl_gen → gen_bin_scripts → prepare_binary_compile_${soc} → binary → gen_bin_info_config。

### 3.4 打包（build_package）

**触发条件**：`ENABLE_PACKAGE=TRUE`（如 `--pkg`）。

- 先 **clean_build_out**
- 若不需要编 binary 且非 custom，仍可能先执行 `ascendc_impl_gen` 等
- 再次 `cmake ${CMAKE_ARGS} ..`
- 若存在 target `build_es_cv`：先构建 `build_es_cv`
- 然后 `cmake --build . --target package`，产出在 `build_out/`（如 *.run）。  
- 若还开启了 `ENABLE_STATIC`，会再执行 **package_static** 做静态包后处理。

---

## 四、执行测试的调用链路

### 4.1 测试开关

- **启用单测**：  
  - `-u` 或 `--ophost_test` / `--opapi_test` / `--opgraph_test` / `--opkernel_test` / `--opkernel_aicpu_test` 等会置 `ENABLE_TEST=TRUE`。
- **是否执行**：  
  - `--noexec` → `ENABLE_UT_EXEC=FALSE`（只编译 UT，不运行）  
  - 未加 `--noexec` 时默认 `ENABLE_UT_EXEC=TRUE`，编译完成后会执行单测。

### 4.2 build.sh 中的测试入口（build_ut）

当 `ENABLE_TEST=TRUE` 时，main 会调用 **build_ut**：

1. `git submodule init && git submodule update`
2. 确保 `BUILD_PATH` 存在
3. `cd "${BUILD_PATH}" && cmake ${CMAKE_ARGS} ..`
4. 对 `UT_TARGES` 中每个 target（如 `cv_op_host_ut`、`cv_op_api_ut`、`cv_op_kernel_ut`、`cv_aicpu_op_kernel_ut`）：
   - 先删除已有同名可执行文件：`find . -name "${lib}*" -type f -delete`
   - 再：`cmake --build . --target ${lib} -- ${VERBOSE} -j $THREAD_NUM`
5. 若开启 `ENABLE_COVERAGE`，再执行 target `generate_ops_cpp_cov` 生成覆盖率。

**关键点**：单测的“执行”不在 build.sh 里显式调用可执行文件，而是由 CMake 在**可执行文件的 POST_BUILD** 里添加 `add_custom_command(POST_BUILD COMMAND ... $<TARGET_FILE:...>)`，在 `cmake --build . --target xxx_ut` 完成后自动运行对应可执行文件。因此“执行测试”的调用链在 CMake 侧。

### 4.3 CMake 侧测试结构（tests/ut）

- **tests/ut/CMakeLists.txt**  
  - 包含 `intf_pub_llt_gccnative.cmake`、`gtest.cmake`  
  - 遍历子目录（op_host、op_api、op_graph、op_kernel、op_kernel_aicpu 等），对存在 `CMakeLists.txt` 的目录 `add_subdirectory`  
  - 若 `ENABLE_COVERAGE`，会加 `generate_ops_cpp_cov` 依赖各 ut target，并在 `ENABLE_UT_EXEC` 时通过 `generate_cpp_cov.sh` 收集覆盖率

- **tests/ut/op_host/CMakeLists.txt**（ophost 单测）  
  - 定义可执行文件：`cv_op_host_ut`，源文件为 `test_op_host_main.cpp`，链接 `libophost_cv_ut.so` 以及 tiling/infershape 的 cases 静态库等。  
  - 当 **ENABLE_UT_EXEC** 为 TRUE 时：
    - 若未开 ASAN：  
      `add_custom_command(TARGET cv_op_host_ut POST_BUILD COMMAND ... $<TARGET_FILE:cv_op_host_ut>)`  
      即编译完成后在 build 目录下执行 `cv_op_host_ut`。
    - 若开启 ASAN：同上，但加上 `LD_PRELOAD=libasan.so` 等环境变量。  
  - 若 **ENABLE_VALGRIND**，则增加 valgrind 的 POST_BUILD 命令。

- **tests/ut/op_api/CMakeLists.txt**（opapi 单测）  
  - 可执行文件：`cv_op_api_ut`，链接 opapi ut 的 cases 与 opapi_cv_ut。  
  - 同样在 **ENABLE_UT_EXEC** 时用 POST_BUILD 执行 `$<TARGET_FILE:cv_op_api_ut>`（可选 ASAN/valgrind）。

- **tests/ut/op_kernel/CMakeLists.txt**（opkernel 单测）  
  - 对每个 `fastOpTestSocVersions` 中的 soc（如 ascend910b）生成一个可执行文件：`cv_op_kernel_ut_${socVersion}`，源文件为 `test_op_kernel_main.cpp`，链接对应 soc 的 kernel ut cases 和 tiling so。  
  - **ENABLE_UT_EXEC** 时，对每个 `cv_op_kernel_ut_${socVersion}` 添加 POST_BUILD，在 build 目录执行该可执行文件。  
  - 顶层有一个聚合 target：`cv_op_kernel_ut` DEPENDS 所有 `cv_op_kernel_ut_${socVersion}`。

- **tests/ut/op_kernel_aicpu/CMakeLists.txt**（aicpu kernel 单测）  
  - 可执行文件：`cv_aicpu_op_kernel_ut`，链接 aicpu op kernel ut cases。  
  - **ENABLE_UT_EXEC** 时同样用 POST_BUILD 执行该可执行文件（支持 ASAN/valgrind）。

### 4.4 单测用例从哪里来（ut.cmake）

- **ophost**：  
  - **add_optiling_ut_modules** / **add_infershape_ut_modules** 会通过 **add_modules_ut_sources** 收集各算子目录下：  
    - `tests/ut/op_host/**/test_*_tiling.cpp` → tiling ut cases  
    - `tests/ut/op_host/**/test_*_infershape.cpp` → infershape ut cases  
  - 若指定了 `ASCEND_OP_NAME`（即 `--ops=op1,op2`），只收集这些算子下的用例。

- **opapi**：  
  - **add_opapi_ut_modules** 通过 **add_modules_ut_sources** 收集各算子目录下 `op_api/test_aclnn_*.cpp`（及 common stub）到 `cv_op_api_ut_cases_obj`，再链接进 `cv_op_api_ut`。

- **opkernel**：  
  - **add_opkernel_ut_modules** 为每个 fastOpTestSocVersions 生成 `cv_op_kernel_ut_${soc}_cases`；  
  - 各算子目录通过 **AddOpTestCase(opName, supportedSocVersion, ...)** 把该算子的 kernel 源文件和 `test_${opName}*.cpp` 加入对应 soc 的 cases，并生成 tiling 头（gen_tiling_head_file.sh）供 kernel ut 使用。

- **aicpu opkernel**：  
  - **add_aicpu_opkernel_ut_modules** 定义 `cv_aicpu_op_kernel_ut_cases`；  
  - 各算子通过 **AddAicpuOpTestCase(opName)** 把 `op_kernel_aicpu/*_aicpu.cpp` 和 `tests/ut/op_kernel_aicpu/test_${opName}*.cpp` 加入 cases。

### 4.5 单测 main 与运行环境（以 op_host 为例）

- **tests/ut/op_host/test_op_host_main.cpp**：  
  - 使用 GTest：`testing::InitGoogleTest`、`AddGlobalTestEnvironment`、`RUN_ALL_TESTS()`。  
  - 在 Environment 的 SetUp 中通过环境变量 `BUILD_PATH` 找到 `libophost_cv_ut.so`，用 `OpImplSpaceRegistryV2::AddSoToRegistry` 加载，这样 tiling/infershape 的实现在单测中可用。

因此，**执行测试的完整调用链**为：

1. 用户执行：`bash build.sh -u` 或 `bash build.sh --ophost_test` 等  
2. `checkopts` / `set_ut_mode` 设置 `ENABLE_TEST=TRUE`、`UT_TARGES=(cv_op_host_ut ...)`  
3. `main` 调用 **build_ut**  
4. `build_ut` 中 `cmake --build . --target cv_op_host_ut`（及其他 ut target）  
5. 链接阶段生成 `cv_op_host_ut` 等可执行文件  
6. CMake 执行该 target 的 **POST_BUILD**：在 build 目录下运行 `./cv_op_host_ut`（或带 LD_LIBRARY_PATH/LD_PRELOAD）  
7. 可执行文件里 `main` → GTest 跑所有用例，ophost 的 main 还会在 SetUp 中加载 `libophost_cv_ut.so` 完成注册

---

## 五、流程图小结

### 5.1 编译算子整体流程（库 + 二进制 + 包）

```text
build.sh [--ophost|--opapi|--opgraph|--pkg|--opkernel ...] [--ops=...] [--soc=...]
    │
    ├─ checkopts / set_create_libs / set_ut_mode
    ├─ assemble_cmake_args  →  CMAKE_ARGS
    │
    ├─ build_lib (ENABLE_CREATE_LIB)
    │       │
    │       └─ cmake .. && cmake --build . --target ophost_cv|opapi_cv|...
    │               │
    │               └─ 各 image/xxx、objdetect/xxx 的 add_all_modules_sources
    │                       → ophost_cv_*_obj / opapi_cv / opgraph_cv 等
    │
    ├─ build_binary (ENABLE_BINARY 或 ENABLE_CUSTOM)
    │       │
    │       ├─ ascendc_impl_gen  →  impl + ops-info + merge_ini
    │       ├─ gen_bin_scripts   →  binary/${soc}/gen/${op} 等
    │       ├─ prepare_binary_compile_${soc}  →  opc_cmd 等
    │       ├─ binary            →  kernel 二进制
    │       └─ gen_bin_info_config
    │
    └─ build_package (ENABLE_PACKAGE)
            └─ build_es_cv + package  →  build_out/*.run
```

### 5.2 执行测试的调用链路

```text
build.sh -u [--noexec] [--ophost_test|--opapi_test|...] [--ops=...]
    │
    ├─ ENABLE_TEST=TRUE, UT_TARGES=(cv_op_host_ut, ...)
    ├─ build_ut
    │       │
    │       └─ cmake --build . --target cv_op_host_ut
    │               │
    │               ├─ 链接生成 build/tests/ut/op_host/cv_op_host_ut
    │               └─ POST_BUILD: 执行 $<TARGET_FILE:cv_op_host_ut>
    │                       │
    │                       └─ 进程: ./cv_op_host_ut
    │                               │
    │                               └─ test_op_host_main.cpp
    │                                     → GTest RUN_ALL_TESTS()
    │                                     → SetUp: 加载 libophost_cv_ut.so，注册 tiling/infershape
    │                                     → 各 test_*_tiling / test_*_infershape 用例
```

---

## 六、常用命令示例

- 仅编译 ophost 库：`bash build.sh --ophost -j8 -O3`
- 编译并打包含 kernel 的包：`bash build.sh --pkg --soc=ascend910b -j8`
- 只编译指定算子：`bash build.sh --pkg --soc=ascend950 --ops=resize_nearest_neighbor_v2`
- 编译并运行所有单测：`bash build.sh -u`
- 只编译单测不运行：`bash build.sh --ophost_test --noexec`
- 编译并运行 ophost 单测且带覆盖率：`bash build.sh --ophost_test --cov`

以上内容与 `build.sh`、`CMakeLists.txt`、`cmake/func.cmake`、`cmake/ut.cmake`、`cmake/gen_ops_info.cmake` 及 `tests/ut` 下各 CMakeLists 一致，可直接对照代码阅读与调试。
