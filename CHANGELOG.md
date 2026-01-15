# CHANGELOG

> 本文档记录各版本的重要变更，版本按时间倒序排列。
## v9.0.0
发布日期：2026-01-30

---
## v8.5.0
发布日期：2026-01-05

---

## v8.5.0-beta.1
发布日期：2025-12-30

ops-cv 算子首个 Beta 版本 v8.5.0-beta.1 现已发布。
本版本引入了多项新增特性、问题修复及性能改进，目前仍处于测试阶段。
我们诚挚欢迎社区反馈，以进一步提升 ops-cv 的稳定性和功能完备性。
使用方式请参阅[官方文档](https://gitcode.com/cann/ops-cv/blob/master/README.md)。

### 🔗 版本地址
[CANN 8.5.0-beta 1](https://ascend.devcloud.huaweicloud.com/cann/run/software/8.5.0-beta.1/)

```
版本目录说明如下：
├── aarch64                 # CPU为ARM类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
├── x86_64                   # CPU为X86类型
│   ├── ops                  # ops算子包目录，用于归档算子子包
│   ├── ...
```
### 📌 版本配套

**ops-cv子包与其他组件版本配套关系**

| 包名称          | 版本            |
|--------------|---------------|
| cann-toolkit | v8.5.0-beta.1 |
| cann-ops     | v8.5.0-beta.1 |
| ops-math     | v8.5.0-beta.1 |

### 🚀 关键特性

- 【工程能力】cv类onnx算子插件支持。([#97](https://gitcode.com/cann/ops-cv/pull/97))
- 【编译优化】增加对指定编译的算子进行校验的能力。([#127](https://gitcode.com/cann/ops-cv/pull/127))

### ⚡ 性能优化
- 优化 opc 并行编译 ([#130](https://gitcode.com/cann/ops-cv/pull/130))

### 🐛 问题修复
- 修复编译不存在算子时提示编译成功问题。([Issue25](https://gitcode.com/cann/ops-cv/issues/25))

### ⚠️ 已知问题
- 缺少ops-cv算子Roadmap