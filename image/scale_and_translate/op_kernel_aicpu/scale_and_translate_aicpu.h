/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * The code snippet comes from Huawei's open-source Mindspore project.
 * Copyright 2019-2020 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 */

#ifndef AICPU_KERNELS_NORMALIZED_SCALE_AND_TRANSLATE_H_
#define AICPU_KERNELS_NORMALIZED_SCALE_AND_TRANSLATE_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"

namespace aicpu {
constexpr int kDimNumFour = 4;
constexpr int kDimNumTwo = 2;
constexpr size_t kInputIndex2 = 2;
constexpr size_t kInputIndex3 = 3;

class ScaleAndTranslateMsCpuKernel : public CpuKernel {
public:
  ~ScaleAndTranslateMsCpuKernel() = default;
  uint32_t Compute(CpuKernelContext &ctx) override;

private:
  uint32_t GetMethodAndAttr(const CpuKernelContext &ctx);
  uint32_t GetInputImages(const CpuKernelContext &ctx);
  uint32_t GetInputSize(const CpuKernelContext &ctx);
  uint32_t GetInputScale(const CpuKernelContext &ctx);
  uint32_t GetInputTranslation(const CpuKernelContext &ctx);
  uint32_t GetInputAndCheck(CpuKernelContext &ctx);
  std::vector<Tensor *> inputs_;
  std::vector<Tensor *> outputs_;

  std::string kernel_type_;
  bool antialias_ = true;

  std::vector<int64_t> images_shape_;
  std::vector<int64_t> size_shape_;
  std::vector<int64_t> scale_shape_;
  std::vector<int64_t> translation_shape_;
  DataType images_dtype_ = DT_INT32;

  template <typename T>
  struct ScaleAndTranslate {
    bool operator()(typename TTypes<T, kDimNumFour>::Tensor images,
                    typename TTypes<int32_t, 1>::Tensor size,
                    typename TTypes<float, 1>::Tensor scale,
                    typename TTypes<float, 1>::Tensor translation,
                    const std::string &kernel_type, bool antialias,
                    typename TTypes<float, kDimNumFour>::Tensor output,
                    const CpuKernelContext &ctx);
  };

  template <typename T>
  static uint32_t CalScaleAndTranslate(std::vector<Tensor *> &inputs,
                                       std::vector<Tensor *> &outputs,
                                       const std::vector<int64_t> &images_shape,
                                       const std::string &kernel_type,
                                       bool antialias,
                                       const CpuKernelContext &ctx);
};

}  // namespace aicpu

#endif  // AICPU_KERNELS_NORMALIZED_SCALE_AND_TRANSLATE_H_
