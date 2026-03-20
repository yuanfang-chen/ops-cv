/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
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

#include "scale_and_translate_aicpu.h"

namespace {
const char* const kScaleAndTranslate = "ScaleAndTranslate";
const char* const kScaleAndTranslateGrad = "ScaleAndTranslateGrad";
const std::string kKernelTypeLanczos1 = "lanczos1";
const std::string kKernelTypeLanczos3 = "lanczos3";
const std::string kKernelTypeLanczos5 = "lanczos5";
const std::string kKernelTypeGaussian = "gaussian";
const std::string kKernelTypeBox = "box";
const std::string kKernelTypeTriangle = "triangle";
const std::string kKernelTypeKeysCubic = "keyscubic";
const std::string kKernelTypeMitchellCubic = "mitchellcubic";

const int kInputIndexImages = 0;
const int kInputIndexSize = 1;
const int kInputIndexScale = 2;
const int kInputIndexTranslation = 3;
constexpr size_t kSizeShapeSize = 2;
constexpr size_t kImagesShapeSize = 4;
} // namespace

namespace aicpu {
uint32_t ScaleAndTranslateMsCpuKernel::GetMethodAndAttr(const CpuKernelContext& ctx)
{
  AttrValue* kernel_type = ctx.GetAttr("kernel_type");
  KERNEL_CHECK_NULLPTR(kernel_type, KERNEL_STATUS_PARAM_INVALID, "Get attr:[kernel_type] failed.");

  kernel_type_ = kernel_type->GetString();
  KERNEL_LOG_INFO("ScaleAndTranslate kernel_type: [%s]", kernel_type_.c_str());
  KERNEL_CHECK_FALSE(
      ((kernel_type_ == kKernelTypeLanczos1) || (kernel_type_ == kKernelTypeLanczos3) ||
       (kernel_type_ == kKernelTypeLanczos5) || (kernel_type_ == kKernelTypeGaussian) ||
       (kernel_type_ == kKernelTypeBox) || (kernel_type_ == kKernelTypeTriangle) ||
       (kernel_type_ == kKernelTypeKeysCubic) || (kernel_type_ == kKernelTypeMitchellCubic)),
      KERNEL_STATUS_PARAM_INVALID, "Invalid attr[kernel_type]: [%s], must be in supported types", kernel_type_.c_str());

  AttrValue* antialias = ctx.GetAttr("antialias");
  KERNEL_CHECK_NULLPTR(antialias, KERNEL_STATUS_PARAM_INVALID, "Get attr:[antialias] failed.");
  antialias_ = antialias->GetBool();
  return KERNEL_STATUS_OK;
}

uint32_t ScaleAndTranslateMsCpuKernel::GetInputImages(const CpuKernelContext& ctx)
{
  Tensor* imagesTensor = ctx.Input(kInputIndexImages);
  KERNEL_CHECK_NULLPTR(imagesTensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[0] failed");
  images_dtype_ = static_cast<DataType>(imagesTensor->GetDataType());
  std::shared_ptr<TensorShape> images_shape = imagesTensor->GetTensorShape();
  images_shape_ = images_shape->GetDimSizes();
  KERNEL_CHECK_FALSE(
      (images_shape_.size() == kImagesShapeSize), KERNEL_STATUS_PARAM_INVALID,
      "The shape size of input[0]:[%zu], should be [4]", images_shape_.size());

  auto image_height = images_shape_[1];
  auto image_width = images_shape_[2];
  KERNEL_CHECK_FALSE(
      (image_height > 0 && image_width > 0), KERNEL_STATUS_PARAM_INVALID,
      "The value of image_height(shape[1] of input[0]): [%ld] and image_width(shape[2] of input[0]): [%ld] should > 0",
      image_height, image_width);

  inputs_.push_back(imagesTensor);
  return KERNEL_STATUS_OK;
}

uint32_t ScaleAndTranslateMsCpuKernel::GetInputSize(const CpuKernelContext& ctx)
{
  Tensor* sizeTensor = ctx.Input(kInputIndexSize);
  KERNEL_CHECK_NULLPTR(sizeTensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[1] failed");
  std::shared_ptr<TensorShape> size_shape = sizeTensor->GetTensorShape();
  size_shape_ = size_shape->GetDimSizes();
  KERNEL_CHECK_FALSE(
      (size_shape_.size() == 1), KERNEL_STATUS_PARAM_INVALID,
      "Invalid size_shape size (dim of input[1]): [%zu]", size_shape_.size());
  KERNEL_CHECK_FALSE(
      (size_shape_[0] == kSizeShapeSize), KERNEL_STATUS_PARAM_INVALID,
      "Invalid size_shape[0] (shape[0] of input[1]): [%ld]", size_shape_[0]);

  inputs_.push_back(sizeTensor);
  return KERNEL_STATUS_OK;
}

uint32_t ScaleAndTranslateMsCpuKernel::GetInputScale(const CpuKernelContext& ctx)
{
  Tensor* scaleTensor = ctx.Input(kInputIndexScale);
  KERNEL_CHECK_NULLPTR(scaleTensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[2] failed");
  std::shared_ptr<TensorShape> scale_shape = scaleTensor->GetTensorShape();
  scale_shape_ = scale_shape->GetDimSizes();
  KERNEL_CHECK_FALSE(
      (scale_shape_.size() == 1), KERNEL_STATUS_PARAM_INVALID,
      "Invalid scale_shape size (dim of input[2]): [%zu]", scale_shape_.size());
  KERNEL_CHECK_FALSE(
      (scale_shape_[0] == kSizeShapeSize), KERNEL_STATUS_PARAM_INVALID,
      "Invalid scale_shape[0] (shape[0] of input[2]): [%ld]", scale_shape_[0]);

  inputs_.push_back(scaleTensor);
  return KERNEL_STATUS_OK;
}

uint32_t ScaleAndTranslateMsCpuKernel::GetInputTranslation(const CpuKernelContext& ctx)
{
  Tensor* translationTensor = ctx.Input(kInputIndexTranslation);
  KERNEL_CHECK_NULLPTR(translationTensor, KERNEL_STATUS_PARAM_INVALID, "Get input:[3] failed");
  std::shared_ptr<TensorShape> translation_shape = translationTensor->GetTensorShape();
  translation_shape_ = translation_shape->GetDimSizes();
  KERNEL_CHECK_FALSE(
      (translation_shape_.size() == 1), KERNEL_STATUS_PARAM_INVALID,
      "Invalid translation_shape size (dim of input[3]): [%zu]", translation_shape_.size());
  KERNEL_CHECK_FALSE(
      (translation_shape_[0] == kSizeShapeSize), KERNEL_STATUS_PARAM_INVALID,
      "Invalid translation_shape[0] (shape[0] of input[3]): [%ld]", translation_shape_[0]);

  inputs_.push_back(translationTensor);
  return KERNEL_STATUS_OK;
}

uint32_t ScaleAndTranslateMsCpuKernel::GetInputAndCheck(CpuKernelContext& ctx)
{
  uint32_t ret = GetMethodAndAttr(ctx);
  if (ret != KERNEL_STATUS_OK) {
    return ret;
  }

  ret = GetInputImages(ctx);
  if (ret != KERNEL_STATUS_OK) {
    return ret;
  }

  ret = GetInputSize(ctx);
  if (ret != KERNEL_STATUS_OK) {
    return ret;
  }

  ret = GetInputScale(ctx);
  if (ret != KERNEL_STATUS_OK) {
    return ret;
  }

  ret = GetInputTranslation(ctx);
  if (ret != KERNEL_STATUS_OK) {
    return ret;
  }

  const uint32_t kNumOutput = 1;
  for (uint32_t i = 0; i < kNumOutput; ++i) {
    Tensor* tensor = ctx.Output(i);
    KERNEL_CHECK_NULLPTR(tensor, KERNEL_STATUS_PARAM_INVALID, "Get output tensor[%d] failed", i)
    outputs_.push_back(tensor);
  }
  return KERNEL_STATUS_OK;
}

uint32_t ScaleAndTranslateMsCpuKernel::Compute(CpuKernelContext& ctx)
{
  uint32_t res = GetInputAndCheck(ctx);
  KERNEL_CHECK_FALSE((res == KERNEL_STATUS_OK), res, "GetInputAndCheck failed.");

  std::map<
      int, std::function<uint32_t(
                   std::vector<Tensor*>&, std::vector<Tensor*>&, const std::vector<int64_t>& images_shape,
                   const std::string& kernel_type, bool antialias,
                   CpuKernelContext& ctx)>>
      calls;

  calls[DT_INT8] = CalScaleAndTranslate<int8_t>;
  calls[DT_INT16] = CalScaleAndTranslate<int16_t>;
  calls[DT_INT32] = CalScaleAndTranslate<int32_t>;
  calls[DT_INT64] = CalScaleAndTranslate<int64_t>;
  calls[DT_FLOAT16] = CalScaleAndTranslate<Eigen::half>;
  calls[DT_FLOAT] = CalScaleAndTranslate<float>;
  calls[DT_DOUBLE] = CalScaleAndTranslate<double>;
  calls[DT_UINT8] = CalScaleAndTranslate<uint8_t>;
  calls[DT_UINT16] = CalScaleAndTranslate<uint16_t>;

  return calls[images_dtype_](inputs_, outputs_, images_shape_, kernel_type_, antialias_, ctx);
}

REGISTER_CPU_KERNEL(kScaleAndTranslate, ScaleAndTranslateMsCpuKernel);
REGISTER_CPU_KERNEL(kScaleAndTranslateGrad, ScaleAndTranslateGradCpuKernel);
} // namespace aicpu
