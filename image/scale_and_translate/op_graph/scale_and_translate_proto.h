/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

#ifndef scale_and_translate_PROTO_H
#define scale_and_translate_PROTO_H

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
.

/**
 * @brief Applies scale and translate to the image. Applies scale and translate to the image
 * using various sampling kernels (lanczos1, lanczos3, lanczos5, gaussian, box, triangle, keyscubic, mitchellcubic).
 *
 * @par Inputs:
 * Input images must be a 4-D tensor. Inputs include:
 * @li images: A Tensor. Must be one of the following types: int8, uint8, int16, uint16, int32, int64, float16, float, double.
 * A 4-D tensor of shape [batch, image_height, image_width, channels]. The format must be NHWC.
 * @li size: A Tensor of type int32. A 1-D tensor of 2 elements: [output_height, output_width].
 * The new size for the images.
 * @li scale: A Tensor of type float. A 1-D tensor of 2 elements: [scale_y, scale_x].
 * The scale factors for the y and x dimensions.
 * @li translation: A Tensor of type float. A 1-D tensor of 2 elements: [translation_y, translation_x].
 * The translation factors for the y and x dimensions.
 *
 * @par Attributes:
 * @li kernel_type: An optional string. Specifies the sampling kernel type.
 * Supported values: "lanczos1", "lanczos3", "lanczos5", "gaussian", "box", "triangle", "keyscubic", "mitchellcubic".
 * Defaults to "lanczos3".
 * @li antialias: An optional bool. If true, use antialiasing. Defaults to true.
 *
 * @par Outputs:
 * @li y: A Tensor. Must be float type. The format must be NHWC.
 * A 4-D tensor of shape [batch, output_height, output_width, channels].
 *
 * @attention Constraints:
 * Input images must be a 4-D tensor. Scale values must be greater than 0.
 *
 * @par Third-party framework compatibility
 * Compatible with tensorflow ScaleAndTranslate operator.
 */

REG_OP(ScaleAndTranslate)
    .INPUT(images, TensorType({DT_INT8, DT_UINT8, DT_INT16, \
        DT_UINT16, DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .INPUT(size, TensorType({DT_INT32}))
    .INPUT(scale, TensorType({DT_FLOAT}))
    .INPUT(translation, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(kernel_type, String, "lanczos3")
    .ATTR(antialias, Bool, true)
    .OP_END_FACTORY_REG(ScaleAndTranslate)

}
#endif
