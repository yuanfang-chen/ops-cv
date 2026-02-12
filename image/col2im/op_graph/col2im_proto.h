/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file col2im_proto.h
 * \brief
 */
#ifndef COL2IM_PROTO_H
#define COL2IM_PROTO_H

#include "graph/operator_reg.h"

namespace ge {

/**
*@brief Performs Col2im for each batch entry.

*@par Inputs:
*@li x: A tensor. Must be one of the following types: float16, float32, bfloat16. 4-D, shape: `(n, c, kernel_h*kernel_w, ho*wo)`.
where ho = (output_h + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) // stride_h + 1
and wo = (output_w + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) // stride_w + 1
*@li output_size: The img shape tensor. Must be int32, 1-D, shape:`(2)`, value: (output_h, output_w).

*@par Outputs:
*y: A tensor. Must be one of the following types: float32, float16, bfloat16. 4-D, shape: `(n, c, output_h, output_w)`.

*@par Attributes:
*@li kernel_shape: A listInt. Must be int64, 1-D, shape:`(2)`. value: `(kernel_h, kernel_w)`, the shape of kernel in convolution.
*@li dilation: A listInt. Must be int64, 1-D, shape:`(2)`. value: `(dilation_h, dilation_w)`, the dilation in convolution.
*@li padding: A listInt. Must be int64, 1-D, shape:`(2)`. value: `(padding_h, padding_w)`, the padding in convolution.
*@li stride: A listInt. Must be int64, 1-D, shape:`(2)`. value: `(stride_h, stride_w)`, the stride in convolution, value of stride should be greater than zero.

*@par Third-party framework compatibility
* Compatible with PyTorch torch.nn.Fold operator.
*/
REG_OP(Col2im)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(output_size, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .REQUIRED_ATTR(kernel_size, ListInt)
    .REQUIRED_ATTR(dilation, ListInt)
    .REQUIRED_ATTR(padding, ListInt)
    .REQUIRED_ATTR(stride, ListInt)
    .OP_END_FACTORY_REG(Col2im)
}

#endif