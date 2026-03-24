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
 * \file sorted_nms_proto.h
 * \brief
 */
#ifndef OPS_SORTED_NMS_PROTO_H_
#define OPS_SORTED_NMS_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Greedily selects a subset of bounding boxes in descending order of
* score . \n

* @par Inputs:
* @li boxes: A 2-D float tensor of shape [num_boxes, 4]. They are expected to be in (x1, y1, x2, y2) format
* with 0 <= x1 < x2 and 0 <= y1 < y2. Supported type: float16, float32. Supported format: ND.
* @li sorted_scores: A 1-D float tensor of shape [num_boxes] representing boxes' scores, which is sorted
* by descending order. Supported type: float16, float32. Supported format: ND.
* @li input_indices: A 1-D integer tensor of shape [num_boxes] representing the indices for each row of
* boxes that would sort row of boxes by scores in descending order. Supported type: int32. Supported format: ND.
* @li max_output_size: A scalar integer tensor representing the maximum number
* of boxes to be selected by non max suppression. Supported type: int32. Supported format: ND.
* @li iou_threshold: A 0-D float tensor representing the threshold for deciding
* whether boxes overlap too much with respect to IOU. Supported type: float16, float32 (must be consistent with the type
* of 'boxes'). Supported format: ND.
* @li score_threshold: A 0-D float tensor representing the threshold for
* deciding when to remove boxes based on score. Supported type: float16, float32 (must be consistent with the type of
* 'sorted_scores'). Supported format: ND . \n

* @par Attributes:
* offset: An optional int. Defaults to "0". \n

* @par Outputs:
* @li selected_indices: A 1-D integer tensor of shape [M] representing the selected
* indices from the boxes tensor, where M <= max_output_size. Supported type: int32. Supported format: ND . \n

* @attention Constraints:
* Input boxes and scores must be float type . \n
*/
REG_OP(SortedNMS)
    .INPUT(boxes, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(sorted_scores, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(input_indices, TensorType({DT_INT32}))
    .INPUT(max_output_size, TensorType({DT_INT32}))
    .INPUT(iou_threshold, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(score_threshold, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(selected_indices, TensorType({DT_INT32}))
    .ATTR(offset, Int, 0)
    .OP_END_FACTORY_REG(SortedNMS)
} // namespace ge

#endif // OPS_SORTED_NMS_PROTO_H_
