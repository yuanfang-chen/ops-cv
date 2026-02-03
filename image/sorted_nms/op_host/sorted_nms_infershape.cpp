// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /*!
//  * \file sorted_nms_infershape.cpp
//  * \brief
//  */
// #include "log/log.h"
// #include "register/op_impl_registry.h"
// #include "op_common/op_host/util/shape_util.h"

// using namespace ge;
// using namespace Ops::Base;

// namespace ops {
// static graphStatus InferShape4SortedNMS(gert::InferShapeContext* context) {
//     OP_LOGD(context->GetNodeName(), "InferShape4SortedNMS begin");

//     const gert::Shape *input_boxes_shape = context->GetInputShape(0);
//     OP_CHECK_NULL_WITH_CONTEXT(context, input_boxes_shape);

//     gert::Shape *output_shape = context->GetOutputShape(0);
//     OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);
//     OP_CHECK_IF(
//         output_shape->GetDim(0) > input_boxes_shape->GetDim(0),
//         OP_LOGE(nodeName, "output shape should be less than or equal to input_boxes_shape"), 
//         return GRAPH_FAILED);
    
//     output_shape->SetDimNum(GeShape({-1}));

//     return GRAPH_SUCCESS;
// }

// static graphStatus InferDataType4SortedNMS(gert::InferDataTypeContext* context) {
//     OP_LOGD(context->GetNodeName(), "SortedNMS InferDataType begin");
//     context->SetOutputDataType(0, ge::DT_INT32);
//     OP_LOGD(context->GetNodeName(), "SortedNMS InferDataType end");
//     return ge::GRAPH_SUCCESS;
// }

// IMPL_OP_INFERSHAPE(SortedNMS)
//     .InferShape(InferShape4SortedNMS)
//     .InferDataType(InferDataType4SortedNMS);
// }  //  namespace ops

