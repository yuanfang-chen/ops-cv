#!/usr/bin/python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import onnx
from onnx import helper


def make_col2im():
    node = helper.make_node('Col2im',
                            inputs=['A', 'B'],
                            outputs=['C'],
                            kernel_size=[3,3],
                            padding=[0,0],
                            stride=[1,1],
                            dilation=[1,1])
    graph = helper.make_graph(
        nodes=[node],
        name="test_col2im",
        inputs=[helper.make_tensor_value_info("A", onnx.TensorProto.FLOAT, [2,48,9,16]),
                helper.make_tensor_value_info("B", onnx.TensorProto.INT32, [2, ])],
        outputs=[helper.make_tensor_value_info(
            "C", onnx.TensorProto.FLOAT, [3, 1])]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 11
    onnx.save(model, "./test_col2im_case_1.onnx")

def make_col2imv2():
    input = helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 5, 5])
    image_shape = helper.make_tensor("image_shape", onnx.TensorProto.INT64, [2], [5, 5])
    block_shape = helper.make_tensor("block_shape", onnx.TensorProto.INT64, [2], [1, 5])
    output = helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 1, 5, 5])

    node = onnx.helper.make_node(
        'Col2Im', inputs=['input', 'image_shape', 'block_shape'], outputs=['output'], pads=[0,0], strides=[1,1], dilations=[1,1]
    )
    graph = helper.make_graph(
        [node],
        "test_Col2ImV2",
        [input],
        [output],
        [image_shape, block_shape]
    )

    model_def = onnx.helper.make_model(graph, producer_name='sch')
    model_def.opset_import[0].version = 18
    onnx.save(model_def, "test_col2imv2_v18.onnx")

if __name__ == '__main__':
    make_col2im()
    make_col2imv2()
