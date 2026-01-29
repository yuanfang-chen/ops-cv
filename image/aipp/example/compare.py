#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import csv
import ast
import sys
import numpy as np
import tensorflow as tf
import toolss

npy_dtype_map = {
    "float16": np.float16,
    "float": np.float32,
    "uint8": np.uint8,
    "bfloat16": tf.bfloat16.as_numpy_dtype
}

if __name__ == "__main__":
    in_dtype = "float16"
    output_path = "../../../build/tc_ge_irrun_test_0008_npu_output_0.bin"
    golden_path = "./output_tensor.bin"
    if in_dtype == "bfloat16":
        golden_np = np.fromfile(golden_path, dtype=tf.bfloat16.as_numpy_dtype).astype(np.float32)
        result_np = np.fromfile(output_path, dtype=tf.bfloat16.as_numpy_dtype).astype(np.float32)
    else:
        golden_np = np.fromfile(golden_path, dtype=npy_dtype_map[in_dtype])
        result_np = np.fromfile(output_path, dtype=npy_dtype_map[in_dtype])
    result_pass, _ = toolss.data_compare(result_np, golden_np, 0.001, 0.001)