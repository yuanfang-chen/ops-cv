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

import functools
import random
import time
import multiprocessing as mp
import gc
import numpy as np
import psutil


def calculate_relative_diff(x, y, difference_threshold):
    if float(max(abs(x), abs(y))) < float((1.0 / (1 << 14)) / difference_threshold):
        result = abs(float(x) - float(y)) / (float((1.0 / (1 << 14)) / difference_threshold) + 10e-10)
    else:
        result = abs(float(x) - float(y)) / (float(max(abs(x), abs(y))) + 10e-10)

    return result


def calculate_relative_diff_numpy(data_check, data_expect, difference_threshold):
    a = np.abs(np.subtract(data_check, data_expect))
    b1 = np.maximum(np.abs(data_check), (np.abs(data_expect)))
    b2 = float((1.0 / (1 << 14)) / difference_threshold)
    b = np.maximum(b1, b2)
    result = np.divide(a, np.add(b, 10e-10))
    return result


def display_output(dr, de, start, end, difference_threshold):
    print ('\n--------------------------------------------------------------------')
    print ('Loop \t  ExpectOut \t RealOut \t FpDiff \t RateDiff')
    print ('--------------------------------------------------------------------')
    data_count = dr.size
    split_count = int(end - start)

    if split_count <= 20:
        for i in range(split_count + 1):
            j = i + start
            print ('%d \t %.7f \t %.7f \t %.7f \t %.7f' % (start+i+1, de[j], dr[j], abs(np.float64(de[j])-np.float64(dr[j])), calculate_relative_diff(de[j],dr[j],difference_threshold)))
    else:
        for i in range(10):
            j = i + start
            print ('%d \t %.7f \t %.7f \t %.7f \t %.7f' % (start+i+1, de[j], dr[j], abs(np.float64(de[j])-np.float64(dr[j])), calculate_relative_diff(de[j],dr[j],difference_threshold)))
        print ('...   \t   ...   \t   ...   \t   ...    \t   ...')
        for i in range(split_count - 10 + 1, split_count + 1):
            j = i + start
            print ('%d \t %.7f \t %.7f \t %.7f \t %.7f' % (start+i+1, de[j], dr[j], abs(np.float64(de[j])-np.float64(dr[j])), calculate_relative_diff(de[j],dr[j],difference_threshold)))


def display_error_output(dr, de, rdiff ,start, end, difference_threshold):
    print ('\n----------------------------Error Line------------------------------')
    print ('--------------------------------------------------------------------')
    print ('Loop \t  ExpectOut \t RealOut \t FpDiff \t RateDiff')
    print ('--------------------------------------------------------------------')
    data_count = dr.size
    split_count = int(end - start)
    count = 0
    for i in range(len(rdiff)):
        j = i + start
        if rdiff[j] > difference_threshold:
            count += 1
            print ('%d \t %.7f \t %.7f \t %.7f \t %.7f' % (start+i+1, de[j], dr[j], abs(np.float64(de[j])-np.float64(dr[j])), calculate_relative_diff(de[j],dr[j],difference_threshold)))
        if count == 10:
            break


def data_compare(data_check, data_expect,  difference_threshold=0.01, pctThd=0.05):
    npu_shape=data_check.shape
    expect_shape=data_expect.shape
    print('npu_out_shape:',npu_shape)
    print('expect_out_shape:',expect_shape)
    data_check=data_check.flatten()
    data_expect=data_expect.flatten()
    start=0
    end=data_check.size - 1
    rdiff1 = calculate_relative_diff_numpy(data_check[:len(data_check)//2].astype(np.float32), data_expect[:len(data_expect)//2].astype(np.float32), difference_threshold)
    rdiff2 = calculate_relative_diff_numpy(data_check[len(data_check)//2:].astype(np.float32), data_expect[len(data_expect)//2:].astype(np.float32), difference_threshold)
    rdiff = np.concatenate((rdiff1,rdiff2),axis=0)
    print(len(rdiff1), len(rdiff2), len(rdiff))
    split_rdiff = rdiff[start:end+1]
    split_count = int(end-start+1) if end != start else 1
    print('split_count: ',  split_count)
    print('float(split_count): ',  float(split_count))
    ltNum = rdiff[rdiff < difference_threshold].size
    j=0
    ltNum = ltNum + data_expect[np.isinf(data_expect)].size + data_expect[np.isnan(data_expect)].size
    ltPct = float(ltNum)/float(split_count) * 100.0
    display_output(data_check, data_expect, start, end,difference_threshold)
    pctThd = (1-pctThd) * 100.0
    result = "Pass" if (ltPct>=pctThd) else "Failed"
    if npu_shape != expect_shape:
        result = "Failed"

    print ('\n--------------------------------------------------------------------')
    print ('difference_threshold  \t PctThd   \t PctRlt   \t Result')
    print ('--------------------------------------------------------------------')
    print ('%.3f     \t %.2f%%   \t %.6f%%   \t %s   \n' % (difference_threshold,pctThd,ltPct,result))

    if npu_shape != expect_shape:
        print('============ out_shape is not equal expect!')
    else:
        print('============ out_shape is equal expect!')

    if result == "Failed":
        display_error_output(data_check, data_expect, rdiff ,start, end, difference_threshold)
    return result, ltPct
