# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
import numpy as np
import torch
from functools import reduce

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


def _calc_max_num_func(bin_y1, bin_y2, bin_x1, bin_x2, width, offset_input,
                       max_val, max_idx):
    if offset_input.size == 0:
        return max_val, max_idx
    for h in range(int(bin_y1), int(bin_y2)):
        for w in range(int(bin_x1), int(bin_x2)):
            offset = h * width + w
            if offset < len(offset_input) and offset_input[offset] > max_val:
                max_val = offset_input[offset]
                max_idx = offset
    return max_val, max_idx


@register("executor_roi_pooling_with_argmax")
class RoiPoolingWithArgMaxExecutor(BaseApi):
    def init_by_input_data(self, input_data: InputDataset, with_output: bool = False):
        np.random.seed(42)
        x = input_data.kwargs["x"]
        rois = input_data.kwargs["rois"]
        if self.device == "pyaclnn":
            input_data.kwargs["x"] = x.npu() if hasattr(x, "npu") else x
            input_data.kwargs["rois"] = rois.npu() if hasattr(rois, "npu") else rois
            if "roi_actual_num" in input_data.kwargs and input_data.kwargs["roi_actual_num"] is not None:
                rn = input_data.kwargs["roi_actual_num"]
                input_data.kwargs["roi_actual_num"] = rn.npu() if hasattr(rn, "npu") else rn
        else:
            input_data.kwargs["x"] = x.cpu() if hasattr(x, "cpu") else x
            input_data.kwargs["rois"] = rois.cpu() if hasattr(rois, "cpu") else rois
            if "roi_actual_num" in input_data.kwargs and input_data.kwargs["roi_actual_num"] is not None:
                rn = input_data.kwargs["roi_actual_num"]
                input_data.kwargs["roi_actual_num"] = rn.cpu() if hasattr(rn, "cpu") else rn

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["x"]
        rois = input_data.kwargs["rois"]
        roi_actual_num = input_data.kwargs.get("roi_actual_num")
        pooled_h = input_data.kwargs["pooled_h"]
        pooled_w = input_data.kwargs["pooled_w"]
        spatial_scale_h = input_data.kwargs["spatial_scale_h"]
        spatial_scale_w = input_data.kwargs["spatial_scale_w"]
        pool_channel = input_data.kwargs["pool_channel"]
        return self.roi_pooling_with_argmax(
            x, rois, roi_actual_num,
            pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel
        )

    def roi_pooling_with_argmax(self, x, rois, roi_actual_num,
                                pooled_h, pooled_w, spatial_scale_h, spatial_scale_w, pool_channel):
        if hasattr(x, "numpy"):
            x_np = x.numpy()
        else:
            x_np = np.array(x, dtype=getattr(x, "dtype", np.float32))
        if hasattr(rois, "numpy"):
            rois_np = rois.numpy()
        else:
            rois_np = np.array(rois, dtype=getattr(rois, "dtype", np.float32))

        x_dict = {"dtype": x_np.dtype, "shape": list(x_np.shape), "value": x_np}
        rois_dict = {"shape": list(rois_np.shape), "value": rois_np}

        feature_map_dtype = x_dict["dtype"]
        fm_shape = x_dict["shape"]
        roi_shape = rois_dict["shape"]
        feature_map = x_dict["value"]
        rois_val = rois_dict["value"]
        channels = fm_shape[1]
        height = fm_shape[2]
        width = fm_shape[3]

        res_shape = [roi_shape[0], fm_shape[1], pooled_h, pooled_w]
        number = reduce(lambda a, b: a * b, res_shape)
        res = np.zeros([number], dtype=feature_map_dtype)
        res_idx = np.ones([number], dtype=int).astype("int32")
        res_idx = res_idx * (-1)
        feature_map = feature_map.reshape(-1)
        index = 0
        for n in range(roi_shape[0]):
            roi_batch_idx = rois_val[n, 0]
            roi_start_w = rois_val[n, 1] * spatial_scale_h
            roi_start_h = rois_val[n, 2] * spatial_scale_h
            roi_end_w = (rois_val[n, 3] + 1) * spatial_scale_h
            roi_end_h = (rois_val[n, 4] + 1) * spatial_scale_h
            roi_width = roi_end_w - roi_start_w
            roi_height = roi_end_h - roi_start_h

            bin_size_w = roi_width / pooled_w
            bin_size_h = roi_height / pooled_h
            for c in range(fm_shape[1]):
                for ph in range(pooled_h):
                    for pw in range(pooled_w):
                        bin_x1 = np.floor(pw * bin_size_w + roi_start_w)
                        bin_y1 = np.floor(ph * bin_size_h + roi_start_h)
                        bin_x2 = np.ceil((pw + 1) * bin_size_w + roi_start_w)
                        bin_y2 = np.ceil((ph + 1) * bin_size_h + roi_start_h)
                        bin_x1 = min(max(bin_x1, 0), width)
                        bin_y1 = min(max(bin_y1, 0), height)
                        bin_x2 = min(max(bin_x2, 0), width)
                        bin_y2 = min(max(bin_y2, 0), height)
                        if roi_width <= 0 or roi_height <= 0:
                            res[index] = 0
                            res_idx[index] = -1
                            index += 1
                            continue
                        fm_batch = int(roi_batch_idx)
                        # 单平面切片，且保证 batch 在有效范围内，避免 offset_input 为空导致越界
                        plane_size = height * width
                        start = (fm_batch * channels + c) * plane_size
                        if fm_batch < 0 or fm_batch >= fm_shape[0] or start + plane_size > len(feature_map):
                            res[index] = 0
                            res_idx[index] = -1
                            index += 1
                            continue
                        offset_input = feature_map[start:start + plane_size]
                        max_val = float("-inf")
                        if bin_x1 >= bin_x2 or bin_y1 >= bin_y2:
                            max_val = 0
                        max_idx = -1
                        max_val, max_idx = _calc_max_num_func(
                            bin_y1, bin_y2, bin_x1, bin_x2,
                            width, offset_input, max_val, max_idx
                        )
                        res[index] = max_val
                        res_idx[index] = max_idx
                        index += 1
        res = res.reshape(res_shape)
        res_idx = res_idx.reshape(res_shape)
        return res, res_idx
