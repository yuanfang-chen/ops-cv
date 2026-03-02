# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import random
from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import InputCaseConfig, CaseConfig

X_INDEX = 0
ROIS_INDEX = 1
ROI_ACTUAL_NUM_INDEX = 2
POOLED_H_INDEX = 3
POOLED_W_INDEX = 4
SPATIAL_SCALE_H_INDEX = 5
SPATIAL_SCALE_W_INDEX = 6
POOL_CHANNEL_INDEX = 7


@GENERATOR_REGISTRY.register("gen_roi_pooling_with_argmax")
class DefaultGenerator(CaseGenerator):
    def __init__(self, config):
        super().__init__(config)
        self.shape = []
        self.dtype = None
        self.dim = None

    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        x_input = case_config.inputs[X_INDEX]

        # rois: [num_rois, 5]，与 x 同 dtype；第 0 维与 x 的 batch 一致，第 1 维固定为 5（batch_idx, x1, y1, x2, y2）
        case_config.inputs[ROIS_INDEX].dtype = x_input.dtype
        case_config.inputs[ROIS_INDEX].shape[0] = x_input.shape[0]
        case_config.inputs[ROIS_INDEX].shape[1] = 5
        # 约束：rois 第 0 列为 batch index，必须在 [0, batch_size-1]，否则 executor 中 offset_input 会越界
        batch_size = x_input.shape[0]
        if hasattr(case_config.inputs[ROIS_INDEX], "range_values"):
            rv = case_config.inputs[ROIS_INDEX].range_values
            # 按列约束：第一列 [0, batch_size-1]，其余列保持原约束
            if isinstance(rv, list) and len(rv) == 5:
                if isinstance(rv[0], (list, tuple)) and len(rv[0]) == 2:
                    rv[0] = [0, batch_size - 1]
                else:
                    case_config.inputs[ROIS_INDEX].range_values = [
                        [0, batch_size - 1], rv[1], rv[2], rv[3], rv[4]
                    ]
            elif isinstance(rv, list) and len(rv) == 2 and isinstance(rv[0], (int, float)):
                case_config.inputs[ROIS_INDEX].range_values = [
                    [0, batch_size - 1], rv, rv, rv, rv
                ]
            else:
                # dict 等格式不覆盖，仅设置第一列范围供数据生成/校验使用
                setattr(
                    case_config.inputs[ROIS_INDEX],
                    "roi_batch_index_range",
                    [0, batch_size - 1],
                )

        # roi_actual_num: 有效 ROI 数量，与 x 的 batch 一致，取值 [1, batch]
        if len(case_config.inputs) > ROI_ACTUAL_NUM_INDEX:
            case_config.inputs[ROI_ACTUAL_NUM_INDEX].shape[0] = x_input.shape[0]
            if hasattr(case_config.inputs[ROI_ACTUAL_NUM_INDEX], "range_values"):
                case_config.inputs[ROI_ACTUAL_NUM_INDEX].range_values = [
                    1, max(1, x_input.shape[0])
                ]

        # pooled_h: 池化输出高，取值 [1, x.shape[2]]（不超过特征图高）
        if len(x_input.shape) >= 3 and len(case_config.inputs) > POOLED_H_INDEX:
            max_pooled_h = x_input.shape[2]
            if hasattr(case_config.inputs[POOLED_H_INDEX], "range_values"):
                case_config.inputs[POOLED_H_INDEX].range_values = [1, max(1, max_pooled_h)]

        # pooled_w: 池化输出宽，取值 [1, x.shape[3]]（不超过特征图宽）
        if len(x_input.shape) >= 4 and len(case_config.inputs) > POOLED_W_INDEX:
            max_pooled_w = x_input.shape[3]
            if hasattr(case_config.inputs[POOLED_W_INDEX], "range_values"):
                case_config.inputs[POOLED_W_INDEX].range_values = [1, max(1, max_pooled_w)]

        # pool_channel: 与 x 的通道数一致
        if len(x_input.shape) >= 2 and len(case_config.inputs) > POOL_CHANNEL_INDEX:
            if hasattr(case_config.inputs[POOL_CHANNEL_INDEX], "range_values"):
                ch = x_input.shape[1]
                case_config.inputs[POOL_CHANNEL_INDEX].range_values = [ch, ch]

        return case_config
