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
        case_config.inputs[ROIS_INDEX].dtype = x_input.dtype
        case_config.inputs[ROIS_INDEX].shape[0] = x_input.shape[0]
        case_config.inputs[ROIS_INDEX].shape[1] = 5

        if len(case_config.inputs) > ROI_ACTUAL_NUM_INDEX:
            case_config.inputs[ROI_ACTUAL_NUM_INDEX].shape[0] = x_input.shape[0]
            if hasattr(case_config.inputs[ROI_ACTUAL_NUM_INDEX], "range_values"):
                case_config.inputs[ROI_ACTUAL_NUM_INDEX].range_values = [
                    1, max(1, x_input.shape[0])
                ]

        if len(x_input.shape) >= 3 and len(case_config.inputs) > POOLED_H_INDEX:
            max_pooled_h = min(x_input.shape[2], 16)
            if hasattr(case_config.inputs[POOLED_H_INDEX], "range_values"):
                case_config.inputs[POOLED_H_INDEX].range_values = [1, max(1, max_pooled_h)]

        if len(x_input.shape) >= 4 and len(case_config.inputs) > POOLED_W_INDEX:
            max_pooled_w = min(x_input.shape[3], 16)
            if hasattr(case_config.inputs[POOLED_W_INDEX], "range_values"):
                case_config.inputs[POOLED_W_INDEX].range_values = [1, max(1, max_pooled_w)]

        if len(x_input.shape) >= 2 and len(case_config.inputs) > POOL_CHANNEL_INDEX:
            if hasattr(case_config.inputs[POOL_CHANNEL_INDEX], "range_values"):
                ch = x_input.shape[1]
                case_config.inputs[POOL_CHANNEL_INDEX].range_values = [ch, ch]

        return case_config
