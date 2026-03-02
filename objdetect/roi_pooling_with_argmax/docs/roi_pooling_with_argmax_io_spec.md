# RoiPoolingWithArgmax 算子输入输出说明

本文档描述 RoiPoolingWithArgmax 算子的输入、输出及属性的名称、Shape、数据类型与说明。

## 输入

| 名称 | Shape | 数据类型 | 描述 |
|------|--------|----------|------|
| x | (N, C, H, W) | FLOAT16 / FLOAT32 | 输入特征图，NCHW 格式。N 为 batch，C 为通道数，H、W 为特征图高和宽。 |
| rois | (num_rois, 5) | FLOAT16 / FLOAT32 | ROI 框，每行 5 个元素：batch_idx, x1, y1, x2, y2。num_rois 为 ROI 数量。 |
| roi_actual_num | (num_rois,) 或标量 | INT32 | 可选。每个 batch 实际有效的 ROI 数量；不传时按 rois 第 0 维处理。 |

## 输出

| 名称 | Shape | 数据类型 | 描述 |
|------|--------|----------|------|
| y | (num_rois, C, pooled_h, pooled_w) | FLOAT16 / FLOAT32 | 每个 ROI 池化后的特征图，与 x 的 dtype 一致。 |
| argmax | (num_rois, C, pooled_h, pooled_w) | INT32 | 每个池化格内最大值在对应通道特征图上的线性偏移（一维索引）。 |

## 属性

| 名称 | 类型 | 描述 |
|------|------|------|
| pooled_h | int | 池化输出高度，须 > 0。 |
| pooled_w | int | 池化输出宽度，须 > 0。 |
| spatial_scale_h | float | ROI 坐标从输入图尺度映射到特征图尺度时在高度方向的缩放比例。 |
| spatial_scale_w | float | ROI 坐标从输入图尺度映射到特征图尺度时在宽度方向的缩放比例。 |
| pool_channel | int | 参与池化的通道数，通常与 x 的通道数 C 一致。 |

## Shape 对应关系

- **x**: (N, C, H, W)  
- **rois**: (num_rois, 5)，其中 `rois[:, 0]` 为 batch 索引，取值范围 [0, N-1]。  
- **y / argmax**: (num_rois, C, pooled_h, pooled_w)，与 x 的 N、C 及属性 pooled_h、pooled_w 一致。
