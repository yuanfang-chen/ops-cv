# ScaleAndTranslate

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------` |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <<term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    √     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    √     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    √     |
| <term>Atlas 训练系列产品</term>                              |    √     |

## 功能说明

- 算子功能：对输入图像应用缩放和平移变换，支持多种采样核函数（lanczos1, lanczos3, lanczos5, gaussian, box, triangle, keyscubic, mitchellcubic）。

## 参数说明

| 参数名 | 输入/输出/属性 | 描述                                                                                                                                                                                                                                                                  | 数据类型                                                                                               | 数据格式 |
|-----|----------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|------|
| images   | 输入       | 输入为四维的Tensor，其shape为(batch, image_height, image_width, channels)，其中image_height和image_width必须是正数。                                                                                                                            | INT8、UINT8、INT16、UINT16、INT32、INT64、FLOAT16、FLOAT、DOUBLE | NHWC |
| size     | 输入       | 包含2个元素的1-D的Tensor，shape为(output_height, output_width)，输出图像的大小。                                                                                                                                                 | INT32                                                                                                   | ND   |
| scale    | 输入       | 包含2个元素的1-D的Tensor，shape为(scale_y, scale_x)，y和x维度的缩放因子。                                                                                                                                                    | FLOAT                                                                                                   | ND   |
| translation   | 输入       | 包含2个元素的1-D的Tensor，shape为(translation_y, translation_x)，y和x维度的平移因子。                                                                                                                                          | FLOAT                                                                                                   | ND   |
| kernel_type   | 可选属性     | 指定采样核类型，支持的值："lanczos1", "lanczos3", "lanczos5", "gaussian", "box", "triangle", "keyscubic", "mitchellcubic"。默认值为"lanczos3"。                                                                                                    | STRING                                                                                                  | -    |
| antialias   | 可选属性     | 如果为true，使用抗锯齿。默认值为true。                                                                                                                                                                                  | BOOL                                                                                                   | -    |
| y   | 输出       | 返回一个四维Tensor，shape大小为(batch, output_height, output_width, channels)。                                                                                                                                              | FLOAT                                                                                                   | NHWC |

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                             |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| 图模式调用 | [test_geir_scale_and_translate](./examples/test_geir_scale_and_translate.cpp)   | 通过[算子IR](./op_graph/scale_and_translate_proto.h)构图方式调用ScaleAndTranslate算子。 |
