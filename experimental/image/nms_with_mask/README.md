# NMSWithMask

##  产品支持情况

| 产品 | 是否支持 |
| ---- | :----:|
|Atlas A3 训练系列产品/Atlas A3 推理系列产品|√|
|Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件|√|

## 功能说明

- 对候选框做 NMS，返回保留索引及掩码。支持 iou 阈值、score 阈值

- 计算公式：
伪代码为：
     1. 将所有的边界框按照置信度分数进行降序排序
     2. 选择分数最高的边界框，将其加入到保留列表中
     3. 计算该边界框与所有剩余边界框的IOU值
     4. 删除IOU值高于设定阈值的所有边界框-》label = 0
     5. 重复步骤2-4直到所有边界框都被处理

## 参数说明

<table style="undefined;table-layout: fixed; width: 980px"><colgroup>
  <col style="width: 100px">
  <col style="width: 150px">
  <col style="width: 280px">
  <col style="width: 330px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出/属性</th>
      <th>描述</th>
      <th>数据类型</th>
      <th>数据格式</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x</td>
      <td>输入</td>
      <td>候选框坐标（左下和右上）[N,4]。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>y</td>
      <td>输入</td>
      <td>置信度。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>iou_threshold</td>
      <td>输入</td>
      <td>IOU阈值。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>scores_threshold</td>
      <td>输入</td>
      <td>置信度阈值。</td>
      <td>FLOAT</td>
      <td>ND</td>
    </tr>
    <tr>
      <td>z</td>
      <td>输出</td>
      <td>选中候选框对应掩码。</td>
      <td>UINT_8</td>
      <td>ND</td>
    </tr>
  </tbody></table>

## 约束说明

无

## 调用说明

| 调用方式 | 调用样例                                                                   | 说明                                                           |
|--------------|------------------------------------------------------------------------|--------------------------------------------------------------|
| aclnn调用 | [test_aclnn_nms_with_mask_example](./examples/test_aclnn_nms_with_mask.cpp) | 通过aclnnNMSWithMask接口方式调用NMSWithMask算子。 |