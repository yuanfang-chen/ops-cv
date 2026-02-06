# CIoU

## 产品支持情况

| 产品                                                         | 是否支持 |
| :----------------------------------------------------------- | :------: |
| <term>Ascend 950PR/Ascend 950DT</term>                             |    √     |
| <term>Atlas A3 训练系列产品/Atlas A3 推理系列产品</term>     |    ×     |
| <term>Atlas A2 训练系列产品/Atlas A2 推理系列产品</term> |    ×     |
| <term>Atlas 200I/500 A2 推理产品</term>                      |    ×     |
| <term>Atlas 推理系列产品</term>                             |    ×     |
| <term>Atlas 训练系列产品</term>                              |    ×     |

## 功能说明

用于边界框回归的损失函数，在IoU的基础上同时考虑了中心点距离、宽高比和重叠面积，以更全面地衡量预测框与真实框之间的差异。

$$
\begin{align}
CIoU &= IoU - \frac{\rho^2(b^p, b^g)}{c^2} - \alpha v \\
v &= \frac{4}{\pi^2}(arctan(\frac{w^g}{h^g} - \frac{w^p}{g^g})) \\
\alpha &= \frac{v}{1 - IoU + v}\\
\end{align}
$$

## 参数说明

<table style="undefined;table-layout: fixed; width: 1191px"><colgroup>
  <col style="width: 161px">
  <col style="width: 121px">
  <col style="width: 287px">
  <col style="width: 260px">
  <col style="width: 252px">
  <col style="width: 128px">
  <col style="width: 149px">
  <col style="width: 121px">
  </colgroup>
  <thead>
    <tr>
      <th>参数名</th>
      <th>输入/输出</th>
      <th>描述</th>
      <th>使用说明</th>
      <th>数据类型</th>
      <th>格式类型</th>
      <th>维度（shape）</th>
      <th>非连续张量Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>bBoxes</td>
      <td>输入</td>
      <td>预测矩形框。</td>
      <td>形状为[4, M]的二维Tensor。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gtBoxes</td>
      <td>输入</td>
      <td>真值矩形框。</td>
      <td>形状为[4, N]的二维Tensor。</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>trans</td>
      <td>输入</td>
      <td>用于指定矩形框的格式。</td>
      <td>true：指定输入的格式为[x, y, w, h]；<br>false：指定输入的格式为[x0, y0, x1, y1]。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isCross</td>
      <td>输入</td>
      <td>用于指定bBoxes与gtBoxes之间是否进行交叉运算。</td>
      <td>true：输出的shape为[M, N]；<br>false：输出的shape为[1, N]。</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>mode</td>
      <td>输入</td>
      <td>用于选择计算方式"iou"或"iof"。</td>
      <td>-</td>
      <td>CHAR*</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>overlap</td>
      <td>输出</td>
      <td>根据两个输入计算得到的交并比或前景交叉比。</td>
      <td>-</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>atanSub</td>
      <td>输出</td>
      <td>计算过程中两个arctan的差值。</td>
      <td>-</td>
      <td>FLOAT、FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>输出</td>
      <td>返回需要在Device侧申请的workspace大小。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>输出</td>
      <td>返回op执行器，包含了算子计算流程。</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

## 约束说明

- 若输入格式为[x0, y0, x1, y1]，(x0, y0)和(x1, y1)分别表示矩形框的左上角和右下角，需满足x1 > x0, y1 > y0。
- M和N需要一致。
- `isCross`目前仅支持`false`。

## 调用说明

| 调用方式   | 样例代码           | 说明                                         |
| ---------------- | --------------------------- | --------------------------------------------------- |
| aclnn接口  | [test_aclnn_ciou](example/test_aclnn_ciou.cpp) | 通过[aclnnCIoU](docs/aclnnCIoU.md)接口方式调用CIoU算子。 |