# 缺陷量化模块 V1

## 模块范围

量化模块 V1 位于：

```text
src/a17/quantification_v1.py
```

它接收实例 Mask，执行：

1. 小面积碎片过滤
2. 可选形态学闭运算
3. Mask 骨架化
4. 端点和分叉点统计
5. 最长中心线路径计算
6. P95 宽度、最大宽度和面积计算
7. 毫米单位转换

## 长度算法

骨架按 8 邻接图建立加权无向图：

```text
水平/垂直边 = 1 px
对角边 = sqrt(2) px
主路径长度 = 每个连通域端点间最长测地路径
length_px = 各连通域主路径长度之和
length_mm = length_px * mm_per_pixel
```

分叉处不会把所有支路直接累加；完整中心线边长为
`total_centerline_px`，其与主路径的差值为 `branch_length_px`。

## 宽度算法

```text
distance = distance_transform_edt(mask)
width_px = 2 * distance
width_mm_p95 = percentile(width_px, 95) * mm_per_pixel
width_mm_max = max(width_px) * mm_per_pixel
```

## 命令行

```powershell
cd D:\zm\newA\a17-bridge-defect
$env:PYTHONPATH = "$PWD\src"

python -m a17.quantification_v1 `
  --mask path/to/instance_mask.png `
  --scale 0.42 `
  --class-key crack `
  --output outputs/quantification_v1
```

输出文件：

- `mask_v1.png`：后处理后的实例 Mask
- `skeleton_v1.png`：骨架
- `quantification_v1.json`：长度、宽度、面积、端点、分叉点等参数

## 标定说明

`mm_per_pixel` 必须来自实际标定文件。推荐通过 `a17 quantify-mask --calibration ...`
读取标定；没有标定时只能使用像素指标，不能把毫米结果当作真实尺寸。
