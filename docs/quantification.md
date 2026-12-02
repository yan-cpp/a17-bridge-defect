# A17 物理量化模块

## 定位

量化模块从每个病害实例的 Mask 计算物理长度、最大宽度和面积。量化不改变检测或分割结果，只在后处理阶段使用。

## 输入输出

输入：

- 二值实例 Mask（PNG，0/255 或 0/1）。
- `scale_mm_per_pixel`：毫米每像素，由相机标定或赛题转换系数提供。

输出字段：

- `length_mm`：每个连通裂缝最长中心线路径之和。
- `length_px`：与 `length_mm` 对应的像素长度。
- `total_centerline_px`：包含短支路的完整骨架边长，仅用于审计。
- `branch_length_px`：完整骨架边长与主路径长度之差。
- `width_mm_max`：距离变换最大宽度的 2 倍。
- `width_mm_p95`：距离变换 P95 宽度的 2 倍，作为稳健结果。
- `area_mm2`：Mask 面积换算后的物理面积。
- `skeleton_px`、`connected_components`：用于审计和排错。

图片推理时，这些字段会写入每个 Mask 对应的 `recognition_data.json`
实例；`recognition_data.csv` 同时提供扁平表格版本，便于筛选和统计。

## 算法

1. 对 Mask 二值化。
2. 使用 skimage 对每个连通域做骨架化，建立 8 邻接加权图。
3. 从端点出发求最长测地中心线路径；分叉支路不计入主裂缝长度。
4. 长度 = 最长路径像素长度 × mm_per_pixel。
5. 使用 scipy 距离变换估计局部半径。
6. 最大宽度 = 2 × max(distance)。
7. P95 宽度 = 2 × percentile(distance, 95)。

## 命令

```powershell
cd D:\zm\newA\a17-bridge-defect
$env:PYTHONPATH = "$PWD\src"
python -m a17 quantify-mask --mask path/to/mask.png --calibration configs/calibration_v2.json
python -m a17 predict-seg --model weights/a17_seg_v2_frozen.pt --source path/to/image.jpg --imgsz 1024 --calibration configs/calibration_v2.json
```

## 注意

- 无标定参数时无法得到可靠的物理尺寸，必须记录标定来源。
- `configs/calibration_v2.json` 当前是临时系数，JSON 会输出 `measurement_status=provisional`，不能直接作为工程验收尺寸。
- `--scale` 仍可用于临时覆盖，但结果会标记为 `manual_override` 或 `unverified_manual_scale`。
- 拍摄平面明显倾斜或同一画面内景深变化较大时，单一 `mm_per_pixel` 不足，应先做单应校正或限制测量区域。

## 现场标定

在图片中量出参考物两端之间的像素距离，并填入实际毫米长度：

```powershell
python -m a17.calibrate `
  --pixels 640 `
  --known-mm 300 `
  --calibration-id bridge_site_20261022 `
  --source-image path/to/calibration_image.jpg `
  --output configs/calibration_field.json
```

生成后使用 `--calibration configs/calibration_field.json`。参考物必须与裂缝
大致处于同一平面、同一拍摄距离和俯角；跨区域拍摄时应按区域分别标定。
- 距离变换宽度对断点和噪声敏感，正式结果建议使用 P95，而非单点最大值。
